// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Encryption, decryption and signing of individual segments.

use std::fmt;
use std::sync::Arc;

use aes_gcm::AeadInOut;
use aes_gcm::Aes128Gcm;
use aes_gcm::Aes256Gcm;
use aes_gcm::AesGcm;
use aes_gcm::KeyInit;
use aes_gcm::Nonce;
use aes_gcm::Tag;
use aes_gcm::aead::consts::U12;
use aes_gcm::aes::Aes192;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use super::EncryptionAlgorithm;
use super::EncryptionKey;
use super::EncryptionSpec;
use super::FileDecryption;
use super::ctr::AesCtr;
use super::ctr::VerifiedCredential;
use super::fill_random;

pub(crate) const NONCE_LEN: usize = 12;
const TAG_LEN: usize = 16;

/// Length in bytes of the `nonce || tag` trailer of an encrypted segment.
pub(crate) const NONCE_TAG_LEN: usize = NONCE_LEN + TAG_LEN;

type Aes192Gcm = AesGcm<Aes192, U12>;

/// Identifies what an encrypted segment holds, and is authenticated alongside its ciphertext.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SegmentRole<'a> {
    /// A segment of the segment map, by index.
    Data(u32),
    DType,
    Layout,
    Statistics,
    /// The footer, bound to the postscript entries it cannot authenticate otherwise, as encoded by
    /// [`postscript_binding`](crate::footer::postscript::postscript_binding).
    Footer(&'a [u8]),
}

impl SegmentRole<'_> {
    fn write_aad(&self, aad: &mut Vec<u8>) {
        match self {
            SegmentRole::Data(index) => {
                aad.push(0);
                aad.extend_from_slice(&index.to_le_bytes());
            }
            SegmentRole::DType => aad.push(1),
            SegmentRole::Layout => aad.push(2),
            SegmentRole::Statistics => aad.push(3),
            SegmentRole::Footer(binding) => {
                aad.push(4);
                aad.extend_from_slice(binding);
            }
        }
    }
}

impl fmt::Display for SegmentRole<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SegmentRole::Data(index) => write!(f, "Data({index})"),
            SegmentRole::DType => f.write_str("DType"),
            SegmentRole::Layout => f.write_str("Layout"),
            SegmentRole::Statistics => f.write_str("Statistics"),
            SegmentRole::Footer(_) => f.write_str("Footer"),
        }
    }
}

/// AES-GCM with any of the supported key lengths.
#[derive(Clone)]
pub(crate) enum Aead {
    Aes128(Aes128Gcm),
    Aes192(Aes192Gcm),
    Aes256(Aes256Gcm),
}

macro_rules! dispatch {
    ($aead:expr, $cipher:ident => $body:expr) => {
        match $aead {
            Aead::Aes128($cipher) => $body,
            Aead::Aes192($cipher) => $body,
            Aead::Aes256($cipher) => $body,
        }
    };
}

impl Aead {
    pub(crate) fn new(key: &EncryptionKey) -> VortexResult<Self> {
        let bytes = key.as_bytes();
        let invalid = |_| vortex_err!("Invalid AES key length {}", bytes.len());
        Ok(match bytes.len() {
            16 => Self::Aes128(Aes128Gcm::new_from_slice(bytes).map_err(invalid)?),
            24 => Self::Aes192(Aes192Gcm::new_from_slice(bytes).map_err(invalid)?),
            32 => Self::Aes256(Aes256Gcm::new_from_slice(bytes).map_err(invalid)?),
            len => vortex_bail!("Invalid AES key length {len}"),
        })
    }

    /// Encrypt `buffer` in place, returning `nonce || tag`.
    pub(crate) fn seal(&self, aad: &[u8], buffer: &mut [u8]) -> VortexResult<[u8; NONCE_TAG_LEN]> {
        let mut nonce = [0u8; NONCE_LEN];
        fill_random(&mut nonce)?;
        let tag = dispatch!(self, cipher => cipher.encrypt_inout_detached(&Nonce::from(nonce), aad, buffer.into()))
            .map_err(|_| vortex_err!("AES-GCM encryption failed"))?;
        let mut out = [0u8; NONCE_TAG_LEN];
        out[..NONCE_LEN].copy_from_slice(&nonce);
        out[NONCE_LEN..].copy_from_slice(tag.as_slice());
        Ok(out)
    }

    /// Decrypt `buffer` in place, authenticating it against `nonce || tag`.
    pub(crate) fn open(
        &self,
        aad: &[u8],
        buffer: &mut [u8],
        nonce_tag: &[u8; NONCE_TAG_LEN],
    ) -> Result<(), ()> {
        let mut nonce = [0u8; NONCE_LEN];
        nonce.copy_from_slice(&nonce_tag[..NONCE_LEN]);
        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(&nonce_tag[NONCE_LEN..]);
        let (nonce, tag) = (Nonce::from(nonce), Tag::from(tag));
        dispatch!(self, cipher => cipher.decrypt_inout_detached(&nonce, aad, buffer.into(), &tag))
            .map_err(|_| ())
    }
}

/// Algorithm-specific encryption state for a single [`EncryptionSpec`].
#[derive(Clone)]
enum CipherMode {
    /// AES-GCM for both metadata and data segments.
    AesGcm(Aead),
    /// AES-GCM for metadata segments and HKDF-derived AES-CTR for data segments.
    MilvusAesGcmCtr { metadata: Aead, data: Box<AesCtr> },
}

impl CipherMode {
    fn aead(&self) -> &Aead {
        match self {
            Self::AesGcm(aead) | Self::MilvusAesGcmCtr { metadata: aead, .. } => aead,
        }
    }
}

/// Encrypts, decrypts and signs the segments of one [`EncryptionSpec`].
#[derive(Clone)]
pub(crate) struct SegmentCipher {
    spec: EncryptionSpec,
    mode: CipherMode,
    /// The additional authenticated data shared by every segment, without the segment's role.
    aad: Arc<[u8]>,
}

impl SegmentCipher {
    pub(crate) fn new(
        spec: EncryptionSpec,
        key: EncryptionKey,
        aad_prefix: &[u8],
    ) -> VortexResult<Self> {
        // Length-prefix the application-defined prefix, so that it cannot run into the bytes that
        // follow it.
        let prefix_len = u32::try_from(aad_prefix.len()).map_err(|_| {
            vortex_err!(
                "AAD prefix of {} bytes is longer than the maximum of {} bytes",
                aad_prefix.len(),
                u32::MAX
            )
        })?;
        let mut aad = Vec::with_capacity(4 + aad_prefix.len() + spec.aad_file_unique.len());
        aad.extend_from_slice(&prefix_len.to_le_bytes());
        aad.extend_from_slice(aad_prefix);
        aad.extend_from_slice(&spec.aad_file_unique);
        let aead = Aead::new(&key)?;
        let mode = match spec.algorithm() {
            EncryptionAlgorithm::AesGcm => CipherMode::AesGcm(aead),
            EncryptionAlgorithm::MilvusAesGcmCtr => CipherMode::MilvusAesGcmCtr {
                metadata: aead,
                data: Box::new(AesCtr::derive(&key, &spec.aad_file_unique, aad_prefix)?),
            },
            EncryptionAlgorithm::None => {
                vortex_bail!("EncryptionAlgorithm::None cannot construct a SegmentCipher")
            }
        };
        Ok(Self {
            spec,
            mode,
            aad: aad.into(),
        })
    }

    pub(crate) fn validate_decryption<'a>(
        spec: &EncryptionSpec,
        decryption: Option<&'a FileDecryption>,
    ) -> VortexResult<(&'a FileDecryption, &'a [u8])> {
        let decryption = decryption.ok_or_else(|| {
            vortex_err!(
                "Vortex file is encrypted, but no FileDecryption was provided to \
                 VortexOpenOptions::with_decryption"
            )
        })?;
        let aad_prefix = match (decryption.aad_prefix.as_deref(), spec.requires_aad_prefix) {
            (Some(supplied), true) => supplied,
            (None, false) => &[],
            (Some(_), false) => vortex_bail!(
                "An AAD prefix was supplied with FileDecryption::with_aad_prefix, but the Vortex \
                 file is not bound to one"
            ),
            (None, true) => vortex_bail!(
                "Vortex file requires an AAD prefix, supplied with FileDecryption::with_aad_prefix"
            ),
        };
        Ok((decryption, aad_prefix))
    }

    /// Resolve the cipher for `spec`, or `None` if it describes plaintext segments.
    pub(crate) async fn resolve(
        spec: &EncryptionSpec,
        decryption: Option<&FileDecryption>,
    ) -> VortexResult<Option<Self>> {
        if !spec.is_encrypted() {
            return Ok(None);
        }
        let (decryption, aad_prefix) = Self::validate_decryption(spec, decryption)?;
        let key = decryption.keys.retrieve_key(&spec.key_metadata).await?;
        Ok(Some(Self::new(spec.clone(), key, aad_prefix)?))
    }

    pub(crate) fn spec(&self) -> &EncryptionSpec {
        &self.spec
    }

    pub(crate) fn algorithm(&self) -> EncryptionAlgorithm {
        self.spec.algorithm()
    }

    pub(crate) fn verified_credential(&self) -> Option<VerifiedCredential> {
        match &self.mode {
            CipherMode::AesGcm(_) => None,
            CipherMode::MilvusAesGcmCtr { data, .. } => Some(data.credential()),
        }
    }

    /// Extra bytes stored per data segment beyond its plaintext length.
    pub(crate) fn data_overhead(&self) -> usize {
        self.spec.algorithm().data_segment_overhead()
    }

    fn aad(&self, role: SegmentRole<'_>) -> Vec<u8> {
        let mut aad = Vec::with_capacity(self.aad.len() + 9);
        aad.extend_from_slice(&self.aad);
        role.write_aad(&mut aad);
        aad
    }

    /// Encrypt the concatenation of `buffers` into a single buffer aligned to `alignment`,
    /// dispatching between AES-GCM and AES-CTR according to `(self.mode, role)`.
    pub(crate) fn encrypt(
        &self,
        role: SegmentRole<'_>,
        buffers: &[ByteBuffer],
        alignment: Alignment,
    ) -> VortexResult<ByteBuffer> {
        match (&self.mode, role) {
            (CipherMode::MilvusAesGcmCtr { data, .. }, SegmentRole::Data(segment_id)) => {
                let mut out = concat_buffers(buffers, 0, alignment)?;
                data.apply_keystream(segment_id, 0, out.as_mut_slice())
                    .map_err(|e| vortex_err!("Failed to encrypt {role} segment: {e}"))?;
                Ok(out.freeze())
            }
            (mode, role) => {
                let mut out = concat_buffers(buffers, NONCE_TAG_LEN, alignment)?;
                let nonce_tag = mode
                    .aead()
                    .seal(&self.aad(role), out.as_mut_slice())
                    .map_err(|e| vortex_err!("Failed to encrypt {role} segment: {e}"))?;
                out.extend_from_slice(&nonce_tag);
                Ok(out.freeze())
            }
        }
    }

    /// Decrypt an encrypted segment, returning a plaintext aligned to `alignment`.
    ///
    /// Metadata segments and [`EncryptionAlgorithm::AesGcm`] data segments are authenticated
    /// against their `nonce || tag` trailer; [`EncryptionAlgorithm::MilvusAesGcmCtr`] data
    /// segments are decrypted via AES-CTR. Ciphertext is decrypted in place when `encrypted` is
    /// not shared and already meets `alignment`.
    pub(crate) fn decrypt(
        &self,
        role: SegmentRole<'_>,
        encrypted: ByteBuffer,
        alignment: Alignment,
    ) -> VortexResult<ByteBuffer> {
        match (&self.mode, role) {
            (CipherMode::MilvusAesGcmCtr { .. }, SegmentRole::Data(segment_id)) => {
                self.decrypt_range(segment_id, 0, encrypted, alignment)
            }
            (mode, role) => {
                let Some(len) = encrypted.len().checked_sub(NONCE_TAG_LEN) else {
                    vortex_bail!(
                        "Encrypted {role} segment of {} bytes is shorter than the {NONCE_TAG_LEN} \
                         bytes of encryption overhead",
                        encrypted.len()
                    );
                };
                let mut trailer = [0u8; NONCE_TAG_LEN];
                trailer.copy_from_slice(&encrypted[len..]);

                let mut plaintext = into_aligned_mut(encrypted, len, alignment);
                mode.aead()
                    .open(&self.aad(role), plaintext.as_mut_slice(), &trailer)
                    .map_err(|()| {
                        vortex_err!(
                            "Failed to decrypt {role} segment: the key or AAD prefix is wrong, or \
                             the segment was modified"
                        )
                    })?;
                Ok(plaintext.freeze())
            }
        }
    }

    /// Decrypt a byte sub-range of a data segment encrypted with
    /// [`EncryptionAlgorithm::MilvusAesGcmCtr`].
    pub(crate) fn decrypt_range(
        &self,
        segment_id: u32,
        offset: usize,
        encrypted: ByteBuffer,
        alignment: Alignment,
    ) -> VortexResult<ByteBuffer> {
        let CipherMode::MilvusAesGcmCtr { data, .. } = &self.mode else {
            vortex_bail!("Sub-segment range decryption requires AES-CTR data encryption");
        };
        let len = encrypted.len();
        let mut plaintext = into_aligned_mut(encrypted, len, alignment);
        data.apply_keystream(segment_id, offset, plaintext.as_mut_slice())
            .map_err(|e| vortex_err!("Failed to decrypt Data({segment_id}) range: {e}"))?;
        Ok(plaintext.freeze())
    }
}

fn validate_aligned_capacity(total: usize, alignment: Alignment) -> VortexResult<()> {
    vortex_ensure!(
        total
            .checked_add(*alignment)
            .is_some_and(|size| size <= isize::MAX as usize),
        "Encrypted segment exceeds maximum allocation size"
    );
    Ok(())
}

fn concat_buffers(
    buffers: &[ByteBuffer],
    extra: usize,
    alignment: Alignment,
) -> VortexResult<ByteBufferMut> {
    let total = buffers.iter().try_fold(extra, |total, buffer| {
        total
            .checked_add(buffer.len())
            .ok_or_else(|| vortex_err!("Encrypted segment length overflow"))
    })?;
    validate_aligned_capacity(total, alignment)?;
    let mut out = ByteBufferMut::with_capacity_aligned(total, alignment);
    for buffer in buffers {
        out.extend_from_slice(buffer.as_slice());
    }
    Ok(out)
}

fn into_aligned_mut(buffer: ByteBuffer, len: usize, alignment: Alignment) -> ByteBufferMut {
    match buffer.try_into_mut() {
        Ok(mut buffer) if buffer.alignment().is_aligned_to(alignment) => {
            buffer.truncate(len);
            buffer
        }
        Ok(buffer) => ByteBufferMut::copy_from_aligned(&buffer[..len], alignment),
        Err(buffer) => ByteBufferMut::copy_from_aligned(&buffer[..len], alignment),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::encryption::EncryptionAlgorithm;
    use crate::encryption::KeyConfig;

    fn cipher(key_len: usize) -> VortexResult<SegmentCipher> {
        KeyConfig::new(
            EncryptionKey::try_from_slice(&vec![7; key_len])?,
            b"key-1".as_slice(),
        )
        .file_cipher(EncryptionAlgorithm::AesGcm, None)
    }

    #[rstest]
    #[case::aes_128(16)]
    #[case::aes_192(24)]
    #[case::aes_256(32)]
    fn roundtrip(#[case] key_len: usize) -> VortexResult<()> {
        let cipher = cipher(key_len)?;
        let buffers = [
            ByteBuffer::copy_from(b"hello "),
            ByteBuffer::copy_from(b"world"),
        ];
        let alignment = Alignment::new(64);

        for role in [SegmentRole::Data(3), SegmentRole::Footer(b"")] {
            let encrypted = cipher.encrypt(role, &buffers, alignment)?;
            assert_eq!(encrypted.len(), 11 + NONCE_TAG_LEN);
            assert_ne!(&encrypted[..11], b"hello world");

            // 1. Shared buffer (`clone` forces the shared non-in-place copy arm).
            let shared_dec = cipher.decrypt(role, encrypted.clone(), alignment)?;
            assert_eq!(shared_dec.as_slice(), b"hello world");
            assert!(shared_dec.alignment().is_aligned_to(alignment));

            // 2. Uniquely owned but insufficiently aligned buffer (forces aligned copy arm).
            let unaligned =
                ByteBufferMut::copy_from_aligned(encrypted.as_slice(), Alignment::none()).freeze();
            let realigned_dec = cipher.decrypt(role, unaligned, Alignment::new(128))?;
            assert_eq!(realigned_dec.as_slice(), b"hello world");
            assert!(realigned_dec.alignment().is_aligned_to(Alignment::new(128)));

            // 3. Uniquely owned and aligned buffer (in-place decryption arm).
            let decrypted = cipher.decrypt(role, encrypted, alignment)?;
            assert_eq!(decrypted.as_slice(), b"hello world");
            assert!(decrypted.alignment().is_aligned_to(alignment));
        }
        Ok(())
    }

    #[test]
    fn rejects_other_role() -> VortexResult<()> {
        let cipher = cipher(32)?;
        let encrypted = cipher.encrypt(
            SegmentRole::Data(3),
            &[ByteBuffer::copy_from(b"data")],
            Alignment::none(),
        )?;
        let err = cipher
            .decrypt(SegmentRole::Data(4), encrypted, Alignment::none())
            .unwrap_err();
        assert!(err.to_string().contains("Failed to decrypt"), "{err}");
        Ok(())
    }

    #[test]
    fn rejects_other_file() -> VortexResult<()> {
        // Same key and key metadata, but a different file, and so different per-file AAD bytes.
        let encrypted = cipher(32)?.encrypt(
            SegmentRole::Footer(b"\x01\x02"),
            &[ByteBuffer::copy_from(b"footer")],
            Alignment::none(),
        )?;
        let err = cipher(32)?
            .decrypt(
                SegmentRole::Footer(b"\x01\x02"),
                encrypted,
                Alignment::none(),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("Failed to decrypt Footer segment"),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn rejects_wrong_key() -> VortexResult<()> {
        let cipher = cipher(32)?;
        let encrypted = cipher.encrypt(
            SegmentRole::Layout,
            &[ByteBuffer::copy_from(b"layout")],
            Alignment::none(),
        )?;
        let wrong = SegmentCipher::new(cipher.spec().clone(), EncryptionKey::from([8; 32]), b"")?;
        assert!(
            wrong
                .decrypt(SegmentRole::Layout, encrypted, Alignment::none())
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn rejects_truncated_segment() -> VortexResult<()> {
        let err = cipher(32)?
            .decrypt(
                SegmentRole::DType,
                ByteBuffer::copy_from([0u8; NONCE_TAG_LEN - 1]),
                Alignment::none(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("shorter"), "{err}");
        Ok(())
    }

    #[rstest]
    #[case::aes_128(16)]
    #[case::aes_192(24)]
    #[case::aes_256(32)]
    fn milvus_ctr_roundtrip_and_unaligned_subranges(#[case] key_len: usize) -> VortexResult<()> {
        let cipher = KeyConfig::new(
            EncryptionKey::try_from_slice(&vec![7; key_len])?,
            b"key-1".as_slice(),
        )
        .file_cipher(EncryptionAlgorithm::MilvusAesGcmCtr, Some(b"tenant/path"))?;
        assert_eq!(cipher.data_overhead(), 0);

        let plaintext: Vec<u8> = (0u8..=255).cycle().take(513).collect();
        let buffers = [
            ByteBuffer::copy_from(&plaintext[..111]),
            ByteBuffer::copy_from(&plaintext[111..]),
        ];
        let align = Alignment::new(64);
        let encrypted = cipher.encrypt(SegmentRole::Data(5), &buffers, align)?;
        assert_eq!(encrypted.len(), plaintext.len());
        assert_ne!(encrypted.as_slice(), plaintext.as_slice());

        // Whole-segment decryption across shared, realigned, and in-place paths.
        for (buf, target) in [
            (encrypted.clone(), align),
            (
                ByteBufferMut::copy_from_aligned(encrypted.as_slice(), Alignment::none()).freeze(),
                Alignment::new(128),
            ),
        ] {
            let dec = cipher.decrypt(SegmentRole::Data(5), buf, target)?;
            assert_eq!(dec.as_slice(), plaintext.as_slice());
            assert!(dec.alignment().is_aligned_to(target));
        }

        // Sub-range decryption across block boundaries and non-16B aligned offsets.
        for (start, end) in [
            (0, 0),
            (0, 1),
            (0, 17),
            (1, 15),
            (1, 33),
            (15, 16),
            (15, 49),
            (16, 32),
            (17, 250),
            (497, 513),
        ] {
            let dec = cipher.decrypt_range(
                5,
                start,
                ByteBuffer::copy_from(&encrypted[start..end]),
                Alignment::none(),
            )?;
            assert_eq!(dec.as_slice(), &plaintext[start..end], "{start}..{end}");
        }

        // Metadata segments still use AES-GCM; in-place data decryption also succeeds.
        let meta = cipher.encrypt(
            SegmentRole::Footer(b"\x01\x02"),
            &buffers,
            Alignment::none(),
        )?;
        assert_eq!(meta.len(), plaintext.len() + NONCE_TAG_LEN);
        assert_eq!(
            cipher
                .decrypt(SegmentRole::Footer(b"\x01\x02"), meta, Alignment::none())?
                .as_slice(),
            plaintext.as_slice()
        );
        assert_eq!(
            cipher
                .decrypt(SegmentRole::Data(5), encrypted, align)?
                .as_slice(),
            plaintext.as_slice()
        );
        Ok(())
    }

    #[test]
    fn milvus_ctr_isolates_segments_files_prefixes_and_rejects_invalid_inputs() -> VortexResult<()>
    {
        let plain = [ByteBuffer::copy_from([0u8; 64])];
        let key = EncryptionKey::from([7; 32]);
        let cfg = KeyConfig::new(key.clone(), b"key-1".as_slice());
        let c1 = cfg.file_cipher(EncryptionAlgorithm::MilvusAesGcmCtr, Some(b"path-a"))?;
        let c2 = cfg.file_cipher(EncryptionAlgorithm::MilvusAesGcmCtr, Some(b"path-a"))?;
        let other_prefix = SegmentCipher::new(c1.spec().clone(), key.clone(), b"path-b")?;

        let seg0 = c1.encrypt(SegmentRole::Data(0), &plain, Alignment::none())?;
        assert_ne!(
            seg0.as_slice(),
            c1.encrypt(SegmentRole::Data(1), &plain, Alignment::none())?
                .as_slice()
        );
        assert_ne!(
            seg0.as_slice(),
            c2.encrypt(SegmentRole::Data(0), &plain, Alignment::none())?
                .as_slice()
        );
        assert_ne!(
            seg0.as_slice(),
            other_prefix
                .encrypt(SegmentRole::Data(0), &plain, Alignment::none())?
                .as_slice()
        );

        assert!(SegmentCipher::new(EncryptionSpec::plaintext(), key.clone(), b"").is_err());
        assert!(AesCtr::derive(&key, &[1u8; 15], b"").is_err());
        assert!(AesCtr::derive(&key, &[1u8; 17], b"").is_err());
        assert!(
            cipher(32)?
                .decrypt_range(0, 0, ByteBuffer::copy_from(b"abcd"), Alignment::none())
                .is_err()
        );
        #[cfg(target_pointer_width = "64")]
        {
            // Ctr32BE starts at counter 1, giving u32::MAX 16-byte blocks (offsets 0..limit).
            let limit = (u32::MAX as usize) * 16;
            assert_eq!(
                c1.decrypt_range(
                    0,
                    limit - 16,
                    ByteBuffer::copy_from([0u8; 16]),
                    Alignment::none(),
                )?
                .len(),
                16
            );
            assert_eq!(
                c1.decrypt_range(
                    0,
                    limit - 1,
                    ByteBuffer::copy_from([0u8; 1]),
                    Alignment::none(),
                )?
                .len(),
                1
            );
            for (offset, len) in [(limit - 1, 2usize), (limit, 1), (usize::MAX, 1)] {
                let err = c1
                    .decrypt_range(
                        0,
                        offset,
                        ByteBuffer::copy_from(vec![0u8; len]),
                        Alignment::none(),
                    )
                    .unwrap_err();
                assert!(
                    err.to_string().contains("AES-CTR keystream exhausted"),
                    "offset={offset}, len={len}: {err}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn validates_aligned_allocation_capacity() -> VortexResult<()> {
        let align = Alignment::new(64);
        let max = isize::MAX as usize;
        validate_aligned_capacity(max - *align, align)?;
        let err = validate_aligned_capacity(max - *align + 1, align).unwrap_err();
        assert!(
            err.to_string()
                .contains("Encrypted segment exceeds maximum allocation size"),
            "{err}"
        );
        assert!(validate_aligned_capacity(usize::MAX, align).is_err());
        Ok(())
    }
}
