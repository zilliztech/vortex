// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-file HKDF-derived AES-CTR encryption for
//! [`EncryptionAlgorithm::MilvusAesGcmCtr`](super::EncryptionAlgorithm::MilvusAesGcmCtr) data
//! segments and cached-footer credential verification.

use std::fmt;

use aes_gcm::KeyInit;
use aes_gcm::aead::consts::U16;
use aes_gcm::aes::Aes128;
use aes_gcm::aes::Aes192;
use aes_gcm::aes::Aes256;
use ctr::Ctr32BE;
use ctr::CtrCore;
use ctr::cipher::BlockCipherEncrypt;
use ctr::cipher::InnerIvInit;
use ctr::cipher::StreamCipher;
use ctr::cipher::StreamCipherSeek;
use ctutils::CtEq;
use hkdf::Hkdf;
use sha2::Sha256;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use zeroize::Zeroize;
use zeroize::Zeroizing;

use super::AAD_FILE_UNIQUE_LEN;
use super::EncryptionKey;

const AES_BLOCK_LEN: usize = 16;
const MAX_AES_KEY_LEN: usize = 32;
const CTR_KDF_INFO_PREFIX: &[u8] = b"milvus.vortex.aes_gcm_ctr.v1/data";
const FOOTER_CREDENTIAL_INFO_PREFIX: &[u8] = b"milvus.vortex.aes_gcm_ctr.v1/footer_auth";
const CTR_IV_PREFIX_LEN: usize = 8;
const CTR_NONCE_LEN: usize = CTR_IV_PREFIX_LEN + size_of::<u32>();
const CTR_INITIAL_COUNTER: u32 = 1;
const CREDENTIAL_HASH_LEN: usize = 32;

/// Irreversible per-file credential fingerprint attached to a [`Footer`](crate::Footer) after
/// AES-GCM authentication so cached hybrid footers can verify reopening credentials without
/// retaining raw keys or re-reading the physical footer.
#[derive(Clone)]
pub(crate) struct VerifiedCredential(Zeroizing<[u8; CREDENTIAL_HASH_LEN]>);

impl fmt::Debug for VerifiedCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VerifiedCredential(<redacted>)")
    }
}

impl PartialEq for VerifiedCredential {
    fn eq(&self, other: &Self) -> bool {
        self.0.ct_eq(&other.0).into()
    }
}

impl Eq for VerifiedCredential {}

/// Expanded AES block cipher with any of the supported key lengths.
#[derive(Clone)]
enum AesBlock {
    Aes128(Aes128),
    Aes192(Aes192),
    Aes256(Aes256),
}

impl AesBlock {
    fn new(key_bytes: &[u8]) -> VortexResult<Self> {
        let invalid = |_| vortex_err!("Invalid AES key length {}", key_bytes.len());
        Ok(match key_bytes.len() {
            16 => Self::Aes128(Aes128::new_from_slice(key_bytes).map_err(invalid)?),
            24 => Self::Aes192(Aes192::new_from_slice(key_bytes).map_err(invalid)?),
            32 => Self::Aes256(Aes256::new_from_slice(key_bytes).map_err(invalid)?),
            len => vortex_bail!("Invalid AES key length {len}"),
        })
    }
}

/// Per-file HKDF-derived AES-CTR cipher for data segments under
/// [`EncryptionAlgorithm::MilvusAesGcmCtr`](super::EncryptionAlgorithm::MilvusAesGcmCtr).
#[derive(Clone)]
pub(super) struct AesCtr {
    cipher: AesBlock,
    iv_prefix: Zeroizing<[u8; CTR_IV_PREFIX_LEN]>,
    credential: VerifiedCredential,
}

impl AesCtr {
    pub(super) fn derive(
        key: &EncryptionKey,
        aad_file_unique: &[u8],
        aad_prefix: &[u8],
    ) -> VortexResult<Self> {
        vortex_ensure!(
            aad_file_unique.len() == AAD_FILE_UNIQUE_LEN,
            "MilvusAesGcmCtr requires a {AAD_FILE_UNIQUE_LEN}-byte aad_file_unique"
        );
        let prefix_len = u32::try_from(aad_prefix.len()).map_err(|_| {
            vortex_err!(
                "AAD prefix of {} bytes is longer than the maximum of {} bytes",
                aad_prefix.len(),
                u32::MAX
            )
        })?;
        let key_bytes = key.as_bytes();
        let key_len = key_bytes.len();
        let key_len_byte = [u8::try_from(key_len)?];
        let prefix_len_bytes = prefix_len.to_le_bytes();

        let (mut prk, hkdf) = Hkdf::<Sha256>::extract(Some(aad_file_unique), key_bytes);
        prk.zeroize();
        let expand = |domain: &[u8], out: &mut [u8]| -> VortexResult<()> {
            hkdf.expand_multi_info(&[domain, &key_len_byte, &prefix_len_bytes, aad_prefix], out)
                .map_err(|_| vortex_err!("Failed to derive data CTR key material"))
        };

        let mut okm = Zeroizing::new([0u8; MAX_AES_KEY_LEN + CTR_IV_PREFIX_LEN]);
        expand(CTR_KDF_INFO_PREFIX, &mut okm[..key_len + CTR_IV_PREFIX_LEN])?;
        let mut credential = Zeroizing::new([0u8; CREDENTIAL_HASH_LEN]);
        expand(FOOTER_CREDENTIAL_INFO_PREFIX, &mut *credential)?;

        let cipher = AesBlock::new(&okm[..key_len])?;
        let mut iv_prefix = Zeroizing::new([0u8; CTR_IV_PREFIX_LEN]);
        iv_prefix.copy_from_slice(&okm[key_len..key_len + CTR_IV_PREFIX_LEN]);
        Ok(Self {
            cipher,
            iv_prefix,
            credential: VerifiedCredential(credential),
        })
    }

    pub(super) fn credential(&self) -> VerifiedCredential {
        self.credential.clone()
    }

    pub(super) fn apply_keystream(
        &self,
        segment_id: u32,
        offset: usize,
        buffer: &mut [u8],
    ) -> VortexResult<()> {
        if buffer.is_empty() {
            return Ok(());
        }
        // Start counter at 1 for consistency with NIST SP 800-38A / Parquet AES-CTR conventions
        // and seek `offset` bytes into the segment's keystream.
        let mut iv = Zeroizing::new([0u8; AES_BLOCK_LEN]);
        iv[..CTR_IV_PREFIX_LEN].copy_from_slice(&*self.iv_prefix);
        iv[CTR_IV_PREFIX_LEN..CTR_NONCE_LEN].copy_from_slice(&segment_id.to_be_bytes());
        iv[CTR_NONCE_LEN..].copy_from_slice(&CTR_INITIAL_COUNTER.to_be_bytes());

        match &self.cipher {
            AesBlock::Aes128(cipher) => apply_ctr(cipher, &iv, offset, buffer),
            AesBlock::Aes192(cipher) => apply_ctr(cipher, &iv, offset, buffer),
            AesBlock::Aes256(cipher) => apply_ctr(cipher, &iv, offset, buffer),
        }
    }
}

fn apply_ctr<C>(
    cipher: C,
    iv: &[u8; AES_BLOCK_LEN],
    offset: usize,
    buffer: &mut [u8],
) -> VortexResult<()>
where
    C: BlockCipherEncrypt<BlockSize = U16>,
{
    let mut ctr = Ctr32BE::from_core(CtrCore::inner_iv_init(cipher, iv.into()));
    ctr.try_seek(offset)
        .and_then(|()| ctr.try_apply_keystream(buffer))
        .map_err(|_| vortex_err!("AES-CTR keystream exhausted"))
}
