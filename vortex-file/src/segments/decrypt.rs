// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decrypt data segments after retrieving ciphertext from the underlying source or cache.

use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_layout::segments::RangeReadCapability;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentFuture;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::segments::SharedSegmentSource;
use vortex_layout::segments::slice_segment_future;

use crate::Footer;
use crate::SegmentSpec;
use crate::encryption::Encrypted;
use crate::encryption::EncryptionAlgorithm;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;

/// Decrypt data segments using a single shared state per opened file.
pub(crate) fn decrypting_segment_source(
    raw: Arc<dyn SegmentSource>,
    cipher: Arc<SegmentCipher>,
    footer: &Footer,
    plaintext_cache: Option<Arc<dyn SegmentCache>>,
) -> VortexResult<Arc<dyn SegmentSource>> {
    vortex_ensure!(
        footer.layout().is::<Encrypted>(),
        "Missing encrypted layout"
    );
    Ok(Arc::new(SharedSegmentSource::new(DecryptingSegmentSource(
        Arc::new(DecryptingState {
            raw,
            cipher,
            segments: Arc::clone(footer.segment_map()),
            plaintext_cache,
        }),
    ))))
}

struct DecryptingState {
    raw: Arc<dyn SegmentSource>,
    cipher: Arc<SegmentCipher>,
    segments: Arc<[SegmentSpec]>,
    plaintext_cache: Option<Arc<dyn SegmentCache>>,
}

struct DecryptingSegmentSource(Arc<DecryptingState>);

impl SegmentSource for DecryptingSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let Some(&spec) = self.0.segments.get(*id as usize) else {
            return futures::future::ready(Err(vortex_err!("Unknown encrypted segment {id}")))
                .boxed();
        };
        if spec.length == 0 && self.0.cipher.data_overhead() == 0 {
            return futures::future::ready(Ok(BufferHandle::new_host(ByteBuffer::empty_aligned(
                spec.alignment,
            ))))
            .boxed();
        }
        let state = Arc::clone(&self.0);
        // When no private plaintext cache is configured, register the read eagerly before polling
        // so the IO driver can coalesce adjacent segment requests.
        let eager_read = state
            .plaintext_cache
            .is_none()
            .then(|| state.raw.request(id));
        async move {
            let overhead = state.cipher.data_overhead();
            if let Some(cache) = &state.plaintext_cache
                && let Ok(Some(segment)) = cache.get(id).await
            {
                vortex_ensure!(
                    segment.len().checked_add(overhead) == Some(spec.length as usize),
                    "Incorrect cached plaintext segment length"
                );
                return Ok(BufferHandle::new_host(segment.aligned(spec.alignment)));
            }
            let read = eager_read.unwrap_or_else(|| state.raw.request(id));
            let bytes = read.await?.try_into_host()?.await?;
            vortex_ensure!(
                bytes.len() == spec.length as usize,
                "Incorrect segment length"
            );
            let plain = state
                .cipher
                .decrypt(SegmentRole::Data(*id), bytes, spec.alignment)?;
            if let Some(cache) = &state.plaintext_cache
                && let Err(e) = cache.put(id, plain.clone()).await
            {
                tracing::warn!("Failed to store decrypted segment {id} in cache: {e}");
            }
            Ok(BufferHandle::new_host(plain))
        }
        .boxed()
    }

    fn range_read_capability(&self, _id: SegmentId) -> RangeReadCapability {
        match self.0.cipher.algorithm() {
            EncryptionAlgorithm::MilvusAesGcmCtr => RangeReadCapability::RangeUncached,
            _ => RangeReadCapability::FullOnly,
        }
    }

    fn request_range(&self, id: SegmentId, range: Range<usize>) -> SegmentFuture {
        if self.0.cipher.algorithm() != EncryptionAlgorithm::MilvusAesGcmCtr {
            return slice_segment_future(self.request(id), id, range);
        }

        let Some(&spec) = self.0.segments.get(*id as usize) else {
            return futures::future::ready(Err(vortex_err!("Unknown encrypted segment {id}")))
                .boxed();
        };
        if range.start > range.end || range.end > spec.length as usize {
            return futures::future::ready(Err(vortex_err!(
                "Segment {} range {}..{} out of bounds for encrypted segment of length {}",
                id,
                range.start,
                range.end,
                spec.length
            )))
            .boxed();
        }
        if range.is_empty() {
            return futures::future::ready(Ok(BufferHandle::new_host(ByteBuffer::empty()))).boxed();
        }

        let state = Arc::clone(&self.0);
        // When no private plaintext cache is configured, register the range read eagerly before
        // polling so the IO driver can coalesce adjacent requests.
        let eager_read = state
            .plaintext_cache
            .is_none()
            .then(|| state.raw.request_range(id, range.clone()));
        async move {
            if let Some(cache) = &state.plaintext_cache
                && let Ok(Some(segment)) = cache.get(id).await
            {
                vortex_ensure!(
                    segment.len() == spec.length as usize,
                    "Incorrect cached plaintext segment length"
                );
                return Ok(BufferHandle::new_host(segment.slice_unaligned(range)));
            }
            let read = eager_read.unwrap_or_else(|| state.raw.request_range(id, range.clone()));
            let bytes = read.await?.try_into_host()?.await?;
            vortex_ensure!(
                bytes.len() == range.len(),
                "Incorrect encrypted range length"
            );
            let plain = state
                .cipher
                .decrypt_range(*id, range.start, bytes, Alignment::none())?;
            Ok(BufferHandle::new_host(plain))
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::task::Context;
    use std::task::Poll;

    use vortex_layout::segments::MokaSegmentCache;

    use super::*;
    use crate::encryption::EncryptionKey;
    use crate::encryption::KeyConfig;
    use crate::encryption::NONCE_TAG_LEN;

    struct PendingWithDrop(Arc<AtomicUsize>);

    impl Future for PendingWithDrop {
        type Output = VortexResult<BufferHandle>;
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            Poll::Pending
        }
    }

    impl Drop for PendingWithDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[derive(Default)]
    struct TestRawSource {
        data: Option<ByteBuffer>,
        short_range: bool,
        full: AtomicUsize,
        range: AtomicUsize,
        drops: Arc<AtomicUsize>,
    }

    impl SegmentSource for TestRawSource {
        fn request(&self, _id: SegmentId) -> SegmentFuture {
            self.full.fetch_add(1, Ordering::Relaxed);
            match &self.data {
                None => PendingWithDrop(Arc::clone(&self.drops)).boxed(),
                Some(ct) => {
                    let ct = ct.clone();
                    async move {
                        tokio::task::yield_now().await;
                        Ok(BufferHandle::new_host(ct))
                    }
                    .boxed()
                }
            }
        }

        fn request_range(&self, _id: SegmentId, range: Range<usize>) -> SegmentFuture {
            self.range.fetch_add(1, Ordering::Relaxed);
            match &self.data {
                None => PendingWithDrop(Arc::clone(&self.drops)).boxed(),
                Some(ct) => {
                    let end = if self.short_range && !range.is_empty() {
                        range.end - 1
                    } else {
                        range.end
                    };
                    let slice = ct.slice_unaligned(range.start..end);
                    async move {
                        tokio::task::yield_now().await;
                        Ok(BufferHandle::new_host(slice))
                    }
                    .boxed()
                }
            }
        }
    }

    fn make_source(
        raw: Arc<dyn SegmentSource>,
        cipher: Arc<SegmentCipher>,
        segments: &[SegmentSpec],
        plaintext_cache: Option<Arc<dyn SegmentCache>>,
    ) -> Arc<dyn SegmentSource> {
        Arc::new(SharedSegmentSource::new(DecryptingSegmentSource(Arc::new(
            DecryptingState {
                raw,
                cipher,
                segments: Arc::from(segments),
                plaintext_cache,
            },
        ))))
    }

    #[test]
    fn encrypted_reads_register_cancel_and_validate_bounds() -> VortexResult<()> {
        // 1. AesGcm whole-segment eager registration and drop cancellation.
        let gcm_raw = Arc::new(TestRawSource::default());
        let gcm_cipher = Arc::new(
            KeyConfig::new(EncryptionKey::from([42; 32]), b"key".as_slice())
                .file_cipher(EncryptionAlgorithm::AesGcm, None)?,
        );
        let gcm = make_source(
            Arc::clone(&gcm_raw) as Arc<dyn SegmentSource>,
            gcm_cipher,
            &[SegmentSpec {
                offset: 0,
                length: u32::try_from(NONCE_TAG_LEN)?,
                alignment: Alignment::none(),
            }],
            None,
        );
        let read = gcm.request(SegmentId::from(0));
        assert_eq!(gcm_raw.full.load(Ordering::Relaxed), 1);
        assert!(matches!(
            gcm.request(SegmentId::from(1)).now_or_never(),
            Some(Err(_))
        ));
        drop(read);
        assert_eq!(gcm_raw.drops.load(Ordering::Relaxed), 1);

        // 2. MilvusAesGcmCtr range eager registration, pre/post-poll cancellation, bounds, and 0B.
        let ctr_raw = Arc::new(TestRawSource::default());
        let ctr_cipher = Arc::new(
            KeyConfig::new(EncryptionKey::from([42; 32]), b"key".as_slice())
                .file_cipher(EncryptionAlgorithm::MilvusAesGcmCtr, None)?,
        );
        let ctr = make_source(
            Arc::clone(&ctr_raw) as Arc<dyn SegmentSource>,
            ctr_cipher,
            &[
                SegmentSpec {
                    offset: 0,
                    length: 64,
                    alignment: Alignment::none(),
                },
                SegmentSpec {
                    offset: 64,
                    length: 0,
                    alignment: Alignment::new(64),
                },
            ],
            None,
        );
        assert_eq!(
            ctr.range_read_capability(SegmentId::from(0)),
            RangeReadCapability::RangeUncached
        );

        let unpolled = ctr.request_range(SegmentId::from(0), 10..26);
        assert_eq!(ctr_raw.range.load(Ordering::Relaxed), 1);
        assert_eq!(ctr_raw.full.load(Ordering::Relaxed), 0);
        drop(unpolled);
        let mut polled = ctr.request_range(SegmentId::from(0), 16..32);
        assert!(polled.as_mut().now_or_never().is_none());
        drop(polled);
        assert_eq!(ctr_raw.drops.load(Ordering::Relaxed), 2);

        for empty in [10..10, 64..64] {
            let buf = ctr
                .request_range(SegmentId::from(0), empty)
                .now_or_never()
                .expect("empty range ready")?
                .unwrap_host();
            assert!(buf.is_empty());
        }
        for (id, bad) in [
            (SegmentId::from(0), 10..65),
            (SegmentId::from(0), Range { start: 20, end: 10 }),
            (SegmentId::from(2), 0..4),
        ] {
            assert!(matches!(
                ctr.request_range(id, bad).now_or_never(),
                Some(Err(_))
            ));
        }
        assert_eq!(ctr_raw.range.load(Ordering::Relaxed), 2);

        let zero = ctr
            .request(SegmentId::from(1))
            .now_or_never()
            .expect("zero-length CTR segment ready")?
            .unwrap_host();
        assert!(zero.is_empty() && zero.alignment().is_aligned_to(Alignment::new(64)));
        assert_eq!(ctr_raw.full.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[tokio::test]
    async fn ctr_source_handles_cache_edge_cases_short_reads_and_concurrency() -> VortexResult<()> {
        let cipher = Arc::new(
            KeyConfig::new(EncryptionKey::from([99; 32]), b"k".as_slice())
                .file_cipher(EncryptionAlgorithm::MilvusAesGcmCtr, None)?,
        );
        let plaintext: Vec<u8> = (0u8..128).collect();
        let ciphertext = cipher.encrypt(
            SegmentRole::Data(0),
            &[ByteBuffer::copy_from(&plaintext)],
            Alignment::none(),
        )?;
        let spec = SegmentSpec {
            offset: 0,
            length: u32::try_from(ciphertext.len())?,
            alignment: Alignment::none(),
        };

        let cache = Arc::new(MokaSegmentCache::new(4096));
        let raw = Arc::new(TestRawSource {
            data: Some(ciphertext.clone()),
            ..Default::default()
        });
        let source = make_source(
            Arc::clone(&raw) as Arc<dyn SegmentSource>,
            Arc::clone(&cipher),
            &[spec],
            Some(Arc::clone(&cache) as Arc<dyn SegmentCache>),
        );

        // Cold plaintext-cache miss does not populate whole-segment cache; concurrent range+full ok.
        let cold = source
            .request_range(SegmentId::from(0), 17..45)
            .await?
            .unwrap_host();
        assert_eq!(cold.as_slice(), &plaintext[17..45]);
        assert_eq!(raw.range.load(Ordering::Relaxed), 1);
        assert!(cache.get(SegmentId::from(0)).await?.is_none());

        let (r_res, f_res) = futures::join!(
            source.request_range(SegmentId::from(0), 3..35),
            source.request(SegmentId::from(0)),
        );
        assert_eq!(r_res?.unwrap_host().as_slice(), &plaintext[3..35]);
        assert_eq!(f_res?.unwrap_host().as_slice(), plaintext.as_slice());

        // Warm plaintext-cache hit serves sub-ranges with Alignment::none() without raw range I/O.
        let range_before_warm = raw.range.load(Ordering::Relaxed);
        let warm = source
            .request_range(SegmentId::from(0), 5..21)
            .await?
            .unwrap_host();
        assert_eq!(warm.as_slice(), &plaintext[5..21]);
        assert_eq!(warm.alignment(), Alignment::none());
        assert_eq!(raw.range.load(Ordering::Relaxed), range_before_warm);

        // Corrupt cached plaintext length and short raw range both fail cleanly.
        cache
            .put(SegmentId::from(0), ByteBuffer::copy_from([0u8; 8]))
            .await?;
        let err = source
            .request_range(SegmentId::from(0), 0..4)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("Incorrect cached plaintext segment length"),
            "{err}"
        );

        let short = make_source(
            Arc::new(TestRawSource {
                data: Some(ciphertext),
                short_range: true,
                ..Default::default()
            }),
            cipher,
            &[spec],
            None,
        );
        let err = short
            .request_range(SegmentId::from(0), 0..16)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Incorrect encrypted range length"),
            "{err}"
        );
        Ok(())
    }
}
