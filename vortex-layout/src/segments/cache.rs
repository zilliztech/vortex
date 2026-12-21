// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use moka::future::Cache;
use moka::future::CacheBuilder;
use moka::policy::EvictionPolicy;
use rustc_hash::FxBuildHasher;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_metrics::Counter;
use vortex_metrics::Label;
use vortex_metrics::MetricBuilder;
use vortex_metrics::MetricsRegistry;

use crate::segments::RangeReadCapability;
use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// A cache for storing and retrieving individual segment data.
#[async_trait]
pub trait SegmentCache: Send + Sync {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>>;
    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()>;
}

pub struct NoOpSegmentCache;

#[async_trait]
impl SegmentCache for NoOpSegmentCache {
    async fn get(&self, _id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(None)
    }

    async fn put(&self, _id: SegmentId, _buffer: ByteBuffer) -> VortexResult<()> {
        Ok(())
    }
}

/// A [`SegmentCache`] based around an in-memory Moka cache.
pub struct MokaSegmentCache(Cache<SegmentId, ByteBuffer, FxBuildHasher>);

impl MokaSegmentCache {
    pub fn new(max_capacity_bytes: u64) -> Self {
        Self(
            CacheBuilder::new(max_capacity_bytes)
                .name("vortex-segment-cache")
                // Weight each segment by the number of bytes in the buffer.
                .weigher(|_, buffer: &ByteBuffer| {
                    u32::try_from(buffer.len().min(u32::MAX as usize)).vortex_expect("must fit")
                })
                // We configure LFU (vs LRU) since the cache is mostly used when re-reading the
                // same file - it is _not_ used when reading the same segments during a single
                // scan.
                .eviction_policy(EvictionPolicy::tiny_lfu())
                .build_with_hasher(FxBuildHasher),
        )
    }
}

#[async_trait]
impl SegmentCache for MokaSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(self.0.get(&id).await)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.0.insert(id, buffer).await;
        Ok(())
    }
}

/// Wrapper for [`SegmentCache`] that tracks its hit rate.
pub struct InstrumentedSegmentCache<C> {
    segment_cache: C,

    hits: Counter,
    misses: Counter,
    stores: Counter,
}

impl<C: SegmentCache> InstrumentedSegmentCache<C> {
    pub fn new(
        segment_cache: C,
        metrics_registry: &dyn MetricsRegistry,
        labels: Vec<Label>,
    ) -> Self {
        Self {
            segment_cache,
            hits: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("vortex.file.segments.cache.hits"),
            misses: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("vortex.file.segments.cache.misses"),
            stores: MetricBuilder::new(metrics_registry)
                .add_labels(labels)
                .counter("vortex.file.segments.cache.stores"),
        }
    }
}

#[async_trait]
impl<C: SegmentCache> SegmentCache for InstrumentedSegmentCache<C> {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        let result = self.segment_cache.get(id).await?;
        if result.is_some() {
            self.hits.add(1);
        } else {
            self.misses.add(1);
        }
        Ok(result)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.segment_cache.put(id, buffer).await?;
        self.stores.add(1);
        Ok(())
    }
}

pub struct SegmentCacheSourceAdapter {
    cache: Arc<dyn SegmentCache>,
    source: Arc<dyn SegmentSource>,
}

impl SegmentCacheSourceAdapter {
    pub fn new(cache: Arc<dyn SegmentCache>, source: Arc<dyn SegmentSource>) -> Self {
        Self { cache, source }
    }
}

impl SegmentSource for SegmentCacheSourceAdapter {
    fn range_read_capability(&self, id: SegmentId) -> RangeReadCapability {
        self.source.range_read_capability(id)
    }

    fn request(&self, id: SegmentId) -> SegmentFuture {
        // The cache normally sits below decryption. If wrapped around a restricted source,
        // never let a cache hit bypass authentication or store decrypted bytes here.
        if self.range_read_capability(id) != RangeReadCapability::Plain {
            return self.source.request(id);
        }
        let cache = Arc::clone(&self.cache);
        let delegate = self.source.request(id);

        async move {
            if let Ok(Some(segment)) = cache.get(id).await {
                tracing::debug!("Resolved segment {} from cache", id);
                return Ok(BufferHandle::new_host(segment));
            }
            let result = delegate.await?;
            // Cache only CPU buffers; device buffers are not cached.
            if let Some(buffer) = result.as_host_opt()
                && let Err(e) = cache.put(id, buffer.clone()).await
            {
                tracing::warn!("Failed to store segment {} in cache: {}", id, e);
            }
            Ok(result)
        }
        .boxed()
    }

    fn request_range(&self, id: SegmentId, range: std::ops::Range<usize>) -> SegmentFuture {
        if self.range_read_capability(id) != RangeReadCapability::Plain {
            return self.source.request_range(id, range);
        }
        let cache = Arc::clone(&self.cache);
        let delegate = self.source.request_range(id, range.clone());

        async move {
            if let Ok(Some(segment)) = cache.get(id).await {
                if range.start > range.end || range.end > segment.len() {
                    vortex_error::vortex_bail!(
                        "Segment {} range {}..{} out of bounds for cached buffer of length {}",
                        id,
                        range.start,
                        range.end,
                        segment.len()
                    );
                }
                tracing::debug!("Resolved segment {} range {:?} from cache", id, range);
                return Ok(BufferHandle::new_host(segment.slice_unaligned(range)));
            }
            delegate.await
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use vortex_buffer::Alignment;
    use vortex_error::vortex_err;

    use super::*;
    use crate::segments::SharedSegmentSource;
    use crate::segments::TestSegments;

    struct RestrictedSource {
        capability: RangeReadCapability,
        data: Option<ByteBuffer>,
    }

    impl SegmentSource for RestrictedSource {
        fn range_read_capability(&self, _id: SegmentId) -> RangeReadCapability {
            self.capability
        }

        fn request(&self, _id: SegmentId) -> SegmentFuture {
            let res = self
                .data
                .clone()
                .map(BufferHandle::new_host)
                .ok_or_else(|| vortex_err!("authentication failed"));
            futures::future::ready(res).boxed()
        }

        fn request_range(&self, _id: SegmentId, range: std::ops::Range<usize>) -> SegmentFuture {
            let res = self
                .data
                .as_ref()
                .map(|b| BufferHandle::new_host(b.slice_unaligned(range)))
                .ok_or_else(|| vortex_err!("authentication failed"));
            futures::future::ready(res).boxed()
        }
    }

    #[tokio::test]
    async fn cache_bypasses_restricted_and_range_uncached_sources() -> VortexResult<()> {
        let id = SegmentId::from(0);
        let cache = Arc::new(MokaSegmentCache::new(1024));
        cache.put(id, ByteBuffer::from(vec![1, 2, 3])).await?;

        let full_only = SegmentCacheSourceAdapter::new(
            Arc::clone(&cache) as Arc<dyn SegmentCache>,
            Arc::new(SharedSegmentSource::new(RestrictedSource {
                capability: RangeReadCapability::FullOnly,
                data: None,
            })),
        );
        assert_eq!(
            full_only.range_read_capability(id),
            RangeReadCapability::FullOnly
        );
        assert!(full_only.request(id).await.is_err());
        assert!(full_only.request_range(id, 1..2).await.is_err());

        let uncached_cache = Arc::new(MokaSegmentCache::new(1024));
        let range_uncached = SegmentCacheSourceAdapter::new(
            Arc::clone(&uncached_cache) as Arc<dyn SegmentCache>,
            Arc::new(SharedSegmentSource::new(RestrictedSource {
                capability: RangeReadCapability::RangeUncached,
                data: Some(ByteBuffer::from(vec![10, 11, 12, 13])),
            })),
        );
        assert_eq!(
            range_uncached.range_read_capability(id),
            RangeReadCapability::RangeUncached
        );
        assert_eq!(
            range_uncached.request(id).await?.unwrap_host().as_slice(),
            &[10, 11, 12, 13]
        );
        assert!(uncached_cache.get(id).await?.is_none());
        uncached_cache
            .put(id, ByteBuffer::from(vec![99; 4]))
            .await?;
        assert_eq!(
            range_uncached
                .request_range(id, 1..3)
                .await?
                .unwrap_host()
                .as_slice(),
            &[11, 12]
        );
        Ok(())
    }

    #[tokio::test]
    async fn cached_range_request_is_unaligned_zero_copy() -> VortexResult<()> {
        let segment = ByteBuffer::copy_from_aligned([0, 1, 2, 3, 4, 5, 6, 7], Alignment::new(8));
        let expected_ptr = segment.as_ptr().wrapping_add(4);
        let cache = Arc::new(MokaSegmentCache::new(1024));
        let id = SegmentId::from(0);
        cache.put(id, segment).await?;
        let source = SegmentCacheSourceAdapter::new(cache, Arc::new(TestSegments::default()));

        let result = source.request_range(id, 4..8).await?;
        let result = result
            .as_host_opt()
            .ok_or_else(|| vortex_err!("expected host buffer"))?;

        assert_eq!(result.as_ref(), &[4, 5, 6, 7]);
        assert_eq!(result.alignment(), Alignment::none());
        assert_eq!(result.as_ptr(), expected_ptr);
        Ok(())
    }
}
