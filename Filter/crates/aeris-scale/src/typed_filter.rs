//! Zero-allocation typed facade ([`TypedAerisFilter`]) over [`ShardedAerisSystem`]
//! enforcing order-preserving key projection, planner mega-range bypass guards, and
//! **Lossy-Adaptation Safety**.
//!
//! # Architectural Guarantees
//! 1. **Zero Data Plane Regression:** [`ShardedAerisSystem`]'s `u64`-monomorphized
//!    hot path remains completely untouched. [`TypedAerisFilter`] projects domain keys
//!    onto stack-allocated [`PointProjection`] / [`RangeProjection`] values with zero
//!    heap allocations before delegating to `query_point` / `query_range`.
//! 2. **Zero False Negatives:** Any bypassed query (unbounded predicate, non-finite
//!    float, out-of-domain key, composite prefix mismatch, spatial split overflow,
//!    inverted range, planner-excluded type, or mega-range `ceil(L / P) > S_max`)
//!    returns [`TypedQueryOutcome::Bypass`], whose [`TypedQueryOutcome::may_contain`]
//!    method returns `true` so callers fall back directly to backing storage.
//! 3. **Lossy-Adaptation Safety:** Whenever a codec reports [`KeyCodec::is_lossy`]
//!    or produces [`RangeProjection::Coarsened`], `adapt_point` and `adapt_range`
//!    inspect matching keepsake boxes via [`ShardedAerisSystem::find_stored_keys_in_range`]
//!    (`O(matched_boxes)` off-hot-path lookups, zero full Reverse Map scans) and ONLY
//!    adapt strictly complementary empty `u64` sub-intervals. Colliding live `u64`
//!    keys are never suppressed and never written into the False Positive Log.

#![forbid(unsafe_code)]

use crate::sharding::{
    MergeReport, RebalanceReport, ShardedAerisSystem, ShardingConfig, SplitReport,
};
use aeris_types::{
    AdaptationReport, AerisError, AerisResult, BypassReason, Key, KeyCodec, PointProjection,
    QueryRange, RangeProjection, ShardId, TypedAdaptationReport, TypedQueryOutcome,
    DEFAULT_MAX_SUBQUERIES_S_MAX,
};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Convenience type alias pairing [`aeris_types::SpatialMortonCodec`] with the
/// hardware-accelerated BMI2 `PDEP`/`PEXT` [`aeris_core::simd::SimdMortonInterleaver`]
/// (falling back transparently to a bit-exact portable scalar implementation on
/// non-BMI2 CPUs).
pub type SimdSpatialMortonCodec =
    aeris_types::SpatialMortonCodec<aeris_core::simd::SimdMortonInterleaver>;

/// Planner guard configuration for [`TypedAerisFilter`] and
/// [`crate::StringShardedAerisFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypedFilterConfig {
    /// Maximum permitted partition subqueries `S_max` before a projected range
    /// triggers [`BypassReason::MegaRange`] (`ceil(L / 2^m) > max_subqueries_s_max`).
    pub max_subqueries_s_max: u64,
}

impl Default for TypedFilterConfig {
    #[inline]
    fn default() -> Self {
        Self {
            max_subqueries_s_max: DEFAULT_MAX_SUBQUERIES_S_MAX,
        }
    }
}

impl TypedFilterConfig {
    /// Creates a [`TypedFilterConfig`] with an explicit mega-range subquery ceiling `S_max`.
    #[inline]
    #[must_use]
    pub const fn new(max_subqueries_s_max: u64) -> Self {
        Self {
            max_subqueries_s_max,
        }
    }

    /// Validates all configuration invariants (`max_subqueries_s_max >= 1`).
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `max_subqueries_s_max == 0`.
    pub fn validate(&self) -> AerisResult<()> {
        if self.max_subqueries_s_max == 0 {
            return Err(AerisError::InvalidConfig(
                "TypedFilterConfig::max_subqueries_s_max must be at least 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Snapshot of typed filter observability counters captured from [`TypedAerisFilter`]
/// or [`crate::StringShardedAerisFilter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypedFilterMetrics {
    /// Total queries that bypassed the filter (including mega-range bypasses).
    pub bypass_count: u64,
    /// Subset of bypassed queries triggered specifically by [`BypassReason::MegaRange`].
    pub mega_range_bypass_count: u64,
    /// Cumulative live `u64` keys protected from false suppression during lossy adaptation.
    pub codec_collision_adapt_skips: u64,
}

/// Generic, zero-allocation typed facade wrapping [`ShardedAerisSystem`] with an
/// order-preserving [`KeyCodec`], planner mega-range bypass guard, and lossy-safe
/// monotonic adaptation.
pub struct TypedAerisFilter<C: KeyCodec> {
    system: ShardedAerisSystem,
    codec: C,
    config: TypedFilterConfig,
    bypass_count: AtomicU64,
    mega_range_bypass_count: AtomicU64,
    codec_collision_adapt_skips: AtomicU64,
}

impl<C: KeyCodec> TypedAerisFilter<C> {
    /// Wraps an existing [`ShardedAerisSystem`] with `codec` and validated `config`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(
        system: ShardedAerisSystem,
        codec: C,
        config: TypedFilterConfig,
    ) -> AerisResult<Self> {
        config.validate()?;
        Ok(Self {
            system,
            codec,
            config,
            bypass_count: AtomicU64::new(0),
            mega_range_bypass_count: AtomicU64::new(0),
            codec_collision_adapt_skips: AtomicU64::new(0),
        })
    }

    /// Opens a fresh persistent [`ShardedAerisSystem`] rooted at `root_dir` and wraps
    /// it with `codec` and validated `config`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`], [`AerisError::StorageError`],
    /// [`AerisError::WalIoError`], or [`AerisError::InternalInvariant`] on failure.
    pub fn open(
        root_dir: impl AsRef<Path>,
        sharding_config: ShardingConfig,
        codec: C,
        config: TypedFilterConfig,
    ) -> AerisResult<Self> {
        config.validate()?;
        let system = ShardedAerisSystem::open(root_dir, sharding_config)?;
        Self::new(system, codec, config)
    }

    /// Returns a reference to the underlying `u64`-monomorphized [`ShardedAerisSystem`].
    #[inline]
    #[must_use]
    pub const fn system(&self) -> &ShardedAerisSystem {
        &self.system
    }

    /// Returns a reference to the configured [`KeyCodec`].
    #[inline]
    #[must_use]
    pub const fn codec(&self) -> &C {
        &self.codec
    }

    /// Returns a reference to the active [`TypedFilterConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &TypedFilterConfig {
        &self.config
    }

    /// Captures a point-in-time snapshot of bypass and lossy-adaptation counters.
    #[inline]
    #[must_use]
    pub fn metrics(&self) -> TypedFilterMetrics {
        TypedFilterMetrics {
            bypass_count: self.bypass_count.load(Ordering::Relaxed),
            mega_range_bypass_count: self.mega_range_bypass_count.load(Ordering::Relaxed),
            codec_collision_adapt_skips: self.codec_collision_adapt_skips.load(Ordering::Relaxed),
        }
    }

    /// Encodes `key` via [`KeyCodec::encode_key`] and inserts the resulting `u64`
    /// into its owning shard.
    ///
    /// # Errors
    /// Returns [`AerisError::EncodingError`] / [`AerisError::InvalidConfig`] if `key`
    /// violates the codec's domain, or propagates shard storage/expansion errors.
    pub fn insert(&self, key: &C::Key) -> AerisResult<ShardId> {
        let encoded = self.codec.encode_key(key)?;
        self.system.insert(encoded)
    }

    /// Encodes `key` via [`KeyCodec::encode_key`] and deletes the resulting `u64`
    /// from its owning shard.
    ///
    /// # Lossy Codec Deletion Precondition
    /// When `self.codec.is_lossy()` is `true`, multiple distinct domain keys may
    /// encode to the same 64-bit integer. Callers managing distinct domain keys that
    /// collide onto the same encoded `u64` MUST only invoke `delete` once no remaining
    /// live domain key in the backing store encodes to that `u64`; deleting while a
    /// colliding domain key remains live would violate the Zero False Negatives
    /// invariant.
    ///
    /// # Errors
    /// Returns [`AerisError::EncodingError`] / [`AerisError::InvalidConfig`] if `key`
    /// violates the codec's domain, or propagates shard storage errors.
    pub fn delete(&self, key: &C::Key) -> AerisResult<bool> {
        let encoded = self.codec.encode_key(key)?;
        self.system.delete(encoded)
    }

    /// Answers a typed point emptiness query (`WHERE col = key`) on the zero-allocation
    /// RCU hot path.
    ///
    /// # Complexity
    /// `O(encode_point_query) + O(log S)` wait-free RCU probe, zero heap allocations.
    #[inline]
    #[must_use]
    pub fn query_point(&self, key: &C::Key) -> TypedQueryOutcome {
        match self.codec.encode_point_query(key) {
            PointProjection::Bypass(reason) => {
                self.record_bypass(reason);
                TypedQueryOutcome::Bypass(reason)
            }
            PointProjection::Encoded(encoded) => {
                if self.system.query_point(encoded) {
                    TypedQueryOutcome::PossiblyPresent
                } else {
                    TypedQueryOutcome::DefinitelyEmpty
                }
            }
        }
    }

    /// Answers a closed typed range emptiness query (`WHERE col BETWEEN start AND end`)
    /// on the zero-allocation RCU hot path with mega-range subquery protection.
    ///
    /// # Complexity
    /// `O(encode_range_query + intervals * (log S + subqueries))`, zero heap allocations.
    #[inline]
    #[must_use]
    pub fn query_range(&self, start: &C::Key, end: &C::Key) -> TypedQueryOutcome {
        self.probe_range_projection(self.codec.encode_range_query(start, end))
    }

    /// Answers an optional/possibly-unbounded SQL range predicate (`>= start`, `<= end`,
    /// `BETWEEN start AND end`, or unbounded) on the zero-allocation hot path.
    ///
    /// One-sided or fully unbounded bounds return
    /// [`TypedQueryOutcome::Bypass`]`(`[`BypassReason::UnboundedPredicate`]`)`.
    #[inline]
    #[must_use]
    pub fn query_optional_range(
        &self,
        start: Option<&C::Key>,
        end: Option<&C::Key>,
    ) -> TypedQueryOutcome {
        self.probe_range_projection(self.codec.encode_optional_range_query(start, end))
    }

    /// Evaluates a projected range against the mega-range guard and probes the
    /// underlying [`ShardedAerisSystem`] with zero heap allocations.
    #[inline]
    fn probe_range_projection(&self, projection: RangeProjection) -> TypedQueryOutcome {
        if let RangeProjection::Bypass(reason) = projection {
            self.record_bypass(reason);
            return TypedQueryOutcome::Bypass(reason);
        }

        let active_m = self.system.config().base_filter_config.m;
        if projection.exceeds_mega_range(active_m, self.config.max_subqueries_s_max) {
            self.record_bypass(BypassReason::MegaRange);
            return TypedQueryOutcome::Bypass(BypassReason::MegaRange);
        }

        match projection {
            RangeProjection::Exact(lo, hi) | RangeProjection::Coarsened(lo, hi) => {
                match QueryRange::new(lo, hi) {
                    Ok(range) => {
                        if self.system.query_range(range) {
                            TypedQueryOutcome::PossiblyPresent
                        } else {
                            TypedQueryOutcome::DefinitelyEmpty
                        }
                    }
                    Err(_) => {
                        self.record_bypass(BypassReason::InvertedRange);
                        TypedQueryOutcome::Bypass(BypassReason::InvertedRange)
                    }
                }
            }
            RangeProjection::MultiInterval(intervals) => {
                for &(lo, hi) in intervals.as_slice() {
                    match QueryRange::new(lo, hi) {
                        Ok(range) => {
                            if self.system.query_range(range) {
                                return TypedQueryOutcome::PossiblyPresent;
                            }
                        }
                        Err(_) => {
                            self.record_bypass(BypassReason::InvertedRange);
                            return TypedQueryOutcome::Bypass(BypassReason::InvertedRange);
                        }
                    }
                }
                TypedQueryOutcome::DefinitelyEmpty
            }
            RangeProjection::Bypass(_) => unreachable!("bypass handled above"),
        }
    }

    /// Monotonically adapts the filter to a verified empty typed point query while
    /// strictly enforcing **Lossy-Adaptation Safety**.
    ///
    /// Uses [`KeyCodec::encode_point_query`] so unordered point-only codecs (such as
    /// `UUIDv4`) can adapt point false positives even when range queries bypass.
    /// If `self.codec.is_lossy()` is `true` and the encoded `u64` is genuinely stored
    /// in the Reverse Map (a codec collision with another live domain key), the
    /// collision is skipped without suppressing the stored key or writing to the
    /// False Positive Log.
    ///
    /// # Errors
    /// Propagates Reverse Map, False Positive Log, or filter expansion errors.
    pub fn adapt_point(&self, key: &C::Key) -> AerisResult<TypedAdaptationReport> {
        match self.codec.encode_point_query(key) {
            PointProjection::Bypass(reason) => Ok(TypedAdaptationReport {
                bypassed: Some(reason),
                ..TypedAdaptationReport::default()
            }),
            PointProjection::Encoded(encoded) => {
                let mut report = TypedAdaptationReport::default();
                let range = QueryRange::point(encoded);
                self.adapt_interval(range, self.codec.is_lossy(), &mut report)?;
                Ok(report)
            }
        }
    }

    /// Monotonically adapts the filter to a verified empty closed typed range query
    /// `[start, end]` while strictly enforcing **Lossy-Adaptation Safety**.
    ///
    /// When `self.codec.is_lossy()` is `true` or the projection is
    /// [`RangeProjection::Coarsened`], each projected `u64` interval is checked against
    /// [`ShardedAerisSystem::find_stored_keys_in_range`]. Any colliding stored `u64`
    /// keys are subtracted so ONLY strictly complementary empty `u64` sub-intervals
    /// are submitted to [`ShardedAerisSystem::adapt_range`].
    ///
    /// # Errors
    /// Propagates Reverse Map, False Positive Log, or filter expansion errors.
    pub fn adapt_range(&self, start: &C::Key, end: &C::Key) -> AerisResult<TypedAdaptationReport> {
        let projection = self.codec.encode_range_query(start, end);
        if let RangeProjection::Bypass(reason) = projection {
            return Ok(TypedAdaptationReport {
                bypassed: Some(reason),
                ..TypedAdaptationReport::default()
            });
        }

        let active_m = self.system.config().base_filter_config.m;
        if projection.exceeds_mega_range(active_m, self.config.max_subqueries_s_max) {
            return Ok(TypedAdaptationReport {
                bypassed: Some(BypassReason::MegaRange),
                ..TypedAdaptationReport::default()
            });
        }

        let lossy = self.codec.is_lossy() || projection.is_lossy_projection();
        let mut report = TypedAdaptationReport::default();

        match projection {
            RangeProjection::Exact(lo, hi) | RangeProjection::Coarsened(lo, hi) => {
                let Ok(range) = QueryRange::new(lo, hi) else {
                    return Ok(TypedAdaptationReport {
                        bypassed: Some(BypassReason::InvertedRange),
                        ..TypedAdaptationReport::default()
                    });
                };
                self.adapt_interval(range, lossy, &mut report)?;
            }
            RangeProjection::MultiInterval(intervals) => {
                for &(lo, hi) in intervals.as_slice() {
                    let Ok(range) = QueryRange::new(lo, hi) else {
                        return Ok(TypedAdaptationReport {
                            bypassed: Some(BypassReason::InvertedRange),
                            ..TypedAdaptationReport::default()
                        });
                    };
                    self.adapt_interval(range, lossy, &mut report)?;
                }
            }
            RangeProjection::Bypass(_) => unreachable!("bypass handled above"),
        }

        Ok(report)
    }

    /// Adapts a single projected `u64` interval, subtracting colliding stored `u64`
    /// keys whenever `lossy` is `true`.
    fn adapt_interval(
        &self,
        range: QueryRange,
        lossy: bool,
        report: &mut TypedAdaptationReport,
    ) -> AerisResult<()> {
        if !lossy {
            let sub = self.system.adapt_range(range)?;
            accumulate_adaptation(&mut report.filter_report, sub);
            report.intervals_adapted += 1;
            return Ok(());
        }

        let stored = self.system.find_stored_keys_in_range(range)?;
        if stored.is_empty() {
            let sub = self.system.adapt_range(range)?;
            accumulate_adaptation(&mut report.filter_report, sub);
            report.intervals_adapted += 1;
            return Ok(());
        }

        let skipped = stored.len();
        report.codec_collisions_skipped += skipped;
        self.codec_collision_adapt_skips
            .fetch_add(skipped as u64, Ordering::Relaxed);

        for gap in subtract_stored_keys(range.start(), range.end(), &stored) {
            let sub = self.system.adapt_range(gap)?;
            accumulate_adaptation(&mut report.filter_report, sub);
            report.intervals_adapted += 1;
        }
        Ok(())
    }

    /// Delegates [`ShardedAerisSystem::split_shard`].
    ///
    /// # Errors
    /// Propagates all errors from [`ShardedAerisSystem::split_shard`].
    pub fn split_shard(&self, shard_id: ShardId) -> AerisResult<SplitReport> {
        self.system.split_shard(shard_id)
    }

    /// Delegates [`ShardedAerisSystem::merge_adjacent_shards`].
    ///
    /// # Errors
    /// Propagates all errors from [`ShardedAerisSystem::merge_adjacent_shards`].
    pub fn merge_adjacent_shards(
        &self,
        left_id: ShardId,
        right_id: ShardId,
    ) -> AerisResult<MergeReport> {
        self.system.merge_adjacent_shards(left_id, right_id)
    }

    /// Delegates [`ShardedAerisSystem::rebalance_if_needed`].
    ///
    /// # Errors
    /// Propagates all errors from [`ShardedAerisSystem::rebalance_if_needed`].
    pub fn rebalance_if_needed(&self) -> AerisResult<RebalanceReport> {
        self.system.rebalance_if_needed()
    }

    /// Delegates [`ShardedAerisSystem::verify_all_invariants`].
    ///
    /// # Errors
    /// Propagates all errors from [`ShardedAerisSystem::verify_all_invariants`].
    pub fn verify_all_invariants(&self) -> AerisResult<()> {
        self.system.verify_all_invariants()
    }

    #[inline]
    fn record_bypass(&self, reason: BypassReason) {
        self.bypass_count.fetch_add(1, Ordering::Relaxed);
        if reason == BypassReason::MegaRange {
            self.mega_range_bypass_count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Computes the strictly complementary empty closed `u64` sub-intervals inside
/// `[lo, hi]` after excluding every stored key in ascending `sorted_stored`.
///
/// Handles `0` and `u64::MAX` endpoints without integer overflow.
///
/// # Complexity
/// `O(sorted_stored.len())` time and `O(sorted_stored.len())` output space.
pub(crate) fn subtract_stored_keys(lo: u64, hi: u64, sorted_stored: &[Key]) -> Vec<QueryRange> {
    if lo > hi {
        return Vec::new();
    }
    let mut gaps = Vec::new();
    let mut cursor = lo;
    for &key in sorted_stored {
        if key < cursor {
            continue;
        }
        if key > hi {
            break;
        }
        if key > cursor {
            if let Ok(gap) = QueryRange::new(cursor, key - 1) {
                gaps.push(gap);
            }
        }
        if key == u64::MAX || key == hi {
            return gaps;
        }
        cursor = key + 1;
    }
    if cursor <= hi {
        if let Ok(gap) = QueryRange::new(cursor, hi) {
            gaps.push(gap);
        }
    }
    gaps
}

/// Accumulates `report` metrics into `total`.
#[inline]
pub(crate) fn accumulate_adaptation(total: &mut AdaptationReport, report: AdaptationReport) {
    total.subqueries_checked += report.subqueries_checked;
    total.boxes_split += report.boxes_split;
    total.keys_rehashed += report.keys_rehashed;
    total.extension_slots_added += report.extension_slots_added;
    total.rejuvenated_boxes += report.rejuvenated_boxes;
}

#[cfg(test)]
mod tests {
    use super::*;
    use aeris_types::{FilterConfig, SmallIntervals};
    use tempfile::tempdir;

    /// Minimal lossless order-preserving `i64` codec for local unit tests.
    struct TestI64Codec;

    impl KeyCodec for TestI64Codec {
        type Key = i64;

        fn encode_key(&self, key: &i64) -> AerisResult<u64> {
            Ok((*key as u64) ^ (1u64 << 63))
        }

        fn encode_point_query(&self, key: &i64) -> PointProjection {
            PointProjection::Encoded((*key as u64) ^ (1u64 << 63))
        }

        fn encode_range_query(&self, start: &i64, end: &i64) -> RangeProjection {
            if start > end {
                return RangeProjection::Bypass(BypassReason::InvertedRange);
            }
            RangeProjection::Exact((*start as u64) ^ (1u64 << 63), (*end as u64) ^ (1u64 << 63))
        }

        fn is_lossy(&self) -> bool {
            false
        }
    }

    /// Minimal lossy bucketed codec (`k >> 4`) where 16 distinct keys map to one `u64`.
    struct TestLossyShiftCodec;

    impl KeyCodec for TestLossyShiftCodec {
        type Key = u64;

        fn encode_key(&self, key: &u64) -> AerisResult<u64> {
            Ok(*key >> 4)
        }

        fn encode_point_query(&self, key: &u64) -> PointProjection {
            PointProjection::Encoded(*key >> 4)
        }

        fn encode_range_query(&self, start: &u64, end: &u64) -> RangeProjection {
            if start > end {
                return RangeProjection::Bypass(BypassReason::InvertedRange);
            }
            RangeProjection::Coarsened(*start >> 4, *end >> 4)
        }

        fn is_lossy(&self) -> bool {
            true
        }
    }

    /// Minimal multi-interval codec returning up to 2 disjoint intervals.
    struct TestMultiIntervalCodec;

    impl KeyCodec for TestMultiIntervalCodec {
        type Key = u64;

        fn encode_key(&self, key: &u64) -> AerisResult<u64> {
            Ok(*key)
        }

        fn encode_point_query(&self, key: &u64) -> PointProjection {
            PointProjection::Encoded(*key)
        }

        fn encode_range_query(&self, start: &u64, end: &u64) -> RangeProjection {
            if start > end {
                return RangeProjection::Bypass(BypassReason::InvertedRange);
            }
            let mut intervals = SmallIntervals::new();
            let _ = intervals.push(*start, *start);
            if end > start {
                let _ = intervals.push(*end, *end);
            }
            RangeProjection::MultiInterval(intervals)
        }

        fn is_lossy(&self) -> bool {
            false
        }
    }

    /// Minimal point-only unordered codec (like UUIDv4).
    struct TestUnorderedCodec;

    impl KeyCodec for TestUnorderedCodec {
        type Key = u64;

        fn encode_key(&self, key: &u64) -> AerisResult<u64> {
            Ok(key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        }

        fn encode_point_query(&self, key: &u64) -> PointProjection {
            PointProjection::Encoded(key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        }

        fn encode_range_query(&self, _start: &u64, _end: &u64) -> RangeProjection {
            RangeProjection::Bypass(BypassReason::UnorderedKeyType)
        }

        fn is_lossy(&self) -> bool {
            false
        }
    }

    fn test_sharding_config() -> ShardingConfig {
        let base = FilterConfig::new(8, 12, 32, 17, 1.0 / 256.0).expect("valid filter cfg");
        ShardingConfig::new(base).with_initial_shard_count(2)
    }

    #[test]
    fn subtract_stored_keys_handles_boundaries_and_overflow() {
        assert_eq!(subtract_stored_keys(0, 0, &[0]), Vec::<QueryRange>::new());
        assert_eq!(
            subtract_stored_keys(u64::MAX, u64::MAX, &[u64::MAX]),
            Vec::<QueryRange>::new()
        );
        assert_eq!(
            subtract_stored_keys(0, u64::MAX, &[0, u64::MAX]),
            vec![QueryRange::new(1, u64::MAX - 1).unwrap()]
        );
        assert_eq!(
            subtract_stored_keys(10, 20, &[5, 10, 11, 15, 15, 20, 25]),
            vec![
                QueryRange::new(12, 14).unwrap(),
                QueryRange::new(16, 19).unwrap(),
            ]
        );
        assert_eq!(
            subtract_stored_keys(10, 20, &[15]),
            vec![
                QueryRange::new(10, 14).unwrap(),
                QueryRange::new(16, 20).unwrap(),
            ]
        );
        assert_eq!(
            subtract_stored_keys(10, 20, &[]),
            vec![QueryRange::new(10, 20).unwrap()]
        );
    }

    #[test]
    fn config_rejects_zero_s_max() {
        assert!(TypedFilterConfig::new(0).validate().is_err());
        assert!(TypedFilterConfig::new(1).validate().is_ok());
        assert_eq!(
            TypedFilterConfig::default().max_subqueries_s_max,
            DEFAULT_MAX_SUBQUERIES_S_MAX
        );
    }

    #[test]
    fn lossless_typed_filter_round_trip_and_bypasses() {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            test_sharding_config(),
            TestI64Codec,
            TypedFilterConfig::new(4),
        )
        .unwrap();

        for k in [-100i64, -10, 0, 42, 1000] {
            filter.insert(&k).unwrap();
        }
        for k in [-100i64, -10, 0, 42, 1000] {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
        assert_eq!(
            filter.query_range(&-15, &5),
            TypedQueryOutcome::PossiblyPresent
        );
        assert_eq!(
            filter.query_range(&50, &10),
            TypedQueryOutcome::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            filter.query_optional_range(Some(&0), None),
            TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
        );
        // Span > 4 * 32 = 128 triggers MegaRange bypass.
        assert_eq!(
            filter.query_range(&-5000, &5000),
            TypedQueryOutcome::Bypass(BypassReason::MegaRange)
        );

        let metrics = filter.metrics();
        assert_eq!(metrics.bypass_count, 3);
        assert_eq!(metrics.mega_range_bypass_count, 1);
        filter.verify_all_invariants().unwrap();
    }

    #[test]
    fn lossy_adaptation_protects_colliding_stored_keys() {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            test_sharding_config(),
            TestLossyShiftCodec,
            TypedFilterConfig::default(),
        )
        .unwrap();

        // Insert key 16 (encodes to 1). Key 17 also encodes to 1 (lossy collision).
        filter.insert(&16).unwrap();
        assert_eq!(filter.query_point(&16), TypedQueryOutcome::PossiblyPresent);
        assert_eq!(filter.query_point(&17), TypedQueryOutcome::PossiblyPresent);

        // Adapting point query 17 MUST NOT suppress stored encoded key 1!
        let point_rep = filter.adapt_point(&17).unwrap();
        assert_eq!(point_rep.codec_collisions_skipped, 1);
        assert_eq!(point_rep.intervals_adapted, 0);
        assert_eq!(filter.query_point(&16), TypedQueryOutcome::PossiblyPresent);

        // Adapting range [17, 63] projects to u64 [1, 3]; key 1 is stored, so only [2, 3] adapts.
        let range_rep = filter.adapt_range(&17, &63).unwrap();
        assert_eq!(range_rep.codec_collisions_skipped, 1);
        assert_eq!(range_rep.intervals_adapted, 1);
        assert_eq!(filter.query_point(&16), TypedQueryOutcome::PossiblyPresent);
        assert!(filter.metrics().codec_collision_adapt_skips >= 2);
        filter.verify_all_invariants().unwrap();
    }

    #[test]
    fn multi_interval_and_unordered_point_adaptation_work() {
        let dir1 = tempdir().unwrap();
        let multi = TypedAerisFilter::open(
            dir1.path(),
            test_sharding_config(),
            TestMultiIntervalCodec,
            TypedFilterConfig::default(),
        )
        .unwrap();
        multi.insert(&500).unwrap();
        assert_eq!(
            multi.query_range(&10, &500),
            TypedQueryOutcome::PossiblyPresent
        );

        let dir2 = tempdir().unwrap();
        let unordered = TypedAerisFilter::open(
            dir2.path(),
            test_sharding_config(),
            TestUnorderedCodec,
            TypedFilterConfig::default(),
        )
        .unwrap();
        unordered.insert(&7).unwrap();
        assert_eq!(
            unordered.query_point(&7),
            TypedQueryOutcome::PossiblyPresent
        );
        assert_eq!(
            unordered.query_range(&1, &10),
            TypedQueryOutcome::Bypass(BypassReason::UnorderedKeyType)
        );
        let rep = unordered.adapt_point(&999_999).unwrap();
        assert_eq!(rep.bypassed, None);
        assert_eq!(rep.intervals_adapted, 1);
        assert_eq!(
            unordered.query_point(&7),
            TypedQueryOutcome::PossiblyPresent
        );
    }
}
