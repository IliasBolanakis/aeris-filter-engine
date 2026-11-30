//! Concurrent range-sharded filter ([`StringShardedAerisFilter`]) for short
//! `CHAR` / `VARCHAR` byte-slice keys with **shard-local common-prefix stripping**.
//!
//! # Key Design Properties
//! - **Immutable Shard-Local Prefix Metadata:** Every string shard derives its
//!   immutable `common_prefix` once from its lexicographical [`StringShardBounds`]
//!   (`longest_common_prefix(min_key, max_key)` when `max_key` is finite, empty
//!   otherwise) and strips it before packing up to 8 suffix bytes into `u64`.
//!   On shared-prefix workloads (URLs, tenant IDs, hierarchical paths, SKU codes),
//!   this multiplies effective filter resolution without altering `aeris-core`.
//! - **Wait-Free RCU Queries:** `query_point`, `query_range`, `query_optional_range`,
//!   and `query_prefix` route over an immutable `StringRoutingSnapshot` published
//!   via [`EpochCell`] using `O(log S)` binary search with zero heap allocations
//!   and zero mutexes.
//! - **Zero Dropped Keys Across Splits & Merges:** Splitting a shard chooses the
//!   exact data-driven median raw key, narrows child bounds to `[min, split_key]`
//!   and `[next_lexicographical_key(split_key), max]`, derives longer-or-equal
//!   child common prefixes, and re-encodes every raw key before atomically swapping
//!   the routing snapshot. Merging two adjacent shards widens bounds to
//!   `[left.min, right.max]`, recomputes the merged common prefix, and re-encodes
//!   every raw key from both shards.
//! - **Zero False Negatives Under Truncation Collisions:** Per-shard encoded key
//!   reference counts prevent deleting a shared `u64` suffix while another live
//!   raw key maps to it, and `adapt_range` strictly enforces Lossy-Adaptation Safety.
//!
//! # Lock Ordering
//! 1. `StringShardedAerisFilter::topology_lock` (split/merge only; NEVER on normal reads/writes)
//! 2. `StringShardInstance::write_coordinator` (strict ascending `bounds.min_key` order)
//! 3. `StringShardInstance::raw_index` (`RwLock<RawKeyIndex>`, writers & topology only)
//! 4. `RcuAerisFilter` internal locks (`swap_lock` -> `ChunkLockTable` -> `filter` -> `reverse_map`)
//! 5. `FalsePositiveLog`

#![forbid(unsafe_code)]

mod bounds;
mod rebalance;
mod routing;
#[cfg(test)]
mod tests;

pub use bounds::{next_lexicographical_key, StringShardBounds};
pub use rebalance::{StringShardMergeReport, StringShardSplitReport};

use crate::epoch_cell::{current_thread_stripe_slot, EpochCell};
use crate::sharding::ShardingConfig;
use crate::typed_filter::{
    accumulate_adaptation, subtract_stored_keys, TypedFilterConfig, TypedFilterMetrics,
};
use aeris_types::{
    ceil_div_partition, AerisError, AerisResult, BypassReason, Epoch, FilterConfig, QueryRange,
    ShardId, ShardPrefixMetadata, ShardStringPointProjection, ShardStringRangeProjection,
    StringEncodingMode, TypedAdaptationReport, TypedQueryOutcome,
};
use bounds::{clamp_slice_range, validate_shard_bounds_list};
use parking_lot::Mutex;
use routing::{
    build_string_shard, current_unix_ms, find_stored_keys_in_shard, verify_string_shard_invariants,
    StringRoutingSnapshot, StringShardInstance,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tracing::info;

/// Concurrent range-sharded Aeris Range Filter for short `CHAR` / `VARCHAR` byte
/// keys with shard-local common-prefix stripping, wait-free RCU routing,
/// collision-safe deletes/adaptation, and lossless split/merge prefix recomputation.
pub struct StringShardedAerisFilter {
    root_dir: PathBuf,
    sharding_config: ShardingConfig,
    typed_config: TypedFilterConfig,
    mode: StringEncodingMode,
    routing: EpochCell<StringRoutingSnapshot>,
    /// Lock Level 1: serializes `split_shard` and `merge_adjacent_shards`.
    topology_lock: Mutex<()>,
    next_shard_id: AtomicU64,
    bypass_count: AtomicU64,
    mega_range_bypass_count: AtomicU64,
    codec_collision_adapt_skips: AtomicU64,
}

impl StringShardedAerisFilter {
    /// Opens a single-shard [`StringShardedAerisFilter`] covering `[b"", None]`
    /// (the entire lexicographical `&[u8]` key space).
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`], [`AerisError::StorageError`],
    /// [`AerisError::WalIoError`], or [`AerisError::InternalInvariant`] on failure.
    pub fn open(
        root_dir: impl AsRef<Path>,
        sharding_config: ShardingConfig,
        typed_config: TypedFilterConfig,
        mode: StringEncodingMode,
    ) -> AerisResult<Self> {
        let bounds = vec![StringShardBounds {
            min_key: Vec::new(),
            max_key: None,
        }];
        Self::open_bounded_shards(root_dir, sharding_config, typed_config, mode, bounds)
    }

    /// Opens a contiguous [`StringShardedAerisFilter`] partitioned at strictly
    /// ascending inclusive `split_boundaries`:
    /// `[b"", b_0]`, `[next(b_0), b_1]`, ..., `[next(b_{n-1}), None]`.
    ///
    /// Every shard except the unbounded upper tail immediately derives a common
    /// prefix from its finite `[min, max]` bounds.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `split_boundaries` is not strictly
    /// ascending or yields a shard count outside `[min_shards, max_shards]`.
    pub fn open_with_boundaries(
        root_dir: impl AsRef<Path>,
        sharding_config: ShardingConfig,
        typed_config: TypedFilterConfig,
        mode: StringEncodingMode,
        split_boundaries: &[&[u8]],
    ) -> AerisResult<Self> {
        let mut bounds = Vec::with_capacity(split_boundaries.len() + 1);
        let mut current_min = Vec::new();
        for (idx, &boundary) in split_boundaries.iter().enumerate() {
            if idx > 0 && boundary <= split_boundaries[idx - 1] {
                return Err(AerisError::InvalidConfig(
                    "split_boundaries must be strictly ascending".to_string(),
                ));
            }
            bounds.push(StringShardBounds::new(
                current_min,
                Some(boundary.to_vec()),
            )?);
            current_min = next_lexicographical_key(boundary);
        }
        bounds.push(StringShardBounds {
            min_key: current_min,
            max_key: None,
        });
        Self::open_bounded_shards(root_dir, sharding_config, typed_config, mode, bounds)
    }

    /// Opens a [`StringShardedAerisFilter`] with explicit non-overlapping, strictly
    /// ascending [`StringShardBounds`], permitting a finite `max_key` on the final
    /// shard so every shard can strip its common byte prefix immediately upon creation.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `shard_bounds` is empty, inverted,
    /// overlapping, unsorted, has an unbounded non-final shard, or violates
    /// `sharding_config` / `typed_config` invariants.
    pub fn open_bounded_shards(
        root_dir: impl AsRef<Path>,
        mut sharding_config: ShardingConfig,
        typed_config: TypedFilterConfig,
        mode: StringEncodingMode,
        shard_bounds: Vec<StringShardBounds>,
    ) -> AerisResult<Self> {
        typed_config.validate()?;
        validate_shard_bounds_list(&shard_bounds)?;
        sharding_config.initial_shard_count = shard_bounds.len();
        sharding_config.validate()?;

        let root_dir = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root_dir).map_err(|err| {
            AerisError::WalIoError(format!(
                "failed to create StringShardedAerisFilter root directory '{}': {err}",
                root_dir.display()
            ))
        })?;

        let mut shards = Vec::with_capacity(shard_bounds.len());
        let mut next_id = 0u64;
        for bounds in shard_bounds {
            let shard_id = next_id;
            next_id += 1;
            let shard = build_string_shard(
                &root_dir,
                &sharding_config,
                shard_id,
                bounds,
                mode,
                &sharding_config.base_filter_config,
                &[],
            )?;
            shards.push(Arc::new(shard));
        }

        let snapshot = StringRoutingSnapshot::new(shards)?;
        info!(
            root_dir = %root_dir.display(),
            shard_count = snapshot.shards.len(),
            ?mode,
            "opened StringShardedAerisFilter"
        );

        Ok(Self {
            root_dir,
            sharding_config,
            typed_config,
            mode,
            routing: EpochCell::new(snapshot),
            topology_lock: Mutex::new(()),
            next_shard_id: AtomicU64::new(next_id),
            bypass_count: AtomicU64::new(0),
            mega_range_bypass_count: AtomicU64::new(0),
            codec_collision_adapt_skips: AtomicU64::new(0),
        })
    }

    /// Returns the number of active string range shards.
    #[inline]
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.routing.with_ref(|snap| snap.shards.len())
    }

    /// Returns the current monotonic routing topology [`Epoch`].
    #[inline]
    #[must_use]
    pub fn routing_epoch(&self) -> Epoch {
        self.routing.epoch()
    }

    /// Returns the total count of distinct live raw byte keys across all active shards.
    #[must_use]
    pub fn total_raw_keys(&self) -> usize {
        self.routing.with_ref(|snap| {
            snap.shards
                .iter()
                .map(|s| s.raw_index.read().raw_keys.len())
                .sum()
        })
    }

    /// Returns immutable [`ShardPrefixMetadata`] for every active shard in ascending
    /// lexicographical order.
    #[must_use]
    pub fn shard_prefix_metadata(&self) -> Vec<ShardPrefixMetadata> {
        self.routing
            .with_ref(|snap| snap.shards.iter().map(|s| s.prefix_metadata()).collect())
    }

    /// Returns `(ShardId, StringShardBounds)` for all active shards in ascending
    /// lexicographical order.
    #[must_use]
    pub fn shard_bounds(&self) -> Vec<(ShardId, StringShardBounds)> {
        self.routing.with_ref(|snap| {
            snap.shards
                .iter()
                .map(|s| (s.shard_id, s.bounds.clone()))
                .collect()
        })
    }

    /// Returns the configured [`StringEncodingMode`].
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> StringEncodingMode {
        self.mode
    }

    /// Returns the active [`TypedFilterConfig`].
    #[inline]
    #[must_use]
    pub const fn typed_config(&self) -> &TypedFilterConfig {
        &self.typed_config
    }

    /// Returns the active [`ShardingConfig`].
    #[inline]
    #[must_use]
    pub const fn sharding_config(&self) -> &ShardingConfig {
        &self.sharding_config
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

    /// Inserts byte-slice `key` into its owning shard after stripping that shard's
    /// immutable common byte prefix, automatically retrying if the target shard
    /// retires during a concurrent split or merge.
    ///
    /// # Errors
    /// - Returns [`AerisError::EncodingError`] if `key` lies outside all configured
    ///   bounded shard ranges, violates `FixedChar(width)` length, or fails prefix stripping.
    /// - Propagates filter expansion or RocksDB storage errors.
    pub fn insert(&self, key: &[u8]) -> AerisResult<ShardId> {
        loop {
            let guard = crossbeam_epoch::pin();
            let snap = self.routing.load(&guard);
            let Some(shard) = snap.route_key(key) else {
                return Err(AerisError::EncodingError(
                    "string key lies outside configured shard bounds".to_string(),
                ));
            };
            let _write_guard = shard.write_coordinator.read();
            if shard.is_retired() {
                continue;
            }

            let encoded = shard.prefix_codec.encode_shard_key(key)?;
            let mut raw_index = shard.raw_index.write();
            if raw_index.raw_keys.contains(key) {
                return Ok(shard.shard_id);
            }

            let count = raw_index.encoded_counts.get(&encoded).copied().unwrap_or(0);
            if count == 0 {
                let _fp = shard.rcu_filter.insert_pinned(encoded, &guard)?;
            }
            raw_index.raw_keys.insert(key.to_vec());
            raw_index.encoded_counts.insert(encoded, count + 1);
            return Ok(shard.shard_id);
        }
    }

    /// Deletes byte-slice `key` from its owning shard, preserving Zero False Negatives
    /// under truncation collisions by removing the encoded `u64` from the underlying
    /// filter ONLY when no other live raw key in the shard encodes to that `u64`.
    ///
    /// Returns `Ok(true)` if `key` was present and removed, or `Ok(false)` if absent.
    ///
    /// # Errors
    /// Propagates prefix encoding or RocksDB storage errors.
    pub fn delete(&self, key: &[u8]) -> AerisResult<bool> {
        loop {
            let guard = crossbeam_epoch::pin();
            let snap = self.routing.load(&guard);
            let Some(shard) = snap.route_key(key) else {
                return Ok(false);
            };
            let _write_guard = shard.write_coordinator.read();
            if shard.is_retired() {
                continue;
            }

            let mut raw_index = shard.raw_index.write();
            if !raw_index.raw_keys.contains(key) {
                return Ok(false);
            }

            let encoded = shard.prefix_codec.encode_shard_key(key)?;
            let count = raw_index.encoded_counts.get(&encoded).copied().unwrap_or(0);
            if count <= 1 {
                let _ = shard.rcu_filter.delete_pinned(encoded, &guard)?;
                raw_index.encoded_counts.remove(&encoded);
            } else {
                raw_index.encoded_counts.insert(encoded, count - 1);
            }
            raw_index.raw_keys.remove(key);
            return Ok(true);
        }
    }

    /// Answers a point emptiness query (`WHERE col = key`) on the wait-free,
    /// zero-allocation RCU hot path.
    ///
    /// # Complexity
    /// `O(log S)` binary search + `O(1)` prefix strip + `O(1)` Quotient Filter probe,
    /// zero heap allocations.
    #[inline]
    #[must_use]
    pub fn query_point(&self, key: &[u8]) -> TypedQueryOutcome {
        let guard = crossbeam_epoch::pin();
        let snap = self.routing.load(&guard);
        let Some(shard) = snap.route_key(key) else {
            return TypedQueryOutcome::DefinitelyEmpty;
        };
        match shard.prefix_codec.project_point(key) {
            ShardStringPointProjection::OutsidePrefix => TypedQueryOutcome::DefinitelyEmpty,
            ShardStringPointProjection::Encoded(encoded) => {
                let slot = current_thread_stripe_slot();
                if shard
                    .rcu_filter
                    .query_point_pinned_with_slot(encoded, &guard, slot)
                {
                    TypedQueryOutcome::PossiblyPresent
                } else {
                    TypedQueryOutcome::DefinitelyEmpty
                }
            }
        }
    }

    /// Answers a closed lexicographical range emptiness query (`WHERE col BETWEEN lo AND hi`)
    /// across all overlapping shards on the wait-free, zero-allocation RCU hot path.
    ///
    /// Sums `ceil(L_i / 2^m)` across all overlapping shards against
    /// `typed_config.max_subqueries_s_max` before probing, returning
    /// [`TypedQueryOutcome::Bypass`]`(`[`BypassReason::MegaRange`]`)` if exceeded.
    #[must_use]
    pub fn query_range(&self, lo: &[u8], hi: &[u8]) -> TypedQueryOutcome {
        if lo > hi {
            self.record_bypass(BypassReason::InvertedRange);
            return TypedQueryOutcome::Bypass(BypassReason::InvertedRange);
        }

        let guard = crossbeam_epoch::pin();
        let snap = self.routing.load(&guard);
        let overlapping = snap.route_range(lo, hi);
        if overlapping.is_empty() {
            return TypedQueryOutcome::DefinitelyEmpty;
        }

        if let Some(reason) = self.check_overlapping_budget(overlapping, |shard| {
            let (clamped_lo, clamped_hi) = clamp_slice_range(lo, hi, &shard.bounds);
            shard.prefix_codec.project_range(clamped_lo, clamped_hi)
        }) {
            self.record_bypass(reason);
            return TypedQueryOutcome::Bypass(reason);
        }

        self.probe_overlapping(overlapping, &guard, |shard| {
            let (clamped_lo, clamped_hi) = clamp_slice_range(lo, hi, &shard.bounds);
            shard.prefix_codec.project_range(clamped_lo, clamped_hi)
        })
    }

    /// Answers an optional/possibly-unbounded lexicographical range predicate.
    ///
    /// One-sided or fully unbounded bounds return
    /// [`TypedQueryOutcome::Bypass`]`(`[`BypassReason::UnboundedPredicate`]`)`.
    #[inline]
    #[must_use]
    pub fn query_optional_range(&self, lo: Option<&[u8]>, hi: Option<&[u8]>) -> TypedQueryOutcome {
        match (lo, hi) {
            (Some(start), Some(end)) => self.query_range(start, end),
            _ => {
                self.record_bypass(BypassReason::UnboundedPredicate);
                TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
            }
        }
    }

    /// Answers a SQL prefix-match predicate (`WHERE col LIKE 'query_prefix%'`) on
    /// the wait-free, zero-allocation RCU hot path.
    ///
    /// Sums `ceil(L_i / 2^m)` across all overlapping shards against
    /// `typed_config.max_subqueries_s_max` before probing, cleanly bypassing overly
    /// broad prefixes with [`BypassReason::MegaRange`].
    #[must_use]
    pub fn query_prefix(&self, query_prefix: &[u8]) -> TypedQueryOutcome {
        let guard = crossbeam_epoch::pin();
        let snap = self.routing.load(&guard);
        let overlapping = snap.route_prefix(query_prefix);
        if overlapping.is_empty() {
            return TypedQueryOutcome::DefinitelyEmpty;
        }

        if let Some(reason) = self.check_overlapping_budget(overlapping, |shard| {
            shard.prefix_codec.project_prefix_query(query_prefix)
        }) {
            self.record_bypass(reason);
            return TypedQueryOutcome::Bypass(reason);
        }

        self.probe_overlapping(overlapping, &guard, |shard| {
            shard.prefix_codec.project_prefix_query(query_prefix)
        })
    }

    /// Monotonically adapts overlapping shards to a verified empty closed string range
    /// `[lo, hi]` while strictly enforcing **Lossy-Adaptation Safety**.
    ///
    /// For every overlapping shard whose codec is lossy or yields a coarsened suffix
    /// projection, colliding stored `u64` keys are located in `O(matched_boxes)` via
    /// `locate_matching_fingerprints` + `reverse_map.get_keys` and excluded before
    /// recording into `fp_log` or calling `rcu_filter.adapt`.
    ///
    /// # Errors
    /// Propagates Reverse Map, False Positive Log, or filter expansion errors.
    pub fn adapt_range(&self, lo: &[u8], hi: &[u8]) -> AerisResult<TypedAdaptationReport> {
        if lo > hi {
            return Ok(TypedAdaptationReport {
                bypassed: Some(BypassReason::InvertedRange),
                ..TypedAdaptationReport::default()
            });
        }

        let initial_bypass = {
            let guard = crossbeam_epoch::pin();
            let snap = self.routing.load(&guard);
            let overlapping = snap.route_range(lo, hi);
            self.check_overlapping_budget(overlapping, |shard| {
                let (clamped_lo, clamped_hi) = clamp_slice_range(lo, hi, &shard.bounds);
                shard.prefix_codec.project_range(clamped_lo, clamped_hi)
            })
        };
        if let Some(reason) = initial_bypass {
            return Ok(TypedAdaptationReport {
                bypassed: Some(reason),
                ..TypedAdaptationReport::default()
            });
        }

        let mut report = TypedAdaptationReport::default();
        let mut cursor_lo = lo.to_vec();

        loop {
            if cursor_lo.as_slice() > hi {
                break;
            }
            let guard = crossbeam_epoch::pin();
            let snap = self.routing.load(&guard);
            let Some(shard) = snap.first_overlapping_shard(&cursor_lo, hi) else {
                break;
            };
            let _write_guard = shard.write_coordinator.read();
            if shard.is_retired() {
                continue;
            }

            let (clamped_lo, clamped_hi) = clamp_slice_range(&cursor_lo, hi, &shard.bounds);
            let proj = shard.prefix_codec.project_range(clamped_lo, clamped_hi);
            match proj {
                ShardStringRangeProjection::Empty => {}
                ShardStringRangeProjection::Bypass(reason) => {
                    report.bypassed = Some(reason);
                    return Ok(report);
                }
                ShardStringRangeProjection::Exact(s, e)
                | ShardStringRangeProjection::Coarsened(s, e) => {
                    let u_range = QueryRange::new(s, e)?;
                    let lossy = shard.prefix_codec.is_lossy()
                        || matches!(proj, ShardStringRangeProjection::Coarsened(_, _));
                    self.adapt_shard_interval(shard, u_range, lossy, &mut report)?;
                }
            }

            match &shard.bounds.max_key {
                Some(max_key) if max_key.as_slice() < hi => {
                    cursor_lo = next_lexicographical_key(max_key);
                }
                _ => break,
            }
        }

        Ok(report)
    }

    /// Verifies routing invariants, derived shard prefix metadata, Quotient Filter
    /// invariants, raw-key/encoded-count consistency, Reverse Map completeness, and
    /// Zero False Negatives across all active string shards.
    ///
    /// # Errors
    /// Returns [`AerisError::InternalInvariant`] or [`AerisError::StorageError`] on failure.
    pub fn verify_all_invariants(&self) -> AerisResult<()> {
        let shards: Vec<Arc<StringShardInstance>> =
            self.routing.with_ref(|snap| -> AerisResult<_> {
                snap.verify_invariants()?;
                Ok(snap.shards.to_vec())
            })?;

        for shard in shards {
            verify_string_shard_invariants(&shard)?;
        }
        Ok(())
    }

    fn check_overlapping_budget(
        &self,
        overlapping: &[Arc<StringShardInstance>],
        project: impl Fn(&StringShardInstance) -> ShardStringRangeProjection,
    ) -> Option<BypassReason> {
        let active_m = self.sharding_config.base_filter_config.m;
        let s_max = u128::from(self.typed_config.max_subqueries_s_max);
        let mut total_subqueries = 0u128;

        for shard in overlapping {
            match project(shard) {
                ShardStringRangeProjection::Empty => {}
                ShardStringRangeProjection::Exact(s, e)
                | ShardStringRangeProjection::Coarsened(s, e) => {
                    total_subqueries =
                        total_subqueries.saturating_add(ceil_div_partition(s, e, active_m));
                    if total_subqueries > s_max {
                        return Some(BypassReason::MegaRange);
                    }
                }
                ShardStringRangeProjection::Bypass(reason) => return Some(reason),
            }
        }
        None
    }

    fn probe_overlapping(
        &self,
        overlapping: &[Arc<StringShardInstance>],
        guard: &crossbeam_epoch::Guard,
        project: impl Fn(&StringShardInstance) -> ShardStringRangeProjection,
    ) -> TypedQueryOutcome {
        let slot = current_thread_stripe_slot();
        for shard in overlapping {
            match project(shard) {
                ShardStringRangeProjection::Empty => {}
                ShardStringRangeProjection::Exact(s, e)
                | ShardStringRangeProjection::Coarsened(s, e) => {
                    if let Ok(range) = QueryRange::new(s, e) {
                        if shard
                            .rcu_filter
                            .query_range_pinned_with_slot(range, guard, slot)
                        {
                            return TypedQueryOutcome::PossiblyPresent;
                        }
                    }
                }
                ShardStringRangeProjection::Bypass(reason) => {
                    self.record_bypass(reason);
                    return TypedQueryOutcome::Bypass(reason);
                }
            }
        }
        TypedQueryOutcome::DefinitelyEmpty
    }

    fn adapt_shard_interval(
        &self,
        shard: &StringShardInstance,
        u_range: QueryRange,
        lossy: bool,
        report: &mut TypedAdaptationReport,
    ) -> AerisResult<()> {
        if !lossy {
            let _ = shard.fp_log.record(u_range, current_unix_ms())?;
            let sub = shard.rcu_filter.adapt(u_range)?;
            accumulate_adaptation(&mut report.filter_report, sub);
            report.intervals_adapted += 1;
            return Ok(());
        }

        let stored = find_stored_keys_in_shard(shard, u_range)?;
        if stored.is_empty() {
            let _ = shard.fp_log.record(u_range, current_unix_ms())?;
            let sub = shard.rcu_filter.adapt(u_range)?;
            accumulate_adaptation(&mut report.filter_report, sub);
            report.intervals_adapted += 1;
            return Ok(());
        }

        let skipped = stored.len();
        report.codec_collisions_skipped += skipped;
        self.codec_collision_adapt_skips
            .fetch_add(skipped as u64, Ordering::Relaxed);

        for gap in subtract_stored_keys(u_range.start(), u_range.end(), &stored) {
            let _ = shard.fp_log.record(gap, current_unix_ms())?;
            let sub = shard.rcu_filter.adapt(gap)?;
            accumulate_adaptation(&mut report.filter_report, sub);
            report.intervals_adapted += 1;
        }
        Ok(())
    }

    fn derived_child_filter_config(&self, parent_cfg: &FilterConfig) -> FilterConfig {
        let mut child_cfg = parent_cfg.clone();
        child_cfg.q = self.sharding_config.base_filter_config.q;
        child_cfg
    }

    #[inline]
    fn allocate_shard_id(&self) -> ShardId {
        self.next_shard_id.fetch_add(1, Ordering::AcqRel)
    }

    #[inline]
    fn record_bypass(&self, reason: BypassReason) {
        self.bypass_count.fetch_add(1, Ordering::Relaxed);
        if reason == BypassReason::MegaRange {
            self.mega_range_bypass_count.fetch_add(1, Ordering::Relaxed);
        }
    }
}
