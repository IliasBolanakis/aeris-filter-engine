//! Per-shard string state (`StringShardInstance`), wait-free RCU routing
//! snapshot (`StringRoutingSnapshot`), and persistent shard construction and
//! verification helpers for [`super::StringShardedAerisFilter`].

use super::bounds::StringShardBounds;
use crate::rcu_filter::RcuAerisFilter;
use crate::sharding::ShardingConfig;
use aeris_control::FalsePositiveLog;
use aeris_core::AerisFilter;
use aeris_storage::RocksDbReverseMap;
use aeris_types::{
    compare_against_prefix_family, AerisError, AerisResult, FilterConfig, Key, QueryRange,
    ReverseMapStore, ShardId, ShardPrefixCodec, ShardPrefixMetadata, StringEncodingMode,
    MAX_QUOTIENT_BITS,
};
use crossbeam_utils::CachePadded;
use parking_lot::RwLock;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Subdirectory name for each string shard's persistent [`RocksDbReverseMap`].
const STRING_SHARD_REVERSE_MAP_DIR: &str = "reverse_map";

/// Filename for each string shard's persistent [`FalsePositiveLog`].
const STRING_SHARD_FP_LOG_FILE: &str = "fp.log";

/// Per-shard authoritative raw byte-key set and `O(1)` encoded-`u64` reference
/// counts preserving zero false negatives under lossy truncation collisions.
pub(super) struct RawKeyIndex {
    pub(super) raw_keys: BTreeSet<Vec<u8>>,
    pub(super) encoded_counts: HashMap<Key, usize>,
}

impl RawKeyIndex {
    pub(super) fn from_raw_keys(
        raw_keys: &[Vec<u8>],
        codec: &ShardPrefixCodec,
    ) -> AerisResult<(Self, Vec<Key>)> {
        let mut set = BTreeSet::new();
        let mut counts: HashMap<Key, usize> = HashMap::with_capacity(raw_keys.len());
        for raw in raw_keys {
            if set.insert(raw.clone()) {
                let encoded = codec.encode_shard_key(raw)?;
                *counts.entry(encoded).or_insert(0) += 1;
            }
        }
        let mut unique_encoded: Vec<Key> = counts.keys().copied().collect();
        unique_encoded.sort_unstable();
        Ok((
            Self {
                raw_keys: set,
                encoded_counts: counts,
            },
            unique_encoded,
        ))
    }
}

/// Independent string range shard owning lexicographical [`StringShardBounds`], an
/// immutable [`ShardPrefixCodec`], an epoch-RCU [`RcuAerisFilter`], persistent
/// storage engines, and an authoritative raw key index for lossless split/merge
/// re-encoding and collision-safe deletes.
pub(super) struct StringShardInstance {
    pub(super) shard_id: ShardId,
    pub(super) bounds: StringShardBounds,
    pub(super) prefix_codec: ShardPrefixCodec,
    pub(super) rcu_filter: RcuAerisFilter,
    _reverse_map: Arc<RocksDbReverseMap>,
    pub(super) fp_log: Arc<FalsePositiveLog>,
    /// Lock Level 3: protects exact raw keys and encoded-`u64` collision counts.
    pub(super) raw_index: RwLock<RawKeyIndex>,
    /// Lock Level 2: coordinates concurrent mutations (`read()`) with exclusive
    /// split/merge quiescence (`write()`, ascending `bounds.min_key` order).
    pub(super) write_coordinator: CachePadded<RwLock<()>>,
    retired: CachePadded<AtomicBool>,
}

impl StringShardInstance {
    #[inline]
    pub(super) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
    }

    #[inline]
    pub(super) fn prefix_metadata(&self) -> ShardPrefixMetadata {
        ShardPrefixMetadata::new(self.shard_id, self.prefix_codec.common_prefix().to_vec())
    }
}

/// Immutable lexicographical routing snapshot published through [`crate::EpochCell`].
pub(super) struct StringRoutingSnapshot {
    pub(super) shards: Box<[Arc<StringShardInstance>]>,
}

impl StringRoutingSnapshot {
    pub(super) fn new(shards: Vec<Arc<StringShardInstance>>) -> AerisResult<Self> {
        let snap = Self {
            shards: shards.into_boxed_slice(),
        };
        snap.verify_invariants()?;
        Ok(snap)
    }

    /// Wait-free `O(log S)` zero-allocation lookup returning the unique shard whose
    /// [`StringShardBounds`] contains `key`, or `None` if `key` lies outside all shards.
    #[inline]
    pub(super) fn route_key(&self, key: &[u8]) -> Option<&Arc<StringShardInstance>> {
        let pos = self
            .shards
            .partition_point(|s| s.bounds.min_key.as_slice() <= key);
        let idx = pos.checked_sub(1)?;
        let shard = &self.shards[idx];
        shard.bounds.contains(key).then_some(shard)
    }

    /// Wait-free `O(log S)` zero-allocation lookup returning the exact contiguous slice
    /// of shards overlapping `[lo, hi]`.
    #[inline]
    pub(super) fn route_range(&self, lo: &[u8], hi: &[u8]) -> &[Arc<StringShardInstance>] {
        if lo > hi {
            return &[];
        }
        let start = self
            .shards
            .partition_point(|s| s.bounds.max_key.as_deref().is_some_and(|max| max < lo));
        let end = self
            .shards
            .partition_point(|s| s.bounds.min_key.as_slice() <= hi);
        if start >= end {
            &[]
        } else {
            &self.shards[start..end]
        }
    }

    /// Wait-free `O(log S)` zero-allocation lookup returning the first shard overlapping `[lo, hi]`.
    #[inline]
    pub(super) fn first_overlapping_shard(
        &self,
        lo: &[u8],
        hi: &[u8],
    ) -> Option<&Arc<StringShardInstance>> {
        self.route_range(lo, hi).first()
    }

    /// Wait-free `O(log S)` zero-allocation lookup returning the exact contiguous slice
    /// of shards that can contain strings beginning with `query_prefix`.
    #[inline]
    pub(super) fn route_prefix(&self, query_prefix: &[u8]) -> &[Arc<StringShardInstance>] {
        let start = self.shards.partition_point(|s| {
            s.bounds
                .max_key
                .as_deref()
                .is_some_and(|max| max < query_prefix)
        });
        let end = self.shards.partition_point(|s| {
            compare_against_prefix_family(&s.bounds.min_key, query_prefix)
                != std::cmp::Ordering::Greater
        });
        if start >= end {
            &[]
        } else {
            &self.shards[start..end]
        }
    }

    pub(super) fn find_shard_index(&self, shard_id: ShardId) -> Option<usize> {
        self.shards.iter().position(|s| s.shard_id == shard_id)
    }

    pub(super) fn verify_invariants(&self) -> AerisResult<()> {
        if self.shards.is_empty() {
            return Err(AerisError::InternalInvariant(
                "StringRoutingSnapshot contains zero shards".to_string(),
            ));
        }

        let mut seen_ids = HashSet::with_capacity(self.shards.len());
        for (idx, shard) in self.shards.iter().enumerate() {
            if !seen_ids.insert(shard.shard_id) {
                return Err(AerisError::InternalInvariant(format!(
                    "duplicate shard_id {} in StringRoutingSnapshot",
                    shard.shard_id
                )));
            }
            if shard.is_retired() {
                return Err(AerisError::InternalInvariant(format!(
                    "active StringRoutingSnapshot references retired shard {}",
                    shard.shard_id
                )));
            }
            if let Some(ref max) = shard.bounds.max_key {
                if shard.bounds.min_key.as_slice() > max.as_slice() {
                    return Err(AerisError::InternalInvariant(format!(
                        "string shard {} has inverted bounds",
                        shard.shard_id
                    )));
                }
            }
            if idx > 0 {
                let prev = &self.shards[idx - 1];
                let Some(ref prev_max) = prev.bounds.max_key else {
                    return Err(AerisError::InternalInvariant(format!(
                        "non-final string shard {} has unbounded max_key",
                        prev.shard_id
                    )));
                };
                if prev_max.as_slice() >= shard.bounds.min_key.as_slice() {
                    return Err(AerisError::InternalInvariant(format!(
                        "overlapping or unsorted string shards {} and {}",
                        prev.shard_id, shard.shard_id
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Builds a fresh persistent [`StringShardInstance`] at `<root_dir>/string_shard_<id>/`,
/// deriving its immutable [`ShardPrefixCodec`] from `bounds`, re-encoding `raw_keys`,
/// and bulk-loading the resulting `u64` suffixes with automatic expansion.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_string_shard(
    root_dir: &Path,
    config: &ShardingConfig,
    shard_id: ShardId,
    bounds: StringShardBounds,
    mode: StringEncodingMode,
    base_cfg: &FilterConfig,
    raw_keys: &[Vec<u8>],
) -> AerisResult<StringShardInstance> {
    let shard_dir = root_dir.join(format!("string_shard_{shard_id}"));
    fs::create_dir_all(&shard_dir).map_err(|err| {
        AerisError::WalIoError(format!(
            "failed to create string shard directory '{}': {err}",
            shard_dir.display()
        ))
    })?;

    let reverse_map = Arc::new(RocksDbReverseMap::open(
        shard_dir.join(STRING_SHARD_REVERSE_MAP_DIR),
        config.reverse_map_config.clone(),
    )?);
    let fp_log = Arc::new(FalsePositiveLog::open(
        shard_dir.join(STRING_SHARD_FP_LOG_FILE),
        config.fp_log_config,
    )?);

    let common_prefix = bounds.derived_common_prefix();
    let prefix_codec = ShardPrefixCodec::new(common_prefix, mode);
    let (raw_index, encoded_keys) = RawKeyIndex::from_raw_keys(raw_keys, &prefix_codec)?;
    let filter = bulk_load_with_auto_expand(base_cfg, &encoded_keys, reverse_map.as_ref())?;
    let rcu_filter = RcuAerisFilter::with_max_stripes(
        shard_id,
        filter,
        Arc::clone(&reverse_map) as Arc<dyn ReverseMapStore>,
        config.max_lock_stripes_per_shard,
    );

    Ok(StringShardInstance {
        shard_id,
        bounds,
        prefix_codec,
        rcu_filter,
        _reverse_map: reverse_map,
        fp_log,
        raw_index: RwLock::new(raw_index),
        write_coordinator: CachePadded::new(RwLock::new(())),
        retired: CachePadded::new(AtomicBool::new(false)),
    })
}

/// Bulk-loads `sorted_keys` into a new [`AerisFilter`], expanding `q -> q + 1`
/// automatically whenever [`AerisError::FilterFull`] occurs.
pub(super) fn bulk_load_with_auto_expand(
    base_cfg: &FilterConfig,
    sorted_keys: &[Key],
    reverse_map: &dyn ReverseMapStore,
) -> AerisResult<AerisFilter> {
    if sorted_keys.is_empty() {
        return AerisFilter::new(base_cfg.clone());
    }
    let mut cfg = base_cfg.clone();
    let mut expansions = 0u8;
    loop {
        match AerisFilter::bulk_load(cfg.clone(), sorted_keys, reverse_map) {
            Ok(filter) => return Ok(filter),
            Err(AerisError::FilterFull { .. }) if expansions < MAX_QUOTIENT_BITS => {
                cfg = cfg.expanded()?;
                expansions += 1;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Off-hot-path lookup returning all stored `u64` keys inside `range` for `shard`
/// in `O(matched_boxes)` Reverse Map point lookups (zero full Reverse Map scan).
pub(super) fn find_stored_keys_in_shard(
    shard: &StringShardInstance,
    range: QueryRange,
) -> AerisResult<Vec<Key>> {
    let matching_fps = shard.rcu_filter.locate_matching_fingerprints(range);
    if matching_fps.is_empty() {
        return Ok(Vec::new());
    }
    let reverse_map = shard.rcu_filter.active_reverse_map();
    let mut stored = Vec::new();
    for fp in &matching_fps {
        for key in reverse_map.get_keys(fp)? {
            if range.contains(key) {
                stored.push(key);
            }
        }
    }
    stored.sort_unstable();
    stored.dedup();
    Ok(stored)
}

/// Verifies prefix derivation, Quotient Filter integrity, `raw_index` consistency,
/// Reverse Map completeness, and Zero False Negatives for a single string shard.
pub(super) fn verify_string_shard_invariants(shard: &StringShardInstance) -> AerisResult<()> {
    let expected_prefix = shard.bounds.derived_common_prefix();
    if shard.prefix_codec.common_prefix() != expected_prefix.as_slice() {
        return Err(AerisError::InternalInvariant(format!(
            "string shard {} prefix_codec does not match derived bounds prefix",
            shard.shard_id
        )));
    }
    shard.rcu_filter.verify_invariants()?;

    let encoded_keys: Vec<Key> = {
        let raw_guard = shard.raw_index.read();
        let mut expected_counts: HashMap<Key, usize> =
            HashMap::with_capacity(raw_guard.encoded_counts.len());
        for raw in &raw_guard.raw_keys {
            if !shard.bounds.contains(raw) {
                return Err(AerisError::InternalInvariant(format!(
                    "string shard {} holds raw key outside its bounds",
                    shard.shard_id
                )));
            }
            let encoded = shard.prefix_codec.encode_shard_key(raw)?;
            *expected_counts.entry(encoded).or_insert(0) += 1;
        }
        if expected_counts != raw_guard.encoded_counts {
            return Err(AerisError::InternalInvariant(format!(
                "string shard {} encoded_counts diverged from raw_keys",
                shard.shard_id
            )));
        }
        expected_counts.keys().copied().collect()
    };

    let rev_keys: HashSet<Key> = shard
        .rcu_filter
        .active_reverse_map()
        .scan_all_keys()?
        .into_iter()
        .collect();
    for encoded in encoded_keys {
        if !rev_keys.contains(&encoded) {
            return Err(AerisError::InternalInvariant(format!(
                "string shard {} missing encoded key {encoded} in Reverse Map",
                shard.shard_id
            )));
        }
        if !shard.rcu_filter.query_point(encoded) {
            return Err(AerisError::InternalInvariant(format!(
                "string shard {} false negative on live encoded key {encoded}",
                shard.shard_id
            )));
        }
    }
    Ok(())
}

/// Returns current Unix timestamp in milliseconds for [`FalsePositiveLog`] entries.
#[inline]
pub(super) fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
