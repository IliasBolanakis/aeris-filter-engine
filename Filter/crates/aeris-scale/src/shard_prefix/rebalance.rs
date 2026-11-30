//! Dynamic string shard split and adjacent merge transitions with lossless
//! common-prefix recomputation for [`super::StringShardedAerisFilter`].

use super::bounds::{next_lexicographical_key, StringShardBounds};
use super::routing::{build_string_shard, StringRoutingSnapshot, StringShardInstance};
use super::StringShardedAerisFilter;
use crate::epoch_cell::try_reclaim_retired_epochs;
use aeris_types::{AerisError, AerisResult, Epoch, ShardId};
use std::sync::Arc;
use tracing::info;

/// Diagnostic report returned by [`StringShardedAerisFilter::split_shard`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringShardSplitReport {
    /// Identifier of the retired parent shard.
    pub old_shard_id: ShardId,
    /// Identifier of the newly created lower-half child shard `[min, split_key]`.
    pub left_shard_id: ShardId,
    /// Identifier of the newly created upper-half child shard `[next(split_key), max]`.
    pub right_shard_id: ShardId,
    /// Exact data-driven median raw byte key dividing the child shards.
    pub split_key: Vec<u8>,
    /// Common prefix stripped by the retired parent shard.
    pub old_prefix: Vec<u8>,
    /// Recomputed common prefix stripped by `left_shard_id` (`len >= old_prefix.len()`).
    pub left_prefix: Vec<u8>,
    /// Recomputed common prefix stripped by `right_shard_id` (`len >= old_prefix.len()`).
    pub right_prefix: Vec<u8>,
    /// Number of raw keys migrated and re-encoded into `left_shard_id`.
    pub left_keys: usize,
    /// Number of raw keys migrated and re-encoded into `right_shard_id`.
    pub right_keys: usize,
    /// Newly published monotonic routing topology [`Epoch`].
    pub new_routing_epoch: Epoch,
}

/// Diagnostic report returned by [`StringShardedAerisFilter::merge_adjacent_shards`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringShardMergeReport {
    /// Identifier of the retired lower adjacent shard.
    pub left_shard_id: ShardId,
    /// Identifier of the retired upper adjacent shard.
    pub right_shard_id: ShardId,
    /// Identifier of the newly created merged shard `[left.min, right.max]`.
    pub merged_shard_id: ShardId,
    /// Common prefix stripped by the retired left shard.
    pub left_prefix: Vec<u8>,
    /// Common prefix stripped by the retired right shard.
    pub right_prefix: Vec<u8>,
    /// Recomputed common prefix stripped by `merged_shard_id`.
    pub merged_prefix: Vec<u8>,
    /// Total raw keys consolidated and re-encoded into `merged_shard_id`.
    pub merged_keys: usize,
    /// Newly published monotonic routing topology [`Epoch`].
    pub new_routing_epoch: Epoch,
}

/// Resolved merge-pair snapshot context.
struct StringMergePairContext {
    left_idx: usize,
    old_shards: Vec<Arc<StringShardInstance>>,
    left: Arc<StringShardInstance>,
    right: Arc<StringShardInstance>,
}

/// Resolved split-target snapshot context.
struct StringSplitTarget {
    shard_idx: usize,
    old_shards: Vec<Arc<StringShardInstance>>,
    target: Arc<StringShardInstance>,
}

impl StringShardedAerisFilter {
    /// Splits `shard_id` at the exact data-driven median raw byte key into two
    /// contiguous child shards (`[min, split_key]` and `[next(split_key), max]`),
    /// deriving longer-or-equal common prefixes for both children, re-encoding ALL
    /// raw keys with zero dropped keys, and atomically publishing the replacement
    /// routing snapshot via [`crate::EpochCell::swap`].
    ///
    /// # Errors
    /// - Returns [`AerisError::ShardNotFound`] if `shard_id` is not active.
    /// - Returns [`AerisError::InvalidConfig`] if `max_shards` would be exceeded or
    ///   if `shard_id` holds fewer than 2 distinct raw keys.
    /// - Propagates RocksDB, filter, or FP log errors.
    pub fn split_shard(&self, shard_id: ShardId) -> AerisResult<StringShardSplitReport> {
        let _topo = self.topology_lock.lock();
        let StringSplitTarget {
            shard_idx,
            old_shards,
            target,
        } = self.lookup_split_target(shard_id)?;

        // Level 2 lock (exclusive): quiesce writers on `target` only.
        let write_guard = target.write_coordinator.write();
        if target.is_retired() {
            return Err(AerisError::ShardNotFound(shard_id));
        }

        let all_raw_keys: Vec<Vec<u8>> = {
            let raw_guard = target.raw_index.read();
            raw_guard.raw_keys.iter().cloned().collect()
        };
        if all_raw_keys.len() < 2 {
            return Err(AerisError::InvalidConfig(format!(
                "cannot split string shard {shard_id}: requires at least 2 distinct raw keys (found {})",
                all_raw_keys.len()
            )));
        }

        let mid_idx = (all_raw_keys.len() - 1) / 2;
        let split_key = all_raw_keys[mid_idx].clone();
        let right_min = next_lexicographical_key(&split_key);
        let left_bounds =
            StringShardBounds::new(target.bounds.min_key.clone(), Some(split_key.clone()))?;
        let right_bounds = StringShardBounds::new(right_min, target.bounds.max_key.clone())?;

        let old_prefix = target.prefix_codec.common_prefix().to_vec();
        let left_prefix = left_bounds.derived_common_prefix();
        let right_prefix = right_bounds.derived_common_prefix();

        let left_raw = &all_raw_keys[..=mid_idx];
        let right_raw = &all_raw_keys[(mid_idx + 1)..];
        let left_id = self.allocate_shard_id();
        let right_id = self.allocate_shard_id();
        let child_cfg = self.derived_child_filter_config(&target.rcu_filter.config());

        let left_shard = build_string_shard(
            &self.root_dir,
            &self.sharding_config,
            left_id,
            left_bounds,
            self.mode,
            &child_cfg,
            left_raw,
        )?;
        let right_shard = build_string_shard(
            &self.root_dir,
            &self.sharding_config,
            right_id,
            right_bounds,
            self.mode,
            &child_cfg,
            right_raw,
        )?;

        let mut new_shards = Vec::with_capacity(old_shards.len() + 1);
        new_shards.extend_from_slice(&old_shards[..shard_idx]);
        new_shards.push(Arc::new(left_shard));
        new_shards.push(Arc::new(right_shard));
        new_shards.extend_from_slice(&old_shards[shard_idx + 1..]);
        let new_snapshot = StringRoutingSnapshot::new(new_shards)?;

        let new_epoch = self.routing.swap(new_snapshot);
        target.mark_retired();
        drop(write_guard);
        drop(old_shards);
        drop(target);
        try_reclaim_retired_epochs();

        info!(
            shard_id,
            left_id,
            right_id,
            old_prefix_len = old_prefix.len(),
            left_prefix_len = left_prefix.len(),
            right_prefix_len = right_prefix.len(),
            left_keys = left_raw.len(),
            right_keys = right_raw.len(),
            epoch = new_epoch,
            "completed string shard split with prefix recomputation"
        );

        Ok(StringShardSplitReport {
            old_shard_id: shard_id,
            left_shard_id: left_id,
            right_shard_id: right_id,
            split_key,
            old_prefix,
            left_prefix,
            right_prefix,
            left_keys: left_raw.len(),
            right_keys: right_raw.len(),
            new_routing_epoch: new_epoch,
        })
    }

    /// Merges two adjacent shards (`left_id`, `right_id`) into a single consolidated
    /// shard `[left.min_key, right.max_key]`, recomputing the merged common prefix
    /// and re-encoding every raw key from both shards with zero dropped keys.
    ///
    /// Acquires `left.write_coordinator` before `right.write_coordinator` in strict
    /// ascending `bounds.min_key` order to guarantee deadlock freedom.
    ///
    /// # Errors
    /// - Returns [`AerisError::ShardNotFound`] if either shard is not active.
    /// - Returns [`AerisError::InvalidConfig`] if the shards are not adjacent in
    ///   `(left, right)` order or if merging would drop below `min_shards`.
    /// - Propagates RocksDB, filter, or FP log errors.
    pub fn merge_adjacent_shards(
        &self,
        left_id: ShardId,
        right_id: ShardId,
    ) -> AerisResult<StringShardMergeReport> {
        let _topo = self.topology_lock.lock();
        let StringMergePairContext {
            left_idx,
            old_shards,
            left,
            right,
        } = self.lookup_merge_pair(left_id, right_id)?;

        // Level 2 lock (exclusive): strictly ascending `bounds.min_key` order (`left` then `right`).
        let left_write = left.write_coordinator.write();
        let right_write = right.write_coordinator.write();
        if left.is_retired() {
            return Err(AerisError::ShardNotFound(left_id));
        }
        if right.is_retired() {
            return Err(AerisError::ShardNotFound(right_id));
        }

        let merged_bounds =
            StringShardBounds::new(left.bounds.min_key.clone(), right.bounds.max_key.clone())?;
        let left_prefix = left.prefix_codec.common_prefix().to_vec();
        let right_prefix = right.prefix_codec.common_prefix().to_vec();
        let merged_prefix = merged_bounds.derived_common_prefix();

        let merged_raw: Vec<Vec<u8>> = {
            let left_raw = left.raw_index.read();
            let right_raw = right.raw_index.read();
            let mut combined =
                Vec::with_capacity(left_raw.raw_keys.len() + right_raw.raw_keys.len());
            combined.extend(left_raw.raw_keys.iter().cloned());
            combined.extend(right_raw.raw_keys.iter().cloned());
            combined
        };

        let merged_id = self.allocate_shard_id();
        let child_cfg = self.derived_child_filter_config(&left.rcu_filter.config());
        let merged_shard = build_string_shard(
            &self.root_dir,
            &self.sharding_config,
            merged_id,
            merged_bounds,
            self.mode,
            &child_cfg,
            &merged_raw,
        )?;

        let mut new_shards = Vec::with_capacity(old_shards.len() - 1);
        new_shards.extend_from_slice(&old_shards[..left_idx]);
        new_shards.push(Arc::new(merged_shard));
        new_shards.extend_from_slice(&old_shards[left_idx + 2..]);
        let new_snapshot = StringRoutingSnapshot::new(new_shards)?;

        let new_epoch = self.routing.swap(new_snapshot);
        left.mark_retired();
        right.mark_retired();
        drop(right_write);
        drop(left_write);
        drop(old_shards);
        drop(right);
        drop(left);
        try_reclaim_retired_epochs();

        info!(
            left_id,
            right_id,
            merged_id,
            left_prefix_len = left_prefix.len(),
            right_prefix_len = right_prefix.len(),
            merged_prefix_len = merged_prefix.len(),
            merged_keys = merged_raw.len(),
            epoch = new_epoch,
            "completed adjacent string shard merge with prefix recomputation"
        );

        Ok(StringShardMergeReport {
            left_shard_id: left_id,
            right_shard_id: right_id,
            merged_shard_id: merged_id,
            left_prefix,
            right_prefix,
            merged_prefix,
            merged_keys: merged_raw.len(),
            new_routing_epoch: new_epoch,
        })
    }

    fn lookup_split_target(&self, shard_id: ShardId) -> AerisResult<StringSplitTarget> {
        let (shard_idx, old_shards, target) = self.routing.with_ref(|snap| {
            let idx = snap
                .find_shard_index(shard_id)
                .ok_or(AerisError::ShardNotFound(shard_id))?;
            Ok::<_, AerisError>((idx, snap.shards.to_vec(), Arc::clone(&snap.shards[idx])))
        })?;

        if old_shards.len() >= self.sharding_config.max_shards {
            return Err(AerisError::InvalidConfig(format!(
                "cannot split string shard {shard_id}: shard count {} already at max_shards {}",
                old_shards.len(),
                self.sharding_config.max_shards
            )));
        }
        Ok(StringSplitTarget {
            shard_idx,
            old_shards,
            target,
        })
    }

    fn lookup_merge_pair(
        &self,
        left_id: ShardId,
        right_id: ShardId,
    ) -> AerisResult<StringMergePairContext> {
        let (left_idx, old_shards, left, right) = self.routing.with_ref(|snap| {
            let l_idx = snap
                .find_shard_index(left_id)
                .ok_or(AerisError::ShardNotFound(left_id))?;
            let r_idx = snap
                .find_shard_index(right_id)
                .ok_or(AerisError::ShardNotFound(right_id))?;
            if l_idx + 1 != r_idx {
                return Err(AerisError::InvalidConfig(format!(
                    "string shards ({left_id}, {right_id}) are not adjacent in ascending key order"
                )));
            }
            Ok::<_, AerisError>((
                l_idx,
                snap.shards.to_vec(),
                Arc::clone(&snap.shards[l_idx]),
                Arc::clone(&snap.shards[r_idx]),
            ))
        })?;

        if old_shards.len() <= self.sharding_config.min_shards {
            return Err(AerisError::InvalidConfig(format!(
                "cannot merge string shards ({left_id}, {right_id}): shard count {} already at min_shards {}",
                old_shards.len(),
                self.sharding_config.min_shards
            )));
        }
        Ok(StringMergePairContext {
            left_idx,
            old_shards,
            left,
            right,
        })
    }
}
