//! Lexicographical byte-slice shard boundary definitions ([`StringShardBounds`]),
//! exact successor computation ([`next_lexicographical_key`]), and range-clamping
//! helpers for [`super::StringShardedAerisFilter`].

use aeris_types::{compare_against_prefix_family, longest_common_prefix, AerisError, AerisResult};

/// Inclusive lexicographical byte-slice boundaries `[min_key, max_key]` owned by a
/// single shard in [`super::StringShardedAerisFilter`].
///
/// When `max_key` is `None`, the upper bound is unbounded (`+infinity` in `&[u8]`
/// lexicographical order). When `max_key` is `Some(max)`, every key `k` in this
/// shard satisfies `min_key <= k <= max` and MUST start with
/// `longest_common_prefix(&min_key, max)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StringShardBounds {
    /// Inclusive lower byte-slice boundary.
    pub min_key: Vec<u8>,
    /// Inclusive upper byte-slice boundary, or `None` if unbounded above.
    pub max_key: Option<Vec<u8>>,
}

impl StringShardBounds {
    /// Constructs and validates [`StringShardBounds`].
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `max_key` is `Some(max)` and
    /// `min_key > max`.
    pub fn new(min_key: Vec<u8>, max_key: Option<Vec<u8>>) -> AerisResult<Self> {
        if let Some(ref max) = max_key {
            if min_key.as_slice() > max.as_slice() {
                return Err(AerisError::InvalidConfig(
                    "StringShardBounds min_key must be <= max_key".to_string(),
                ));
            }
        }
        Ok(Self { min_key, max_key })
    }

    /// Returns `true` if `key` lies within `[min_key, max_key]` in lexicographical byte order.
    #[inline]
    #[must_use]
    pub fn contains(&self, key: &[u8]) -> bool {
        key >= self.min_key.as_slice() && self.max_key.as_deref().is_none_or(|max| key <= max)
    }

    /// Returns `true` if the closed byte-slice interval `[lo, hi]` intersects `[min_key, max_key]`.
    ///
    /// Returns `false` if `lo > hi`.
    #[inline]
    #[must_use]
    pub fn overlaps_range(&self, lo: &[u8], hi: &[u8]) -> bool {
        if lo > hi {
            return false;
        }
        hi >= self.min_key.as_slice() && self.max_key.as_deref().is_none_or(|max| lo <= max)
    }

    /// Returns `true` if at least one byte slice starting with `query_prefix` can lie
    /// inside `[min_key, max_key]`.
    #[inline]
    #[must_use]
    pub fn overlaps_prefix(&self, query_prefix: &[u8]) -> bool {
        if compare_against_prefix_family(&self.min_key, query_prefix) == std::cmp::Ordering::Greater
        {
            return false;
        }
        self.max_key
            .as_deref()
            .is_none_or(|max| query_prefix <= max)
    }

    /// Derives the immutable longest common byte prefix guaranteed to be shared by
    /// every key inside `[min_key, max_key]`.
    ///
    /// Returns an empty `Vec` when `max_key` is `None` (unbounded upper tail).
    #[must_use]
    pub fn derived_common_prefix(&self) -> Vec<u8> {
        match &self.max_key {
            Some(max) => longest_common_prefix(&self.min_key, max).to_vec(),
            None => Vec::new(),
        }
    }
}

/// Computes the exact immediate successor of `key` in `&[u8]` lexicographical order
/// by appending a single `0x00` byte.
///
/// # Mathematical Guarantee
/// No byte slice `x` exists such that `key < x < next_lexicographical_key(key)`,
/// guaranteeing contiguous zero-gap, zero-overlap shard boundaries.
#[must_use]
pub fn next_lexicographical_key(key: &[u8]) -> Vec<u8> {
    let mut next = Vec::with_capacity(key.len() + 1);
    next.extend_from_slice(key);
    next.push(0x00);
    next
}

/// Validates that `shard_bounds` is non-empty, non-inverted, strictly ascending,
/// non-overlapping, and contains no unbounded `max_key` before the final shard.
///
/// # Errors
/// Returns [`AerisError::InvalidConfig`] on the first invariant violation.
pub(super) fn validate_shard_bounds_list(shard_bounds: &[StringShardBounds]) -> AerisResult<()> {
    if shard_bounds.is_empty() {
        return Err(AerisError::InvalidConfig(
            "StringShardedAerisFilter requires at least one shard".to_string(),
        ));
    }
    for (idx, bounds) in shard_bounds.iter().enumerate() {
        if let Some(ref max) = bounds.max_key {
            if bounds.min_key.as_slice() > max.as_slice() {
                return Err(AerisError::InvalidConfig(format!(
                    "shard bounds at index {idx} have min_key > max_key"
                )));
            }
        }
        if idx > 0 {
            let prev = &shard_bounds[idx - 1];
            let Some(ref prev_max) = prev.max_key else {
                return Err(AerisError::InvalidConfig(format!(
                    "non-final shard at index {} cannot have unbounded max_key",
                    idx - 1
                )));
            };
            if prev_max.as_slice() >= bounds.min_key.as_slice() {
                return Err(AerisError::InvalidConfig(format!(
                    "shard bounds at indices {} and {idx} must be strictly ascending and non-overlapping",
                    idx - 1
                )));
            }
        }
    }
    Ok(())
}

/// Clamps `[lo, hi]` strictly to `bounds` with zero heap allocations.
#[inline]
pub(super) fn clamp_slice_range<'a>(
    lo: &'a [u8],
    hi: &'a [u8],
    bounds: &'a StringShardBounds,
) -> (&'a [u8], &'a [u8]) {
    let clamped_lo = if lo < bounds.min_key.as_slice() {
        bounds.min_key.as_slice()
    } else {
        lo
    };
    let clamped_hi = match bounds.max_key.as_deref() {
        Some(max) if hi > max => max,
        _ => hi,
    };
    (clamped_lo, clamped_hi)
}
