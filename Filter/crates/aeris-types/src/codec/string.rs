//! Order-preserving short `CHAR` / `VARCHAR` byte-slice codec wrapping [`ShardPrefixCodec`].
//!
//! Strips an optional immutable common prefix before packing up to 8 remaining suffix bytes
//! into a big-endian `u64`. Supports exact closed range predicates, SQL prefix predicates
//! (`WHERE col LIKE 'prefix%'`), and explicitly documents planner exclusion of substring
//! predicates (`WHERE col LIKE '%sub%'`) via [`BypassReason::PlannerExcludedType`].

#![forbid(unsafe_code)]

use crate::codec::{
    BypassReason, KeyCodec, PointProjection, RangeProjection, ShardPrefixCodec,
    ShardStringPointProjection, ShardStringRangeProjection, StringEncodingMode,
};
use crate::error::AerisResult;
use serde::{Deserialize, Serialize};

/// Order-preserving codec for short `CHAR(n)` and `VARCHAR` byte slices (`[u8]`), backed
/// by an immutable [`ShardPrefixCodec`].
///
/// # Lossy-Adaptation Safety
/// - `Varchar` mode is always lossy (`is_lossy() == true`) because strings longer than
///   `prefix.len() + 8` bytes or differing only by trailing `0x00` bytes collide.
/// - `FixedChar(width)` mode is lossless (`is_lossy() == false`) when
///   `width <= prefix.len() + 8`, and lossy otherwise.
///
/// # Hot-Path Allocation Guarantee
/// `encode_key`, `encode_point_query`, `encode_range_query`, and `encode_prefix_query`
/// perform zero heap allocations on the hot path.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShortStringCodec {
    inner: ShardPrefixCodec,
}

impl Default for ShortStringCodec {
    #[inline]
    fn default() -> Self {
        Self::varchar()
    }
}

impl ShortStringCodec {
    /// Creates a `VARCHAR` [`ShortStringCodec`] with an empty common prefix.
    #[must_use]
    pub fn varchar() -> Self {
        Self {
            inner: ShardPrefixCodec::varchar(Vec::new()),
        }
    }

    /// Creates a `VARCHAR` [`ShortStringCodec`] stripping the immutable byte `prefix`
    /// prior to big-endian 8-byte packing.
    #[must_use]
    pub fn varchar_with_prefix(prefix: impl Into<Vec<u8>>) -> Self {
        Self {
            inner: ShardPrefixCodec::varchar(prefix.into()),
        }
    }

    /// Creates a fixed-width `CHAR(width)` [`ShortStringCodec`] with an empty common prefix.
    #[must_use]
    pub fn fixed_char(width: usize) -> Self {
        Self {
            inner: ShardPrefixCodec::fixed_char(Vec::new(), width),
        }
    }

    /// Creates a fixed-width `CHAR(width)` [`ShortStringCodec`] stripping `prefix` prior
    /// to big-endian 8-byte packing.
    #[must_use]
    pub fn fixed_char_with_prefix(prefix: impl Into<Vec<u8>>, width: usize) -> Self {
        Self {
            inner: ShardPrefixCodec::fixed_char(prefix.into(), width),
        }
    }

    /// Wraps an existing [`ShardPrefixCodec`].
    #[inline]
    #[must_use]
    pub const fn from_shard_codec(inner: ShardPrefixCodec) -> Self {
        Self { inner }
    }

    /// Returns a reference to the underlying [`ShardPrefixCodec`].
    #[inline]
    #[must_use]
    pub const fn shard_codec(&self) -> &ShardPrefixCodec {
        &self.inner
    }

    /// Returns the immutable common prefix stripped from keys.
    #[inline]
    #[must_use]
    pub fn common_prefix(&self) -> &[u8] {
        self.inner.common_prefix()
    }

    /// Returns the configured [`StringEncodingMode`].
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> StringEncodingMode {
        self.inner.mode()
    }

    /// Projects a SQL prefix predicate (`WHERE col LIKE 'query_prefix%'`) into a
    /// conservative inclusive [`RangeProjection`] with zero heap allocation.
    ///
    /// - When the codec has an empty `common_prefix`, every `query_prefix` maps to a
    ///   non-empty interval `[pack_be_floor(query_prefix), pack_be_prefix_upper(query_prefix)]`.
    /// - When a non-empty `common_prefix` is configured and `query_prefix` is provably
    ///   disjoint from `common_prefix`, returns
    ///   [`RangeProjection::Bypass`]`(`[`BypassReason::OutOfDomain`]`)` (callers using
    ///   shard-level pruning via [`ShardPrefixCodec::project_prefix_query`] can observe
    ///   [`ShardStringRangeProjection::Empty`] directly).
    #[inline]
    #[must_use]
    pub fn encode_prefix_query(&self, query_prefix: &[u8]) -> RangeProjection {
        match self.inner.project_prefix_query(query_prefix) {
            ShardStringRangeProjection::Empty => RangeProjection::Bypass(BypassReason::OutOfDomain),
            ShardStringRangeProjection::Exact(lo, hi) => RangeProjection::Exact(lo, hi),
            ShardStringRangeProjection::Coarsened(lo, hi) => RangeProjection::Coarsened(lo, hi),
            ShardStringRangeProjection::Bypass(reason) => RangeProjection::Bypass(reason),
        }
    }

    /// Returns the mandatory planner bypass projection for SQL substring predicates
    /// (`WHERE col LIKE '%sub%'`), which cannot be represented as an order-preserving
    /// prefix range and are explicitly excluded by the Aeris query planner.
    #[inline]
    #[must_use]
    pub const fn encode_substring_query_bypass() -> RangeProjection {
        RangeProjection::Bypass(BypassReason::PlannerExcludedType)
    }
}

impl KeyCodec for ShortStringCodec {
    type Key = [u8];

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        self.inner.encode_shard_key(key)
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        match self.inner.project_point(key) {
            ShardStringPointProjection::Encoded(v) => PointProjection::Encoded(v),
            ShardStringPointProjection::OutsidePrefix => {
                PointProjection::Bypass(BypassReason::OutOfDomain)
            }
        }
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        match self.inner.project_range(start, end) {
            ShardStringRangeProjection::Empty => RangeProjection::Bypass(BypassReason::OutOfDomain),
            ShardStringRangeProjection::Exact(lo, hi) => RangeProjection::Exact(lo, hi),
            ShardStringRangeProjection::Coarsened(lo, hi) => RangeProjection::Coarsened(lo, hi),
            ShardStringRangeProjection::Bypass(reason) => RangeProjection::Bypass(reason),
        }
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        self.inner.is_lossy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_string_varchar_and_fixed_char_modes() {
        let vc = ShortStringCodec::varchar();
        assert!(vc.is_lossy());
        let a = vc.encode_key(b"apple").unwrap();
        let b = vc.encode_key(b"banana").unwrap();
        assert!(a < b);
        assert_eq!(
            vc.encode_range_query(b"apple", b"banana"),
            RangeProjection::Coarsened(a, b)
        );
        assert_eq!(
            vc.encode_range_query(b"banana", b"apple"),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );

        let fc = ShortStringCodec::fixed_char(4);
        assert!(!fc.is_lossy());
        assert!(fc.encode_key(b"abc").is_err());
        assert_eq!(
            fc.encode_point_query(b"abc"),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        let lo = fc.encode_key(b"AAAA").unwrap();
        let hi = fc.encode_key(b"ZZZZ").unwrap();
        assert_eq!(
            fc.encode_range_query(b"AAAA", b"ZZZZ"),
            RangeProjection::Exact(lo, hi)
        );

        // Prefix stripping extends lossless fixed_char capacity beyond 8 total bytes
        let fc_pref = ShortStringCodec::fixed_char_with_prefix(b"tenant-".to_vec(), 15);
        assert!(!fc_pref.is_lossy());
        assert!(fc_pref.encode_key(b"tenant-12345678").is_ok());
        assert!(fc_pref.encode_key(b"other--12345678").is_err());
    }

    #[test]
    fn short_string_prefix_and_substring_queries() {
        let vc = ShortStringCodec::varchar();
        let RangeProjection::Coarsened(lo, hi) = vc.encode_prefix_query(b"abc") else {
            panic!("expected Coarsened prefix projection");
        };
        let k1 = vc.encode_key(b"abc").unwrap();
        let k2 = vc.encode_key(b"abc\xff\xff\xff\xff\xff\xff").unwrap();
        assert!(lo <= k1 && k1 <= hi);
        assert!(lo <= k2 && k2 <= hi);

        let pref = ShortStringCodec::varchar_with_prefix(b"https://example.com/".to_vec());
        assert_eq!(
            pref.encode_prefix_query(b"http://other.com/"),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            ShortStringCodec::encode_substring_query_bypass(),
            RangeProjection::Bypass(BypassReason::PlannerExcludedType)
        );
    }
}
