//! Order-preserving multi-key-type codec contracts for the Aeris Range Filtering System.
//!
//! This module defines the shared, zero-allocation, zero-`unsafe` domain contracts
//! consumed across `aeris-types`, `aeris-core`, and `aeris-scale` to project SQL
//! `WHERE` key types onto `aeris-core`'s `u64`-monomorphized range filter without
//! altering the Data Plane hot path.
//!
//! # Core Invariants
//! 1. **Zero False Negatives (Order Preservation & Conservative Rounding):**
//!    For every [`KeyCodec`], every valid domain key `k` matching a closed query
//!    `[start, end]` MUST satisfy `encode_key(k) in I` for at least one projected
//!    `u64` interval `I`, unless the query returns [`RangeProjection::Bypass`].
//! 2. **Zero Heap Allocations on the Encoding Hot Path:**
//!    [`PointProjection`], [`RangeProjection`], and [`SmallIntervals`] are fixed-size,
//!    stack-only `Copy` values.
//! 3. **Lossy-Adaptation Safety:**
//!    Any codec where distinct domain keys can collide onto the same encoded `u64`
//!    MUST return `true` from [`KeyCodec::is_lossy`] so callers never suppress a
//!    real stored `u64` key or pollute the False Positive Log during `adapt()`.
//! 4. **Planner-Excluded Types:**
//!    Unbounded variable-length `TEXT`, `JSONB`, `BOOLEAN`, low-cardinality `ENUM`,
//!    and substring predicates (`LIKE '%sub%'`) are explicitly excluded from filter
//!    encoding and represented via [`BypassReason::PlannerExcludedType`].

#![forbid(unsafe_code)]

pub mod composite;
pub mod decimal;
pub mod float;
pub mod integer;
pub mod spatial;
pub mod string;
pub mod temporal;
pub mod uuid;

pub use composite::{CompositeCodec, CompositeKey};
pub use decimal::DecimalCodec;
pub use float::{F32QuantCodec, F64QuantCodec, FloatQuantConfig};
pub use integer::{
    decode_i16, decode_i32, decode_i64, encode_i16, encode_i32, encode_i64, I16Codec, I32Codec,
    I64Codec, U16Codec, U32Codec, U64Codec,
};
pub use spatial::{SpatialMortonCodec, SpatialPoint2D};
pub use string::ShortStringCodec;
pub use temporal::{recommended_shift_bits, DateCodec, TemporalUnit, TimestampCodec};
pub use uuid::{extract_timestamp_ms, SnowflakeCodec, UuidV4Codec, UuidV7Codec};

use crate::error::{AerisError, AerisResult};
use crate::range::ShardId;
use crate::telemetry::AdaptationReport;
use serde::de::{SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Ordering;
use std::fmt;

/// Maximum number of disjoint `u64` intervals held inline in [`SmallIntervals`].
///
/// Caps 2D Morton bounding-box decomposition at `K_max <= 4` intervals with zero
/// heap allocation.
pub const MAX_MULTI_INTERVALS: usize = 4;

/// Default maximum interval count `K_max` for 2D Morton bounding-box decomposition.
pub const DEFAULT_SPATIAL_K_MAX: u8 = MAX_MULTI_INTERVALS as u8;

/// Default planner mega-range subquery ceiling `S_max` (`ceil(L / P) > S_max` bypasses).
pub const DEFAULT_MAX_SUBQUERIES_S_MAX: u64 = 16;

/// Explicit reason why a typed query bypassed the Aeris Range Filter and must fall
/// back directly to the backing index or storage engine (preserving 0 False Negatives).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BypassReason {
    /// One-sided or fully unbounded SQL range predicate (`>= a`, `<= b`, or unbounded).
    UnboundedPredicate,
    /// Key type has no order-preserving projection (e.g., `UUIDv4` range query).
    UnorderedKeyType,
    /// Query endpoint was `NaN`, `+inf`, or `-inf`.
    NonFiniteFloat,
    /// Query endpoint fell outside the codec's configured finite domain or bit width.
    OutOfDomain,
    /// Composite `(eq_col, range_col)` range query had mismatched equality prefixes (`eq_lo != eq_hi`).
    CompositePrefixMismatch,
    /// 2D Morton bounding-box decomposition required more than `K_max` (`<= 4`) Z-order intervals.
    SpatialSplitLimitExceeded,
    /// Encoded range span exceeded the planner mega-range subquery guard (`ceil(L / P) > S_max`).
    MegaRange,
    /// Range query had inverted bounds (`start > end`).
    InvertedRange,
    /// Key type or predicate class is explicitly excluded by the SQL query planner
    /// (`TEXT`, `JSONB`, `BOOLEAN`, low-cardinality `ENUM`, or substring `LIKE '%sub%'`).
    PlannerExcludedType,
}

impl fmt::Display for BypassReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::UnboundedPredicate => "unbounded range predicate",
            Self::UnorderedKeyType => "unordered key type does not support range queries",
            Self::NonFiniteFloat => "non-finite floating-point endpoint (NaN or infinity)",
            Self::OutOfDomain => "query endpoint outside configured codec domain",
            Self::CompositePrefixMismatch => "composite key equality prefix mismatch",
            Self::SpatialSplitLimitExceeded => "2D spatial decomposition exceeded K_max intervals",
            Self::MegaRange => "encoded range exceeded mega-range subquery budget S_max",
            Self::InvertedRange => "inverted query range (start > end)",
            Self::PlannerExcludedType => "planner-excluded key type or substring predicate",
        };
        f.write_str(label)
    }
}

/// Zero-allocation projection result for a typed point query (`WHERE col = k`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PointProjection {
    /// Point key projected to an encoded 64-bit unsigned integer for filter lookup.
    Encoded(u64),
    /// Point query bypassed the filter and must fall back directly to storage.
    Bypass(BypassReason),
}

impl PointProjection {
    /// Returns the encoded `u64` key if this projection was not bypassed.
    #[inline]
    #[must_use]
    pub const fn encoded(self) -> Option<u64> {
        match self {
            Self::Encoded(k) => Some(k),
            Self::Bypass(_) => None,
        }
    }

    /// Returns `true` if this projection bypassed the filter.
    #[inline]
    #[must_use]
    pub const fn is_bypass(self) -> bool {
        matches!(self, Self::Bypass(_))
    }

    /// Returns the [`BypassReason`] if this projection was bypassed.
    #[inline]
    #[must_use]
    pub const fn bypass_reason(self) -> Option<BypassReason> {
        match self {
            Self::Encoded(_) => None,
            Self::Bypass(reason) => Some(reason),
        }
    }
}

/// Fixed-capacity stack array of up to `N` closed `u64` intervals `(start, end)`
/// with zero heap allocation.
///
/// # Invariants
/// - `self.len as usize <= N`.
/// - Every active entry `(start, end)` in `self.as_slice()` satisfies `start <= end`.
#[derive(Clone, Copy, Debug, Eq)]
pub struct SmallIntervals<const N: usize = MAX_MULTI_INTERVALS> {
    intervals: [(u64, u64); N],
    len: u8,
}

impl<const N: usize> PartialEq for SmallIntervals<N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> std::hash::Hash for SmallIntervals<N> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl<const N: usize> Default for SmallIntervals<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> SmallIntervals<N> {
    /// Creates an empty stack-allocated interval list.
    ///
    /// # Complexity
    /// `O(1)` time and `O(1)` stack space, zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            intervals: [(0, 0); N],
            len: 0,
        }
    }

    /// Creates a [`SmallIntervals`] containing a single validated closed interval `[start, end]`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidRange`] if `start > end` or
    /// [`AerisError::InvalidConfig`] if `N == 0`.
    #[inline]
    pub fn single(start: u64, end: u64) -> AerisResult<Self> {
        let mut out = Self::new();
        out.push(start, end)?;
        Ok(out)
    }

    /// Appends a validated closed interval `[start, end]` to the inline buffer.
    ///
    /// # Errors
    /// - Returns [`AerisError::InvalidRange`] if `start > end`.
    /// - Returns [`AerisError::InvalidConfig`] if the buffer is already at capacity `N`.
    #[inline]
    pub fn push(&mut self, start: u64, end: u64) -> AerisResult<()> {
        if start > end {
            return Err(AerisError::InvalidRange { start, end });
        }
        let idx = self.len as usize;
        if idx >= N || idx >= u8::MAX as usize {
            return Err(AerisError::InvalidConfig(format!(
                "SmallIntervals capacity ({N}) exceeded"
            )));
        }
        self.intervals[idx] = (start, end);
        self.len += 1;
        Ok(())
    }

    /// Returns the active slice of stored `(start, end)` intervals.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[(u64, u64)] {
        &self.intervals[..self.len as usize]
    }

    /// Returns a mutable slice of stored `(start, end)` intervals.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [(u64, u64)] {
        &mut self.intervals[..self.len as usize]
    }

    /// Returns the number of active intervals (`<= N`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if no intervals are stored.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the compile-time maximum interval capacity `N`.
    #[inline]
    #[must_use]
    pub const fn capacity() -> usize {
        N
    }

    /// Returns a zero-allocation iterator over the active `(start, end)` intervals.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, (u64, u64)> {
        self.as_slice().iter()
    }

    /// Sorts stored intervals by `(start, end)` and coalesces touching or overlapping
    /// intervals (`prev.end + 1 >= next.start`) in place with zero heap allocation.
    pub fn sort_and_coalesce(&mut self) {
        let count = self.len as usize;
        if count <= 1 {
            return;
        }
        self.intervals[..count].sort_unstable();
        let mut write = 0usize;
        for read in 1..count {
            let (cur_start, cur_end) = self.intervals[write];
            let (next_start, next_end) = self.intervals[read];
            if cur_end.saturating_add(1) >= next_start {
                self.intervals[write] = (cur_start, cur_end.max(next_end));
            } else {
                write += 1;
                self.intervals[write] = (next_start, next_end);
            }
        }
        self.len = (write + 1) as u8;
    }

    /// Computes the summed planner subquery estimate `sum_i ceil(L_i / 2^m)` across
    /// all active intervals using overflow-free `u128` arithmetic.
    #[inline]
    #[must_use]
    pub fn estimated_subqueries(&self, m: u8) -> u128 {
        let mut total = 0u128;
        for &(start, end) in self.as_slice() {
            total = total.saturating_add(ceil_div_partition(start, end, m));
        }
        total
    }
}

impl<const N: usize> Serialize for SmallIntervals<N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let slice = self.as_slice();
        let mut seq = serializer.serialize_seq(Some(slice.len()))?;
        for &pair in slice {
            seq.serialize_element(&pair)?;
        }
        seq.end()
    }
}

impl<'de, const N: usize> Deserialize<'de> for SmallIntervals<N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SmallIntervalsVisitor<const M: usize>;

        impl<'de, const M: usize> Visitor<'de> for SmallIntervalsVisitor<M> {
            type Value = SmallIntervals<M>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "a sequence of at most {M} closed (u64, u64) intervals"
                )
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = SmallIntervals::<M>::new();
                while let Some((start, end)) = seq.next_element::<(u64, u64)>()? {
                    out.push(start, end).map_err(serde::de::Error::custom)?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_seq(SmallIntervalsVisitor::<N>)
    }
}

/// Computes `ceil(L / P)` where `L = end - start + 1` and `P = 2^m` (`m <= 63`),
/// using overflow-free `u128` arithmetic.
#[inline]
#[must_use]
pub const fn ceil_div_partition(start: u64, end: u64, m: u8) -> u128 {
    if start > end {
        return 0;
    }
    let len = (end as u128) - (start as u128) + 1;
    let shift = if m > 63 { 63 } else { m };
    let p = 1u128 << (shift as u32);
    len.div_ceil(p)
}

/// Zero-allocation projection result for a typed SQL range query (`WHERE col BETWEEN a AND b`).
///
/// # Variants & Rounding Semantics
/// - [`RangeProjection::Exact`]: Order-preserving 1-to-1 bijection onto `[start, end]`.
/// - [`RangeProjection::Coarsened`]: Conservative inclusive projection `[floor(enc(a)), ceil(enc(b))]`
///   from a lossy codec (e.g., right-shifted timestamps, quantized floats, truncated strings,
///   or `UUIDv7` ms extraction).
/// - [`RangeProjection::MultiInterval`]: Up to `4` stack-allocated disjoint `u64` intervals
///   (e.g., 2D Morton bounding-box decomposition).
/// - [`RangeProjection::Bypass`]: Planner bypass instructing the caller to query storage
///   directly with zero false negatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RangeProjection {
    /// Lossless order-preserving single closed `u64` interval `[start, end]`.
    Exact(u64, u64),
    /// Lossy conservative inclusive single closed `u64` interval `[start, end]`.
    Coarsened(u64, u64),
    /// Up to 4 stack-allocated disjoint closed `u64` intervals (zero heap allocation).
    MultiInterval(SmallIntervals<MAX_MULTI_INTERVALS>),
    /// Query bypassed the filter; caller must fall back directly to backing storage.
    Bypass(BypassReason),
}

impl RangeProjection {
    /// Returns `true` if this projection bypassed the filter.
    #[inline]
    #[must_use]
    pub const fn is_bypass(&self) -> bool {
        matches!(self, Self::Bypass(_))
    }

    /// Returns the [`BypassReason`] if this projection was bypassed.
    #[inline]
    #[must_use]
    pub const fn bypass_reason(&self) -> Option<BypassReason> {
        match *self {
            Self::Bypass(reason) => Some(reason),
            _ => None,
        }
    }

    /// Returns `true` if this projection was produced by a lossy coarsening/truncation step.
    #[inline]
    #[must_use]
    pub const fn is_lossy_projection(&self) -> bool {
        matches!(self, Self::Coarsened(_, _))
    }

    /// Returns the total planner subquery estimate `sum_i ceil(L_i / 2^m)` for this
    /// projection, or `None` if already bypassed.
    #[inline]
    #[must_use]
    pub fn estimated_subqueries(&self, m: u8) -> Option<u128> {
        match *self {
            Self::Exact(start, end) | Self::Coarsened(start, end) => {
                Some(ceil_div_partition(start, end, m))
            }
            Self::MultiInterval(ref intervals) => Some(intervals.estimated_subqueries(m)),
            Self::Bypass(_) => None,
        }
    }

    /// Returns `true` if the projected range exceeds the mega-range subquery ceiling
    /// `ceil(L / P) > s_max` for partition bit width `m = log2(P)`.
    #[inline]
    #[must_use]
    pub fn exceeds_mega_range(&self, m: u8, s_max: u64) -> bool {
        self.estimated_subqueries(m)
            .is_some_and(|est| est > u128::from(s_max))
    }
}

/// Outcome of probing a typed filter (`TypedAerisFilter` or `StringShardedAerisFilter`).
///
/// # Zero False Negatives Invariant
/// [`TypedQueryOutcome::DefinitelyEmpty`] is returned ONLY when every projected
/// interval returned `false` from `aeris-core` (or the shard prefix proved disjoint).
/// Both [`TypedQueryOutcome::PossiblyPresent`] and [`TypedQueryOutcome::Bypass`]
/// cause [`TypedQueryOutcome::may_contain`] to return `true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypedQueryOutcome {
    /// Filter proved no stored key matches the query predicate.
    DefinitelyEmpty,
    /// Filter could not exclude the query; caller must check the backing store.
    PossiblyPresent,
    /// Query bypassed the filter for an explicit planner/codec reason; caller must
    /// check the backing store directly.
    Bypass(BypassReason),
}

impl TypedQueryOutcome {
    /// Returns `true` if the caller must consult the backing store (`PossiblyPresent` or `Bypass`),
    /// or `false` if the query is provably empty (`DefinitelyEmpty`).
    #[inline]
    #[must_use]
    pub const fn may_contain(self) -> bool {
        !matches!(self, Self::DefinitelyEmpty)
    }

    /// Returns `true` if the filter bypassed this query.
    #[inline]
    #[must_use]
    pub const fn is_bypass(self) -> bool {
        matches!(self, Self::Bypass(_))
    }

    /// Returns the [`BypassReason`] if this query bypassed the filter.
    #[inline]
    #[must_use]
    pub const fn bypass_reason(self) -> Option<BypassReason> {
        match self {
            Self::Bypass(reason) => Some(reason),
            _ => None,
        }
    }
}

/// Diagnostic summary returned when adapting a typed filter to a verified empty query.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedAdaptationReport {
    /// Underlying `aeris-core` adaptation metrics summed across adapted empty `u64` intervals.
    pub filter_report: AdaptationReport,
    /// Number of stored `u64` keys discovered inside the projected query range due to
    /// lossy codec coarsening/truncation collisions (explicitly protected from suppression).
    pub codec_collisions_skipped: usize,
    /// Number of genuinely empty `u64` sub-intervals submitted to `aeris-core::adapt`.
    pub intervals_adapted: usize,
    /// Set to `Some(reason)` if the query projection itself bypassed the filter.
    pub bypassed: Option<BypassReason>,
}

/// Pure, stateless or immutable-config order-preserving key codec contract mapping
/// SQL domain keys onto `aeris-core`'s 64-bit unsigned integer key space.
///
/// # Mathematical Guarantees
/// - **Monotonicity / Zero False Negatives:** For every pair of domain keys `a <= b`
///   in the codec's ordered domain, `encode_key(a) <= encode_key(b)` (for single-interval
///   ordered codecs), and for every valid key `k` matching range `[start, end]`,
///   `encode_key(k)` lies within the union of intervals returned by
///   [`KeyCodec::encode_range_query`] (unless bypassed).
/// - **Lossy-Adaptation Safety:** [`KeyCodec::is_lossy`] MUST return `true` whenever
///   two distinct valid domain keys can map to the same encoded `u64`.
pub trait KeyCodec: Send + Sync {
    /// Domain key type accepted by reference (may be unsized, e.g. `[u8]`).
    type Key: ?Sized;

    /// Encodes a single domain key into its canonical 64-bit unsigned integer key.
    ///
    /// # Errors
    /// Returns [`AerisError::EncodingError`] or [`AerisError::InvalidConfig`] if `key`
    /// violates codec domain bounds (e.g., `NaN`, out-of-domain float, decimal overflow,
    /// or composite bit-width overflow).
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64>;

    /// Projects a point query (`WHERE col = key`) into a [`PointProjection`].
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection;

    /// Projects a closed inclusive range query (`WHERE col BETWEEN start AND end`)
    /// into a zero-allocation [`RangeProjection`].
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection;

    /// Projects an optional/possibly-unbounded SQL range predicate (`>= start`, `<= end`,
    /// `BETWEEN start AND end`, or unbounded) into a [`RangeProjection`].
    ///
    /// One-sided or fully unbounded predicates return
    /// [`RangeProjection::Bypass`]`(`[`BypassReason::UnboundedPredicate`]`)`.
    #[inline]
    fn encode_optional_range_query(
        &self,
        start: Option<&Self::Key>,
        end: Option<&Self::Key>,
    ) -> RangeProjection {
        match (start, end) {
            (Some(lo), Some(hi)) => self.encode_range_query(lo, hi),
            _ => RangeProjection::Bypass(BypassReason::UnboundedPredicate),
        }
    }

    /// Returns `true` if distinct valid domain keys may map to the same encoded `u64`.
    fn is_lossy(&self) -> bool;
}

/// Zero-sized strategy trait abstracting 2D Morton (Z-order) bit interleaving and
/// deinterleaving so `aeris-types` stays `unsafe`-free while `aeris-core::simd`
/// supplies a hardware BMI2 `PDEP`/`PEXT` implementation.
pub trait MortonInterleaver: Copy + Clone + Default + Send + Sync + 'static {
    /// Interleaves 32-bit `(x, y)` coordinates into a 64-bit Morton (Z-order) code
    /// where `x` occupies even bits (`0, 2, ..., 62`) and `y` occupies odd bits (`1, 3, ..., 63`).
    fn interleave(x: u32, y: u32) -> u64;

    /// Deinterleaves a 64-bit Morton (Z-order) code back into `(x, y)`.
    fn deinterleave(z: u64) -> (u32, u32);
}

/// Portable, branchless, zero-`unsafe` scalar 2D Morton interleaver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ScalarMortonInterleaver;

impl ScalarMortonInterleaver {
    /// Spreads the 32 bits of `v` into the even bit positions (`0, 2, ..., 62`) of a `u64`.
    #[inline]
    #[must_use]
    pub const fn part1by1(v: u32) -> u64 {
        let mut x = v as u64;
        x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
        x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
        x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | (x << 2)) & 0x3333_3333_3333_3333;
        (x | (x << 1)) & 0x5555_5555_5555_5555
    }

    /// Compacts the even bit positions (`0, 2, ..., 62`) of `v` back into a `u32`.
    #[inline]
    #[must_use]
    pub const fn compact1by1(mut x: u64) -> u32 {
        x &= 0x5555_5555_5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
        x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
        x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
        ((x | (x >> 16)) & 0x0000_0000_FFFF_FFFF) as u32
    }

    /// Portable `const fn` 2D Morton interleave (`x` in even bits, `y` in odd bits).
    #[inline]
    #[must_use]
    pub const fn interleave_const(x: u32, y: u32) -> u64 {
        Self::part1by1(x) | (Self::part1by1(y) << 1)
    }

    /// Portable `const fn` 2D Morton deinterleave returning `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn deinterleave_const(z: u64) -> (u32, u32) {
        (Self::compact1by1(z), Self::compact1by1(z >> 1))
    }
}

impl MortonInterleaver for ScalarMortonInterleaver {
    #[inline]
    fn interleave(x: u32, y: u32) -> u64 {
        Self::interleave_const(x, y)
    }

    #[inline]
    fn deinterleave(z: u64) -> (u32, u32) {
        Self::deinterleave_const(z)
    }
}

/// Encoding mode for short `CHAR` / `VARCHAR` byte slices after optional common-prefix stripping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StringEncodingMode {
    /// Variable-length `VARCHAR`: strings longer than 8 post-prefix bytes or differing only
    /// by trailing `0x00` bytes collide, so the codec is lossy (`is_lossy() == true`).
    Varchar,
    /// Fixed-length `CHAR(n)` where every stored key has exact byte length `n`.
    /// Lossless (`is_lossy() == false`) when `n <= prefix.len() + 8`, lossy otherwise.
    FixedChar(usize),
}

/// Immutable shard-level byte-prefix metadata stored once per string shard in `aeris-scale`.
///
/// # Invariant
/// Every key stored in `shard_id` MUST start with `common_prefix`. When a shard splits,
/// each child recomputes a longer or equal `common_prefix` from its narrower lexicographic
/// bounds; when two adjacent shards merge, the merged shard recomputes
/// `longest_common_prefix(left.common_prefix, right.common_prefix)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardPrefixMetadata {
    /// Owning shard identifier.
    pub shard_id: ShardId,
    /// Immutable common byte prefix stripped from every key stored in this shard.
    pub common_prefix: Vec<u8>,
}

impl ShardPrefixMetadata {
    /// Constructs a new [`ShardPrefixMetadata`] for `shard_id`.
    #[must_use]
    pub fn new(shard_id: ShardId, common_prefix: Vec<u8>) -> Self {
        Self {
            shard_id,
            common_prefix,
        }
    }

    /// Returns the immutable common byte prefix slice.
    #[inline]
    #[must_use]
    pub fn prefix(&self) -> &[u8] {
        &self.common_prefix
    }
}

/// Result of projecting a byte-slice point query against a shard's [`ShardPrefixCodec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShardStringPointProjection {
    /// Query key matched the shard's common prefix and encoded to the given `u64` suffix.
    Encoded(u64),
    /// Query key does not start with the shard's common prefix, so the shard is provably empty.
    OutsidePrefix,
}

/// Result of projecting a closed byte-slice range `[lo, hi]` against a shard's [`ShardPrefixCodec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShardStringRangeProjection {
    /// Query range is provably disjoint from all strings starting with this shard's common prefix.
    Empty,
    /// Lossless single closed `u64` interval inside the shard's stripped suffix space.
    Exact(u64, u64),
    /// Conservative inclusive single closed `u64` interval inside the shard's stripped suffix space.
    Coarsened(u64, u64),
    /// Query could not be projected (e.g., inverted bounds) and bypassed the filter.
    Bypass(BypassReason),
}

/// Computes the longest common byte prefix shared by `a` and `b`.
///
/// # Complexity
/// `O(min(a.len(), b.len()))` time, `O(1)` auxiliary space.
#[inline]
#[must_use]
pub fn longest_common_prefix<'a>(a: &'a [u8], b: &[u8]) -> &'a [u8] {
    let len = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
    &a[..len]
}

/// Computes the longest common byte prefix across a slice of byte keys.
///
/// Returns an empty `Vec` if `keys` is empty.
#[must_use]
pub fn longest_common_prefix_slice(keys: &[&[u8]]) -> Vec<u8> {
    let Some((&first, rest)) = keys.split_first() else {
        return Vec::new();
    };
    let mut prefix = first;
    for &key in rest {
        prefix = longest_common_prefix(prefix, key);
        if prefix.is_empty() {
            break;
        }
    }
    prefix.to_vec()
}

/// Packs the first up to 8 bytes of `bytes` into a big-endian `u64`, zero-padding
/// missing trailing bytes on the right (exact floor projection).
///
/// # Monotonicity Guarantee
/// For any two byte slices `a <= b` in standard lexicographical byte order,
/// `pack_be_floor(a) <= pack_be_floor(b)` holds unconditionally (including empty
/// slices, embedded NUL bytes, non-ASCII bytes, and slices longer than 8 bytes).
///
/// # Complexity
/// `O(1)` time and `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub fn pack_be_floor(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}

/// Packs a byte prefix into its conservative inclusive upper bound in `u64` space
/// by padding remaining trailing bytes (< 8) with `0xFF`.
///
/// Used for SQL prefix predicates (`WHERE col LIKE 'prefix%'`): every string starting
/// with `prefix` encodes via [`pack_be_floor`] into `[pack_be_floor(prefix), pack_be_prefix_upper(prefix)]`.
///
/// # Complexity
/// `O(1)` time and `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub fn pack_be_prefix_upper(prefix: &[u8]) -> u64 {
    let mut buf = [0xFFu8; 8];
    let n = prefix.len().min(8);
    buf[..n].copy_from_slice(&prefix[..n]);
    u64::from_be_bytes(buf)
}

/// Compares an arbitrary byte slice `bound` against the full lexicographical set of
/// all strings that begin with `prefix`:
/// - `Ordering::Less`: `bound < prefix` (strictly below every string starting with `prefix`).
/// - `Ordering::Equal`: `bound.starts_with(prefix)` (falls inside the prefix family).
/// - `Ordering::Greater`: `bound` is strictly greater than EVERY string starting with `prefix`.
#[inline]
#[must_use]
pub fn compare_against_prefix_family(bound: &[u8], prefix: &[u8]) -> Ordering {
    let common = bound.len().min(prefix.len());
    match bound[..common].cmp(&prefix[..common]) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if bound.len() < prefix.len() {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Immutable shard-local common-prefix stripping codec for short `CHAR` / `VARCHAR` shards.
///
/// Strips a shard-local `common_prefix` stored once in shard metadata before packing
/// the remaining suffix into 8 big-endian bytes, multiplying effective resolution on
/// shared-prefix workloads (URLs, tenant IDs, hierarchical paths, SKU codes).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardPrefixCodec {
    common_prefix: Vec<u8>,
    mode: StringEncodingMode,
}

impl ShardPrefixCodec {
    /// Creates a new [`ShardPrefixCodec`] stripping `common_prefix` with the given `mode`.
    #[must_use]
    pub fn new(common_prefix: Vec<u8>, mode: StringEncodingMode) -> Self {
        Self {
            common_prefix,
            mode,
        }
    }

    /// Creates a `VARCHAR` [`ShardPrefixCodec`] with the given `common_prefix`.
    #[must_use]
    pub fn varchar(common_prefix: Vec<u8>) -> Self {
        Self::new(common_prefix, StringEncodingMode::Varchar)
    }

    /// Creates a fixed-width `CHAR(width)` [`ShardPrefixCodec`] with the given `common_prefix`.
    #[must_use]
    pub fn fixed_char(common_prefix: Vec<u8>, width: usize) -> Self {
        Self::new(common_prefix, StringEncodingMode::FixedChar(width))
    }

    /// Returns the immutable common byte prefix stripped by this shard codec.
    #[inline]
    #[must_use]
    pub fn common_prefix(&self) -> &[u8] {
        &self.common_prefix
    }

    /// Returns the configured [`StringEncodingMode`].
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> StringEncodingMode {
        self.mode
    }

    /// Returns `true` if distinct valid keys in this shard can map to the same `u64`.
    #[inline]
    #[must_use]
    pub fn is_lossy(&self) -> bool {
        match self.mode {
            StringEncodingMode::Varchar => true,
            StringEncodingMode::FixedChar(width) => {
                width > self.common_prefix.len().saturating_add(8)
            }
        }
    }

    /// Encodes a domain byte key belonging to this shard by verifying and stripping
    /// `common_prefix`, then packing the suffix into big-endian `u64`.
    ///
    /// # Errors
    /// Returns [`AerisError::EncodingError`] if `key` does not start with `common_prefix`
    /// or violates `FixedChar(width)` length.
    pub fn encode_shard_key(&self, key: &[u8]) -> AerisResult<u64> {
        if let StringEncodingMode::FixedChar(width) = self.mode {
            if key.len() != width {
                return Err(AerisError::EncodingError(format!(
                    "CHAR({width}) key has length {}, expected {width}",
                    key.len()
                )));
            }
        }
        let suffix = key
            .strip_prefix(self.common_prefix.as_slice())
            .ok_or_else(|| {
                AerisError::EncodingError(format!(
                    "string key does not match shard common prefix (prefix_len={})",
                    self.common_prefix.len()
                ))
            })?;
        Ok(pack_be_floor(suffix))
    }

    /// Projects a point query against this shard's `common_prefix` with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn project_point(&self, key: &[u8]) -> ShardStringPointProjection {
        if let StringEncodingMode::FixedChar(width) = self.mode {
            if key.len() != width {
                return ShardStringPointProjection::OutsidePrefix;
            }
        }
        match key.strip_prefix(self.common_prefix.as_slice()) {
            Some(suffix) => ShardStringPointProjection::Encoded(pack_be_floor(suffix)),
            None => ShardStringPointProjection::OutsidePrefix,
        }
    }

    /// Projects a closed byte-slice range `[lo, hi]` against this shard's `common_prefix`
    /// using conservative inclusive clamping so zero false negatives hold strictly.
    #[inline]
    #[must_use]
    pub fn project_range(&self, lo: &[u8], hi: &[u8]) -> ShardStringRangeProjection {
        if lo > hi {
            return ShardStringRangeProjection::Bypass(BypassReason::InvertedRange);
        }
        let p = self.common_prefix.as_slice();
        let lo_cmp = compare_against_prefix_family(lo, p);
        let hi_cmp = compare_against_prefix_family(hi, p);

        if lo_cmp == Ordering::Greater || hi_cmp == Ordering::Less {
            return ShardStringRangeProjection::Empty;
        }

        let start_u64 = match lo_cmp {
            Ordering::Less => 0u64,
            Ordering::Equal => pack_be_floor(&lo[p.len()..]),
            Ordering::Greater => unreachable!("checked above"),
        };
        let end_u64 = match hi_cmp {
            Ordering::Greater => u64::MAX,
            Ordering::Equal => {
                let suffix = &hi[p.len()..];
                pack_be_floor(suffix)
            }
            Ordering::Less => unreachable!("checked above"),
        };

        if self.is_lossy() {
            ShardStringRangeProjection::Coarsened(start_u64, end_u64)
        } else {
            ShardStringRangeProjection::Exact(start_u64, end_u64)
        }
    }

    /// Projects a SQL prefix-match predicate (`WHERE col LIKE 'query_prefix%'`) against
    /// this shard's `common_prefix` with zero false negatives.
    #[inline]
    #[must_use]
    pub fn project_prefix_query(&self, query_prefix: &[u8]) -> ShardStringRangeProjection {
        let p = self.common_prefix.as_slice();
        let common = query_prefix.len().min(p.len());
        if query_prefix[..common] != p[..common] {
            return ShardStringRangeProjection::Empty;
        }
        if query_prefix.len() <= p.len() {
            // Every string starting with this shard's prefix `p` also starts with `query_prefix`.
            return if self.is_lossy() {
                ShardStringRangeProjection::Coarsened(0, u64::MAX)
            } else {
                ShardStringRangeProjection::Exact(0, u64::MAX)
            };
        }
        let suffix_prefix = &query_prefix[p.len()..];
        let lo = pack_be_floor(suffix_prefix);
        let hi = pack_be_prefix_upper(suffix_prefix);
        if self.is_lossy() {
            ShardStringRangeProjection::Coarsened(lo, hi)
        } else {
            ShardStringRangeProjection::Exact(lo, hi)
        }
    }
}
