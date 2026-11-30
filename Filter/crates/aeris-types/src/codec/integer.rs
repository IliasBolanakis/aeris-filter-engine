//! Lossless, order-preserving integer codecs (`i16`, `i32`, `i64`, `u16`, `u32`, `u64`).
//!
//! Signed integers are projected onto `u64` via a branchless sign-bit flip
//! (`k ^ (1 << (BITS - 1))`) widened to `u64`, establishing a strict order-preserving
//! bijection with zero heap allocation and `O(1)` latency.

#![forbid(unsafe_code)]

use crate::codec::{BypassReason, KeyCodec, PointProjection, RangeProjection};
use crate::error::AerisResult;
use serde::{Deserialize, Serialize};

/// Encodes a signed 16-bit integer `k` into an order-preserving `u64` in `[0, 65_535]`.
///
/// # Mathematical Guarantee
/// For all `a, b: i16`, `a <= b` if and only if `encode_i16(a) <= encode_i16(b)`.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn encode_i16(k: i16) -> u64 {
    ((k as u16) ^ 0x8000) as u64
}

/// Decodes a `u64` produced by [`encode_i16`] back into its original `i16`.
///
/// # Preconditions
/// `v` must lie in `0..=65_535` (values produced by [`encode_i16`]); higher bits are ignored.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn decode_i16(v: u64) -> i16 {
    ((v as u16) ^ 0x8000) as i16
}

/// Encodes a signed 32-bit integer `k` into an order-preserving `u64` in `[0, u32::MAX]`.
///
/// # Mathematical Guarantee
/// For all `a, b: i32`, `a <= b` if and only if `encode_i32(a) <= encode_i32(b)`.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn encode_i32(k: i32) -> u64 {
    ((k as u32) ^ 0x8000_0000) as u64
}

/// Decodes a `u64` produced by [`encode_i32`] back into its original `i32`.
///
/// # Preconditions
/// `v` must lie in `0..=u32::MAX as u64`; higher bits are ignored.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn decode_i32(v: u64) -> i32 {
    ((v as u32) ^ 0x8000_0000) as i32
}

/// Encodes a signed 64-bit integer `k` into an order-preserving `u64` across `[0, u64::MAX]`.
///
/// # Mathematical Guarantee
/// For all `a, b: i64`, `a <= b` if and only if `encode_i64(a) <= encode_i64(b)`.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn encode_i64(k: i64) -> u64 {
    (k as u64) ^ (1u64 << 63)
}

/// Decodes a `u64` produced by [`encode_i64`] back into its original `i64`.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn decode_i64(v: u64) -> i64 {
    (v ^ (1u64 << 63)) as i64
}

/// Lossless order-preserving codec for SQL `SMALLINT` (`i16`) keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct I16Codec;

impl I16Codec {
    /// Creates a new [`I16Codec`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl KeyCodec for I16Codec {
    type Key = i16;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(encode_i16(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(encode_i16(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(encode_i16(*start), encode_i16(*end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        false
    }
}

/// Lossless order-preserving codec for SQL `INTEGER` (`i32`) keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct I32Codec;

impl I32Codec {
    /// Creates a new [`I32Codec`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl KeyCodec for I32Codec {
    type Key = i32;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(encode_i32(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(encode_i32(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(encode_i32(*start), encode_i32(*end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        false
    }
}

/// Lossless order-preserving codec for SQL `BIGINT` (`i64`) keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct I64Codec;

impl I64Codec {
    /// Creates a new [`I64Codec`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl KeyCodec for I64Codec {
    type Key = i64;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(encode_i64(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(encode_i64(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(encode_i64(*start), encode_i64(*end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        false
    }
}

/// Lossless order-preserving codec for unsigned 16-bit integer (`u16`) keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct U16Codec;

impl U16Codec {
    /// Creates a new [`U16Codec`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl KeyCodec for U16Codec {
    type Key = u16;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(u64::from(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(u64::from(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(u64::from(*start), u64::from(*end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        false
    }
}

/// Lossless order-preserving codec for unsigned 32-bit integer (`u32`) keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct U32Codec;

impl U32Codec {
    /// Creates a new [`U32Codec`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl KeyCodec for U32Codec {
    type Key = u32;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(u64::from(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(u64::from(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(u64::from(*start), u64::from(*end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        false
    }
}

/// Lossless identity codec for unsigned 64-bit integer (`u64`) keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct U64Codec;

impl U64Codec {
    /// Creates a new [`U64Codec`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl KeyCodec for U64Codec {
    type Key = u64;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(*key)
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(*key)
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(*start, *end)
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_helpers_round_trip_and_preserve_order() {
        let i16_samples = [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
        for pair in i16_samples.windows(2) {
            assert!(encode_i16(pair[0]) < encode_i16(pair[1]));
            assert_eq!(decode_i16(encode_i16(pair[0])), pair[0]);
        }
        assert_eq!(decode_i16(encode_i16(i16::MAX)), i16::MAX);
        assert_eq!(encode_i16(i16::MIN), 0);
        assert_eq!(encode_i16(i16::MAX), u16::MAX as u64);

        let i32_samples = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        for pair in i32_samples.windows(2) {
            assert!(encode_i32(pair[0]) < encode_i32(pair[1]));
            assert_eq!(decode_i32(encode_i32(pair[0])), pair[0]);
        }
        assert_eq!(decode_i32(encode_i32(i32::MAX)), i32::MAX);
        assert_eq!(encode_i32(i32::MIN), 0);
        assert_eq!(encode_i32(i32::MAX), u32::MAX as u64);

        let i64_samples = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        for pair in i64_samples.windows(2) {
            assert!(encode_i64(pair[0]) < encode_i64(pair[1]));
            assert_eq!(decode_i64(encode_i64(pair[0])), pair[0]);
        }
        assert_eq!(decode_i64(encode_i64(i64::MAX)), i64::MAX);
        assert_eq!(encode_i64(i64::MIN), 0);
        assert_eq!(encode_i64(i64::MAX), u64::MAX);
    }

    #[test]
    fn integer_codecs_handle_exact_and_inverted_ranges() {
        assert!(!I16Codec.is_lossy());
        assert!(!I32Codec.is_lossy());
        assert!(!I64Codec.is_lossy());
        assert!(!U16Codec.is_lossy());
        assert!(!U32Codec.is_lossy());
        assert!(!U64Codec.is_lossy());

        assert_eq!(
            I64Codec.encode_range_query(&-10, &10),
            RangeProjection::Exact(encode_i64(-10), encode_i64(10))
        );
        assert_eq!(
            I64Codec.encode_range_query(&10, &-10),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            U64Codec.encode_range_query(&100, &50),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            U64Codec.encode_point_query(&42),
            PointProjection::Encoded(42)
        );
    }
}
