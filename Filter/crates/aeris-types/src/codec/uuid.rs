//! Codecs for distributed identifiers: `UUIDv4`, `UUIDv7`, and 64-bit `Snowflake` IDs.
//!
//! - [`UuidV4Codec`]: Unordered 128-bit random identifiers projected to 64-bit hashes for
//!   point lookups only; all range queries bypass with [`BypassReason::UnorderedKeyType`].
//! - [`UuidV7Codec`]: Time-ordered RFC 9562 `UUIDv7` identifiers projected via their leading
//!   48-bit big-endian millisecond timestamp with optional right-shift coarsening.
//! - [`SnowflakeCodec`]: Time-ordered 64-bit Snowflake IDs with optional stripping of
//!   low-order worker/sequence bits (`standard()` strips 22 bits).

#![forbid(unsafe_code)]

use crate::codec::{BypassReason, KeyCodec, PointProjection, RangeProjection};
use crate::error::{AerisError, AerisResult};
use crate::hash::PartitionHasher;
use serde::{Deserialize, Serialize};

/// Extracts the leading 48-bit big-endian Unix millisecond timestamp from an RFC 9562
/// `UUIDv7` byte array (`bytes[0..6]`).
///
/// # Mathematical Guarantee
/// For any two `UUIDv7` byte arrays `a <= b` in standard lexicographical byte order,
/// `extract_timestamp_ms(a) <= extract_timestamp_ms(b)` holds unconditionally.
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn extract_timestamp_ms(bytes: &[u8; 16]) -> u64 {
    u64::from_be_bytes([
        0, 0, bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
    ])
}

/// Point-lookup-only codec for unordered 128-bit `UUIDv4` (`[u8; 16]`) keys.
///
/// Maps 128-bit UUID bytes deterministically to a 64-bit hash via [`PartitionHasher`] with
/// zero heap allocation. Because random UUIDs have no meaningful range order, every call
/// to [`KeyCodec::encode_range_query`] returns
/// [`RangeProjection::Bypass`]`(`[`BypassReason::UnorderedKeyType`]`)`.
///
/// Always reports `is_lossy() == true` due to 128-to-64-bit hash compression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UuidV4Codec {
    hasher: PartitionHasher,
}

impl UuidV4Codec {
    /// Creates a [`UuidV4Codec`] seeded with `seed`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            hasher: PartitionHasher::new(seed),
        }
    }

    /// Returns the deterministic 64-bit hash seed used by this codec.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.hasher.seed()
    }

    /// Deterministically mixes all 128 bits of `bytes` into a 64-bit unsigned key.
    #[inline]
    #[must_use]
    const fn mix(&self, bytes: &[u8; 16]) -> u64 {
        let hi = u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let lo = u64::from_be_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        self.hasher.word(hi ^ self.hasher.word(lo, 1), 0)
    }
}

impl KeyCodec for UuidV4Codec {
    type Key = [u8; 16];

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(self.mix(key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(self.mix(key))
    }

    #[inline]
    fn encode_range_query(&self, _start: &Self::Key, _end: &Self::Key) -> RangeProjection {
        RangeProjection::Bypass(BypassReason::UnorderedKeyType)
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        true
    }
}

/// Order-preserving, lossy codec for RFC 9562 time-ordered `UUIDv7` (`[u8; 16]`) keys.
///
/// Projects each `UUIDv7` onto its leading 48-bit big-endian millisecond timestamp,
/// optionally right-shifted by `shift_bits` (`0..=47`) to coarsen time windows.
///
/// # Lossy-Adaptation Safety
/// Because the trailing 80 random/sequence bits are stripped even when `shift_bits == 0`,
/// distinct `UUIDv7` values generated within the same millisecond collide onto the same
/// encoded `u64`. Therefore [`KeyCodec::is_lossy`] always returns `true` and valid range
/// projections always return [`RangeProjection::Coarsened`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UuidV7Codec {
    shift_bits: u8,
}

impl Default for UuidV7Codec {
    #[inline]
    fn default() -> Self {
        Self::exact_ms()
    }
}

impl UuidV7Codec {
    /// Creates a [`UuidV7Codec`] right-shifting the extracted 48-bit millisecond timestamp
    /// by `shift_bits`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `shift_bits > 47`.
    pub fn new(shift_bits: u8) -> AerisResult<Self> {
        if shift_bits > 47 {
            return Err(AerisError::InvalidConfig(format!(
                "UuidV7Codec shift_bits ({shift_bits}) must be in 0..=47"
            )));
        }
        Ok(Self { shift_bits })
    }

    /// Creates a [`UuidV7Codec`] retaining full 1-millisecond timestamp precision
    /// (`shift_bits = 0`).
    #[inline]
    #[must_use]
    pub const fn exact_ms() -> Self {
        Self { shift_bits: 0 }
    }

    /// Returns the configured right-shift coarsening width (`0..=47`).
    #[inline]
    #[must_use]
    pub const fn shift_bits(&self) -> u8 {
        self.shift_bits
    }

    /// Extracts the 48-bit big-endian millisecond timestamp from `bytes[0..6]`.
    #[inline]
    #[must_use]
    pub const fn extract_timestamp_ms(bytes: &[u8; 16]) -> u64 {
        extract_timestamp_ms(bytes)
    }

    /// Encodes a `UUIDv7` byte array into its coarsened 64-bit timestamp key.
    #[inline]
    #[must_use]
    const fn encode_raw(&self, bytes: &[u8; 16]) -> u64 {
        extract_timestamp_ms(bytes) >> (self.shift_bits as u32)
    }
}

impl KeyCodec for UuidV7Codec {
    type Key = [u8; 16];

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(self.encode_raw(key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(self.encode_raw(key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if start > end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Coarsened(self.encode_raw(start), self.encode_raw(end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        true
    }
}

/// Order-preserving codec for 64-bit `Snowflake` IDs (`u64`) with configurable stripping
/// of low-order worker/sequence bits (`low_bits_to_strip in 0..=63`).
///
/// Standard Twitter/Discord Snowflake IDs place a 41-bit timestamp above 10 worker bits
/// and 12 sequence bits; [`SnowflakeCodec::standard`] strips those 22 low bits so
/// millisecond time-range queries span compact, dense partition intervals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SnowflakeCodec {
    low_bits_to_strip: u8,
}

impl Default for SnowflakeCodec {
    #[inline]
    fn default() -> Self {
        Self::standard()
    }
}

impl SnowflakeCodec {
    /// Creates a [`SnowflakeCodec`] stripping `low_bits_to_strip` least-significant bits.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `low_bits_to_strip > 63`.
    pub fn new(low_bits_to_strip: u8) -> AerisResult<Self> {
        if low_bits_to_strip > 63 {
            return Err(AerisError::InvalidConfig(format!(
                "SnowflakeCodec low_bits_to_strip ({low_bits_to_strip}) must be in 0..=63"
            )));
        }
        Ok(Self { low_bits_to_strip })
    }

    /// Creates a standard [`SnowflakeCodec`] stripping the 22 low-order worker and
    /// sequence bits (`low_bits_to_strip = 22`).
    #[inline]
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            low_bits_to_strip: 22,
        }
    }

    /// Returns the number of low-order bits stripped from each Snowflake ID (`0..=63`).
    #[inline]
    #[must_use]
    pub const fn low_bits_to_strip(&self) -> u8 {
        self.low_bits_to_strip
    }
}

impl KeyCodec for SnowflakeCodec {
    type Key = u64;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(*key >> (self.low_bits_to_strip as u32))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(*key >> (self.low_bits_to_strip as u32))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        let lo = *start >> (self.low_bits_to_strip as u32);
        let hi = *end >> (self.low_bits_to_strip as u32);
        if self.low_bits_to_strip == 0 {
            RangeProjection::Exact(lo, hi)
        } else {
            RangeProjection::Coarsened(lo, hi)
        }
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        self.low_bits_to_strip > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_uuid_v7(ts_ms: u64, tail: u8) -> [u8; 16] {
        let be = ts_ms.to_be_bytes();
        let mut out = [tail; 16];
        out[0..6].copy_from_slice(&be[2..8]);
        out
    }

    #[test]
    fn uuid_v4_hashes_deterministically_and_bypasses_ranges() {
        let codec = UuidV4Codec::new(77);
        assert!(codec.is_lossy());
        let a = [1u8; 16];
        let b = [2u8; 16];
        assert_eq!(codec.encode_key(&a).unwrap(), codec.encode_key(&a).unwrap());
        assert_ne!(codec.encode_key(&a).unwrap(), codec.encode_key(&b).unwrap());
        assert_eq!(
            codec.encode_point_query(&a),
            PointProjection::Encoded(codec.encode_key(&a).unwrap())
        );
        assert_eq!(
            codec.encode_range_query(&a, &b),
            RangeProjection::Bypass(BypassReason::UnorderedKeyType)
        );
    }

    #[test]
    fn uuid_v7_extracts_timestamp_and_coarsens() {
        assert!(UuidV7Codec::new(48).is_err());
        let codec = UuidV7Codec::exact_ms();
        assert!(codec.is_lossy());

        let ts_a = 0x0000_018E_ABCD_1234u64;
        let ts_b = 0x0000_018E_ABCD_5678u64;
        let ua = make_uuid_v7(ts_a, 0x10);
        let ub = make_uuid_v7(ts_b, 0x20);
        assert_eq!(extract_timestamp_ms(&ua), ts_a);
        assert_eq!(codec.encode_key(&ua).unwrap(), ts_a);
        assert_eq!(
            codec.encode_range_query(&ua, &ub),
            RangeProjection::Coarsened(ts_a, ts_b)
        );
        assert_eq!(
            codec.encode_range_query(&ub, &ua),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );

        let shifted = UuidV7Codec::new(10).unwrap();
        assert_eq!(shifted.encode_key(&ua).unwrap(), ts_a >> 10);
    }

    #[test]
    fn snowflake_strips_low_bits_and_handles_exact_mode() {
        assert!(SnowflakeCodec::new(64).is_err());
        let std_codec = SnowflakeCodec::standard();
        assert_eq!(std_codec.low_bits_to_strip(), 22);
        assert!(std_codec.is_lossy());
        let lo = 100u64 << 22;
        let hi = (200u64 << 22) | 0x3F_FFFF;
        assert_eq!(
            std_codec.encode_range_query(&lo, &hi),
            RangeProjection::Coarsened(100, 200)
        );
        assert_eq!(
            std_codec.encode_range_query(&hi, &lo),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );

        let exact = SnowflakeCodec::new(0).unwrap();
        assert!(!exact.is_lossy());
        assert_eq!(
            exact.encode_range_query(&lo, &hi),
            RangeProjection::Exact(lo, hi)
        );
    }
}
