//! Order-preserving temporal codecs (`DATE`, `TIMESTAMP`) with optional power-of-two
//! right-shift coarsening to align SQL `WHERE` time windows with Aeris's `2^m` partition width.

#![forbid(unsafe_code)]

use crate::codec::{BypassReason, KeyCodec, PointProjection, RangeProjection};
use crate::constants::MAX_MEMENTO_BITS;
use crate::error::{AerisError, AerisResult};
use serde::{Deserialize, Serialize};

/// Time resolution unit for signed 64-bit epoch timestamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalUnit {
    /// Whole calendar days since the Unix epoch (`1970-01-01`).
    Days,
    /// Seconds since the Unix epoch.
    Seconds,
    /// Milliseconds since the Unix epoch.
    Milliseconds,
    /// Microseconds since the Unix epoch.
    Microseconds,
    /// Nanoseconds since the Unix epoch.
    Nanoseconds,
}

/// Computes the minimal power-of-two right-shift coarsening `shift_bits` in `0..=63`
/// such that a SQL `WHERE` window of `window_ticks` ticks fits inside `2^target_m`
/// encoded keys.
///
/// `target_m` is clamped to [`MAX_MEMENTO_BITS`] (`20`), matching Aeris's Discrete Cost
/// Optimizer domain `m in 0..=20`.
///
/// # Mathematical Guarantee
/// Let `m = min(target_m, MAX_MEMENTO_BITS)` and `P = 2^m`.
/// - If `window_ticks <= P`, returns `0` (no coarsening needed).
/// - Otherwise returns the minimal `s <= 63` such that `ceil(window_ticks / 2^s) <= P`
///   (clamped at `63` so the shift amount is always valid for 64-bit timestamps).
///
/// # Complexity
/// `O(1)` time, `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn recommended_shift_bits(window_ticks: u64, target_m: u8) -> u8 {
    let m = if target_m > MAX_MEMENTO_BITS {
        MAX_MEMENTO_BITS
    } else {
        target_m
    };
    let capacity = 1u64 << (m as u32);
    if window_ticks <= capacity {
        return 0;
    }
    // `window_ticks > capacity >= 1`, so `window_ticks >= 2` and `window_ticks - 1 >= 1`.
    let needed_bits = 64 - (window_ticks - 1).leading_zeros();
    let shift = needed_bits.saturating_sub(m as u32);
    if shift > 63 {
        63
    } else {
        shift as u8
    }
}

/// Order-preserving codec for SQL `DATE` keys represented as signed 32-bit days since
/// the Unix epoch (`i32`), with optional right-shift coarsening (`shift_bits in 0..=31`).
///
/// # Encoding Invariant
/// `enc(d) = (((d as u32) ^ 0x8000_0000) as u64) >> shift_bits`.
/// When `shift_bits == 0`, the mapping is a lossless bijection (`Exact`);
/// when `shift_bits > 0`, buckets of `2^shift_bits` days collapse together (`Coarsened`,
/// `is_lossy() == true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DateCodec {
    shift_bits: u8,
}

impl Default for DateCodec {
    #[inline]
    fn default() -> Self {
        Self::exact()
    }
}

impl DateCodec {
    /// Creates a [`DateCodec`] with the requested right-shift coarsening `shift_bits`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `shift_bits > 31`.
    pub fn new(shift_bits: u8) -> AerisResult<Self> {
        if shift_bits > 31 {
            return Err(AerisError::InvalidConfig(format!(
                "DateCodec shift_bits ({shift_bits}) must be in 0..=31"
            )));
        }
        Ok(Self { shift_bits })
    }

    /// Creates a lossless [`DateCodec`] with `shift_bits = 0`.
    #[inline]
    #[must_use]
    pub const fn exact() -> Self {
        Self { shift_bits: 0 }
    }

    /// Returns the configured right-shift coarsening width in bits (`0..=31`).
    #[inline]
    #[must_use]
    pub const fn shift_bits(&self) -> u8 {
        self.shift_bits
    }

    /// Encodes a signed 32-bit day offset into its unsigned, optionally coarsened `u64`.
    #[inline]
    #[must_use]
    const fn encode_raw(self, days: i32) -> u64 {
        (((days as u32) ^ 0x8000_0000) as u64) >> (self.shift_bits as u32)
    }
}

impl KeyCodec for DateCodec {
    type Key = i32;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(self.encode_raw(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(self.encode_raw(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        let lo = self.encode_raw(*start);
        let hi = self.encode_raw(*end);
        if self.shift_bits == 0 {
            RangeProjection::Exact(lo, hi)
        } else {
            RangeProjection::Coarsened(lo, hi)
        }
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        self.shift_bits > 0
    }
}

/// Order-preserving codec for SQL `TIMESTAMP` keys represented as signed 64-bit epoch
/// ticks (`i64`) in a configured [`TemporalUnit`], with optional right-shift coarsening
/// (`shift_bits in 0..=63`).
///
/// # Encoding Invariant
/// `enc(ts) = ((ts as u64) ^ (1u64 << 63)) >> shift_bits`.
/// Because sign-bit flipping followed by logical right-shift is monotonically non-decreasing,
/// `start <= end` implies `enc(start) <= enc(end)`, guaranteeing zero false negatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TimestampCodec {
    unit: TemporalUnit,
    shift_bits: u8,
}

impl TimestampCodec {
    /// Creates a [`TimestampCodec`] with the given `unit` and right-shift `shift_bits`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `shift_bits > 63`.
    pub fn new(unit: TemporalUnit, shift_bits: u8) -> AerisResult<Self> {
        if shift_bits > 63 {
            return Err(AerisError::InvalidConfig(format!(
                "TimestampCodec shift_bits ({shift_bits}) must be in 0..=63"
            )));
        }
        Ok(Self { unit, shift_bits })
    }

    /// Creates a lossless [`TimestampCodec`] (`shift_bits = 0`) for the given `unit`.
    #[inline]
    #[must_use]
    pub const fn exact(unit: TemporalUnit) -> Self {
        Self {
            unit,
            shift_bits: 0,
        }
    }

    /// Creates a [`TimestampCodec`] automatically coarsened via [`recommended_shift_bits`]
    /// so a typical query window of `window_ticks` fits inside `2^target_m` encoded buckets.
    #[inline]
    #[must_use]
    pub const fn for_window(unit: TemporalUnit, window_ticks: u64, target_m: u8) -> Self {
        Self {
            unit,
            shift_bits: recommended_shift_bits(window_ticks, target_m),
        }
    }

    /// Returns the configured [`TemporalUnit`].
    #[inline]
    #[must_use]
    pub const fn unit(&self) -> TemporalUnit {
        self.unit
    }

    /// Returns the configured right-shift coarsening width in bits (`0..=63`).
    #[inline]
    #[must_use]
    pub const fn shift_bits(&self) -> u8 {
        self.shift_bits
    }

    /// Encodes a signed 64-bit timestamp into its unsigned, optionally coarsened `u64`.
    #[inline]
    #[must_use]
    const fn encode_raw(self, ts: i64) -> u64 {
        ((ts as u64) ^ (1u64 << 63)) >> (self.shift_bits as u32)
    }
}

impl KeyCodec for TimestampCodec {
    type Key = i64;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        Ok(self.encode_raw(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        PointProjection::Encoded(self.encode_raw(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if *start > *end {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        let lo = self.encode_raw(*start);
        let hi = self.encode_raw(*end);
        if self.shift_bits == 0 {
            RangeProjection::Exact(lo, hi)
        } else {
            RangeProjection::Coarsened(lo, hi)
        }
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        self.shift_bits > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_shift_bits_clamps_and_fits_window() {
        assert_eq!(recommended_shift_bits(0, 10), 0);
        assert_eq!(recommended_shift_bits(1024, 10), 0);
        assert_eq!(recommended_shift_bits(1025, 10), 1);
        assert_eq!(recommended_shift_bits(2048, 10), 1);
        assert_eq!(recommended_shift_bits(2049, 10), 2);
        // 1 hour in microseconds = 3_600_000_000 ticks; fits in 2^10 with shift = 22
        assert_eq!(recommended_shift_bits(3_600_000_000, 10), 22);
        // target_m > MAX_MEMENTO_BITS (20) is clamped to 20
        assert_eq!(recommended_shift_bits(1u64 << 21, 30), 1);
        // Extreme case stays valid for 64-bit shift
        assert_eq!(recommended_shift_bits(u64::MAX, 0), 63);
    }

    #[test]
    fn date_and_timestamp_codecs_preserve_order_and_lossy_flag() {
        assert!(DateCodec::new(32).is_err());
        let d_exact = DateCodec::exact();
        assert!(!d_exact.is_lossy());
        assert_eq!(
            d_exact.encode_range_query(&-5, &5),
            RangeProjection::Exact(
                d_exact.encode_key(&-5).unwrap(),
                d_exact.encode_key(&5).unwrap()
            )
        );
        assert_eq!(
            d_exact.encode_range_query(&5, &-5),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );

        let d_coarse = DateCodec::new(3).unwrap();
        assert!(d_coarse.is_lossy());
        assert!(matches!(
            d_coarse.encode_range_query(&-100, &100),
            RangeProjection::Coarsened(lo, hi) if lo <= hi
        ));

        assert!(TimestampCodec::new(TemporalUnit::Microseconds, 64).is_err());
        let ts_exact = TimestampCodec::exact(TemporalUnit::Nanoseconds);
        assert!(!ts_exact.is_lossy());
        assert_eq!(ts_exact.unit(), TemporalUnit::Nanoseconds);
        assert!(ts_exact.encode_key(&i64::MIN).unwrap() < ts_exact.encode_key(&0).unwrap());
        assert!(ts_exact.encode_key(&0).unwrap() < ts_exact.encode_key(&i64::MAX).unwrap());

        let ts_win = TimestampCodec::for_window(TemporalUnit::Microseconds, 3_600_000_000, 10);
        assert_eq!(ts_win.shift_bits(), 22);
        assert!(ts_win.is_lossy());
        assert!(matches!(
            ts_win.encode_range_query(&-1_000_000, &1_000_000),
            RangeProjection::Coarsened(lo, hi) if lo <= hi
        ));
    }
}
