//! 2D spatial Morton (Z-order) codec with zero-allocation bounding-box decomposition
//! capped at `k_max <= 4` disjoint `u64` intervals.
//!
//! Parameterized over [`MortonInterleaver`] (defaulting to [`ScalarMortonInterleaver`])
//! so `aeris-types` remains 100% `unsafe`-free while `aeris-core::simd` can plug in a
//! hardware BMI2 `PDEP`/`PEXT` interleaver transparently.

#![forbid(unsafe_code)]

use crate::codec::{
    BypassReason, KeyCodec, MortonInterleaver, PointProjection, RangeProjection,
    ScalarMortonInterleaver, SmallIntervals, DEFAULT_SPATIAL_K_MAX, MAX_MULTI_INTERVALS,
};
use crate::error::{AerisError, AerisResult};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

/// Shifted 2D integer bounding box `(x0, x1, y0, y1)` with `x0 <= x1` and `y0 <= y1`.
type GridBox = (u32, u32, u32, u32);

/// 2D unsigned grid point `(x, y)` encoded via 2D Morton (Z-order) bit interleaving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpatialPoint2D {
    /// Horizontal coordinate interleaved into even bit positions (`0, 2, ..., 62`).
    pub x: u32,
    /// Vertical coordinate interleaved into odd bit positions (`1, 3, ..., 63`).
    pub y: u32,
}

impl SpatialPoint2D {
    /// Creates a [`SpatialPoint2D`] from unsigned `(x, y)` coordinates.
    #[inline]
    #[must_use]
    pub const fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }

    /// Creates an order-preserving [`SpatialPoint2D`] from signed 32-bit `(x, y)`
    /// coordinates via sign-bit flipping on both axes.
    ///
    /// # Mathematical Guarantee
    /// For all `x1 <= x2` and `y1 <= y2` in `i32`, the resulting unsigned coordinates
    /// satisfy `p1.x <= p2.x` and `p1.y <= p2.y`.
    #[inline]
    #[must_use]
    pub const fn from_signed_i32(x: i32, y: i32) -> Self {
        Self {
            x: (x as u32) ^ 0x8000_0000,
            y: (y as u32) ^ 0x8000_0000,
        }
    }
}

/// 2D Morton (Z-order) spatial codec supporting configurable coordinate bit width,
/// optional grid coarsening right-shift, and zero-allocation recursive bounding-box
/// decomposition capped at `k_max <= 4` intervals.
///
/// # Invariants
/// - `1 <= coord_bits <= 32`
/// - `0 <= shift_bits < coord_bits`
/// - `1 <= k_max <= MAX_MULTI_INTERVALS` (`4`)
///
/// # Zero False Negatives Guarantee
/// For every axis-aligned query box `[lo.x, hi.x] x [lo.y, hi.y]` that does not bypass,
/// every valid grid point `p` inside the box encodes to a Morton code contained in at
/// least one interval of the returned [`RangeProjection`].
#[derive(Serialize, Deserialize)]
#[serde(bound = "I: MortonInterleaver")]
pub struct SpatialMortonCodec<I: MortonInterleaver = ScalarMortonInterleaver> {
    coord_bits: u8,
    shift_bits: u8,
    k_max: u8,
    #[serde(skip)]
    _interleaver: PhantomData<I>,
}

impl<I: MortonInterleaver> Clone for SpatialMortonCodec<I> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<I: MortonInterleaver> Copy for SpatialMortonCodec<I> {}

impl<I: MortonInterleaver> fmt::Debug for SpatialMortonCodec<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpatialMortonCodec")
            .field("coord_bits", &self.coord_bits)
            .field("shift_bits", &self.shift_bits)
            .field("k_max", &self.k_max)
            .finish()
    }
}

impl<I: MortonInterleaver> PartialEq for SpatialMortonCodec<I> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.coord_bits == other.coord_bits
            && self.shift_bits == other.shift_bits
            && self.k_max == other.k_max
    }
}

impl<I: MortonInterleaver> Eq for SpatialMortonCodec<I> {}

impl<I: MortonInterleaver> Hash for SpatialMortonCodec<I> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.coord_bits.hash(state);
        self.shift_bits.hash(state);
        self.k_max.hash(state);
    }
}

impl<I: MortonInterleaver> Default for SpatialMortonCodec<I> {
    #[inline]
    fn default() -> Self {
        Self::default_32bit()
    }
}

impl<I: MortonInterleaver> SpatialMortonCodec<I> {
    /// Creates a validated [`SpatialMortonCodec`].
    ///
    /// # Preconditions
    /// - `1 <= coord_bits <= 32`
    /// - `shift_bits < coord_bits`
    /// - `1 <= k_max <= MAX_MULTI_INTERVALS` (`4`)
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if any parameter violates these invariants.
    pub fn new(coord_bits: u8, shift_bits: u8, k_max: u8) -> AerisResult<Self> {
        if !(1..=32).contains(&coord_bits) {
            return Err(AerisError::InvalidConfig(format!(
                "SpatialMortonCodec coord_bits ({coord_bits}) must be in 1..=32"
            )));
        }
        if shift_bits >= coord_bits {
            return Err(AerisError::InvalidConfig(format!(
                "SpatialMortonCodec shift_bits ({shift_bits}) must be < coord_bits ({coord_bits})"
            )));
        }
        let max_k = MAX_MULTI_INTERVALS as u8;
        if !(1..=max_k).contains(&k_max) {
            return Err(AerisError::InvalidConfig(format!(
                "SpatialMortonCodec k_max ({k_max}) must be in 1..={max_k}"
            )));
        }
        Ok(Self {
            coord_bits,
            shift_bits,
            k_max,
            _interleaver: PhantomData,
        })
    }

    /// Creates a lossless 32-bit [`SpatialMortonCodec`] (`coord_bits = 32`,
    /// `shift_bits = 0`, `k_max = DEFAULT_SPATIAL_K_MAX`).
    #[inline]
    #[must_use]
    pub const fn default_32bit() -> Self {
        Self {
            coord_bits: 32,
            shift_bits: 0,
            k_max: DEFAULT_SPATIAL_K_MAX,
            _interleaver: PhantomData,
        }
    }

    /// Rebinds this codec's validated configuration to a different [`MortonInterleaver`]
    /// implementation (e.g., upgrading from [`ScalarMortonInterleaver`] to a BMI2 SIMD
    /// interleaver).
    #[inline]
    #[must_use]
    pub const fn with_interleaver<J: MortonInterleaver>(self) -> SpatialMortonCodec<J> {
        SpatialMortonCodec {
            coord_bits: self.coord_bits,
            shift_bits: self.shift_bits,
            k_max: self.k_max,
            _interleaver: PhantomData,
        }
    }

    /// Returns the configured per-axis coordinate bit width (`1..=32`).
    #[inline]
    #[must_use]
    pub const fn coord_bits(&self) -> u8 {
        self.coord_bits
    }

    /// Returns the configured right-shift coarsening width (`0..coord_bits`).
    #[inline]
    #[must_use]
    pub const fn shift_bits(&self) -> u8 {
        self.shift_bits
    }

    /// Returns the maximum number of Z-order sub-intervals permitted during bounding-box
    /// decomposition (`1..=4`).
    #[inline]
    #[must_use]
    pub const fn k_max(&self) -> u8 {
        self.k_max
    }

    /// Returns the inclusive maximum coordinate allowed on each axis (`2^coord_bits - 1`).
    #[inline]
    #[must_use]
    pub const fn max_coord(&self) -> u32 {
        if self.coord_bits == 32 {
            u32::MAX
        } else {
            (1u32 << (self.coord_bits as u32)) - 1
        }
    }

    /// Computes `(z_lo, z_hi, gap)` for a shifted sub-box `[x0, x1] x [y0, y1]`, where
    /// `gap = (z_hi - z_lo + 1) - ((x1 - x0 + 1) * (y1 - y0 + 1))` counts Morton codes
    /// inside `[z_lo, z_hi]` that lie outside the 2D box.
    #[inline]
    fn box_morton_metrics(bx: GridBox) -> (u64, u64, u128) {
        let (x0, x1, y0, y1) = bx;
        let z_lo = I::interleave(x0, y0);
        let z_hi = I::interleave(x1, y1);
        let area = (u128::from(x1 - x0) + 1) * (u128::from(y1 - y0) + 1);
        let span = u128::from(z_hi) - u128::from(z_lo) + 1;
        // Injectivity of Morton interleaving guarantees `span >= area`.
        let gap = span - area;
        (z_lo, z_hi, gap)
    }

    /// Splits a sub-box with `gap > 0` along the axis corresponding to the highest
    /// differing bit of `z_lo ^ z_hi`, returning two disjoint child boxes covering the
    /// exact same integer grid points.
    #[inline]
    fn split_box(bx: GridBox, z_lo: u64, z_hi: u64) -> (GridBox, GridBox) {
        let (x0, x1, y0, y1) = bx;
        let highest_bit = 63 - (z_lo ^ z_hi).leading_zeros();
        let axis_bit = highest_bit / 2;
        let mask = !((1u32 << axis_bit) - 1);
        if highest_bit.is_multiple_of(2) {
            // Even Morton bit => x-axis split (`x0 < mid <= x1`).
            let mid = x1 & mask;
            ((x0, mid - 1, y0, y1), (mid, x1, y0, y1))
        } else {
            // Odd Morton bit => y-axis split (`y0 < mid <= y1`).
            let mid = y1 & mask;
            ((x0, x1, y0, mid - 1), (x0, x1, mid, y1))
        }
    }
}

impl<I: MortonInterleaver> KeyCodec for SpatialMortonCodec<I> {
    type Key = SpatialPoint2D;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        let max = self.max_coord();
        if key.x > max || key.y > max {
            return Err(AerisError::EncodingError(format!(
                "spatial point ({}, {}) exceeds {}-bit maximum ({max})",
                key.x, key.y, self.coord_bits
            )));
        }
        let shift = self.shift_bits as u32;
        Ok(I::interleave(key.x >> shift, key.y >> shift))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        let max = self.max_coord();
        if key.x > max || key.y > max {
            return PointProjection::Bypass(BypassReason::OutOfDomain);
        }
        let shift = self.shift_bits as u32;
        PointProjection::Encoded(I::interleave(key.x >> shift, key.y >> shift))
    }

    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if start.x > end.x || start.y > end.y {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        let max = self.max_coord();
        if end.x > max || end.y > max {
            return RangeProjection::Bypass(BypassReason::OutOfDomain);
        }

        let shift = self.shift_bits as u32;
        let mut active: [(u32, u32, u32, u32); MAX_MULTI_INTERVALS] =
            [(0, 0, 0, 0); MAX_MULTI_INTERVALS];
        active[0] = (
            start.x >> shift,
            end.x >> shift,
            start.y >> shift,
            end.y >> shift,
        );
        let mut active_len: usize = 1;
        let k_limit = self.k_max as usize;

        loop {
            let mut best_idx = 0usize;
            let mut best_gap = 0u128;
            let mut best_z = (0u64, 0u64);

            for (idx, &bx) in active[..active_len].iter().enumerate() {
                let (z_lo, z_hi, gap) = Self::box_morton_metrics(bx);
                if gap > best_gap {
                    best_gap = gap;
                    best_idx = idx;
                    best_z = (z_lo, z_hi);
                }
            }

            if best_gap == 0 {
                break;
            }
            if active_len >= k_limit {
                return RangeProjection::Bypass(BypassReason::SpatialSplitLimitExceeded);
            }

            let (left, right) = Self::split_box(active[best_idx], best_z.0, best_z.1);
            active[best_idx] = left;
            active[active_len] = right;
            active_len += 1;
        }

        let mut intervals = SmallIntervals::<MAX_MULTI_INTERVALS>::new();
        for &(x0, x1, y0, y1) in &active[..active_len] {
            let z_lo = I::interleave(x0, y0);
            let z_hi = I::interleave(x1, y1);
            if intervals.push(z_lo, z_hi).is_err() {
                return RangeProjection::Bypass(BypassReason::SpatialSplitLimitExceeded);
            }
        }
        intervals.sort_and_coalesce();

        if intervals.len() == 1 {
            let (lo, hi) = intervals.as_slice()[0];
            if self.shift_bits == 0 {
                RangeProjection::Exact(lo, hi)
            } else {
                RangeProjection::Coarsened(lo, hi)
            }
        } else {
            RangeProjection::MultiInterval(intervals)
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
    fn spatial_config_validation_and_signed_conversion() {
        assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(0, 0, 4).is_err());
        assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(33, 0, 4).is_err());
        assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(16, 16, 4).is_err());
        assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(16, 0, 0).is_err());
        assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(16, 0, 5).is_err());

        let p_min = SpatialPoint2D::from_signed_i32(i32::MIN, i32::MIN);
        let p_zero = SpatialPoint2D::from_signed_i32(0, 0);
        let p_max = SpatialPoint2D::from_signed_i32(i32::MAX, i32::MAX);
        assert_eq!(p_min, SpatialPoint2D::new(0, 0));
        assert!(p_min.x < p_zero.x && p_zero.x < p_max.x);
        assert!(p_min.y < p_zero.y && p_zero.y < p_max.y);
    }

    #[test]
    fn spatial_aligned_and_cross_quad_decomposition_zero_false_negatives() {
        let codec = SpatialMortonCodec::<ScalarMortonInterleaver>::default_32bit();
        assert!(!codec.is_lossy());

        // Aligned 2x2 quad [0, 1] x [0, 1] => single exact interval [0, 3]
        assert_eq!(
            codec.encode_range_query(&SpatialPoint2D::new(0, 0), &SpatialPoint2D::new(1, 1)),
            RangeProjection::Exact(0, 3)
        );

        // Cross-quad 2x2 box [1, 2] x [1, 2] => 4 exact Z-order points (3, 6, 9, 12)
        let proj = codec.encode_range_query(&SpatialPoint2D::new(1, 1), &SpatialPoint2D::new(2, 2));
        let RangeProjection::MultiInterval(intervals) = proj else {
            panic!("expected MultiInterval, got {proj:?}");
        };
        assert_eq!(intervals.as_slice(), &[(3, 3), (6, 6), (9, 9), (12, 12)]);

        // Exhaustive 0-FN check on every point in [1, 2] x [1, 2]
        for x in 1..=2 {
            for y in 1..=2 {
                let z = codec.encode_key(&SpatialPoint2D::new(x, y)).unwrap();
                assert!(intervals.iter().any(|&(lo, hi)| lo <= z && z <= hi));
            }
        }

        // Same box with k_max = 3 exceeds split limit
        let tight = SpatialMortonCodec::<ScalarMortonInterleaver>::new(32, 0, 3).unwrap();
        assert_eq!(
            tight.encode_range_query(&SpatialPoint2D::new(1, 1), &SpatialPoint2D::new(2, 2)),
            RangeProjection::Bypass(BypassReason::SpatialSplitLimitExceeded)
        );
    }

    #[test]
    fn spatial_bypasses_and_coarsening() {
        let codec = SpatialMortonCodec::<ScalarMortonInterleaver>::new(8, 2, 4).unwrap();
        assert!(codec.is_lossy());
        assert_eq!(codec.max_coord(), 255);

        assert!(codec.encode_key(&SpatialPoint2D::new(256, 0)).is_err());
        assert_eq!(
            codec.encode_point_query(&SpatialPoint2D::new(0, 256)),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&SpatialPoint2D::new(10, 5), &SpatialPoint2D::new(9, 10)),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            codec.encode_range_query(&SpatialPoint2D::new(0, 0), &SpatialPoint2D::new(256, 10)),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );
        // Box [0, 7] x [0, 7] shifted by 2 becomes [0, 1] x [0, 1] => Coarsened(0, 3)
        assert_eq!(
            codec.encode_range_query(&SpatialPoint2D::new(0, 0), &SpatialPoint2D::new(7, 7)),
            RangeProjection::Coarsened(0, 3)
        );
    }
}
