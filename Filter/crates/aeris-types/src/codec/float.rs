//! Order-preserving bounded fixed-resolution quantization codecs for `f64` and `f32`.
//!
//! IEEE-754 floating-point keys on a finite domain `[min_bound, max_bound]` are quantized
//! via `floor((x - min_bound) * scale)` for key insertion and point queries, and via
//! conservative inclusive rounding `[floor(lo), ceil(hi)]` for range queries so zero false
//! negatives hold strictly.

#![forbid(unsafe_code)]

use crate::codec::{BypassReason, KeyCodec, PointProjection, RangeProjection};
use crate::error::{AerisError, AerisResult};
use serde::{Deserialize, Serialize};

/// Upper bound on quantized span (`2^53`) guaranteeing exact integer representation
/// without precision loss when converting `f64` to `u64`.
const MAX_EXACT_FLOAT_SPAN: f64 = (1u64 << 53) as f64;

/// Normalizes IEEE-754 negative zero (`-0.0`) to canonical positive zero (`+0.0`).
#[inline]
#[must_use]
fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Validated finite-domain quantization parameters shared by [`F64QuantCodec`] and
/// [`F32QuantCodec`].
///
/// # Mathematical Invariants
/// - `min_bound` and `max_bound` are finite, `-0.0`-normalized, with `min_bound < max_bound`.
/// - `scale` is strictly positive and finite.
/// - `span = ceil((max_bound - min_bound) * scale)` is finite and `<= 2^53`, ensuring exact
///   `f64`-to-`u64` integer conversion.
/// - For all `a <= b` in `[min_bound, max_bound]`,
///   `quantize_floor(a) <= quantize_floor(b) <= quantize_ceil(b)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloatQuantConfig {
    min_bound: f64,
    max_bound: f64,
    scale: f64,
    max_quantized: u64,
}

impl FloatQuantConfig {
    /// Creates and validates a [`FloatQuantConfig`] for finite domain
    /// `[min_bound, max_bound]` at resolution `scale` buckets per unit.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if:
    /// - any parameter is `NaN` or infinite,
    /// - `min_bound >= max_bound`,
    /// - `scale <= 0.0`, or
    /// - `(max_bound - min_bound) * scale` overflows to infinity or exceeds `2^53`.
    pub fn new(min_bound: f64, max_bound: f64, scale: f64) -> AerisResult<Self> {
        if !min_bound.is_finite() || !max_bound.is_finite() || !scale.is_finite() {
            return Err(AerisError::InvalidConfig(
                "FloatQuantConfig bounds and scale must be finite".to_owned(),
            ));
        }
        let min_bound = normalize_zero(min_bound);
        let max_bound = normalize_zero(max_bound);
        if min_bound >= max_bound {
            return Err(AerisError::InvalidConfig(format!(
                "FloatQuantConfig requires min_bound ({min_bound}) < max_bound ({max_bound})"
            )));
        }
        if scale <= 0.0 {
            return Err(AerisError::InvalidConfig(format!(
                "FloatQuantConfig requires scale ({scale}) > 0.0"
            )));
        }
        let width = max_bound - min_bound;
        let scaled_span = width * scale;
        if !width.is_finite() || !scaled_span.is_finite() {
            return Err(AerisError::InvalidConfig(
                "FloatQuantConfig quantized span overflowed f64".to_owned(),
            ));
        }
        let span = scaled_span.ceil();
        if !span.is_finite() || span > MAX_EXACT_FLOAT_SPAN {
            return Err(AerisError::InvalidConfig(format!(
                "FloatQuantConfig quantized span ({span}) exceeds 2^53 exact f64 integer limit"
            )));
        }
        Ok(Self {
            min_bound,
            max_bound,
            scale,
            max_quantized: span as u64,
        })
    }

    /// Returns the inclusive lower domain bound (normalized so `-0.0` becomes `+0.0`).
    #[inline]
    #[must_use]
    pub const fn min_bound(&self) -> f64 {
        self.min_bound
    }

    /// Returns the inclusive upper domain bound (normalized so `-0.0` becomes `+0.0`).
    #[inline]
    #[must_use]
    pub const fn max_bound(&self) -> f64 {
        self.max_bound
    }

    /// Returns the quantization multiplier `scale` (buckets per unit).
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns the maximum quantized `u64` bucket index `ceil((max_bound - min_bound) * scale)`.
    #[inline]
    #[must_use]
    pub const fn max_quantized(&self) -> u64 {
        self.max_quantized
    }

    /// Quantizes `x` downward (`floor((x - min_bound) * scale)`), clamped to
    /// `[0, max_quantized]`.
    ///
    /// `-0.0` is normalized to `+0.0` prior to quantization.
    #[inline]
    #[must_use]
    pub fn quantize_floor(&self, x: f64) -> u64 {
        let x = normalize_zero(x);
        let scaled = ((x - self.min_bound) * self.scale).floor();
        self.clamp_quantized(scaled)
    }

    /// Quantizes `x` upward (`ceil((x - min_bound) * scale)`), clamped to
    /// `[0, max_quantized]`.
    ///
    /// `-0.0` is normalized to `+0.0` prior to quantization.
    #[inline]
    #[must_use]
    pub fn quantize_ceil(&self, x: f64) -> u64 {
        let x = normalize_zero(x);
        let scaled = ((x - self.min_bound) * self.scale).ceil();
        self.clamp_quantized(scaled)
    }

    /// Clamps a floored or ceiled scaled floating-point bucket index into `[0, max_quantized]`.
    #[inline]
    #[must_use]
    fn clamp_quantized(&self, scaled: f64) -> u64 {
        if !scaled.is_finite() {
            return if scaled.is_infinite() && scaled.is_sign_positive() {
                self.max_quantized
            } else {
                0
            };
        }
        if scaled <= 0.0 {
            return 0;
        }
        if scaled >= self.max_quantized as f64 {
            return self.max_quantized;
        }
        (scaled as u64).min(self.max_quantized)
    }

    /// Encodes a finite in-domain `f64` value for key insertion.
    #[inline]
    fn encode_f64_key(&self, raw: f64) -> AerisResult<u64> {
        if !raw.is_finite() {
            return Err(AerisError::EncodingError(format!(
                "cannot encode non-finite float ({raw})"
            )));
        }
        let x = normalize_zero(raw);
        if x < self.min_bound || x > self.max_bound {
            return Err(AerisError::EncodingError(format!(
                "float value ({x}) outside configured domain [{}, {}]",
                self.min_bound, self.max_bound
            )));
        }
        Ok(self.quantize_floor(x))
    }

    /// Projects a point query for an `f64` value.
    #[inline]
    fn project_f64_point(&self, raw: f64) -> PointProjection {
        if !raw.is_finite() {
            return PointProjection::Bypass(BypassReason::NonFiniteFloat);
        }
        let x = normalize_zero(raw);
        if x < self.min_bound || x > self.max_bound {
            return PointProjection::Bypass(BypassReason::OutOfDomain);
        }
        PointProjection::Encoded(self.quantize_floor(x))
    }

    /// Projects a closed range query `[raw_lo, raw_hi]` with conservative `[floor, ceil]`
    /// rounding so zero false negatives hold strictly.
    #[inline]
    fn project_f64_range(&self, raw_lo: f64, raw_hi: f64) -> RangeProjection {
        if !raw_lo.is_finite() || !raw_hi.is_finite() {
            return RangeProjection::Bypass(BypassReason::NonFiniteFloat);
        }
        let lo = normalize_zero(raw_lo);
        let hi = normalize_zero(raw_hi);
        if lo > hi {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        if lo < self.min_bound || hi > self.max_bound {
            return RangeProjection::Bypass(BypassReason::OutOfDomain);
        }
        RangeProjection::Coarsened(self.quantize_floor(lo), self.quantize_ceil(hi))
    }
}

/// Lossy, order-preserving fixed-resolution quantization codec for SQL `DOUBLE PRECISION`
/// (`f64`) columns.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct F64QuantCodec {
    config: FloatQuantConfig,
}

impl F64QuantCodec {
    /// Creates an [`F64QuantCodec`] with validated domain `[min_bound, max_bound]` and `scale`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if [`FloatQuantConfig::new`] rejects the parameters.
    pub fn new(min_bound: f64, max_bound: f64, scale: f64) -> AerisResult<Self> {
        Ok(Self {
            config: FloatQuantConfig::new(min_bound, max_bound, scale)?,
        })
    }

    /// Wraps an already-validated [`FloatQuantConfig`].
    #[inline]
    #[must_use]
    pub const fn from_config(config: FloatQuantConfig) -> Self {
        Self { config }
    }

    /// Returns the underlying [`FloatQuantConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> FloatQuantConfig {
        self.config
    }
}

impl KeyCodec for F64QuantCodec {
    type Key = f64;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        self.config.encode_f64_key(*key)
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        self.config.project_f64_point(*key)
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        self.config.project_f64_range(*start, *end)
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        true
    }
}

/// Lossy, order-preserving fixed-resolution quantization codec for SQL `REAL` (`f32`) columns.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct F32QuantCodec {
    config: FloatQuantConfig,
}

impl F32QuantCodec {
    /// Creates an [`F32QuantCodec`] with validated domain `[min_bound, max_bound]` and `scale`.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if [`FloatQuantConfig::new`] rejects the parameters.
    pub fn new(min_bound: f64, max_bound: f64, scale: f64) -> AerisResult<Self> {
        Ok(Self {
            config: FloatQuantConfig::new(min_bound, max_bound, scale)?,
        })
    }

    /// Wraps an already-validated [`FloatQuantConfig`].
    #[inline]
    #[must_use]
    pub const fn from_config(config: FloatQuantConfig) -> Self {
        Self { config }
    }

    /// Returns the underlying [`FloatQuantConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> FloatQuantConfig {
        self.config
    }
}

impl KeyCodec for F32QuantCodec {
    type Key = f32;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        self.config.encode_f64_key(f64::from(*key))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        self.config.project_f64_point(f64::from(*key))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        self.config
            .project_f64_range(f64::from(*start), f64::from(*end))
    }

    #[inline]
    fn is_lossy(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_quant_config_validation() {
        assert!(FloatQuantConfig::new(f64::NAN, 10.0, 1.0).is_err());
        assert!(FloatQuantConfig::new(0.0, f64::INFINITY, 1.0).is_err());
        assert!(FloatQuantConfig::new(0.0, 10.0, f64::NAN).is_err());
        assert!(FloatQuantConfig::new(10.0, 10.0, 1.0).is_err());
        assert!(FloatQuantConfig::new(10.0, 5.0, 1.0).is_err());
        assert!(FloatQuantConfig::new(0.0, 10.0, 0.0).is_err());
        assert!(FloatQuantConfig::new(0.0, 10.0, -1.0).is_err());
        assert!(FloatQuantConfig::new(-f64::MAX, f64::MAX, 1.0).is_err());
        // Span > 2^53 rejected
        assert!(FloatQuantConfig::new(0.0, (1u64 << 53) as f64 + 2.0, 1.0).is_err());

        let cfg = FloatQuantConfig::new(-0.0, 100.0, 10.0).unwrap();
        assert_eq!(cfg.min_bound().to_bits(), 0.0f64.to_bits());
        assert_eq!(cfg.max_quantized(), 1000);
    }

    #[test]
    fn f64_and_f32_codecs_zero_false_negatives_and_bypasses() {
        let codec64 = F64QuantCodec::new(-100.0, 100.0, 100.0).unwrap();
        assert!(codec64.is_lossy());

        // -0.0 and +0.0 encode identically
        assert_eq!(
            codec64.encode_key(&-0.0).unwrap(),
            codec64.encode_key(&0.0).unwrap()
        );
        assert_eq!(
            codec64.encode_point_query(&-0.0),
            codec64.encode_point_query(&0.0)
        );

        // Non-finite bypasses
        assert!(codec64.encode_key(&f64::NAN).is_err());
        assert!(codec64.encode_key(&f64::INFINITY).is_err());
        assert_eq!(
            codec64.encode_point_query(&f64::NAN),
            PointProjection::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            codec64.encode_range_query(&0.0, &f64::INFINITY),
            RangeProjection::Bypass(BypassReason::NonFiniteFloat)
        );

        // Out-of-domain and inverted range bypasses
        assert!(codec64.encode_key(&100.1).is_err());
        assert_eq!(
            codec64.encode_point_query(&-100.1),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec64.encode_range_query(&10.0, &-10.0),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            codec64.encode_range_query(&-100.1, &10.0),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );

        // Conservative [floor, ceil] rounding covers all interior keys
        let RangeProjection::Coarsened(lo, hi) = codec64.encode_range_query(&1.234, &1.236) else {
            panic!("expected Coarsened");
        };
        let k = codec64.encode_key(&1.235).unwrap();
        assert!(lo <= k && k <= hi);

        let codec32 = F32QuantCodec::new(-10.0, 10.0, 10.0).unwrap();
        assert!(codec32.is_lossy());
        assert_eq!(
            codec32.encode_point_query(&f32::NEG_INFINITY),
            PointProjection::Bypass(BypassReason::NonFiniteFloat)
        );
        let k32 = codec32.encode_key(&2.5f32).unwrap();
        assert_eq!(
            codec32.encode_point_query(&2.5f32),
            PointProjection::Encoded(k32)
        );
    }
}
