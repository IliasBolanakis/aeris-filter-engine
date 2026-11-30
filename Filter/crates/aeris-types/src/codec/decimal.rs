//! Lossless, order-preserving fixed-point `DECIMAL(p, s)` codec (`1 <= p <= 18`).
//!
//! Fixed-point decimal values are represented as scaled signed 64-bit integers
//! `scaled = round(value * 10^s)` bounded strictly to `[-max_scaled, max_scaled]`
//! where `max_scaled = 10^p - 1`, and mapped bijectively onto `u64` via sign-bit
//! flipping (`(val as u64) ^ (1u64 << 63)`).

#![forbid(unsafe_code)]

use crate::codec::{BypassReason, KeyCodec, PointProjection, RangeProjection};
use crate::error::{AerisError, AerisResult};
use serde::{Deserialize, Serialize};

/// Maximum decimal precision `p` supported in a signed 64-bit scaled integer (`10^18 - 1 < i64::MAX`).
const MAX_DECIMAL_PRECISION: u8 = 18;

/// Lossless order-preserving codec for SQL `DECIMAL(precision, scale)` columns with
/// `1 <= precision <= 18` and `0 <= scale <= precision`.
///
/// # Domain Invariant
/// Every valid scaled value `v: i64` lies in `[-max_scaled, max_scaled]` where
/// `max_scaled = 10^precision - 1`. Values outside this finite domain are rejected by
/// [`KeyCodec::encode_key`] and bypassed with [`BypassReason::OutOfDomain`] on queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecimalCodec {
    precision: u8,
    scale: u8,
    max_scaled: i64,
}

impl DecimalCodec {
    /// Creates a new [`DecimalCodec`] for `DECIMAL(precision, scale)`.
    ///
    /// # Preconditions
    /// - `1 <= precision <= 18`
    /// - `0 <= scale <= precision`
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `precision` or `scale` violates these bounds.
    pub fn new(precision: u8, scale: u8) -> AerisResult<Self> {
        if !(1..=MAX_DECIMAL_PRECISION).contains(&precision) {
            return Err(AerisError::InvalidConfig(format!(
                "DECIMAL precision ({precision}) must be in 1..={MAX_DECIMAL_PRECISION}"
            )));
        }
        if scale > precision {
            return Err(AerisError::InvalidConfig(format!(
                "DECIMAL scale ({scale}) cannot exceed precision ({precision})"
            )));
        }
        let max_scaled = 10_i64.pow(u32::from(precision)) - 1;
        Ok(Self {
            precision,
            scale,
            max_scaled,
        })
    }

    /// Returns the configured decimal precision `p` (`1..=18`).
    #[inline]
    #[must_use]
    pub const fn precision(&self) -> u8 {
        self.precision
    }

    /// Returns the configured decimal scale `s` (`0..=precision`).
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> u8 {
        self.scale
    }

    /// Returns the maximum representable scaled magnitude `10^precision - 1`.
    #[inline]
    #[must_use]
    pub const fn max_scaled(&self) -> i64 {
        self.max_scaled
    }

    /// Returns the scaling factor `10^scale`.
    #[inline]
    #[must_use]
    pub const fn scale_factor(&self) -> i64 {
        10_i64.pow(self.scale as u32)
    }

    /// Constructs a validated scaled `i64` decimal value from its integer (`whole`) and
    /// fractional (`frac`) parts.
    ///
    /// # Sign & Magnitude Semantics
    /// Let `factor = 10^scale`.
    /// - The fractional magnitude must strictly satisfy `|frac| < factor` (when `scale == 0`,
    ///   `frac` must be `0`).
    /// - When `whole > 0`: `frac` MUST be non-negative (`frac >= 0`); a negative `frac` with
    ///   positive `whole` is rejected as an ambiguous sign. The result is `whole * factor + frac`.
    /// - When `whole == 0`: `frac` may be positive, zero, or negative (e.g., `from_parts(0, -50)`
    ///   for `-0.50` at `scale = 2`), yielding `frac`.
    /// - When `whole < 0`: BOTH positive and negative `frac` represent the fractional digits of
    ///   the negative decimal (e.g., for `scale = 2`, both `from_parts(-12, 34)` and
    ///   `from_parts(-12, -34)` yield `-1234`, i.e., `-12.34`), computed via checked subtraction
    ///   `whole * factor - |frac|`. This avoids the silent sign-cancellation error of adding a
    ///   positive fractional part to a negative whole part.
    ///
    /// # Errors
    /// Returns [`AerisError::EncodingError`] if:
    /// - `frac == i64::MIN` or `|frac| >= 10^scale`,
    /// - `whole > 0 && frac < 0`,
    /// - intermediate arithmetic overflows `i64`, or
    /// - the scaled result falls outside `[-max_scaled, max_scaled]`.
    pub fn from_parts(&self, whole: i64, frac: i64) -> AerisResult<i64> {
        let factor = self.scale_factor();
        let frac_abs = frac.checked_abs().ok_or_else(|| {
            AerisError::EncodingError("fractional part overflowed i64::abs".to_owned())
        })?;
        if frac_abs >= factor {
            return Err(AerisError::EncodingError(format!(
                "fractional magnitude ({frac_abs}) must be < 10^{} ({factor})",
                self.scale
            )));
        }

        let scaled = if whole > 0 {
            if frac < 0 {
                return Err(AerisError::EncodingError(format!(
                    "positive whole part ({whole}) cannot be paired with negative fractional part ({frac})"
                )));
            }
            whole
                .checked_mul(factor)
                .and_then(|w| w.checked_add(frac))
                .ok_or_else(|| {
                    AerisError::EncodingError("decimal scaling overflowed i64".to_owned())
                })?
        } else if whole < 0 {
            whole
                .checked_mul(factor)
                .and_then(|w| w.checked_sub(frac_abs))
                .ok_or_else(|| {
                    AerisError::EncodingError("negative decimal scaling overflowed i64".to_owned())
                })?
        } else {
            frac
        };

        if !self.in_domain(scaled) {
            return Err(AerisError::EncodingError(format!(
                "scaled decimal {scaled} exceeds DECIMAL({}, {}) domain [-{}, {}]",
                self.precision, self.scale, self.max_scaled, self.max_scaled
            )));
        }
        Ok(scaled)
    }

    /// Returns `true` if `val` lies within `[-self.max_scaled, self.max_scaled]`.
    #[inline]
    #[must_use]
    const fn in_domain(self, val: i64) -> bool {
        val >= -self.max_scaled && val <= self.max_scaled
    }

    /// Encodes an already-validated scaled decimal value via sign-bit flip.
    #[inline]
    #[must_use]
    const fn encode_unchecked(val: i64) -> u64 {
        (val as u64) ^ (1u64 << 63)
    }
}

impl KeyCodec for DecimalCodec {
    type Key = i64;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        let val = *key;
        if val == i64::MIN || !self.in_domain(val) {
            return Err(AerisError::EncodingError(format!(
                "scaled decimal {val} outside DECIMAL({}, {}) domain [-{}, {}]",
                self.precision, self.scale, self.max_scaled, self.max_scaled
            )));
        }
        Ok(Self::encode_unchecked(val))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        let val = *key;
        if val == i64::MIN || !self.in_domain(val) {
            return PointProjection::Bypass(BypassReason::OutOfDomain);
        }
        PointProjection::Encoded(Self::encode_unchecked(val))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        let lo = *start;
        let hi = *end;
        if lo > hi {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        if lo < -self.max_scaled || hi > self.max_scaled {
            return RangeProjection::Bypass(BypassReason::OutOfDomain);
        }
        RangeProjection::Exact(Self::encode_unchecked(lo), Self::encode_unchecked(hi))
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
    fn decimal_config_validation() {
        assert!(DecimalCodec::new(0, 0).is_err());
        assert!(DecimalCodec::new(19, 2).is_err());
        assert!(DecimalCodec::new(5, 6).is_err());

        let codec = DecimalCodec::new(18, 4).unwrap();
        assert_eq!(codec.precision(), 18);
        assert_eq!(codec.scale(), 4);
        assert_eq!(codec.max_scaled(), 999_999_999_999_999_999);
        assert!(!codec.is_lossy());
    }

    #[test]
    fn decimal_from_parts_sign_and_bounds() {
        let codec = DecimalCodec::new(5, 2).unwrap(); // [-999.99, 999.99]
        assert_eq!(codec.from_parts(12, 34).unwrap(), 1234);
        assert_eq!(codec.from_parts(-12, 34).unwrap(), -1234);
        assert_eq!(codec.from_parts(-12, -34).unwrap(), -1234);
        assert_eq!(codec.from_parts(0, -50).unwrap(), -50);
        assert_eq!(codec.from_parts(0, 50).unwrap(), 50);
        assert_eq!(codec.from_parts(999, 99).unwrap(), 99_999);
        assert_eq!(codec.from_parts(-999, 99).unwrap(), -99_999);

        // Reject invalid parts
        assert!(codec.from_parts(12, -34).is_err());
        assert!(codec.from_parts(0, 100).is_err());
        assert!(codec.from_parts(0, -100).is_err());
        assert!(codec.from_parts(1000, 0).is_err());
        assert!(codec.from_parts(-1000, 0).is_err());
        assert!(codec.from_parts(i64::MAX, 0).is_err());
        assert!(codec.from_parts(0, i64::MIN).is_err());
    }

    #[test]
    fn decimal_encode_and_query_projections() {
        let codec = DecimalCodec::new(4, 2).unwrap(); // [-9999, 9999]
        assert!(codec.encode_key(&i64::MIN).is_err());
        assert!(codec.encode_key(&10_000).is_err());
        assert!(codec.encode_key(&-10_000).is_err());

        let enc_neg = codec.encode_key(&-9999).unwrap();
        let enc_zero = codec.encode_key(&0).unwrap();
        let enc_pos = codec.encode_key(&9999).unwrap();
        assert!(enc_neg < enc_zero && enc_zero < enc_pos);

        assert_eq!(
            codec.encode_point_query(&10_000),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&50, &-50),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            codec.encode_range_query(&-10_000, &50),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&-50, &10_000),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&-9999, &9999),
            RangeProjection::Exact(enc_neg, enc_pos)
        );
    }
}
