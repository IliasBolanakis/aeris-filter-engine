//! Lossless bit-packed composite `(eq_col, range_col)` key codec.
//!
//! Supports SQL composite predicates of the form
//! `WHERE eq_col = C AND range_col BETWEEN a AND b` by packing `eq_col` into the
//! high `eq_bits` and `range_col` into the low `range_bits` of a single `u64`.

#![forbid(unsafe_code)]

use crate::codec::{BypassReason, KeyCodec, PointProjection, RangeProjection};
use crate::error::{AerisError, AerisResult};
use serde::{Deserialize, Serialize};

/// Composite `(equality_prefix, range_suffix)` domain key for bit-packed multi-column
/// SQL predicates (`WHERE eq_col = c AND range_col BETWEEN a AND b`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct CompositeKey {
    /// Equality-prefix column component packed into the high bits.
    pub eq: u64,
    /// Range-query column component packed into the low bits.
    pub range: u64,
}

impl CompositeKey {
    /// Creates a new [`CompositeKey`] from `(eq, range)` components.
    #[inline]
    #[must_use]
    pub const fn new(eq: u64, range: u64) -> Self {
        Self { eq, range }
    }
}

/// Lossless bit-packing codec for [`CompositeKey`] with configurable `eq_bits` and
/// `range_bits` satisfying `eq_bits >= 1`, `range_bits >= 1`, and `eq_bits + range_bits <= 64`.
///
/// # Encoding Layout
/// `encoded = (eq << range_bits) | range` where `eq <= (1 << eq_bits) - 1` and
/// `range <= (1 << range_bits) - 1`.
///
/// Within any fixed `eq` prefix, encoding is strictly monotonic in `range`. Range queries
/// spanning distinct `eq` prefixes (`lo.eq != hi.eq`) bypass the filter with
/// [`BypassReason::CompositePrefixMismatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompositeCodec {
    eq_bits: u8,
    range_bits: u8,
}

impl CompositeCodec {
    /// Creates a validated [`CompositeCodec`] allocating `eq_bits` to the equality prefix
    /// and `range_bits` to the range suffix.
    ///
    /// # Errors
    /// Returns [`AerisError::InvalidConfig`] if `eq_bits == 0`, `range_bits == 0`, or
    /// `eq_bits + range_bits > 64`.
    pub fn new(eq_bits: u8, range_bits: u8) -> AerisResult<Self> {
        if eq_bits < 1 || range_bits < 1 {
            return Err(AerisError::InvalidConfig(format!(
                "CompositeCodec requires eq_bits >= 1 and range_bits >= 1 (got eq_bits={eq_bits}, range_bits={range_bits})"
            )));
        }
        let total = u16::from(eq_bits) + u16::from(range_bits);
        if total > 64 {
            return Err(AerisError::InvalidConfig(format!(
                "CompositeCodec bit width ({eq_bits} + {range_bits} = {total}) exceeds 64 bits"
            )));
        }
        Ok(Self {
            eq_bits,
            range_bits,
        })
    }

    /// Returns the bit width allocated to the equality prefix (`1..=63`).
    #[inline]
    #[must_use]
    pub const fn eq_bits(&self) -> u8 {
        self.eq_bits
    }

    /// Returns the bit width allocated to the range suffix (`1..=63`).
    #[inline]
    #[must_use]
    pub const fn range_bits(&self) -> u8 {
        self.range_bits
    }

    /// Returns the inclusive maximum value allowed for [`CompositeKey::eq`].
    #[inline]
    #[must_use]
    pub const fn eq_mask(&self) -> u64 {
        // Guaranteed `1 <= eq_bits <= 63` by constructor invariant.
        (1u64 << (self.eq_bits as u32)) - 1
    }

    /// Returns the inclusive maximum value allowed for [`CompositeKey::range`].
    #[inline]
    #[must_use]
    pub const fn range_mask(&self) -> u64 {
        // Guaranteed `1 <= range_bits <= 63` by constructor invariant.
        (1u64 << (self.range_bits as u32)) - 1
    }

    /// Unpacks a bit-packed `u64` back into its constituent [`CompositeKey`].
    ///
    /// # Complexity
    /// `O(1)` time, `O(1)` space, zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn decode(&self, encoded: u64) -> CompositeKey {
        let range = encoded & self.range_mask();
        let eq = (encoded >> (self.range_bits as u32)) & self.eq_mask();
        CompositeKey { eq, range }
    }

    /// Packs validated `(eq, range)` values into a single `u64`.
    #[inline]
    #[must_use]
    const fn pack_unchecked(&self, eq: u64, range: u64) -> u64 {
        (eq << (self.range_bits as u32)) | range
    }
}

impl KeyCodec for CompositeCodec {
    type Key = CompositeKey;

    #[inline]
    fn encode_key(&self, key: &Self::Key) -> AerisResult<u64> {
        if key.eq > self.eq_mask() {
            return Err(AerisError::EncodingError(format!(
                "composite eq component ({}) exceeds {}-bit maximum ({})",
                key.eq,
                self.eq_bits,
                self.eq_mask()
            )));
        }
        if key.range > self.range_mask() {
            return Err(AerisError::EncodingError(format!(
                "composite range component ({}) exceeds {}-bit maximum ({})",
                key.range,
                self.range_bits,
                self.range_mask()
            )));
        }
        Ok(self.pack_unchecked(key.eq, key.range))
    }

    #[inline]
    fn encode_point_query(&self, key: &Self::Key) -> PointProjection {
        if key.eq > self.eq_mask() || key.range > self.range_mask() {
            return PointProjection::Bypass(BypassReason::OutOfDomain);
        }
        PointProjection::Encoded(self.pack_unchecked(key.eq, key.range))
    }

    #[inline]
    fn encode_range_query(&self, start: &Self::Key, end: &Self::Key) -> RangeProjection {
        if start.eq != end.eq {
            return RangeProjection::Bypass(BypassReason::CompositePrefixMismatch);
        }
        if start.eq > self.eq_mask()
            || start.range > self.range_mask()
            || end.range > self.range_mask()
        {
            return RangeProjection::Bypass(BypassReason::OutOfDomain);
        }
        if start.range > end.range {
            return RangeProjection::Bypass(BypassReason::InvertedRange);
        }
        RangeProjection::Exact(
            self.pack_unchecked(start.eq, start.range),
            self.pack_unchecked(start.eq, end.range),
        )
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
    fn composite_validation_and_round_trip() {
        assert!(CompositeCodec::new(0, 64).is_err());
        assert!(CompositeCodec::new(64, 0).is_err());
        assert!(CompositeCodec::new(33, 32).is_err());
        assert!(CompositeCodec::new(200, 200).is_err());

        let codec = CompositeCodec::new(24, 40).unwrap();
        assert!(!codec.is_lossy());
        let key = CompositeKey::new(0x00AB_CDEF, 0x0000_00FF_1234_5678);
        let enc = codec.encode_key(&key).unwrap();
        assert_eq!(codec.decode(enc), key);
    }

    #[test]
    fn composite_query_bypasses_and_exact_ranges() {
        let codec = CompositeCodec::new(16, 48).unwrap();

        // Prefix mismatch bypass
        assert_eq!(
            codec.encode_range_query(&CompositeKey::new(1, 10), &CompositeKey::new(2, 20)),
            RangeProjection::Bypass(BypassReason::CompositePrefixMismatch)
        );
        // Out of domain bypass
        assert_eq!(
            codec.encode_point_query(&CompositeKey::new(1 << 16, 0)),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&CompositeKey::new(1, 0), &CompositeKey::new(1, 1u64 << 48)),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );
        // Inverted range bypass
        assert_eq!(
            codec.encode_range_query(&CompositeKey::new(5, 100), &CompositeKey::new(5, 50)),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        // Exact match
        let lo = CompositeKey::new(5, 10);
        let hi = CompositeKey::new(5, 20);
        assert_eq!(
            codec.encode_range_query(&lo, &hi),
            RangeProjection::Exact(
                codec.encode_key(&lo).unwrap(),
                codec.encode_key(&hi).unwrap()
            )
        );
    }
}
