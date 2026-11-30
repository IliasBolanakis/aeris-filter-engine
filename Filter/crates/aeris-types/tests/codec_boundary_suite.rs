//! Exhaustive unit, boundary, error-contract, and randomized monotonicity/0-FN
//! test suite for all `aeris-types` multi-key-type codecs.

use aeris_types::{
    ceil_div_partition, compare_against_prefix_family, decode_i16, decode_i32, decode_i64,
    encode_i16, encode_i32, encode_i64, extract_timestamp_ms, longest_common_prefix,
    longest_common_prefix_slice, pack_be_floor, pack_be_prefix_upper, recommended_shift_bits,
    AerisError, BypassReason, CompositeCodec, CompositeKey, DateCodec, DecimalCodec, F32QuantCodec,
    F64QuantCodec, FloatQuantConfig, I16Codec, I32Codec, I64Codec, KeyCodec, PointProjection,
    RangeProjection, ScalarMortonInterleaver, ShardPrefixCodec, ShardPrefixMetadata,
    ShardStringPointProjection, ShardStringRangeProjection, ShortStringCodec, SmallIntervals,
    SnowflakeCodec, SpatialMortonCodec, SpatialPoint2D, StringEncodingMode, TemporalUnit,
    TimestampCodec, U16Codec, U32Codec, U64Codec, UuidV4Codec, UuidV7Codec, MAX_MEMENTO_BITS,
    MAX_MULTI_INTERVALS,
};
use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};
use serde::ser::{self, SerializeSeq, SerializeTuple};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Ordering;
use std::fmt;

/// Minimal deterministic SplitMix64 PRNG (zero external dev-dependencies in `aeris-types`).
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u16(&mut self) -> u16 {
        (self.next_u64() >> 48) as u16
    }

    fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }

    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    fn next_i16(&mut self) -> i16 {
        self.next_u16() as i16
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn next_f64_unit(&mut self) -> f64 {
        // Uniform in [0.0, 1.0) using 53 bits of precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Checks whether `encoded` is contained in a non-bypassed [`RangeProjection`].
fn projection_contains(proj: &RangeProjection, encoded: u64) -> bool {
    match proj {
        RangeProjection::Exact(lo, hi) | RangeProjection::Coarsened(lo, hi) => {
            *lo <= encoded && encoded <= *hi
        }
        RangeProjection::MultiInterval(intervals) => intervals
            .iter()
            .any(|&(lo, hi)| lo <= encoded && encoded <= hi),
        RangeProjection::Bypass(_) => true,
    }
}

/// Runs a 2,000-key randomized monotonicity and 0-FN range sweep for any totally-ordered codec.
fn assert_monotonic_and_zero_fn_sweep<C, K>(
    codec: &C,
    mut keys: Vec<K>,
    expect_exact_bijection: bool,
    rng: &mut SplitMix64,
) where
    C: KeyCodec<Key = K>,
    K: Ord + Clone + fmt::Debug,
{
    keys.sort();
    let encoded: Vec<u64> = keys.iter().map(|k| codec.encode_key(k).unwrap()).collect();

    for i in 1..keys.len() {
        assert!(
            encoded[i - 1] <= encoded[i],
            "monotonicity violated at idx {i}: {:?} ({}) vs {:?} ({})",
            keys[i - 1],
            encoded[i - 1],
            keys[i],
            encoded[i]
        );
        if expect_exact_bijection && keys[i - 1] < keys[i] {
            assert!(
                encoded[i - 1] < encoded[i],
                "strict bijection violated at idx {i}: {:?} == {:?} in u64 ({})",
                keys[i - 1],
                keys[i],
                encoded[i]
            );
        }
    }

    for k in &keys {
        assert_eq!(
            codec.encode_point_query(k),
            PointProjection::Encoded(codec.encode_key(k).unwrap())
        );
    }

    for _ in 0..400 {
        let a = rng.next_usize(keys.len());
        let b = rng.next_usize(keys.len());
        let (lo_idx, hi_idx) = if a <= b { (a, b) } else { (b, a) };
        let lo = &keys[lo_idx];
        let hi = &keys[hi_idx];

        let proj = codec.encode_range_query(lo, hi);
        if expect_exact_bijection {
            assert!(
                matches!(proj, RangeProjection::Exact(_, _)),
                "expected Exact projection, got {proj:?}"
            );
        } else {
            assert!(
                !proj.is_bypass(),
                "unexpected bypass on valid sorted endpoints: {proj:?}"
            );
        }

        for idx in lo_idx..=hi_idx {
            assert!(
                projection_contains(&proj, encoded[idx]),
                "0-FN violated for key {:?} (enc={}) in [{:?}, {:?}] -> {:?}",
                keys[idx],
                encoded[idx],
                lo,
                hi,
                proj
            );
        }
    }
}

#[test]
fn integer_codecs_boundaries_unbounded_inverted_and_random_sweeps() {
    // 1. Exact boundary sweeps & sign-flip round-trips for i16, i32, i64.
    let i16_edges = [
        i16::MIN,
        i16::MIN + 1,
        -2,
        -1,
        0,
        1,
        2,
        i16::MAX - 1,
        i16::MAX,
    ];
    for pair in i16_edges.windows(2) {
        assert!(encode_i16(pair[0]) < encode_i16(pair[1]));
        assert_eq!(decode_i16(encode_i16(pair[0])), pair[0]);
    }
    assert_eq!(decode_i16(encode_i16(i16::MAX)), i16::MAX);
    assert_eq!(encode_i16(i16::MIN), 0);
    assert_eq!(encode_i16(-1), 0x7FFF);
    assert_eq!(encode_i16(0), 0x8000);
    assert_eq!(encode_i16(i16::MAX), u16::MAX as u64);

    let i32_edges = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
    for pair in i32_edges.windows(2) {
        assert!(encode_i32(pair[0]) < encode_i32(pair[1]));
        assert_eq!(decode_i32(encode_i32(pair[0])), pair[0]);
    }
    assert_eq!(decode_i32(encode_i32(i32::MAX)), i32::MAX);
    assert_eq!(encode_i32(i32::MIN), 0);
    assert_eq!(encode_i32(-1), 0x7FFF_FFFF);
    assert_eq!(encode_i32(0), 0x8000_0000);
    assert_eq!(encode_i32(i32::MAX), u32::MAX as u64);

    let i64_edges = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    for pair in i64_edges.windows(2) {
        assert!(encode_i64(pair[0]) < encode_i64(pair[1]));
        assert_eq!(decode_i64(encode_i64(pair[0])), pair[0]);
    }
    assert_eq!(decode_i64(encode_i64(i64::MAX)), i64::MAX);
    assert_eq!(encode_i64(i64::MIN), 0);
    assert_eq!(encode_i64(-1), 0x7FFF_FFFF_FFFF_FFFF);
    assert_eq!(encode_i64(0), 0x8000_0000_0000_0000);
    assert_eq!(encode_i64(i64::MAX), u64::MAX);

    // 2. Inverted & one-sided/fully unbounded predicates across all 6 integer codecs.
    assert_eq!(
        I16Codec::new().encode_range_query(&1, &-1),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    assert_eq!(
        I32Codec::new().encode_range_query(&0, &-1),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    assert_eq!(
        I64Codec::new().encode_range_query(&i64::MAX, &i64::MIN),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    assert_eq!(
        U16Codec::new().encode_range_query(&10, &9),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    assert_eq!(
        U32Codec::new().encode_range_query(&u32::MAX, &0),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    assert_eq!(
        U64Codec::new().encode_range_query(&u64::MAX, &(u64::MAX - 1)),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );

    assert_eq!(
        I64Codec::new().encode_optional_range_query(Some(&0), None),
        RangeProjection::Bypass(BypassReason::UnboundedPredicate)
    );
    assert_eq!(
        I64Codec::new().encode_optional_range_query(None, Some(&0)),
        RangeProjection::Bypass(BypassReason::UnboundedPredicate)
    );
    assert_eq!(
        U64Codec::new().encode_optional_range_query(None, None),
        RangeProjection::Bypass(BypassReason::UnboundedPredicate)
    );
    assert_eq!(
        I64Codec::new().encode_optional_range_query(Some(&-1), Some(&1)),
        RangeProjection::Exact(encode_i64(-1), encode_i64(1))
    );

    // 3. 2,000-key randomized monotonicity & 0-FN sweeps for all 6 integer codecs.
    let mut rng = SplitMix64::new(0x1111_0001);
    let mut i16_keys: Vec<i16> = (0..2_000).map(|_| rng.next_i16()).collect();
    i16_keys.extend(i16_edges);
    assert_monotonic_and_zero_fn_sweep(&I16Codec::new(), i16_keys, true, &mut rng);

    let mut i32_keys: Vec<i32> = (0..2_000).map(|_| rng.next_i32()).collect();
    i32_keys.extend(i32_edges);
    assert_monotonic_and_zero_fn_sweep(&I32Codec::new(), i32_keys, true, &mut rng);

    let mut i64_keys: Vec<i64> = (0..2_000).map(|_| rng.next_i64()).collect();
    i64_keys.extend(i64_edges);
    assert_monotonic_and_zero_fn_sweep(&I64Codec::new(), i64_keys, true, &mut rng);

    let mut u16_keys: Vec<u16> = (0..2_000).map(|_| rng.next_u16()).collect();
    u16_keys.extend([0, 1, u16::MAX - 1, u16::MAX]);
    assert_monotonic_and_zero_fn_sweep(&U16Codec::new(), u16_keys, true, &mut rng);

    let mut u32_keys: Vec<u32> = (0..2_000).map(|_| rng.next_u32()).collect();
    u32_keys.extend([0, 1, u32::MAX - 1, u32::MAX]);
    assert_monotonic_and_zero_fn_sweep(&U32Codec::new(), u32_keys, true, &mut rng);

    let mut u64_keys: Vec<u64> = (0..2_000).map(|_| rng.next_u64()).collect();
    u64_keys.extend([0, 1, u64::MAX / 2, u64::MAX - 1, u64::MAX]);
    assert_monotonic_and_zero_fn_sweep(&U64Codec::new(), u64_keys, true, &mut rng);
}

#[test]
fn temporal_codecs_all_units_shift_boundaries_recommendations_and_sweeps() {
    // 1. Invalid shifts rejected.
    assert!(matches!(
        DateCodec::new(32),
        Err(AerisError::InvalidConfig(_))
    ));
    assert!(matches!(
        DateCodec::new(255),
        Err(AerisError::InvalidConfig(_))
    ));
    for unit in [
        TemporalUnit::Days,
        TemporalUnit::Seconds,
        TemporalUnit::Milliseconds,
        TemporalUnit::Microseconds,
        TemporalUnit::Nanoseconds,
    ] {
        assert!(matches!(
            TimestampCodec::new(unit, 64),
            Err(AerisError::InvalidConfig(_))
        ));
        assert!(matches!(
            TimestampCodec::new(unit, 255),
            Err(AerisError::InvalidConfig(_))
        ));
    }

    // 2. DateCodec shift boundaries (0, 1, 8, 16, 31) across pre-1970, epoch 0, MIN/MAX.
    for shift in [0u8, 1, 8, 16, 31] {
        let codec = DateCodec::new(shift).unwrap();
        assert_eq!(codec.shift_bits(), shift);
        assert_eq!(codec.is_lossy(), shift > 0);
        let edges = [
            i32::MIN,
            i32::MIN + 1,
            -365_000,
            -1,
            0,
            1,
            365_000,
            i32::MAX - 1,
            i32::MAX,
        ];
        for pair in edges.windows(2) {
            assert!(codec.encode_key(&pair[0]).unwrap() <= codec.encode_key(&pair[1]).unwrap());
        }
        assert_eq!(
            codec.encode_range_query(&10, &-10),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
        assert_eq!(
            codec.encode_optional_range_query(Some(&0), None),
            RangeProjection::Bypass(BypassReason::UnboundedPredicate)
        );
        let proj = codec.encode_range_query(&i32::MIN, &i32::MAX);
        if shift == 0 {
            assert_eq!(proj, RangeProjection::Exact(0, u32::MAX as u64));
        } else {
            assert_eq!(
                proj,
                RangeProjection::Coarsened(0, (u32::MAX as u64) >> shift)
            );
        }
    }

    // 3. TimestampCodec across all 5 TemporalUnits and shift boundaries (0, 1, 8, 16, 63).
    let units = [
        TemporalUnit::Days,
        TemporalUnit::Seconds,
        TemporalUnit::Milliseconds,
        TemporalUnit::Microseconds,
        TemporalUnit::Nanoseconds,
    ];
    for unit in units {
        for shift in [0u8, 1, 8, 16, 63] {
            let codec = TimestampCodec::new(unit, shift).unwrap();
            assert_eq!(codec.unit(), unit);
            assert_eq!(codec.shift_bits(), shift);
            assert_eq!(codec.is_lossy(), shift > 0);

            let min_enc = codec.encode_key(&i64::MIN).unwrap();
            let neg_enc = codec.encode_key(&-1_000_000_000).unwrap();
            let zero_enc = codec.encode_key(&0).unwrap();
            let pos_enc = codec.encode_key(&1_000_000_000).unwrap();
            let max_enc = codec.encode_key(&i64::MAX).unwrap();
            assert!(
                min_enc <= neg_enc
                    && neg_enc <= zero_enc
                    && zero_enc <= pos_enc
                    && pos_enc <= max_enc
            );
            assert_eq!(min_enc, 0);
            assert_eq!(max_enc, u64::MAX >> shift);

            assert_eq!(
                codec.encode_range_query(&1, &-1),
                RangeProjection::Bypass(BypassReason::InvertedRange)
            );
            let proj = codec.encode_range_query(&-1_000_000_000, &1_000_000_000);
            if shift == 0 {
                assert_eq!(proj, RangeProjection::Exact(neg_enc, pos_enc));
            } else {
                assert_eq!(proj, RangeProjection::Coarsened(neg_enc, pos_enc));
            }
        }
    }

    // 4. recommended_shift_bits guarantees windows fit within m <= MAX_MEMENTO_BITS (20).
    let windows = [
        0u64,
        1,
        32,
        1_024,
        1_025,
        1 << 20,
        (1 << 20) + 1,
        3_600_000_000,      // 1 hour in microseconds
        86_400_000_000_000, // 1 day in nanoseconds
        1u64 << 45,
        u64::MAX,
    ];
    for target_m in [0u8, 1, 5, 10, 15, MAX_MEMENTO_BITS, 25, 64] {
        let clamped_m = target_m.min(MAX_MEMENTO_BITS);
        let p = 1u128 << u32::from(clamped_m);
        for &w in &windows {
            let s = recommended_shift_bits(w, target_m);
            assert!(s <= 63);
            if w > 0 {
                let bucket_width = 1u128 << u32::from(s);
                let buckets = u128::from(w).div_ceil(bucket_width);
                if clamped_m > 0 || w < u64::MAX {
                    assert!(
                        buckets <= p,
                        "recommended_shift_bits({w}, {target_m})={s} gave {buckets} > 2^{clamped_m}={p}"
                    );
                }
            }
            let ts_codec = TimestampCodec::for_window(TemporalUnit::Microseconds, w, target_m);
            assert_eq!(ts_codec.shift_bits(), s);
        }
    }

    // 5. 2,000-key randomized 0-FN sweeps under exact and coarsened temporal codecs.
    let mut rng = SplitMix64::new(0x2222_0001);
    let date_keys: Vec<i32> = (0..2_000).map(|_| rng.next_i32()).collect();
    assert_monotonic_and_zero_fn_sweep(&DateCodec::exact(), date_keys.clone(), true, &mut rng);
    assert_monotonic_and_zero_fn_sweep(&DateCodec::new(6).unwrap(), date_keys, false, &mut rng);

    let ts_keys: Vec<i64> = (0..2_000).map(|_| rng.next_i64()).collect();
    assert_monotonic_and_zero_fn_sweep(
        &TimestampCodec::exact(TemporalUnit::Nanoseconds),
        ts_keys.clone(),
        true,
        &mut rng,
    );
    assert_monotonic_and_zero_fn_sweep(
        &TimestampCodec::new(TemporalUnit::Microseconds, 14).unwrap(),
        ts_keys,
        false,
        &mut rng,
    );
}

#[test]
fn decimal_codec_all_precisions_from_parts_overflow_and_random_sweep() {
    // 1. Invalid configs rejected.
    assert!(matches!(
        DecimalCodec::new(0, 0),
        Err(AerisError::InvalidConfig(_))
    ));
    assert!(matches!(
        DecimalCodec::new(19, 0),
        Err(AerisError::InvalidConfig(_))
    ));
    assert!(matches!(
        DecimalCodec::new(19, 4),
        Err(AerisError::InvalidConfig(_))
    ));
    assert!(matches!(
        DecimalCodec::new(255, 0),
        Err(AerisError::InvalidConfig(_))
    ));

    // 2. Exhaustive sweep over all valid (p, s) pairs: p = 1..=18, s = 0..=p.
    for p in 1u8..=18 {
        assert!(matches!(
            DecimalCodec::new(p, p + 1),
            Err(AerisError::InvalidConfig(_))
        ));
        let expected_max = 10_i64.pow(u32::from(p)) - 1;
        for s in 0u8..=p {
            let codec = DecimalCodec::new(p, s).unwrap();
            assert_eq!(codec.precision(), p);
            assert_eq!(codec.scale(), s);
            assert_eq!(codec.max_scaled(), expected_max);
            assert_eq!(codec.scale_factor(), 10_i64.pow(u32::from(s)));
            assert!(!codec.is_lossy());

            // Valid boundary points: -max_scaled, -1, 0, 1, +max_scaled.
            let boundaries = [-expected_max, -1, 0, 1, expected_max];
            for pair in boundaries.windows(2) {
                assert!(codec.encode_key(&pair[0]).unwrap() < codec.encode_key(&pair[1]).unwrap());
            }
            assert_eq!(
                codec.encode_range_query(&-expected_max, &expected_max),
                RangeProjection::Exact(
                    codec.encode_key(&-expected_max).unwrap(),
                    codec.encode_key(&expected_max).unwrap()
                )
            );

            // Overflow on insert -> EncodingError, on query -> Bypass(OutOfDomain).
            for bad in [expected_max + 1, -expected_max - 1, i64::MIN, i64::MAX] {
                assert!(matches!(
                    codec.encode_key(&bad),
                    Err(AerisError::EncodingError(_))
                ));
                assert_eq!(
                    codec.encode_point_query(&bad),
                    PointProjection::Bypass(BypassReason::OutOfDomain)
                );
            }
            assert_eq!(
                codec.encode_range_query(&(-expected_max - 1), &0),
                RangeProjection::Bypass(BypassReason::OutOfDomain)
            );
            assert_eq!(
                codec.encode_range_query(&0, &(expected_max + 1)),
                RangeProjection::Bypass(BypassReason::OutOfDomain)
            );
            assert_eq!(
                codec.encode_range_query(&1, &-1),
                RangeProjection::Bypass(BypassReason::InvertedRange)
            );
        }
    }

    // 3. from_parts positive, negative, zero, scale=0, and overflow checks.
    let d_5_2 = DecimalCodec::new(5, 2).unwrap();
    assert_eq!(d_5_2.from_parts(0, 0).unwrap(), 0);
    assert_eq!(d_5_2.from_parts(0, 99).unwrap(), 99);
    assert_eq!(d_5_2.from_parts(0, -99).unwrap(), -99);
    assert_eq!(d_5_2.from_parts(42, 7).unwrap(), 4_207);
    assert_eq!(d_5_2.from_parts(-42, 7).unwrap(), -4_207);
    assert_eq!(d_5_2.from_parts(-42, -7).unwrap(), -4_207);
    assert_eq!(d_5_2.from_parts(999, 99).unwrap(), 99_999);
    assert_eq!(d_5_2.from_parts(-999, 99).unwrap(), -99_999);
    assert!(d_5_2.from_parts(42, -7).is_err());
    assert!(d_5_2.from_parts(0, 100).is_err());
    assert!(d_5_2.from_parts(0, -100).is_err());
    assert!(d_5_2.from_parts(1_000, 0).is_err());
    assert!(d_5_2.from_parts(-1_000, 0).is_err());
    assert!(d_5_2.from_parts(i64::MAX, 0).is_err());
    assert!(d_5_2.from_parts(i64::MIN, 0).is_err());
    assert!(d_5_2.from_parts(0, i64::MIN).is_err());

    let d_4_0 = DecimalCodec::new(4, 0).unwrap();
    assert_eq!(d_4_0.from_parts(-9999, 0).unwrap(), -9999);
    assert!(d_4_0.from_parts(10, 1).is_err());
    assert!(d_4_0.from_parts(-10, -1).is_err());

    // 4. 2,000-key randomized monotonicity & 0-FN sweep on DECIMAL(18, 4).
    let d_18_4 = DecimalCodec::new(18, 4).unwrap();
    let max_s = d_18_4.max_scaled();
    let span = (max_s as u128) * 2 + 1;
    let mut rng = SplitMix64::new(0x3333_0001);
    let mut keys: Vec<i64> = (0..2_000)
        .map(|_| {
            let r = ((u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64())) % span;
            (r as i128 - i128::from(max_s)) as i64
        })
        .collect();
    keys.extend([-max_s, -1, 0, 1, max_s]);
    assert_monotonic_and_zero_fn_sweep(&d_18_4, keys, true, &mut rng);
}

#[test]
fn composite_codec_boundary_widths_overflow_bypasses_and_random_sweep() {
    // 1. Invalid widths rejected.
    for (eq_b, rng_b) in [
        (0, 1),
        (1, 0),
        (0, 64),
        (64, 0),
        (33, 32),
        (63, 2),
        (100, 100),
    ] {
        assert!(matches!(
            CompositeCodec::new(eq_b, rng_b),
            Err(AerisError::InvalidConfig(_))
        ));
    }

    // 2. Valid boundary widths: (1, 63), (63, 1), (16, 48), (32, 32).
    for (eq_b, rng_b) in [(1u8, 63u8), (63, 1), (16, 48), (32, 32)] {
        let codec = CompositeCodec::new(eq_b, rng_b).unwrap();
        assert_eq!(codec.eq_bits(), eq_b);
        assert_eq!(codec.range_bits(), rng_b);
        assert!(!codec.is_lossy());

        let eq_max = codec.eq_mask();
        let rng_max = codec.range_mask();

        // Corner round-trips and ordering.
        let corners = [
            CompositeKey::new(0, 0),
            CompositeKey::new(0, rng_max),
            CompositeKey::new(eq_max, 0),
            CompositeKey::new(eq_max, rng_max),
        ];
        let mut prev = None;
        for c in corners {
            let enc = codec.encode_key(&c).unwrap();
            assert_eq!(codec.decode(enc), c);
            if let Some(p) = prev {
                assert!(p < enc);
            }
            prev = Some(enc);
        }

        // Bit-width overflow on eq and range.
        let bad_eq = CompositeKey::new(eq_max + 1, 0);
        let bad_rng = CompositeKey::new(0, rng_max + 1);
        assert!(matches!(
            codec.encode_key(&bad_eq),
            Err(AerisError::EncodingError(_))
        ));
        assert!(matches!(
            codec.encode_key(&bad_rng),
            Err(AerisError::EncodingError(_))
        ));
        assert_eq!(
            codec.encode_point_query(&bad_eq),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_point_query(&bad_rng),
            PointProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&bad_eq, &bad_eq),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(
            codec.encode_range_query(&CompositeKey::new(0, 0), &bad_rng),
            RangeProjection::Bypass(BypassReason::OutOfDomain)
        );

        // Mismatched prefix -> CompositePrefixMismatch.
        assert_eq!(
            codec.encode_range_query(&CompositeKey::new(0, 0), &CompositeKey::new(eq_max, 0)),
            RangeProjection::Bypass(BypassReason::CompositePrefixMismatch)
        );

        // Inverted range within same prefix -> InvertedRange.
        assert_eq!(
            codec.encode_range_query(&CompositeKey::new(0, rng_max), &CompositeKey::new(0, 0)),
            RangeProjection::Bypass(BypassReason::InvertedRange)
        );
    }

    // 3. 2,000-key randomized monotonicity & same-prefix 0-FN range sweep.
    let codec = CompositeCodec::new(16, 48).unwrap();
    let mut rng = SplitMix64::new(0x4444_0001);
    let mut keys: Vec<CompositeKey> = (0..2_000)
        .map(|_| CompositeKey::new(rng.next_u64() & 0x0007, rng.next_u64() & codec.range_mask()))
        .collect();
    keys.sort();
    for pair in keys.windows(2) {
        let a = codec.encode_key(&pair[0]).unwrap();
        let b = codec.encode_key(&pair[1]).unwrap();
        assert!(a <= b);
        if pair[0] < pair[1] {
            assert!(a < b);
        }
    }

    for tenant in 0u64..8 {
        let group: Vec<CompositeKey> = keys.iter().copied().filter(|k| k.eq == tenant).collect();
        if group.len() < 2 {
            continue;
        }
        for _ in 0..80 {
            let a = rng.next_usize(group.len());
            let b = rng.next_usize(group.len());
            let (lo_i, hi_i) = if a <= b { (a, b) } else { (b, a) };
            let proj = codec.encode_range_query(&group[lo_i], &group[hi_i]);
            assert!(matches!(proj, RangeProjection::Exact(_, _)));
            for k in &group[lo_i..=hi_i] {
                let enc = codec.encode_key(k).unwrap();
                assert!(projection_contains(&proj, enc));
            }
        }
    }
}

#[test]
fn short_string_and_shard_prefix_codecs_boundaries_clamping_and_sweeps() {
    // 1. ShortStringCodec::varchar() edge cases: empty, identical prefixes, >8-byte
    //    truncation collisions, embedded NUL, non-ASCII 0x80..=0xFF.
    let vc = ShortStringCodec::varchar();
    assert!(vc.is_lossy());
    assert_eq!(vc.mode(), StringEncodingMode::Varchar);
    assert_eq!(vc.encode_key(b"").unwrap(), 0);
    assert_eq!(vc.encode_key(b"\x00").unwrap(), 0);
    assert_eq!(
        vc.encode_key(b"abcdefgh_1").unwrap(),
        vc.encode_key(b"abcdefgh_2").unwrap()
    );
    assert!(vc.encode_key(b"a\x00a").unwrap() < vc.encode_key(b"a\x00b").unwrap());
    assert!(vc.encode_key(b"a\x00\xFF").unwrap() < vc.encode_key(b"a\x01\x00").unwrap());
    assert!(vc.encode_key(b"\x7F").unwrap() < vc.encode_key(b"\x80").unwrap());
    assert_eq!(vc.encode_key(&[0xFF; 8]).unwrap(), u64::MAX);
    assert_eq!(vc.encode_key(&[0xFF; 16]).unwrap(), u64::MAX);

    // 2. FixedChar(n): lossless (n <= 8) vs lossy (n > 8), plus prefix-extended lossless.
    let fc8 = ShortStringCodec::fixed_char(8);
    assert!(!fc8.is_lossy());
    assert!(matches!(
        fc8.encode_key(b"short"),
        Err(AerisError::EncodingError(_))
    ));
    assert_eq!(
        fc8.encode_point_query(b"short"),
        PointProjection::Bypass(BypassReason::OutOfDomain)
    );
    assert!(matches!(
        fc8.encode_range_query(b"AAAAAAAA", b"ZZZZZZZZ"),
        RangeProjection::Exact(_, _)
    ));

    let fc9 = ShortStringCodec::fixed_char(9);
    assert!(fc9.is_lossy());
    assert!(matches!(
        fc9.encode_range_query(b"AAAAAAAA1", b"ZZZZZZZZ9"),
        RangeProjection::Coarsened(_, _)
    ));

    let fc_pref = ShortStringCodec::fixed_char_with_prefix(b"sku_".to_vec(), 12);
    assert!(!fc_pref.is_lossy());
    assert_eq!(fc_pref.common_prefix(), b"sku_");
    assert!(fc_pref.encode_key(b"sku_12345678").is_ok());
    assert!(fc_pref.encode_key(b"bad_12345678").is_err());

    // 3. LIKE 'prefix%' and LIKE '%sub%'.
    let like_proj = vc.encode_prefix_query(b"ord_");
    let RangeProjection::Coarsened(lo, hi) = like_proj else {
        panic!("expected Coarsened for LIKE 'ord_%', got {like_proj:?}");
    };
    assert_eq!(lo, pack_be_floor(b"ord_"));
    assert_eq!(hi, pack_be_prefix_upper(b"ord_"));
    for sample in [
        &b"ord_"[..],
        b"ord_\x00\x00",
        b"ord_0001",
        b"ord_zzzzzzzzzz",
        b"ord_\xFF\xFF\xFF\xFF\xFF",
    ] {
        let enc = vc.encode_key(sample).unwrap();
        assert!(lo <= enc && enc <= hi);
    }
    assert_eq!(
        ShortStringCodec::encode_substring_query_bypass(),
        RangeProjection::Bypass(BypassReason::PlannerExcludedType)
    );

    // 4. ShardPrefixCodec clamping & helpers.
    let meta = ShardPrefixMetadata::new(7, b"tenant_a/".to_vec());
    assert_eq!(meta.shard_id, 7);
    assert_eq!(meta.prefix(), b"tenant_a/");
    assert_eq!(
        longest_common_prefix(b"tenant_a/1", b"tenant_a/2"),
        b"tenant_a/"
    );
    assert_eq!(
        longest_common_prefix_slice(&[b"tenant_a/10", b"tenant_a/19", b"tenant_a/15"]),
        b"tenant_a/1"
    );
    assert!(longest_common_prefix_slice(&[]).is_empty());

    assert_eq!(
        compare_against_prefix_family(b"tenant_", b"tenant_a/"),
        Ordering::Less
    );
    assert_eq!(
        compare_against_prefix_family(b"tenant_a/xyz", b"tenant_a/"),
        Ordering::Equal
    );
    assert_eq!(
        compare_against_prefix_family(b"tenant_b/", b"tenant_a/"),
        Ordering::Greater
    );

    let sp = ShardPrefixCodec::varchar(b"tenant_a/".to_vec());
    assert_eq!(
        sp.project_point(b"tenant_b/1"),
        ShardStringPointProjection::OutsidePrefix
    );
    assert_eq!(
        sp.project_range(b"tenant_0/", b"tenant_9/"),
        ShardStringRangeProjection::Empty
    );
    assert_eq!(
        sp.project_range(b"tenant_b/", b"tenant_z/"),
        ShardStringRangeProjection::Empty
    );
    assert_eq!(
        sp.project_range(b"tenant_z/", b"tenant_a/"),
        ShardStringRangeProjection::Bypass(BypassReason::InvertedRange)
    );
    // Lower clamp to 0, upper inside prefix family.
    assert_eq!(
        sp.project_range(b"a", b"tenant_a/mid"),
        ShardStringRangeProjection::Coarsened(0, pack_be_floor(b"mid"))
    );
    // Lower inside prefix family, upper clamp to u64::MAX.
    assert_eq!(
        sp.project_range(b"tenant_a/mid", b"tenant_z/"),
        ShardStringRangeProjection::Coarsened(pack_be_floor(b"mid"), u64::MAX)
    );
    // Spans entire prefix family -> (0, u64::MAX).
    assert_eq!(
        sp.project_range(b"a", b"z"),
        ShardStringRangeProjection::Coarsened(0, u64::MAX)
    );
    // Prefix query against ShardPrefixCodec.
    assert_eq!(
        sp.project_prefix_query(b"other_"),
        ShardStringRangeProjection::Empty
    );
    assert_eq!(
        sp.project_prefix_query(b"tenant_"),
        ShardStringRangeProjection::Coarsened(0, u64::MAX)
    );
    assert_eq!(
        sp.project_prefix_query(b"tenant_a/ord"),
        ShardStringRangeProjection::Coarsened(pack_be_floor(b"ord"), pack_be_prefix_upper(b"ord"))
    );

    // 5. 2,000-string randomized lexicographic monotonicity & 0-FN sweeps.
    let mut rng = SplitMix64::new(0x5555_0001);
    let mut strings: Vec<Vec<u8>> = (0..2_000)
        .map(|i| {
            let len = rng.next_usize(20);
            let mut buf = Vec::with_capacity(len);
            if i % 4 == 0 {
                // Shared-prefix cluster with embedded NULs and high bytes.
                buf.extend_from_slice(b"pfx_");
            }
            while buf.len() < len {
                buf.push((rng.next_u64() & 0xFF) as u8);
            }
            buf
        })
        .collect();
    strings.push(Vec::new());
    strings.push(vec![0x00; 12]);
    strings.push(vec![0xFF; 12]);
    strings.sort();

    let encoded: Vec<u64> = strings.iter().map(|s| vc.encode_key(s).unwrap()).collect();
    for i in 1..strings.len() {
        assert!(
            encoded[i - 1] <= encoded[i],
            "string monotonicity violated at {i}"
        );
    }
    for _ in 0..400 {
        let a = rng.next_usize(strings.len());
        let b = rng.next_usize(strings.len());
        let (lo_i, hi_i) = if a <= b { (a, b) } else { (b, a) };
        let proj = vc.encode_range_query(&strings[lo_i], &strings[hi_i]);
        for &enc in &encoded[lo_i..=hi_i] {
            assert!(projection_contains(&proj, enc));
        }
    }
    // Prefix query 0-FN sweep.
    for sample in strings.iter().step_by(20) {
        let pfx_len = sample.len().min(6);
        let pfx = &sample[..pfx_len];
        let proj = vc.encode_prefix_query(pfx);
        for (s, &enc) in strings.iter().zip(&encoded) {
            if s.starts_with(pfx) {
                assert!(projection_contains(&proj, enc));
            }
        }
    }
}

#[test]
fn uuid_v4_uuid_v7_and_snowflake_codecs_boundaries_and_sweeps() {
    let make_v7 = |ts_ms: u64, rand_seed: u64| -> [u8; 16] {
        let be = ts_ms.to_be_bytes();
        let mut out = [0u8; 16];
        out[0..6].copy_from_slice(&be[2..8]);
        let r = rand_seed.to_be_bytes();
        out[6..14].copy_from_slice(&r);
        out[14] = (rand_seed >> 8) as u8;
        out[15] = rand_seed as u8;
        // Set RFC 9562 version 7 nibble & variant bits.
        out[6] = (out[6] & 0x0F) | 0x70;
        out[8] = (out[8] & 0x3F) | 0x80;
        out
    };

    // 1. UUIDv4: deterministic point hash, range ALWAYS Bypass(UnorderedKeyType).
    let v4_a = UuidV4Codec::new(42);
    let v4_b = UuidV4Codec::new(99);
    assert_eq!(v4_a.seed(), 42);
    assert!(v4_a.is_lossy());
    let u1 = [0x11u8; 16];
    let u2 = [0x22u8; 16];
    assert_eq!(v4_a.encode_key(&u1).unwrap(), v4_a.encode_key(&u1).unwrap());
    assert_eq!(
        v4_a.encode_point_query(&u1),
        PointProjection::Encoded(v4_a.encode_key(&u1).unwrap())
    );
    assert_ne!(v4_a.encode_key(&u1).unwrap(), v4_b.encode_key(&u1).unwrap());
    assert_eq!(
        v4_a.encode_range_query(&u1, &u2),
        RangeProjection::Bypass(BypassReason::UnorderedKeyType)
    );
    assert_eq!(
        v4_a.encode_range_query(&u2, &u1),
        RangeProjection::Bypass(BypassReason::UnorderedKeyType)
    );
    assert_eq!(
        v4_a.encode_range_query(&u1, &u1),
        RangeProjection::Bypass(BypassReason::UnorderedKeyType)
    );

    // 2. UUIDv7: sub-ms collisions, shift coarsening, inverted range, 2,000-key sweep.
    assert!(matches!(
        UuidV7Codec::new(48),
        Err(AerisError::InvalidConfig(_))
    ));
    let v7_exact = UuidV7Codec::exact_ms();
    assert!(v7_exact.is_lossy());
    assert_eq!(v7_exact.shift_bits(), 0);

    let ts = 0x0000_018F_1234_5678u64;
    let same_ms_a = make_v7(ts, 0x0000_0000_0000_0001);
    let same_ms_b = make_v7(ts, 0xFFFF_FFFF_FFFF_FFFE);
    assert_ne!(same_ms_a, same_ms_b);
    assert_eq!(extract_timestamp_ms(&same_ms_a), ts);
    assert_eq!(
        v7_exact.encode_key(&same_ms_a).unwrap(),
        v7_exact.encode_key(&same_ms_b).unwrap()
    );
    assert_eq!(
        v7_exact.encode_range_query(&same_ms_b, &same_ms_a),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    let v7_max_shift = UuidV7Codec::new(47).unwrap();
    let max_ts_uuid = make_v7((1u64 << 48) - 1, 0xAA);
    assert_eq!(v7_max_shift.encode_key(&max_ts_uuid).unwrap(), 1);

    let mut rng = SplitMix64::new(0x6666_0001);
    let v7_keys: Vec<[u8; 16]> = (0..2_000)
        .map(|_| make_v7(rng.next_u64() & ((1u64 << 48) - 1), rng.next_u64()))
        .collect();
    assert_monotonic_and_zero_fn_sweep(&v7_exact, v7_keys.clone(), false, &mut rng);
    assert_monotonic_and_zero_fn_sweep(&UuidV7Codec::new(8).unwrap(), v7_keys, false, &mut rng);

    // 3. SnowflakeCodec: standard 22-bit strip and exact 0-bit mode.
    assert!(matches!(
        SnowflakeCodec::new(64),
        Err(AerisError::InvalidConfig(_))
    ));
    let sf_std = SnowflakeCodec::standard();
    assert_eq!(sf_std.low_bits_to_strip(), 22);
    assert!(sf_std.is_lossy());
    let sf_exact = SnowflakeCodec::new(0).unwrap();
    assert!(!sf_exact.is_lossy());

    let sf_keys: Vec<u64> = (0..2_000).map(|_| rng.next_u64()).collect();
    assert_monotonic_and_zero_fn_sweep(&sf_exact, sf_keys.clone(), true, &mut rng);
    assert_monotonic_and_zero_fn_sweep(&sf_std, sf_keys, false, &mut rng);
}

#[test]
fn float_quant_f32_and_f64_codecs_specials_subnormals_and_random_sweeps() {
    // 1. Invalid FloatQuantConfig cases rejected.
    let bad_configs = [
        (f64::NAN, 10.0, 1.0),
        (0.0, f64::NAN, 1.0),
        (0.0, 10.0, f64::NAN),
        (f64::NEG_INFINITY, 10.0, 1.0),
        (0.0, f64::INFINITY, 1.0),
        (0.0, 10.0, f64::INFINITY),
        (5.0, 5.0, 1.0),
        (10.0, 5.0, 1.0),
        (0.0, 10.0, 0.0),
        (0.0, 10.0, -2.5),
        (-f64::MAX, f64::MAX, 1.0),
        (0.0, (1u64 << 53) as f64 + 2.0, 1.0),
        (0.0, 1e12, 1e8),
    ];
    for (min_b, max_b, scale) in bad_configs {
        assert!(
            matches!(
                FloatQuantConfig::new(min_b, max_b, scale),
                Err(AerisError::InvalidConfig(_))
            ),
            "expected InvalidConfig for ({min_b}, {max_b}, {scale})"
        );
    }

    // 2. F64QuantCodec specials, -0.0 == +0.0, subnormals, domain boundaries, OOD.
    let f64_codec = F64QuantCodec::new(-100.0, 100.0, 1_000.0).unwrap();
    assert!(f64_codec.is_lossy());
    assert_eq!(f64_codec.config().max_quantized(), 200_000);
    assert_eq!(f64_codec.encode_key(&-100.0).unwrap(), 0);
    assert_eq!(f64_codec.encode_key(&100.0).unwrap(), 200_000);
    assert_eq!(
        f64_codec.encode_key(&-0.0).unwrap(),
        f64_codec.encode_key(&0.0).unwrap()
    );
    assert_eq!(
        f64_codec.encode_point_query(&-0.0),
        f64_codec.encode_point_query(&0.0)
    );
    assert_eq!(
        f64_codec.encode_range_query(&0.0, &-0.0),
        f64_codec.encode_range_query(&-0.0, &0.0)
    );

    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            f64_codec.encode_key(&non_finite),
            Err(AerisError::EncodingError(_))
        ));
        assert_eq!(
            f64_codec.encode_point_query(&non_finite),
            PointProjection::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            f64_codec.encode_range_query(&non_finite, &1.0),
            RangeProjection::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            f64_codec.encode_range_query(&-1.0, &non_finite),
            RangeProjection::Bypass(BypassReason::NonFiniteFloat)
        );
    }

    // Subnormals (smallest positive/negative subnormal and MIN_POSITIVE / 2.0).
    let subnormals_f64 = [
        -(f64::MIN_POSITIVE / 2.0),
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE / 2.0,
    ];
    for pair in subnormals_f64.windows(2) {
        let a = f64_codec.encode_key(&pair[0]).unwrap();
        let b = f64_codec.encode_key(&pair[1]).unwrap();
        assert!(a <= b);
    }
    let sub_range = f64_codec.encode_range_query(&subnormals_f64[0], &subnormals_f64[5]);
    for &s in &subnormals_f64 {
        assert!(projection_contains(
            &sub_range,
            f64_codec.encode_key(&s).unwrap()
        ));
    }

    // Out-of-domain & inverted range.
    assert!(matches!(
        f64_codec.encode_key(&-100.0001),
        Err(AerisError::EncodingError(_))
    ));
    assert!(matches!(
        f64_codec.encode_key(&100.0001),
        Err(AerisError::EncodingError(_))
    ));
    assert_eq!(
        f64_codec.encode_point_query(&100.0001),
        PointProjection::Bypass(BypassReason::OutOfDomain)
    );
    assert_eq!(
        f64_codec.encode_range_query(&-100.0001, &0.0),
        RangeProjection::Bypass(BypassReason::OutOfDomain)
    );
    assert_eq!(
        f64_codec.encode_range_query(&0.0, &100.0001),
        RangeProjection::Bypass(BypassReason::OutOfDomain)
    );
    assert_eq!(
        f64_codec.encode_range_query(&1.0, &-1.0),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );

    // 3. F32QuantCodec specials, -0.0 == +0.0, subnormals, boundaries, OOD.
    let f32_codec = F32QuantCodec::new(-50.0, 50.0, 100.0).unwrap();
    assert!(f32_codec.is_lossy());
    assert_eq!(
        f32_codec.encode_key(&-0.0f32).unwrap(),
        f32_codec.encode_key(&0.0f32).unwrap()
    );
    for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(f32_codec.encode_key(&non_finite).is_err());
        assert_eq!(
            f32_codec.encode_point_query(&non_finite),
            PointProjection::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            f32_codec.encode_range_query(&0.0f32, &non_finite),
            RangeProjection::Bypass(BypassReason::NonFiniteFloat)
        );
    }
    let subnormals_f32 = [
        -(f32::MIN_POSITIVE / 2.0),
        -f32::from_bits(1),
        -0.0f32,
        0.0f32,
        f32::from_bits(1),
        f32::MIN_POSITIVE / 2.0,
    ];
    let sub32_proj = f32_codec.encode_range_query(&subnormals_f32[0], &subnormals_f32[5]);
    for &s in &subnormals_f32 {
        assert!(projection_contains(
            &sub32_proj,
            f32_codec.encode_key(&s).unwrap()
        ));
    }
    assert!(f32_codec.encode_key(&50.1f32).is_err());
    assert_eq!(
        f32_codec.encode_point_query(&-50.1f32),
        PointProjection::Bypass(BypassReason::OutOfDomain)
    );

    // 4. 2,000-value randomized 0-FN sweeps for both F64QuantCodec and F32QuantCodec.
    let mut rng = SplitMix64::new(0x7777_0001);
    let mut f64_vals: Vec<f64> = (0..2_000)
        .map(|_| -100.0 + rng.next_f64_unit() * 200.0)
        .collect();
    f64_vals.extend([-100.0, -0.0, 0.0, 100.0]);
    f64_vals.sort_by(f64::total_cmp);
    let f64_enc: Vec<u64> = f64_vals
        .iter()
        .map(|v| f64_codec.encode_key(v).unwrap())
        .collect();
    for i in 1..f64_vals.len() {
        assert!(f64_enc[i - 1] <= f64_enc[i]);
    }
    for _ in 0..400 {
        let a = rng.next_usize(f64_vals.len());
        let b = rng.next_usize(f64_vals.len());
        let (lo_i, hi_i) = if a <= b { (a, b) } else { (b, a) };
        let proj = f64_codec.encode_range_query(&f64_vals[lo_i], &f64_vals[hi_i]);
        assert!(matches!(proj, RangeProjection::Coarsened(_, _)));
        for &e in &f64_enc[lo_i..=hi_i] {
            assert!(projection_contains(&proj, e));
        }
    }

    let mut f32_vals: Vec<f32> = (0..2_000)
        .map(|_| (-50.0 + rng.next_f64_unit() * 100.0) as f32)
        .collect();
    f32_vals.extend([-50.0f32, -0.0, 0.0, 50.0]);
    f32_vals.sort_by(f32::total_cmp);
    let f32_enc: Vec<u64> = f32_vals
        .iter()
        .map(|v| f32_codec.encode_key(v).unwrap())
        .collect();
    for i in 1..f32_vals.len() {
        assert!(f32_enc[i - 1] <= f32_enc[i]);
    }
    for _ in 0..400 {
        let a = rng.next_usize(f32_vals.len());
        let b = rng.next_usize(f32_vals.len());
        let (lo_i, hi_i) = if a <= b { (a, b) } else { (b, a) };
        let proj = f32_codec.encode_range_query(&f32_vals[lo_i], &f32_vals[hi_i]);
        assert!(matches!(proj, RangeProjection::Coarsened(_, _)));
        for &e in &f32_enc[lo_i..=hi_i] {
            assert!(projection_contains(&proj, e));
        }
    }
}

#[test]
fn spatial_morton_codec_seams_split_limits_coarsening_and_random_bbox_sweep() {
    // 1. Invalid configs rejected.
    assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(0, 0, 4).is_err());
    assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(33, 0, 4).is_err());
    assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(16, 16, 4).is_err());
    assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(16, 0, 0).is_err());
    assert!(SpatialMortonCodec::<ScalarMortonInterleaver>::new(16, 0, 5).is_err());

    // 2. Signed i32 coordinate mapping monotonicity.
    let signed_coords = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
    for pair in signed_coords.windows(2) {
        let p0 = SpatialPoint2D::from_signed_i32(pair[0], pair[0]);
        let p1 = SpatialPoint2D::from_signed_i32(pair[1], pair[1]);
        assert!(p0.x < p1.x && p0.y < p1.y);
    }

    let codec = SpatialMortonCodec::<ScalarMortonInterleaver>::default_32bit();
    assert!(!codec.is_lossy());

    // 3. Aligned rectangles produce single Exact interval (k = 1).
    for (x0, y0, x1, y1) in [
        (0, 0, 0, 0),
        (0, 0, 1, 1),
        (0, 0, 3, 3),
        (4, 4, 7, 7),
        (8, 0, 15, 7),
    ] {
        let proj =
            codec.encode_range_query(&SpatialPoint2D::new(x0, y0), &SpatialPoint2D::new(x1, y1));
        assert!(
            matches!(proj, RangeProjection::Exact(_, _)),
            "expected Exact for aligned [{x0},{x1}]x[{y0},{y1}], got {proj:?}"
        );
    }

    // 4. Quadrant seams: (1,1)-(2,2), (3,3)-(4,4), (7,7)-(8,8), (255,255)-(256,256).
    for (lo_c, hi_c) in [(1u32, 2u32), (3, 4), (7, 8), (255, 256)] {
        let proj = codec.encode_range_query(
            &SpatialPoint2D::new(lo_c, lo_c),
            &SpatialPoint2D::new(hi_c, hi_c),
        );
        let RangeProjection::MultiInterval(intervals) = proj else {
            panic!("expected MultiInterval for seam ({lo_c},{lo_c})-({hi_c},{hi_c}), got {proj:?}");
        };
        assert!(intervals.len() >= 2 && intervals.len() <= MAX_MULTI_INTERVALS);
        for x in lo_c..=hi_c {
            for y in lo_c..=hi_c {
                let z = codec.encode_key(&SpatialPoint2D::new(x, y)).unwrap();
                assert!(projection_contains(&proj, z));
            }
        }
    }

    // 5. Complex unaligned boxes exceeding k_max -> Bypass(SpatialSplitLimitExceeded).
    assert_eq!(
        codec.encode_range_query(&SpatialPoint2D::new(1, 1), &SpatialPoint2D::new(5, 5)),
        RangeProjection::Bypass(BypassReason::SpatialSplitLimitExceeded)
    );
    let tight = SpatialMortonCodec::<ScalarMortonInterleaver>::new(32, 0, 3).unwrap();
    assert_eq!(
        tight.encode_range_query(&SpatialPoint2D::new(1, 1), &SpatialPoint2D::new(2, 2)),
        RangeProjection::Bypass(BypassReason::SpatialSplitLimitExceeded)
    );

    // 6. Shift coarsening + domain overflow + inverted box.
    let coarse = SpatialMortonCodec::<ScalarMortonInterleaver>::new(12, 2, 4).unwrap();
    assert!(coarse.is_lossy());
    assert_eq!(coarse.max_coord(), 4095);
    assert!(coarse.encode_key(&SpatialPoint2D::new(4096, 0)).is_err());
    assert_eq!(
        coarse.encode_point_query(&SpatialPoint2D::new(0, 4096)),
        PointProjection::Bypass(BypassReason::OutOfDomain)
    );
    assert_eq!(
        coarse.encode_range_query(&SpatialPoint2D::new(10, 5), &SpatialPoint2D::new(9, 10)),
        RangeProjection::Bypass(BypassReason::InvertedRange)
    );
    let coarse_proj =
        coarse.encode_range_query(&SpatialPoint2D::new(0, 0), &SpatialPoint2D::new(7, 7));
    assert_eq!(coarse_proj, RangeProjection::Coarsened(0, 3));
    for x in 0..=7 {
        for y in 0..=7 {
            let z = coarse.encode_key(&SpatialPoint2D::new(x, y)).unwrap();
            assert!(projection_contains(&coarse_proj, z));
        }
    }

    // 7. 2,000-point randomized 0-FN bbox sweep.
    let mut rng = SplitMix64::new(0x8888_0001);
    let grid_codec = SpatialMortonCodec::<ScalarMortonInterleaver>::new(10, 0, 4).unwrap();
    let points: Vec<SpatialPoint2D> = (0..2_000)
        .map(|_| SpatialPoint2D::new(rng.next_u32() & 0x3FF, rng.next_u32() & 0x3FF))
        .collect();
    let codes: Vec<u64> = points
        .iter()
        .map(|p| grid_codec.encode_key(p).unwrap())
        .collect();

    let mut non_bypass_boxes = 0usize;
    let mut bypassed_boxes = 0usize;
    for _ in 0..300 {
        let x0 = rng.next_u32() & 0x3F0;
        let y0 = rng.next_u32() & 0x3F0;
        let w = (rng.next_u32() % 8) + 1;
        let h = (rng.next_u32() % 8) + 1;
        let x1 = (x0 + w).min(grid_codec.max_coord());
        let y1 = (y0 + h).min(grid_codec.max_coord());
        let proj = grid_codec
            .encode_range_query(&SpatialPoint2D::new(x0, y0), &SpatialPoint2D::new(x1, y1));
        if proj.is_bypass() {
            assert_eq!(
                proj.bypass_reason(),
                Some(BypassReason::SpatialSplitLimitExceeded)
            );
            bypassed_boxes += 1;
            continue;
        }
        non_bypass_boxes += 1;
        for (p, &z) in points.iter().zip(&codes) {
            if p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 {
                assert!(
                    projection_contains(&proj, z),
                    "0-FN violated for point {p:?} (z={z}) in [{x0},{x1}]x[{y0},{y1}] -> {proj:?}"
                );
            }
        }
    }
    assert!(non_bypass_boxes > 0 && bypassed_boxes > 0);
}

// ---------------------------------------------------------------------------
// Minimal dependency-free Serde round-trip harness for `SmallIntervals<4>`
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TestSerdeError(String);

impl fmt::Display for TestSerdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TestSerdeError {}

impl ser::Error for TestSerdeError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for TestSerdeError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct PairListSerializer {
    out: Vec<(u64, u64)>,
}

struct PairTupleSerializer {
    first: Option<u64>,
    second: Option<u64>,
}

impl SerializeTuple for PairTupleSerializer {
    type Ok = (u64, u64);
    type Error = TestSerdeError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let num = value.serialize(U64OnlySerializer)?;
        if self.first.is_none() {
            self.first = Some(num);
        } else {
            self.second = Some(num);
        }
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok((self.first.unwrap(), self.second.unwrap()))
    }
}

struct U64OnlySerializer;

impl Serializer for U64OnlySerializer {
    type Ok = u64;
    type Error = TestSerdeError;
    type SerializeSeq = ser::Impossible<u64, TestSerdeError>;
    type SerializeTuple = ser::Impossible<u64, TestSerdeError>;
    type SerializeTupleStruct = ser::Impossible<u64, TestSerdeError>;
    type SerializeTupleVariant = ser::Impossible<u64, TestSerdeError>;
    type SerializeMap = ser::Impossible<u64, TestSerdeError>;
    type SerializeStruct = ser::Impossible<u64, TestSerdeError>;
    type SerializeStructVariant = ser::Impossible<u64, TestSerdeError>;

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(v)
    }
    fn serialize_bool(self, _: bool) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i8(self, _: i8) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i16(self, _: i16) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i32(self, _: i32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i64(self, _: i64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u8(self, _: u8) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u16(self, _: u16) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u32(self, _: u32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_f32(self, _: f32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_f64(self, _: f64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_char(self, _: char) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_str(self, _: &str) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
}

struct PairElemSerializer;

impl Serializer for PairElemSerializer {
    type Ok = (u64, u64);
    type Error = TestSerdeError;
    type SerializeSeq = ser::Impossible<(u64, u64), TestSerdeError>;
    type SerializeTuple = PairTupleSerializer;
    type SerializeTupleStruct = ser::Impossible<(u64, u64), TestSerdeError>;
    type SerializeTupleVariant = ser::Impossible<(u64, u64), TestSerdeError>;
    type SerializeMap = ser::Impossible<(u64, u64), TestSerdeError>;
    type SerializeStruct = ser::Impossible<(u64, u64), TestSerdeError>;
    type SerializeStructVariant = ser::Impossible<(u64, u64), TestSerdeError>;

    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(PairTupleSerializer {
            first: None,
            second: None,
        })
    }
    fn serialize_bool(self, _: bool) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i8(self, _: i8) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i16(self, _: i16) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i32(self, _: i32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i64(self, _: i64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u8(self, _: u8) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u16(self, _: u16) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u32(self, _: u32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u64(self, _: u64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_f32(self, _: f32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_f64(self, _: f64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_char(self, _: char) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_str(self, _: &str) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
}

impl SerializeSeq for PairListSerializer {
    type Ok = Vec<(u64, u64)>;
    type Error = TestSerdeError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let pair = value.serialize(PairElemSerializer)?;
        self.out.push(pair);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.out)
    }
}

struct SeqOfPairsSerializer;

impl Serializer for SeqOfPairsSerializer {
    type Ok = Vec<(u64, u64)>;
    type Error = TestSerdeError;
    type SerializeSeq = PairListSerializer;
    type SerializeTuple = ser::Impossible<Vec<(u64, u64)>, TestSerdeError>;
    type SerializeTupleStruct = ser::Impossible<Vec<(u64, u64)>, TestSerdeError>;
    type SerializeTupleVariant = ser::Impossible<Vec<(u64, u64)>, TestSerdeError>;
    type SerializeMap = ser::Impossible<Vec<(u64, u64)>, TestSerdeError>;
    type SerializeStruct = ser::Impossible<Vec<(u64, u64)>, TestSerdeError>;
    type SerializeStructVariant = ser::Impossible<Vec<(u64, u64)>, TestSerdeError>;

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(PairListSerializer {
            out: Vec::with_capacity(len.unwrap_or(0)),
        })
    }
    fn serialize_bool(self, _: bool) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i8(self, _: i8) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i16(self, _: i16) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i32(self, _: i32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_i64(self, _: i64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u8(self, _: u8) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u16(self, _: u16) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u32(self, _: u32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_u64(self, _: u64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_f32(self, _: f32) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_f64(self, _: f64) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_char(self, _: char) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_str(self, _: &str) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(TestSerdeError("unsupported".into()))
    }
}

struct U64Deserializer(u64);

impl<'de> Deserializer<'de> for U64Deserializer {
    type Error = TestSerdeError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u64(self.0)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf option unit
        unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

struct PairDeserializer {
    pair: (u64, u64),
    idx: u8,
}

impl<'de> SeqAccess<'de> for PairDeserializer {
    type Error = TestSerdeError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        let val = match self.idx {
            0 => self.pair.0,
            1 => self.pair.1,
            _ => return Ok(None),
        };
        self.idx += 1;
        seed.deserialize(U64Deserializer(val)).map(Some)
    }
}

impl<'de> Deserializer<'de> for PairDeserializer {
    type Error = TestSerdeError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_seq(self)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf option unit
        unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

struct SeqOfPairsDeserializer<'a> {
    slice: &'a [(u64, u64)],
    idx: usize,
}

impl<'de, 'a> SeqAccess<'de> for SeqOfPairsDeserializer<'a> {
    type Error = TestSerdeError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        if self.idx >= self.slice.len() {
            return Ok(None);
        }
        let pair = self.slice[self.idx];
        self.idx += 1;
        seed.deserialize(PairDeserializer { pair, idx: 0 })
            .map(Some)
    }
}

impl<'de, 'a> Deserializer<'de> for SeqOfPairsDeserializer<'a> {
    type Error = TestSerdeError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_seq(self)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf option unit
        unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

#[test]
fn small_intervals_serde_coalesce_capacity_and_ceil_div_partition() {
    // 1. Capacity overflow & inverted interval rejection.
    let mut iv = SmallIntervals::<4>::new();
    assert!(iv.is_empty());
    assert_eq!(SmallIntervals::<4>::capacity(), 4);
    assert!(matches!(
        iv.push(10, 5),
        Err(AerisError::InvalidRange { start: 10, end: 5 })
    ));
    iv.push(100, 110).unwrap();
    iv.push(10, 20).unwrap();
    iv.push(21, 30).unwrap();
    iv.push(15, 25).unwrap();
    assert_eq!(iv.len(), 4);
    assert!(matches!(
        iv.push(200, 201),
        Err(AerisError::InvalidConfig(_))
    ));

    // 2. Serde round-trip via Serialize/Deserialize traits (before and after coalesce).
    let serialized = iv.serialize(SeqOfPairsSerializer).unwrap();
    assert_eq!(serialized, vec![(100, 110), (10, 20), (21, 30), (15, 25)]);
    let deserialized = SmallIntervals::<4>::deserialize(SeqOfPairsDeserializer {
        slice: &serialized,
        idx: 0,
    })
    .unwrap();
    assert_eq!(deserialized, iv);

    // Deserializing >4 intervals or an inverted interval must fail cleanly.
    let overflow_input = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)];
    assert!(SmallIntervals::<4>::deserialize(SeqOfPairsDeserializer {
        slice: &overflow_input,
        idx: 0,
    })
    .is_err());
    let inverted_input = [(10, 5)];
    assert!(SmallIntervals::<4>::deserialize(SeqOfPairsDeserializer {
        slice: &inverted_input,
        idx: 0,
    })
    .is_err());

    // 3. sort_and_coalesce merges overlapping & touching intervals, including u64::MAX edge.
    iv.sort_and_coalesce();
    assert_eq!(iv.as_slice(), &[(10, 30), (100, 110)]);

    let mut max_iv = SmallIntervals::<4>::new();
    max_iv.push(u64::MAX, u64::MAX).unwrap();
    max_iv.push(u64::MAX - 2, u64::MAX - 1).unwrap();
    max_iv.sort_and_coalesce();
    assert_eq!(max_iv.as_slice(), &[(u64::MAX - 2, u64::MAX)]);

    // 4. ceil_div_partition at [0, u64::MAX] and edge cases.
    assert_eq!(ceil_div_partition(10, 5, 5), 0);
    assert_eq!(ceil_div_partition(0, 0, 0), 1);
    assert_eq!(ceil_div_partition(0, 31, 5), 1);
    assert_eq!(ceil_div_partition(0, 32, 5), 2);
    assert_eq!(ceil_div_partition(0, u64::MAX, 0), 1u128 << 64);
    assert_eq!(ceil_div_partition(0, u64::MAX, 5), 1u128 << 59);
    assert_eq!(ceil_div_partition(0, u64::MAX, 20), 1u128 << 44);
    assert_eq!(ceil_div_partition(0, u64::MAX, 63), 2);
    assert_eq!(ceil_div_partition(0, u64::MAX, 200), 2); // clamped at 63

    let single = SmallIntervals::<4>::single(0, 63).unwrap();
    assert_eq!(single.estimated_subqueries(5), 2);
}
