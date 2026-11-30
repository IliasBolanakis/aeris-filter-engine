//! Workspace End-to-End SQL `WHERE` workflow verification across all 8 supported
//! key families backed by real `BTreeSet`/`BTreeMap` ground-truth tables,
//! `TypedAerisFilter`, and `StringShardedAerisFilter`.

use aeris_scale::{
    ShardingConfig, SimdSpatialMortonCodec, StringShardBounds, StringShardedAerisFilter,
    TypedAerisFilter, TypedFilterConfig,
};
use aeris_storage::ReverseMapConfig;
use aeris_types::{
    BypassReason, CompositeCodec, CompositeKey, DateCodec, DecimalCodec, F32QuantCodec,
    F64QuantCodec, FilterConfig, I32Codec, I64Codec, KeyCodec, PointProjection, RangeProjection,
    ScalarMortonInterleaver, ShortStringCodec, SmallIntervals, SnowflakeCodec, SpatialMortonCodec,
    SpatialPoint2D, StringEncodingMode, TemporalUnit, TimestampCodec, TypedAdaptationReport,
    TypedQueryOutcome, U64Codec, UuidV4Codec, UuidV7Codec,
};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeMap, BTreeSet};
use tempfile::tempdir;

fn e2e_sharding_config(
    q: u8,
    r: u8,
    max_range_r: u64,
    payload_c: u8,
    eps: f64,
    shards: usize,
) -> ShardingConfig {
    let base = FilterConfig::new(q, r, max_range_r, payload_c, eps).expect("valid FilterConfig");
    ShardingConfig::new(base)
        .with_initial_shard_count(shards)
        .with_min_shards(1)
        .with_max_shards(16)
        .with_reverse_map_config(ReverseMapConfig::for_wal_coupled())
}

fn make_uuid_v7(ts_ms: u64, tail: u64) -> [u8; 16] {
    let be = ts_ms.to_be_bytes();
    let mut out = [0u8; 16];
    out[0..6].copy_from_slice(&be[2..8]);
    let tb = tail.to_be_bytes();
    out[6..14].copy_from_slice(&tb);
    out[14] = (tail >> 8) as u8;
    out[15] = tail as u8;
    out[6] = (out[6] & 0x0F) | 0x70;
    out[8] = (out[8] & 0x3F) | 0x80;
    out
}

/// Executes a simulated SQL `WHERE col BETWEEN lo AND hi` query using the filter
/// as a pre-check in front of a ground-truth `BTreeSet<K>`, asserting 0 FN.
fn execute_sql_range_query<C, K>(
    filter: &TypedAerisFilter<C>,
    table: &BTreeSet<K>,
    lo: &K,
    hi: &K,
) -> (TypedQueryOutcome, bool)
where
    C: KeyCodec<Key = K>,
    K: Ord,
{
    let ground_truth_non_empty = if lo <= hi {
        table.range(lo..=hi).next().is_some()
    } else {
        false
    };
    let outcome = filter.query_range(lo, hi);
    if ground_truth_non_empty {
        assert!(
            outcome.may_contain(),
            "ZERO-FN VIOLATION: ground truth was non-empty but filter returned DefinitelyEmpty"
        );
    }
    (outcome, ground_truth_non_empty)
}

#[test]
fn e2e_all_eight_sql_key_families_zero_fn_and_simd_spatial_identity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xE2E0_0001);
    let base_sharding = e2e_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2);

    // Family 1: Signed & unsigned integers (I64, I32, U64)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            base_sharding.clone(),
            I64Codec::new(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut table = BTreeSet::new();
        for i in 0..300i64 {
            let k = (i - 150) * 500 + rng.gen_range(-50..=50);
            filter.insert(&k).unwrap();
            table.insert(k);
        }
        for &k in &table {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
            let _ = execute_sql_range_query(&filter, &table, &(k - 10), &(k + 10));
        }
        filter.verify_all_invariants().unwrap();

        let dir32 = tempdir().unwrap();
        let f32_int = TypedAerisFilter::open(
            dir32.path(),
            base_sharding.clone(),
            I32Codec::new(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        for k in [i32::MIN, -1, 0, 1, 42_000, i32::MAX] {
            f32_int.insert(&k).unwrap();
            assert_eq!(f32_int.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }

        let dir_u = tempdir().unwrap();
        let fu64 = TypedAerisFilter::open(
            dir_u.path(),
            base_sharding.clone(),
            U64Codec::new(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        for k in [0u64, 1, 10_000, u64::MAX - 1, u64::MAX] {
            fu64.insert(&k).unwrap();
            assert_eq!(fu64.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
    }

    // Family 2: Temporal (DATE & coarsened TIMESTAMP)
    {
        let dir_d = tempdir().unwrap();
        let date_filter = TypedAerisFilter::open(
            dir_d.path(),
            base_sharding.clone(),
            DateCodec::exact(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut dates = BTreeSet::new();
        for d in (-150..150i32).map(|x| x * 7) {
            date_filter.insert(&d).unwrap();
            dates.insert(d);
        }
        for &d in &dates {
            assert_eq!(
                date_filter.query_point(&d),
                TypedQueryOutcome::PossiblyPresent
            );
            let _ = execute_sql_range_query(&date_filter, &dates, &(d - 3), &(d + 3));
        }
        date_filter.verify_all_invariants().unwrap();

        let dir_ts = tempdir().unwrap();
        let ts_codec = TimestampCodec::for_window(TemporalUnit::Microseconds, 60_000_000, 10);
        let ts_filter = TypedAerisFilter::open(
            dir_ts.path(),
            base_sharding.clone(),
            ts_codec,
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut ts_table = BTreeSet::new();
        for i in 0..300i64 {
            let ts = (i - 150) * 1_000_000 + rng.gen_range(-5_000..=5_000);
            ts_filter.insert(&ts).unwrap();
            ts_table.insert(ts);
        }
        for &ts in &ts_table {
            assert_eq!(
                ts_filter.query_point(&ts),
                TypedQueryOutcome::PossiblyPresent
            );
            let _ = execute_sql_range_query(&ts_filter, &ts_table, &(ts - 25_000), &(ts + 25_000));
        }
        ts_filter.verify_all_invariants().unwrap();
    }

    // Family 3: Fixed-point DECIMAL(18, 4)
    {
        let dir = tempdir().unwrap();
        let codec = DecimalCodec::new(18, 4).unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            base_sharding.clone(),
            codec,
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut table = BTreeSet::new();
        for i in 0..300i64 {
            let v = codec.from_parts(i - 150, rng.gen_range(0..9_999)).unwrap();
            filter.insert(&v).unwrap();
            table.insert(v);
        }
        for &v in &table {
            assert_eq!(filter.query_point(&v), TypedQueryOutcome::PossiblyPresent);
            let _ = execute_sql_range_query(&filter, &table, &(v - 25), &(v + 25));
        }
        filter.verify_all_invariants().unwrap();
    }

    // Family 4: Bit-packed Composite (tenant_id, event_seq)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            base_sharding.clone(),
            CompositeCodec::new(16, 48).unwrap(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut table = BTreeSet::new();
        for i in 0..300u64 {
            let k = CompositeKey::new((i % 5) + 1, i * 100);
            filter.insert(&k).unwrap();
            table.insert(k);
        }
        for k in &table {
            assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
            let lo = CompositeKey::new(k.eq, k.range.saturating_sub(20));
            let hi = CompositeKey::new(k.eq, k.range + 20);
            let _ = execute_sql_range_query(&filter, &table, &lo, &hi);
        }
        filter.verify_all_invariants().unwrap();
    }

    // Family 5: Short Strings (StringShardedAerisFilter with bounded shared-prefix shards)
    {
        let dir = tempdir().unwrap();
        let bounds = vec![
            StringShardBounds::new(
                b"acct_us_west_01_doc_000000".to_vec(),
                Some(b"acct_us_west_01_doc_000499\xFF".to_vec()),
            )
            .unwrap(),
            StringShardBounds::new(
                b"acct_us_west_01_doc_000500".to_vec(),
                Some(b"acct_us_west_01_doc_000999\xFF".to_vec()),
            )
            .unwrap(),
        ];
        let filter = StringShardedAerisFilter::open_bounded_shards(
            dir.path(),
            base_sharding.clone(),
            TypedFilterConfig::new(64),
            StringEncodingMode::Varchar,
            bounds,
        )
        .unwrap();
        let mut table = BTreeSet::new();
        for i in 0..300usize {
            let k = format!("acct_us_west_01_doc_{:06}_0000", i * 3).into_bytes();
            filter.insert(&k).unwrap();
            table.insert(k);
        }
        for k in &table {
            assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
            assert_eq!(filter.query_range(k, k), TypedQueryOutcome::PossiblyPresent);
        }
        // Selective prefix predicate WHERE doc_id LIKE 'acct_us_west_01_doc_000300_000%'
        assert_eq!(
            filter.query_prefix(b"acct_us_west_01_doc_000300_000"),
            TypedQueryOutcome::PossiblyPresent
        );
        filter.verify_all_invariants().unwrap();
    }

    // Family 6: Distributed IDs (UUIDv4, UUIDv7, Snowflake)
    {
        let dir_v4 = tempdir().unwrap();
        let f_v4 = TypedAerisFilter::open(
            dir_v4.path(),
            base_sharding.clone(),
            UuidV4Codec::new(12345),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut v4_keys = Vec::new();
        for _ in 0..200 {
            let mut u = [0u8; 16];
            rng.fill(&mut u);
            f_v4.insert(&u).unwrap();
            v4_keys.push(u);
        }
        for u in &v4_keys {
            assert_eq!(f_v4.query_point(u), TypedQueryOutcome::PossiblyPresent);
        }
        assert_eq!(
            f_v4.query_range(&v4_keys[0], &v4_keys[1]),
            TypedQueryOutcome::Bypass(BypassReason::UnorderedKeyType)
        );
        f_v4.verify_all_invariants().unwrap();

        let dir_v7 = tempdir().unwrap();
        let f_v7 = TypedAerisFilter::open(
            dir_v7.path(),
            base_sharding.clone(),
            UuidV7Codec::exact_ms(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut v7_table = BTreeSet::new();
        let t0 = 1_710_000_000_000u64;
        for i in 0..250u64 {
            let u = make_uuid_v7(t0 + i * 10, rng.gen());
            f_v7.insert(&u).unwrap();
            v7_table.insert(u);
        }
        for u in &v7_table {
            assert_eq!(f_v7.query_point(u), TypedQueryOutcome::PossiblyPresent);
        }
        let lo_v7 = make_uuid_v7(t0 + 100, 0);
        let hi_v7 = make_uuid_v7(t0 + 130, u64::MAX);
        let _ = execute_sql_range_query(&f_v7, &v7_table, &lo_v7, &hi_v7);
        f_v7.verify_all_invariants().unwrap();

        let dir_sf = tempdir().unwrap();
        let f_sf = TypedAerisFilter::open(
            dir_sf.path(),
            base_sharding.clone(),
            SnowflakeCodec::standard(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let mut sf_table = BTreeSet::new();
        for i in 0..250u64 {
            let id = ((10_000 + i * 4) << 22) | (rng.gen::<u64>() & 0x3F_FFFF);
            f_sf.insert(&id).unwrap();
            sf_table.insert(id);
        }
        for &id in &sf_table {
            assert_eq!(f_sf.query_point(&id), TypedQueryOutcome::PossiblyPresent);
        }
        let lo_sf = 10_040u64 << 22;
        let hi_sf = (10_060u64 << 22) | 0x3F_FFFF;
        let _ = execute_sql_range_query(&f_sf, &sf_table, &lo_sf, &hi_sf);
        f_sf.verify_all_invariants().unwrap();
    }

    // Family 7: Bounded Floats (F32QuantCodec & F64QuantCodec)
    {
        let dir_f64 = tempdir().unwrap();
        let f64_filter = TypedAerisFilter::open(
            dir_f64.path(),
            base_sharding.clone(),
            F64QuantCodec::new(-500.0, 500.0, 100.0).unwrap(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let vals64: Vec<f64> = (0..250)
            .map(|i| -400.0 + (i as f64) * 3.1 + rng.gen_range(-0.1..0.1))
            .collect();
        for &v in &vals64 {
            f64_filter.insert(&v).unwrap();
        }
        for &v in &vals64 {
            assert_eq!(
                f64_filter.query_point(&v),
                TypedQueryOutcome::PossiblyPresent
            );
            assert_eq!(
                f64_filter.query_range(&(v - 0.05), &(v + 0.05)),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        f64_filter.verify_all_invariants().unwrap();

        let dir_f32 = tempdir().unwrap();
        let f32_filter = TypedAerisFilter::open(
            dir_f32.path(),
            base_sharding.clone(),
            F32QuantCodec::new(-100.0, 100.0, 50.0).unwrap(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let vals32: Vec<f32> = (0..200).map(|i| -90.0 + (i as f32) * 0.9).collect();
        for &v in &vals32 {
            f32_filter.insert(&v).unwrap();
        }
        for &v in &vals32 {
            assert_eq!(
                f32_filter.query_point(&v),
                TypedQueryOutcome::PossiblyPresent
            );
            assert_eq!(
                f32_filter.query_range(&(v - 0.1), &(v + 0.1)),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        f32_filter.verify_all_invariants().unwrap();
    }

    // Family 8: 2D Spatial Morton — SIMD (BMI2) vs Scalar exact query-outcome identity!
    {
        let dir_scalar = tempdir().unwrap();
        let dir_simd = tempdir().unwrap();

        let scalar_filter = TypedAerisFilter::open(
            dir_scalar.path(),
            base_sharding.clone(),
            SpatialMortonCodec::<ScalarMortonInterleaver>::default_32bit(),
            TypedFilterConfig::new(16),
        )
        .unwrap();
        let simd_filter = TypedAerisFilter::open(
            dir_simd.path(),
            base_sharding,
            SimdSpatialMortonCodec::default_32bit(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let points: Vec<SpatialPoint2D> = (0..400)
            .map(|_| SpatialPoint2D::new(rng.gen_range(0..512), rng.gen_range(0..512)))
            .collect();
        for p in &points {
            scalar_filter.insert(p).unwrap();
            simd_filter.insert(p).unwrap();
        }

        // 0 FN & 100% identical point outcomes between SIMD and Scalar.
        for p in &points {
            let s_out = scalar_filter.query_point(p);
            let h_out = simd_filter.query_point(p);
            assert_eq!(s_out, TypedQueryOutcome::PossiblyPresent);
            assert_eq!(s_out, h_out);
        }

        // 200 random 2D bounding boxes: verify 0 FN against ground-truth point set AND
        // 100% identical TypedQueryOutcome between SIMD and Scalar!
        for _ in 0..200 {
            let x0 = rng.gen_range(0..500u32);
            let y0 = rng.gen_range(0..500u32);
            let x1 = x0 + rng.gen_range(0..8u32);
            let y1 = y0 + rng.gen_range(0..8u32);
            let lo = SpatialPoint2D::new(x0, y0);
            let hi = SpatialPoint2D::new(x1, y1);

            let truth_non_empty = points
                .iter()
                .any(|p| p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1);
            let s_out = scalar_filter.query_range(&lo, &hi);
            let h_out = simd_filter.query_range(&lo, &hi);
            assert_eq!(
                s_out, h_out,
                "SIMD vs Scalar spatial outcome diverged for [{x0},{x1}]x[{y0},{y1}]"
            );
            if truth_non_empty {
                assert!(
                    h_out.may_contain(),
                    "0-FN violated on spatial bbox [{x0},{x1}]x[{y0},{y1}]"
                );
            }
        }

        scalar_filter.verify_all_invariants().unwrap();
        simd_filter.verify_all_invariants().unwrap();
    }

    // Serde JSON round-trip sanity for wire/metadata types.
    let mut iv = SmallIntervals::<4>::new();
    iv.push(10, 20).unwrap();
    iv.push(50, 90).unwrap();
    let json_iv = serde_json::to_string(&iv).unwrap();
    let rt_iv: SmallIntervals<4> = serde_json::from_str(&json_iv).unwrap();
    assert_eq!(rt_iv, iv);

    let proj = RangeProjection::MultiInterval(iv);
    let rt_proj: RangeProjection =
        serde_json::from_str(&serde_json::to_string(&proj).unwrap()).unwrap();
    assert_eq!(rt_proj, proj);

    let pt = PointProjection::Bypass(BypassReason::NonFiniteFloat);
    let rt_pt: PointProjection =
        serde_json::from_str(&serde_json::to_string(&pt).unwrap()).unwrap();
    assert_eq!(rt_pt, pt);

    let rep = TypedAdaptationReport {
        codec_collisions_skipped: 3,
        intervals_adapted: 2,
        bypassed: None,
        ..TypedAdaptationReport::default()
    };
    let rt_rep: TypedAdaptationReport =
        serde_json::from_str(&serde_json::to_string(&rep).unwrap()).unwrap();
    assert_eq!(rt_rep, rep);
}

#[test]
fn e2e_sql_where_planner_bypasses_match_semantics_with_zero_fn() {
    let sharding = e2e_sharding_config(8, 12, 32, 17, 1.0 / 256.0, 2);

    // 1. WHERE x >= a and WHERE x <= b -> UnboundedPredicate (falls back to BTreeSet).
    let dir_i = tempdir().unwrap();
    let int_filter = TypedAerisFilter::open(
        dir_i.path(),
        sharding.clone(),
        I64Codec::new(),
        TypedFilterConfig::new(4), // P = 32, S_max = 4 -> spans > 128 bypass
    )
    .unwrap();
    let mut int_table = BTreeSet::new();
    for k in [-50i64, 0, 50, 500] {
        int_filter.insert(&k).unwrap();
        int_table.insert(k);
    }

    let ge_out = int_filter.query_optional_range(Some(&0), None);
    assert_eq!(
        ge_out,
        TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
    );
    assert!(ge_out.may_contain());
    assert!(int_table.range(0..).next().is_some());

    let le_out = int_filter.query_optional_range(None, Some(&0));
    assert_eq!(
        le_out,
        TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
    );
    assert!(le_out.may_contain());

    // 2. Mega-range: WHERE x BETWEEN -500 AND 500 -> ceil(1001 / 32) = 32 > 4 -> MegaRange.
    let mega_out = int_filter.query_range(&-500, &500);
    assert_eq!(mega_out, TypedQueryOutcome::Bypass(BypassReason::MegaRange));
    assert!(mega_out.may_contain());

    // 3. WHERE uuid4 BETWEEN a AND b -> UnorderedKeyType.
    let dir_u = tempdir().unwrap();
    let u4_filter = TypedAerisFilter::open(
        dir_u.path(),
        sharding.clone(),
        UuidV4Codec::new(1),
        TypedFilterConfig::default(),
    )
    .unwrap();
    let u4_out = u4_filter.query_range(&[0u8; 16], &[0xFFu8; 16]);
    assert_eq!(
        u4_out,
        TypedQueryOutcome::Bypass(BypassReason::UnorderedKeyType)
    );
    assert!(u4_out.may_contain());

    // 4. WHERE price BETWEEN NaN AND 10.0 -> NonFiniteFloat.
    let dir_f = tempdir().unwrap();
    let price_filter = TypedAerisFilter::open(
        dir_f.path(),
        sharding.clone(),
        F64QuantCodec::new(0.0, 10_000.0, 100.0).unwrap(),
        TypedFilterConfig::default(),
    )
    .unwrap();
    let nan_out = price_filter.query_range(&f64::NAN, &10.0);
    assert_eq!(
        nan_out,
        TypedQueryOutcome::Bypass(BypassReason::NonFiniteFloat)
    );
    assert!(nan_out.may_contain());

    // 5. WHERE (tenant, ts) BETWEEN (1, 0) AND (2, 100) -> CompositePrefixMismatch.
    let dir_c = tempdir().unwrap();
    let comp_filter = TypedAerisFilter::open(
        dir_c.path(),
        sharding.clone(),
        CompositeCodec::new(16, 48).unwrap(),
        TypedFilterConfig::default(),
    )
    .unwrap();
    let comp_out = comp_filter.query_range(&CompositeKey::new(1, 0), &CompositeKey::new(2, 100));
    assert_eq!(
        comp_out,
        TypedQueryOutcome::Bypass(BypassReason::CompositePrefixMismatch)
    );
    assert!(comp_out.may_contain());

    // 6. WHERE bbox_complex -> SpatialSplitLimitExceeded.
    let dir_s = tempdir().unwrap();
    let sp_filter = TypedAerisFilter::open(
        dir_s.path(),
        sharding,
        SimdSpatialMortonCodec::default_32bit(),
        TypedFilterConfig::default(),
    )
    .unwrap();
    let sp_out = sp_filter.query_range(&SpatialPoint2D::new(1, 1), &SpatialPoint2D::new(5, 5));
    assert_eq!(
        sp_out,
        TypedQueryOutcome::Bypass(BypassReason::SpatialSplitLimitExceeded)
    );
    assert!(sp_out.may_contain());

    // 7. WHERE name LIKE '%sub%' -> PlannerExcludedType.
    let like_sub = ShortStringCodec::encode_substring_query_bypass();
    assert_eq!(
        like_sub,
        RangeProjection::Bypass(BypassReason::PlannerExcludedType)
    );
}

#[test]
fn e2e_fpr_reduction_and_zero_repeated_fps_with_adapt_range() {
    // Compact q = 8, r = 7 (eps = 1/16, ~78% load per shard) yields >=20 initial FPs to measure adaptation cleanly.
    let sharding = e2e_sharding_config(8, 7, 32, 12, 1.0 / 16.0, 2);
    let mut rng = ChaCha8Rng::seed_from_u64(0xE2E0_0003);

    // 1. SQL BIGINT table (BTreeMap ground truth + TypedAerisFilter<I64Codec>)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            sharding.clone(),
            I64Codec::new(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let mut table: BTreeMap<i64, u64> = BTreeMap::new();
        for i in 0..400i64 {
            let key = (i - 200) * 5_000 + rng.gen_range(-250..=250);
            filter.insert(&key).unwrap();
            table.insert(key, i as u64);
        }

        // Generate 8,000 verified empty range queries.
        let mut empty_queries = Vec::with_capacity(8_000);
        let mut probe = 5_000_000i64;
        while empty_queries.len() < 8_000 {
            let lo = probe;
            let hi = lo + 24;
            probe += 48;
            if table.range(lo..=hi).next().is_none() {
                empty_queries.push((lo, hi));
            }
        }

        // Pass 1: discover FPs against BTreeMap ground truth and adapt.
        let mut initial_fps = 0usize;
        for &(lo, hi) in &empty_queries {
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                assert!(table.range(lo..=hi).next().is_none());
                initial_fps += 1;
                let rep = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(rep.bypassed, None);
                assert_eq!(rep.codec_collisions_skipped, 0);
            }
        }

        // Pass 2: replay exact same 2,000 empty queries -> MUST see 0 repeated FPs!
        let mut repeated_fps = 0usize;
        for &(lo, hi) in &empty_queries {
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                repeated_fps += 1;
            }
        }

        assert!(
            initial_fps >= 20,
            "expected >= 20 initial FPs on compact r=7 filter, got {initial_fps}"
        );
        assert_eq!(
            repeated_fps, 0,
            "expected 0 repeated FPs after adaptation (initial_fps={initial_fps}, repeated_fps={repeated_fps})"
        );

        // Verify 0 FN on all 400 stored rows and full internal invariants.
        for &k in table.keys() {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }

    // 2. SQL DECIMAL(18, 4) table (BTreeMap ground truth + TypedAerisFilter<DecimalCodec>)
    {
        let dir = tempdir().unwrap();
        let codec = DecimalCodec::new(18, 4).unwrap();
        let filter =
            TypedAerisFilter::open(dir.path(), sharding, codec, TypedFilterConfig::new(16))
                .unwrap();

        let mut table: BTreeMap<i64, u64> = BTreeMap::new();
        for i in 0..400i64 {
            let scaled = codec.from_parts(i - 200, rng.gen_range(0..9_999)).unwrap();
            filter.insert(&scaled).unwrap();
            table.insert(scaled, i as u64);
        }

        let mut empty_queries = Vec::with_capacity(8_000);
        let mut probe = 50_000_000i64;
        while empty_queries.len() < 8_000 {
            let lo = probe;
            let hi = lo + 20;
            probe += 40;
            if table.range(lo..=hi).next().is_none() {
                empty_queries.push((lo, hi));
            }
        }

        let mut initial_fps = 0usize;
        for &(lo, hi) in &empty_queries {
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                initial_fps += 1;
                let rep = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(rep.bypassed, None);
                assert_eq!(rep.codec_collisions_skipped, 0);
            }
        }

        let mut repeated_fps = 0usize;
        for &(lo, hi) in &empty_queries {
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                repeated_fps += 1;
            }
        }

        assert!(initial_fps >= 20);
        assert_eq!(repeated_fps, 0);
        for &k in table.keys() {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }
}
