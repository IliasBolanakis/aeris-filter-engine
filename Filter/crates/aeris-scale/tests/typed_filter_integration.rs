//! Integration, adaptivity, lossy-adaptation safety, shard prefix split/merge,
//! and multi-threaded RCU concurrency test suite for `TypedAerisFilter` and
//! `StringShardedAerisFilter`.

use aeris_scale::aeris_storage::ReverseMapConfig;
use aeris_scale::aeris_types::{
    longest_common_prefix, BypassReason, CompositeCodec, CompositeKey, DecimalCodec, F64QuantCodec,
    FilterConfig, I64Codec, ShortStringCodec, SpatialPoint2D, StringEncodingMode, TemporalUnit,
    TimestampCodec, TypedQueryOutcome, UuidV4Codec, UuidV7Codec,
};
use aeris_scale::{
    ShardingConfig, SimdSpatialMortonCodec, StringShardBounds, StringShardedAerisFilter,
    TypedAerisFilter, TypedFilterConfig,
};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use tempfile::tempdir;

fn fast_sharding_config(
    q: u8,
    r: u8,
    max_range_r: u64,
    payload_c: u8,
    eps: f64,
    shards: usize,
) -> ShardingConfig {
    let base = FilterConfig::new(q, r, max_range_r, payload_c, eps).expect("valid filter config");
    ShardingConfig::new(base)
        .with_initial_shard_count(shards)
        .with_min_shards(1)
        .with_max_shards(32)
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

#[test]
fn typed_filter_zero_fn_across_lossless_and_lossy_codecs() {
    const N: usize = 512;
    let mut rng = ChaCha8Rng::seed_from_u64(0xA100_0001);

    // 1. I64Codec (lossless)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 4),
            I64Codec::new(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<i64> = (0..N)
            .map(|i| (i as i64 - 256) * 1_000 + rng.gen_range(-200..=200))
            .collect();
        for &k in &keys {
            filter.insert(&k).unwrap();
        }
        for &k in &keys {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
            let lo = k.saturating_sub(10);
            let hi = k.saturating_add(10);
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }

    // 2. DecimalCodec(18, 4) (lossless)
    {
        let dir = tempdir().unwrap();
        let codec = DecimalCodec::new(18, 4).unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
            codec,
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<i64> = (0..N)
            .map(|i| {
                codec
                    .from_parts(i as i64 - 256, rng.gen_range(0..9_999))
                    .unwrap()
            })
            .collect();
        for &k in &keys {
            filter.insert(&k).unwrap();
        }
        for &k in &keys {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
            assert_eq!(
                filter.query_range(&(k - 5), &(k + 5)),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }

    // 3. CompositeCodec(16, 48) (lossless)
    {
        let dir = tempdir().unwrap();
        let codec = CompositeCodec::new(16, 48).unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 4),
            codec,
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<CompositeKey> = (0..N)
            .map(|i| CompositeKey::new((i % 8) as u64 + 1, (i as u64) * 100 + 50))
            .collect();
        for k in &keys {
            filter.insert(k).unwrap();
        }
        for k in &keys {
            assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
            let lo = CompositeKey::new(k.eq, k.range.saturating_sub(15));
            let hi = CompositeKey::new(k.eq, k.range + 15);
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }

    // 4. TimestampCodec (lossy shifted microseconds)
    {
        let dir = tempdir().unwrap();
        let codec = TimestampCodec::new(TemporalUnit::Microseconds, 10).unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
            codec,
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<i64> = (0..N)
            .map(|i| (i as i64 - 256) * 10_000 + rng.gen_range(-500..=500))
            .collect();
        for &k in &keys {
            filter.insert(&k).unwrap();
        }
        for &k in &keys {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
            assert_eq!(
                filter.query_range(&(k - 2_000), &(k + 2_000)),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }

    // 5. UuidV4Codec (lossy point-only hash, range bypasses)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
            UuidV4Codec::new(0xDEAD_BEEF),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<[u8; 16]> = (0..N)
            .map(|_| {
                let mut u = [0u8; 16];
                rng.fill(&mut u);
                u
            })
            .collect();
        for u in &keys {
            filter.insert(u).unwrap();
        }
        for u in &keys {
            assert_eq!(filter.query_point(u), TypedQueryOutcome::PossiblyPresent);
        }
        assert_eq!(
            filter.query_range(&keys[0], &keys[1]),
            TypedQueryOutcome::Bypass(BypassReason::UnorderedKeyType)
        );
        filter.verify_all_invariants().unwrap();
    }

    // 6. UuidV7Codec (lossy 48-bit ms timestamp)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
            UuidV7Codec::exact_ms(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let base_ms = 1_700_000_000_000u64;
        let keys: Vec<[u8; 16]> = (0..N)
            .map(|i| make_uuid_v7(base_ms + (i as u64) * 5, rng.gen()))
            .collect();
        for u in &keys {
            filter.insert(u).unwrap();
        }
        for (i, u) in keys.iter().enumerate() {
            assert_eq!(filter.query_point(u), TypedQueryOutcome::PossiblyPresent);
            let lo = make_uuid_v7(base_ms + (i as u64) * 5, 0);
            let hi = make_uuid_v7(base_ms + (i as u64) * 5 + 2, u64::MAX);
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }

    // 7. F64QuantCodec (lossy quantization)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
            F64QuantCodec::new(-1_000.0, 1_000.0, 100.0).unwrap(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<f64> = (0..N)
            .map(|i| -900.0 + (i as f64) * 3.5 + rng.gen_range(-0.2..0.2))
            .collect();
        for &k in &keys {
            filter.insert(&k).unwrap();
        }
        for &k in &keys {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
            assert_eq!(
                filter.query_range(&(k - 0.15), &(k + 0.15)),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }

    // 8. SimdSpatialMortonCodec (2D Morton with BMI2 SIMD interleaver)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
            SimdSpatialMortonCodec::default_32bit(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let keys: Vec<SpatialPoint2D> = (0..N)
            .map(|i| {
                let x = ((i as u32) % 64) * 4 + rng.gen_range(0..4);
                let y = ((i as u32) / 64) * 4 + rng.gen_range(0..4);
                SpatialPoint2D::new(x, y)
            })
            .collect();
        for p in &keys {
            filter.insert(p).unwrap();
        }
        for p in &keys {
            assert_eq!(filter.query_point(p), TypedQueryOutcome::PossiblyPresent);
            // Aligned 4x4 cell containing `p` always produces a single Exact interval of len 16.
            let bx0 = p.x & !3;
            let by0 = p.y & !3;
            assert_eq!(
                filter.query_range(
                    &SpatialPoint2D::new(bx0, by0),
                    &SpatialPoint2D::new(bx0 + 3, by0 + 3)
                ),
                TypedQueryOutcome::PossiblyPresent
            );
        }
        filter.verify_all_invariants().unwrap();
    }
}

#[test]
fn lossless_codecs_eliminate_repeated_false_positives_after_adapt_range() {
    // Use compact r = 7 (eps = 1/16) so empty range queries reliably trigger real hash FPs.
    let cfg = fast_sharding_config(8, 7, 32, 12, 1.0 / 16.0, 2);

    // 1. I64Codec
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            cfg.clone(),
            I64Codec::new(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let mut stored = BTreeSet::new();
        for i in 0..240i64 {
            let k = (i - 120) * 10_000;
            filter.insert(&k).unwrap();
            stored.insert(k);
        }

        let mut adapted_ranges = Vec::new();
        for probe in 0..8_000i64 {
            let lo = 5_000_000 + probe * 64;
            let hi = lo + 24;
            debug_assert!(stored.range(lo..=hi).next().is_none());
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                let rep = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(rep.bypassed, None);
                assert_eq!(rep.codec_collisions_skipped, 0);
                assert_eq!(rep.intervals_adapted, 1);
                adapted_ranges.push((lo, hi));
            }
        }
        assert!(
            adapted_ranges.len() >= 10,
            "expected >= 10 real FPs to adapt on I64Codec, got {}",
            adapted_ranges.len()
        );
        for &(lo, hi) in &adapted_ranges {
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::DefinitelyEmpty,
                "repeated FP after adapt_range for [{lo}, {hi}]"
            );
        }
        for &k in &stored {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }

    // 2. DecimalCodec(12, 2)
    {
        let dir = tempdir().unwrap();
        let codec = DecimalCodec::new(12, 2).unwrap();
        let filter =
            TypedAerisFilter::open(dir.path(), cfg.clone(), codec, TypedFilterConfig::new(16))
                .unwrap();

        let mut stored = Vec::new();
        for i in 0..220i64 {
            let k = (i - 110) * 10_000;
            filter.insert(&k).unwrap();
            stored.push(k);
        }

        let mut adapted = Vec::new();
        for probe in 0..8_000i64 {
            let lo = 10_000_000 + probe * 64;
            let hi = lo + 20;
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                let rep = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(rep.codec_collisions_skipped, 0);
                adapted.push((lo, hi));
            }
        }
        assert!(adapted.len() >= 10);
        for &(lo, hi) in &adapted {
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::DefinitelyEmpty
            );
        }
        for &k in &stored {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }

    // 3. CompositeCodec(16, 48)
    {
        let dir = tempdir().unwrap();
        let codec = CompositeCodec::new(16, 48).unwrap();
        let filter =
            TypedAerisFilter::open(dir.path(), cfg, codec, TypedFilterConfig::new(16)).unwrap();

        let mut stored = Vec::new();
        for i in 0..220u64 {
            let k = CompositeKey::new(7, i * 10_000);
            filter.insert(&k).unwrap();
            stored.push(k);
        }

        let mut adapted = Vec::new();
        for probe in 0..8_000u64 {
            let lo = CompositeKey::new(7, 10_000_000 + probe * 64);
            let hi = CompositeKey::new(7, 10_000_000 + probe * 64 + 20);
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                let rep = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(rep.codec_collisions_skipped, 0);
                adapted.push((lo, hi));
            }
        }
        assert!(adapted.len() >= 10);
        for &(lo, hi) in &adapted {
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::DefinitelyEmpty
            );
        }
        for k in &stored {
            assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }
}

#[test]
fn lossy_adaptation_safety_protects_collisions_while_adapting_real_hash_fps() {
    let cfg = fast_sharding_config(8, 7, 32, 12, 1.0 / 16.0, 2);

    // 1. Shifted TimestampCodec (shift_bits = 10 -> 1024-tick buckets)
    {
        let dir = tempdir().unwrap();
        let codec = TimestampCodec::new(TemporalUnit::Microseconds, 10).unwrap();
        let filter =
            TypedAerisFilter::open(dir.path(), cfg.clone(), codec, TypedFilterConfig::new(16))
                .unwrap();

        let live_ts = 50_000i64 * 1_024;
        filter.insert(&live_ts).unwrap();
        for i in 1..200i64 {
            filter.insert(&((50_000 + i * 200) * 1_024)).unwrap();
        }

        // Empty typed range [live_ts + 1, live_ts + 500] collides onto the exact same u64 bucket!
        let col_lo = live_ts + 1;
        let col_hi = live_ts + 500;
        assert_eq!(
            filter.query_range(&col_lo, &col_hi),
            TypedQueryOutcome::PossiblyPresent
        );
        let rep = filter.adapt_range(&col_lo, &col_hi).unwrap();
        assert!(
            rep.codec_collisions_skipped >= 1,
            "expected codec collision skip for shifted TimestampCodec"
        );
        assert_eq!(
            filter.query_point(&live_ts),
            TypedQueryOutcome::PossiblyPresent
        );
        assert!(filter.metrics().codec_collision_adapt_skips >= 1);

        // Now verify genuinely empty, non-colliding ranges with hash collisions DO adapt with 0 repeated FPs.
        let mut adapted = Vec::new();
        for probe in 0..8_000i64 {
            let lo = (500_000 + probe * 64) * 1_024;
            let hi = lo + 16 * 1_024;
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                let r = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(r.codec_collisions_skipped, 0);
                adapted.push((lo, hi));
            }
        }
        assert!(adapted.len() >= 10);
        for &(lo, hi) in &adapted {
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::DefinitelyEmpty
            );
        }
        assert_eq!(
            filter.query_point(&live_ts),
            TypedQueryOutcome::PossiblyPresent
        );
        filter.verify_all_invariants().unwrap();
    }

    // 2. UuidV7Codec (sub-millisecond collisions)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            cfg.clone(),
            UuidV7Codec::exact_ms(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let base_ms = 1_700_000_000_000u64;
        let live_uuid = make_uuid_v7(base_ms, 0x0000_0000_0000_0001);
        filter.insert(&live_uuid).unwrap();
        for i in 1..200u64 {
            filter.insert(&make_uuid_v7(base_ms + i * 200, i)).unwrap();
        }

        // Empty sub-ms range strictly above live_uuid in same millisecond.
        let col_lo = make_uuid_v7(base_ms, 0x0000_0000_0000_0100);
        let col_hi = make_uuid_v7(base_ms, 0x0000_0000_0000_0200);
        assert!(live_uuid < col_lo && col_lo < col_hi);
        let rep = filter.adapt_range(&col_lo, &col_hi).unwrap();
        assert!(rep.codec_collisions_skipped >= 1);
        assert_eq!(
            filter.query_point(&live_uuid),
            TypedQueryOutcome::PossiblyPresent
        );

        let mut adapted = Vec::new();
        for probe in 0..8_000u64 {
            let lo = make_uuid_v7(base_ms + 1_000_000 + probe * 64, 0);
            let hi = make_uuid_v7(base_ms + 1_000_000 + probe * 64 + 16, u64::MAX);
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                let r = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(r.codec_collisions_skipped, 0);
                adapted.push((lo, hi));
            }
        }
        assert!(adapted.len() >= 10);
        for (lo, hi) in &adapted {
            assert_eq!(
                filter.query_range(lo, hi),
                TypedQueryOutcome::DefinitelyEmpty
            );
        }
        assert_eq!(
            filter.query_point(&live_uuid),
            TypedQueryOutcome::PossiblyPresent
        );
        filter.verify_all_invariants().unwrap();
    }

    // 3. F64QuantCodec (quantization bucket collisions)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            cfg.clone(),
            F64QuantCodec::new(-10_000.0, 10_000.0, 10.0).unwrap(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let live_val = 12.31f64; // bucket floor((12.31 + 10000)*10) = 100123
        filter.insert(&live_val).unwrap();
        for i in 1..200 {
            filter.insert(&(-5_000.0 + (i as f64) * 20.0)).unwrap();
        }

        // Empty range [12.32, 12.38] shares bucket 100123 with live_val!
        let rep = filter.adapt_range(&12.32, &12.38).unwrap();
        assert!(rep.codec_collisions_skipped >= 1);
        assert_eq!(
            filter.query_point(&live_val),
            TypedQueryOutcome::PossiblyPresent
        );

        let mut adapted = Vec::new();
        for probe in 0..8_000 {
            let lo = 1_000.0 + (probe as f64) * 1.0;
            let hi = lo + 0.8;
            if filter.query_range(&lo, &hi) == TypedQueryOutcome::PossiblyPresent {
                let r = filter.adapt_range(&lo, &hi).unwrap();
                assert_eq!(r.codec_collisions_skipped, 0);
                adapted.push((lo, hi));
            }
        }
        assert!(adapted.len() >= 10);
        for &(lo, hi) in &adapted {
            assert_eq!(
                filter.query_range(&lo, &hi),
                TypedQueryOutcome::DefinitelyEmpty
            );
        }
        assert_eq!(
            filter.query_point(&live_val),
            TypedQueryOutcome::PossiblyPresent
        );
        filter.verify_all_invariants().unwrap();
    }

    // 4. ShortStringCodec (>8-byte truncation collisions)
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            cfg,
            ShortStringCodec::varchar(),
            TypedFilterConfig::new(16),
        )
        .unwrap();

        let live_str = b"order_id_00001";
        filter.insert(live_str).unwrap();
        for i in 0..200u32 {
            // Distinct 8-byte keys in 200 distinct partitions so Shard 0 reaches ~78% load.
            let k = format!("k{i:05}a0");
            filter.insert(k.as_bytes()).unwrap();
        }

        // Empty typed range [b"order_id_00002", b"order_id_00009"] truncates to b"order_id"!
        let rep = filter
            .adapt_range(b"order_id_00002", b"order_id_00009")
            .unwrap();
        assert!(rep.codec_collisions_skipped >= 1);
        assert_eq!(
            filter.query_point(live_str),
            TypedQueryOutcome::PossiblyPresent
        );

        // Non-colliding empty 8-byte string ranges (span = 26) with hash collisions DO adapt with 0 repeated FPs.
        let mut adapted = Vec::new();
        for probe in 0..8_000u32 {
            let lo = format!("z{probe:06}a");
            let hi = format!("z{probe:06}z");
            if filter.query_range(lo.as_bytes(), hi.as_bytes())
                == TypedQueryOutcome::PossiblyPresent
            {
                let r = filter.adapt_range(lo.as_bytes(), hi.as_bytes()).unwrap();
                assert_eq!(r.codec_collisions_skipped, 0);
                adapted.push((lo, hi));
            }
        }
        assert!(adapted.len() >= 10);
        for (lo, hi) in &adapted {
            assert_eq!(
                filter.query_range(lo.as_bytes(), hi.as_bytes()),
                TypedQueryOutcome::DefinitelyEmpty
            );
        }
        assert_eq!(
            filter.query_point(live_str),
            TypedQueryOutcome::PossiblyPresent
        );
        filter.verify_all_invariants().unwrap();
    }
}

#[test]
fn planner_bypass_rules_and_metrics_counters_are_exact() {
    // 1. Mega-range boundary + unbounded + inverted on I64Codec (m = 5 -> P = 32, S_max = 4 => max len 128).
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(8, 12, 32, 17, 1.0 / 256.0, 2),
            I64Codec::new(),
            TypedFilterConfig::new(4),
        )
        .unwrap();

        // Unbounded predicates (3 bypasses).
        assert_eq!(
            filter.query_optional_range(Some(&0), None),
            TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
        );
        assert_eq!(
            filter.query_optional_range(None, Some(&10)),
            TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
        );
        assert_eq!(
            filter.query_optional_range(None, None),
            TypedQueryOutcome::Bypass(BypassReason::UnboundedPredicate)
        );

        // Exact mega-range boundary: L = 128 => ceil(128 / 32) = 4 <= S_max (NOT bypassed).
        assert!(!filter.query_range(&0, &127).is_bypass());
        // L = 129 => ceil(129 / 32) = 5 > S_max (MegaRange bypass).
        assert_eq!(
            filter.query_range(&0, &128),
            TypedQueryOutcome::Bypass(BypassReason::MegaRange)
        );

        let m = filter.metrics();
        assert_eq!(m.bypass_count, 4);
        assert_eq!(m.mega_range_bypass_count, 1);
    }

    // 2. UUIDv4 range bypass.
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(8, 12, 32, 17, 1.0 / 256.0, 2),
            UuidV4Codec::new(7),
            TypedFilterConfig::default(),
        )
        .unwrap();
        assert_eq!(
            filter.query_range(&[0u8; 16], &[1u8; 16]),
            TypedQueryOutcome::Bypass(BypassReason::UnorderedKeyType)
        );
        assert_eq!(filter.metrics().bypass_count, 1);
        assert_eq!(filter.metrics().mega_range_bypass_count, 0);
    }

    // 3. NaN, +inf, -inf, and out-of-domain floats.
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(8, 12, 32, 17, 1.0 / 256.0, 2),
            F64QuantCodec::new(0.0, 100.0, 10.0).unwrap(),
            TypedFilterConfig::default(),
        )
        .unwrap();
        assert_eq!(
            filter.query_point(&f64::NAN),
            TypedQueryOutcome::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            filter.query_range(&0.0, &f64::INFINITY),
            TypedQueryOutcome::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            filter.query_range(&f64::NEG_INFINITY, &10.0),
            TypedQueryOutcome::Bypass(BypassReason::NonFiniteFloat)
        );
        assert_eq!(
            filter.query_range(&-1.0, &10.0),
            TypedQueryOutcome::Bypass(BypassReason::OutOfDomain)
        );
        assert_eq!(filter.metrics().bypass_count, 4);
    }

    // 4. Spatial Z-order k > K_max bypass.
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(8, 12, 32, 17, 1.0 / 256.0, 2),
            SimdSpatialMortonCodec::default_32bit(),
            TypedFilterConfig::default(),
        )
        .unwrap();
        assert_eq!(
            filter.query_range(&SpatialPoint2D::new(1, 1), &SpatialPoint2D::new(5, 5)),
            TypedQueryOutcome::Bypass(BypassReason::SpatialSplitLimitExceeded)
        );
        assert_eq!(filter.metrics().bypass_count, 1);
    }

    // 5. Composite prefix mismatch bypass.
    {
        let dir = tempdir().unwrap();
        let filter = TypedAerisFilter::open(
            dir.path(),
            fast_sharding_config(8, 12, 32, 17, 1.0 / 256.0, 2),
            CompositeCodec::new(16, 48).unwrap(),
            TypedFilterConfig::default(),
        )
        .unwrap();
        assert_eq!(
            filter.query_range(&CompositeKey::new(1, 10), &CompositeKey::new(2, 20)),
            TypedQueryOutcome::Bypass(BypassReason::CompositePrefixMismatch)
        );
        assert_eq!(filter.metrics().bypass_count, 1);
    }
}

#[test]
fn string_sharded_prefix_stripping_split_merge_and_truncation_delete_safety() {
    let dir = tempdir().unwrap();
    let bounds = vec![
        StringShardBounds::new(
            b"tenant_prod_us_east_0001_order_000000".to_vec(),
            Some(b"tenant_prod_us_east_0001_order_000299\xFF".to_vec()),
        )
        .unwrap(),
        StringShardBounds::new(
            b"tenant_prod_us_east_0001_order_000300".to_vec(),
            Some(b"tenant_prod_us_east_0001_order_000999\xFF".to_vec()),
        )
        .unwrap(),
    ];

    let filter = StringShardedAerisFilter::open_bounded_shards(
        dir.path(),
        fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2),
        TypedFilterConfig::new(64),
        StringEncodingMode::Varchar,
        bounds,
    )
    .unwrap();

    // Verify common_prefix stripping length >= 31 bytes ("tenant_prod_us_east_0001_order_").
    let initial_meta = filter.shard_prefix_metadata();
    assert_eq!(initial_meta.len(), 2);
    for meta in &initial_meta {
        assert!(
            meta.common_prefix.len() >= 31,
            "expected >=31-byte common prefix, got {:?}",
            String::from_utf8_lossy(&meta.common_prefix)
        );
    }

    // Insert 620 shared-prefix keys across both shards (8-byte suffix after shard prefix "order_000").
    let keys: Vec<Vec<u8>> = (0..620)
        .map(|i| format!("tenant_prod_us_east_0001_order_{i:06}_0000").into_bytes())
        .collect();
    for k in &keys {
        filter.insert(k).unwrap();
    }
    assert_eq!(filter.total_raw_keys(), keys.len());

    // 0 FN across 100% of inserted keys (point + range + selective & broad prefix).
    for k in &keys {
        assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
        assert_eq!(filter.query_range(k, k), TypedQueryOutcome::PossiblyPresent);
    }
    // Selective 7-byte suffix prefix (span = 256 -> ceil(256/32) = 8 <= S_max=64) probes directly.
    assert_eq!(
        filter.query_prefix(b"tenant_prod_us_east_0001_order_000420_000"),
        TypedQueryOutcome::PossiblyPresent
    );
    // Broad 2-byte suffix prefix exceeds S_max and cleanly triggers MegaRange bypass.
    assert_eq!(
        filter.query_prefix(b"tenant_prod_us_east_0001_order_00042"),
        TypedQueryOutcome::Bypass(BypassReason::MegaRange)
    );

    // Split shard 0 and shard 1; verify child prefixes >= parent prefix and 0 dropped keys.
    let s0 = filter.shard_bounds()[0].0;
    let split0 = filter.split_shard(s0).unwrap();
    assert!(split0.left_prefix.len() >= split0.old_prefix.len());
    assert!(split0.right_prefix.len() >= split0.old_prefix.len());
    assert_eq!(filter.total_raw_keys(), keys.len());
    assert_eq!(filter.shard_count(), 3);

    let s_last = filter.shard_bounds().last().unwrap().0;
    let split1 = filter.split_shard(s_last).unwrap();
    assert!(split1.left_prefix.len() >= split1.old_prefix.len());
    assert!(split1.right_prefix.len() >= split1.old_prefix.len());
    assert_eq!(filter.total_raw_keys(), keys.len());
    assert_eq!(filter.shard_count(), 4);

    for k in &keys {
        assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
    }

    // Merge the first two adjacent shards; verify exact LCP merge prefix & 0 dropped keys.
    let active = filter.shard_bounds();
    let merge_rep = filter
        .merge_adjacent_shards(active[0].0, active[1].0)
        .unwrap();
    assert_eq!(
        merge_rep.merged_prefix,
        longest_common_prefix(&merge_rep.left_prefix, &merge_rep.right_prefix)
    );
    assert_eq!(filter.total_raw_keys(), keys.len());
    assert_eq!(filter.shard_count(), 3);
    for k in &keys {
        assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
    }

    // Truncation-collision delete preservation: two distinct keys sharing >8 suffix bytes.
    let col_a = b"tenant_prod_us_east_0001_order_000900_extra_00001";
    let col_b = b"tenant_prod_us_east_0001_order_000900_extra_00002";
    filter.insert(col_a).unwrap();
    filter.insert(col_b).unwrap();
    assert_eq!(
        filter.query_point(col_a),
        TypedQueryOutcome::PossiblyPresent
    );
    assert_eq!(
        filter.query_point(col_b),
        TypedQueryOutcome::PossiblyPresent
    );

    assert!(filter.delete(col_a).unwrap());
    // col_b MUST still be PossiblyPresent (encoded u64 refcount preserved!).
    assert_eq!(
        filter.query_point(col_b),
        TypedQueryOutcome::PossiblyPresent
    );
    assert!(filter.delete(col_b).unwrap());
    assert!(!filter.delete(col_b).unwrap());

    filter.verify_all_invariants().unwrap();
}

#[test]
fn multithreaded_rcu_concurrency_typed_i64_and_string_sharded() {
    // Part A: TypedAerisFilter<I64Codec> — 4 readers + 2 writers + 1 topology thread, Barrier-synced.
    {
        let dir = tempdir().unwrap();
        let filter = Arc::new(
            TypedAerisFilter::open(
                dir.path(),
                fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2)
                    .with_max_shards(16)
                    .with_min_shards(1),
                I64Codec::new(),
                TypedFilterConfig::new(16),
            )
            .unwrap(),
        );

        let pre_keys: Arc<Vec<i64>> = Arc::new(
            (0..200i64)
                .map(|i| {
                    if i % 2 == 0 {
                        -(i + 1) * 100
                    } else {
                        (i + 1) * 100
                    }
                })
                .collect(),
        );
        for &k in pre_keys.iter() {
            filter.insert(&k).unwrap();
        }

        let barrier = Arc::new(Barrier::new(7));
        let writers_done = Arc::new(AtomicBool::new(false));
        let topo_done = Arc::new(AtomicBool::new(false));

        let mut reader_handles = Vec::with_capacity(4);
        for tid in 0..4usize {
            let f = Arc::clone(&filter);
            let pre = Arc::clone(&pre_keys);
            let bar = Arc::clone(&barrier);
            let w_done = Arc::clone(&writers_done);
            let t_done = Arc::clone(&topo_done);
            reader_handles.push(thread::spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(0xC001_0000 + tid as u64);
                bar.wait();
                let mut rounds = 0usize;
                while !(w_done.load(Ordering::Acquire) && t_done.load(Ordering::Acquire))
                    || rounds < 40
                {
                    let k = pre[rng.gen_range(0..pre.len())];
                    assert_eq!(
                        f.query_point(&k),
                        TypedQueryOutcome::PossiblyPresent,
                        "FN on pre-inserted i64 key {k} during live RCU stress"
                    );
                    assert_eq!(
                        f.query_range(&(k - 5), &(k + 5)),
                        TypedQueryOutcome::PossiblyPresent,
                        "FN on range around pre-inserted i64 key {k}"
                    );
                    let probe = rng.gen_range(-200_000i64..200_000);
                    let _ = f.query_range(&probe, &(probe + 25));
                    rounds += 1;
                }
            }));
        }

        let mut writer_handles = Vec::with_capacity(2);
        for wid in 0..2i64 {
            let f = Arc::clone(&filter);
            let bar = Arc::clone(&barrier);
            writer_handles.push(thread::spawn(move || {
                let mut committed = Vec::with_capacity(120);
                bar.wait();
                for step in 0..120i64 {
                    // Live inserts strictly in [100_000, 300_000]; disjoint from empty adapt domain.
                    let key = 100_000 + wid * 100_000 + step * 17;
                    f.insert(&key).unwrap();
                    committed.push(key);

                    if step % 12 == 0 {
                        // Dedicated genuinely empty range far below all inserted keys.
                        let empty_lo = -900_000_000 - wid * 1_000_000 - step * 100;
                        let empty_hi = empty_lo + 20;
                        let _ = f.adapt_range(&empty_lo, &empty_hi).unwrap();
                    }
                }
                committed
            }));
        }

        let topo_filter = Arc::clone(&filter);
        let topo_bar = Arc::clone(&barrier);
        let topo_flag = Arc::clone(&topo_done);
        let topo_handle = thread::spawn(move || {
            topo_bar.wait();
            let mut splits = 0usize;
            let mut merges = 0usize;
            for cycle in 0..6usize {
                if cycle % 2 == 0 {
                    let snaps = topo_filter.system().shard_telemetry_snapshots();
                    if let Some(hot) = snaps.iter().max_by_key(|s| s.key_count) {
                        if hot.key_count >= 2 && topo_filter.split_shard(hot.shard_id).is_ok() {
                            splits += 1;
                        }
                    }
                } else {
                    let bounds = topo_filter.system().shard_bounds();
                    if bounds.len() >= 2 {
                        for pair in bounds.windows(2) {
                            if topo_filter
                                .merge_adjacent_shards(pair[0].0, pair[1].0)
                                .is_ok()
                            {
                                merges += 1;
                                break;
                            }
                        }
                    }
                }
            }
            topo_flag.store(true, Ordering::Release);
            (splits, merges)
        });

        let mut all_committed = Vec::new();
        for wh in writer_handles {
            all_committed.extend(wh.join().expect("i64 writer panicked"));
        }
        writers_done.store(true, Ordering::Release);
        let (splits, merges) = topo_handle.join().expect("i64 topology thread panicked");
        for rh in reader_handles {
            rh.join().expect("i64 reader panicked");
        }

        assert!(
            splits >= 1,
            "expected >= 1 live split on TypedAerisFilter<I64Codec>"
        );
        assert!(
            merges >= 1,
            "expected >= 1 live merge on TypedAerisFilter<I64Codec>"
        );
        for &k in pre_keys.iter().chain(all_committed.iter()) {
            assert_eq!(filter.query_point(&k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }

    // Part B: StringShardedAerisFilter — 4 readers + 2 writers + 1 topology thread, Barrier-synced.
    {
        let dir = tempdir().unwrap();
        let bounds = vec![
            StringShardBounds::new(
                b"tenant_rcu_0001_item_000000".to_vec(),
                Some(b"tenant_rcu_0001_item_000499\xFF".to_vec()),
            )
            .unwrap(),
            StringShardBounds::new(
                b"tenant_rcu_0001_item_000500".to_vec(),
                Some(b"tenant_rcu_0001_item_000999\xFF".to_vec()),
            )
            .unwrap(),
        ];

        let filter = Arc::new(
            StringShardedAerisFilter::open_bounded_shards(
                dir.path(),
                fast_sharding_config(9, 12, 32, 17, 1.0 / 256.0, 2)
                    .with_max_shards(16)
                    .with_min_shards(1),
                TypedFilterConfig::new(64),
                StringEncodingMode::Varchar,
                bounds,
            )
            .unwrap(),
        );

        let pre_keys: Arc<Vec<Vec<u8>>> = Arc::new(
            (0..200)
                .map(|i| {
                    let id = if i < 100 { i * 2 } else { 500 + (i - 100) * 2 };
                    format!("tenant_rcu_0001_item_{id:06}").into_bytes()
                })
                .collect(),
        );
        for k in pre_keys.iter() {
            filter.insert(k).unwrap();
        }

        let barrier = Arc::new(Barrier::new(7));
        let writers_done = Arc::new(AtomicBool::new(false));
        let topo_done = Arc::new(AtomicBool::new(false));

        let mut reader_handles = Vec::with_capacity(4);
        for tid in 0..4usize {
            let f = Arc::clone(&filter);
            let pre = Arc::clone(&pre_keys);
            let bar = Arc::clone(&barrier);
            let w_done = Arc::clone(&writers_done);
            let t_done = Arc::clone(&topo_done);
            reader_handles.push(thread::spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(0xC002_0000 + tid as u64);
                bar.wait();
                let mut rounds = 0usize;
                while !(w_done.load(Ordering::Acquire) && t_done.load(Ordering::Acquire))
                    || rounds < 40
                {
                    let k = &pre[rng.gen_range(0..pre.len())];
                    assert_eq!(
                        f.query_point(k),
                        TypedQueryOutcome::PossiblyPresent,
                        "FN on pre-inserted string key during live RCU stress"
                    );
                    assert_eq!(f.query_range(k, k), TypedQueryOutcome::PossiblyPresent);
                    rounds += 1;
                }
            }));
        }

        let mut writer_handles = Vec::with_capacity(2);
        for wid in 0..2usize {
            let f = Arc::clone(&filter);
            let bar = Arc::clone(&barrier);
            writer_handles.push(thread::spawn(move || {
                let mut committed = Vec::with_capacity(100);
                bar.wait();
                for step in 0..100usize {
                    let id = if wid == 0 {
                        201 + step * 2
                    } else {
                        701 + step * 2
                    };
                    let key = format!("tenant_rcu_0001_item_{id:06}").into_bytes();
                    f.insert(&key).unwrap();
                    committed.push(key);
                }
                committed
            }));
        }

        let topo_filter = Arc::clone(&filter);
        let topo_bar = Arc::clone(&barrier);
        let topo_flag = Arc::clone(&topo_done);
        let topo_handle = thread::spawn(move || {
            topo_bar.wait();
            let mut splits = 0usize;
            let mut merges = 0usize;
            for cycle in 0..6usize {
                let active = topo_filter.shard_bounds();
                if cycle % 2 == 0 {
                    for (sid, _) in &active {
                        if topo_filter.split_shard(*sid).is_ok() {
                            splits += 1;
                            break;
                        }
                    }
                } else if active.len() >= 2 {
                    for pair in active.windows(2) {
                        if topo_filter
                            .merge_adjacent_shards(pair[0].0, pair[1].0)
                            .is_ok()
                        {
                            merges += 1;
                            break;
                        }
                    }
                }
            }
            topo_flag.store(true, Ordering::Release);
            (splits, merges)
        });

        let mut all_committed = Vec::new();
        for wh in writer_handles {
            all_committed.extend(wh.join().expect("string writer panicked"));
        }
        writers_done.store(true, Ordering::Release);
        let (splits, merges) = topo_handle.join().expect("string topology thread panicked");
        for rh in reader_handles {
            rh.join().expect("string reader panicked");
        }

        assert!(
            splits >= 1,
            "expected >= 1 live split on StringShardedAerisFilter"
        );
        assert!(
            merges >= 1,
            "expected >= 1 live merge on StringShardedAerisFilter"
        );
        assert_eq!(
            filter.total_raw_keys(),
            pre_keys.len() + all_committed.len()
        );
        for k in pre_keys.iter().chain(all_committed.iter()) {
            assert_eq!(filter.query_point(k), TypedQueryOutcome::PossiblyPresent);
        }
        filter.verify_all_invariants().unwrap();
    }
}
