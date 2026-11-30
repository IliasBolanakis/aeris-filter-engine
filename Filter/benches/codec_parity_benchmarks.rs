//! Multi-Key-Type Codec & Facade Parity Microbenchmarks for the Aeris-Based
//! Optimized Range Filtering System.
//!
//! Covers 4 targeted parity benchmark groups:
//! 1. `u64_hot_path_parity_100k`: Raw `u64` vs `I64Codec`-projected `AerisFilter`
//!    (`N = 100_000`, `q = 17, r = 12, m = 5, R = 32`, batch = `1024`).
//! 2. `codec_encode_and_range_projection_batch1024`: Pure zero-allocation encoding and
//!    range-projection throughput across all SQL key families, including BMI2 `PDEP`/`PEXT`
//!    [`SimdSpatialMortonCodec`] vs [`SpatialMortonCodec<ScalarMortonInterleaver>`].
//! 3. `sharded_vs_typed_facade_50k`: 8-shard [`ShardedAerisSystem::query_range`] (raw `u64`)
//!    vs [`TypedAerisFilter<U64Codec>`] and [`TypedAerisFilter<I64Codec>`] (`N = 50_000`,
//!    `q = 14, r = 12, m = 5, R = 32`, batch = `1024`).
//! 4. `string_shard_prefix_query_10k`: [`StringShardedAerisFilter`] point and range query
//!    throughput on 24-byte shared-prefix strings (`N = 10_000`, 4 bounded shards, batch = `1024`).

use aeris_core::AerisFilter;
use aeris_scale::{
    ShardedAerisSystem, ShardingConfig, SimdSpatialMortonCodec, StringShardBounds,
    StringShardedAerisFilter, TypedAerisFilter, TypedFilterConfig,
};
use aeris_storage::{ReverseMapConfig, RocksDbReverseMap};
use aeris_types::{
    decode_i64, CompositeCodec, CompositeKey, DecimalCodec, F64QuantCodec, FilterConfig, I64Codec,
    Key, KeyCodec, PointProjection, QueryRange, RangeFilter, RangeProjection,
    ScalarMortonInterleaver, ShortStringCodec, SpatialMortonCodec, SpatialPoint2D,
    StringEncodingMode, TemporalUnit, TimestampCodec, TypedQueryOutcome, U64Codec, UuidV4Codec,
    UuidV7Codec,
};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tempfile::TempDir;

const KEYSPACE_MASK: u64 = (1u64 << 48) - 1;
const BATCH_LEN: usize = 1_024;
const SAMPLE_SIZE: usize = 20;
const WARM_UP_TIME: Duration = Duration::from_millis(500);
const MEASUREMENT_TIME: Duration = Duration::from_millis(1_500);

fn generate_uniform_u64_keys(seed: u64, count: usize) -> (Vec<Key>, BTreeSet<Key>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut set = BTreeSet::new();
    while set.len() < count {
        set.insert(rng.gen::<u64>() & KEYSPACE_MASK);
    }
    let vec: Vec<Key> = set.iter().copied().collect();
    (vec, set)
}

fn generate_empty_u64_queries(
    seed: u64,
    key_set: &BTreeSet<Key>,
    range_len: u64,
    count: usize,
) -> Vec<QueryRange> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let max_start = KEYSPACE_MASK.saturating_sub(range_len);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let start = rng.gen_range(0..=max_start);
        let range = QueryRange::with_len(start, range_len).expect("valid range");
        if key_set.range(range.start()..=range.end()).next().is_none() {
            out.push(range);
        }
    }
    out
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

/// Group 1: Direct `AerisFilter::query_point` & `query_range` (`N = 100_000`, `q = 17`,
/// `r = 12`, `m = 5`, `R = 32`, batch = `1024`) on raw `u64` vs `I64Codec`-projected keys.
fn bench_u64_hot_path_parity(c: &mut Criterion) {
    const NUM_KEYS: usize = 100_000;

    let temp_dir = TempDir::new().expect("temp dir for u64 parity bench");
    let (keys, key_set) = generate_uniform_u64_keys(0xCA01_0001, NUM_KEYS);

    let cfg = FilterConfig::new(17, 12, 32, 17, 1.0 / 256.0).expect("valid parity cfg");
    let rm = RocksDbReverseMap::open(
        temp_dir.path().join("rm"),
        ReverseMapConfig::for_wal_coupled(),
    )
    .expect("open RM");
    let filter = AerisFilter::bulk_load(cfg, &keys, &rm).expect("bulk_load 100k filter");

    let point_u64: Vec<u64> = generate_empty_u64_queries(0xCA01_0002, &key_set, 1, BATCH_LEN)
        .into_iter()
        .map(|r| r.start())
        .collect();
    let point_i64: Vec<i64> = point_u64.iter().map(|&k| decode_i64(k)).collect();

    let range_u64 = generate_empty_u64_queries(0xCA01_0003, &key_set, 32, BATCH_LEN);
    let range_i64: Vec<(i64, i64)> = range_u64
        .iter()
        .map(|r| (decode_i64(r.start()), decode_i64(r.end())))
        .collect();
    let i64_codec = I64Codec::new();

    let mut group = c.benchmark_group("u64_hot_path_parity_100k");
    group
        .sample_size(SAMPLE_SIZE)
        .warm_up_time(WARM_UP_TIME)
        .measurement_time(MEASUREMENT_TIME)
        .throughput(Throughput::Elements(BATCH_LEN as u64));

    group.bench_function("raw_u64_query_point_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for &k in &point_u64 {
                if filter.query_point(black_box(k)) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("i64_codec_projected_query_point_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for &k in &point_i64 {
                if let PointProjection::Encoded(u) = i64_codec.encode_point_query(black_box(&k)) {
                    if filter.query_point(u) {
                        hits += 1;
                    }
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("raw_u64_query_range_r32_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for &r in &range_u64 {
                if filter.query_range(black_box(r)) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("i64_codec_projected_query_range_r32_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for &(lo, hi) in &range_i64 {
                if let RangeProjection::Exact(s, e) =
                    i64_codec.encode_range_query(black_box(&lo), black_box(&hi))
                {
                    if let Ok(r) = QueryRange::new(s, e) {
                        if filter.query_range(r) {
                            hits += 1;
                        }
                    }
                }
            }
            black_box(hits)
        });
    });

    group.finish();
}

/// Group 2: Pure per-codec zero-allocation encoding & range-projection throughput
/// (`batch = 1024`), including BMI2 `PDEP`/`PEXT` SIMD Morton vs Scalar Morton.
fn bench_codec_encode_and_range_projection(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(0xCA02_0001);

    let i64_codec = I64Codec::new();
    let i64_pairs: Vec<(i64, i64)> = (0..BATCH_LEN)
        .map(|_| {
            let lo = rng.gen_range(-1_000_000_000i64..1_000_000_000);
            (lo, lo + 31)
        })
        .collect();

    let ts_codec = TimestampCodec::new(TemporalUnit::Microseconds, 10).expect("valid ts codec");
    let ts_pairs: Vec<(i64, i64)> = (0..BATCH_LEN)
        .map(|_| {
            let lo = rng.gen_range(0i64..1_000_000_000_000);
            (lo, lo + 32_768)
        })
        .collect();

    let dec_codec = DecimalCodec::new(18, 4).expect("valid decimal codec");
    let dec_pairs: Vec<(i64, i64)> = (0..BATCH_LEN)
        .map(|_| {
            let lo = rng.gen_range(-10_000_000_000i64..10_000_000_000);
            (lo, lo + 500)
        })
        .collect();

    let comp_codec = CompositeCodec::new(32, 32).expect("valid composite codec");
    let comp_pairs: Vec<(CompositeKey, CompositeKey)> = (0..BATCH_LEN)
        .map(|_| {
            let eq = rng.gen::<u32>() as u64;
            let r = rng.gen_range(0u64..(u32::MAX as u64 - 64));
            (CompositeKey::new(eq, r), CompositeKey::new(eq, r + 31))
        })
        .collect();

    let str_prefix = b"tenant_prod_001_".to_vec(); // 16-byte prefix
    let str_codec = ShortStringCodec::varchar_with_prefix(str_prefix);
    let str_pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..BATCH_LEN)
        .map(|i| {
            let lo = format!("tenant_prod_001_{i:07}0").into_bytes();
            let hi = format!("tenant_prod_001_{i:07}9").into_bytes();
            (lo, hi)
        })
        .collect();

    let v4_codec = UuidV4Codec::new(0x5EED_CAFE);
    let v4_keys: Vec<[u8; 16]> = (0..BATCH_LEN)
        .map(|_| {
            let mut u = [0u8; 16];
            rng.fill(&mut u);
            u
        })
        .collect();

    let v7_codec = UuidV7Codec::exact_ms();
    let v7_pairs: Vec<([u8; 16], [u8; 16])> = (0..BATCH_LEN)
        .map(|i| {
            let ts = 1_700_000_000_000u64 + (i as u64) * 100;
            (make_uuid_v7(ts, 0), make_uuid_v7(ts + 30, u64::MAX))
        })
        .collect();

    let f64_codec = F64QuantCodec::new(-10_000.0, 10_000.0, 100.0).expect("valid f64 codec");
    let f64_pairs: Vec<(f64, f64)> = (0..BATCH_LEN)
        .map(|_| {
            let lo = rng.gen_range(-9_000.0..9_000.0);
            (lo, lo + 0.25)
        })
        .collect();

    let scalar_morton = SpatialMortonCodec::<ScalarMortonInterleaver>::default_32bit();
    let simd_morton = SimdSpatialMortonCodec::default_32bit();
    let spatial_pts: Vec<SpatialPoint2D> = (0..BATCH_LEN)
        .map(|_| SpatialPoint2D::new(rng.gen(), rng.gen()))
        .collect();
    // Mix of aligned 4x4 boxes and cross-seam 2x2 boxes exercising decomposition without trivial bypasses.
    let spatial_boxes: Vec<(SpatialPoint2D, SpatialPoint2D)> = (0..BATCH_LEN)
        .map(|i| {
            if i % 2 == 0 {
                let x0 = rng.gen::<u32>() & 0x0FFF_FFFC;
                let y0 = rng.gen::<u32>() & 0x0FFF_FFFC;
                (
                    SpatialPoint2D::new(x0, y0),
                    SpatialPoint2D::new(x0 + 3, y0 + 3),
                )
            } else {
                let x0 = (rng.gen::<u32>() & 0x0FFF_FFFE) | 1;
                let y0 = (rng.gen::<u32>() & 0x0FFF_FFFE) | 1;
                (
                    SpatialPoint2D::new(x0, y0),
                    SpatialPoint2D::new(x0 + 1, y0 + 1),
                )
            }
        })
        .collect();

    let mut group = c.benchmark_group("codec_encode_and_range_projection_batch1024");
    group
        .sample_size(SAMPLE_SIZE)
        .warm_up_time(WARM_UP_TIME)
        .measurement_time(MEASUREMENT_TIME)
        .throughput(Throughput::Elements(BATCH_LEN as u64));

    group.bench_function("i64_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for &(lo, hi) in &i64_pairs {
                if let RangeProjection::Exact(s, e) =
                    i64_codec.encode_range_query(black_box(&lo), black_box(&hi))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("timestamp_shift10_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for &(lo, hi) in &ts_pairs {
                if let RangeProjection::Coarsened(s, e) =
                    ts_codec.encode_range_query(black_box(&lo), black_box(&hi))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("decimal_18_4_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for &(lo, hi) in &dec_pairs {
                if let RangeProjection::Exact(s, e) =
                    dec_codec.encode_range_query(black_box(&lo), black_box(&hi))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("composite_32_32_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for (lo, hi) in &comp_pairs {
                if let RangeProjection::Exact(s, e) =
                    comp_codec.encode_range_query(black_box(lo), black_box(hi))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("short_string_prefix16_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for (lo, hi) in &str_pairs {
                if let RangeProjection::Coarsened(s, e) =
                    str_codec.encode_range_query(black_box(lo.as_slice()), black_box(hi.as_slice()))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("uuid_v4_point_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for u in &v4_keys {
                if let PointProjection::Encoded(k) = v4_codec.encode_point_query(black_box(u)) {
                    acc = acc.wrapping_add(k);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("uuid_v7_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for (lo, hi) in &v7_pairs {
                if let RangeProjection::Coarsened(s, e) =
                    v7_codec.encode_range_query(black_box(lo), black_box(hi))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("f64_quant_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for &(lo, hi) in &f64_pairs {
                if let RangeProjection::Coarsened(s, e) =
                    f64_codec.encode_range_query(black_box(&lo), black_box(&hi))
                {
                    acc = acc.wrapping_add(s ^ e);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("spatial_morton_scalar_point_encode", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for p in &spatial_pts {
                if let PointProjection::Encoded(z) = scalar_morton.encode_point_query(black_box(p))
                {
                    acc = acc.wrapping_add(z);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("spatial_morton_simd_point_encode", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for p in &spatial_pts {
                if let PointProjection::Encoded(z) = simd_morton.encode_point_query(black_box(p)) {
                    acc = acc.wrapping_add(z);
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("spatial_morton_scalar_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for (lo, hi) in &spatial_boxes {
                match scalar_morton.encode_range_query(black_box(lo), black_box(hi)) {
                    RangeProjection::Exact(s, e) | RangeProjection::Coarsened(s, e) => {
                        acc = acc.wrapping_add(s ^ e);
                    }
                    RangeProjection::MultiInterval(iv) => {
                        acc = acc.wrapping_add(iv.len() as u64);
                    }
                    RangeProjection::Bypass(_) => {}
                }
            }
            black_box(acc)
        });
    });

    group.bench_function("spatial_morton_simd_range_projection", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for (lo, hi) in &spatial_boxes {
                match simd_morton.encode_range_query(black_box(lo), black_box(hi)) {
                    RangeProjection::Exact(s, e) | RangeProjection::Coarsened(s, e) => {
                        acc = acc.wrapping_add(s ^ e);
                    }
                    RangeProjection::MultiInterval(iv) => {
                        acc = acc.wrapping_add(iv.len() as u64);
                    }
                    RangeProjection::Bypass(_) => {}
                }
            }
            black_box(acc)
        });
    });

    group.finish();
}

/// Group 3: 8-shard [`ShardedAerisSystem::query_range`] (raw `u64`) vs
/// [`TypedAerisFilter<U64Codec>`] and [`TypedAerisFilter<I64Codec>`]
/// (`N = 50_000`, `q = 14`, `r = 12`, `m = 5`, `R = 32`, batch = `1024`).
fn bench_sharded_vs_typed_facade(c: &mut Criterion) {
    const NUM_KEYS: usize = 50_000;
    const NUM_SHARDS: usize = 8;

    let temp_dir = TempDir::new().expect("temp dir for sharded facade bench");
    let shard_cfg = FilterConfig::new(14, 12, 32, 17, 1.0 / 256.0).expect("valid shard cfg");
    let sharding_cfg = ShardingConfig::new(shard_cfg)
        .with_initial_shard_count(NUM_SHARDS)
        .with_min_shards(NUM_SHARDS)
        .with_max_shards(NUM_SHARDS)
        .with_reverse_map_config(ReverseMapConfig::for_wal_coupled());

    let sys_u64 = Arc::new(
        ShardedAerisSystem::open(temp_dir.path().join("sharded_u64"), sharding_cfg.clone())
            .expect("open 8-shard u64 system"),
    );
    let sys_i64 = Arc::new(
        ShardedAerisSystem::open(temp_dir.path().join("sharded_i64"), sharding_cfg)
            .expect("open 8-shard i64 system"),
    );

    let bounds = sys_u64.shard_bounds();
    let per_shard = NUM_KEYS / NUM_SHARDS;
    let mut handles = Vec::with_capacity(NUM_SHARDS);
    for (idx, &(_, b)) in bounds.iter().enumerate() {
        let su = Arc::clone(&sys_u64);
        let si = Arc::clone(&sys_i64);
        handles.push(thread::spawn(move || {
            let mut rng = ChaCha8Rng::seed_from_u64(0xCA03_1000 + idx as u64);
            let span = b.max_key - b.min_key;
            let mut seen = HashSet::with_capacity(per_shard);
            while seen.len() < per_shard {
                let k = b.min_key + (rng.gen::<u64>() % span);
                if seen.insert(k) {
                    su.insert(k).expect("u64 bench shard insert");
                    si.insert(k).expect("i64 bench shard insert");
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("bench seed thread panicked");
    }

    let raw_sys_u64 = Arc::try_unwrap(sys_u64).ok().expect("unique arc");
    let raw_sys_i64 = Arc::try_unwrap(sys_i64).ok().expect("unique arc");
    let typed_u64 =
        TypedAerisFilter::new(raw_sys_u64, U64Codec::new(), TypedFilterConfig::default())
            .expect("typed u64 filter");
    let typed_i64 =
        TypedAerisFilter::new(raw_sys_i64, I64Codec::new(), TypedFilterConfig::default())
            .expect("typed i64 filter");

    let mut q_rng = ChaCha8Rng::seed_from_u64(0xCA03_2001);
    let queries_u64: Vec<QueryRange> = (0..BATCH_LEN)
        .map(|_| {
            // Keep queries strictly within a single shard & within S_max (len = 32 -> 1 subquery).
            let start = q_rng.gen::<u64>().min(u64::MAX - 32);
            QueryRange::with_len(start, 32).expect("valid range")
        })
        .collect();
    let queries_i64: Vec<(i64, i64)> = queries_u64
        .iter()
        .map(|r| (decode_i64(r.start()), decode_i64(r.end())))
        .collect();

    let mut group = c.benchmark_group("sharded_vs_typed_facade_50k");
    group
        .sample_size(SAMPLE_SIZE)
        .warm_up_time(WARM_UP_TIME)
        .measurement_time(MEASUREMENT_TIME)
        .throughput(Throughput::Elements(BATCH_LEN as u64));

    group.bench_function("sharded_raw_u64_query_range_batch1024", |b| {
        let raw_ref = typed_u64.system();
        b.iter(|| {
            let mut hits = 0usize;
            for &r in &queries_u64 {
                if raw_ref.query_range(black_box(r)) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("typed_u64_facade_query_range_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for &r in &queries_u64 {
                let lo = r.start();
                let hi = r.end();
                if typed_u64.query_range(black_box(&lo), black_box(&hi))
                    == TypedQueryOutcome::PossiblyPresent
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("typed_i64_facade_query_range_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for &(lo, hi) in &queries_i64 {
                if typed_i64.query_range(black_box(&lo), black_box(&hi))
                    == TypedQueryOutcome::PossiblyPresent
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.finish();
}

/// Group 4: [`StringShardedAerisFilter`] point and range query throughput on 24-byte
/// shared-prefix strings (`N = 10_000`, 4 bounded shards, batch = `1024`).
fn bench_string_shard_prefix_query(c: &mut Criterion) {
    const NUM_KEYS: usize = 10_000;
    const NUM_SHARDS: usize = 4;

    let temp_dir = TempDir::new().expect("temp dir for string shard bench");
    // 24-byte shared prefix: "tenant_prod_us_east_0001" (24 bytes), plus "_<shard>_" (27 bytes/shard),
    // followed by 8-byte ASCII suffix so short suffix ranges differ only in LSB and never trigger MegaRange.
    let bounds: Vec<StringShardBounds> = (0..NUM_SHARDS)
        .map(|s| {
            StringShardBounds::new(
                format!("tenant_prod_us_east_0001_{s}_00000000").into_bytes(),
                Some(format!("tenant_prod_us_east_0001_{s}_99999999").into_bytes()),
            )
            .expect("valid string shard bounds")
        })
        .collect();

    let shard_cfg = FilterConfig::new(13, 12, 32, 17, 1.0 / 256.0).expect("valid str shard cfg");
    let sharding_cfg = ShardingConfig::new(shard_cfg)
        .with_initial_shard_count(NUM_SHARDS)
        .with_min_shards(NUM_SHARDS)
        .with_max_shards(NUM_SHARDS)
        .with_reverse_map_config(ReverseMapConfig::for_wal_coupled());

    let filter = StringShardedAerisFilter::open_bounded_shards(
        temp_dir.path().join("str_sharded"),
        sharding_cfg,
        TypedFilterConfig::new(16),
        StringEncodingMode::Varchar,
        bounds,
    )
    .expect("open StringShardedAerisFilter");

    let per_shard = NUM_KEYS / NUM_SHARDS;
    for s in 0..NUM_SHARDS {
        for i in 0..per_shard {
            let key = format!("tenant_prod_us_east_0001_{s}_{:08}", i * 100).into_bytes();
            filter.insert(&key).expect("insert string key");
        }
    }

    let mut rng = ChaCha8Rng::seed_from_u64(0xCA04_0001);
    let point_queries: Vec<Vec<u8>> = (0..BATCH_LEN)
        .map(|_| {
            let s = rng.gen_range(0..NUM_SHARDS);
            let id = rng.gen_range(0..900_000u32);
            format!("tenant_prod_us_east_0001_{s}_{id:08}").into_bytes()
        })
        .collect();

    // Short 10-value ASCII suffix ranges differing only in byte 7 (u64 span = 9 <= P=32 -> 1 subquery).
    let range_queries: Vec<(Vec<u8>, Vec<u8>)> = (0..BATCH_LEN)
        .map(|_| {
            let s = rng.gen_range(0..NUM_SHARDS);
            let base = rng.gen_range(0..90_000u32);
            let lo = format!("tenant_prod_us_east_0001_{s}_{base:07}0").into_bytes();
            let hi = format!("tenant_prod_us_east_0001_{s}_{base:07}9").into_bytes();
            (lo, hi)
        })
        .collect();
    assert!(
        !filter
            .query_range(&range_queries[0].0, &range_queries[0].1)
            .is_bypass(),
        "benchmark string ranges must probe shards directly without MegaRange bypass"
    );

    let mut group = c.benchmark_group("string_shard_prefix_query_10k");
    group
        .sample_size(SAMPLE_SIZE)
        .warm_up_time(WARM_UP_TIME)
        .measurement_time(MEASUREMENT_TIME)
        .throughput(Throughput::Elements(BATCH_LEN as u64));

    group.bench_function("string_sharded_4shards_query_point_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for k in &point_queries {
                if filter.query_point(black_box(k.as_slice())) == TypedQueryOutcome::PossiblyPresent
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("string_sharded_4shards_query_range_batch1024", |b| {
        b.iter(|| {
            let mut hits = 0usize;
            for (lo, hi) in &range_queries {
                if filter.query_range(black_box(lo.as_slice()), black_box(hi.as_slice()))
                    == TypedQueryOutcome::PossiblyPresent
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_u64_hot_path_parity,
    bench_codec_encode_and_range_projection,
    bench_sharded_vs_typed_facade,
    bench_string_shard_prefix_query,
);
criterion_main!(benches);
