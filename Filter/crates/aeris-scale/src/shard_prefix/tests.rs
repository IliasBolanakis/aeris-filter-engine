//! Unit and concurrency tests for [`super::StringShardedAerisFilter`].

use super::*;
use std::thread;
use tempfile::tempdir;

fn test_sharding_config() -> ShardingConfig {
    let base = FilterConfig::new(8, 12, 32, 17, 1.0 / 256.0).expect("valid filter cfg");
    ShardingConfig::new(base)
        .with_min_shards(1)
        .with_max_shards(16)
}

#[test]
fn next_lexicographical_key_and_bounds_invariants() {
    let k = b"abc";
    let next = next_lexicographical_key(k);
    assert_eq!(next, b"abc\x00");
    assert!(k.as_slice() < next.as_slice());
    assert!(next.as_slice() < b"abc\x01".as_slice());
    assert!(next.as_slice() < b"abd".as_slice());

    let bounds = StringShardBounds::new(
        b"https://api.example.com/v2/a".to_vec(),
        Some(b"https://api.example.com/v2/z".to_vec()),
    )
    .unwrap();
    assert_eq!(
        bounds.derived_common_prefix(),
        b"https://api.example.com/v2/"
    );
    assert!(bounds.contains(b"https://api.example.com/v2/m"));
    assert!(!bounds.contains(b"https://api.example.com/v1/m"));
    assert!(bounds.overlaps_prefix(b"https://api.example.com/v2/m"));
    assert!(!bounds.overlaps_prefix(b"https://api.example.com/v3/"));
}

#[test]
fn bounded_shards_strip_long_common_prefixes_and_preserve_truncation_deletes() {
    let dir = tempdir().unwrap();
    let bounds = vec![StringShardBounds::new(
        b"https://api.service.internal/v2/tenants/00000000".to_vec(),
        Some(b"https://api.service.internal/v2/tenants/99999999z".to_vec()),
    )
    .unwrap()];
    let filter = StringShardedAerisFilter::open_bounded_shards(
        dir.path(),
        test_sharding_config(),
        TypedFilterConfig::default(),
        StringEncodingMode::Varchar,
        bounds,
    )
    .unwrap();

    let meta = filter.shard_prefix_metadata();
    assert_eq!(meta.len(), 1);
    assert_eq!(
        meta[0].prefix(),
        b"https://api.service.internal/v2/tenants/"
    );

    // Keys differ ONLY after the 40-byte common prefix!
    let k1 = b"https://api.service.internal/v2/tenants/00001000_alpha";
    let k2 = b"https://api.service.internal/v2/tenants/00001000_beta";
    let k_other = b"https://api.service.internal/v2/tenants/00005000";

    filter.insert(k1).unwrap();
    filter.insert(k2).unwrap();
    filter.insert(k_other).unwrap();
    assert_eq!(filter.total_raw_keys(), 3);

    // k1 and k2 collide on the 8-byte suffix "00001000".
    assert_eq!(filter.query_point(k1), TypedQueryOutcome::PossiblyPresent);
    assert_eq!(filter.query_point(k2), TypedQueryOutcome::PossiblyPresent);

    // Deleting k1 MUST NOT cause a false negative for colliding k2!
    assert!(filter.delete(k1).unwrap());
    assert_eq!(filter.total_raw_keys(), 2);
    assert_eq!(filter.query_point(k2), TypedQueryOutcome::PossiblyPresent);

    // Lossy adaptation on k1 MUST NOT suppress k2!
    let adapt_rep = filter.adapt_range(k1, k1).unwrap();
    assert_eq!(adapt_rep.codec_collisions_skipped, 1);
    assert_eq!(adapt_rep.intervals_adapted, 0);
    assert_eq!(filter.query_point(k2), TypedQueryOutcome::PossiblyPresent);

    // Deleting k2 removes the shared encoded u64 cleanly.
    assert!(filter.delete(k2).unwrap());
    assert_eq!(filter.total_raw_keys(), 1);
    assert_eq!(
        filter.query_point(k_other),
        TypedQueryOutcome::PossiblyPresent
    );

    // Prefix query LIKE 'https://api.service.internal/v2/tenants/00005000%' matches.
    assert_eq!(
        filter.query_prefix(b"https://api.service.internal/v2/tenants/00005000"),
        TypedQueryOutcome::PossiblyPresent
    );
    // Broad prefix spanning whole shard bypasses via MegaRange.
    assert_eq!(
        filter.query_prefix(b"https://api.service.internal/v2/tenants/"),
        TypedQueryOutcome::Bypass(BypassReason::MegaRange)
    );
    filter.verify_all_invariants().unwrap();
}

#[test]
fn split_and_merge_recompute_prefixes_with_zero_dropped_keys() {
    let dir = tempdir().unwrap();
    let filter = StringShardedAerisFilter::open_bounded_shards(
        dir.path(),
        test_sharding_config(),
        TypedFilterConfig::default(),
        StringEncodingMode::Varchar,
        vec![StringShardBounds::new(b"org/a/0000".to_vec(), Some(b"org/z/9999".to_vec())).unwrap()],
    )
    .unwrap();

    let mut inserted = Vec::new();
    for i in 0..20u32 {
        let key = format!("org/alpha/{i:06}").into_bytes();
        filter.insert(&key).unwrap();
        inserted.push(key);
    }
    for i in 0..20u32 {
        let key = format!("org/omega/{i:06}").into_bytes();
        filter.insert(&key).unwrap();
        inserted.push(key);
    }

    let initial_id = filter.shard_bounds()[0].0;
    let split_rep = filter.split_shard(initial_id).unwrap();
    assert_eq!(split_rep.old_prefix, b"org/");
    assert!(split_rep.left_prefix.len() >= split_rep.old_prefix.len());
    assert!(split_rep.right_prefix.len() >= split_rep.old_prefix.len());
    assert_eq!(split_rep.left_keys + split_rep.right_keys, inserted.len());
    assert_eq!(filter.shard_count(), 2);

    for key in &inserted {
        assert_eq!(
            filter.query_point(key),
            TypedQueryOutcome::PossiblyPresent,
            "zero false negatives after split"
        );
    }
    filter.verify_all_invariants().unwrap();

    let merge_rep = filter
        .merge_adjacent_shards(split_rep.left_shard_id, split_rep.right_shard_id)
        .unwrap();
    assert_eq!(merge_rep.merged_prefix, b"org/");
    assert_eq!(merge_rep.merged_keys, inserted.len());
    assert_eq!(filter.shard_count(), 1);

    for key in &inserted {
        assert_eq!(
            filter.query_point(key),
            TypedQueryOutcome::PossiblyPresent,
            "zero false negatives after merge"
        );
    }
    filter.verify_all_invariants().unwrap();
}

#[test]
fn concurrent_reads_writes_and_live_splits_preserve_zero_false_negatives() {
    let dir = tempdir().unwrap();
    let filter = Arc::new(
        StringShardedAerisFilter::open_with_boundaries(
            dir.path(),
            test_sharding_config(),
            TypedFilterConfig::default(),
            StringEncodingMode::Varchar,
            &[b"tenant_a/zzzz"],
        )
        .unwrap(),
    );

    let mut seed_keys = Vec::new();
    for i in 0..40u32 {
        let key = format!("tenant_a/item_{i:05}").into_bytes();
        filter.insert(&key).unwrap();
        seed_keys.push(key);
    }
    let seed_keys = Arc::new(seed_keys);

    let f_reader = Arc::clone(&filter);
    let seeds_reader = Arc::clone(&seed_keys);
    let reader = thread::spawn(move || {
        for _ in 0..200 {
            for key in seeds_reader.iter() {
                assert_eq!(
                    f_reader.query_point(key),
                    TypedQueryOutcome::PossiblyPresent
                );
            }
        }
    });

    let f_writer = Arc::clone(&filter);
    let writer = thread::spawn(move || {
        for i in 40..100u32 {
            let key = format!("tenant_a/item_{i:05}").into_bytes();
            f_writer.insert(&key).unwrap();
        }
    });

    // Perform live split while reader and writer threads are active.
    let shard0 = filter.shard_bounds()[0].0;
    let split_rep = filter.split_shard(shard0).unwrap();
    assert!(split_rep.right_prefix.starts_with(b"tenant_a/"));

    reader.join().unwrap();
    writer.join().unwrap();

    for i in 0..100u32 {
        let key = format!("tenant_a/item_{i:05}").into_bytes();
        assert_eq!(filter.query_point(&key), TypedQueryOutcome::PossiblyPresent);
    }
    filter.verify_all_invariants().unwrap();
}
