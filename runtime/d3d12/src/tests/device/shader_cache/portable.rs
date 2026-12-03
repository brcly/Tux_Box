use super::*;
use std::sync::Arc;

#[test]
#[cfg_attr(miri, ignore = "calls BCryptHash, which Miri cannot emulate")]
fn sha256_matches_known_vectors() {
    assert_eq!(sha256(b"").as_deref(), Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    assert_eq!(sha256(b"abc").as_deref(), Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
}

#[test]
fn portable_cache_reuses_arc_isolates_groups_and_evicts_fifo() {
    let mut cache = PortableCache::with_limits(2, 64, 32);

    let a = Arc::new(Vec::with_capacity(16));
    let stored_a = cache.insert("by_source", Stage::Pixel, "k1", Arc::clone(&a));
    assert!(Arc::ptr_eq(&stored_a, &a));
    assert!(cache.get("by_source", Stage::Pixel, "k1").is_some_and(|hit| Arc::ptr_eq(&hit, &a)));
    // Groups and stages stay distinct for the same key digest.
    assert!(cache.get("by_source", Stage::Compute, "k1").is_none());
    assert!(cache.get("by_vs_ps", Stage::Pixel, "k1").is_none());

    let b = Arc::new(Vec::with_capacity(24));
    cache.insert("by_source", Stage::Compute, "k2", Arc::clone(&b));
    assert_eq!(cache.total_bytes, 40);

    // Admitting a third shader past the 2-entry / 64-byte cap evicts the oldest entry (k1).
    let c = Arc::new(Vec::with_capacity(32));
    cache.insert("by_source", Stage::Compute, "k3", Arc::clone(&c));
    assert!(cache.get("by_source", Stage::Pixel, "k1").is_none());
    assert!(cache.get("by_source", Stage::Compute, "k2").is_some_and(|hit| Arc::ptr_eq(&hit, &b)));
    assert!(cache.get("by_source", Stage::Compute, "k3").is_some_and(|hit| Arc::ptr_eq(&hit, &c)));
    assert_eq!(cache.total_bytes, 56);

    // Oversized translations pass through without evicting warm entries.
    let huge = Arc::new(Vec::with_capacity(48));
    let returned = cache.insert("by_source", Stage::Pixel, "huge", Arc::clone(&huge));
    assert!(Arc::ptr_eq(&returned, &huge));
    assert!(cache.get("by_source", Stage::Pixel, "huge").is_none());
    assert!(cache.get("by_source", Stage::Compute, "k2").is_some());
    assert!(cache.get("by_source", Stage::Compute, "k3").is_some());
}
