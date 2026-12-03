use super::*;
use std::{collections::BTreeMap, sync::Mutex};

fn pool(registry: &Buffers, address: u64) -> Arc<Buffer> {
    let pool = Arc::new(Buffer {
        native: None,
        start: address,
        bytes: 0x1000,
        kind: Kind::Structure,
        targets: Mutex::new(BTreeMap::new()),
        sizes: Mutex::new(BTreeMap::new()),
        extents: Mutex::new(BTreeMap::new()),
        mappings: registry.mappings.clone(),
    });
    lock(&registry.index).entry((Kind::Structure, address)).or_default().push(pool.clone());
    pool
}

#[test]
fn logical_identity_requires_both_pool_and_suballocation() {
    let registry = Buffers::default();
    let pool = pool(&registry, 0x1000);
    let a = SceneView { owner: Arc::downgrade(&pool), address: 0x1000 };
    let b = SceneView { owner: Arc::downgrade(&pool), address: 0x1100 };
    assert!(a == a.clone());
    assert!(a != b, "another descriptor cannot silently change the scene");
}

#[test]
fn submission_uses_only_the_queue_published_address() {
    let registry = Buffers::default();
    let pool = pool(&registry, 0x1000);
    let scene = SceneView { owner: Arc::downgrade(&pool), address: 0x1000 };
    lock(&registry.mappings).addresses.insert(0x1000, 0x8000);
    assert_eq!(scene.submission_address(&registry).unwrap(), 0x8000);
    lock(&registry.mappings).addresses.insert(0x1000, 0xa000);
    assert_eq!(scene.submission_address(&registry).unwrap(), 0xa000);
    lock(&registry.mappings).addresses.remove(&0x1000);
    assert_eq!(scene.submission_address(&registry).unwrap(), 0x1000);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_retained_old_pool_does_not_resurrect_a_recycled_address() {
    let registry = Buffers::default();
    let old = pool(&registry, 0x1000);
    let scene = SceneView { owner: Arc::downgrade(&old), address: 0x1000 };
    lock(&registry.index).clear();
    let current = pool(&registry, 0x1000);
    lock(&registry.mappings).addresses.insert(0x1000, 0x8000);
    let replacement = SceneView { owner: Arc::downgrade(&current), address: 0x1000 };
    assert!(scene != replacement);
    assert!(scene.submission_address(&registry).is_err());
    assert_eq!(replacement.submission_address(&registry).unwrap(), 0x8000);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn ambiguous_pools_still_refuse_even_if_the_published_va_matches() {
    let registry = Buffers::default();
    let first = pool(&registry, 0x1000);
    let _overlap = pool(&registry, 0x1000);
    let scene = SceneView { owner: Arc::downgrade(&first), address: 0x1000 };
    lock(&registry.mappings).addresses.insert(0x1000, 0x8000);
    assert!(scene.submission_address(&registry).is_err());
}
