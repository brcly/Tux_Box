use super::*;
use std::sync::Arc;

#[test]
#[cfg_attr(miri, ignore = "calls BCryptHash, which Miri cannot emulate")]
fn heavy_stage_lock_dedups_by_largest_stage_above_threshold() {
    let small = vec![vec![1u8; HEAVY_STAGE_BYTES - 1], vec![2u8; 4096]];
    assert!(largest_heavy_stage_lock(&small).is_none());

    let giant_ps = vec![3u8; HEAVY_STAGE_BYTES + 1024];
    let medium_cs = vec![4u8; HEAVY_STAGE_BYTES + 64];
    let variant_a = vec![vec![5u8; 2048], giant_ps.clone()];
    let variant_b = vec![medium_cs.clone(), giant_ps];
    let lock_a = largest_heavy_stage_lock(&variant_a).expect("heavy stage lock");
    let lock_b = largest_heavy_stage_lock(&variant_b).expect("heavy stage lock");
    assert!(Arc::ptr_eq(&lock_a, &lock_b));

    let variant_c = vec![medium_cs];
    let lock_c = largest_heavy_stage_lock(&variant_c).expect("distinct heavy stage lock");
    assert!(!Arc::ptr_eq(&lock_a, &lock_c));
}

#[test]
fn heavy_stage_locks_prune_released_entries_at_capacity() {
    let locks = HeavyStageLocks::new(2);
    let _k1 = locks.lock_for_digest("a".into());
    {
        let _temp = locks.lock_for_digest("b".into());
    }
    assert_eq!(locks.map.lock().unwrap().len(), 2);

    // Third insert sees map.len() >= 2, prunes dropped "b", and keeps live "a" + "c".
    let _k3 = locks.lock_for_digest("c".into());
    let map = locks.map.lock().unwrap();
    assert!(map.contains_key("a"));
    assert!(!map.contains_key("b"));
    assert!(map.contains_key("c"));
}
