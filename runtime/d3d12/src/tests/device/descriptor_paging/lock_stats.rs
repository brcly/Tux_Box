use super::*;

#[test]
fn short_descriptor_waits_retry_and_long_waits_block() {
    let mut attempts = 0;
    let value = descriptor_lock(
        || {
            attempts += 1;
            if attempts == 3 { Ok(7) } else { Err(std::sync::TryLockError::WouldBlock) }
        },
        || panic!("short wait blocked"),
    );
    assert_eq!(value, 7);
    let mut attempts = 0;
    let value = descriptor_lock(
        || {
            attempts += 1;
            assert!(attempts < 10, "the thread kept spinning");
            Err(std::sync::TryLockError::WouldBlock)
        },
        || Ok(9),
    );
    assert_eq!(value, 9);
    assert!(attempts > 1);
}

#[test]
fn poisoned_descriptor_lock_keeps_the_acquired_guard() {
    let value = descriptor_lock(
        || Err(std::sync::TryLockError::Poisoned(std::sync::PoisonError::new(17))),
        || panic!("the lock was already acquired"),
    );
    assert_eq!(value, 17);
}

#[test]
fn table_timing_and_counts_follow_the_trace_switch() {
    let enabled = std::env::var_os("TUXBOX_LOCK_STATS").is_some_and(|v| v == "1");
    let counter = AtomicU64::new(0);
    lock_stats::count(&counter, 4);
    assert_eq!(counter.load(Ordering::Relaxed), if enabled { 4 } else { 0 });
    assert_eq!(lock_stats::stamp().is_some(), enabled);
}

#[test]
fn disabled_table_stats_leave_the_shared_counters_alone() {
    if std::env::var_os("TUXBOX_LOCK_STATS").is_some_and(|v| v == "1") {
        return;
    }
    let arena = test_arena(64, 32);
    let mut leases = DescriptorLeases::default();
    let first = arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut leases).unwrap();
    let second = arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut leases).unwrap();
    assert_eq!(first.ptr, second.ptr);
    assert_eq!(lock_stats::SLOW_FRESH.load(Ordering::Relaxed), 0);
    assert_eq!(lock_stats::LENGTH.load(Ordering::Relaxed), 0);
    assert_eq!(lock_stats::ALLOC_NS.load(Ordering::Relaxed), 0);
}
