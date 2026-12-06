use super::super::{PAGE, Pool};
use super::{Aperture, verified};
use std::sync::Mutex;

fn pool_with(base: usize, end: usize, gpu_id: u64) -> Mutex<Pool> {
    let mut pool = Pool::default();
    pool.aperture_kinds.insert(base, Aperture { end, is_cpu: false, clustered: false, read_only: false, gpu_id });
    Mutex::new(pool)
}

#[test]
fn the_system_is_asked_without_the_pool_lock() {
    let (base, end) = (16 * PAGE, 32 * PAGE);
    let pool = pool_with(base, end, 7);
    let id = verified(&pool, base + PAGE, base + 2 * PAGE, |last, at, until| {
        assert!(pool.try_lock().is_ok(), "the pool lock is held across the system query");
        assert_eq!((last, at, until), (end - PAGE, base, end));
        true
    });
    assert_eq!(id, 7);
}

#[test]
fn a_released_reservation_keeps_no_id() {
    let (base, end) = (16 * PAGE, 32 * PAGE);
    let pool = pool_with(base, end, 7);
    assert_eq!(verified(&pool, base, base + PAGE, |_, _, _| false), 0);
    // Even an identical reservation at the old address cannot revive it.
    assert_eq!(verified(&pool, base, base + PAGE, |_, _, _| true), 0);
}

#[test]
fn a_record_replaced_during_the_query_is_looked_up_again() {
    let (base, end) = (16 * PAGE, 32 * PAGE);
    let pool = pool_with(base, end, 7);
    let asked = std::cell::Cell::new(0);
    let id = verified(&pool, base, base + PAGE, |_, _, _| {
        asked.set(asked.get() + 1);
        if asked.get() == 1 {
            // Another reservation took the address while the system was asked.
            let mut pool = pool.lock().unwrap();
            pool.aperture_kinds.get_mut(&base).unwrap().gpu_id = 9;
        }
        true
    });
    assert_eq!((id, asked.get()), (9, 2));
}

#[test]
fn a_range_past_the_reservation_has_no_id() {
    let (base, end) = (16 * PAGE, 32 * PAGE);
    let pool = pool_with(base, end, 7);
    assert_eq!(verified(&pool, end - PAGE, end + PAGE, |_, _, _| panic!("no query is needed")), 0);
}
