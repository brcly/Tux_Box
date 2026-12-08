use super::super::{PAGE, Pool};
use super::{Aperture, has_cpu_view, verified};
use std::sync::Mutex;

fn pool_with(base: usize, end: usize, gpu_id: u64) -> Mutex<Pool> {
    let mut pool = Pool::default();
    pool.aperture_kinds
        .insert(base, Aperture { end, is_cpu: false, clustered: false, read_only: false, cpu_access: false, gpu_id });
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

#[test]
fn memory_is_cpu_visible_when_any_address_showing_it_is_mappable() {
    // ProjectScarlett's render targets sit on physical pages it can also map
    // elsewhere. A texture whose GPU writes stay on the GPU must still reach
    // memory the CPU can see before the CPU reads it.
    let (gpu, cpu) = (16 * PAGE, 64 * PAGE);
    let mut pool = Pool::default();
    let aperture =
        |end, cpu_access| Aperture { end, is_cpu: false, clustered: false, read_only: false, cpu_access, gpu_id: 0 };
    pool.aperture_kinds.insert(gpu, aperture(gpu + 8 * PAGE, false));
    pool.aperture_kinds.insert(cpu, aperture(cpu + 8 * PAGE, true));
    pool.set_mapping(gpu, 1);
    pool.set_mapping(gpu + PAGE, 2);
    pool.set_mapping(cpu + 3 * PAGE, 2);
    assert!(!has_cpu_view(&pool, gpu, gpu + PAGE), "shown only in GPU-only space");
    assert!(has_cpu_view(&pool, gpu + 64, gpu + 2 * PAGE), "the second page is also mapped for the CPU");
    assert!(!has_cpu_view(&pool, gpu + 4 * PAGE, gpu + 6 * PAGE), "nothing mapped");
    // An address outside every reservation is the CPU's.
    pool.set_mapping(200 * PAGE, 1);
    assert!(has_cpu_view(&pool, gpu, gpu + PAGE));
}
