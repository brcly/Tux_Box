use super::super::reservations::Aperture;
use super::super::{PAGE, Pool};
use super::{Guards, guard, lift, touched};

#[test]
fn every_cpu_view_of_a_stale_page_is_guarded_until_one_is_touched() {
    // A GPU-only address and two CPU views show the same physical page; a
    // second token is only held.
    let (gpu, cpu) = (16 * PAGE, 64 * PAGE);
    let mut pool = Pool::default();
    let aperture =
        |end, cpu_access| Aperture { end, is_cpu: false, clustered: false, read_only: false, cpu_access, gpu_id: 0 };
    pool.aperture_kinds.insert(gpu, aperture(gpu + 8 * PAGE, false));
    pool.aperture_kinds.insert(cpu, aperture(cpu + 8 * PAGE, true));
    pool.set_mapping(gpu, 1);
    pool.set_mapping(cpu + 2 * PAGE, 1);
    pool.set_mapping(200 * PAGE, 1);
    pool.set_mapping(gpu + PAGE, 2);
    pool.set_mapping(cpu + 5 * PAGE, 2);
    pool.view_holds.insert(cpu + 5 * PAGE, 1);
    let mut guards = Guards::default();
    let mut protected = Vec::new();
    guard(&pool, &mut guards, gpu + 64, gpu + 2 * PAGE, |view| {
        protected.push(view);
        Some(4)
    });
    protected.sort_unstable();
    assert_eq!(protected, [cpu + 2 * PAGE, 200 * PAGE], "the GPU-only and the held views stay open");
    assert_eq!(touched(&guards, gpu), None);
    assert_eq!(touched(&guards, 200 * PAGE + 12), Some(1));
    let mut restored = Vec::new();
    lift(&mut guards, 1, |view, old| restored.push((view, old)));
    restored.sort_unstable();
    assert_eq!(restored, [(cpu + 2 * PAGE, 4), (200 * PAGE, 4)]);
    assert_eq!(touched(&guards, cpu + 2 * PAGE), None);
}
