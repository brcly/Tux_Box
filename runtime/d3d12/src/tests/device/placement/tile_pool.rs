use super::{FreeTiles, HEAP_TILES, Usage, draining, pick};

#[test]
fn a_request_takes_one_run_where_one_fits() {
    let mut free = FreeTiles::new(512);
    assert_eq!(free.take(31), Some(vec![(0, 31)]));
    assert_eq!(free.take(1), Some(vec![(31, 1)]));
    assert_eq!(free.free(), 480);
}

#[test]
fn freed_tiles_merge_and_any_free_tile_serves_a_request() {
    let mut free = FreeTiles::new(64);
    let a = free.take(16).unwrap();
    let b = free.take(16).unwrap();
    let c = free.take(16).unwrap();
    let d = free.take(16).unwrap();
    assert_eq!(free.free(), 0);
    assert_eq!(free.take(1), None);
    // Every other block comes back: 32 free tiles in two runs of 16.
    free.give(&a);
    free.give(&c);
    assert_eq!(free.free(), 32);
    // A request larger than any one run still gets the tiles, from both runs.
    assert_eq!(free.take(20), Some(vec![(0, 16), (32, 4)]));
    free.give(&[(0, 16), (32, 4)]);
    free.give(&b);
    free.give(&d);
    assert!(free.all_free());
    // All runs merged back into one.
    assert_eq!(free, FreeTiles::new(64));
}

#[test]
fn the_smallest_run_that_fits_is_used_first() {
    let mut free = FreeTiles::new(100);
    let first = free.take(10).unwrap();
    let _keep = free.take(1).unwrap();
    free.give(&first);
    // Free runs are now 10 tiles at 0 and 89 at 11; a 4-tile request takes the
    // small one and leaves the large run whole.
    assert_eq!(free.take(4), Some(vec![(0, 4)]));
    assert_eq!(free.take(89), Some(vec![(11, 89)]));
}

#[test]
fn zero_tiles_and_more_than_free_are_refused() {
    let mut free = FreeTiles::new(8);
    assert_eq!(free.take(0), None);
    assert_eq!(free.take(9), None);
    assert_eq!(free.free(), 8);
}

#[test]
fn usage_counts_heaps_their_tiles_and_the_free_ones() {
    let mut first = FreeTiles::new(HEAP_TILES);
    let second = FreeTiles::new(HEAP_TILES);
    first.take(10).unwrap();
    let usage = Usage::of([&first, &second]);
    assert_eq!(usage, Usage { heaps: 2, tiles: 2 * u64::from(HEAP_TILES), free: 2 * u64::from(HEAP_TILES) - 10 });
    assert_eq!(usage.text(), "2 heaps 64 MiB, 63 MiB free");
}

/// Run 400 left 753 MiB of used card tiles over 93 heaps with 2.2 GB free:
/// the heaps past the fullest that hold every used tile, and one spare, drain.
#[test]
fn the_emptiest_heaps_past_the_used_tiles_and_a_spare_drain() {
    // 1,047 used tiles fill three heaps; a fourth is the spare.
    assert_eq!(draining(&[500, 10, 0, 20, 512, 5]), [false, false, true, false, false, true]);
    assert_eq!(draining(&[100, 50]), [false, false]);
    assert_eq!(draining(&[]), Vec::<bool>::new());
    assert_eq!(draining(&[0, 0, 0]), [false, true, true]);
}

/// New tiles come from the fullest heap that is not draining, and from a
/// draining one only when no other has room.
#[test]
fn tiles_come_from_a_draining_heap_only_when_no_other_has_room() {
    // (draining, free tiles)
    let heaps = [(true, 500), (false, 300), (false, 10), (true, 2)];
    assert_eq!(pick(heaps.into_iter(), 4), Some(2));
    assert_eq!(pick(heaps.into_iter(), 20), Some(1));
    assert_eq!(pick(heaps.into_iter(), 400), Some(0));
    assert_eq!(pick(heaps.into_iter(), 501), None);
}
