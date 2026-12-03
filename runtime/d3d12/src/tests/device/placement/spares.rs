use super::*;

const MIB: u64 = 1 << 20;

#[test]
fn a_returned_spare_serves_the_next_publication_of_its_size() {
    let spares = Spares::default();
    let now = Instant::now();
    assert!(spares.take(225 * MIB, now).is_none());
    spares.put("large", rounded(225 * MIB).unwrap(), now);
    let (item, size) = spares.take(200 * MIB, now).unwrap();
    assert_eq!((item, size), ("large", 256 * MIB));
    assert!(spares.take(200 * MIB, now).is_none(), "a spare serves one publication at a time");
}

#[test]
fn the_smallest_fitting_spare_is_taken_and_a_small_publication_leaves_a_large_one() {
    let spares = Spares::default();
    let now = Instant::now();
    for size in [128 * MIB, MIB, 2 * MIB] {
        spares.put(size, size, now);
    }
    assert_eq!(spares.take(MIB + 1, now).map(|(item, _)| item), Some(2 * MIB));
    assert_eq!(spares.take(MIB / 2, now).map(|(item, _)| item), Some(MIB));
    assert!(spares.take(MIB / 2, now).is_none());
    assert_eq!(spares.sizes(), [128 * MIB]);
}

#[test]
fn unused_spares_are_released_and_the_budget_is_kept() {
    let spares = Spares::default();
    let start = Instant::now();
    spares.put(0, 64 * MIB, start);
    spares.put(1, 4 * MIB, start + RETAIN / 2);
    assert!(spares.take(64 * MIB, start + RETAIN).is_none(), "the older spare expired");
    assert_eq!(spares.sizes(), [4 * MIB]);
    let later = start + RETAIN;
    spares.put(2, RETAIN_BYTES - 2 * MIB, later);
    assert_eq!(spares.sizes(), [RETAIN_BYTES - 2 * MIB], "the oldest spare is released over the budget");
    spares.put(3, 2 * MIB, later);
    assert_eq!(spares.sizes(), [2 * MIB, RETAIN_BYTES - 2 * MIB]);
    spares.put(4, MIB, later);
    assert_eq!(spares.sizes(), [MIB, 2 * MIB]);
}

#[test]
fn sizes_are_rounded_to_an_eighth_of_their_power_of_two() {
    assert_eq!(rounded(1), Some(64 << 10));
    assert_eq!(rounded(512 << 10), Some(512 << 10));
    assert_eq!(rounded(513 << 10), Some(640 << 10));
    assert_eq!(rounded(925 * MIB), Some(1024 * MIB));
    assert_eq!(rounded(u64::MAX), None);
}

#[test]
fn a_buffer_in_use_is_shared_and_idle_ones_are_released() {
    let live = Live::default();
    let start = Instant::now();
    assert!(live.share(128 * MIB, start).is_none());
    let first = Arc::new("large");
    live.add(&first, 128 * MIB, start);
    let (second, size) = live.share(125 * MIB, start).unwrap();
    assert!(Arc::ptr_eq(&first, &second) && size == 128 * MIB);
    assert!(live.share(MIB, start).is_none(), "a small publication does not hold on to a large buffer");
    live.done(first, start);
    assert_eq!(live.sizes(), [128 * MIB]);
    // Still used by the second publication, however old.
    assert!(live.share(MIB, start + RETAIN * 2).is_none());
    assert_eq!(live.sizes(), [128 * MIB]);
    live.done(second, start + RETAIN * 2);
    assert_eq!(live.sizes(), [128 * MIB]);
    assert!(live.share(MIB, start + RETAIN * 3).is_none());
    assert!(live.sizes().is_empty(), "an idle buffer expires");
    for (name, size) in [("a", RETAIN_BYTES), ("b", RETAIN_BYTES / 2)] {
        let buffer = Arc::new(name);
        live.add(&buffer, size, start);
        live.done(buffer, start);
    }
    assert!(live.sizes().iter().sum::<u64>() <= RETAIN_BYTES, "idle buffers stay within the budget");
}
