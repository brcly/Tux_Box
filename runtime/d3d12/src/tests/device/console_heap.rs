use super::*;

fn placed(offset: u64) -> Placed {
    Placed { offset, header: [0; 64] }
}

#[test]
fn places_start_after_the_empty_scene_and_step_by_256() {
    let mut places = Places::new(1 << 20);
    assert_eq!(places.take(64, 0), Some(512));
    assert_eq!(places.take(257, 0), Some(768));
    assert_eq!(places.take(256, 0), Some(1280));
    assert_eq!(places.take(1, 0), Some(1536));
    assert_eq!(places.next, 1792);
    assert_eq!(places.held(), 1280);
}

#[test]
fn what_does_not_fit_takes_no_place() {
    let mut places = Places::new(1024);
    assert_eq!(places.take(0, 0), None);
    assert_eq!(places.take(513, 0), None);
    assert_eq!(places, Places { next: 512, bytes: 1024, free: BTreeMap::new(), resting: VecDeque::new() });
    // The last bytes of the buffer can be used to the end.
    assert_eq!(places.take(512, 0), Some(512));
    assert_eq!(places.take(1, 0), None);
    assert_eq!(places.take(u64::MAX, 0), None);
    // A buffer that is not made has no place at all.
    assert_eq!(Places::new(0).take(1, 0), None);
}

#[test]
fn a_buffer_that_grows_keeps_every_place_and_goes_on_after_them() {
    let mut places = Places::new(1024);
    assert_eq!(places.take(256, 0), Some(512));
    assert_eq!(places.take(256, 0), Some(768));
    places.give(512, 256, 1);
    assert_eq!(places.take(512, 0), None);
    places.grow(2048);
    assert_eq!(places.bytes, 2048);
    // What was taken and what rests are where they were.
    assert_eq!(places.next, 1024);
    assert_eq!(places.resting, VecDeque::from([(1, 512, 256)]));
    assert_eq!(places.take(512, 0), Some(1024));
    assert_eq!(places.take(513, 0), None);
    // The place given up before the buffer grew is free after its rest.
    assert_eq!(places.take(256, 1 + REST), Some(512));
    // A buffer never gets smaller, and never reaches past 32 bits.
    places.grow(1024);
    assert_eq!(places.bytes, 2048);
    places.grow(8 << 30);
    assert_eq!(places.bytes, 4 << 30);
}

#[test]
fn the_buffer_doubles_until_what_is_asked_fits_and_stops_at_the_most() {
    const MIB: u64 = 1 << 20;
    // One doubling when that is enough, more when it is not.
    assert_eq!(grown(64 * MIB, 60 * MIB, 10 * MIB, 1024 * MIB), Some(128 * MIB));
    assert_eq!(grown(64 * MIB, 60 * MIB, 200 * MIB, 1024 * MIB), Some(512 * MIB));
    assert_eq!(grown(64 * MIB, 64 * MIB, 64 * MIB, 1024 * MIB), Some(128 * MIB));
    // The most it may be is taken when that still holds what is asked.
    assert_eq!(grown(64 * MIB, 60 * MIB, 10 * MIB, 100 * MIB), Some(100 * MIB));
    assert_eq!(grown(64 * MIB, 60 * MIB, 200 * MIB, 256 * MIB), None);
    assert_eq!(grown(64 * MIB, 60 * MIB, 40 * MIB + 1, 100 * MIB), None);
    // A buffer at its most does not grow, and no count overflows.
    assert_eq!(grown(100 * MIB, 90 * MIB, 20 * MIB, 100 * MIB), None);
    assert_eq!(grown(100 * MIB, 50 * MIB, 20 * MIB, 100 * MIB), None);
    assert_eq!(grown(64 * MIB, u64::MAX, 1, u64::MAX), None);
    assert_eq!(grown(1 << 63, 1 << 63, 1, u64::MAX), None);
    assert_eq!(grown(0, 0, 1, 1024), Some(512));
}

#[test]
fn a_walk_addresses_the_buffer_in_32_bits() {
    let mut places = Places::new(8 << 30);
    assert_eq!(places.bytes, 4 << 30);
    assert_eq!(places.take((4 << 30) - 512, 0), Some(512));
    assert_eq!(places.take(1, 0), None);
}

#[test]
fn the_empty_scene_lies_before_the_first_place() {
    assert!(
        u64::from(EMPTY_SCENE) + 64 <= FIRST
            && u64::from(EMPTY_SCENE).is_multiple_of(STEP)
            && FIRST.is_multiple_of(STEP)
    );
}

#[test]
fn a_place_given_up_rests_before_it_is_taken_again() {
    let mut places = Places::new(1 << 20);
    let first = places.take(1000, 7).unwrap();
    let second = places.take(1000, 7).unwrap();
    places.give(first, 1000, 7);
    // A list recorded before the place was given up may still be read by the
    // GPU: it is taken again when the GPU is `REST` presents past that one.
    for finished in 0..7 + REST {
        let other = places.take(1000, finished).unwrap();
        assert!(other != first && other != second, "present {finished}");
    }
    assert_eq!(places.take(1000, 7 + REST), Some(first));
}

#[test]
fn the_clock_is_past_a_present_when_the_gpu_has_run_what_it_waited_for() {
    // What a present waits for is here the value a fence reaches.
    let reached = core::cell::Cell::new(0u32);
    let done = |waits: &u32| *waits <= reached.get();
    let mut clock = Clock::new();
    assert_eq!((clock.presents, clock.finished(done)), (0, 0));
    for waits in [10, 20, 20, 30] {
        clock.present(waits, done);
    }
    // Four frames presented, none run: a place given up now is given up at 4.
    assert_eq!((clock.presents, clock.finished(done)), (4, 0));
    reached.set(10);
    assert_eq!(clock.finished(done), 1);
    reached.set(25);
    assert_eq!(clock.finished(done), 3);
    // A present with nothing to wait for is still behind the one before it.
    clock.present(0, done);
    assert_eq!((clock.presents, clock.finished(done)), (5, 3));
    reached.set(30);
    assert_eq!(clock.finished(done), 5);
    // A title that places nothing never asks: presents alone keep the clock short.
    for _ in 0..100 {
        clock.present(30, done);
    }
    assert_eq!((clock.presents, clock.finished, clock.waiting.len()), (105, 105, 0));
}

#[test]
fn a_place_given_up_waits_for_a_gpu_that_is_frames_behind() {
    let reached = core::cell::Cell::new(0u32);
    let done = |waits: &u32| *waits <= reached.get();
    let mut clock = Clock::new();
    let mut places = Places::new(1 << 20);
    let first = places.take(1000, clock.finished(done)).unwrap();
    for frame in 1..=3 {
        clock.present(frame, done);
    }
    places.give(first, 1000, clock.presents);
    // Twenty more presents with the GPU still on the second frame.
    reached.set(2);
    for frame in 4..=23 {
        clock.present(frame, done);
        assert_ne!(places.take(1000, clock.finished(done)), Some(first), "present {frame}");
    }
    // Given up at present 3: free when the GPU has run what present 3 + REST waited for.
    reached.set(6);
    assert_ne!(places.take(1000, clock.finished(done)), Some(first));
    reached.set(7);
    assert_eq!(places.take(1000, clock.finished(done)), Some(first));
}

#[test]
fn the_smallest_free_place_that_fits_is_taken() {
    let mut places = Places::new(1 << 20);
    let large = places.take(2048, 0).unwrap();
    let _between = places.take(256, 0).unwrap();
    let small = places.take(512, 0).unwrap();
    let last = places.take(256, 0).unwrap();
    places.give(large, 2048, 0);
    places.give(small, 512, 0);
    assert_eq!(places.take(300, REST), Some(small));
    // What is left of a larger place stays free.
    assert_eq!(places.take(1024, REST), Some(large));
    assert_eq!(places.take(1000, REST), Some(large + 1024));
    // With nothing free, a new place follows the last one.
    assert_eq!(places.take(1, REST), Some(last + 256));
}

#[test]
fn free_places_side_by_side_become_one() {
    let mut places = Places::new(1 << 20);
    let taken: Vec<u64> = (0..4).map(|_| places.take(256, 0).unwrap()).collect();
    // Given up out of order, the first three are one place.
    places.give(taken[1], 256, 0);
    places.give(taken[0], 256, 0);
    places.give(taken[2], 256, 0);
    assert_eq!(places.take(768, REST), Some(taken[0]));
    // The last place of all goes back to what was never used.
    places.give(taken[3], 256, REST);
    places.give(taken[0], 768, REST);
    assert_eq!(places.take(1, 2 * REST), Some(FIRST));
    assert_eq!((places.next, places.free.len(), places.held()), (FIRST + 256, 0, 256));
}

#[test]
fn a_buffer_written_again_every_frame_does_not_fill() {
    // A title builds its moving structures and its scenes again every frame.
    // With places never taken back, a buffer of 1,920 MiB was full after 45
    // frames of a run; here ten times the buffer is written. Miri interprets
    // every operation, so it is shown a fifth of the frames.
    let frames_written = if cfg!(miri) { 30 } else { 150u64 };
    let mut places = Places::new(64 << 20);
    let mut frames: VecDeque<Vec<(u64, u64)>> = VecDeque::new();
    let mut written = 0u64;
    for now in 0..frames_written {
        let mut frame: Vec<(u64, u64)> = Vec::new();
        for index in 0..25u64 {
            let bytes = 4_000 + (index * 7_919 + now * 104_729) % 360_000;
            let at = places
                .take(bytes, now)
                .unwrap_or_else(|| panic!("no place in frame {now} with {} bytes held", places.held()));
            let end = at + bytes;
            // Nothing taken or resting lies where the new place is.
            assert!(
                frames.iter().flatten().chain(&frame).all(|&(other, size)| end <= other || other + size <= at),
                "frame {now}"
            );
            assert!(places.resting.iter().all(|&(_, other, size)| end <= other || other + size <= at), "frame {now}");
            frame.push((at, bytes));
            written += bytes;
        }
        frames.push_back(frame);
        if frames.len() > 1 {
            for (at, bytes) in frames.pop_front().unwrap() {
                places.give(at, bytes, now);
            }
        }
    }
    assert!(written > frames_written / 15 * (64 << 20), "{written}");
    assert!(places.next <= 64 << 20);
}

#[test]
fn a_structure_built_again_at_its_address_gives_its_old_place_up() {
    let mut book = Book::new(1 << 20);
    let first = book.places.take(1000, 0).unwrap();
    book.name(&[0x1000], placed(first), 1000, 0);
    assert!(book.places.resting.is_empty());
    let second = book.places.take(1000, 1).unwrap();
    book.name(&[0x1000], placed(second), 1000, 1);
    assert_eq!(book.structures[&0x1000].offset, second);
    assert_eq!(book.places.resting, VecDeque::from([(1, first, 1024)]));
    assert_eq!(book.named.len(), 1);
    assert_eq!(book.places.take(1000, 1 + REST), Some(first));
}

#[test]
fn a_structure_named_at_two_addresses_keeps_its_place_until_both_are_gone() {
    let mut book = Book::new(1 << 20);
    let at = book.places.take(600, 0).unwrap();
    // The same address twice is one name.
    book.name(&[0x1000, 0x2000, 0x2000], placed(at), 600, 0);
    book.forget(0x1000, 3);
    // Forgetting what is not named changes nothing.
    book.forget(0x1000, 3);
    book.forget(0x3000, 3);
    assert!(book.places.resting.is_empty());
    book.forget(0x2000, 5);
    assert_eq!(book.places.resting, VecDeque::from([(5, at, 768)]));
    assert!(book.structures.is_empty() && book.named.is_empty());
}

#[test]
fn a_structure_no_address_names_gives_its_place_up_at_once() {
    let mut book = Book::new(1 << 20);
    let at = book.places.take(600, 2).unwrap();
    book.name(&[0], placed(at), 600, 2);
    assert_eq!(book.places.resting, VecDeque::from([(2, at, 768)]));
    assert!(book.structures.is_empty() && book.named.is_empty());
}

#[test]
fn a_scene_built_again_gives_its_old_place_up_and_so_does_a_block_of_offsets() {
    let mut book = Book::new(1 << 20);
    let first = book.places.take(640, 2).unwrap();
    book.scene(0x5000, first, 640, &[], 2);
    assert!(book.places.resting.is_empty());
    let second = book.places.take(700, 3).unwrap();
    book.scene(0x5000, second, 700, &[], 3);
    assert_eq!(book.scenes[&0x5000], Scene { at: second, bytes: 700, structures: vec![] });
    assert_eq!(book.places.resting, VecDeque::from([(3, first, 768)]));
    let (block, next) = (book.places.take(256, 3).unwrap(), book.places.take(256, 4).unwrap());
    book.block([1; SCENES], block, 3);
    book.block([2; SCENES], next, 4);
    assert_eq!(book.offsets, Some(([2; SCENES], next)));
    assert_eq!(book.places.resting.back(), Some(&(4, block, 256)));
    // A scene that could not be written again is no longer seen: the one
    // before it names structures that may be replaced.
    book.drop_scene(0x5000, 6);
    assert!(book.scenes.is_empty());
    assert_eq!(book.places.resting.back(), Some(&(6, second, 768)));
}

#[test]
fn a_structure_that_finds_no_place_is_no_longer_seen_at_its_addresses() {
    let mut book = Book::new(1 << 20);
    let (kept, old) = (book.places.take(600, 0).unwrap(), book.places.take(600, 0).unwrap());
    assert!(book.structure(&[0x1000], Some(placed(kept)), 600, 0));
    assert!(book.structure(&[0x2000, 0x3000], Some(placed(old)), 600, 0));
    // Built again with no place for it: what was there is not the title's structure.
    assert!(!book.structure(&[0x2000, 0, 0x3000], None, 600, 4));
    assert!(!book.structures.contains_key(&0x2000) && !book.structures.contains_key(&0x3000));
    assert_eq!(book.places.resting, VecDeque::from([(4, old, 768)]));
    assert_eq!(book.structures[&0x1000].offset, kept);
}

#[test]
fn a_scene_holds_the_places_of_the_structures_it_names() {
    let mut book = Book::new(1 << 20);
    let (one, two) = (book.places.take(600, 0).unwrap(), book.places.take(600, 0).unwrap());
    book.name(&[0x1000], placed(one), 600, 0);
    book.name(&[0x2000], placed(two), 600, 0);
    let first = book.places.take(640, 1).unwrap();
    // An instance record for each structure, and two for the second.
    book.scene(0x5000, first, 640, &[two, one, two], 1);
    assert_eq!(book.scenes[&0x5000].structures, [one, two]);

    // The title builds something else at both addresses: `placed` no longer
    // gives them, but the scene still leads a walk to them.
    book.forget(0x1000, 2);
    book.forget(0x2000, 2);
    assert!(book.structures.is_empty());
    assert!(book.places.resting.is_empty() && book.holds(&[one, two]));

    // Built again over the second alone, the scene lets the first go, and it
    // rests from then like the scene's own old place.
    let second = book.places.take(640, 3).unwrap();
    book.scene(0x5000, second, 640, &[two], 3);
    assert_eq!(book.places.resting, VecDeque::from([(3, first, 768), (3, one, 768)]));
    assert!(book.holds(&[two]) && !book.holds(&[two, one]));

    // A scene no longer seen holds nothing.
    book.drop_scene(0x5000, 5);
    assert_eq!(book.places.resting.iter().skip(2).collect::<Vec<_>>(), [&(5, second, 768), &(5, two, 768)]);
    assert!(book.scenes.is_empty() && book.named.is_empty());
}

#[test]
fn a_structure_two_scenes_name_keeps_its_place_until_both_let_go() {
    let mut book = Book::new(1 << 20);
    let shared = book.places.take(600, 0).unwrap();
    book.name(&[0x1000], placed(shared), 600, 0);
    let (near, far) = (book.places.take(640, 0).unwrap(), book.places.take(640, 0).unwrap());
    book.scene(0x5000, near, 640, &[shared], 0);
    book.scene(0x6000, far, 640, &[shared], 0);
    book.forget(0x1000, 1);
    book.drop_scene(0x5000, 2);
    assert_eq!(book.places.resting, VecDeque::from([(2, near, 768)]));
    book.drop_scene(0x6000, 3);
    assert_eq!(book.places.resting, VecDeque::from([(2, near, 768), (3, far, 768), (3, shared, 768)]));
}

#[test]
fn a_structure_is_found_by_each_address_it_is_named_at() {
    let heap = ConsoleHeap::default();
    assert!(heap.placed(0x1000).is_none());
    heap.name(&[0x1000, 0, 0x2000], Placed { offset: 0x300, header: [7; 64] });
    assert_eq!(heap.placed(0x1000).map(|placed| placed.offset), Some(0x300));
    assert_eq!(heap.placed(0x2000).map(|placed| placed.header), Some([7; 64]));
    // Address zero names nothing.
    assert!(heap.placed(0).is_none());
    assert_eq!(heap.totals(), (2, 0, 0));
    assert_eq!(heap.scene_at(0x1000), None);
    heap.forget(0x1000);
    assert!(heap.placed(0x1000).is_none() && heap.placed(0x2000).is_some());
}

/// Names a structure of 600 bytes at `address`, sure to cover `extent` bytes there.
fn built(book: &mut Book, address: u64, extent: u64) {
    let at = book.places.take(600, 0).unwrap();
    book.claim(&[address], extent, 0);
    book.name(&[address], placed(at), 600, 0);
}

#[test]
fn a_structure_built_inside_another_gives_the_other_up() {
    let mut book = Book::new(1 << 20);
    built(&mut book, 0x1000, 0x800);
    built(&mut book, 0x1400, 0x100);
    assert!(!book.structures.contains_key(&0x1000));
    assert!(book.structures.contains_key(&0x1400));
    assert_eq!((book.overlapped, book.named.len(), book.extents.len()), (1, 1, 1));
}

#[test]
fn a_structure_that_reaches_a_later_address_gives_that_one_up() {
    let mut book = Book::new(1 << 20);
    built(&mut book, 0x1400, 0x100);
    built(&mut book, 0x17ff, 0x100);
    built(&mut book, 0x1000, 0x800);
    assert!(book.structures.contains_key(&0x1000));
    assert!(!book.structures.contains_key(&0x1400) && !book.structures.contains_key(&0x17ff));
    assert_eq!((book.overlapped, book.named.len()), (2, 1));
}

#[test]
fn structures_side_by_side_are_both_kept() {
    let mut book = Book::new(1 << 20);
    built(&mut book, 0x1000, 0x400);
    built(&mut book, 0x1400, 0x400);
    built(&mut book, 0xc00, 0x400);
    assert_eq!((book.overlapped, book.structures.len(), book.extents.len()), (0, 3, 3));
}

#[test]
fn a_structure_keeps_the_other_address_it_is_named_at_and_claims_nothing_without_an_extent() {
    let mut book = Book::new(1 << 20);
    let at = book.places.take(600, 0).unwrap();
    book.claim(&[0x1000, 0x1200], 0x400, 0);
    book.name(&[0x1000, 0x1200], placed(at), 600, 0);
    assert_eq!((book.overlapped, book.structures.len()), (0, 2));
    // No extent: nothing is given up, even an address one byte further.
    let other = book.places.take(600, 0).unwrap();
    book.claim(&[0xfff], 0, 0);
    book.name(&[0xfff], placed(other), 600, 0);
    assert_eq!((book.overlapped, book.structures.len()), (0, 3));
}

#[test]
fn a_structure_forgotten_no_longer_claims_its_bytes() {
    let mut book = Book::new(1 << 20);
    built(&mut book, 0x1000, 0x800);
    book.forget(0x1000, 0);
    built(&mut book, 0x1400, 0x100);
    assert_eq!((book.overlapped, book.structures.len(), book.extents.len()), (0, 1, 1));
}

#[test]
fn a_structure_that_finds_no_place_still_gives_up_what_the_title_built_over() {
    let mut book = Book::new(1 << 20);
    built(&mut book, 0x1400, 0x100);
    assert!(!book.built_over(&[0x1000], None, 600, 0x800, 0));
    assert!(!book.structures.contains_key(&0x1400) && !book.structures.contains_key(&0x1000));
    assert_eq!((book.overlapped, book.named.len(), book.extents.len()), (1, 0, 0));
}

fn pending(generation: u64) -> Reread {
    Reread { generation, due: 0, digest: 0, geometry: Vec::new() }
}

#[test]
fn a_reading_pending_at_an_address_a_later_structure_covers_is_dropped() {
    let mut book = Book::new(1 << 20);
    // Its first reading failed, so it placed nothing and holds no bytes.
    let generation = book.begun(0x1400);
    book.read_again(0x1400, pending(generation));
    built(&mut book, 0x1000, 0x800);
    assert!(book.take_due(u64::MAX).is_empty());
    assert!(!book.current(0x1400, generation));
}

#[test]
fn a_reading_taken_before_the_title_builds_there_again_is_no_longer_current() {
    let mut book = Book::new(1 << 20);
    let generation = book.begun(0x1000);
    book.read_again(0x1000, pending(generation));
    assert_eq!(book.take_due(u64::MAX).len(), 1);
    assert!(book.current(0x1000, generation));
    let again = book.begun(0x1000);
    assert!(!book.current(0x1000, generation) && book.current(0x1000, again));
}

#[test]
fn a_reading_waits_in_its_own_buffer_only_and_only_for_the_last_build_at_its_address() {
    let (mut one, mut other) = (Book::new(1 << 20), Book::new(1 << 20));
    let generation = one.begun(0x1000);
    one.read_again(0x1000, pending(generation));
    assert!(other.take_due(u64::MAX).is_empty());
    let earlier = one.begun(0x2000);
    one.begun(0x2000);
    one.read_again(0x2000, pending(earlier));
    assert_eq!(one.take_due(u64::MAX).iter().map(|(at, _)| *at).collect::<Vec<_>>(), [0x1000]);
}
