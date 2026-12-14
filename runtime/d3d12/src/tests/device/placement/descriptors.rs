use super::{DescriptorMap, Narrow, PlacedView, coalesce, outside};
use std::sync::Arc;
use std::time::Instant;

const STRIDE: usize = 32;
const BASE: usize = 0x10_0000;

fn slot(index: usize) -> usize {
    BASE + index * STRIDE
}

fn heap(count: usize) -> std::ops::Range<usize> {
    BASE..slot(count)
}

/// Narrowing that may keep any texture, then keeps what `keep` says.
fn keeping(keep: &dyn Fn(&u32) -> bool) -> Narrow<'_, u32> {
    Narrow { maybe: &|_| true, keep, index: None }
}

fn gather(
    map: &DescriptorMap<PlacedView<u32>>,
    sampled: &[std::ops::Range<usize>],
    read: &[std::ops::Range<usize>],
) -> (Vec<u32>, Vec<u32>) {
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    map.gather(sampled, read, &[], None, &mut reads, &mut writes);
    let values = |list: Vec<Arc<u32>>| {
        let mut values: Vec<u32> = list.iter().map(|t| **t).collect();
        values.sort_unstable();
        values
    };
    (values(reads), values(writes))
}

#[test]
fn ranges_join_when_they_overlap_or_touch() {
    assert_eq!(coalesce(&[8..12, 0..4, 4..6, 10..16, 20..20, 30..31]), [0..6, 8..16, 30..31]);
    assert_eq!(outside(&[0..10, 20..30], &[2..4, 8..22, 29..40]), [0..2, 4..8, 22..29]);
}

#[test]
#[cfg_attr(miri, ignore = "takes too long under Miri")]
fn a_heap_named_by_every_list_is_walked_once() {
    const COUNT: usize = 33_000;
    let map = DescriptorMap::<PlacedView<u32>>::default();
    let textures: Vec<_> = (0..COUNT as u32).map(Arc::new).collect();
    for (index, texture) in textures.iter().enumerate() {
        map.set(slot(index), Some(texture), index % 100 == 0);
    }
    for (lists, read) in [(1, 0), (25, 0), (25, 25)] {
        let sampled = vec![heap(COUNT); lists];
        let read = vec![heap(COUNT); read];
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        let begin = Instant::now();
        map.gather(&sampled, &read, &[], None, &mut reads, &mut writes);
        let walk = begin.elapsed();
        assert_eq!(reads.len() + writes.len(), COUNT, "each descriptor is gathered once");
        assert_eq!(writes.len(), COUNT / 100);
        // What submit does next with the batch's textures.
        let begin = Instant::now();
        reads.extend(writes);
        reads.sort_unstable_by_key(Arc::as_ptr);
        reads.dedup_by(|a, b| Arc::ptr_eq(a, b));
        let unique = begin.elapsed();
        println!(
            "gather of {COUNT} views, {} sampled and {} read ranges: walk {walk:?}, unique {unique:?}",
            sampled.len(),
            read.len()
        );
    }
}

#[test]
fn written_copied_and_overwritten_descriptors_follow_the_heap() {
    let map = DescriptorMap::<PlacedView<u32>>::default();
    let [a, b, c] = [1, 2, 3].map(Arc::new);
    let all = [heap(16)];
    assert_eq!(gather(&map, &all, &[]), (vec![], vec![]));
    map.set(slot(3), Some(&a), false);
    map.set(slot(5), Some(&b), true);
    assert_eq!(gather(&map, &all, &[]), (vec![1], vec![2]));
    // A writable view is only a read where the batch cannot write.
    assert_eq!(gather(&map, &[], &all), (vec![1, 2], vec![]));
    assert_eq!(gather(&map, &[slot(0)..slot(4)], &all), (vec![1, 2], vec![]));
    assert_eq!(gather(&map, &[slot(4)..slot(6)], &all), (vec![1], vec![2]));
    // Copied in.
    map.copy(STRIDE, std::iter::once((slot(8), 1)), std::iter::once((slot(3), 1)));
    map.set(slot(9), Some(&c), false);
    assert_eq!(gather(&map, &[slot(8)..slot(10)], &[]), (vec![1, 3], vec![]));
    // Overwritten and removed.
    map.set(slot(3), Some(&c), false);
    map.set(slot(5), None, false);
    assert_eq!(gather(&map, &all, &[]), (vec![1, 3, 3], vec![]));
    drop(map.clear_deferred(STRIDE, slot(8), 1));
    assert_eq!(gather(&map, &all, &all), (vec![3, 3], vec![]));
    // Released textures drop out without a descriptor write.
    drop(c);
    assert_eq!(gather(&map, &all, &[]), (vec![], vec![]));
    // Outside every participating range.
    map.set(slot(20), Some(&a), false);
    assert_eq!(gather(&map, &all, &[heap(20)]), (vec![], vec![]));
}

#[test]
fn the_writable_views_of_a_heap_come_with_their_handles() {
    let map = DescriptorMap::<PlacedView<u32>>::default();
    let [a, b, c] = [1, 2, 3].map(Arc::new);
    map.set(slot(3), Some(&a), true);
    map.set(slot(5), Some(&b), false);
    map.set(slot(7), Some(&c), true);
    map.set(slot(20), Some(&a), true);
    let mut found = Vec::new();
    // Ranges repeat when several lists name the heap; each view comes once.
    map.writable(&[heap(16), heap(16)], &mut found);
    let found: Vec<(usize, u32)> = found.iter().map(|(handle, t)| (*handle, **t)).collect();
    assert_eq!(found, [(slot(3), 1), (slot(7), 3)]);
}

#[test]
fn a_writable_view_in_what_is_only_read_is_doubted() {
    let views = DescriptorMap::<PlacedView<u32>>::default();
    let textures: Vec<_> = (0..4u32).map(Arc::new).collect();
    views.set(0x10, Some(&textures[0]), true);
    views.set(0x20, Some(&textures[1]), false);
    views.set(0x30, Some(&textures[2]), true);
    views.set(0x90, Some(&textures[3]), true);
    let doubted = |sampled: &[std::ops::Range<usize>], read: &[std::ops::Range<usize>]| -> Vec<u32> {
        views.doubted(sampled, read).iter().map(|texture| **texture).collect()
    };
    assert_eq!(doubted(&[], &[0x10..0x40]), [0, 2], "a readable view cannot write");
    assert_eq!(doubted(&[0x30..0x31], &[0x10..0x40]), [0], "a written one is not in doubt");
    assert!(doubted(&[0x10..0x40], &[]).is_empty());
}

#[test]
fn reach_only_noting_programs_have_is_narrowed_to_what_they_read() {
    let map = DescriptorMap::<PlacedView<u32>>::default();
    let textures: Vec<_> = (0..10u32).map(Arc::new).collect();
    for (index, texture) in textures.iter().enumerate() {
        map.set(slot(index), Some(texture), false);
    }
    let gather_fed = |read: &[std::ops::Range<usize>], narrow: Option<Narrow<'_, u32>>| {
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        map.gather(&[], read, &[heap(10)], narrow, &mut reads, &mut writes);
        let mut values: Vec<u32> = reads.iter().map(|t| **t).collect();
        values.sort_unstable();
        (values, writes.len())
    };
    // Only the textures the programs read lately join the batch.
    let read_lately = |texture: &u32| [2, 7].contains(texture);
    assert_eq!(gather_fed(&[], Some(keeping(&read_lately))), (vec![2, 7], 0));
    // Without narrowing (feedback unreliable) the reach counts whole, as a read.
    assert_eq!(gather_fed(&[], None), ((0..10).collect(), 0));
    // Where a program that does not note its reads reaches too, nothing is narrowed.
    assert_eq!(gather_fed(&[slot(4)..slot(6)], Some(keeping(&read_lately))), (vec![2, 4, 5, 7], 0));
    // A writable view stays, as a read: a program may store to it unread.
    map.set(slot(3), Some(&textures[3]), true);
    assert_eq!(gather_fed(&[], Some(keeping(&read_lately))), (vec![2, 3, 7], 0));
}

#[test]
fn narrowing_reuses_unread_exclusions_but_tracks_rewrites_and_new_reads() {
    use std::cell::Cell;
    const N: usize = 1024;
    let map = Arc::new(DescriptorMap::<PlacedView<u32>>::placed());
    let _heap = map.as_heap(heap(N));
    let textures: Vec<_> = (0..N as u32).map(Arc::new).collect();
    for (i, t) in textures.iter().enumerate() {
        map.set(slot(i), Some(t), i == 3);
    }
    let probes = Cell::new(0);
    let run = |active: usize, keep: bool| {
        probes.set(0);
        let maybe = |ptr| {
            probes.set(probes.get() + 1);
            ptr == Arc::as_ptr(&textures[active])
        };
        let keep = |_: &u32| keep;
        let unread = Cell::new(0);
        let narrow = Narrow { maybe: &maybe, keep: &keep, index: Some((active as u64, &unread)) };
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        map.gather(&[], &[], &[heap(N)], Some(narrow), &mut reads, &mut writes);
        assert!(writes.is_empty());
        let mut values: Vec<_> = reads.iter().map(|t| **t).collect();
        values.sort_unstable();
        values
    };
    assert_eq!(run(1, true), [1, 3]);
    assert_eq!(run(1, true), [1, 3]);
    assert!(probes.get() < 10, "walked {} views again", probes.get());
    assert_eq!(run(1, false), [3], "the exact read stamp must still be checked");
    map.set(slot(1), Some(&textures[8]), false);
    map.set(slot(3), Some(&textures[9]), true);
    assert_eq!(run(1, true), [9]);
    map.set(slot(4), Some(&textures[1]), false);
    assert_eq!(run(1, true), [1, 9]);
    assert_eq!(run(8, true), [8, 9]);
    map.set(slot(1), None, false);
    assert_eq!(run(8, true), [8, 9]);
    assert_eq!(gather(&map, &[], &[heap(N)]).0.len(), N - 2);
}

#[test]
fn indexed_heap_matches_a_full_walk_across_partial_ranges_and_edits() {
    let map = Arc::new(DescriptorMap::<PlacedView<u32>>::placed());
    let _heap = map.as_heap(heap(96));
    let textures: Vec<_> = (0..32u32).map(Arc::new).collect();
    for i in 0..96 {
        map.set(slot(i), Some(&textures[i % 32]), i % 13 == 0);
    }
    for pass in 0..40 {
        let generation = pass / 8;
        let maybe = |ptr: *const u32| textures[generation..generation + 7].iter().any(|t| ptr == Arc::as_ptr(t));
        let keep = |value: &u32| *value as usize != pass % 32;
        let gather = |index| {
            let narrow = Narrow { maybe: &maybe, keep: &keep, index };
            let (mut reads, mut writes) = (Vec::new(), Vec::new());
            map.gather(
                &[slot(pass)..slot(pass + 3)],
                &[slot(8)..slot(16)],
                &[slot(2)..slot(93)],
                Some(narrow),
                &mut reads,
                &mut writes,
            );
            (reads, writes)
        };
        let unread = std::cell::Cell::new(0);
        assert_eq!(gather(Some((generation as u64, &unread))), gather(None));
        map.set(slot(30 + pass), Some(&textures[pass % 7]), pass % 3 == 0);
        map.set(slot(80 - pass), None, false);
    }
}

#[test]
fn a_view_of_a_texture_that_cannot_have_been_read_is_left_out_untouched() {
    // Upgrading each view's texture to check it cost the submit thread a tenth
    // of its time: a whole heap's textures, most left out. One whose address
    // narrowing rules out must not be upgraded, and so not be checked.
    let map = DescriptorMap::<PlacedView<u32>>::default();
    let textures: Vec<_> = (0..10u32).map(Arc::new).collect();
    for (index, texture) in textures.iter().enumerate() {
        map.set(slot(index), Some(texture), index == 4);
    }
    let lately = [Arc::as_ptr(&textures[2]), Arc::as_ptr(&textures[7])];
    let maybe = |texture: *const u32| lately.contains(&texture);
    let checked = std::cell::RefCell::new(Vec::new());
    let keep = |texture: &u32| {
        checked.borrow_mut().push(*texture);
        *texture == 7
    };
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    map.gather(
        &[],
        &[],
        &[heap(10)],
        Some(Narrow { maybe: &maybe, keep: &keep, index: None }),
        &mut reads,
        &mut writes,
    );
    let mut values: Vec<u32> = reads.iter().map(|t| **t).collect();
    values.sort_unstable();
    // The writable view stays without either check; 2 may have been read and was not.
    assert_eq!((values, writes.len()), (vec![4, 7], 0));
    let mut checked = checked.into_inner();
    checked.sort_unstable();
    assert_eq!(checked, [2, 7], "only textures that may have been read are checked");
    // Read and sampled reach is never narrowed.
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    map.gather(
        &[],
        &[heap(10)],
        &[],
        Some(Narrow { maybe: &|_| false, keep: &|_| false, index: None }),
        &mut reads,
        &mut writes,
    );
    assert_eq!((reads.len(), writes.len()), (10, 0));
}

#[test]
fn noted_values_are_visited_without_walking_the_heap_and_follow_every_change() {
    // Each batch collected the buffer uses of its heaps by walking every
    // descriptor in them. The map now keeps the handles of the values that
    // have uses (here: odd values).
    use crate::device::shader_buffers::BufferUse;
    let map = DescriptorMap::<u32>::noting(|value, uses| {
        if value % 2 == 1 {
            uses.push(BufferUse::new(u64::from(*value) << 12, 4, false));
        }
    });
    let noted = |ranges: &[std::ops::Range<usize>]| {
        let mut seen = Vec::new();
        map.visit_noted(ranges, &[], |value| seen.push(*value));
        seen
    };
    let every = |ranges: &[std::ops::Range<usize>]| {
        let mut seen = Vec::new();
        map.visit(ranges, |value| seen.push(*value));
        seen.retain(|value| value % 2 == 1);
        seen
    };
    for index in 0..8 {
        map.store(slot(index), Some(index as u32));
    }
    assert_eq!(noted(&[heap(8)]), [1, 3, 5, 7]);
    map.store(slot(3), Some(4));
    map.store(slot(5), None);
    map.store(slot(0), Some(9));
    assert_eq!(noted(&[heap(8)]), [9, 1, 7]);
    // Slots 0..4 copied over 4..8.
    map.copy(STRIDE, std::iter::once((slot(4), 4)), std::iter::once((slot(0), 4)));
    assert_eq!(noted(&[heap(8)]), every(&[heap(8)]));
    assert_eq!(noted(&[heap(8)]), [9, 1, 9, 1]);
    drop(map.clear_deferred(STRIDE, slot(0), 2));
    assert_eq!(noted(&[heap(8)]), [9, 1]);
    assert_eq!(noted(&[slot(6)..slot(8)]), [], "only the ranges asked for");
    let mut beyond = Vec::new();
    map.visit_noted(&[heap(8)], &[slot(4)..slot(5)], |value| beyond.push(*value));
    assert_eq!(beyond, [1], "nor what is covered");
    let plain = DescriptorMap::<u32>::default();
    plain.store(slot(0), Some(1));
    let mut seen = 0;
    plain.visit_noted(&[heap(1)], &[], |_| seen += 1);
    assert_eq!(seen, 0, "a map made without a choice notes nothing");
}

#[test]
fn a_heap_mostly_reached_gives_each_texture_once_and_follows_every_change() {
    // Run 362: batches reached ~75,000 placed views of ~1,500 textures, and
    // gather returned one texture per view, ~5 ms a batch. A batch that
    // reaches most of a registered heap now walks only the rest of it.
    let map = Arc::new(DescriptorMap::<PlacedView<u32>>::placed());
    let range = map.as_heap(heap(64));
    let textures: Vec<_> = (0..4u32).map(Arc::new).collect();
    for index in 0..64 {
        // Texture 3 has only writable views, in slots 60..64.
        let texture = if index >= 60 { 3 } else { index % 3 };
        map.set(slot(index), Some(&textures[texture]), index >= 60 || index == 7);
    }
    let raw = |sampled: &[std::ops::Range<usize>], read: &[std::ops::Range<usize>]| {
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        map.gather(sampled, read, &[], None, &mut reads, &mut writes);
        let values = |list: Vec<Arc<u32>>| list.iter().map(|t| **t).collect::<Vec<u32>>();
        (values(reads), values(writes))
    };
    let once = |sampled: &[std::ops::Range<usize>], read: &[std::ops::Range<usize>]| {
        let (mut reads, mut writes) = raw(sampled, read);
        for list in [&mut reads, &mut writes] {
            list.sort_unstable();
            list.dedup();
        }
        (reads, writes)
    };
    // The heap read whole, as a program that indexes it reaches it.
    assert_eq!(once(&[], &[heap(64)]), (vec![0, 1, 2, 3], vec![]));
    // Sampled table slots cut out of it: their writable views are writes,
    // and a texture whose views are all in those slots is not a read.
    assert_eq!(once(&[slot(60)..slot(64)], &[heap(64)]), (vec![0, 1, 2], vec![3]));
    // View 7 (texture 1) is writable: sampled, it is written, and texture 1
    // stays a read through its other views.
    assert_eq!(once(&[slot(7)..slot(8)], &[heap(64)]), (vec![0, 1, 2, 3], vec![1]));
    // Sampled whole: the writable views are writes, the rest reads.
    assert_eq!(once(&[heap(64)], &[]), (vec![0, 1, 2], vec![1, 3]));
    // Fed whole, narrowed to texture 2; writable views stay.
    {
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        let narrow = |texture: &u32| *texture == 2;
        map.gather(&[], &[], &[heap(64)], Some(keeping(&narrow)), &mut reads, &mut writes);
        let mut fed: Vec<u32> = reads.iter().map(|t| **t).collect();
        fed.sort_unstable();
        assert_eq!((fed, writes.len()), (vec![1, 2, 3], 0));
    }
    let (reads, _) = raw(&[slot(60)..slot(64)], &[heap(64)]);
    assert_eq!(reads.len(), 3, "each texture of the part read once, not once a view");
    // Overwritten: texture 0's views become texture 2's.
    for index in (0..60).filter(|index| index % 3 == 0) {
        map.set(slot(index), Some(&textures[2]), false);
    }
    assert_eq!(once(&[], &[heap(64)]), (vec![1, 2, 3], vec![]));
    // Copied over: slots 0..30 into 30..60, so texture 3 is back in the read part.
    map.copy(
        STRIDE,
        std::iter::once((slot(30), 30)),
        std::iter::once((slot(60), 4)).chain(std::iter::once((slot(0), 26))),
    );
    assert_eq!(once(&[slot(60)..slot(64)], &[heap(64)]), (vec![1, 2, 3], vec![3]));
    // Cleared: only texture 3's slots are left.
    drop(map.clear_deferred(STRIDE, slot(0), 30));
    drop(map.clear_deferred(STRIDE, slot(34), 26));
    assert_eq!(once(&[], &[heap(64)]), (vec![3], vec![]));
    // Released textures drop out without a descriptor write.
    let three = textures[3].clone();
    drop(textures);
    drop(three);
    assert_eq!(once(&[], &[heap(64)]), (vec![], vec![]));
    // A heap registered over views already there counts them.
    drop(range);
    let late = Arc::new(9u32);
    for index in 0..40 {
        map.set(slot(index), Some(&late), false);
    }
    let _range = map.as_heap(heap(64));
    assert_eq!(raw(&[], &[heap(64)]), (vec![9], vec![]));
}

/// Run 502: an eviction pass cleared each evicted table's views on its own,
/// ~60% of the pass. One clear takes a pass's spans in any order, adjacent
/// or not, and leaves the views between them.
#[test]
fn one_clear_takes_many_spans_and_leaves_the_views_between_them() {
    let map = DescriptorMap::<PlacedView<u32>>::placed();
    let textures: Vec<Arc<u32>> = (0..20).map(Arc::new).collect();
    for (index, texture) in textures.iter().enumerate() {
        map.set(slot(index), Some(texture), false);
    }
    drop(map.clear_spans_deferred(STRIDE, &mut vec![(slot(10), 1), (slot(5), 2), (slot(2), 3), (slot(18), 0)]));
    let (reads, _) = gather(&map, &[], &[heap(20)]);
    let left: Vec<u32> = (0..20).filter(|index| !(2..7).contains(index) && *index != 10).collect();
    assert_eq!(reads, left);
}

#[test]
fn bulk_buffer_eviction_skips_the_texture_index_and_respects_heap_boundaries() {
    use crate::device::shader_buffers::BufferUse;
    let map = Arc::new(DescriptorMap::noting(|value: &u32, uses| {
        uses.push(BufferUse::new(64, 4, false));
        if *value == 2 {
            uses.push(BufferUse::new(128, 8, true));
        }
    }));
    let _first = map.as_heap(heap(5));
    let _second = map.as_heap(slot(6)..slot(9));
    for index in 0..10 {
        map.store(slot(index), Some(if index == 2 || index == 6 { 2 } else { 1 }));
    }
    let distinct = map.4.lock().unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let writer = map.clone();
    let thread = std::thread::spawn(move || {
        // One span stays in the first heap. The other includes a loose slot
        // between the heaps and the first slot of the second heap.
        drop(writer.clear_spans_deferred(STRIDE, &mut vec![(slot(4), 3), (slot(1), 2)]));
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(2));
    drop(distinct);
    thread.join().unwrap();
    assert!(waited.is_ok(), "buffer eviction waited for the texture index");
    let read = BufferUse::new(64, 4, false);
    let reach = map.reach(&[heap(9)]);
    assert_eq!(reach.heaps[0][&read], 2);
    assert_eq!(reach.heaps[1][&read], 2);
    assert!(!reach.write);
    assert!(reach.loose.is_empty());
    assert_eq!(map.lookup(slot(9)), Some(1));
    assert_eq!(map.1.lock().unwrap().len(), 5);
}

#[test]
fn bulk_eviction_applies_pending_replacements_before_removing_them() {
    use crate::device::shader_buffers::BufferUse;
    let map = Arc::new(DescriptorMap::noting(|value: &u32, uses| {
        uses.push(BufferUse::new(u64::from(*value), 4, *value == 2));
    }));
    let range = map.as_heap(heap(4));
    map.store(slot(0), Some(1));
    let snapshot = map.reach(&[heap(4)]);
    map.store(slot(0), Some(2));
    map.store(slot(1), Some(3));
    drop(snapshot);
    drop(range.clear_spans_deferred(STRIDE, &mut vec![(slot(0), 1)]));
    let after = map.reach(&[heap(4)]);
    assert_eq!(after.heaps[0].len(), 1);
    assert_eq!(after.heaps[0][&BufferUse::new(3, 4, false)], 1);
    assert!(!after.write);
}

#[test]
fn a_single_buffer_use_is_inline_and_bulk_eviction_preserves_other_counts() {
    use crate::device::shader_buffers::BufferUse;
    let map = Arc::new(DescriptorMap::noting(|value: &u32, uses| {
        uses.push(BufferUse::new(64, 4, false));
        if *value == 2 {
            uses.push(BufferUse::new(128, 8, true));
        }
    }));
    let single = map.uses(&1);
    let start = std::ptr::from_ref(&single).addr();
    let storage = start..start + std::mem::size_of_val(&single);
    assert!(storage.contains(&single.as_slice().as_ptr().addr()), "a single buffer use was allocated separately");

    let range = map.as_heap(heap(8));
    for index in 0..8 {
        map.store(slot(index), Some(if index % 2 == 0 { 2 } else { 1 }));
    }
    let before = map.reach(&[heap(8)]);
    drop(range.clear_spans_deferred(STRIDE, &mut vec![(slot(4), 3), (slot(0), 2), (slot(1), 2)]));
    let after = map.reach(&[heap(8)]);
    let read = BufferUse::new(64, 4, false);
    let write = BufferUse::new(128, 8, true);
    assert_eq!(before.heaps[0][&read], 8);
    assert_eq!(before.heaps[0][&write], 4);
    assert_eq!(after.heaps[0][&read], 2);
    assert!(!after.write);
    assert!(!after.heaps[0].contains_key(&write));
    assert_eq!(map.entries(heap(8)), [(slot(3), 1), (slot(7), 1)]);
}

#[test]
fn retirement_stops_at_the_first_view_still_in_its_grace_period() {
    let map = DescriptorMap::<u32>::default();
    let recent = Instant::now();
    let expired = recent - super::RETIRE_GRACE;
    // A writer that took its timestamp before acquiring the queue lock
    // could append a batch behind a newer view.
    map.1.lock().unwrap().extend([(expired, 1), (recent, 2), (expired, 3), (expired, 4)]);
    assert_eq!(map.retire_deferred([5]), [1]);
    {
        let mut queue = map.1.lock().unwrap();
        assert_eq!(queue.iter().map(|(_, v)| *v).collect::<Vec<_>>(), [2, 3, 4, 5]);
        queue.front_mut().unwrap().0 = expired;
    }
    assert_eq!(map.retire_deferred([6]), [2, 3, 4]);
}

#[test]
fn fresh_slots_without_buffer_uses_do_not_wait_for_the_buffer_index() {
    use crate::device::shader_buffers::BufferUse;
    let map = Arc::new(DescriptorMap::noting(|value: &u32, uses| {
        if *value == 7 {
            uses.push(BufferUse::new(7, 4, true));
        }
    }));
    let range = Arc::new(map.as_heap(heap(4)));
    map.store(slot(0), Some(7));
    let noted = map.2.lock().unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let writer = range.clone();
    let thread = std::thread::spawn(move || {
        drop(writer.publish_slots(vec![(slot(1), Some(1)), (slot(2), None)]));
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(2));
    drop(noted);
    thread.join().unwrap();
    assert!(waited.is_ok(), "fresh slots waited for the buffer index");
    assert_eq!(map.lookup(slot(1)), Some(1));
    assert!(map.reach(&[heap(4)]).write);
    // Replacing a buffer with a non-buffer still removes the old use.
    drop(range.publish_slots(vec![(slot(0), Some(1))]));
    assert!(map.reach(&[heap(4)]).heaps[0].is_empty());
}

#[test]
fn publishing_slots_replaces_in_order_and_retires_old_views() {
    use crate::device::shader_buffers::BufferUse;
    let map = Arc::new(DescriptorMap::noting(|value: &u32, uses| {
        uses.push(BufferUse::new(u64::from(*value) << 12, 4, *value == 2));
    }));
    let range = map.as_heap(heap(4));
    map.store(slot(0), Some(1));
    map.store(slot(2), Some(2));
    let captured = range.capture(slot(0));
    map.store(slot(0), None);
    let expired = range.publish_slots(vec![(slot(1), Some(2)), (slot(2), None), (slot(1), captured)]);
    assert!(expired.is_empty());
    assert_eq!(map.entries(heap(4)), [(slot(1), 1)]);
    assert!(!map.reach(&[heap(4)]).write);
    assert_eq!(map.1.lock().unwrap().iter().map(|(_, v)| *v).collect::<Vec<_>>(), [1, 2, 2]);
    // An all-null table must also remove any previous tracking.
    drop(range.publish_slots(vec![(slot(1), None)]));
    assert!(map.entries(heap(4)).is_empty());
    assert!(map.reach(&[heap(4)]).heaps[0].is_empty());
}

#[test]
fn single_descriptors_update_only_the_indexes_they_use() {
    use crate::device::shader_buffers::BufferUse;
    let map = Arc::new(DescriptorMap::<u32>::noting(|value, uses| {
        uses.push(BufferUse::new(u64::from(*value), 4, *value == 7));
    }));
    let range = map.as_heap(heap(4));
    map.store(slot(0), Some(7));
    map.store(slot(1), Some(8));
    // A buffer use has no placed-image identity.
    let distinct = map.4.lock().unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let copier = map.clone();
    let thread = std::thread::spawn(move || {
        copier.copy(STRIDE, std::iter::once((slot(1), 1)), std::iter::once((slot(0), 1)));
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(2));
    drop(distinct);
    thread.join().unwrap();
    assert!(waited.is_ok(), "a single buffer copy waited for the placed-image index");
    assert_eq!(map.lookup(slot(1)), Some(7));
    assert_eq!(map.reach(&[heap(4)]).heaps[0][&BufferUse::new(7, 4, true)], 2);
    assert_eq!(map.1.lock().unwrap().front().unwrap().1, 8);
    drop(range.copy_to_deferred(STRIDE, slot(1), slot(2), 1));
    assert_eq!(map.lookup(slot(1)), None);
    assert_eq!(map.reach(&[heap(4)]).heaps[0][&BufferUse::new(7, 4, true)], 1);
}

#[test]
fn single_descriptor_clear_does_not_block_readers_on_a_miss() {
    let map = Arc::new(DescriptorMap::<u32>::default());
    map.store(slot(3), Some(3));
    let reading = map.reading();
    let (done, finished) = std::sync::mpsc::channel();
    let clearer = map.clone();
    let thread = std::thread::spawn(move || {
        drop(clearer.clear_deferred(STRIDE, slot(4), 1));
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(2));
    drop(reading);
    thread.join().unwrap();
    assert!(waited.is_ok(), "a clear of an untracked descriptor waited for readers");
    drop(map.clear_deferred(STRIDE, slot(3), 1));
    assert!(map.lookup(slot(3)).is_none());
}

#[test]
fn a_copy_between_untracked_slots_takes_only_the_views_lock() {
    let map = Arc::new(DescriptorMap::<PlacedView<u32>>::default());
    let a = Arc::new(1);
    map.set(slot(3), Some(&a), false);
    // Another copy holds the map's other locks for a while.
    let noted = map.2.lock().unwrap();
    let distinct = map.4.lock().unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let copier = map.clone();
    let thread = std::thread::spawn(move || {
        copier.copy(STRIDE, std::iter::once((slot(8), 2)), std::iter::once((slot(5), 2)));
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(5));
    drop((noted, distinct));
    thread.join().unwrap();
    assert!(waited.is_ok(), "a copy of untracked slots waited for the map's other locks");
    // A tracked view still moves with its copy.
    map.copy(STRIDE, std::iter::once((slot(9), 1)), std::iter::once((slot(3), 1)));
    assert_eq!(gather(&map, &[slot(9)..slot(10)], &[]), (vec![1], vec![]));
}

/// The submit thread walks a map's views for each batch while the title's
/// recording threads copy descriptors through it: a copy between untracked
/// slots does not wait for a walk that only reads (run 523).
#[test]
fn a_copy_between_untracked_slots_is_made_while_another_thread_reads_the_views() {
    let map = Arc::new(DescriptorMap::<PlacedView<u32>>::default());
    let a = Arc::new(1);
    map.set(slot(3), Some(&a), true);
    let reading = map.reading();
    let (done, finished) = std::sync::mpsc::channel();
    let copier = map.clone();
    let thread = std::thread::spawn(move || {
        copier.copy(STRIDE, std::iter::once((slot(8), 2)), std::iter::once((slot(5), 2)));
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(5));
    drop(reading);
    thread.join().unwrap();
    assert!(waited.is_ok(), "a copy of untracked slots waited for a reader of the views");
    // A copy over a tracked view still replaces it.
    map.copy(STRIDE, std::iter::once((slot(3), 1)), std::iter::once((slot(6), 1)));
    assert_eq!(gather(&map, &[slot(3)..slot(4)], &[]), (vec![], vec![]));
}
