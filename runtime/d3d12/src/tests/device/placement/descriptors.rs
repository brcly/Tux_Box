use super::{DescriptorMap, PlacedView, coalesce, outside};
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
    let gather_fed = |read: &[std::ops::Range<usize>], narrow: Option<&dyn Fn(&u32) -> bool>| {
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        map.gather(&[], read, &[heap(10)], narrow, &mut reads, &mut writes);
        let mut values: Vec<u32> = reads.iter().map(|t| **t).collect();
        values.sort_unstable();
        (values, writes.len())
    };
    // Only the textures the programs read lately join the batch.
    let read_lately = |texture: &u32| [2, 7].contains(texture);
    assert_eq!(gather_fed(&[], Some(&read_lately)), (vec![2, 7], 0));
    // Without narrowing (feedback unreliable) the reach counts whole, as a read.
    assert_eq!(gather_fed(&[], None), ((0..10).collect(), 0));
    // Where a program that does not note its reads reaches too, nothing is narrowed.
    assert_eq!(gather_fed(&[slot(4)..slot(6)], Some(&read_lately)), (vec![2, 4, 5, 7], 0));
    // A writable view stays, as a read: a program may store to it unread.
    map.set(slot(3), Some(&textures[3]), true);
    assert_eq!(gather_fed(&[], Some(&read_lately)), (vec![2, 3, 7], 0));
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
