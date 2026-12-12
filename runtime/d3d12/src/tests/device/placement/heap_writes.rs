use super::{bits_naming, copied, handles, named};

const STRIDE: usize = 32;

/// A heap without an arena: guest slot n is position n.
fn same(_: usize, slot: u32) -> Option<u32> {
    Some(slot)
}

#[test]
fn a_slot_names_the_view_at_its_handle_in_each_heap() {
    let heap = 0x1000..0x1000 + 16 * STRIDE;
    let other = 0x9000..0x9000 + 4 * STRIDE;
    let candidates = [(0x1000 + 3 * STRIDE, 'a'), (0x1000 + 5 * STRIDE, 'b'), (0x9000 + 3 * STRIDE, 'c')];
    let heaps = [(heap, STRIDE), (other, STRIDE)];
    // Slot 3 is a view in both heaps; slot 5 only in the first.
    assert_eq!(named(false, &[3], &heaps, same, &candidates), [&'a', &'c']);
    assert_eq!(named(false, &[5, 5], &heaps, same, &candidates), [&'b']);
    // A slot past a heap's end names nothing there, nor does a slot with no writable view.
    assert!(named(false, &[9, 40], &heaps, same, &candidates).is_empty());
    assert!(named(false, &[], &heaps, same, &candidates).is_empty());
}

#[test]
fn an_unknown_slot_names_every_candidate() {
    let candidates = [(0x1000, 'a'), (0x1020, 'b')];
    assert_eq!(named(true, &[], &[(0x1000..0x1040, STRIDE)], same, &candidates), [&'a', &'b']);
}

#[test]
fn an_arena_places_guest_slots_at_their_resident_slots() {
    // Guest slots 100 and 101 became resident slots 0 and 1; slot 7 has none.
    let resident = |_: usize, slot: u32| match slot {
        100 => Some(0),
        101 => Some(1),
        _ => None,
    };
    let heap = [(0x1000..0x1000 + 64 * STRIDE, STRIDE)];
    let candidates = [(0x1000, 'a'), (0x1000 + STRIDE, 'b')];
    assert_eq!(named(false, &[100], &heap, resident, &candidates), [&'a']);
    assert_eq!(named(false, &[101, 7], &heap, resident, &candidates), [&'b']);
    // Read as heap positions, the guest slots name nothing in a 64-slot range.
    assert!(named(false, &[100, 101], &heap, same, &candidates).is_empty());
}

/// The read half a translated program leaves after reading the view at host
/// index `slot`, as `tb_note_heap_read` writes it: bit `slot + 1`, or bit 0
/// (unknown) at `SLOTS` and above.
fn read_half(slot: u32) -> Vec<u32> {
    let mut words = vec![0u32; (tuxbox_dxbc::heap_writes::BYTES / 4) as usize];
    let bit = if slot < tuxbox_dxbc::heap_writes::SLOTS { slot + 1 } else { 0 };
    words[(bit / 32) as usize] |= 1 << (bit % 32);
    words
}

#[test]
fn a_read_at_the_last_slot_of_the_largest_host_heap_names_its_view() {
    // ProjectScarlett's heap on a driver that allows 16,000,000 views
    // (vkd3d-proton with a descriptor heap and resizable BAR).
    let slots = crate::device::resources::visible_slots(1_245_184, Some(16_000_000), None);
    let heap = 0x1000..0x1000 + slots as usize * STRIDE;
    let last = heap.end - STRIDE;
    let (unknown, read) = tuxbox_dxbc::heap_writes::decode(&read_half(slots - 1));
    // Read residency keeps a texture only when a read names its view.
    assert!(!unknown, "a read at host index {} is recorded only as unknown", slots - 1);
    assert_eq!(handles(&read, &[(heap, STRIDE)], same), [last]);
}

#[test]
fn only_the_buffers_this_batch_copied_are_read() {
    // A readback buffer reused from a batch of three, now holding one: the
    // two after it are the earlier batch's.
    let data = [1, 1, 2, 2, 3, 3];
    assert_eq!(copied(&data, 1, 2).collect::<Vec<_>>(), [&[1, 1]]);
    assert_eq!(copied(&data, 3, 2).count(), 3);
    assert_eq!(copied(&data[..4], 3, 2).count(), 2);
}

#[test]
fn a_candidate_is_gated_on_its_guest_slots_bit_in_each_list_that_indexes_its_heap() {
    let heap = 0x1000..0x1000 + 16 * STRIDE;
    let other = 0x9000..0x9000 + 4 * STRIDE;
    let first = [(heap.clone(), STRIDE)];
    let second = [(other, STRIDE), (heap, STRIDE)];
    let lists: [&[_]; 2] = [&first, &second];
    let same = |_: usize, _: usize, position: u32| Some(position);
    // Position 3 is guest slot 3, bit 4, in both lists' bitmaps.
    assert_eq!(bits_naming(0x1000 + 3 * STRIDE, &lists, same), Some(vec![(0, 4), (1, 4)]));
    // A handle in no list's heaps has no bit to say it was written.
    assert_eq!(bits_naming(0x5000, &lists, same), Some(vec![]));
    // Through an index map, position 3 holds guest slot 100.
    let mapped = |_: usize, _: usize, position: u32| (position == 3).then_some(100);
    assert_eq!(bits_naming(0x1000 + 3 * STRIDE, &lists[..1], mapped), Some(vec![(0, 101)]));
    // A position no guest slot holds, or a handle between views, cannot be gated.
    assert_eq!(bits_naming(0x1000 + 4 * STRIDE, &lists[..1], mapped), None);
    assert_eq!(bits_naming(0x1000 + 3 * STRIDE + 4, &lists[..1], same), None);
    // A slot past the ones the bitmap names one by one has only the unknown bit.
    let far = |_: usize, _: usize, _: u32| Some(tuxbox_dxbc::heap_writes::SLOTS);
    assert_eq!(bits_naming(0x1000, &lists[..1], far), Some(vec![(0, 0)]));
}

#[test]
fn a_writer_is_gated_on_the_bits_of_all_its_handles_or_not_at_all() {
    use super::gate_bits;
    let heap = 0x1000..0x1000 + 16 * STRIDE;
    let lists: [&[_]; 1] = [&[(heap, STRIDE)]];
    let same = |_: usize, _: usize, position: u32| Some(position);
    // Two views of the image: the bits of both.
    assert_eq!(gate_bits(&[0x1000 + 3 * STRIDE, 0x1000 + 5 * STRIDE], &lists, same), Some(vec![(0, 4), (0, 6)]));
    // One handle no bit can name leaves the image ungated: it scatters as before.
    assert_eq!(gate_bits(&[0x1000 + 3 * STRIDE, 0x1000 + 3 * STRIDE + 4], &lists, same), None);
    // As does an image no list's heaps reach, or one with no views.
    assert_eq!(gate_bits(&[0x5000], &lists, same), None);
    assert_eq!(gate_bits(&[], &lists, same), None);
}
