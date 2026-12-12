use super::*;
use windows::Win32::System::Memory::MEM_RESERVE;

#[test]
fn committed_regions_are_summed_by_kind_and_allocation() {
    const MIB: u64 = 1 << 20;
    let (p, m, i) = (MEM_PRIVATE.0, MEM_MAPPED.0, MEM_IMAGE.0);
    let (c, r) = (MEM_COMMIT.0, MEM_RESERVE.0);
    let regions = [
        (0x1000, p, c, MIB / 2),
        (0x10000, p, c, 32 * MIB),
        (0x10000, p, c, 40 * MIB),  // the same allocation, so 72 MiB: larger
        (0x10000, p, r, 512 * MIB), // reserved only
        (0x90000, m, c, 7 * MIB),
        (0xa0000, i, c, 3 * MIB),
        (0xb0000, p, c, 2 * MIB),
    ];
    let r = tally(regions.into_iter(), 2, |_| Owner::Outside);
    assert_eq!(r.private, MIB / 2 + 72 * MIB + 2 * MIB);
    assert_eq!((r.mapped, r.image), (7 * MIB, 3 * MIB));
    assert_eq!(r.by_size, [MIB / 2, 2 * MIB, 72 * MIB]);
    assert_eq!(r.largest, [(0x10000, 72 * MIB), (0xb0000, 2 * MIB)]);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualQuery, which Miri cannot emulate")]
fn this_process_has_committed_private_memory_and_images() {
    let r = tally(walk(), 4, |_| Owner::Outside);
    assert!(r.private > 0 && r.image > 0, "{r:?}");
    assert!(text().starts_with("region ledger: private "));
}

#[test]
fn private_memory_is_split_by_owner_and_only_outside_allocations_are_listed() {
    const MIB: u64 = 1 << 20;
    let (p, c) = (MEM_PRIVATE.0, MEM_COMMIT.0);
    let regions = [(0x10000, p, c, 8 * MIB), (0x20000, p, c, 4 * MIB), (0x30000, p, c, 2 * MIB), (0x40000, p, c, MIB)];
    let owner = |base| match base {
        0x10000 => Owner::Title,
        0x20000 => Owner::ProcessHeap,
        0x30000 => Owner::OtherHeap,
        _ => Owner::Outside,
    };
    let r = tally(regions.into_iter(), 4, owner);
    assert_eq!(r.by_owner, [8 * MIB, 4 * MIB, 2 * MIB, MIB]);
    assert_eq!(r.largest, [(0x40000, MIB)]);
}

#[test]
#[cfg_attr(miri, ignore = "walks Windows heaps, which Miri cannot emulate")]
fn a_large_rust_allocation_belongs_to_the_process_heap_and_a_virtual_alloc_to_none() {
    use windows::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let large = vec![1u8; 4 << 20];
    // SAFETY: an ordinary reservation at an address the OS picks, released below.
    let outside = unsafe { VirtualAlloc(None, 1 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!outside.is_null());
    let base = |address: usize| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `info` is a writable record of the size passed.
        unsafe { VirtualQuery(Some(address as *const _), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        info.AllocationBase as usize
    };
    let heaps = heap_bases();
    assert!(heaps.heaps >= 1 && !heaps.truncated);
    assert!(heaps.process.contains(&base(large.as_ptr() as usize)), "the 4 MiB vector's allocation");
    let outside_base = base(outside as usize);
    assert!(!heaps.process.contains(&outside_base) && !heaps.other.contains(&outside_base));
    // SAFETY: `outside` is the reservation made above.
    unsafe { VirtualFree(outside, 0, MEM_RELEASE) }.unwrap();
    assert!(text().contains("outside heaps "));
}
