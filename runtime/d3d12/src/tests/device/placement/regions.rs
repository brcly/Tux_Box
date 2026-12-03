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
    let r = tally(regions.into_iter(), 2);
    assert_eq!(r.private, MIB / 2 + 72 * MIB + 2 * MIB);
    assert_eq!((r.mapped, r.image), (7 * MIB, 3 * MIB));
    assert_eq!(r.by_size, [MIB / 2, 2 * MIB, 72 * MIB]);
    assert_eq!(r.largest, [(0x10000, 72 * MIB), (0xb0000, 2 * MIB)]);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualQuery, which Miri cannot emulate")]
fn this_process_has_committed_private_memory_and_images() {
    let r = tally(walk(), 4);
    assert!(r.private > 0 && r.image > 0, "{r:?}");
    assert!(text().starts_with("region ledger: private "));
}
