use super::*;

fn range(kind: u32, source: u32, count: u32) -> PageRange {
    PageRange { kind, source, count }
}

#[test]
fn two_megabyte_ranges_repeat_the_entire_source_block() {
    let size = PageSize::from_flags(3).unwrap();
    let block = 2 << 20;
    let pool = block;
    let dest = 8 * block;
    let pages = size.pool_pages(pool, 4).unwrap();
    assert_eq!(pages, 128);
    let (owned, end) = size
        .plan(dest, &[range(0, 2, 2), range(3, u32::MAX, u32::MAX), range(1, 1, 3), range(2, u32::MAX, 2)], pool, pages)
        .unwrap();
    assert_eq!(end, dest + 7 * block);
    let expected = (64..128).chain((32..64).cycle().take(96)).map(Some).chain([None; 64]);
    assert!(owned.iter().flat_map(TileRange::sources).eq(expected));
}

#[test]
fn null_and_skipped_ranges_can_use_an_empty_pool() {
    for flags in [0, 1, 2, 3] {
        let size = PageSize::from_flags(flags).unwrap();
        let dest = 4 << 20;
        let (owned, end) = size.plan(dest, &[range(3, 23, 17), range(2, u32::MAX, 1)], 0, 0).unwrap();
        let expected: u32 = if flags & 2 == 0 { 1 } else { 32 };
        assert!(owned.iter().flat_map(TileRange::sources).eq(core::iter::repeat_n(None, expected as usize)));
        assert_eq!(end, dest + u64::from(expected) * PAGE);
    }
}

#[test]
fn ordinary_ranges_keep_constant_indices_and_check_bounds() {
    let size = PageSize::from_flags(0).unwrap();
    let (owned, end) = size.plan(8 * PAGE, &[range(1, 2, 3), range(0, 1, 2)], PAGE, 3).unwrap();
    assert!(owned.iter().flat_map(TileRange::sources).eq([2, 2, 2, 1, 2].map(Some)));
    assert_eq!(end, 13 * PAGE);
    assert!(size.plan(8 * PAGE, &[range(1, 3, 1)], PAGE, 3).is_err());
    assert!(size.plan(8 * PAGE, &[range(0, 2, 2)], PAGE, 3).is_err());
    assert!(size.plan(3 * PAGE, &[range(0, 0, 1)], PAGE, 3).is_err());
    assert!(size.plan(8 * PAGE, &[range(1, 0, 1)], 0, 0).is_err());
}

#[test]
fn reject_unaligned_and_unrepresentable_large_page_ranges() {
    let size = PageSize::from_flags(2).unwrap();
    let block = 2 << 20;
    let last = u64::MAX - (block - 1);
    assert!(PageSize::from_flags(4).is_err());
    assert!(size.pool_pages(PAGE, 1).is_err());
    assert!(size.pool_pages(block, u32::MAX).is_err());
    assert!(size.pool_pages(last, 1).is_err());
    assert!(size.plan(PAGE, &[range(2, 0, 1)], 0, 0).is_err());
    assert!(size.plan(last, &[range(2, 0, 1)], 0, 0).is_err());
    assert!(size.plan(2 * block, &[range(1, 0, u32::MAX)], block, 32).is_err());
    assert!(size.plan(2 * block, &[range(0, u32::MAX, 1)], block, 32).is_err());
}

#[test]
fn repeated_large_pages_use_one_run() {
    let size = PageSize::from_flags(2).unwrap();
    let block = 2 << 20;
    let count = u32::MAX / 32;
    let (runs, end) = size.plan(2 * block, &[range(1, 0, count)], block, 32).unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(end, (2 + u64::from(count)) * block);
    assert_eq!(runs[0].sources().len(), (count * 32) as usize);
}
