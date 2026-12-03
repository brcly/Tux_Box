use super::*;

#[test]
fn first_published_inside_finds_a_neighbour_within_the_sized_place() {
    let published = [(0x1000, 0), (0x2000, 0), (0x2400, 0), (0x9000, 0)];
    // Destination itself is excluded; 0x2400 starts inside [0x2000, 0x2800).
    assert_eq!(first_published_inside(&published, 0x2000, 0x2800), Some(0x2400));
    // A place that ends exactly at the next structure does not overlap it.
    assert_eq!(first_published_inside(&published, 0x2400, 0x9000), None);
    assert_eq!(first_published_inside(&published, 0x9000, 0xa000), None);
    assert_eq!(first_published_inside(&[], 0, u64::MAX), None);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualQuery, which Miri cannot emulate")]
fn title_memory_reads_refuse_null_unaligned_and_unmapped_addresses() {
    assert_eq!(read_title_u64(0), None);
    assert_eq!(read_title_u64(0x1004), None);
    // The first page is never mapped in a Windows process.
    assert_eq!(read_title_u64(0x8), None);
    let value: u64 = 0x1234_5678_9abc_def0;
    assert_eq!(read_title_u64(&value as *const u64 as u64), Some(value));
}

#[test]
fn logging_keeps_the_first_events_then_powers_of_two() {
    assert!((1..=64).all(should_log));
    assert!(!should_log(65) && should_log(128) && !should_log(129) && should_log(1024));
}
