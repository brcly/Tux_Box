use super::visible_slots;

const SLOTS: u32 = tuxbox_dxbc::heap_writes::SLOTS;

#[test]
fn a_heap_within_a_million_keeps_its_size() {
    assert_eq!(visible_slots(500_000, None, None), 500_000);
    assert_eq!(visible_slots(1_000_000, None, None), 1_000_000);
}

#[test]
fn a_large_heap_gets_no_more_slots_than_the_bitmaps_name() {
    // vkd3d-proton with a descriptor heap and resizable BAR reports 16,000,000.
    assert_eq!(visible_slots(1_245_184, Some(16_000_000), None), SLOTS);
    // A driver allowing less keeps its limit, never under 1,000,000.
    assert_eq!(visible_slots(1_245_184, Some(1_000_000), None), 1_000_000);
    assert_eq!(visible_slots(1_245_184, Some(0), None), 1_000_000);
    assert_eq!(visible_slots(1_245_184, Some(1_040_000), None), 1_040_000);
}

#[test]
fn the_setting_only_lowers_it() {
    assert_eq!(visible_slots(1_245_184, Some(16_000_000), Some(900_000)), 900_000);
    assert_eq!(visible_slots(1_245_184, Some(16_000_000), Some(20_000_000)), SLOTS);
    assert_eq!(visible_slots(1_245_184, Some(16_000_000), Some(0)), SLOTS);
    assert_eq!(visible_slots(500_000, None, Some(100_000)), 100_000);
}
