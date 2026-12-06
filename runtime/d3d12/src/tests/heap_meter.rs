use super::*;

#[test]
#[cfg_attr(miri, ignore = "the counting allocator is not installed under Miri")]
fn a_live_allocation_is_counted_when_the_meter_is_on() {
    let bytes = 64 << 20;
    let block = vec![1u8; bytes];
    if std::env::var_os("TUXBOX_LOG").is_some() {
        // The meter is on here; other test threads allocate and free too, so
        // only this bound always holds.
        assert!(held() >= bytes, "{}", held());
    } else {
        // Off: the allocator forwards without counting, so this is exactly zero.
        assert_eq!(held(), 0);
    }
    assert_eq!(block.len(), bytes);
}
