use super::update_source;

const GUEST: u64 = 0x1_7a24_0300;
const NATIVE: u64 = 0xffff_8007_8320_0000;

#[test]
fn an_update_reads_the_storage_its_source_had() {
    assert_eq!(update_source(GUEST, Some(NATIVE), true), NATIVE);
}

#[test]
fn a_source_in_title_memory_without_storage_is_not_read() {
    assert_eq!(update_source(GUEST, None, true), 0);
}

#[test]
fn a_native_source_keeps_its_address() {
    assert_eq!(update_source(GUEST, None, false), GUEST);
}
