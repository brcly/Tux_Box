use super::Completion;

#[test]
fn process_completion_populates_xapu_result_offsets() {
    let mut completion = Completion { bytes: [0; 80], result: 0 };
    completion.bytes[0..4].copy_from_slice(&3u32.to_le_bytes());
    completion.bytes[48..52].copy_from_slice(&960u32.to_le_bytes());
    completion.bytes[52..56].copy_from_slice(&7680u32.to_le_bytes());
    completion.bytes[56..64].copy_from_slice(&0x1122_3344_5566_7788usize.to_le_bytes());
    completion.bytes[68..72].copy_from_slice(&128u32.to_le_bytes());
    completion.bytes[72..80].copy_from_slice(&0x99aa_bbcc_ddee_ff00usize.to_le_bytes());

    let mut out = [0xAAu8; 80];
    let hr = unsafe { completion.write_to(out.as_mut_ptr()) };
    assert_eq!(hr, 0);
    assert_eq!(u32::from_le_bytes(out[48..52].try_into().unwrap()), 960);
    assert_eq!(u32::from_le_bytes(out[52..56].try_into().unwrap()), 7680);
    assert_eq!(usize::from_le_bytes(out[56..64].try_into().unwrap()), 0x1122_3344_5566_7788usize);
    // Byte 64..68 is currentPitch and must remain 0.0, not overwritten with inputDataLength.
    assert_eq!(u32::from_le_bytes(out[64..68].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(out[68..72].try_into().unwrap()), 128);
    assert_eq!(usize::from_le_bytes(out[72..80].try_into().unwrap()), 0x99aa_bbcc_ddee_ff00usize);

    let err_status = 0x8ac8_1008u32 as i32;
    completion.result = err_status;
    completion.bytes[44..48].copy_from_slice(&err_status.to_le_bytes());
    let mut err_out = [0u8; 80];
    assert_eq!(unsafe { completion.write_to(err_out.as_mut_ptr()) }, err_status);
    assert_eq!(i32::from_le_bytes(err_out[44..48].try_into().unwrap()), err_status);
}

#[test]
fn control_completion_preserves_caller_fields() {
    let mut completion = Completion { bytes: [0x11u8; 80], result: 0 };
    completion.bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
    let mut out = [0x5Au8; 80];
    unsafe { completion.write_to(out.as_mut_ptr()) };
    assert_eq!(out[24], 0x5A);
    assert_eq!(out[48], 0x5A);
}
