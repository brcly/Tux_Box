//! The `0x20004` create-device record is 72 bytes in D3D12 SDK 2.0 and 80 bytes
//! in SDK 2.4, which appends the two amplification-shader ring sizes.
use super::*;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
use windows::core::Interface;

const PAGE: usize = 4096;
const SDK_2_0_BYTES: usize = RECORD_20004_COMPARED * 4;
const SDK_2_4_BYTES: usize = RECORD_20004_DWORDS * 4;

/// Call the factory and release the device it returns.
fn create(record: *const u32) -> HRESULT {
    let mut out = ptr::null_mut();
    // SAFETY: the caller keeps `record` live and readable for the version it
    // starts with. A null adapter selects the default adapter.
    let status = unsafe { create_device(ptr::null_mut(), record.cast(), &ID3D12Device::IID, &mut out) };
    if !out.is_null() {
        // SAFETY: a successful call returns one owned COM reference, released
        // through its vtable's `Release` slot.
        unsafe {
            let vtable = *(out as *const *const *const c_void);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = core::mem::transmute_copy(&*vtable.add(2));
            release(out);
        }
    }
    status
}

fn prefix(record: &[u32; RECORD_20004_DWORDS]) -> [u32; RECORD_20004_COMPARED] {
    record[..RECORD_20004_COMPARED].try_into().expect("the SDK 2.0 prefix")
}

#[test]
fn uninitialized_padding_is_skipped_during_profile_validation() {
    use std::mem::MaybeUninit;

    let mut words = prefix(&PROFILE_20004_DEFAULT).map(MaybeUninit::new);
    words[3] = MaybeUninit::uninit();
    words[4].write(1); // Reject the buffer address before reaching a host driver.
    assert_eq!(create(words.as_ptr().cast()), E_NOTIMPL);
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn the_full_sdk_2_4_record_is_accepted() {
    assert_eq!(SDK_2_0_BYTES, 72);
    assert_eq!(SDK_2_4_BYTES, 80);
    assert_eq!(PROFILE_20004_DEFAULT[18], 0, "GTA6 zeroes the args size");
    assert_eq!(PROFILE_20004_DEFAULT[19], 0, "GTA6 zeroes the payload size");
    assert!(accepts_20004(&prefix(&PROFILE_20004_DEFAULT)));
    // The factory itself, not only the record comparison, takes all 80 bytes
    // that the 1.0.2.1 title passes.
    assert_ne!(create(PROFILE_20004_DEFAULT.as_ptr()), E_NOTIMPL, "the 80-byte SDK 2.4 default record was rejected");
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn the_amplification_shader_sizes_do_not_change_acceptance() {
    // TuxBox allocates no amplification-shader rings, so a title that sizes them
    // keeps the record the factory already serves.
    for size in [64 << 10, u32::MAX] {
        let mut record = PROFILE_20004_DEFAULT;
        record[18] = size;
        record[19] = size;
        assert_ne!(create(record.as_ptr()), E_NOTIMPL, "the args and payload sizes at {size:#x} were rejected");
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_72_byte_record_is_not_read_past() {
    // A caller compiled against SDK 2.0 passes 72 bytes. Place that record flush
    // against a page with no access: any read of offsets 72..80 faults here.
    // SAFETY: a fresh private allocation of two pages.
    let base = unsafe { VirtualAlloc(None, 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!base.is_null(), "two pages");
    let base = base.cast::<u8>();
    let guard = unsafe { base.add(PAGE) };
    let mut old = PAGE_PROTECTION_FLAGS::default();
    // SAFETY: the second page belongs to this test and stays unreadable after.
    unsafe { VirtualProtect(guard.cast(), PAGE, PAGE_NOACCESS, &mut old) }.unwrap();
    let record = unsafe { base.add(PAGE - SDK_2_0_BYTES).cast::<[u32; RECORD_20004_COMPARED]>() };
    // SAFETY: the record sits inside the committed, writable page.
    unsafe { record.write_unaligned(prefix(&PROFILE_20004_DEFAULT)) };
    assert_ne!(create(record.cast::<u32>()), E_NOTIMPL, "the 72-byte SDK 2.0 record was rejected");
    // SAFETY: the allocation belongs to this test.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE).unwrap() };
}

#[test]
fn the_compared_prefix_still_rejects_other_records() {
    for word in [2, 6, 7, 8, 10, 15] {
        let mut record = PROFILE_20004_DEFAULT;
        record[word] = record[word].wrapping_add(1);
        assert!(!accepts_20004(&prefix(&record)), "word {word}");
    }
    // Word 9 is a `BOOL` the release record sets, so only values above one fail.
    let mut mode = PROFILE_20004_DEFAULT;
    mode[9] = 1;
    assert!(accepts_20004(&prefix(&mode)), "word 9 at one");
    mode[9] = 2;
    assert!(!accepts_20004(&prefix(&mode)), "word 9 above one");
}
