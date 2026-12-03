use super::*;
use core::ffi::c_void;
use core::mem::MaybeUninit;
use core::ptr;

/// A GUID the class does not implement, so QueryInterface must refuse it.
const FOREIGN: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000047);

unsafe fn slot(object: *mut c_void, index: usize) -> *const () {
    let vtable = unsafe { *(object as *mut *const *const ()) };
    unsafe { *vtable.add(index) }
}

/// The wrapper zeroes a 144-byte record, asks QueryApiImpl for the class,
/// copies 144 bytes from what slot 3 returns and then releases it. A title
/// that gets E_NOINTERFACE keeps the zeroed record.
#[test]
#[cfg_attr(miri, ignore = "calls GetModuleHandleW, which Miri cannot emulate")]
fn analytics_class_serves_the_144_byte_record() {
    assert_eq!(core::mem::size_of::<Info>(), 144);
    assert_eq!(core::mem::offset_of!(Info, os_version), 0);
    assert_eq!(core::mem::offset_of!(Info, hosting_version), 8);
    assert_eq!(core::mem::offset_of!(Info, family), 16);
    assert_eq!(core::mem::offset_of!(Info, form), 80);

    assert_eq!(super::super::InitializeApiImpl(10003, 7032), 0);
    let mut iface: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe { super::super::QueryApiImpl(&CLASS, &CLASS, &mut iface) },
        0,
        "the analytics class must answer its own IID"
    );
    assert!(!iface.is_null());

    type GetInfo = unsafe extern "system" fn(*mut c_void, *mut Info) -> *mut Info;
    let get: GetInfo = unsafe { core::mem::transmute(slot(iface, 3)) };
    let mut record = MaybeUninit::<Info>::uninit();
    // The wrapper's own buffer is a zeroed local; 0x5a here shows which bytes
    // slot 3 failed to write.
    unsafe { record.as_mut_ptr().write_bytes(0x5a, 1) };
    let returned = unsafe { get(iface, record.as_mut_ptr()) };
    assert_eq!(returned, record.as_mut_ptr(), "slot 3 echoes the hidden return pointer");
    let record = unsafe { record.assume_init() };

    assert_eq!(&record.family[..8], b"Windows\0" as &[u8]);
    assert!(record.family[8..].iter().all(|&byte| byte == 0));
    assert_eq!(&record.form[..8], b"Desktop\0" as &[u8]);
    assert!(record.form[8..].iter().all(|&byte| byte == 0));
    assert_eq!(record.os_version, record.hosting_version);
    assert!((6..=99).contains(&record.os_version.major), "host version {:?}", record.os_version);

    type Query = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32;
    let query: Query = unsafe { core::mem::transmute(slot(iface, 0)) };
    let mut same: *mut c_void = ptr::null_mut();
    assert_eq!(unsafe { query(iface, &CLASS, &mut same) }, 0);
    assert_eq!(same, iface);
    let mut refused: *mut c_void = ptr::null_mut();
    assert_eq!(unsafe { query(iface, &FOREIGN, &mut refused) }, super::super::NO_INTERFACE);
    assert!(refused.is_null());

    type Ref = unsafe extern "system" fn(*mut c_void) -> u32;
    let release: Ref = unsafe { core::mem::transmute(slot(iface, 2)) };
    assert_eq!(unsafe { release(iface) }, 1);
    assert_eq!(unsafe { release(iface) }, 0);
}
