use super::*;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const PAGE: usize = 64 << 10;

#[test]
fn the_library_sits_beside_the_module() {
    let module: Vec<u16> = "Z:\\games\\Mount\\xmem.dll".encode_utf16().collect();
    assert_eq!(String::from_utf16(&beside(&module)).unwrap(), "\\??\\Z:\\games\\Mount\\tuxbox_unix.so");
}

#[test]
fn a_linux_path_goes_through_wines_unix_prefix() {
    assert_eq!(
        String::from_utf16(&unix_nt_path("/opt/tuxbox/tuxbox_unix.so")).unwrap(),
        "\\??\\unix/opt/tuxbox/tuxbox_unix.so"
    );
}

#[test]
fn a_missing_library_loads_nothing() {
    // Miri can check both rejection paths but cannot call NtQueryVirtualMemory.
    assert_eq!(loaded_table(-1, [1, 2]), None);
    assert_eq!(loaded_table(0, [1, 0]), None);
    assert_eq!(loaded_table(0, [1, 2]), Some(2));
    #[cfg(not(miri))]
    assert!(load(&unix_nt_path("/nonexistent/tuxbox_unix.so")).is_none());
}

/// The library `build.py xmem` builds, when this checkout has one.
fn built() -> Option<UnixCalls> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../build/xmem-smoke/tuxbox_unix.so");
    let calls = load(&unix_nt_path(path));
    if calls.is_none() {
        eprintln!("no unix library at {path} (build.py xmem builds it); not run");
    }
    calls
}

#[test]
#[cfg_attr(miri, ignore = "calls into Wine, which Miri cannot emulate")]
fn a_committed_page_moves_to_another_and_a_fill_zeroes_the_old_one() {
    let Some(calls) = built() else { return };
    // SAFETY: two fresh allocations of this test's.
    let (from, to) = unsafe {
        (
            VirtualAlloc(core::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>(),
            VirtualAlloc(core::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>(),
        )
    };
    assert!(!from.is_null() && !to.is_null());
    // SAFETY: both pages are committed and this test's.
    unsafe {
        from.write_bytes(0x3c, PAGE);
        to.write_bytes(0, PAGE);
        calls.move_pages(from.addr(), to.addr(), PAGE).unwrap();
        assert!(core::slice::from_raw_parts(to, PAGE).iter().all(|&b| b == 0x3c));
        assert_eq!(calls.races(), 0, "the library held the old address");
        // Wine still records `from` as committed: give it memory again before anything touches it.
        calls.fill(from.addr(), PAGE).unwrap();
        assert!(core::slice::from_raw_parts(from, PAGE).iter().all(|&b| b == 0));
        assert_ne!(VirtualFree(from.cast(), 0, MEM_RELEASE), 0);
        assert_ne!(VirtualFree(to.cast(), 0, MEM_RELEASE), 0);
    }
}
