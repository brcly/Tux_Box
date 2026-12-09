use super::*;

/// Reads `bytes` of 0x5a from a temporary file to `at`, as a title's streaming
/// request reads a file straight into its memory. The read's error if it failed.
fn read_file_to(at: *mut u8, bytes: usize) -> Result<(), u32> {
    let name: Vec<u16> = "tuxbox-section-kernel-writes.bin\0".encode_utf16().collect();
    let data = vec![0x5au8; bytes];
    let mut moved = 0u32;
    unsafe {
        let file = CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            ptr::null(),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_TEMPORARY,
            ptr::null_mut(),
        );
        assert_ne!(file, INVALID_HANDLE_VALUE);
        assert_ne!(WriteFile(file, data.as_ptr(), data.len() as u32, &mut moved, ptr::null_mut()), 0);
        CloseHandle(file);
        let file = CreateFileW(name.as_ptr(), GENERIC_READ, 0, ptr::null(), OPEN_EXISTING, 0, ptr::null_mut());
        assert_ne!(file, INVALID_HANDLE_VALUE);
        let read = ReadFile(file, at.cast(), bytes as u32, &mut moved, ptr::null_mut()) != 0;
        let error = windows_sys::Win32::Foundation::GetLastError();
        CloseHandle(file);
        DeleteFileW(name.as_ptr());
        if read && moved as usize == bytes { Ok(()) } else { Err(error) }
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx and VirtualProtect, which Miri cannot emulate")]
fn a_scan_during_a_prepared_kernel_write_leaves_its_pages_open() {
    // A streaming request prepares its destination, then reads the file into
    // it on a worker thread while the title's batches scan. A scan that
    // protected the pages again before the read landed failed the read with
    // ERROR_NOACCESS (ProjectScarlett, runs 217, 230 and 248), and the title
    // stopped at its own breakpoint.
    use crate::physical_pages::section_watch::is_protected;
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = SectionWatchOn::new();
    let pages = Pages::new(3);
    let watch = Watch::new(pages.address(), 3 * PAGE as u64);
    assert_eq!(watch.rearm(), 0, "a section page with CPU views only is tracked");
    assert!(is_protected(pages.cpu as usize + PAGE));
    prepare_kernel_write(pages.address() + PAGE as u64, PAGE as u64);
    assert!(watch.check(), "a prepared page counts as written");
    assert_eq!(read_file_to(unsafe { pages.cpu.add(PAGE) }, PAGE), Ok(()), "the read lands after the scan");
    assert_eq!(unsafe { pages.cpu.add(PAGE + 9).read() }, 0x5a);
    assert!(!is_protected(pages.cpu as usize + PAGE), "the scan leaves a prepared page open");
    assert!(is_protected(pages.cpu as usize), "and protects the others as before");
    assert!(watch.check(), "written until the write is finished");
    finish_kernel_write(pages.address() + PAGE as u64, PAGE as u64);
    assert!(watch.check(), "the finished write is reported");
    assert!(is_protected(pages.cpu as usize + PAGE), "and its page protected again");
    assert!(!watch.check());
    // A page armed while a kernel write may be landing in it stays open too.
    drop(watch);
    prepare_kernel_write(pages.address() + 2 * PAGE as u64, 8);
    let watch = Watch::new(pages.address(), 3 * PAGE as u64);
    assert_eq!(watch.rearm(), 0);
    assert!(!is_protected(pages.cpu as usize + 2 * PAGE), "arming leaves it open");
    assert_eq!(read_file_to(unsafe { pages.cpu.add(2 * PAGE) }, 8), Ok(()));
    finish_kernel_write(pages.address() + 2 * PAGE as u64, 8);
    assert!(watch.check());
    assert!(is_protected(pages.cpu as usize + 2 * PAGE));
    assert!(!watch.check());
    drop(watch);
    pages.free(true);
}
