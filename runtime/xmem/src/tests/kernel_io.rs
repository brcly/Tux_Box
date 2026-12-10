use super::*;

fn kernelbase() -> usize {
    // SAFETY: a NUL-terminated literal.
    unsafe { GetModuleHandleW(windows_sys::w!("kernelbase.dll")) as usize }
}

#[test]
#[cfg_attr(miri, ignore = "reads kernelbase's imports through GetModuleHandleW, which Miri cannot emulate")]
fn kernelbase_imports_its_file_reads_and_writes_from_ntdll() {
    let module = kernelbase();
    assert_ne!(module, 0);
    for name in [&b"NtReadFile"[..], b"NtWriteFile"] {
        assert!(unsafe { import_slot(module, b"ntdll.dll", name) }.is_some());
    }
    assert!(unsafe { import_slot(module, b"ntdll.dll", b"NoSuchFunction") }.is_none());
}

#[test]
#[cfg_attr(miri, ignore = "reads kernelbase's imports through GetModuleHandleW, which Miri cannot emulate")]
fn installing_points_kernelbase_at_the_wrappers_and_keeps_what_was_there() {
    install();
    let module = kernelbase();
    let read = unsafe { import_slot(module, b"ntdll.dll", b"NtReadFile") }.unwrap();
    let write = unsafe { import_slot(module, b"ntdll.dll", b"NtWriteFile") }.unwrap();
    assert_eq!(unsafe { read.read() }, read_file as *const () as usize);
    assert_eq!(unsafe { write.read() }, write_file as *const () as usize);
    for previous in [&READ, &WRITE] {
        let previous = previous.load(Ordering::Acquire);
        assert_ne!(previous, 0);
        assert_ne!(previous, read_file as *const () as usize);
        assert_ne!(previous, write_file as *const () as usize);
    }
}
