use super::{PAGE, Section, region, reserve, unmap};
use core::ptr;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, VirtualFree};

#[test]
#[cfg_attr(miri, ignore = "calls CreateFileMappingW, which Miri cannot emulate")]
fn section_commits_before_publishing_handle_and_maps_committed() {
    let section = Arc::new(Section::new(2));
    let results: Vec<(usize, bool)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let s = Arc::clone(&section);
                scope.spawn(move || {
                    let (raw, committed) = s.handle().expect("section handle");
                    (raw.addr(), committed)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let first = results[0];
    assert_ne!(first.0, 0);
    assert!(first.1, "normal small section should be committed");
    for other in &results[1..] {
        assert_eq!(*other, first, "all threads must observe the same handle and committed state");
    }

    let base = reserve(ptr::null(), PAGE);
    assert!(!base.is_null());
    section.map(0, base.addr()).expect("map section page");
    let info = region(base.addr()).expect("query mapped view");
    assert_eq!(info.State, MEM_COMMIT);

    let payload = [0x5Au8; 64];
    unsafe { section.write_at(128, payload.as_ptr(), payload.len()) }.expect("write_at");
    let mut readback = vec![0u8; PAGE];
    unsafe { section.read_into(0, readback.as_mut_ptr()) }.expect("read_into");
    assert_eq!(&readback[128..128 + payload.len()], &payload);

    unmap(base.addr()).expect("unmap");
    unsafe { VirtualFree(base, 0, MEM_RELEASE) };
}
