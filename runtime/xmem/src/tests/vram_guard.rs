use super::super::backing::{acquire_gpu_tile, release_physical_backing};
use super::super::tracking::{finish_kernel_write, prepare_kernel_write};
use super::super::{FLAGS, PAGE, allocate, free, map};
use super::*;
use crate::virtual_memory::virtual_alloc;
use core::ptr;
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentProcess, SetEvent};

/// One section page mapped in a CPU aperture, its GPU tile, and a buffer
/// standing for the CPU's mapping of its copy in video memory.
pub(super) struct Page {
    pub(super) cpu: *mut u8,
    token: u64,
    pub(super) host: *mut u8,
    hold: u64,
    pub(super) copy: *mut u8,
    _serial: std::sync::MutexGuard<'static, ()>,
}

impl Page {
    pub(super) fn new() -> Self {
        let serial = crate::physical_pages::backing_mode(true);
        let mut token = 0u64;
        let mut count = 1;
        assert_eq!(unsafe { allocate(FLAGS, &mut count, &mut token) }, 1);
        let cpu: *mut u8 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x23, 0x2404) }.cast();
        assert!(!cpu.is_null());
        assert_eq!(unsafe { map(cpu.cast(), 1, &token) }, cpu.cast());
        let (mut host, mut hold) = (0u64, 0u64);
        assert_eq!(unsafe { acquire_gpu_tile(cpu as u64, PAGE as u64, &mut host, &mut hold) }, 1);
        assert_ne!(host, cpu as u64, "a section tile has XMem's own view");
        let copy: *mut u8 = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast();
        assert!(!copy.is_null());
        Self { cpu, token, host: host as *mut u8, hold, copy, _serial: serial }
    }

    fn guard(&self) -> i32 {
        guard_export(self.host as u64, self.copy as u64)
    }

    pub(super) fn read(&self, offset: usize) -> u8 {
        // SAFETY: inside the mapped page; a guard's fault is resolved by its handler.
        unsafe { self.cpu.add(offset).read_volatile() }
    }

    pub(super) fn write(&self, offset: usize, value: u8) {
        // SAFETY: as above.
        unsafe { self.cpu.add(offset).write_volatile(value) };
    }

    pub(super) fn touched(&self) -> Vec<u64> {
        let mut out = [0u64; 8];
        let count = unsafe { touched_export(out.as_mut_ptr(), 8) } as usize;
        out[..count].to_vec()
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        finish_export(self.host as u64);
        release_physical_backing(self.hold);
        assert_eq!(unsafe { map(self.cpu.cast(), 1, ptr::null()) }, self.cpu.cast());
        assert_eq!(unsafe { free(1, &self.token) }, 1);
        assert_ne!(unsafe { VirtualFree(self.cpu.cast(), 0, MEM_RELEASE) }, 0);
        assert_ne!(unsafe { VirtualFree(self.copy.cast(), 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_cpu_touch_of_a_guarded_page_sees_what_the_gpu_wrote_to_its_copy() {
    let page = Page::new();
    page.write(0, 0x11);
    assert_eq!(page.guard(), 1);
    assert_eq!(unsafe { page.copy.read() }, 0x11, "the guard fills the copy from the page");
    // The GPU writes the copy only.
    unsafe { page.copy.add(8).write(0x22) };
    assert_eq!(unsafe { page.host.add(8).read() }, 0, "the page itself is stale until a touch");
    assert_eq!(page.read(8), 0x22, "a read sees the GPU's write");
    assert_eq!(page.touched(), [page.host as u64], "the touch is reported");
    assert_eq!(page.touched(), [], "once");
    page.write(16, 0x33);
    assert_eq!(unsafe { page.host.add(16).read() }, 0x33, "a write lands in the page");
    assert_eq!(page.touched(), [page.host as u64], "a write after a read is reported as well");
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 0, "a page the CPU wrote keeps its own bytes");
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_touch_while_the_copy_goes_back_waits_for_it() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(4).write(0x44) };
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 1, "an untouched page needs the copy back");
    let address = page.cpu as usize;
    let reader = std::thread::spawn(move || {
        // SAFETY: the page stays mapped until the test joins this thread.
        unsafe { (address as *const u8).add(4).read_volatile() }
    });
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(!reader.is_finished(), "the touch waits for the copy back");
    // The GPU's copy back, then its fence's event.
    unsafe { page.host.add(4).write(0x44) };
    unsafe { SetEvent(event) };
    assert_eq!(reader.join().unwrap(), 0x44);
    assert_eq!(page.touched(), [], "a touch after the copy went back is not one");
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn an_import_does_not_wait_for_a_copy_going_back() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 1);
    let address = page.cpu as u64;
    let importer = std::thread::spawn(move || {
        let mut runs = [super::super::backing::BackingRun { address: 0, bytes: 0 }; 4];
        let (mut count, mut hold) = (4u32, 0u64);
        // SAFETY: the page stays mapped until the test joins this thread.
        let ok = unsafe {
            super::super::backing::acquire_physical_backing_runs(
                address,
                PAGE as u64,
                runs.as_mut_ptr(),
                &mut count,
                &mut hold,
            )
        };
        (ok, hold)
    });
    std::thread::sleep(std::time::Duration::from_millis(200));
    let finished = importer.is_finished();
    unsafe { SetEvent(event) };
    let (ok, hold) = importer.join().unwrap();
    // The copy back runs behind GPU work that may wait for the importing
    // thread; the import's own claim (`TuxBoxVramClaim`) orders it instead.
    assert!(finished, "an import waited for the copy back");
    assert_eq!(ok, 1);
    release_physical_backing(hold);
    finish_export(page.host as u64);
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_kernel_write_into_a_guarded_page_takes_the_copy_back_first() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.write(0x55) };
    let at = page.cpu as u64 + 100;
    prepare_kernel_write(at, 4);
    let data = [7u8; 4];
    let mut written = 0;
    let ok = unsafe {
        WriteProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            at as _,
            data.as_ptr().cast(),
            4,
            &mut written,
        )
    };
    finish_kernel_write(at, 4);
    assert_ne!(ok, 0, "the kernel write goes through");
    assert_eq!(page.read(100), 7);
    assert_eq!(page.read(0), 0x55, "and the GPU's bytes came in before it");
    assert_eq!(page.touched(), [page.host as u64]);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_whose_guard_ends_is_no_longer_named_touched() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.read(0);
    finish_export(page.host as u64);
    assert_eq!(page.touched(), [], "nothing is left to demote");
    assert_eq!(pending_export(), 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_new_view_of_a_guarded_page_lifts_its_guard() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(3).write(0x66) };
    let second: *mut u8 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x23, 0x2404) }.cast();
    assert_eq!(unsafe { map(second.cast(), 1, &page.token) }, second.cast());
    assert_eq!(unsafe { second.add(3).read_volatile() }, 0x66, "the new view shows the GPU's bytes");
    assert_eq!(page.read(3), 0x66);
    assert_eq!(page.touched(), [page.host as u64]);
    assert_eq!(unsafe { map(second.cast(), 1, ptr::null()) }, second.cast());
    assert_ne!(unsafe { VirtualFree(second.cast(), 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_already_guarded_or_without_a_tile_is_refused() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    assert_eq!(page.guard(), 0, "one guard per page");
    assert_eq!(guard_export(page.cpu as u64, page.copy as u64), 0, "a title view is no tile host");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_host_import_ends_a_copy_and_keeps_the_page_from_another() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    assert_eq!(claim_export(page.cpu as u64 + 4096, 64), 1, "the import reaches a page with a copy");
    assert_eq!(page.touched(), [page.host as u64], "which is reported for its copy to end");
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 1, "the copy goes back: the CPU never touched it");
    finish_export(page.host as u64);
    unsafe { CloseHandle(event) };
    assert_eq!(page.guard(), 0, "a page a host import reaches gets no copy again");
    assert_eq!(claim_export(page.cpu as u64, 64), 0, "a second import changes nothing");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_guarded_view_reports_the_title_protection_and_whether_its_copy_holds_the_bytes() {
    let page = Page::new();
    assert_eq!(protection_export(page.cpu as u64), 0, "no guard, nothing to report");
    assert_eq!(page.guard(), 1);
    assert_eq!(protection_export(page.cpu as u64 + 100), PAGE_READWRITE, "the guard's no-access is not the title's");
    assert_eq!(current_export(page.host as u64), 1);
    page.read(0);
    assert_eq!(protection_export(page.cpu as u64), PAGE_READWRITE, "nor is read-only after a read");
    assert_eq!(current_export(page.host as u64), 1, "a read leaves the copy holding the bytes");
    page.write(0, 1);
    assert_eq!(protection_export(page.cpu as u64), 0, "a write gives the view its own protection back");
    assert_eq!(current_export(page.host as u64), 1, "and the copy takes the write in when asked");
    assert_eq!(unsafe { page.copy.read() }, 1);
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_the_section_watch_protects_keeps_its_watch_under_a_guard() {
    use crate::physical_pages::section_watch::{arm, disarm, is_protected, set_enabled, take_written};
    struct WatchOn;
    impl Drop for WatchOn {
        fn drop(&mut self) {
            set_enabled(false);
        }
    }
    let page = Page::new();
    set_enabled(true);
    let _on = WatchOn;
    assert!(arm(page.token, &[page.cpu as usize]));
    assert_eq!(page.guard(), 1, "a watched page can be guarded");
    unsafe { page.copy.add(8).write(0x22) };
    let written = || {
        let mut seen = Vec::new();
        take_written(|token| seen.push(token));
        seen
    };
    assert_eq!(written(), [], "nothing wrote the page");
    assert_eq!(page.read(8), 0x22, "a read sees the GPU's write");
    assert!(is_protected(page.cpu as usize), "and leaves the view read-only, as the watch had it");
    page.write(16, 0x33);
    assert_eq!(written(), [page.token], "the watch sees the store");
    assert!(is_protected(page.cpu as usize), "and protects the page again");
    assert_eq!(page.read(16), 0x33);
    assert_eq!(page.read(8), 0x22);
    assert_eq!(page.touched(), [page.host as u64], "the touch is reported for the copy to end");
    disarm(page.token);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_copy_is_not_refreshed_while_an_import_may_write_the_page() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(4, 0x10);
    let _ = page.touched();
    // In a read-only aperture, an import gets a writable view of its own,
    // which no guard covers, rather than pinning the title's.
    let read_only = super::super::reservations::Aperture {
        end: page.cpu as usize + PAGE,
        is_cpu: true,
        clustered: false,
        read_only: true,
        cpu_access: true,
        gpu_id: 0,
    };
    let before = super::super::POOL.lock().unwrap().aperture_kinds.insert(page.cpu as usize, read_only);
    assert_eq!(protect(page.cpu as usize, PAGE_READONLY), Some(PAGE_READWRITE));
    let mut runs = [super::super::backing::BackingRun { address: 0, bytes: 0 }; 4];
    let (mut count, mut hold) = (4u32, 0u64);
    let ok = unsafe {
        super::super::backing::acquire_physical_backing_runs(
            page.cpu as u64,
            PAGE as u64,
            runs.as_mut_ptr(),
            &mut count,
            &mut hold,
        )
    };
    assert_eq!(ok, 1);
    assert_ne!(runs[0].address, page.cpu as u64, "the import has a view of its own");
    assert_eq!(refresh_export(page.host as u64, 1), 1, "the copy goes on");
    assert!(!holds_view(page.cpu as usize), "open: the GPU may write the page through the import");
    unsafe { (runs[0].address as *mut u8).add(8).write(0x21) };
    release_physical_backing(hold);
    assert_eq!(refresh_export(page.host as u64, 1), 1, "once the import goes, the copy takes its writes");
    assert!(holds_view(page.cpu as usize), "and the page is guarded again");
    assert_eq!(unsafe { page.copy.add(8).read() }, 0x21);
    assert_eq!(page.read(4), 0x10);
    let _ = page.touched();
    let mut pool = super::super::POOL.lock().unwrap();
    match before {
        Some(aperture) => pool.aperture_kinds.insert(page.cpu as usize, aperture),
        None => pool.aperture_kinds.remove(&(page.cpu as usize)),
    };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_store_the_guard_passed_on_before_a_refresh_is_still_taken() {
    use crate::physical_pages::section_watch::{arm, disarm, set_enabled, take_written};
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD;
    struct WatchOn;
    impl Drop for WatchOn {
        fn drop(&mut self) {
            set_enabled(false);
        }
    }
    let page = Page::new();
    set_enabled(true);
    let _on = WatchOn;
    assert!(arm(page.token, &[page.cpu as usize]));
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    take_written(|_| {});
    let _ = page.touched();
    // The view is read-only for the watch. A store faults, and the guard's
    // handler passes it on, as the page is written; then the copy is
    // refreshed before the watch's handler sees the store.
    assert_eq!(refresh_export(page.host as u64, 1), 1);
    let mut record: EXCEPTION_RECORD = unsafe { core::mem::zeroed() };
    record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
    record.NumberParameters = 2;
    record.ExceptionInformation[0] = 1;
    record.ExceptionInformation[1] = page.cpu as usize + 24;
    let mut info = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: ptr::null_mut() };
    assert_eq!(
        unsafe { super::super::section_watch::fault(&mut info) },
        -1,
        "the store is taken, not passed on to fault the title"
    );
    page.write(24, 0x55);
    assert_eq!(page.read(16), 0x33);
    assert_eq!(page.read(24), 0x55);
    let _ = page.touched();
    take_written(|_| {});
    disarm(page.token);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_store_through_a_watched_view_the_guard_does_not_hold_goes_through() {
    use crate::physical_pages::section_watch::{arm, disarm, set_enabled, take_written};
    struct WatchOn;
    impl Drop for WatchOn {
        fn drop(&mut self) {
            set_enabled(false);
        }
    }
    let page = Page::new();
    // A view in graphics-only address space, which the title's CPU does not
    // reach, so the guard leaves it alone; XMem's own writers can use it.
    let gpu: *mut u8 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x23, 0x2404) }.cast();
    assert!(!gpu.is_null());
    assert_eq!(unsafe { map(gpu.cast(), 1, &page.token) }, gpu.cast());
    let aperture = super::super::reservations::Aperture {
        end: gpu as usize + PAGE,
        is_cpu: false,
        clustered: false,
        read_only: false,
        cpu_access: false,
        gpu_id: 0,
    };
    super::super::POOL.lock().unwrap().aperture_kinds.insert(gpu as usize, aperture);
    set_enabled(true);
    let _on = WatchOn;
    assert!(arm(page.token, &[page.cpu as usize, gpu as usize]));
    assert_eq!(page.guard(), 1);
    unsafe { gpu.add(24).write_volatile(0x44) };
    let mut seen = Vec::new();
    take_written(|token| seen.push(token));
    assert_eq!(seen, [page.token], "the watch saw the store");
    disarm(page.token);
    finish_export(page.host as u64);
    assert_eq!(unsafe { map(gpu.cast(), 1, ptr::null()) }, gpu.cast());
    super::super::POOL.lock().unwrap().aperture_kinds.remove(&(gpu as usize));
    assert_ne!(unsafe { VirtualFree(gpu.cast(), 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn physical_access_takes_the_copy_back_first() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(40).write(0x5a) };
    let mut runs = [super::super::backing::BackingRun { address: 0, bytes: 0 }; 4];
    let (mut count, mut hold) = (4u32, 0u64);
    let ok = unsafe {
        super::super::backing::acquire_physical_access(
            page.cpu as u64,
            PAGE as u64,
            runs.as_mut_ptr(),
            &mut count,
            &mut hold,
        )
    };
    assert_eq!(ok, 1);
    let run = runs[0].address as *mut u8;
    assert_eq!(unsafe { run.add(40).read() }, 0x5a, "the run shows the GPU's bytes");
    unsafe { run.add(41).write(0x6b) };
    release_physical_backing(hold);
    assert_eq!(page.read(41), 0x6b);
    assert_eq!(page.touched(), [page.host as u64], "and the copy ends");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_the_cpu_wrote_gets_its_copy_refreshed_and_guarded_again() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    assert_eq!(refresh_export(page.host as u64, 1), 0, "a page the CPU did not write has nothing to bring in");
    page.write(16, 0x33);
    assert_eq!(page.touched(), [page.host as u64]);
    assert_eq!(refresh_export(page.host as u64, 1), 1);
    assert_eq!(unsafe { page.copy.add(16).read() }, 0x33, "the copy has the CPU's write");
    // The GPU writes the copy again, and a CPU read sees it.
    unsafe { page.copy.add(20).write(0x44) };
    assert_eq!(page.read(20), 0x44, "the page is guarded again");
    assert_eq!(page.touched(), [page.host as u64]);
    // Not while a kernel write may be landing.
    page.write(24, 0x55);
    let _ = page.touched();
    prepare_kernel_write(page.cpu as u64 + 4096, 8);
    assert_eq!(refresh_export(page.host as u64, 1), 1, "the copy goes on");
    assert!(!holds_view(page.cpu as usize), "open while a kernel write may still land");
    let _ = page.touched();
    finish_kernel_write(page.cpu as u64 + 4096, 8);
    assert_eq!(refresh_export(page.host as u64, 1), 1, "and guarded once it has");
    assert!(holds_view(page.cpu as usize));
    assert_eq!(unsafe { page.copy.add(24).read() }, 0x55);
    assert_eq!(page.read(24), 0x55);
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_refresh_keeps_what_the_gpu_wrote_after_the_cpu_wrote_the_page() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    let _ = page.touched();
    // GPU work still running writes the copy after the CPU's write.
    unsafe { page.copy.add(32).write(0x66) };
    assert_eq!(refresh_export(page.host as u64, 1), 1);
    assert_eq!(unsafe { page.copy.add(16).read() }, 0x33, "the copy has the CPU's write");
    assert_eq!(unsafe { page.copy.add(32).read() }, 0x66, "and keeps the GPU's");
    assert_eq!(page.read(32), 0x66);
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_written_too_often_ends_its_copy_so_the_cpu_sees_the_gpu_writes() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    let _ = page.touched();
    // An open page would never see this: its views do not fault.
    unsafe { page.copy.add(32).write(0x66) };
    assert_eq!(refresh_export(page.host as u64, 0), 0, "the copy ends");
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 0);
    assert!(holds_view(page.cpu as usize), "guarded until the GPU is done with the copy");
    unsafe { page.copy.add(48).write(0x77) };
    unsafe { SetEvent(event) };
    finish_export(page.host as u64);
    assert_eq!(page.read(32), 0x66, "the CPU sees the GPU's writes");
    assert_eq!(page.read(48), 0x77);
    assert_eq!(page.read(16), 0x33, "and keeps its own");
    assert_eq!(page.touched(), []);
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_left_open_takes_the_cpu_writes_in_before_every_batch() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    assert_eq!(page.touched(), [page.host as u64]);
    // A writer no guard covers keeps the page open, even when asked to end
    // its copy, which needs the page guarded.
    prepare_kernel_write(page.cpu as u64 + 4096, 8);
    assert_eq!(refresh_export(page.host as u64, 0), 1, "the copy goes on");
    assert!(!holds_view(page.cpu as usize), "the page stays open");
    assert_eq!(unsafe { page.copy.add(16).read() }, 0x33, "the copy has the CPU's write");
    assert_eq!(page.touched(), [page.host as u64], "an open page is brought in before every batch");
    unsafe { page.copy.add(32).write(0x66) };
    page.write(40, 0x44);
    assert_eq!(refresh_export(page.host as u64, 0), 1);
    assert_eq!(unsafe { page.copy.add(40).read() }, 0x44, "a later CPU write, with no fault, goes in too");
    assert_eq!(unsafe { page.copy.add(32).read() }, 0x66, "the GPU's write stays");
    assert_eq!(unsafe { page.copy.add(16).read() }, 0x33);
    page.write(48, 0x55);
    assert_eq!(current_export(page.host as u64), 1, "a read of the copy brings the CPU's writes in first");
    assert_eq!(unsafe { page.copy.add(48).read() }, 0x55);
    let _ = page.touched();
    finish_kernel_write(page.cpu as u64 + 4096, 8);
    assert_eq!(refresh_export(page.host as u64, 1), 1);
    assert!(holds_view(page.cpu as usize), "guarded again when asked");
    assert_eq!(page.read(32), 0x66);
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_a_host_import_reaches_is_not_kept() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    let _ = page.touched();
    assert_eq!(claim_export(page.cpu as u64, PAGE as u64), 1);
    assert_eq!(refresh_export(page.host as u64, 0), 0, "the import reads the page in host memory");
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_copy_the_cpu_wrote_keeps_the_gpu_writes_when_it_ends() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    let _ = page.touched();
    unsafe { page.copy.add(32).write(0x66) };
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 0, "no GPU copy back over the CPU's write");
    let address = page.cpu as usize;
    let reader = std::thread::spawn(move || {
        // SAFETY: the page stays mapped until the test joins this thread.
        unsafe { (address as *const u8).add(32).read_volatile() }
    });
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(!reader.is_finished(), "a touch waits until the GPU is done with the copy");
    // GPU work queued before the end still writes the copy.
    unsafe { page.copy.add(48).write(0x77) };
    unsafe { SetEvent(event) };
    assert_eq!(reader.join().unwrap(), 0x66, "the GPU's write before the end");
    assert_eq!(page.read(48), 0x77, "and the one after it");
    assert_eq!(page.read(16), 0x33, "the CPU's write stays");
    assert_eq!(page.touched(), [], "the end was no touch");
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn an_ended_copy_the_cpu_wrote_is_merged_when_it_finishes_untouched() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    page.write(16, 0x33);
    let _ = page.touched();
    unsafe { page.copy.add(32).write(0x66) };
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 0);
    unsafe { SetEvent(event) };
    finish_export(page.host as u64);
    assert_eq!(unsafe { page.host.add(32).read() }, 0x66, "the page has the GPU's write");
    assert_eq!(page.read(16), 0x33);
    assert_eq!(page.touched(), []);
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_copy_is_not_refreshed_while_physical_access_may_write_the_page() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    let mut runs = [super::super::backing::BackingRun { address: 0, bytes: 0 }; 4];
    let (mut count, mut hold) = (4u32, 0u64);
    let ok = unsafe {
        super::super::backing::acquire_physical_access(
            page.cpu as u64,
            PAGE as u64,
            runs.as_mut_ptr(),
            &mut count,
            &mut hold,
        )
    };
    assert_eq!(ok, 1);
    assert_eq!(page.touched(), [page.host as u64]);
    assert_eq!(refresh_export(page.host as u64, 1), 1, "the copy goes on");
    assert!(!holds_view(page.cpu as usize), "open: the caller may still write through the runs");
    unsafe { (runs[0].address as *mut u8).add(8).write(0x21) };
    release_physical_backing(hold);
    assert_eq!(refresh_export(page.host as u64, 1), 1, "once the hold goes, the copy takes the write");
    assert!(holds_view(page.cpu as usize));
    assert_eq!(unsafe { page.copy.add(8).read() }, 0x21);
    assert_eq!(page.read(8), 0x21);
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_file_read_into_a_guarded_page_lands() {
    use std::io::Write;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    let path = std::env::temp_dir().join(format!("tuxbox-vram-guard-read-{}", std::process::id()));
    std::fs::File::create(&path).unwrap().write_all(&[0x5a; 32]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(16).write(0x66) };
    let mut read = 0u32;
    // The title reads files into its own memory this way, and retries for as
    // long as the read fails with an error it does not expect.
    let ok = unsafe { ReadFile(file.as_raw_handle(), page.cpu.add(64).cast(), 32, &mut read, ptr::null_mut()) };
    let error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    drop(file);
    let _ = std::fs::remove_file(&path);
    assert!(ok != 0 && read == 32, "the read failed with error {error}");
    assert_eq!(page.read(64), 0x5a);
    assert_eq!(page.read(95), 0x5a);
    assert_eq!(page.read(16), 0x66, "and the page keeps what the GPU wrote");
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_file_write_from_a_guarded_page_writes_what_the_gpu_wrote() {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::WriteFile;
    let path = std::env::temp_dir().join(format!("tuxbox-vram-guard-write-{}", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { core::ptr::write_bytes(page.copy.add(64), 0x6b, 32) };
    let mut written = 0u32;
    let ok = unsafe { WriteFile(file.as_raw_handle(), page.cpu.add(64).cast(), 32, &mut written, ptr::null_mut()) };
    let error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    drop(file);
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(ok != 0 && written == 32, "the write failed with error {error}");
    assert_eq!(bytes, [0x6b; 32], "the file has the copy's bytes");
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_pending_file_read_leaves_the_page_to_its_callers_own_kernel_write() {
    use std::io::Write;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError};
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, ReadFile};
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    let path = std::env::temp_dir().join(format!("tuxbox-vram-guard-pending-{}", std::process::id()));
    std::fs::File::create(&path).unwrap().write_all(&[0x3c; 32]).unwrap();
    let file = std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_OVERLAPPED).open(&path).unwrap();
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    // As xcrdapi does: the caller opens its destination until the read lands.
    let at = page.cpu as u64 + 64;
    prepare_kernel_write(at, 32);
    let mut overlapped: OVERLAPPED = unsafe { core::mem::zeroed() };
    overlapped.hEvent = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    let mut read = 0u32;
    let ok = unsafe { ReadFile(file.as_raw_handle(), page.cpu.add(64).cast(), 32, &mut read, &mut overlapped) };
    let pended = ok == 0 && unsafe { GetLastError() } == ERROR_IO_PENDING;
    if pended {
        assert_ne!(unsafe { GetOverlappedResult(file.as_raw_handle(), &overlapped, &mut read, 1) }, 0);
    }
    finish_kernel_write(at, 32);
    unsafe { CloseHandle(overlapped.hEvent) };
    drop(file);
    let _ = std::fs::remove_file(&path);
    assert!(pended, "the read went pending, which this test is about");
    assert_eq!(read, 32);
    assert_eq!(page.read(64), 0x3c);
    let _ = page.touched();
    assert_eq!(refresh_export(page.host as u64, 1), 1);
    assert!(holds_view(page.cpu as usize), "no kernel write is left counted, so the page is guarded again");
    let _ = page.touched();
}

/// Whether this checkout has the unix library homes need (`build.py xmem`).
fn homes_possible() -> bool {
    let possible = crate::unix_calls::calls().is_some();
    if !possible {
        eprintln!("no unix library (build.py xmem builds it); not run");
    }
    possible
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_home_page_is_its_copy_at_the_title_address_with_no_touches() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    page.write(0, 0x11);
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2, "one view and no other writer");
    assert_eq!(page.read(0), 0x11, "the copy, filled from the page, is at the title address");
    page.write(8, 0x22);
    assert_eq!(page.touched(), [], "the CPU reaches the copy itself: no guard, no touch");
    assert_eq!(unsafe { page.host.add(8).read() }, 0, "the host page is not written");
    // The copy goes: the page leaves its home, guarded, and needs the copy back.
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert_eq!(demote_export(page.host as u64, event), 1);
    assert_eq!(unsafe { page.copy.add(8).read() }, 0x22, "the CPU's write is in the copy, back in its heap");
    let address = page.cpu as usize;
    let reader = std::thread::spawn(move || {
        // SAFETY: the page stays mapped until the test joins this thread.
        unsafe { (address as *const u8).add(8).read_volatile() }
    });
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(!reader.is_finished(), "the title view is guarded until the copy comes back");
    // The GPU's copy back, then its fence's event.
    unsafe { core::ptr::copy_nonoverlapping(page.copy, page.host, PAGE) };
    unsafe { SetEvent(event) };
    assert_eq!(reader.join().unwrap(), 0x22);
    unsafe { CloseHandle(event) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn unmapping_a_home_page_sends_it_home_first() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    page.write(0, 0x33);
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(16, 0x44);
    assert_eq!(unsafe { map(page.cpu.cast(), 1, ptr::null()) }, page.cpu.cast(), "the view unmaps");
    assert_eq!(unsafe { page.copy.add(16).read() }, 0x44, "the copy is back in its heap, with the CPU's write");
    assert_eq!(page.touched(), [page.host as u64], "the D3D12 layer hears to end the copy");
    // Mapped again, the page shows the copy's bytes.
    assert_eq!(unsafe { map(page.cpu.cast(), 1, &page.token) }, page.cpu.cast());
    assert_eq!(page.read(16), 0x44);
    assert_eq!(page.read(0), 0x33);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn the_end_of_a_home_page_puts_its_bytes_in_the_page() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(24, 0x55);
    finish_export(page.host as u64);
    assert_eq!(unsafe { page.host.add(24).read() }, 0x55, "no copy back: the page takes the copy's bytes");
    assert_eq!(page.read(24), 0x55, "the view is the page's own again");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_home_copy_is_reached_at_the_title_address() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::address_export(page.host as u64), 0, "no copy yet");
    assert_eq!(page.guard(), 1);
    assert_eq!(home::address_export(page.host as u64), page.copy as u64, "a guarded copy is in its heap");
    finish_export(page.host as u64);
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    assert_eq!(home::address_export(page.host as u64), page.cpu as u64, "a home copy is at the title's address");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_write_by_token_into_a_home_page_reaches_the_title() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(0, 0x66);
    let data = [0x77u8; 4];
    let token = page.token;
    assert_eq!(unsafe { crate::physical_pages::write_pages(&token, 1, 32, data.as_ptr(), data.len()) }, 1);
    assert_eq!(page.read(32), 0x77, "the title sees what was written by token");
    assert_eq!(page.read(0), 0x66, "and keeps what it wrote while home");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn physical_access_to_a_home_page_sees_and_keeps_its_bytes() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(40, 0x5a);
    let mut runs = [super::super::backing::BackingRun { address: 0, bytes: 0 }; 4];
    let (mut count, mut hold) = (4u32, 0u64);
    let ok = unsafe {
        super::super::backing::acquire_physical_access(
            page.cpu as u64,
            PAGE as u64,
            runs.as_mut_ptr(),
            &mut count,
            &mut hold,
        )
    };
    assert_eq!(ok, 1);
    let run = runs[0].address as *mut u8;
    assert_eq!(unsafe { run.add(40).read() }, 0x5a, "the run shows what the title wrote while home");
    unsafe { run.add(41).write(0x6b) };
    release_physical_backing(hold);
    assert_eq!(page.read(41), 0x6b, "the title sees what was written through the run");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_new_view_of_a_guarded_page_is_filled_with_the_copys_bytes() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(48).write(0x3d) };
    let mut out = vec![0u8; PAGE];
    let pool = super::super::POOL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { pool.populate_page_bytes(page.token, out.as_mut_ptr(), true) }.unwrap();
    drop(pool);
    assert_eq!(out[48], 0x3d, "what the GPU wrote to the copy");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_new_view_of_a_home_page_is_filled_with_what_the_title_wrote() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(50, 0x99);
    let mut out = vec![0u8; PAGE];
    let pool = super::super::POOL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { pool.populate_page_bytes(page.token, out.as_mut_ptr(), true) }.unwrap();
    drop(pool);
    assert_eq!(out[50], 0x99, "the title's write, which only the copy held");
    assert_eq!(page.read(50), 0x99);
}

/// Whether `page` is at home: its copy is what the title's address shows.
fn at_home(page: &Page) -> bool {
    home::address_export(page.host as u64) == page.cpu as u64
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_write_by_token_lands_in_a_home_page_and_keeps_it_home() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    let data = [0x42u8; 8];
    let token = page.token;
    assert_eq!(unsafe { crate::physical_pages::write_pages(&token, 1, PAGE - 4, data.as_ptr(), 4) }, 1);
    assert!(at_home(&page), "the write went to the copy at the title's address");
    assert_eq!(page.read(PAGE - 1), 0x42);
    assert_eq!(page.touched(), [], "nothing for the D3D12 layer to bring in");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn kernel_access_at_the_title_address_keeps_a_home() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(12, 0x21);
    prepare_kernel_read(page.cpu as u64, 64);
    prepare_kernel_write(page.cpu as u64, 64);
    // A kernel write lands at the title's address, in the copy.
    let data = [0x31u8; 4];
    let mut written = 0usize;
    let wrote = unsafe {
        WriteProcessMemory(GetCurrentProcess(), page.cpu.add(16).cast(), data.as_ptr().cast(), 4, &mut written)
    };
    finish_kernel_write(page.cpu as u64, 64);
    assert_ne!(wrote, 0);
    assert!(at_home(&page), "the kernel reached the copy where the title sees it");
    assert_eq!((page.read(12), page.read(16)), (0x21, 0x31));
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_kernel_write_through_xmems_view_sends_a_home_page_home_and_a_refresh_brings_it_back() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    page.write(20, 0x5e);
    // XMem's own view shows the page, not the copy: the page leaves its home first.
    prepare_kernel_write(page.host as u64, 64);
    finish_kernel_write(page.host as u64, 64);
    assert!(!at_home(&page));
    assert_eq!(unsafe { page.host.add(20).read() }, 0x5e, "the copy's bytes came into the page");
    assert_eq!(page.touched(), [page.host as u64]);
    // The D3D12 layer refreshes the copy: guarded again, the page goes home again.
    assert_eq!(refresh_export(page.host as u64, 1), 1);
    assert!(at_home(&page), "a page guarded again goes back home");
    assert_eq!(page.read(20), 0x5e);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn the_copy_is_read_and_written_where_it_is_under_the_lock() {
    let page = Page::new();
    let mut byte = [0u8; 1];
    assert_eq!(unsafe { home::copy_access_export(page.host as u64, 0, byte.as_mut_ptr(), 1, 0) }, 0, "no copy yet");
    assert_eq!(page.guard(), 1);
    let mut data = [0x6au8; 2];
    assert_eq!(unsafe { home::copy_access_export(page.host as u64, 30, data.as_mut_ptr(), 2, 1) }, 1, "in its heap");
    assert_eq!(unsafe { page.copy.add(31).read() }, 0x6a);
    assert_eq!(unsafe { home::copy_access_export(page.host as u64, 31, byte.as_mut_ptr(), 1, 0) }, 1);
    assert_eq!(byte, [0x6a]);
    if !homes_possible() {
        return;
    }
    finish_export(page.host as u64);
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    // A home copy is written at the title's address, whatever the title's protection.
    assert_eq!(protect(page.cpu as usize, PAGE_READONLY), Some(PAGE_READWRITE));
    let mut data = [0x7bu8; 1];
    assert_eq!(unsafe { home::copy_access_export(page.host as u64, 40, data.as_mut_ptr(), 1, 1) }, 2, "at home");
    assert_eq!(page.read(40), 0x7b);
    assert!(at_home(&page));
    let mut info = unsafe { core::mem::zeroed::<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>() };
    unsafe { windows_sys::Win32::System::Memory::VirtualQuery(page.cpu.cast(), &mut info, size_of_val(&info)) };
    assert_eq!(info.Protect, PAGE_READONLY, "the title's protection is back");
    assert_eq!(unsafe { home::copy_access_export(page.host as u64, 40, byte.as_mut_ptr(), 1, 0) }, 2);
    assert_eq!(byte, [0x7b]);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_write_by_token_into_a_guarded_page_keeps_what_the_gpu_wrote() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(40).write(0x5a) };
    let data = [0x77u8; 4];
    let token = page.token;
    assert_eq!(unsafe { crate::physical_pages::write_pages(&token, 1, 32, data.as_ptr(), data.len()) }, 1);
    assert_eq!((page.read(32), page.read(40)), (0x77, 0x5a));
    assert_eq!(page.touched(), [page.host as u64], "the copy takes the write before the next batch");
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_single_run_import_of_a_home_page_sends_it_home_first() {
    if !homes_possible() {
        return;
    }
    let page = Page::new();
    page.write(0, 0x55);
    assert_eq!(home::home_export(page.host as u64, page.copy as u64), 2);
    assert!(at_home(&page));
    // The D3D12 layer's host import: its claim, then the backing it imports.
    // Imported at home, the title's address would be the copy's mapping of
    // video memory, which the GPU cannot read through a host import.
    claim_export(page.cpu as u64, PAGE as u64);
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(
        unsafe {
            super::super::backing::acquire_physical_backing(page.cpu as u64, PAGE as u64, &mut backing, &mut hold)
        },
        1
    );
    let home = at_home(&page);
    release_physical_backing(hold);
    assert!(!home, "the page left its home before its backing went to an import");
    let _ = page.touched();
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_single_run_import_of_a_guarded_page_opens_it_with_the_copys_bytes_first() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(40).write(0x5a) };
    // The D3D12 layer's host import: its claim, then the backing it imports.
    // Imported while guarded, the title's address is a view with no access,
    // and the GPU read zeros through the import (run 452: a constant buffer
    // whose loop count came back 0, then a hang).
    claim_export(page.cpu as u64, PAGE as u64);
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(
        unsafe {
            super::super::backing::acquire_physical_backing(page.cpu as u64, PAGE as u64, &mut backing, &mut hold)
        },
        1
    );
    let mut info = unsafe { core::mem::zeroed::<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>() };
    unsafe { windows_sys::Win32::System::Memory::VirtualQuery(page.cpu.cast(), &mut info, size_of_val(&info)) };
    let brought = unsafe { page.host.add(40).read_volatile() };
    release_physical_backing(hold);
    assert_ne!(info.Protect, windows_sys::Win32::System::Memory::PAGE_NOACCESS, "the import's view is open");
    assert_eq!(brought, 0x5a, "the page holds what the GPU wrote to its copy");
    let _ = page.touched();
}

#[test]
fn cache_line_flushes_are_told_from_other_instructions() {
    use super::flush::flush_len;
    // clwb [rax], clflushopt [rcx], clflush [rax], each with what follows.
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x30, 0x90]), Some(4));
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x39, 0x90]), Some(4));
    assert_eq!(flush_len(&[0x0f, 0xae, 0x38, 0x90]), Some(3));
    // REX, SIB, displacements and RIP-relative operands.
    assert_eq!(flush_len(&[0x66, 0x41, 0x0f, 0xae, 0x30]), Some(5));
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x34, 0x24]), Some(5));
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x70, 0x40]), Some(5));
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0xb0, 1, 2, 3, 4]), Some(8));
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x35, 1, 2, 3, 4]), Some(8));
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x34, 0x25, 1, 2, 3, 4]), Some(9));
    // xsaveopt [rax] stores; mfence and sfence have no memory operand; a load is a load.
    assert_eq!(flush_len(&[0x0f, 0xae, 0x30]), None);
    assert_eq!(flush_len(&[0x0f, 0xae, 0xf0]), None);
    assert_eq!(flush_len(&[0x0f, 0xae, 0xf8]), None);
    assert_eq!(flush_len(&[0x8b, 0x00]), None);
    // Cut short by the end of the code page.
    assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0xb0, 1, 2]), None);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_cache_line_flush_of_a_guarded_page_keeps_its_copy() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    let before = super::flush::skipped();
    let line = unsafe { page.cpu.add(256) };
    // SAFETY: each instruction only writes back the line at `line`, inside the
    // mapped page; its guard's fault is resolved by the handler.
    unsafe {
        core::arch::asm!("clwb [{0}]", in(reg) line, options(nostack));
        core::arch::asm!("clflushopt [{0}]", in(reg) line, options(nostack));
        core::arch::asm!("clflush [{0}]", in(reg) line, options(nostack));
    }
    assert_eq!(super::flush::skipped() - before, 3, "each flush faulted and was stepped over");
    assert_eq!(page.touched(), [], "a flush is not a touch");
    // The copy still holds the page: a real read afterwards sees what the GPU wrote.
    unsafe { page.copy.add(256).write(0x5a) };
    assert_eq!(page.read(256), 0x5a, "the page was still guarded");
    assert_eq!(page.touched(), [page.host as u64]);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_the_cpu_read_is_guarded_again_and_keeps_the_gpu_writes() {
    let page = Page::new();
    let protection = || {
        let mut info = unsafe { core::mem::zeroed::<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>() };
        unsafe { windows_sys::Win32::System::Memory::VirtualQuery(page.cpu.cast(), &mut info, size_of_val(&info)) };
        info.Protect
    };
    let open = protection();
    assert_eq!(page.guard(), 1);
    unsafe { page.copy.add(8).write(0x22) };
    assert_eq!(page.read(8), 0x22, "a read sees the GPU's write");
    assert_eq!(page.touched(), [page.host as u64]);
    // GPU work still running writes the copy after the read.
    unsafe { page.copy.add(40).write(0x66) };
    assert_eq!(refresh_export(page.host as u64, 1), 1, "a read page keeps its copy");
    assert!(holds_view(page.cpu as usize), "and is guarded again");
    assert_eq!(unsafe { page.copy.add(40).read() }, 0x66, "nothing is brought in over the GPU's write");
    unsafe { page.copy.add(8).write(0x33) };
    assert_eq!(page.read(8), 0x33, "the next read sees the GPU's later write");
    assert_eq!(page.read(40), 0x66);
    assert_eq!(page.touched(), [page.host as u64]);
    // A write after the read still works, and the view gets its own protection back.
    page.write(16, 0x44);
    assert_eq!(protection(), open, "the view has the protection it had before any guard");
    let _ = page.touched();
}

/// The title maps a guarded page at a second address (runs 593–594: 830 pages
/// under the heaviest compute shaders lost their copies this way during
/// loading, and the full budget never gave them back). The copy stays, and
/// the new view is guarded like the first.
#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_guarded_page_mapped_again_keeps_its_copy_and_guards_the_new_view() {
    let page = Page::new();
    assert_eq!(page.guard(), 1);
    // The GPU writes the copy only.
    unsafe { page.copy.add(8).write(0x22) };
    let second: *mut u8 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x23, 0x2404) }.cast();
    assert!(!second.is_null());
    assert_eq!(unsafe { map(second.cast(), 1, &page.token) }, second.cast());
    assert_eq!(page.touched(), [], "a new view is not a touch");
    assert_eq!(unsafe { page.host.add(8).read() }, 0, "the copy was not brought back");
    // SAFETY: inside the mapped view; the guard's fault brings the copy's bytes in.
    assert_eq!(unsafe { second.add(8).read_volatile() }, 0x22, "a read through the new view sees the GPU's write");
    assert_eq!(page.touched(), [page.host as u64], "and is a touch");
    assert_eq!(unsafe { map(second.cast(), 1, ptr::null()) }, second.cast());
    assert_ne!(unsafe { VirtualFree(second.cast(), 0, MEM_RELEASE) }, 0);
}
