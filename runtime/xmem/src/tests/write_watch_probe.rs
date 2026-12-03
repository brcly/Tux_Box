//! Does `MEM_WRITE_WATCH` work on the placeholder-replaced private views XMem
//! maps physical pages with, and what does it cost? Run with
//! `--ignored --nocapture write_watch_probe`; the answers decide how placed
//! textures can learn that the title wrote them.
use super::{PAGE, reserve};
use core::{ffi::c_void, ptr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use windows_sys::Win32::Foundation::{
    CloseHandle, EXCEPTION_ACCESS_VIOLATION, GENERIC_READ, GENERIC_WRITE, GetLastError, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    CREATE_ALWAYS, CreateFileW, DeleteFileW, FILE_ATTRIBUTE_TEMPORARY, ReadFile, WriteFile,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    PAGE_READONLY, PAGE_READWRITE, ResetWriteWatch, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::SystemServices::MEM_WRITE_WATCH;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const HOST_PAGE: usize = 4096;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// Pages GetWriteWatch reports in `base..base + bytes`, optionally resetting.
fn dirty(base: *mut c_void, bytes: usize, reset: bool) -> Option<Vec<usize>> {
    let mut pages = vec![ptr::null_mut(); bytes / HOST_PAGE];
    scan(base, bytes, reset, &mut pages).map(|found| found.iter().map(|&page| page.addr() - base.addr()).collect())
}

/// One GetWriteWatch call into a caller's buffer, so that timing it leaves out the allocation.
fn scan(base: *mut c_void, bytes: usize, reset: bool, pages: &mut [*mut c_void]) -> Option<&[*mut c_void]> {
    let mut count = pages.len().min(bytes / HOST_PAGE);
    let mut granularity = 0u32;
    let flags = if reset { WRITE_WATCH_FLAG_RESET } else { 0 };
    // SAFETY: `pages` holds `count` slots.
    let status = unsafe { GetWriteWatch(flags, base, bytes, pages.as_mut_ptr(), &mut count, &mut granularity) };
    (status == 0).then(|| &pages[..count])
}

fn touch(base: *mut c_void, pages: impl Iterator<Item = usize>) {
    for page in pages {
        // SAFETY: callers pass committed writable pages of `base`.
        unsafe { base.cast::<u8>().add(page * HOST_PAGE).write_volatile(1) };
    }
}

/// A private view replacing a placeholder, as `map_private_range_protect`
/// makes one, but with `MEM_WRITE_WATCH`.
fn replaced_view(bytes: usize) -> (*mut c_void, Result<*mut c_void, u32>) {
    let placeholder = reserve(ptr::null(), bytes);
    assert!(!placeholder.is_null());
    // SAFETY: `placeholder` is a fresh placeholder of `bytes`.
    let view = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            placeholder,
            bytes,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            ptr::null_mut(),
            0,
        )
    };
    (placeholder, if view.is_null() { Err(unsafe { GetLastError() }) } else { Ok(view) })
}

fn release(base: *mut c_void) {
    // SAFETY: the tests own these allocations.
    unsafe { VirtualFree(base, 0, MEM_RELEASE) };
}

fn replaced_placeholder_view() -> bool {
    let (placeholder, view) = replaced_view(4 * PAGE);
    match view {
        Ok(view) => {
            let before = dirty(view, 4 * PAGE, true);
            touch(view, [3, 40].into_iter());
            let after = dirty(view, 4 * PAGE, true);
            println!(
                "placeholder replaced with MEM_WRITE_WATCH: accepted; GetWriteWatch before writes {:?}, after writing pages 3 and 40 {:?}",
                before.map(|pages| pages.len()),
                after,
            );
            // Back to a placeholder, as XMem unmaps a private view, then gone.
            let kept = unsafe { VirtualFree(view, 4 * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0;
            println!("  release preserving the placeholder: {}", if kept { "ok" } else { "refused" });
            release(placeholder);
            true
        }
        Err(error) => {
            println!("placeholder replaced with MEM_WRITE_WATCH: refused, error {error}");
            release(placeholder);
            false
        }
    }
}

fn plain_watch_at_released_placeholder() {
    let placeholder = reserve(ptr::null(), 4 * PAGE);
    release(placeholder);
    // SAFETY: the address was just released; another thread could take it, which only fails the probe.
    let view =
        unsafe { VirtualAlloc(placeholder, 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
    if view.is_null() {
        println!("plain MEM_WRITE_WATCH at a released placeholder: refused, error {}", unsafe { GetLastError() });
        return;
    }
    touch(view, [1].into_iter());
    println!(
        "plain MEM_WRITE_WATCH at a released placeholder: accepted at the same address: {}; dirty after one write {:?}",
        view == placeholder,
        dirty(view, 4 * PAGE, true),
    );
    release(view);
}

fn microseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

fn scan_cost(view: *mut c_void, bytes: usize) {
    let pages = bytes / HOST_PAGE;
    let mut buffer = vec![ptr::null_mut(); pages];
    for written in [0usize, 16, 4096] {
        let mut total = 0.0;
        const ROUNDS: usize = 8;
        for _ in 0..ROUNDS {
            dirty(view, bytes, true).unwrap();
            touch(view, (0..written).map(|i| i * (pages / written.max(1))));
            let start = Instant::now();
            let found = scan(view, bytes, true, &mut buffer).unwrap().len();
            total += microseconds(start);
            assert_eq!(found, written);
        }
        println!(
            "  GetWriteWatch with reset over {} MiB, {written} dirty pages: {:.1} us",
            bytes >> 20,
            total / ROUNDS as f64
        );
    }
    // The fixed cost of one call, as a scan per private span would pay it.
    const CALLS: usize = 1000;
    let start = Instant::now();
    for call in 0..CALLS {
        let at = unsafe { view.cast::<u8>().add(call * PAGE % bytes) }.cast();
        scan(at, PAGE, true, &mut buffer).unwrap();
    }
    println!("  GetWriteWatch with reset over one 64 KiB page: {:.2} us per call", microseconds(start) / CALLS as f64);
    // Reset alone, as a scan that found nothing would not need it.
    touch(view, (0..16).map(|i| i * 1000));
    let start = Instant::now();
    unsafe { ResetWriteWatch(view, bytes) };
    println!("  ResetWriteWatch over {} MiB with 16 dirty pages: {:.1} us", bytes >> 20, microseconds(start));
}

fn first_write_cost(view: *mut c_void, bytes: usize) {
    let pages = (bytes / HOST_PAGE).min(16384);
    dirty(view, bytes, true).unwrap();
    let start = Instant::now();
    touch(view, 0..pages);
    let watched = microseconds(start) / pages as f64;
    let start = Instant::now();
    touch(view, 0..pages);
    let again = microseconds(start) / pages as f64;
    println!("  first write to a watched page: {watched:.3} us; a second write: {again:.3} us");
}

static OPENED: AtomicUsize = AtomicUsize::new(0);
static PROTECTED: AtomicUsize = AtomicUsize::new(0);
static PROTECTED_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn open_on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
    let record = unsafe { &*(*info).ExceptionRecord };
    let base = PROTECTED.load(Ordering::Acquire);
    let at = record.ExceptionInformation[1];
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.ExceptionInformation[0] != 1
        || !(base..base + PROTECTED_BYTES.load(Ordering::Acquire)).contains(&at)
    {
        return 0;
    }
    let mut old = 0;
    unsafe { VirtualProtect((at & !(HOST_PAGE - 1)) as _, HOST_PAGE, PAGE_READWRITE, &mut old) };
    OPENED.fetch_add(1, Ordering::AcqRel);
    -1
}

fn read_only_fault_cost() {
    const PAGES: usize = 2048;
    let bytes = PAGES * HOST_PAGE;
    let base = unsafe { VirtualAlloc(ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!base.is_null());
    touch(base, 0..PAGES);
    let mut old = 0;
    unsafe { VirtualProtect(base, bytes, PAGE_READONLY, &mut old) };
    PROTECTED.store(base.addr(), Ordering::Release);
    PROTECTED_BYTES.store(bytes, Ordering::Release);
    let handler = unsafe { AddVectoredExceptionHandler(1, Some(open_on_write)) };
    assert!(!handler.is_null());
    OPENED.store(0, Ordering::Release);
    let start = Instant::now();
    touch(base, 0..PAGES);
    let each = microseconds(start) / PAGES as f64;
    unsafe { RemoveVectoredExceptionHandler(handler) };
    PROTECTED_BYTES.store(0, Ordering::Release);
    println!(
        "write to a PAGE_READONLY page opened by a vectored handler: {each:.2} us per page ({} faults)",
        OPENED.load(Ordering::Acquire)
    );
    release(base);
}

/// ReadFile straight into a page: does it succeed, and is the page reported?
fn file_read_into(view: *mut c_void, what: &str, watched: bool) {
    let name: Vec<u16> = "tuxbox-write-watch-probe.bin\0".encode_utf16().collect();
    let file = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            ptr::null(),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_TEMPORARY,
            ptr::null_mut(),
        )
    };
    assert_ne!(file, INVALID_HANDLE_VALUE);
    let data = vec![0x5au8; 2 * HOST_PAGE];
    let mut moved = 0u32;
    assert_ne!(unsafe { WriteFile(file, data.as_ptr(), data.len() as u32, &mut moved, ptr::null_mut()) }, 0);
    unsafe { CloseHandle(file) };
    let file = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ,
            0,
            ptr::null(),
            windows_sys::Win32::Storage::FileSystem::OPEN_EXISTING,
            0,
            ptr::null_mut(),
        )
    };
    if watched {
        dirty(view, PAGE, true).unwrap();
    }
    let ok = unsafe { ReadFile(file, view.cast(), data.len() as u32, &mut moved, ptr::null_mut()) } != 0;
    let error = unsafe { GetLastError() };
    unsafe { CloseHandle(file) };
    unsafe { DeleteFileW(name.as_ptr()) };
    let reported =
        if watched { format!("; reported dirty pages {:?}", dirty(view, PAGE, true)) } else { String::new() };
    println!(
        "ReadFile into {what}: {}{reported}",
        if ok { format!("ok, {moved} bytes") } else { format!("failed, error {error}") }
    );
}

#[test]
#[ignore]
fn write_watch_probe() {
    let replaced = replaced_placeholder_view();
    plain_watch_at_released_placeholder();
    let bytes = 1 << 30;
    let (placeholder, view) = if replaced {
        replaced_view(bytes)
    } else {
        let view =
            unsafe { VirtualAlloc(ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        (view, Ok(view))
    };
    let view = view.expect("a 1 GiB watched view");
    println!("costs on a 1 GiB {} view:", if replaced { "placeholder-replaced" } else { "plain watched" });
    // Commit every host page once, so later writes measure the watch only.
    touch(view, 0..bytes / HOST_PAGE);
    scan_cost(view, bytes);
    first_write_cost(view, bytes);
    file_read_into(view, "a watched page", true);
    release(if replaced { view } else { placeholder });
    read_only_fault_cost();
    let base = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let mut old = 0;
    unsafe { VirtualProtect(base, PAGE, PAGE_READONLY, &mut old) };
    file_read_into(base, "a PAGE_READONLY page", false);
    release(base);
}
