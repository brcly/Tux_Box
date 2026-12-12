//! Crash-diagnostic history page. Games see a read-only view of eight
//! half-second snapshots, most recent first.
use core::{ffi::c_void, ptr};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicPtr, AtomicU64, Ordering};
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HINSTANCE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
    UnmapViewOfFile,
};
use windows_sys::Win32::System::SystemServices::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH};
use windows_sys::Win32::System::Threading::{
    CloseThreadpoolTimer, CreateThreadpoolTimer, PTP_CALLBACK_INSTANCE, PTP_TIMER, SetThreadpoolTimer,
    WaitForThreadpoolTimerCallbacks,
};

#[unsafe(export_name = "XMemHistoryData")]
static VIEW: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static WRITER: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static TIMER: AtomicIsize = AtomicIsize::new(0);
static UPDATING: AtomicBool = AtomicBool::new(false);

// The timer can overlap DLL teardown. Skip the sample if a title allocation is in progress.
/// The history timer's callback.
///
/// # Safety
///
/// `context` must be the history page's write view, mapped while the timer
/// runs.
unsafe extern "system" fn sample(_: PTP_CALLBACK_INSTANCE, context: *mut c_void, _: PTP_TIMER) {
    if UPDATING.swap(true, Ordering::Acquire) {
        return;
    }
    let Some(snapshot) = crate::title_memory::history_snapshot() else {
        UPDATING.store(false, Ordering::Release);
        return;
    };
    let mut latest = [0u64; 15];
    latest[0] = snapshot.limit;
    latest[1] = snapshot.used;
    latest[5] = snapshot.gpu_limit;
    latest[6] = snapshot.gpu_used;
    latest[11] = snapshot.peak;
    latest[4] = u64::from(snapshot.physical_pages) << 32;
    // Both file views address the same zero-initialized page. Store whole
    // words so a guest sampling between ticks can read each counter intact.
    // SAFETY: `context` is the 4 KiB write view `start` gave the timer (`# Safety`), page-aligned and mapped
    // until the timer stops; its 120 words fit, and the title only reads them, through atomics on both sides.
    let words = unsafe { core::slice::from_raw_parts(context.cast::<AtomicU64>(), 8 * 15) };
    for n in (15..words.len()).rev() {
        words[n].store(words[n - 15].load(Ordering::Relaxed), Ordering::Relaxed);
    }
    for (dst, src) in words.iter().zip(latest) {
        dst.store(src, Ordering::Relaxed);
    }
    UPDATING.store(false, Ordering::Release);
}

/// Map the history page and start its timer.
///
/// # Safety
///
/// Call once, at process attach: what it publishes is never replaced.
unsafe fn start() {
    // SAFETY: a new anonymous pagefile section of one page: no file, name or security attributes are read.
    let section =
        unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, ptr::null(), PAGE_READWRITE, 0, 4096, ptr::null()) };
    if section.is_null() {
        return;
    }
    // SAFETY: a new view of the section just created, at an address the OS picks.
    let read = unsafe { MapViewOfFile(section, FILE_MAP_READ, 0, 0, 4096) };
    // SAFETY: a new view of the section just created, at an address the OS picks.
    let write = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 4096) };
    // SAFETY: the handle is not used again; the views keep the section alive.
    unsafe { CloseHandle(section) };
    let timer = if read.Value.is_null() || write.Value.is_null() {
        0
    } else {
        // SAFETY: `sample` takes the write view as its context, which stays mapped while the timer exists
        // (`DllMain`).
        unsafe { CreateThreadpoolTimer(Some(sample), write.Value, ptr::null()) }
    };
    if timer == 0 {
        for view in [read, write] {
            if !view.Value.is_null() {
                // SAFETY: the view was mapped above and published nowhere, since the timer was not created.
                unsafe { UnmapViewOfFile(view) };
            }
        }
        return;
    }
    VIEW.store(read.Value, Ordering::Release);
    WRITER.store(write.Value, Ordering::Release);
    TIMER.store(timer, Ordering::Release);
    // Negative relative FILETIME in 100 ns units.
    let relative = (-5_000_000i64).cast_unsigned();
    let due = FILETIME { dwLowDateTime: (relative & 0xffff_ffff) as u32, dwHighDateTime: (relative >> 32) as u32 };
    // SAFETY: `timer` was created above, and the call copies the local `due`.
    unsafe { SetThreadpoolTimer(timer, &due, 500, 0) };
}

#[unsafe(no_mangle)]
extern "system" fn DllMain(_: HINSTANCE, event: u32, reserved: *const c_void) -> i32 {
    if event == DLL_PROCESS_ATTACH {
        // Initialize the profile before the timer may sample under DLL teardown.
        crate::title_memory::has_bandwidth_classes();
        crate::console_memory::install();
        // SAFETY: process attach happens once, as `start` requires.
        unsafe { start() };
    } else if event == DLL_PROCESS_DETACH && reserved.is_null() {
        crate::pools::unload();
        let timer = TIMER.swap(0, Ordering::AcqRel);
        if timer != 0 {
            // SAFETY: `timer` is the live timer, swapped out of `TIMER` so nothing else stops it; cancelling
            // and waiting before closing leaves no callback running.
            unsafe {
                SetThreadpoolTimer(timer, ptr::null(), 0, 0);
                WaitForThreadpoolTimerCallbacks(timer, 1);
                CloseThreadpoolTimer(timer);
            }
            for view in [&VIEW, &WRITER] {
                let address = MEMORY_MAPPED_VIEW_ADDRESS { Value: view.swap(ptr::null_mut(), Ordering::AcqRel) };
                // SAFETY: the timer has stopped (above), so nothing writes the view, and the swap leaves xmem
                // no other copy of its address; once the DLL unloads, the title no longer reads the page.
                unsafe { UnmapViewOfFile(address) };
            }
        }
    }
    1
}
