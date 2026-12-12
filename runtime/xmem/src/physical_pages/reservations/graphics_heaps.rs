//! Graphics heaps of XMem's own pages.
//!
//! A title can reserve and commit GPU memory in one `XMemVirtualAlloc` call
//! (a graphics profile with `MEM_RESERVE | MEM_COMMIT`) and place resources
//! in it directly, without allocating or mapping physical pages itself.
//! ProjectScarlett puts its textures in such a heap of 2.2 GB (run 426).
//! Served as private host memory, the D3D12 layer could only stage those
//! bytes: XMem did not know the pages, so no video-memory tile or home could
//! stand for one, and placement copied them for every queue that used them.
//!
//! With `TUXBOX_XMEM_GRAPHICS_HEAPS=1`, such a commit becomes what the title
//! would otherwise have built itself: an aperture with XMem's pages mapped
//! into it, at the heap's page size. Its pages count once, as pages.
//! `TUXBOX_XMEM_GRAPHICS_HEAPS=optimal` does so only for heaps of GPU-optimal
//! bandwidth, such as that texture heap.
//!
//! The title still frees the heap with `VirtualFree`. XMem points
//! kernelbase's import of `NtFreeVirtualMemory` at a wrapper that unmaps and
//! frees a heap's pages before its release goes on, as a title would before
//! releasing an aperture. A decommit of part of a heap is not supported: it
//! leaves the pages mapped, and the first one is logged.
use super::super::{CLUSTER, FLAGS, PAGE, POOL, allocate, free, kernel_io, map};
use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, Once};
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, MEM_RELEASE};

const UNKNOWN: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
/// Only heaps of GPU-optimal bandwidth (`TUXBOX_XMEM_GRAPHICS_HEAPS=optimal`).
const OPTIMAL: u8 = 3;
static MODE: AtomicU8 = AtomicU8::new(UNKNOWN);

/// The heaps XMem backs: base to end and whether its pages are 2 MiB.
static HEAPS: Mutex<BTreeMap<usize, (usize, bool)>> = Mutex::new(BTreeMap::new());

static INSTALLED: Once = Once::new();
/// The `NtFreeVirtualMemory` kernelbase called before.
static FREE_VIRTUAL: AtomicUsize = AtomicUsize::new(0);

type NtFreeVirtualMemory = unsafe extern "system" fn(HANDLE, *mut *mut c_void, *mut usize, u32) -> i32;

/// Which committed graphics heaps get XMem's pages: `ON` all, `OPTIMAL`
/// only those of GPU-optimal bandwidth, `OFF` none.
fn mode() -> u8 {
    match MODE.load(Ordering::Relaxed) {
        UNKNOWN => {
            let mode = match std::env::var("TUXBOX_XMEM_GRAPHICS_HEAPS").as_deref() {
                Ok("optimal") => OPTIMAL,
                Ok(v) if v != "0" => ON,
                _ => OFF,
            };
            MODE.store(mode, Ordering::Relaxed);
            mode
        }
        mode => mode,
    }
}

#[cfg(test)]
pub(crate) fn set_enabled(on: bool) {
    MODE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_optimal_only() {
    MODE.store(OPTIMAL, Ordering::Relaxed);
}

/// Whether a reserving commit of graphics memory with `profile`, at a page
/// size of `page` bytes and with CPU protection `cpu_protect`, should be a
/// heap of XMem pages.
pub(crate) fn wanted(profile: u64, page: usize, cpu_protect: u32) -> bool {
    matches!(page, PAGE | 0x20_0000)
        && cpu_protect == windows_sys::Win32::System::Memory::PAGE_READWRITE
        && match mode() {
            ON => true,
            OPTIMAL => matches!(profile & 0x380, 0x280 | 0x380),
            _ => false,
        }
}

/// Maps XMem pages, of the bandwidth class `profile` asks for, into the
/// whole aperture `base..base + bytes`, just recorded. On failure nothing
/// stays mapped and the caller still owns its reservation.
pub(crate) fn fill(base: usize, bytes: usize, profile: u64) -> bool {
    let large = bytes.is_multiple_of(CLUSTER * PAGE) && is_large(base);
    let mut count = bytes / PAGE;
    let mut tokens = Vec::new();
    if tokens.try_reserve_exact(count).is_err() {
        return false;
    }
    let flags = (profile & 0x380) | (profile & super::super::allocation::TAG) | if large { 0x2000_0000 } else { FLAGS };
    // SAFETY: `count` is a local and `tokens` has room for `count` entries.
    if unsafe { allocate(flags, &mut count, tokens.as_mut_ptr()) } == 0 {
        return false;
    }
    // SAFETY: `allocate` wrote `count` entries.
    unsafe { tokens.set_len(count) };
    let heads: Vec<u64> = if large { tokens.iter().step_by(CLUSTER).copied().collect() } else { tokens.clone() };
    let mapped = count == bytes / PAGE
        // SAFETY: XMem's own aperture, recorded just now; `heads` holds one token per page it maps.
        && !unsafe { map(base as *mut c_void, heads.len(), heads.as_ptr()) }.is_null();
    if !mapped {
        // SAFETY: the tokens `allocate` returned, none mapped.
        unsafe { free(tokens.len(), tokens.as_ptr()) };
        return false;
    }
    HEAPS.lock().unwrap_or_else(|e| e.into_inner()).insert(base, (base + bytes, large));
    INSTALLED.call_once(|| {
        // SAFETY: a NUL-terminated literal; kernelbase is loaded in every process.
        let module =
            unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(windows_sys::w!("kernelbase.dll")) };
        if !module.is_null() {
            // SAFETY: kernelbase is a loaded PE32+ image.
            unsafe {
                kernel_io::redirect(
                    module as usize,
                    b"NtFreeVirtualMemory",
                    free_virtual as *const () as usize,
                    &FREE_VIRTUAL,
                );
            }
        }
    });
    true
}

/// Whether XMem recorded the aperture at `base` with 2 MiB pages.
fn is_large(base: usize) -> bool {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).aperture_kind(base).is_some_and(|kind| kind.clustered)
}

/// The heap holding `at`, as its base and end.
pub(crate) fn heap_at(at: usize) -> Option<(usize, usize)> {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps.range(..=at).next_back().filter(|(_, (end, _))| at < *end).map(|(&base, &(end, _))| (base, end))
}

/// Returns 1 when `address..address + bytes` lies in one graphics heap of
/// XMem's pages, else 0. The D3D12 layer gives a view there the GPU
/// reservation's page-mapped buffer, as it gives the heap's textures, rather
/// than a host import of the title's view.
#[unsafe(export_name = "TuxBoxIsGraphicsHeap")]
pub extern "system" fn is_graphics_heap_export(address: u64, bytes: u64) -> i32 {
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return 0 };
    let inside =
        bytes != 0 && at.checked_add(bytes).is_some_and(|end| heap_at(at).is_some_and(|(_, heap_end)| end <= heap_end));
    i32::from(inside)
}

/// Unmaps and frees the pages of the heap at `base`, if there is one, and
/// forgets it. Its aperture is left for the release to take.
fn release(base: usize) {
    let Some((end, large)) = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).remove(&base) else { return };
    let tokens: Vec<u64> = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (base..end).step_by(PAGE).filter_map(|at| pool.mappings.get(&at).copied()).collect()
    };
    let size = if large { CLUSTER * PAGE } else { PAGE };
    // SAFETY: XMem's own aperture, which the title is releasing; a null token array unmaps.
    if unsafe { map(base as *mut c_void, (end - base) / size, core::ptr::null()) }.is_null() {
        log("could not unmap a released graphics heap", base);
        return;
    }
    // SAFETY: tokens the heap mapped, unmapped just now.
    if unsafe { free(tokens.len(), tokens.as_ptr()) } == 0 {
        log("could not free a released graphics heap's pages", base);
    }
}

fn log(what: &str, at: usize) {
    let line = format!("TuxBox xmem: {what} at {at:#x}\n\0");
    // SAFETY: `line` ends in a NUL byte and outlives the call.
    unsafe { windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(line.as_ptr()) };
}

unsafe extern "system" fn free_virtual(process: HANDLE, base: *mut *mut c_void, size: *mut usize, kind: u32) -> i32 {
    // The current-process pseudo-handle, as VirtualFree passes it.
    if process as isize == -1 && !base.is_null() && !size.is_null() {
        // SAFETY: the caller's in-out arguments, read before they are passed on.
        let (at, bytes) = unsafe { ((*base).addr(), *size) };
        if kind == MEM_RELEASE && bytes == 0 {
            release(at);
        } else if kind == MEM_DECOMMIT && heap_at(at).is_some() {
            static LOGGED: Once = Once::new();
            LOGGED.call_once(|| log("a decommit of part of a graphics heap is not supported; it stays mapped", at));
        }
    }
    // SAFETY: `fill` stored kernelbase's `NtFreeVirtualMemory` before pointing the slot here.
    let real: NtFreeVirtualMemory = unsafe { core::mem::transmute(FREE_VIRTUAL.load(Ordering::Acquire)) };
    // SAFETY: the caller's arguments, passed on unchanged.
    unsafe { real(process, base, size, kind) }
}

#[cfg(test)]
#[path = "../../tests/graphics_heaps.rs"]
mod tests;
