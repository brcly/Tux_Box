use super::*;
use crate::physical_pages::backing::{acquire_gpu_tile, classify_physical_range, release_physical_backing};
use crate::virtual_memory::virtual_alloc;
use core::ptr;
use windows_sys::Win32::Foundation::{ERROR_NOT_FOUND, GetLastError};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, VirtualFree};

/// The type and profile ProjectScarlett commits its texture heap with:
/// reserve and commit in one call, 2 MiB pages, graphics, GPU-optimal.
const HEAP_2M: u32 = 0x2000_3000;
const HEAP_64K: u32 = 0x2040_3000;
const OPTIMAL: u64 = 0x283;
const STANDARD: u64 = 0x183;
const PROTECT: u32 = 0x2404;
const LARGE: usize = CLUSTER * PAGE;

/// Turns graphics heaps on for one test, and off again however it ends.
/// Hold the backing-mode guard first.
struct HeapsOn;

impl HeapsOn {
    fn new(on: bool) -> Self {
        set_enabled(on);
        Self
    }
}

impl Drop for HeapsOn {
    fn drop(&mut self) {
        set_enabled(false);
    }
}

fn classify(at: usize, bytes: usize) -> Option<[u64; 6]> {
    let mut kinds = [0u64; 6];
    let ok = unsafe { classify_physical_range(at as u64, bytes as u64, &mut kinds) };
    (ok != 0).then_some(kinds)
}

fn heap(bytes: usize, kind: u32, profile: u64) -> *mut u8 {
    let base = unsafe { virtual_alloc(ptr::null_mut(), bytes, kind, profile, PROTECT) }.cast::<u8>();
    assert!(!base.is_null(), "error {}", unsafe { GetLastError() });
    base
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_committed_graphics_heap_is_made_of_xmem_pages() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    let extent = 3 * LARGE;
    let base = heap(extent - 12345, HEAP_2M, OPTIMAL);
    assert!(base.addr().is_multiple_of(LARGE));
    let kinds = classify(base.addr(), extent).expect("XMem knows the heap's pages");
    assert_eq!(kinds[4], 0, "every page of the heap is XMem's: {kinds:?}");
    assert!(!crate::title_memory::tracks_virtual(base.addr()), "its pages are charged once, as pages");
    // Committed memory reads as zeros and keeps what the title writes.
    for at in [0, PAGE, extent - 1] {
        assert_eq!(unsafe { base.add(at).read_volatile() }, 0);
        unsafe { base.add(at).write_volatile(0x5a) };
        assert_eq!(unsafe { base.add(at).read_volatile() }, 0x5a);
    }
    // The D3D12 layer can import a page as a tile of its own: what video-memory tiles need.
    let (mut host, mut hold) = (0u64, 0u64);
    let tile = base.addr() + LARGE + 3 * PAGE;
    assert_eq!(unsafe { acquire_gpu_tile(tile as u64, PAGE as u64, &mut host, &mut hold) }, 1);
    assert_ne!(host, tile as u64, "a section tile has XMem's own view");
    unsafe { (tile as *mut u8).write_volatile(0x77) };
    assert_eq!(unsafe { (host as *const u8).read_volatile() }, 0x77, "the tile shows the title's bytes");
    release_physical_backing(hold);
    // The title frees it with VirtualFree; the pages go back to the pool.
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0, "error {}", unsafe { GetLastError() });
    assert!(classify(base.addr(), extent).is_none());
    assert_eq!(unsafe { GetLastError() }, ERROR_NOT_FOUND);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_heap_of_64_kib_pages_is_made_of_xmem_pages_too() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    let base = heap(5 * PAGE, HEAP_64K, STANDARD);
    assert_eq!(classify(base.addr(), 5 * PAGE).map(|k| k[4]), Some(0));
    unsafe { base.add(4 * PAGE + 9).write_volatile(1) };
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0, "error {}", unsafe { GetLastError() });
    assert!(classify(base.addr(), 5 * PAGE).is_none());
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_commit_inside_the_heap_keeps_its_pages_and_bytes() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    let base = heap(LARGE, HEAP_2M, OPTIMAL);
    unsafe { base.add(PAGE).write_volatile(0x33) };
    let again = unsafe { virtual_alloc(base.add(PAGE).cast(), PAGE, MEM_COMMIT, OPTIMAL, PROTECT) };
    assert_eq!(again, base.cast(), "a commit of committed memory succeeds at its 2 MiB page");
    assert_eq!(unsafe { base.add(PAGE).read_volatile() }, 0x33);
    assert_eq!(classify(base.addr(), LARGE).map(|k| k[4]), Some(0));
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_partial_decommit_leaves_the_heap_whole() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    let base = heap(2 * LARGE, HEAP_2M, OPTIMAL);
    unsafe { base.add(LARGE).write_volatile(0x44) };
    // Not supported: the title keeps its pages and the release still frees them.
    unsafe { VirtualFree(base.add(LARGE).cast(), LARGE, MEM_DECOMMIT) };
    assert_eq!(unsafe { base.add(LARGE).read_volatile() }, 0x44);
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    assert!(classify(base.addr(), 2 * LARGE).is_none());
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn without_the_switch_a_heap_stays_private_memory() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _off = HeapsOn::new(false);
    let base = heap(LARGE, HEAP_2M, OPTIMAL);
    assert!(classify(base.addr(), LARGE).is_none());
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn other_commits_stay_private_memory() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    // CPU memory, 4 KiB pages, and a read-only commit are not graphics heaps.
    for (kind, profile, protect) in [(HEAP_2M, 0x281, 0x04), (0x3000, OPTIMAL, PROTECT), (HEAP_64K, OPTIMAL, 0x2402)] {
        let base = unsafe { virtual_alloc(ptr::null_mut(), LARGE, kind, profile, protect) };
        assert!(!base.is_null(), "{kind:#x} {profile:#x} {protect:#x}: error {}", unsafe { GetLastError() });
        assert!(classify(base.addr(), LARGE).is_none(), "{kind:#x} {profile:#x} {protect:#x}");
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn optimal_only_backs_gpu_optimal_heaps_and_leaves_standard_ones_private() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    set_optimal_only();
    let optimal = heap(LARGE, HEAP_2M, OPTIMAL);
    let standard = heap(LARGE, HEAP_2M, STANDARD);
    assert_eq!(classify(optimal.addr(), LARGE).map(|k| k[4]), Some(0), "the optimal heap is XMem's pages");
    assert!(classify(standard.addr(), LARGE).is_none(), "the standard heap stays private memory");
    for base in [optimal, standard] {
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn the_d3d12_layer_can_ask_whether_a_range_is_in_a_graphics_heap() {
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = HeapsOn::new(true);
    let base = heap(2 * LARGE, HEAP_2M, OPTIMAL).addr() as u64;
    let (large, page) = (LARGE as u64, PAGE as u64);
    assert_eq!(is_graphics_heap_export(base, page), 1, "its first page");
    assert_eq!(is_graphics_heap_export(base + 2 * large - page, page), 1, "its last page");
    assert_eq!(is_graphics_heap_export(base + 2 * large - page, 2 * page), 0, "a range past its end");
    assert_eq!(is_graphics_heap_export(base + 2 * large, page), 0, "the page after it");
    assert_eq!(is_graphics_heap_export(base, 0), 0, "no bytes");
    assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    assert_eq!(is_graphics_heap_export(base, page), 0, "once released");
}
