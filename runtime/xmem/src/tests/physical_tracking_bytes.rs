use super::super::{FLAGS, allocate, free, map};
use super::*;
use crate::virtual_memory::virtual_alloc;
use core::ptr;
use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

fn aperture(pages: usize) -> *mut u8 {
    let base = unsafe { virtual_alloc(ptr::null_mut(), pages * PAGE, 0x2040_2000, 0x23, 0x2404) };
    assert!(!base.is_null());
    base.cast()
}

/// A watch over `bytes` at `address`, rearmed: no write seen yet.
struct Watch(u64, *const AtomicU32);

impl Watch {
    fn new(address: *mut u8, bytes: usize) -> Self {
        let mut cell = ptr::null();
        let id = unsafe { watch_physical_range(address as u64, bytes as u64, &mut cell) };
        assert_ne!(id, 0);
        assert_eq!(rearm_physical_watch(id), 0, "tracked at the CPU view");
        Self(id, cell)
    }

    /// Whether a write was seen since the last call.
    fn written(&self) -> bool {
        let written = unsafe { &*self.1 }.load(Ordering::Acquire) != 0;
        rearm_physical_watch(self.0);
        written
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        unwatch_physical_range(self.0);
    }
}

/// Two physical pages mapped at two CPU views, released when dropped.
struct Views {
    tokens: Vec<u64>,
    views: [*mut u8; 2],
}

impl Views {
    fn new() -> Self {
        let mut tokens = vec![0u64; 2];
        let mut count = tokens.len();
        assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
        let views = [aperture(2), aperture(2)];
        for view in views {
            assert_eq!(unsafe { map(view.cast(), 2, tokens.as_ptr()) }, view.cast());
        }
        Self { tokens, views }
    }
}

impl Drop for Views {
    fn drop(&mut self) {
        for view in self.views {
            unsafe { map(view.cast(), 2, ptr::null()) };
            unsafe { VirtualFree(view.cast(), 0, MEM_RELEASE) };
        }
        unsafe { free(self.tokens.len(), self.tokens.as_ptr()) };
    }
}

/// Run 511: small render targets share 64 KiB pages, and a large one's
/// first and last pages hold its neighbours' bytes. Noted by whole page, each
/// publication of one had the others read their bytes again.
#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn a_noted_write_marks_only_the_watches_with_its_bytes() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Views::new();
    let [cpu, alias] = pages.views;
    let at = |offset: usize| cpu.wrapping_add(offset) as u64;
    let small = Watch::new(cpu, 0x1000);
    let next = Watch::new(cpu.wrapping_add(0x1000), 0x1000);
    let large = Watch::new(cpu.wrapping_add(0x8000), PAGE + 0x100);
    // The same bytes as `next`, through another view of the pages.
    let aliased = Watch::new(alias.wrapping_add(0x1000), 0x1000);
    note_physical_write(at(0x1100), 0x20);
    assert_eq!([small.written(), next.written(), large.written(), aliased.written()], [false, true, false, true]);
    note_physical_write(at(PAGE + 0x80), 8);
    assert_eq!([small.written(), next.written(), large.written(), aliased.written()], [false, false, true, false]);
    note_physical_write(at(PAGE + 0x80f8), 8);
    assert!(large.written(), "its last bytes, 0x8100 into its second page");
    note_physical_write(at(PAGE + 0x8100), 8);
    assert!(!large.written(), "past its last byte");
    note_physical_write(at(0x7ff0), 0x20);
    assert_eq!([small.written(), next.written(), large.written()], [false, false, true]);
    note_physical_write(at(0), PAGE as u64);
    assert_eq!([small.written(), next.written(), large.written(), aliased.written()], [true, true, true, true]);
    // The OS sees a CPU write by page: every range over it.
    unsafe { cpu.add(0x9000).write_volatile(1) };
    scan_physical_writes();
    assert_eq!([small.written(), next.written(), large.written()], [true, true, true]);
    drop((small, next, large, aliased));
}
