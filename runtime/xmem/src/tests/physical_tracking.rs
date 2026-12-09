use super::super::backing::{
    BackingRun, acquire_gpu_tile, acquire_physical_access, acquire_physical_backing_runs, release_physical_backing,
};
use super::super::copy_mappings::{Batch, PageRange, copy_page_mappings};
use super::super::{FLAGS, allocate, free, map, write_pages};
use super::*;
use crate::virtual_memory::virtual_alloc;
use core::ptr;
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use windows_sys::Win32::Foundation::{CloseHandle, GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    CREATE_ALWAYS, CreateFileW, DeleteFileW, FILE_ATTRIBUTE_TEMPORARY, OPEN_EXISTING, ReadFile, WriteFile,
};
use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

// The scan is process-wide, and one test changes its buffer size.

/// Physical pages mapped one after another in a CPU aperture.
struct Pages {
    cpu: *mut u8,
    tokens: Vec<u64>,
}

impl Pages {
    fn unmapped(count: usize) -> Self {
        let mut tokens = vec![0u64; count];
        let mut allocated = count;
        assert_eq!(unsafe { allocate(FLAGS, &mut allocated, tokens.as_mut_ptr()) }, 1);
        let cpu = aperture(count);
        Self { cpu, tokens }
    }

    fn new(count: usize) -> Self {
        let pages = Self::unmapped(count);
        pages.map();
        pages
    }

    fn map(&self) {
        assert_eq!(unsafe { map(self.cpu.cast(), self.tokens.len(), self.tokens.as_ptr()) }, self.cpu.cast());
    }

    fn unmap(&self) {
        assert_eq!(unsafe { map(self.cpu.cast(), self.tokens.len(), ptr::null()) }, self.cpu.cast());
    }

    fn address(&self) -> u64 {
        self.cpu as u64
    }

    fn write(&self, offset: usize) {
        // SAFETY: the tests write inside their mapped pages.
        unsafe { self.cpu.add(offset).write_volatile(self.cpu.add(offset).read_volatile().wrapping_add(1)) };
    }

    /// Unmaps and frees the pages. Release every hold on them first.
    fn free(self, mapped: bool) {
        if mapped {
            self.unmap();
        }
        assert_eq!(unsafe { free(self.tokens.len(), self.tokens.as_ptr()) }, 1);
        assert_ne!(unsafe { VirtualFree(self.cpu.cast(), 0, MEM_RELEASE) }, 0);
    }
}

fn aperture(pages: usize) -> *mut u8 {
    let base = unsafe { virtual_alloc(ptr::null_mut(), pages * PAGE, 0x2040_2000, 0x23, 0x2404) };
    assert!(!base.is_null());
    base.cast()
}

/// A watch as the D3D12 provider holds one for a texture.
struct Watch {
    id: u64,
    cell: *const AtomicU32,
}

impl Watch {
    fn new(address: u64, bytes: u64) -> Self {
        let mut cell = ptr::null();
        let id = unsafe { watch_physical_range(address, bytes, &mut cell) };
        assert_ne!(id, 0);
        Self { id, cell }
    }

    fn cell(&self) -> u32 {
        unsafe { &*self.cell }.load(Ordering::Acquire)
    }

    fn rearm(&self) -> u32 {
        rearm_physical_watch(self.id)
    }

    /// What a batch does: scan, then look. True when the range has to be read,
    /// in which case it has been rearmed for that read.
    fn check(&self) -> bool {
        scan_physical_writes();
        self.look()
    }

    /// The per-range part of a batch, after its scan.
    fn look(&self) -> bool {
        if self.cell() == 0 {
            return false;
        }
        self.rearm();
        true
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        unwatch_physical_range(self.id);
    }
}

#[test]
fn exported_watch_cell_survives_handle_table_growth() {
    let mut pool = Pool::default();
    let (id, cell) = pool.watch(PAGE, 1).unwrap();
    for i in 2..65 {
        pool.watch(i * PAGE, 1).unwrap();
    }
    // SAFETY: the watch remains live until unwatch returns.
    let cell = unsafe { &*cell };
    assert_eq!(cell.load(Ordering::Acquire), WRITTEN | UNTRACKED);
    assert_eq!(pool.rearm(id), Some(REASON_UNMAPPED));
    assert_eq!(cell.load(Ordering::Acquire), UNTRACKED | UNMONITORED);
    pool.unwatch(id);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn unwritten_ranges_stay_clean_and_a_write_to_any_page_marks_its_ranges() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(8);
    let base = pages.address();
    // Small textures sharing the first page, one over pages 1 to 4 that starts
    // and ends inside a page, and one over the rest.
    let small: Vec<_> = (0..16).map(|i| Watch::new(base + i * 4096, 4096)).collect();
    let middle = Watch::new(base + PAGE as u64 + 100, 3 * PAGE as u64 + 1);
    let last = Watch::new(base + 5 * PAGE as u64, 3 * PAGE as u64);
    let all = || small.iter().chain([&middle, &last]);
    for watch in all() {
        assert_eq!(watch.cell(), WRITTEN | UNTRACKED, "nothing is known before the first rearm");
        assert_eq!(watch.rearm(), 0, "a private view is tracked");
        assert_eq!(watch.cell(), 0);
    }
    for _ in 0..100 {
        scan_physical_writes();
        assert!(all().all(|watch| watch.cell() == 0), "no write, no mark");
    }
    // First byte, last byte, and both sides of a host page and a 64 KiB page boundary.
    let cases: [(usize, &Watch); 8] = [
        (PAGE + 100, &middle),
        (4 * PAGE + 100, &middle),
        (4 * PAGE + 101, &middle),
        (2 * PAGE - 1, &middle),
        (2 * PAGE, &middle),
        (PAGE + 4095, &middle),
        (5 * PAGE, &last),
        (8 * PAGE - 1, &last),
    ];
    for (offset, expected) in cases {
        pages.write(offset);
        scan_physical_writes();
        for watch in [&middle, &last] {
            let hit = ptr::eq(expected, watch);
            assert_eq!(watch.cell(), if hit { WRITTEN } else { 0 }, "write at {offset:#x}");
            assert_eq!(watch.look(), hit);
        }
        assert!(small.iter().all(|watch| watch.cell() == 0));
        assert!(!middle.check() && !last.check(), "one write marks once");
    }
    // XMem tracks 64 KiB pages, so every range on a written page is marked.
    pages.write(5 * 4096);
    scan_physical_writes();
    assert!(small.iter().all(|watch| watch.cell() == WRITTEN));
    // Each range is rearmed on its own.
    assert!(small[0].look());
    assert_eq!(small[0].cell(), 0);
    assert_eq!(small[1].cell(), WRITTEN);
    assert!(small.iter().skip(1).all(|watch| watch.look()));
    assert!(all().all(|watch| !watch.check()));
    drop((small, middle, last));
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn kernel_writes_into_a_range_mark_it() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(2);
    let watch = Watch::new(pages.address(), 2 * PAGE as u64);
    assert_eq!(watch.rearm(), 0);
    assert!(!watch.check());
    // A file read straight into the page, as a title streams a texture.
    let name: Vec<u16> = "tuxbox-physical-tracking.bin\0".encode_utf16().collect();
    let data = vec![0x5au8; 8192];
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
        assert_ne!(
            ReadFile(file, pages.cpu.add(PAGE + 4096).cast(), data.len() as u32, &mut moved, ptr::null_mut()),
            0
        );
        CloseHandle(file);
        DeleteFileW(name.as_ptr());
    }
    assert_eq!(moved, 8192);
    assert_eq!(unsafe { pages.cpu.add(PAGE + 4096).read() }, 0x5a);
    assert!(watch.check(), "ReadFile into the range");
    assert!(!watch.check());
    // WriteProcessMemory, as the provider publishes GPU writes to title memory.
    let mut written = 0usize;
    assert_ne!(
        unsafe {
            WriteProcessMemory(GetCurrentProcess(), pages.cpu.add(77).cast(), data.as_ptr().cast(), 100, &mut written)
        },
        0
    );
    assert!(watch.check(), "WriteProcessMemory into the range");
    assert!(!watch.check());
    drop(watch);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn a_write_during_the_check_is_seen_by_the_next_one() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(1);
    let watch = Watch::new(pages.address(), PAGE as u64);
    assert_eq!(watch.rearm(), 0);
    let value = || unsafe { pages.cpu.add(40).read_volatile() };
    // Between the scan and the rearm: the caller reads it now, and the next scan reports it again.
    pages.write(40);
    scan_physical_writes();
    pages.write(40);
    assert!(watch.look());
    assert_eq!(value(), 2);
    assert!(watch.check(), "a write after the scan is reported by the next");
    // After the rearm, while the caller reads.
    assert!(!watch.check());
    pages.write(40);
    scan_physical_writes();
    assert_eq!(watch.cell(), WRITTEN);
    assert_eq!(watch.rearm(), 0);
    let read = value();
    pages.write(40);
    assert_eq!(watch.cell(), 0, "the mark arrives with a scan");
    assert!(watch.check(), "a write during the read");
    assert_ne!(read, value());
    assert!(!watch.check());

    // The same against a thread that writes whenever it likes. Each check
    // reads the counter only when the watch says so. Once the writer stops,
    // what was last read must be what is there.
    let stop = AtomicBool::new(false);
    let counter = pages.cpu as usize + 4096 * 3;
    let mut seen = unsafe { (counter as *const u64).read_volatile() };
    let (mut reads, mut checks) = (0u64, 0u64);
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut value = 0u64;
            let mut spin = 0u32;
            while !stop.load(Ordering::Relaxed) {
                value += 1;
                unsafe { (counter as *mut u64).write_volatile(value) };
                // Vary the gap so that writes land at every point of a check.
                spin = spin.wrapping_mul(1664525).wrapping_add(1013904223);
                for _ in 0..spin >> 22 {
                    std::hint::spin_loop();
                }
                if spin & 0xff == 0 {
                    std::thread::yield_now();
                }
            }
        });
        let start = Instant::now();
        while start.elapsed().as_millis() < 1500 {
            checks += 1;
            if watch.check() {
                seen = unsafe { (counter as *const u64).read_volatile() };
                reads += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
    });
    while watch.check() {
        seen = unsafe { (counter as *const u64).read_volatile() };
    }
    let last = unsafe { (counter as *const u64).read_volatile() };
    println!("{checks} checks, {reads} read the range, {last} writes");
    assert!(reads > 100 && last > 100, "the writer and the checks ran together");
    assert_eq!(seen, last, "the last write was read");
    drop(watch);
    pages.free(true);
}

fn acquire(access: bool, address: u64, bytes: u64) -> u64 {
    acquire_at(access, address, bytes).0
}

/// A hold, and where the first page's bytes live.
fn acquire_at(access: bool, address: u64, bytes: u64) -> (u64, *mut u8) {
    let mut runs = [BackingRun { address: 0, bytes: 0 }; 8];
    let (mut count, mut hold) = (8u32, 0u64);
    let acquired = if access {
        unsafe { acquire_physical_access(address, bytes, runs.as_mut_ptr(), &mut count, &mut hold) }
    } else {
        unsafe { acquire_physical_backing_runs(address, bytes, runs.as_mut_ptr(), &mut count, &mut hold) }
    };
    assert_eq!(acquired, 1);
    (hold, runs[0].address as *mut u8)
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn pages_under_an_import_hold_are_untracked_until_it_is_released() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(4);
    let held = Watch::new(pages.address() + PAGE as u64, PAGE as u64);
    let other = Watch::new(pages.address() + 3 * PAGE as u64, PAGE as u64);
    assert_eq!((held.rearm(), other.rearm()), (0, 0));
    // A read by the provider itself does not end tracking.
    let access = acquire(true, pages.address(), 4 * PAGE as u64);
    assert_eq!((held.cell(), other.cell()), (0, 0));
    release_physical_backing(access);
    assert!(!held.check() && !other.check());
    // A host import can be written by the GPU, which no scan sees. The range
    // says so at once, with no scan and no rearm in between.
    let import = acquire(false, pages.address(), 2 * PAGE as u64);
    assert_ne!(held.cell(), 0);
    assert_eq!(other.cell(), 0);
    for _ in 0..3 {
        assert!(held.check(), "checked every time while held");
        assert_eq!(held.cell(), UNTRACKED);
        assert!(!other.check());
    }
    assert_eq!(held.rearm(), REASON_HELD);
    // A second import of the same pages, and the release of the first.
    let second = acquire(false, pages.address() + PAGE as u64, PAGE as u64);
    release_physical_backing(import);
    assert_eq!(held.rearm(), REASON_HELD);
    release_physical_backing(second);
    assert!(held.check(), "the check after the release still reads");
    assert_eq!(held.cell(), 0);
    assert!(!held.check());
    pages.write(PAGE + 5);
    assert!(held.check(), "tracked again");
    drop((held, other));
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn untracked_ranges_do_not_put_their_unheld_pages_on_the_scan_list() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(3);
    let import = acquire(false, pages.address(), PAGE as u64);
    let mixed = Watch::new(pages.address(), 2 * PAGE as u64);
    let sibling = Watch::new(pages.address() + PAGE as u64, PAGE as u64);
    assert_eq!(mixed.rearm(), REASON_HELD);
    {
        let pool = POOL.lock().unwrap();
        assert!(!pool.tracking.targets.contains_key(&(pages.cpu as usize)));
        assert!(!pool.tracking.targets.contains_key(&(pages.cpu as usize + PAGE)));
    }
    // Another tracked range sharing page 1 still puts page 1 on the scan list while alive.
    assert_eq!(sibling.rearm(), 0);
    assert!(POOL.lock().unwrap().tracking.targets.contains_key(&(pages.cpu as usize + PAGE)));
    drop(sibling);
    assert!(!POOL.lock().unwrap().tracking.targets.contains_key(&(pages.cpu as usize + PAGE)));
    // Once the hold is released, `mixed` wakes up and starts scanning both pages.
    release_physical_backing(import);
    assert_ne!(mixed.cell() & WRITTEN, 0);
    assert_eq!(mixed.rearm(), 0);
    {
        let pool = POOL.lock().unwrap();
        assert!(pool.tracking.targets.contains_key(&(pages.cpu as usize)));
        assert!(pool.tracking.targets.contains_key(&(pages.cpu as usize + PAGE)));
    }
    pages.write(PAGE + 5);
    assert!(mixed.check(), "unheld page is scanned once range becomes tracked");
    drop(mixed);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn held_pages_are_not_bridged_when_host_does_not_watch_held_pages() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(3);
    let import = acquire(false, pages.address() + PAGE as u64, PAGE as u64);
    let first = Watch::new(pages.address(), PAGE as u64);
    let last = Watch::new(pages.address() + 2 * PAGE as u64, PAGE as u64);
    assert_eq!((first.rearm(), last.rearm()), (0, 0));
    scan_physical_writes();
    {
        let pool = POOL.lock().unwrap();
        let own: Vec<_> = pool
            .tracking
            .runs
            .iter()
            .filter(|r| r.start >= pages.cpu as usize && r.start < pages.cpu as usize + 3 * PAGE)
            .map(|r| ((r.start - pages.cpu as usize) / PAGE, r.bytes / PAGE))
            .collect();
        assert_eq!(own, [(0, 1), (2, 1)], "gap with held page is not bridged");
    }
    release_physical_backing(import);
    drop((first, last));
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn arena_slab_shares_allocation_and_tracks_holds_per_page() {
    let _serial = crate::physical_pages::backing_mode(false);
    let a = Pages::new(2);
    let b = Pages::new(2);
    let gpu_a = aperture(2);
    let gpu_b = aperture(2);
    let range = PageRange { mode: 0, source: 0, count: 2 };
    assert_eq!(
        unsafe {
            copy_page_mappings(1, &Batch { destination: gpu_a as usize, count: 1, ranges: &range }, a.cpu as usize, 2)
        },
        0
    );
    assert_eq!(
        unsafe {
            copy_page_mappings(1, &Batch { destination: gpu_b as usize, count: 1, ranges: &range }, b.cpu as usize, 2)
        },
        0
    );
    a.unmap();
    b.unmap();
    let (hold_a, arena_a) = acquire_at(false, gpu_a as u64, 2 * PAGE as u64);
    let (hold_b, arena_b) = acquire_at(false, gpu_b as u64, 2 * PAGE as u64);
    assert!(arena_a != arena_b);
    let watch_a = Watch::new(gpu_a as u64, 2 * PAGE as u64);
    let watch_b = Watch::new(gpu_b as u64, 2 * PAGE as u64);
    assert_eq!((watch_a.rearm(), watch_b.rearm()), (REASON_HELD, REASON_HELD));
    // Releasing range B's hold makes B watchable even while A's hold stays live.
    release_physical_backing(hold_b);
    assert_eq!(watch_b.rearm(), 0);
    assert_eq!(watch_b.cell(), 0);
    assert_eq!(watch_a.rearm(), REASON_HELD);
    release_physical_backing(hold_a);
    drop((watch_a, watch_b));
    let unmap = PageRange { mode: 2, source: 0, count: 2 };
    assert_eq!(
        unsafe {
            copy_page_mappings(1, &Batch { destination: gpu_a as usize, count: 1, ranges: &unmap }, a.cpu as usize, 2)
        },
        0
    );
    assert_eq!(
        unsafe {
            copy_page_mappings(1, &Batch { destination: gpu_b as usize, count: 1, ranges: &unmap }, b.cpu as usize, 2)
        },
        0
    );
    assert_ne!(unsafe { VirtualFree(gpu_a.cast(), 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu_b.cast(), 0, MEM_RELEASE) }, 0);
    a.free(false);
    b.free(false);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn section_backed_and_foreign_pages_are_untracked_and_unmapped_ones_wait() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(2);
    let watch = Watch::new(pages.address(), 2 * PAGE as u64);
    assert_eq!(watch.rearm(), 0);
    // A second CPU view of page 1 is a secondary alias until it is touched,
    // which promotes the page to a section with two writable views.
    let second = aperture(1);
    assert_eq!(unsafe { map(second.cast(), 1, &pages.tokens[1]) }, second.cast());
    assert_eq!(watch.rearm(), 0, "an untouched alias cannot be written through");
    assert!(!watch.check());
    unsafe { second.add(9).write_volatile(1) };
    assert_ne!(watch.cell(), 0, "promotion marks the range at once");
    assert_eq!(watch.rearm(), REASON_SECTION);
    for _ in 0..3 {
        assert!(watch.check());
        assert_eq!(watch.cell(), UNTRACKED);
    }
    assert_eq!(unsafe { map(second.cast(), 1, ptr::null()) }, second.cast());
    // An unmapped aperture page has no bytes. The range is marked the moment
    // the mapping goes, and again when one arrives; in between it rests.
    let fresh = Pages::new(2);
    let mapped = Watch::new(fresh.address(), 2 * PAGE as u64);
    assert_eq!(mapped.rearm(), 0);
    fresh.unmap();
    assert_ne!(mapped.cell(), 0);
    assert_eq!(mapped.rearm(), 0, "nothing mapped, nothing to write");
    assert!(!mapped.check());
    fresh.map();
    assert_eq!(mapped.cell(), WRITTEN, "a mapping arrived");
    assert!(mapped.check());
    assert!(!mapped.check());
    fresh.write(PAGE + 1);
    assert!(mapped.check());
    // Half unmapped inside the same allocation, as a streamed texture whose
    // large mips are not resident: the mapped half is still tracked.
    let half = unsafe { fresh.cpu.add(PAGE) }.cast();
    assert_eq!(unsafe { map(half, 1, ptr::null()) }, half);
    assert!(mapped.check());
    assert_eq!(mapped.cell(), 0);
    fresh.write(77);
    assert!(mapped.check(), "a write to the mapped half");
    assert!(!mapped.check());
    // A read of the range resolves the mapped half and names the hole.
    let mut runs = [BackingRun { address: 0, bytes: 0 }; 4];
    let (mut count, mut hold) = (4u32, 0u64);
    assert_eq!(
        unsafe { acquire_physical_access(fresh.address(), 2 * PAGE as u64, runs.as_mut_ptr(), &mut count, &mut hold) },
        1
    );
    assert_eq!(count, 2);
    assert_eq!(runs[0], BackingRun { address: fresh.address(), bytes: PAGE as u64 });
    assert_eq!(runs[1], BackingRun { address: 0, bytes: PAGE as u64 });
    release_physical_backing(hold);
    count = 4;
    assert_eq!(
        unsafe {
            acquire_physical_backing_runs(fresh.address(), 2 * PAGE as u64, runs.as_mut_ptr(), &mut count, &mut hold)
        },
        0,
        "an import needs every page"
    );
    assert_eq!(mapped.cell(), 0);
    // Another page mapped into the hole marks the range, and is tracked.
    let other = Pages::unmapped(1);
    assert_eq!(unsafe { map(half, 1, other.tokens.as_ptr()) }, half);
    assert_eq!(mapped.cell(), WRITTEN);
    assert!(mapped.check());
    fresh.write(2 * PAGE - 1);
    assert!(mapped.check(), "a page committed again is still watched");
    assert_eq!(unsafe { map(half, 1, ptr::null()) }, half);
    assert_eq!(unsafe { map(half, 1, &fresh.tokens[1]) }, half);
    assert!(mapped.check() && !mapped.check());
    // Memory XMem does not map is never tracked.
    let plain = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let foreign = Watch::new(plain as u64, PAGE as u64);
    assert_eq!(foreign.rearm(), REASON_UNMAPPED);
    assert!(foreign.check() && foreign.check());
    // A page committed inside a reservation of the title's own has no write watch.
    let legacy = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) };
    let token = Pages::unmapped(1);
    assert_eq!(unsafe { map(legacy, 1, token.tokens.as_ptr()) }, legacy);
    let own = Watch::new(legacy as u64, PAGE as u64);
    assert_eq!(own.rearm(), REASON_UNWATCHED);
    assert!(own.check() && own.check());
    assert_eq!(unsafe { map(legacy, 1, ptr::null()) }, legacy);
    drop((watch, mapped, foreign, own));
    unsafe {
        VirtualFree(plain, 0, MEM_RELEASE);
        VirtualFree(legacy, 0, MEM_RELEASE);
        VirtualFree(second.cast(), 0, MEM_RELEASE);
    }
    token.free(false);
    other.free(false);
    fresh.free(true);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn gpu_only_pages_are_tracked_in_their_arena_and_page_writes_mark_them() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(2);
    // A GPU alias of both pages, then no CPU view: the bytes have no home yet.
    let gpu = aperture(2);
    let range = PageRange { mode: 0, source: 0, count: 2 };
    let batch = Batch { destination: gpu as usize, count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, pages.cpu as usize, 2) }, 0);
    let watch = Watch::new(gpu as u64, 2 * PAGE as u64);
    assert_eq!(watch.rearm(), 0, "tracked at the CPU view");
    pages.unmap();
    assert_ne!(watch.cell(), 0, "the bytes moved");
    assert_eq!(watch.rearm(), REASON_UNBACKED);
    // The provider's read gives them a private arena.
    let access = acquire(true, gpu as u64, 2 * PAGE as u64);
    release_physical_backing(access);
    assert!(watch.check());
    assert_eq!(watch.cell(), 0, "an arena is watched");
    assert!(!watch.check());
    // A CPU store into the arena, which is not at the range's own address.
    let (access, arena) = acquire_at(true, gpu as u64, 2 * PAGE as u64);
    assert_ne!(arena, gpu);
    unsafe { arena.add(12).write_volatile(3) };
    release_physical_backing(access);
    assert_eq!(watch.cell(), 0);
    assert!(watch.check(), "the OS reports a store into the arena");
    assert!(!watch.check());
    // A storage request writes the pages by token, at an offset.
    let data = [7u8; 300];
    assert_eq!(unsafe { write_pages(pages.tokens.as_ptr(), 2, PAGE - 100, data.as_ptr(), data.len()) }, 1);
    assert_eq!(watch.cell(), WRITTEN, "a page write is noted without a scan");
    assert!(watch.check());
    assert!(!watch.check());
    // A writer the OS does not see says so itself.
    note_physical_write(gpu as u64 + PAGE as u64 + 3, 1);
    assert_eq!(watch.cell(), WRITTEN);
    assert!(watch.look() && !watch.check());
    note_physical_write(pages.address(), PAGE as u64);
    assert_eq!(watch.cell(), 0, "no page is mapped at the old CPU view");
    // The alias moves to other pages: the range now names their bytes.
    let others = Pages::new(2);
    let batch = Batch { destination: gpu as usize, count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, others.cpu as usize, 2) }, 0);
    assert_ne!(watch.cell(), 0, "a remap marks the range");
    assert!(watch.check());
    assert_eq!(watch.cell(), 0);
    others.write(PAGE + 17);
    assert!(watch.check(), "a write to the new pages");
    assert_eq!(unsafe { write_pages(pages.tokens.as_ptr(), 2, 0, data.as_ptr(), data.len()) }, 1);
    assert!(!watch.check(), "the old pages are no longer the range's");
    drop(watch);
    let unmap = PageRange { mode: 2, source: 0, count: 2 };
    let batch = Batch { destination: gpu as usize, count: 1, ranges: &unmap };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, others.cpu as usize, 2) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu.cast(), 0, MEM_RELEASE) }, 0);
    others.free(true);
    pages.free(false);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn a_scan_with_a_full_buffer_still_reports_every_written_page() {
    let _serial = crate::physical_pages::backing_mode(false);
    let pages = Pages::new(6);
    let watches: Vec<_> = (0..6).map(|i| Watch::new(pages.address() + (i * PAGE) as u64, PAGE as u64)).collect();
    assert!(watches.iter().all(|watch| watch.rearm() == 0));
    scan_physical_writes();
    POOL.lock().unwrap().tracking.scan_buffer = 8;
    // Every host page of pages 1 to 5: 80 written pages through 8 slots.
    for offset in (PAGE..6 * PAGE).step_by(4096) {
        pages.write(offset);
    }
    let before = POOL.lock().unwrap().tracking.scan_calls;
    scan_physical_writes();
    let calls = POOL.lock().unwrap().tracking.scan_calls - before;
    POOL.lock().unwrap().tracking.scan_buffer = 0;
    assert!(calls >= 10, "{calls} calls");
    assert_eq!(watches[0].cell(), 0);
    assert!(watches[1..].iter().all(|watch| watch.cell() == WRITTEN));
    assert!(watches[1..].iter().all(|watch| watch.look()));
    assert!(watches.iter().all(|watch| !watch.check()), "and every page was reset");
    drop(watches);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn watched_pages_of_one_allocation_are_scanned_as_one_run_across_small_gaps() {
    let _serial = crate::physical_pages::backing_mode(false);
    // 40 pages in one mapping: textures on pages 0, 2 and 7, then one on
    // page 30, with an unmapped page among those nobody watches.
    let pages = Pages::new(40);
    let page = |index: usize| pages.address() + (index * PAGE) as u64;
    let hole = unsafe { pages.cpu.add(4 * PAGE) }.cast();
    assert_eq!(unsafe { map(hole, 1, ptr::null()) }, hole);
    let watches: Vec<_> = [0usize, 2, 7, 30].iter().map(|&index| Watch::new(page(index), PAGE as u64)).collect();
    assert!(watches.iter().all(|watch| watch.rearm() == 0));
    let own_runs = || {
        scan_physical_writes();
        let pool = POOL.lock().unwrap();
        let inside = |run: &&Run| run.start >= pages.cpu as usize && run.start < pages.cpu as usize + 40 * PAGE;
        pool.tracking
            .runs
            .iter()
            .filter(inside)
            .map(|run| ((run.start - pages.cpu as usize) / PAGE, run.bytes / PAGE))
            .collect::<Vec<_>>()
    };
    assert_eq!(own_runs(), [(0, 8), (30, 1)], "one call for the near pages, one for the far one");
    assert!(watches.iter().all(|watch| watch.cell() == 0));
    // Writes to the pages between are reported to nobody.
    for index in [1, 3, 5, 6, 8, 29] {
        pages.write(index * PAGE + 9);
    }
    scan_physical_writes();
    assert!(watches.iter().all(|watch| watch.cell() == 0));
    // Each watched page still hears of its own writes, and only those.
    for (at, index) in [0usize, 2, 7, 30].into_iter().enumerate() {
        pages.write(index * PAGE + PAGE - 1);
        scan_physical_writes();
        for (other, watch) in watches.iter().enumerate() {
            assert_eq!(watch.cell(), if other == at { WRITTEN } else { 0 }, "write to page {index}");
        }
        assert!(watches[at].look());
    }
    assert!(watches.iter().all(|watch| !watch.check()));
    drop(watches);
    assert_eq!(unsafe { map(hole, 1, &pages.tokens[4]) }, hole);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn held_pages_keep_their_cpu_watch_where_the_host_allows_it() {
    let _serial = crate::physical_pages::backing_mode(false);
    assert_eq!(POOL.lock().unwrap().tracking.held_watch, None, "this test alone decides it");
    let pages = Pages::new(3);
    let held = Watch::new(pages.address(), PAGE as u64);
    let free = Watch::new(pages.address() + 2 * PAGE as u64, PAGE as u64);
    assert_eq!((held.rearm(), free.rearm()), (0, 0));
    let import = acquire(false, pages.address(), 2 * PAGE as u64);
    assert_eq!(held.rearm(), REASON_HELD, "untracked until the provider has probed the host");
    assert_eq!(held.cell(), UNTRACKED);
    // The host's imports leave the write watch alone.
    watch_held_pages(1);
    assert_ne!(held.cell() & WRITTEN, 0, "untracked held range wakes to rearm");
    assert_eq!(held.rearm(), REASON_HELD_WATCHED);
    assert_eq!(held.cell(), HELD, "no CPU write; the GPU's are the provider's to know");
    for _ in 0..3 {
        scan_physical_writes();
        assert_eq!((held.cell(), free.cell()), (HELD, 0));
    }
    pages.write(100);
    scan_physical_writes();
    assert_eq!(held.cell(), HELD | WRITTEN, "a CPU write to a held page");
    assert_eq!(held.rearm(), REASON_HELD_WATCHED);
    assert_eq!(held.cell(), HELD);
    note_physical_write(pages.address() + 5, 1);
    assert_eq!(held.cell(), HELD | WRITTEN);
    held.rearm();
    // A range that comes under a hold says so at once.
    let later = acquire(false, pages.address() + 2 * PAGE as u64, PAGE as u64);
    assert_ne!(free.cell(), 0);
    assert_eq!(free.rearm(), REASON_HELD_WATCHED);
    release_physical_backing(later);
    release_physical_backing(import);
    assert_eq!((held.rearm(), free.rearm()), (0, 0));
    assert_eq!((held.cell(), free.cell()), (0, 0));
    // Another device whose imports are not quiet ends it for good.
    let import = acquire(false, pages.address(), PAGE as u64);
    assert_eq!(held.rearm(), REASON_HELD_WATCHED);
    watch_held_pages(0);
    assert_ne!(held.cell() & WRITTEN, 0, "the range is told at once");
    assert_eq!(held.rearm(), REASON_HELD);
    watch_held_pages(1);
    assert_eq!(held.rearm(), REASON_HELD);
    release_physical_backing(import);
    drop((held, free));
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn plain_memory_xmem_allocates_itself_is_tracked_until_the_title_frees_it() {
    use crate::virtual_memory::{get_write_watch, reset_write_watch};
    let _serial = crate::physical_pages::backing_mode(false);
    // The committed graphics range a title places textures in directly.
    let base = unsafe { virtual_alloc(ptr::null_mut(), 4 * PAGE, 0x2000_3000, 0x283, 0x2404) }.cast::<u8>();
    assert!(!base.is_null());
    let watch = Watch::new(base as u64 + PAGE as u64, 2 * PAGE as u64);
    assert_eq!(watch.rearm(), 0, "tracked at its own address");
    for _ in 0..3 {
        assert!(!watch.check());
    }
    unsafe { base.add(PAGE).write_volatile(1) };
    assert!(watch.check(), "first byte");
    unsafe { base.add(3 * PAGE - 1).write_volatile(1) };
    assert!(watch.check(), "last byte");
    unsafe { base.add(3 * PAGE).write_volatile(1) };
    unsafe { base.write_volatile(1) };
    assert!(!watch.check(), "the pages around it are not its own");
    // The title did not ask for this watch, so it cannot read or reset it.
    let (mut address, mut count, mut granularity) = (ptr::null_mut(), 1usize, 0u32);
    assert_eq!(unsafe { get_write_watch(1, base.cast(), 4 * PAGE, &mut address, &mut count, &mut granularity) }, 87);
    assert_eq!(unsafe { reset_write_watch(base.cast(), 4 * PAGE) }, 87);
    // The title frees it with VirtualFree, which XMem does not see.
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    assert!(watch.check(), "the OS refuses the scan, so the range is checked");
    assert_eq!(watch.rearm(), REASON_UNMAPPED);
    // Other memory at the same address is not XMem's to track.
    let again = unsafe { VirtualAlloc(base.cast(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    if again == base.cast() {
        assert_eq!(watch.rearm(), REASON_UNMAPPED);
        assert!(watch.check() && watch.check());
        unsafe { VirtualFree(again, 0, MEM_RELEASE) };
    } else if !again.is_null() {
        unsafe { VirtualFree(again, 0, MEM_RELEASE) };
    }
    // A new allocation through XMem at that address replaces the record.
    let plain = unsafe { virtual_alloc(base.cast(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, 1, PAGE_READWRITE) };
    if plain == base.cast() {
        assert!(!provider_watched(base as usize));
        assert_eq!(watch.rearm(), REASON_UNMAPPED);
    }
    if !plain.is_null() {
        unsafe { VirtualFree(plain, 0, MEM_RELEASE) };
    }
    drop(watch);
}

/// What a batch pays for tracked memory nobody wrote. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn scan_cost() {
    let _serial = crate::physical_pages::backing_mode(false);
    // 1 GiB in 64 MiB mappings, with 16,384 textures of one page each.
    const MAPPINGS: usize = 16;
    const EACH: usize = 1024;
    let mappings: Vec<_> = (0..MAPPINGS).map(|_| Pages::new(EACH)).collect();
    for pages in &mappings {
        for offset in (0..EACH * PAGE).step_by(4096) {
            pages.write(offset);
        }
    }
    let start = Instant::now();
    let watches: Vec<_> = mappings
        .iter()
        .flat_map(|pages| (0..EACH).map(|i| Watch::new(pages.address() + (i * PAGE) as u64, PAGE as u64)))
        .collect();
    let registered = start.elapsed().as_secs_f64() * 1e6;
    let start = Instant::now();
    assert!(watches.iter().all(|watch| watch.rearm() == 0));
    let armed = start.elapsed().as_secs_f64() * 1e6;
    println!(
        "{} watches over 1 GiB: register {:.2} us each, first rearm {:.2} us each",
        watches.len(),
        registered / watches.len() as f64,
        armed / watches.len() as f64
    );
    for written in [0usize, 16, 4096] {
        const ROUNDS: usize = 20;
        let (mut scan, mut look, mut found) = (0.0, 0.0, 0);
        for _ in 0..ROUNDS {
            for i in 0..written {
                mappings[i % MAPPINGS].write(i / MAPPINGS * (EACH / (written / MAPPINGS).max(1)) * PAGE);
            }
            let start = Instant::now();
            let runs = scan_physical_writes();
            scan += start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(runs as usize, MAPPINGS);
            let start = Instant::now();
            let marked = watches.iter().filter(|watch| watch.cell() != 0).count();
            look += start.elapsed().as_secs_f64() * 1e6;
            found += watches.iter().filter(|watch| watch.look()).count();
            assert_eq!(marked, written);
        }
        println!(
            "  {written} written pages: scan {:.1} us, {} cell reads {:.1} us ({} rearmed)",
            scan / ROUNDS as f64,
            watches.len(),
            look / ROUNDS as f64,
            found / ROUNDS
        );
    }
    let start = Instant::now();
    assert!(watches.iter().all(|watch| watch.rearm() == 0));
    println!(
        "  rearm of an unchanged range: {:.2} us each",
        start.elapsed().as_secs_f64() * 1e6 / watches.len() as f64
    );
    drop(watches);
    for pages in mappings {
        pages.free(true);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc2, which Miri cannot emulate")]
fn chunked_private_span_shares_allocation_and_scans_across_uncommitted_gap() {
    let _serial = crate::physical_pages::backing_mode(false);
    // Spans are cut at 64-page address boundaries, so the three pages share one span only when
    // the aperture lies inside one such chunk. The OS picks the address: set aside any that straddle.
    let mut straddling = Vec::new();
    let aperture = loop {
        let candidate = super::super::shared_pages::reserve(ptr::null(), 16 * PAGE);
        assert!(!candidate.is_null());
        if candidate.addr() % (64 * PAGE) + 16 * PAGE <= 64 * PAGE {
            break candidate;
        }
        straddling.push(candidate);
    };
    for candidate in straddling {
        assert_ne!(unsafe { VirtualFree(candidate, 0, MEM_RELEASE) }, 0);
    }
    let mut tokens = [0u64; 3];
    let mut count = 3usize;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let slot = |index: usize| unsafe { aperture.cast::<u8>().add(index * PAGE) };
    // Map three separate non-contiguous 64 KiB pages into one 16-page placeholder aperture.
    for (token_idx, page_idx) in [0usize, 4, 15].into_iter().enumerate() {
        let va = slot(page_idx).cast();
        assert_eq!(unsafe { map(va, 1, &tokens[token_idx]) }, va);
    }
    assert_eq!(POOL.lock().unwrap().private_views.len(), 1, "single chunked PrivateSpan covers all 3 sparse pages");
    let watch0 = Watch::new(slot(0).addr() as u64, PAGE as u64);
    let watch4 = Watch::new(slot(4).addr() as u64, PAGE as u64);
    assert_eq!(watch0.rearm(), 0);
    assert_eq!(watch4.rearm(), 0);
    // Pages 0 and 4 are within BRIDGE (8 pages) inside the same chunked allocation,
    // separated by uncommitted `MEM_RESERVE` placeholder pages 1..4.
    let runs = scan_physical_writes();
    assert!(runs >= 1);
    {
        let pool = POOL.lock().unwrap();
        let span_runs = pool
            .tracking
            .runs
            .iter()
            .filter(|r| r.start >= aperture.addr() && r.start < aperture.addr() + 16 * PAGE)
            .count();
        assert_eq!(span_runs, 1, "chunked PrivateSpan bridges uncommitted gap as one scan run");
    }
    assert_eq!(watch0.cell(), 0);
    assert_eq!(watch4.cell(), 0);
    unsafe { slot(4).add(123).write(0x5a) };
    scan_physical_writes();
    assert_eq!(watch0.cell(), 0);
    assert!(watch4.look());
    drop(watch0);
    drop(watch4);
    for page_idx in [0usize, 4, 15] {
        let va = slot(page_idx).cast();
        assert_eq!(unsafe { map(va, 1, ptr::null()) }, va);
    }
    assert!(POOL.lock().unwrap().private_views.is_empty());
    assert!(POOL.lock().unwrap().apertures.is_empty());
    assert_eq!(unsafe { free(3, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(aperture, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn unmonitored_bit_marks_ranges_outside_xmem_monitoring() {
    use super::{UNMONITORED, UNTRACKED};
    let _serial = crate::physical_pages::backing_mode(true);
    let pages = Pages::new(1);
    let section_watch = Watch::new(pages.address(), PAGE as u64);
    assert_eq!(section_watch.rearm(), REASON_SECTION);
    assert_eq!(section_watch.cell(), UNTRACKED, "section page is monitored by watch");

    let plain = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!plain.is_null());
    let foreign_watch = Watch::new(plain as u64, PAGE as u64);
    assert_eq!(foreign_watch.rearm(), REASON_UNMAPPED);
    assert_eq!(
        foreign_watch.cell() & (UNTRACKED | UNMONITORED),
        UNTRACKED | UNMONITORED,
        "foreign unmapped page sets UNMONITORED"
    );

    drop((section_watch, foreign_watch));
    assert_ne!(unsafe { VirtualFree(plain, 0, MEM_RELEASE) }, 0);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn multi_page_own_allocation_rearms_detects_first_and_last_and_unmaps_on_free() {
    let _serial = crate::physical_pages::backing_mode(true);
    let base = unsafe { virtual_alloc(ptr::null_mut(), 4 * PAGE, 0x2000_3000, 0x283, 0x2404) }.cast::<u8>();
    assert!(!base.is_null());
    let watch = Watch::new(base as u64, (4 * PAGE) as u64);
    assert_eq!(watch.rearm(), 0, "multi-page own allocation should rearm via coalesced span");
    assert!(!watch.check());
    unsafe { base.write_volatile(0x11) };
    assert!(watch.check(), "write to first page detected");
    assert!(!watch.check());
    unsafe { base.add(3 * PAGE + 17).write_volatile(0x22) };
    assert!(watch.check(), "write to last page detected");
    assert!(!watch.check());
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    assert!(watch.check());
    assert_eq!(watch.rearm(), REASON_UNMAPPED);
    drop(watch);
}

/// Turns the protection watch of single section views on for one test, and
/// off again however it ends. Hold the backing-mode guard first.
struct SectionWatchOn;

impl SectionWatchOn {
    fn new() -> Self {
        crate::physical_pages::section_watch::set_enabled(true);
        Self
    }
}

impl Drop for SectionWatchOn {
    fn drop(&mut self) {
        crate::physical_pages::section_watch::set_enabled(false);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx and VirtualProtect, which Miri cannot emulate")]
fn section_views_are_watched_by_protection() {
    use crate::physical_pages::section_watch::is_protected;
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = SectionWatchOn::new();
    let pages = Pages::new(2);
    let watch = Watch::new(pages.address(), 2 * PAGE as u64);
    assert_eq!(watch.rearm(), 0, "a section page with CPU views only is tracked");
    assert_eq!(watch.cell(), 0);
    assert!(is_protected(pages.cpu as usize) && is_protected(pages.cpu as usize + PAGE));
    for _ in 0..5 {
        assert!(!watch.check(), "nothing wrote the range");
    }
    // Reads do not fault the page open.
    let _ = unsafe { pages.cpu.add(77).read_volatile() };
    assert!(!watch.check());
    // The first store faults, is marked and goes through.
    pages.write(PAGE + 5);
    assert!(!is_protected(pages.cpu as usize + PAGE));
    assert!(is_protected(pages.cpu as usize), "only the written page opens");
    assert!(watch.check(), "a CPU store into a section view");
    assert!(is_protected(pages.cpu as usize + PAGE), "the scan protects it again");
    assert!(!watch.check());
    // A kernel write lands once XMem is told it is coming.
    let data = [7u8; 64];
    let mut written = 0;
    prepare_kernel_write(pages.address() + 9, data.len() as u64);
    assert_ne!(
        unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                pages.cpu.add(9).cast(),
                data.as_ptr().cast(),
                data.len(),
                &mut written,
            )
        },
        0
    );
    assert_eq!(unsafe { pages.cpu.add(9).read_volatile() }, 7);
    finish_kernel_write(pages.address() + 9, data.len() as u64);
    assert!(watch.check(), "a prepared kernel write");
    assert!(!watch.check());
    // A second view is protected with the first, and a store through either
    // view marks the page and opens both.
    let second = aperture(1);
    assert_eq!(unsafe { map(second.cast(), 1, &pages.tokens[1]) }, second.cast());
    assert!(watch.check(), "a new view moves the page");
    assert!(is_protected(pages.cpu as usize + PAGE) && is_protected(second as usize));
    assert!(!watch.check());
    unsafe { second.add(3).write_volatile(1) };
    assert!(!is_protected(pages.cpu as usize + PAGE) && !is_protected(second as usize));
    pages.write(PAGE + 3);
    assert!(watch.check(), "a store through the second view");
    assert!(is_protected(pages.cpu as usize + PAGE) && is_protected(second as usize));
    // A store through the first view of a page with two.
    pages.write(PAGE + 4);
    assert!(watch.check());
    // Unmapping the second view leaves it read-write and the first watched again.
    assert_eq!(unsafe { map(second.cast(), 1, ptr::null()) }, second.cast());
    assert_ne!(unsafe { VirtualFree(second.cast(), 0, MEM_RELEASE) }, 0);
    assert!(watch.check());
    assert!(!watch.check());
    // Unwatching leaves the views read-write for the title.
    assert_eq!(watch.rearm(), 0);
    assert!(is_protected(pages.cpu as usize));
    drop(watch);
    assert!(!is_protected(pages.cpu as usize));
    pages.write(1);
    pages.free(true);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx and VirtualProtect, which Miri cannot emulate")]
fn a_scan_looks_only_at_the_section_pages_written_since_the_last() {
    // A batch scans before it looks at its textures, so a scan runs many
    // times a frame. In ProjectScarlett's world about 90,000 section pages
    // are watched, and looking at each one every time took most of a scan.
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = SectionWatchOn::new();
    let pages = Pages::new(8);
    let watch = Watch::new(pages.address(), 8 * PAGE as u64);
    assert_eq!(watch.rearm(), 0, "a section page with CPU views only is tracked");
    let visits = || {
        let before = POOL.lock().unwrap().tracking.section_visits;
        let written = watch.check();
        (POOL.lock().unwrap().tracking.section_visits - before, written)
    };
    assert_eq!(visits(), (0, false), "nothing written, nothing to look at");
    pages.write(3 * PAGE + 1);
    assert_eq!(visits(), (1, true), "only the written page");
    assert_eq!(visits(), (0, false));
    pages.write(PAGE);
    pages.write(6 * PAGE);
    pages.write(PAGE + 8);
    assert_eq!(visits(), (2, true));
    // A kernel write XMem is told about counts as written too.
    prepare_kernel_write(pages.address() + 5 * PAGE as u64, 8);
    finish_kernel_write(pages.address() + 5 * PAGE as u64, 8);
    assert_eq!(visits(), (1, true));
    assert_eq!(visits(), (0, false));
    drop(watch);
    pages.free(true);
}

#[path = "section_tile_watch.rs"]
mod section_tile_watch;

#[path = "section_kernel_writes.rs"]
mod section_kernel_writes;

/// A GPU tile's bytes, as `TuxBoxAcquireGpuTileBacking` returns them, and its hold.
fn gpu_tile(address: u64) -> (u64, u64) {
    let (mut host, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_gpu_tile(address, PAGE as u64, &mut host, &mut hold) }, 1);
    (host, hold)
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn a_watch_at_a_gpu_tile_names_the_page_behind_it() {
    // The provider watches the address a GPU tile reads, which XMem chose: a
    // view of a section page's chunk, or the page's arena. Neither is a title
    // mapping, and resolving one as "unmapped" left every texture over such
    // pages unskippable.
    {
        let _serial = crate::physical_pages::backing_mode(true);
        let pages = Pages::new(1);
        let (host, hold) = gpu_tile(pages.address());
        assert_ne!(host, pages.address(), "a section tile has its own view");
        let at_tile = Watch::new(host, PAGE as u64);
        let at_title = Watch::new(pages.address(), PAGE as u64);
        assert_eq!(at_tile.rearm(), at_title.rearm(), "the same page");
        assert_eq!(at_tile.cell(), at_title.cell());
        assert_eq!(at_tile.cell() & UNMONITORED, 0, "XMem monitors the page");
        release_physical_backing(hold);
        drop((at_tile, at_title));
        pages.free(true);
    }
    {
        let _serial = crate::physical_pages::backing_mode(false);
        let pages = Pages::new(1);
        // A GPU alias and no CPU view: the provider's read gives the page an arena.
        let gpu = aperture(1);
        let range = PageRange { mode: 0, source: 0, count: 1 };
        let batch = Batch { destination: gpu as usize, count: 1, ranges: &range };
        assert_eq!(unsafe { copy_page_mappings(1, &batch, pages.cpu as usize, 1) }, 0);
        pages.unmap();
        release_physical_backing(acquire(true, gpu as u64, PAGE as u64));
        let (host, hold) = gpu_tile(gpu as u64);
        assert_ne!(host, gpu as u64, "the tile reads the arena");
        let at_tile = Watch::new(host, PAGE as u64);
        let at_title = Watch::new(gpu as u64, PAGE as u64);
        assert_eq!(at_tile.rearm(), at_title.rearm(), "the same page, under the same hold");
        assert_eq!(at_tile.cell(), at_title.cell());
        release_physical_backing(hold);
        assert_eq!(at_tile.rearm(), 0, "an arena is watched");
        assert!(!at_tile.check());
        // A CPU store into the arena reaches the watch at the tile.
        unsafe { (host as *mut u8).add(12).write_volatile(5) };
        assert!(at_tile.check(), "the OS reports a store into the arena");
        assert!(!at_tile.check());
        drop((at_tile, at_title));
        let unmap = PageRange { mode: 2, source: 0, count: 1 };
        let batch = Batch { destination: gpu as usize, count: 1, ranges: &unmap };
        assert_eq!(unsafe { copy_page_mappings(1, &batch, pages.cpu as usize, 1) }, 0);
        assert_ne!(unsafe { VirtualFree(gpu.cast(), 0, MEM_RELEASE) }, 0);
        pages.free(false);
    }
}
