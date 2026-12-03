use super::*;
use crate::physical_pages::backing::{
    BackingRun, acquire_physical_access, acquire_physical_backing, acquire_physical_backing_runs,
    release_physical_backing, set_backing_invalidation_callback,
};
use crate::physical_pages::copy_mappings::{Batch, PageRange, copy_page_mappings};
use crate::physical_pages::{FLAGS, POOL, allocate, free, map};
use crate::virtual_memory::virtual_alloc;
use core::ffi::c_void;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEM_RELEASE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE,
    VirtualAlloc, VirtualFree, VirtualQuery,
};

fn reserve_aperture(pages: usize) -> *mut c_void {
    unsafe { virtual_alloc(ptr::null_mut(), pages * PAGE, 0x2040_2000, 0x23, 0x2404) }
}

fn query(addr: usize) -> MEMORY_BASIC_INFORMATION {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    assert_ne!(unsafe { VirtualQuery(addr as _, &mut info, size_of_val(&info)) }, 0);
    info
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn contiguous_private_map_chunks_into_private_span_chunks_and_unmaps_cleanly() {
    const SPAN_CHUNK: usize = 64 * PAGE;
    const TOTAL_PAGES: usize = 2 * 64 + 2;
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = vec![0u64; TOTAL_PAGES];
    let mut count = TOTAL_PAGES;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let cpu = unsafe { virtual_alloc(ptr::null_mut(), TOTAL_PAGES * PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!cpu.is_null());
    assert_eq!(unsafe { map(cpu, TOTAL_PAGES, tokens.as_ptr()) }, cpu);

    {
        let pool = POOL.lock().unwrap();
        let spans: Vec<(usize, usize)> =
            pool.private_views.range(cpu.addr()..cpu.addr() + TOTAL_PAGES * PAGE).map(|(&lo, s)| (lo, s.end)).collect();
        assert!(spans.len() >= 3, "expected at least 3 chunked spans, got {spans:?}");
        assert!(spans.iter().all(|&(lo, end)| end - lo <= SPAN_CHUNK));
    }

    let boundary = (cpu.addr() + PAGE).next_multiple_of(SPAN_CHUNK);
    let before = boundary - PAGE;
    assert_ne!(query(before).AllocationBase, query(boundary).AllocationBase);
    let mut runs = [BackingRun { address: 0, bytes: 0 }; 4];
    let mut run_count = runs.len() as u32;
    let mut hold = 0u64;
    assert_eq!(
        unsafe {
            acquire_physical_backing_runs(
                before as u64,
                (2 * PAGE) as u64,
                runs.as_mut_ptr(),
                &mut run_count,
                &mut hold,
            )
        },
        1
    );
    assert_eq!(run_count, 2);
    release_physical_backing(hold);

    assert_eq!(unsafe { map(cpu, TOTAL_PAGES, ptr::null()) }, cpu);
    assert!(POOL.lock().unwrap().private_views.is_empty());
    assert!(POOL.lock().unwrap().apertures.is_empty());
    assert_eq!(unsafe { free(TOTAL_PAGES, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn import_hold_in_one_chunk_of_large_contiguous_map_does_not_block_secondary_alias_write_in_another_chunk() {
    const TOTAL_PAGES: usize = 2 * 64;
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = vec![0u64; TOTAL_PAGES];
    let mut count = TOTAL_PAGES;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let pool_cpu = unsafe { virtual_alloc(ptr::null_mut(), TOTAL_PAGES * PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    let cpu2 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!pool_cpu.is_null() && !cpu2.is_null());

    assert_eq!(unsafe { map(pool_cpu, TOTAL_PAGES, tokens.as_ptr()) }, pool_cpu);
    let chunk1_page = (pool_cpu.addr() + 64 * PAGE) as *mut c_void;
    assert_ne!(query(pool_cpu.addr()).AllocationBase, query(chunk1_page.addr()).AllocationBase);
    unsafe { chunk1_page.cast::<u32>().write(0x55aa_1122) };

    // Pin page 0 in chunk 0 with a real GPU import hold.
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(pool_cpu.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_ne!(hold, 0);

    // Map chunk 1's page into a second CPU aperture while chunk 0 stays import-held;
    // because chunk 1 is its own PrivateSpan, eager promotion and CPU writes succeed immediately.
    assert_eq!(unsafe { map(cpu2, 1, &tokens[64]) }, cpu2);
    assert_eq!(unsafe { cpu2.cast::<u32>().read() }, 0x55aa_1122);
    unsafe { cpu2.cast::<u32>().write(0x9988_7766) };
    assert_eq!(query(chunk1_page.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu2.addr()).Type, MEM_MAPPED);
    assert_eq!(unsafe { chunk1_page.cast::<u32>().read() }, 0x9988_7766);
    assert_eq!(query(pool_cpu.addr()).Type, MEM_PRIVATE);

    release_physical_backing(hold);
    assert_eq!(unsafe { map(cpu2, 1, ptr::null()) }, cpu2);
    assert_eq!(unsafe { map(pool_cpu, TOTAL_PAGES, ptr::null()) }, pool_cpu);
    assert_eq!(unsafe { free(TOTAL_PAGES, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu2, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(pool_cpu, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn secondary_alias_write_hands_off_private_backing_when_sibling_page_in_span_is_import_held() {
    const SPAN_CHUNK: usize = 64 * PAGE;
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let cpu1 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    let cpu2_raw = unsafe { virtual_alloc(ptr::null_mut(), 3 * PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!cpu1.is_null() && !cpu2_raw.is_null());
    let cpu2 = if (cpu2_raw.addr() & (SPAN_CHUNK - 1)) == SPAN_CHUNK - PAGE {
        (cpu2_raw.addr() + PAGE) as *mut c_void
    } else {
        cpu2_raw
    };
    let cpu2_page1 = (cpu2.addr() + PAGE) as *mut c_void;

    assert_eq!(unsafe { map(cpu1, 1, &tokens[0]) }, cpu1);
    unsafe { cpu1.cast::<u32>().write(0x1122_3344) };
    assert_eq!(unsafe { map(cpu2, 1, &tokens[1]) }, cpu2);
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(cpu2.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);

    // Map `tokens[0]` into `cpu2`'s held span; `cpu2_page1` stays masked `PAGE_NOACCESS`, then
    // writing to it hands off `PrivateView` from `cpu1` without unmapping `cpu2`'s held span.
    assert_eq!(unsafe { map(cpu2_page1, 1, &tokens[0]) }, cpu2_page1);
    assert_eq!(query(cpu2_page1.addr()).Protect, PAGE_NOACCESS);
    unsafe { cpu2_page1.cast::<u32>().write(0x5566_7788) };
    assert_eq!(query(cpu2_page1.addr()).Protect, PAGE_READWRITE);
    assert_eq!(query(cpu1.addr()).Protect, PAGE_NOACCESS);
    assert_eq!(unsafe { cpu2_page1.cast::<u32>().read() }, 0x5566_7788);

    // Reading from `cpu1` while `cpu2` page 0 is still held hands ownership back cleanly.
    assert_eq!(unsafe { cpu1.cast::<u32>().read() }, 0x5566_7788);
    assert_eq!(query(cpu1.addr()).Protect, PAGE_READWRITE);
    assert_eq!(query(cpu2_page1.addr()).Protect, PAGE_NOACCESS);

    // Releasing the sibling GPU hold lets the next fault promote permanently to `SharedSection`.
    release_physical_backing(hold);
    unsafe { cpu2_page1.cast::<u32>().write(0x99aa_bbcc) };
    assert_eq!(query(cpu1.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu2_page1.addr()).Type, MEM_MAPPED);
    assert_eq!(unsafe { cpu1.cast::<u32>().read() }, 0x99aa_bbcc);

    assert_eq!(unsafe { map(cpu1, 1, ptr::null()) }, cpu1);
    assert_eq!(unsafe { map(cpu2, 1, ptr::null()) }, cpu2);
    assert_eq!(unsafe { map(cpu2_page1, 1, ptr::null()) }, cpu2_page1);
    assert_eq!(unsafe { free(2, tokens.as_mut_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu1, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(cpu2_raw, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn held_private_arena_hands_off_to_secondary_alias_in_held_span_and_notifies_invalidation() {
    use std::sync::Mutex as StdMutex;
    static EVENTS: StdMutex<Vec<(u64, u64)>> = StdMutex::new(Vec::new());
    unsafe extern "system" fn record(address: u64, bytes: u64) {
        EVENTS.lock().unwrap().push((address, bytes));
    }
    let _guard = crate::physical_pages::backing_mode(false);
    EVENTS.lock().unwrap().clear();
    unsafe { set_backing_invalidation_callback(Some(record)) };
    let (mut tokens, mut count) = ([0u64; 2], 2usize);
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let (initial, gpu, cpu2_raw) = (reserve_aperture(1), reserve_aperture(1), unsafe {
        virtual_alloc(ptr::null_mut(), 3 * PAGE, 0x2040_2000, 0x21, PAGE_READWRITE)
    });
    let cpu2 = if (cpu2_raw.addr() & (64 * PAGE - 1)) == 63 * PAGE {
        (cpu2_raw.addr() + PAGE) as *mut c_void
    } else {
        cpu2_raw
    };
    let cpu2_page1 = (cpu2.addr() + PAGE) as *mut c_void;
    assert_eq!(unsafe { map(initial, 1, &tokens[0]) }, initial);
    unsafe { initial.cast::<u32>().write(0x1234_5678) };
    let range = PageRange { mode: 0, source: 0, count: 1 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, initial.addr(), 1) }, 0);
    assert_eq!(unsafe { map(initial, 1, ptr::null()) }, initial);
    let (mut backing, mut arena_hold, mut span_hold) = (0u64, 0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut backing, &mut arena_hold) }, 1);
    assert_eq!(unsafe { map(cpu2, 1, &tokens[1]) }, cpu2);
    assert_eq!(unsafe { acquire_physical_backing(cpu2.addr() as u64, PAGE as u64, &mut backing, &mut span_hold) }, 1);
    assert_eq!(unsafe { map(cpu2_page1, 1, &tokens[0]) }, cpu2_page1);
    unsafe { cpu2_page1.cast::<u32>().write(0x8765_4321) };
    assert!(EVENTS.lock().unwrap().contains(&(gpu.addr() as u64, PAGE as u64)));
    let (mut next, mut next_hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut next, &mut next_hold) }, 1);
    assert_eq!((next, unsafe { cpu2_page1.cast::<u32>().read() }), (cpu2_page1.addr() as u64, 0x8765_4321));
    unsafe { set_backing_invalidation_callback(None) };
    for h in [next_hold, span_hold, arena_hold] {
        release_physical_backing(h);
    }
    for (p, n) in [(gpu, 1), (cpu2, 1), (cpu2_page1, 1)] {
        assert_eq!(unsafe { map(p, n, ptr::null()) }, p);
    }
    assert_eq!(unsafe { free(2, tokens.as_mut_ptr()) }, 1);
    for a in [initial, gpu, cpu2_raw] {
        assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn held_deferred_slot_adopts_held_private_arena_and_notifies_invalidation() {
    use std::sync::Mutex as StdMutex;
    static EVENTS: StdMutex<Vec<(u64, u64)>> = StdMutex::new(Vec::new());
    unsafe extern "system" fn record(address: u64, bytes: u64) {
        EVENTS.lock().unwrap().push((address, bytes));
    }

    let _guard = crate::physical_pages::backing_mode(false);
    EVENTS.lock().unwrap().clear();
    unsafe { set_backing_invalidation_callback(Some(record)) };

    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let slot_a = reserve_aperture(1);
    let initial = reserve_aperture(1);
    let gpu = reserve_aperture(1);
    assert!(!slot_a.is_null() && !initial.is_null() && !gpu.is_null());

    // Pin `slot_a` with `tokens[0]`, hold it, write stale bytes, then unmap so `slot_a` stays deferred.
    assert_eq!(unsafe { map(slot_a, 1, &tokens[0]) }, slot_a);
    unsafe { slot_a.cast::<u32>().write(0xDEAD_BEEF) };
    let (mut slot_backing, mut slot_hold) = (0u64, 0u64);
    assert_eq!(
        unsafe { acquire_physical_backing(slot_a.addr() as u64, PAGE as u64, &mut slot_backing, &mut slot_hold) },
        1
    );
    assert_eq!(unsafe { map(slot_a, 1, ptr::null()) }, slot_a);

    // Give `tokens[1]` a held `PrivateArena` via a GPU alias.
    assert_eq!(unsafe { map(initial, 1, &tokens[1]) }, initial);
    unsafe { initial.cast::<u32>().write(0x1122_3344) };
    let range = PageRange { mode: 0, source: 0, count: 1 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, initial.addr(), 1) }, 0);
    assert_eq!(unsafe { map(initial, 1, ptr::null()) }, initial);

    let (mut arena_backing, mut arena_hold) = (0u64, 0u64);
    assert_eq!(
        unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut arena_backing, &mut arena_hold) },
        1
    );
    assert_ne!(arena_backing, gpu.addr() as u64);

    // Mapping `tokens[1]` at held `slot_a` adopts `slot_a` as canonical and invalidates the `PrivateArena` hold.
    assert_eq!(unsafe { map(slot_a, 1, &tokens[1]) }, slot_a);
    assert_eq!(query(slot_a.addr()).Protect, PAGE_READWRITE);
    assert_eq!(unsafe { slot_a.cast::<u32>().read() }, 0x1122_3344);
    assert!(EVENTS.lock().unwrap().contains(&(gpu.addr() as u64, PAGE as u64)));

    let mut run = BackingRun { address: 0, bytes: 0 };
    let mut run_count = 1u32;
    let mut access_hold = 0u64;
    assert_eq!(
        unsafe {
            acquire_physical_access(slot_a.addr() as u64, PAGE as u64, &mut run, &mut run_count, &mut access_hold)
        },
        1
    );
    assert_eq!(run.address, slot_a.addr() as u64);
    unsafe { (run.address as *mut u32).write(0x5566_7788) };
    assert_eq!(unsafe { slot_a.cast::<u32>().read() }, 0x5566_7788);

    let arena_info = query(arena_backing as usize);
    assert_eq!(arena_info.State, MEM_COMMIT);
    assert_eq!(arena_info.Protect, PAGE_READWRITE);

    unsafe { set_backing_invalidation_callback(None) };
    for h in [access_hold, arena_hold, slot_hold] {
        release_physical_backing(h);
    }
    assert_eq!(unsafe { map(slot_a, 1, ptr::null()) }, slot_a);
    assert_eq!(unsafe { map(gpu, 1, ptr::null()) }, gpu);
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    for a in [slot_a, initial, gpu] {
        assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn held_deferred_slot_upgrades_unheld_private_view_without_split_brain() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let slot_a = reserve_aperture(1);
    let view_b = reserve_aperture(1);
    assert!(!slot_a.is_null() && !view_b.is_null());

    assert_eq!(unsafe { map(slot_a, 1, &tokens[0]) }, slot_a);
    unsafe { slot_a.cast::<u32>().write(0xDEAD_BEEF) };
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(slot_a.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_eq!(unsafe { map(slot_a, 1, ptr::null()) }, slot_a);

    assert_eq!(unsafe { map(view_b, 1, &tokens[1]) }, view_b);
    unsafe { view_b.cast::<u32>().write(0xCAFE_BABE) };

    assert_eq!(unsafe { map(slot_a, 1, &tokens[1]) }, slot_a);
    assert_eq!(query(slot_a.addr()).Protect, PAGE_READWRITE);
    assert_eq!(query(view_b.addr()).Protect, PAGE_NOACCESS);
    assert_eq!(unsafe { slot_a.cast::<u32>().read() }, 0xCAFE_BABE);

    unsafe { slot_a.cast::<u32>().write(0x5566_7788) };
    assert_eq!(unsafe { view_b.cast::<u32>().read() }, 0x5566_7788);

    release_physical_backing(hold);
    assert_eq!(unsafe { map(slot_a, 1, ptr::null()) }, slot_a);
    assert_eq!(unsafe { map(view_b, 1, ptr::null()) }, view_b);
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(slot_a, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(view_b, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn cpu_upgrade_from_held_non_cpu_view_invalidates_and_masks_on_release() {
    use std::sync::Mutex as StdMutex;
    static EVENTS: StdMutex<Vec<(u64, u64)>> = StdMutex::new(Vec::new());
    unsafe extern "system" fn record(address: u64, bytes: u64) {
        EVENTS.lock().unwrap().push((address, bytes));
    }

    let _guard = crate::physical_pages::backing_mode(false);
    EVENTS.lock().unwrap().clear();
    unsafe { set_backing_invalidation_callback(Some(record)) };

    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, &mut token) }, 1);

    let view_a = reserve_aperture(1);
    let view_b = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!view_a.is_null() && !view_b.is_null());

    assert_eq!(unsafe { map(view_a, 1, &token) }, view_a);
    unsafe { view_a.cast::<u32>().write(0x1357_2468) };
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(view_a.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);

    // Mapping a CPU aperture upgrades canonical ownership to `view_b` and invalidates held `view_a`.
    assert_eq!(unsafe { map(view_b, 1, &token) }, view_b);
    assert_eq!(query(view_b.addr()).Protect, PAGE_READWRITE);
    assert_eq!(query(view_a.addr()).Protect, PAGE_READWRITE);
    assert_eq!(unsafe { view_b.cast::<u32>().read() }, 0x1357_2468);
    unsafe { view_b.cast::<u32>().write(0x2468_1357) };
    assert!(EVENTS.lock().unwrap().contains(&(view_a.addr() as u64, PAGE as u64)));

    // Releasing `view_a`'s hold masks `view_a` as a secondary alias so later reads trap cleanly.
    unsafe { set_backing_invalidation_callback(None) };
    release_physical_backing(hold);
    assert_eq!(query(view_a.addr()).Protect, PAGE_NOACCESS);
    assert_eq!(unsafe { view_a.cast::<u32>().read() }, 0x2468_1357);

    assert_eq!(unsafe { map(view_a, 1, ptr::null()) }, view_a);
    assert_eq!(unsafe { map(view_b, 1, ptr::null()) }, view_b);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(view_a, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(view_b, 0, MEM_RELEASE) }, 0);
}

/// Reserve a GPU aperture (`cpu` false) or a CPU view of `pages` pages at each offset from one 4 MiB
/// boundary. The free range is found first and released, so another test thread can take it in between;
/// that is retried.
fn reserve_across_span_chunks(pages: usize, views: [(usize, bool); 2]) -> [*mut c_void; 2] {
    let reserve = |at: usize, cpu: bool| {
        let (kind, protect) = if cpu { (0x21, PAGE_READWRITE) } else { (0x23, 0x2404) };
        unsafe { virtual_alloc(at as _, pages * PAGE, 0x2040_2000, kind, protect) }
    };
    for _ in 0..8 {
        let scratch = unsafe { VirtualAlloc(ptr::null(), 16 * PRIVATE_SPAN_CHUNK, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!scratch.is_null());
        assert_ne!(unsafe { VirtualFree(scratch, 0, MEM_RELEASE) }, 0);
        let boundary = (scratch.addr() + 1).next_multiple_of(PRIVATE_SPAN_CHUNK);
        let placed = views.map(|(offset, cpu)| reserve(boundary + offset, cpu));
        if placed.iter().zip(views).all(|(view, (offset, _))| view.addr() == boundary + offset) {
            return placed;
        }
        for view in placed.into_iter().filter(|view| !view.is_null()) {
            assert_ne!(unsafe { VirtualFree(view, 0, MEM_RELEASE) }, 0);
        }
    }
    panic!("no free range for the views");
}

fn assert_protect(lo: usize, pages: usize, protect: u32) {
    for va in (lo..lo + pages * PAGE).step_by(PAGE) {
        assert_eq!(query(va).Protect, protect, "page {va:#x}");
    }
}

/// Map `pages` pages into the first view and then into the second, each a GPU aperture or a CPU view
/// placed at an offset from a 4 MiB boundary, write a value into every page before the second mapping,
/// and check that the canonical view keeps them and the other is masked.
fn map_twice_across_span_chunks(pages: usize, first: (usize, bool), second: (usize, bool)) {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = vec![0u64; pages];
    let mut count = pages;
    assert_eq!(unsafe { allocate(FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let [a, b] = reserve_across_span_chunks(pages, [first, second]);
    let (canonical, alias) = if second.1 && !first.1 { (b, a) } else { (a, b) };
    assert_eq!(unsafe { map(a, pages, tokens.as_ptr()) }, a);
    for i in 0..pages {
        unsafe { a.byte_add(i * PAGE).cast::<usize>().write(0x5a00_0000 + i) };
    }
    assert_eq!(unsafe { map(b, pages, tokens.as_ptr()) }, b);
    assert_protect(canonical.addr(), pages, PAGE_READWRITE);
    assert_protect(alias.addr(), pages, PAGE_NOACCESS);
    for i in 0..pages {
        assert_eq!(unsafe { canonical.byte_add(i * PAGE).cast::<usize>().read() }, 0x5a00_0000 + i);
    }

    assert_eq!(unsafe { map(b, pages, ptr::null()) }, b);
    assert_eq!(unsafe { map(a, pages, ptr::null()) }, a);
    {
        let pool = POOL.lock().unwrap();
        for view in [a, b] {
            assert!(pool.private_span(view.addr()).is_none());
            assert!(pool.private_views.range(view.addr()..view.addr() + pages * PAGE).next().is_none());
        }
    }
    assert_eq!(unsafe { free(pages, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(b, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn cpu_view_over_two_span_chunks_of_gpu_pages_maps() {
    map_twice_across_span_chunks(128, (0, false), (6 * PRIVATE_SPAN_CHUNK, true));
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn gpu_aperture_over_two_span_chunks_of_cpu_pages_maps() {
    map_twice_across_span_chunks(128, (0, true), (6 * PRIVATE_SPAN_CHUNK, false));
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn second_mapping_of_two_pages_across_a_span_chunk_boundary_maps() {
    map_twice_across_span_chunks(2, (63 * PAGE, false), (6 * PRIVATE_SPAN_CHUNK + 63 * PAGE, true));
    map_twice_across_span_chunks(2, (63 * PAGE, true), (6 * PRIVATE_SPAN_CHUNK + 63 * PAGE, false));
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn second_gpu_alias_across_a_span_chunk_boundary_maps() {
    map_twice_across_span_chunks(4, (8 * PAGE, false), (2 * PRIVATE_SPAN_CHUNK + 62 * PAGE, false));
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn cpu_view_of_gpu_pages_across_a_span_chunk_boundary_maps() {
    map_twice_across_span_chunks(4, (62 * PAGE, false), (2 * PRIVATE_SPAN_CHUNK + 8 * PAGE, true));
}
