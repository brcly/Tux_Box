use super::*;
use crate::physical_pages::copy_mappings::{Batch, PageRange, copy_page_mappings};
use crate::physical_pages::{allocate, free, map};
use crate::virtual_memory::virtual_alloc;
use core::ffi::c_void;
use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT as M_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE as M_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS,
    PAGE_READONLY, VirtualQuery,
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
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn cpu_view_is_private_and_acquired_directly_while_foreign_is_not_found() {
    let _guard = crate::physical_pages::backing_mode(false);
    let plain = unsafe { VirtualAlloc(ptr::null(), PAGE, M_RESERVE | M_COMMIT, PAGE_READWRITE) };
    assert!(!plain.is_null());
    let (mut addr, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(plain.addr() as u64, PAGE as u64, &mut addr, &mut hold) }, 0);
    assert_eq!(unsafe { GetLastError() }, ERROR_NOT_FOUND);
    assert_ne!(unsafe { VirtualFree(plain, 0, MEM_RELEASE) }, 0);

    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let cpu = reserve_aperture(2);
    assert!(!cpu.is_null());
    assert_eq!(unsafe { map(cpu, 2, tokens.as_ptr()) }, cpu);

    let info = query(cpu.addr());
    assert_eq!(info.State, M_COMMIT);
    assert_eq!(info.Type, MEM_PRIVATE);
    assert_eq!(info.Protect, PAGE_READWRITE);

    assert_eq!(unsafe { acquire_physical_backing(cpu.addr() as u64, (2 * PAGE) as u64, &mut addr, &mut hold) }, 1);
    assert_eq!(addr, cpu.addr() as u64);
    assert_ne!(hold, 0);

    // Unmapping while held preserves the backing memory in place until hold release.
    assert_eq!(unsafe { map(cpu, 2, ptr::null()) }, cpu);
    assert_eq!(query(cpu.addr()).State, M_COMMIT);
    release_physical_backing(hold);
    assert_eq!(query(cpu.addr()).State, M_RESERVE);

    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn gpu_alias_resolves_to_held_cpu_view_even_after_cpu_unmap_and_free() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let cpu = reserve_aperture(2);
    let gpu = reserve_aperture(2);
    assert_eq!(unsafe { map(cpu, 2, tokens.as_ptr()) }, cpu);
    unsafe {
        cpu.cast::<u32>().write(0x1122_3344);
        cpu.cast::<u8>().add(PAGE).cast::<u32>().write(0x5566_7788);
    }

    let range = PageRange { mode: 0, source: 0, count: 2 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, cpu.addr(), 2) }, 0);
    // GPU alias must also use MEM_PRIVATE pages and not alter CPU-written contents.
    assert_eq!(query(gpu.addr()).Type, MEM_PRIVATE);

    let (mut addr, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, (2 * PAGE) as u64, &mut addr, &mut hold) }, 1);
    assert_eq!(addr, cpu.addr() as u64);

    // Unmap CPU view & free physical tokens while GPU hold lives: backing must stay readable!
    assert_eq!(unsafe { map(cpu, 2, ptr::null()) }, cpu);
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    assert_eq!(query(addr as usize).State, M_COMMIT);
    assert_eq!(unsafe { (addr as *const u32).read() }, 0x1122_3344);
    assert_eq!(unsafe { ((addr as usize + PAGE) as *const u32).read() }, 0x5566_7788);

    release_physical_backing(hold);
    assert_eq!(query(cpu.addr()).State, M_RESERVE);
    assert_eq!(query(gpu.addr()).State, M_RESERVE);
    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn gpu_alias_only_and_conflicting_runs_allocate_private_arena_and_split_runs() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 3];
    let mut count = 3usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let cpu = reserve_aperture(3);
    let gpu_a = reserve_aperture(3);
    let gpu_b = reserve_aperture(3);
    assert_eq!(unsafe { map(cpu, 3, tokens.as_ptr()) }, cpu);
    for i in 0..3usize {
        unsafe { cpu.cast::<u8>().add(i * PAGE).cast::<u32>().write(0xabcd_0000 + i as u32) };
    }
    let r0 = PageRange { mode: 0, source: 0, count: 3 };
    let b0 = Batch { destination: gpu_a.addr(), count: 1, ranges: &r0 };
    assert_eq!(unsafe { copy_page_mappings(1, &b0, cpu.addr(), 3) }, 0);

    // Second alias maps in conflicting order [2, 0, 1].
    let r1 = [PageRange { mode: 0, source: 2, count: 1 }, PageRange { mode: 0, source: 0, count: 2 }];
    let b1 = Batch { destination: gpu_b.addr(), count: 2, ranges: r1.as_ptr() };
    assert_eq!(unsafe { copy_page_mappings(1, &b1, cpu.addr(), 3) }, 0);

    // Unmap CPU view BEFORE any acquire so pages become GPU-alias-only.
    assert_eq!(unsafe { map(cpu, 3, ptr::null()) }, cpu);

    // Acquiring gpu_a allocates a single contiguous 3-page PrivateArena.
    let (mut addr_a, mut hold_a) = (0u64, 0u64);
    assert_eq!(
        unsafe { acquire_physical_backing(gpu_a.addr() as u64, (3 * PAGE) as u64, &mut addr_a, &mut hold_a) },
        1
    );
    assert_eq!(query(addr_a as usize).Type, MEM_PRIVATE);
    for i in 0..3usize {
        assert_eq!(unsafe { ((addr_a as usize + i * PAGE) as *const u32).read() }, 0xabcd_0000 + i as u32);
    }

    // Acquiring conflicting order gpu_b fails contiguous query with ERROR_NOT_SUPPORTED,
    // and returns 2 coalesced runs ([page 2], [page 0, page 1]) via Runs + ERROR_MORE_DATA check.
    let (mut dummy, mut hold_b) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu_b.addr() as u64, (3 * PAGE) as u64, &mut dummy, &mut hold_b) }, 0);
    assert_eq!(unsafe { GetLastError() }, ERROR_NOT_SUPPORTED);

    let mut runs = [BackingRun { address: 0, bytes: 0 }; 4];
    let mut run_count = 1u32;
    assert_eq!(
        unsafe {
            acquire_physical_backing_runs(
                gpu_b.addr() as u64,
                (3 * PAGE) as u64,
                runs.as_mut_ptr(),
                &mut run_count,
                &mut hold_b,
            )
        },
        0
    );
    assert_eq!(unsafe { GetLastError() }, ERROR_MORE_DATA);
    assert_eq!(run_count, 2);

    run_count = 4;
    assert_eq!(
        unsafe {
            acquire_physical_backing_runs(
                gpu_b.addr() as u64,
                (3 * PAGE) as u64,
                runs.as_mut_ptr(),
                &mut run_count,
                &mut hold_b,
            )
        },
        1
    );
    assert_eq!(run_count, 2);
    assert_eq!(runs[0], BackingRun { address: addr_a + 2 * PAGE as u64, bytes: PAGE as u64 });
    assert_eq!(runs[1], BackingRun { address: addr_a, bytes: (2 * PAGE) as u64 });

    // Freeing all physical tokens & apertures leaves the PrivateArena readable until BOTH holds drop.
    assert_eq!(unsafe { free(3, tokens.as_ptr()) }, 1);
    assert_eq!(query(addr_a as usize).State, M_COMMIT);
    release_physical_backing(hold_a);
    assert_eq!(query(addr_a as usize).State, M_COMMIT);
    release_physical_backing(hold_b);

    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu_a, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu_b, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn mapping_second_cpu_view_promotes_token_from_private_to_shared_section() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);
    let a = reserve_aperture(1);
    let b = reserve_aperture(1);
    assert_eq!(unsafe { map(a, 1, &token) }, a);
    assert_eq!(query(a.addr()).Type, MEM_PRIVATE);
    unsafe { a.cast::<u32>().write(0xdead_beef) };

    assert_eq!(unsafe { map(b, 1, &token) }, b);
    // Mapping a second CPU view must stay MEM_PRIVATE (PAGE_NOACCESS secondary alias)
    // until a CPU access on `b` triggers the VEH to lazily promote to SharedSection.
    assert_eq!(query(a.addr()).Type, MEM_PRIVATE);
    assert_eq!(query(b.addr()).State, M_COMMIT);
    assert_eq!(query(b.addr()).Protect, PAGE_NOACCESS);
    assert_eq!(unsafe { b.cast::<u32>().read() }, 0xdead_beef);
    unsafe { b.cast::<u32>().write(0xcafe_babe) };
    assert_eq!(unsafe { a.cast::<u32>().read() }, 0xcafe_babe);

    assert_eq!(unsafe { map(a, 1, ptr::null()) }, a);
    assert_eq!(unsafe { map(b, 1, ptr::null()) }, b);
    assert_eq!(query(a.addr()).State, M_RESERVE);
    assert_eq!(query(a.addr()).AllocationProtect, PAGE_NOACCESS);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(b, 0, MEM_RELEASE) }, 0);
}

/// A GPU tile import maps a whole private span as one host pointer, so the
/// hold must cover the whole span. The pages beside the one asked for are
/// released on their own, and a page that is gone while the GPU still maps
/// it makes the kernel refuse the submission.
#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn gpu_tile_hold_keeps_the_whole_private_span_mapped() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 4];
    let mut count = 4usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let aperture = reserve_aperture(4);
    assert!(!aperture.is_null());
    assert_eq!(unsafe { map(aperture, 4, tokens.as_ptr()) }, aperture);

    let p0 = aperture.addr();
    let (mut addr, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_gpu_tile(p0 as u64, PAGE as u64, &mut addr, &mut hold) }, 1);
    assert_eq!(addr, p0 as u64);

    // A sibling page of the same span is released on its own.
    let p1 = unsafe { aperture.add(PAGE) };
    assert_eq!(unsafe { map(p1, 1, ptr::null()) }, p1);
    // The GPU still maps the span, so the page stays.
    assert_eq!(query(p1.addr()).State, M_COMMIT);

    release_physical_backing(hold);
    assert_eq!(query(p1.addr()).State, M_RESERVE);

    // Unmap only the pages still mapped: a range over the unmapped p1 is refused.
    assert_eq!(unsafe { map(aperture, 1, ptr::null()) }, aperture);
    let p2 = unsafe { aperture.add(2 * PAGE) };
    assert_eq!(unsafe { map(p2, 2, ptr::null()) }, p2);
    assert_eq!(unsafe { free(4, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(aperture, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn partial_unmap_of_contiguous_private_span_preserves_live_siblings_and_holds() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 4];
    let mut count = 4usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let aperture = reserve_aperture(4);
    assert!(!aperture.is_null());
    assert_eq!(unsafe { map(aperture, 4, tokens.as_ptr()) }, aperture);

    let p0 = aperture.addr();
    let p1 = p0 + PAGE;
    let p2 = p0 + 2 * PAGE;
    let p3 = p0 + 3 * PAGE;
    unsafe {
        (p0 as *mut u32).write(0x1111_2222);
        (p1 as *mut u32).write(0x3333_4444);
        (p2 as *mut u32).write(0x5555_6666);
        (p3 as *mut u32).write(0x7777_8888);
    }

    let (mut addr, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(p0 as u64, PAGE as u64, &mut addr, &mut hold) }, 1);
    assert_eq!(addr, p0 as u64);

    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let reader_stop = std::sync::Arc::clone(&stop);
    let reader = std::thread::spawn(move || {
        while !reader_stop.load(Ordering::Acquire) {
            unsafe {
                assert_eq!((p0 as *const u32).read_volatile(), 0x1111_2222);
                assert_eq!((p2 as *const u32).read_volatile(), 0x5555_6666);
            }
        }
    });

    // Unmapping p1 must decommit p1 immediately despite p0's hold, without touching p0/p2/p3.
    assert_eq!(unsafe { map(p1 as *mut c_void, 1, ptr::null()) }, p1 as *mut c_void);
    assert_eq!(query(p1).State, M_RESERVE);
    assert_eq!(query(p0).State, M_COMMIT);
    assert_eq!(query(p2).State, M_COMMIT);
    assert_eq!(query(p3).State, M_COMMIT);

    // Remapping p1 commits only p1 back in place and restores its saved contents.
    assert_eq!(unsafe { map(p1 as *mut c_void, 1, &tokens[1]) }, p1 as *mut c_void);
    assert_eq!(query(p1).State, M_COMMIT);
    assert_eq!(unsafe { (p1 as *const u32).read() }, 0x3333_4444);

    // Unmapping p3 and held p0 keeps p0 committed while reader keeps reading p0/p2.
    assert_eq!(unsafe { map(p3 as *mut c_void, 1, ptr::null()) }, p3 as *mut c_void);
    assert_eq!(unsafe { map(p0 as *mut c_void, 1, ptr::null()) }, p0 as *mut c_void);
    assert_eq!(query(p3).State, M_RESERVE);
    assert_eq!(query(p0).State, M_COMMIT);

    stop.store(true, Ordering::Release);
    reader.join().unwrap();

    // Unmap remaining live siblings p1..=p2, then release p0's hold so the whole span collapses.
    assert_eq!(unsafe { map(p1 as *mut c_void, 2, ptr::null()) }, p1 as *mut c_void);
    assert_eq!(query(p0).State, M_COMMIT);
    release_physical_backing(hold);

    let final_info = query(p0);
    assert_eq!(final_info.State, M_RESERVE);
    assert_eq!(final_info.AllocationProtect, PAGE_NOACCESS);
    assert_eq!(unsafe { free(4, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(aperture, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn copy_page_mappings_can_unmap_and_remap_inside_contiguous_private_span() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 3];
    let mut count = 3usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let cpu = reserve_aperture(3);
    let gpu = reserve_aperture(3);
    assert_eq!(unsafe { map(cpu, 3, tokens.as_ptr()) }, cpu);
    for (i, word) in [0xaaaa_1111u32, 0xbbbb_2222, 0xcccc_3333].into_iter().enumerate() {
        unsafe { cpu.cast::<u8>().add(i * PAGE).cast::<u32>().write(word) };
    }

    // Batch-map 3 contiguous GPU alias pages into one PrivateSpan.
    let map_all = PageRange { mode: 0, source: 0, count: 3 };
    let batch_all = Batch { destination: gpu.addr(), count: 1, ranges: &map_all };
    assert_eq!(unsafe { copy_page_mappings(1, &batch_all, cpu.addr(), 3) }, 0);

    // Unmap the middle GPU alias page (mode 2 = unmap), decommitting page 1 only.
    let unmap_mid = PageRange { mode: 2, source: 0, count: 1 };
    let batch_unmap = Batch { destination: gpu.addr() + PAGE, count: 1, ranges: &unmap_mid };
    assert_eq!(unsafe { copy_page_mappings(1, &batch_unmap, cpu.addr(), 3) }, 0);
    assert_eq!(query(gpu.addr() + PAGE).State, M_RESERVE);
    assert_eq!(query(gpu.addr()).State, M_COMMIT);
    assert_eq!(query(gpu.addr() + 2 * PAGE).State, M_COMMIT);

    // Remap page 1 back into the decommitted PrivateSpan hole (old=None, AllocationProtect=PAGE_READWRITE).
    let remap_mid = PageRange { mode: 0, source: 2, count: 1 };
    let batch_remap = Batch { destination: gpu.addr() + PAGE, count: 1, ranges: &remap_mid };
    assert_eq!(unsafe { copy_page_mappings(1, &batch_remap, cpu.addr(), 3) }, 0);
    assert_eq!(query(gpu.addr() + PAGE).State, M_COMMIT);
    assert_eq!(unsafe { gpu.cast::<u8>().add(PAGE).cast::<u32>().read() }, 0xcccc_3333);
    let (mut remapped_backing, mut remapped_hold) = (0u64, 0u64);
    assert_eq!(
        unsafe {
            acquire_physical_backing((gpu.addr() + PAGE) as u64, PAGE as u64, &mut remapped_backing, &mut remapped_hold)
        },
        1
    );
    assert_eq!(remapped_backing, (cpu.addr() + 2 * PAGE) as u64);
    assert_eq!(unsafe { (remapped_backing as *const u32).read() }, 0xcccc_3333);
    release_physical_backing(remapped_hold);

    // Unmap all GPU aliases and CPU views and release apertures cleanly.
    let unmap_all = PageRange { mode: 2, source: 0, count: 3 };
    let batch_clear = Batch { destination: gpu.addr(), count: 1, ranges: &unmap_all };
    assert_eq!(unsafe { copy_page_mappings(1, &batch_clear, cpu.addr(), 3) }, 0);
    assert_eq!(unsafe { map(cpu, 3, ptr::null()) }, cpu);
    assert_eq!(unsafe { free(3, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn gpu_pool_then_plain_cpu_view_upgrades_backing_and_keeps_mem_private() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 4];
    let mut count = 4usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let gpu_pool = reserve_aperture(4);
    let cpu_view = unsafe { virtual_alloc(ptr::null_mut(), 4 * PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    let gpu_alias2 = reserve_aperture(4);
    assert!(!gpu_pool.is_null() && !cpu_view.is_null() && !gpu_alias2.is_null());

    // 1. Map into (0x23, 0x2404) GPU pool first -> canonical MEM_PRIVATE backing starts there.
    assert_eq!(unsafe { map(gpu_pool, 4, tokens.as_ptr()) }, gpu_pool);
    assert_eq!(query(gpu_pool.addr()).Type, MEM_PRIVATE);
    assert_eq!(query(gpu_pool.addr()).Protect, PAGE_READWRITE);

    // 2. Map into (0x21, PAGE_READWRITE) CPU view -> upgrades canonical backing to cpu_view
    // and demotes gpu_pool to PAGE_NOACCESS without promoting to SharedSection.
    assert_eq!(unsafe { map(cpu_view, 4, tokens.as_ptr()) }, cpu_view);
    assert_eq!(query(cpu_view.addr()).Type, MEM_PRIVATE);
    assert_eq!(query(cpu_view.addr()).Protect, PAGE_READWRITE);
    assert_eq!(query(gpu_pool.addr()).State, M_COMMIT);
    assert_eq!(query(gpu_pool.addr()).Protect, PAGE_NOACCESS);

    // 3. Map into 2nd GPU alias -> secondary PAGE_NOACCESS view, cpu_view stays MEM_PRIVATE.
    assert_eq!(unsafe { map(gpu_alias2, 4, tokens.as_ptr()) }, gpu_alias2);
    assert_eq!(query(gpu_alias2.addr()).State, M_COMMIT);
    assert_eq!(query(gpu_alias2.addr()).Protect, PAGE_NOACCESS);
    assert_eq!(query(cpu_view.addr()).Type, MEM_PRIVATE);

    unsafe { cpu_view.cast::<u32>().write(0x5a5a_c3c3) };
    assert_eq!(query(cpu_view.addr()).Type, MEM_PRIVATE);

    let (mut b1, mut h1) = (0u64, 0u64);
    let (mut b2, mut h2) = (0u64, 0u64);
    let (mut b3, mut h3) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu_pool.addr() as u64, (4 * PAGE) as u64, &mut b1, &mut h1) }, 1);
    assert_eq!(unsafe { acquire_physical_backing(cpu_view.addr() as u64, (4 * PAGE) as u64, &mut b2, &mut h2) }, 1);
    assert_eq!(unsafe { acquire_physical_backing(gpu_alias2.addr() as u64, (4 * PAGE) as u64, &mut b3, &mut h3) }, 1);
    assert_eq!(b1, cpu_view.addr() as u64);
    assert_eq!(b2, cpu_view.addr() as u64);
    assert_eq!(b3, cpu_view.addr() as u64);

    release_physical_backing(h1);
    release_physical_backing(h2);
    release_physical_backing(h3);

    assert_eq!(unsafe { map(gpu_pool, 4, ptr::null()) }, gpu_pool);
    assert_eq!(unsafe { map(cpu_view, 4, ptr::null()) }, cpu_view);
    assert_eq!(unsafe { map(gpu_alias2, 4, ptr::null()) }, gpu_alias2);
    assert_eq!(unsafe { free(4, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(gpu_pool, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(cpu_view, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(gpu_alias2, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn remapping_held_deferred_slot_as_secondary_alias_keeps_page_readwrite() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let gpu_slot = reserve_aperture(1);
    let cpu_view = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!gpu_slot.is_null() && !cpu_view.is_null());

    // Pin gpu_slot with token 0, then unmap gpu_slot so it enters deferred_unmaps while held.
    assert_eq!(unsafe { map(gpu_slot, 1, &tokens[0]) }, gpu_slot);
    let (mut addr, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu_slot.addr() as u64, PAGE as u64, &mut addr, &mut hold) }, 1);
    assert_eq!(addr, gpu_slot.addr() as u64);
    assert_ne!(hold, 0);
    assert_eq!(unsafe { map(gpu_slot, 1, ptr::null()) }, gpu_slot);

    // Map token 1 into the CPU view, then reuse held gpu_slot for token 1 (SecondaryAlias).
    assert_eq!(unsafe { map(cpu_view, 1, &tokens[1]) }, cpu_view);
    assert_eq!(unsafe { map(gpu_slot, 1, &tokens[1]) }, gpu_slot);

    let info = query(gpu_slot.addr());
    assert_eq!(info.State, M_COMMIT);
    assert_eq!(info.Protect, PAGE_READWRITE);

    release_physical_backing(hold);
    assert_eq!(unsafe { map(gpu_slot, 1, ptr::null()) }, gpu_slot);
    assert_eq!(unsafe { map(cpu_view, 1, ptr::null()) }, cpu_view);
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(gpu_slot, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(cpu_view, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn deferred_unmapped_held_page_returns_invalid_address_not_not_found() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let aperture = reserve_aperture(1);
    assert!(!aperture.is_null());
    assert_eq!(unsafe { map(aperture, 1, &token) }, aperture);

    let (mut addr, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(aperture.addr() as u64, PAGE as u64, &mut addr, &mut hold) }, 1);
    assert_ne!(hold, 0);

    // Unmap while held: page remains committed in `deferred_unmaps` until `hold` drops.
    // Re-acquiring that unmapped aperture page must fail with ERROR_INVALID_ADDRESS,
    // never ERROR_NOT_FOUND (which would trick d3d12 into an unpinned direct import).
    assert_eq!(unsafe { map(aperture, 1, ptr::null()) }, aperture);
    let (mut second_addr, mut second_hold) = (0u64, 0u64);
    assert_eq!(
        unsafe { acquire_physical_backing(aperture.addr() as u64, PAGE as u64, &mut second_addr, &mut second_hold,) },
        0
    );
    assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_ADDRESS);

    release_physical_backing(hold);
    // An unmapped page in a live XMem aperture also fails with ERROR_INVALID_ADDRESS,
    // not ERROR_NOT_FOUND.
    assert_eq!(unsafe { map(aperture, 1, &token) }, aperture);
    assert_eq!(unsafe { map(aperture, 1, ptr::null()) }, aperture);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(aperture, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn resolve_backings_does_not_coalesce_across_private_view_and_shared_section() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let span = reserve_aperture(2);
    let alias = reserve_aperture(1);
    assert!(!span.is_null() && !alias.is_null());

    // Map [t0, t1] contiguously into `span`, then map a second CPU view of `t1`
    // and touch it so `t1` promotes to SharedSection while `t0` stays PrivateView.
    assert_eq!(unsafe { map(span, 2, tokens.as_ptr()) }, span);
    unsafe { span.cast::<u32>().write(0x1111_0000) };
    assert_eq!(unsafe { map(alias, 1, &tokens[1]) }, alias);
    unsafe { alias.cast::<u32>().write(0x2222_0000) };

    assert_eq!(query(span.addr()).Type, MEM_PRIVATE);
    assert_ne!(query(span.addr() + PAGE).Type, MEM_PRIVATE);

    let mut runs = [BackingRun { address: 0, bytes: 0 }; 4];
    let mut run_count = 4u32;
    let mut hold = 0u64;
    assert_eq!(
        unsafe {
            acquire_physical_backing_runs(
                span.addr() as u64,
                (2 * PAGE) as u64,
                runs.as_mut_ptr(),
                &mut run_count,
                &mut hold,
            )
        },
        1
    );
    assert_eq!(run_count, 2, "PrivateView and SharedSection must remain separate runs");
    assert_eq!(runs[0], BackingRun { address: span.addr() as u64, bytes: PAGE as u64 });
    assert_eq!(runs[1], BackingRun { address: (span.addr() + PAGE) as u64, bytes: PAGE as u64 });

    release_physical_backing(hold);
    assert_eq!(unsafe { map(alias, 1, ptr::null()) }, alias);
    assert_eq!(unsafe { map(span, 2, ptr::null()) }, span);
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(alias, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(span, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn unheld_private_arena_adopts_new_cpu_view_without_section_promotion() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let initial = reserve_aperture(1);
    let gpu = reserve_aperture(1);
    let cpu = reserve_aperture(1);
    assert!(!initial.is_null() && !gpu.is_null() && !cpu.is_null());

    assert_eq!(unsafe { map(initial, 1, &token) }, initial);
    unsafe { initial.cast::<u32>().write(0x1234_5678) };
    let range = PageRange { mode: 0, source: 0, count: 1 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, initial.addr(), 1) }, 0);
    assert_eq!(unsafe { map(initial, 1, ptr::null()) }, initial);

    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_ne!(backing, gpu.addr() as u64);
    unsafe { (backing as *mut u32).write(0xaabb_ccdd) };
    release_physical_backing(hold);

    // After the arena hold is released, mapping a new CPU view should adopt it as a
    // zero-copy private view instead of keeping a SecondaryAlias and promoting to SharedSection.
    assert_eq!(unsafe { map(cpu, 1, &token) }, cpu);
    let info = query(cpu.addr());
    assert_eq!(info.Type, MEM_PRIVATE);
    assert_eq!(info.Protect, PAGE_READWRITE);
    assert_eq!(unsafe { cpu.cast::<u32>().read() }, 0xaabb_ccdd);

    let (mut next, mut next_hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut next, &mut next_hold) }, 1);
    assert_eq!(next, cpu.addr() as u64);
    unsafe { (next as *mut u32).write(0x55aa_55aa) };
    assert_eq!(unsafe { cpu.cast::<u32>().read() }, 0x55aa_55aa);

    release_physical_backing(next_hold);
    assert_eq!(unsafe { map(gpu, 1, ptr::null()) }, gpu);
    assert_eq!(unsafe { map(cpu, 1, ptr::null()) }, cpu);
    assert_eq!(unsafe { free(1, &token) }, 1);
    for a in [initial, gpu, cpu] {
        assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn held_private_arena_promotion_notifies_invalidation_and_keeps_hold_live() {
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
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let initial = reserve_aperture(1);
    let gpu = reserve_aperture(1);
    let cpu = reserve_aperture(1);
    assert!(!initial.is_null() && !gpu.is_null() && !cpu.is_null());

    assert_eq!(unsafe { map(initial, 1, &token) }, initial);
    unsafe { initial.cast::<u32>().write(0x1234_5678) };
    let range = PageRange { mode: 0, source: 0, count: 1 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, initial.addr(), 1) }, 0);
    assert_eq!(unsafe { map(initial, 1, ptr::null()) }, initial);

    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_ne!(backing, gpu.addr() as u64);

    // Map `cpu` while the PrivateArena hold is still live and touch it to promote to SharedSection.
    assert_eq!(unsafe { map(cpu, 1, &token) }, cpu);
    let promoted = unsafe { cpu.cast::<u32>().read() };
    assert_eq!(promoted, 0x1234_5678);

    {
        let recorded = EVENTS.lock().unwrap();
        assert!(recorded.contains(&(gpu.addr() as u64, PAGE as u64)));
        assert!(recorded.contains(&(cpu.addr() as u64, PAGE as u64)));
    }
    // The held arena pointer stays committed MEM_PRIVATE/PAGE_READWRITE until its hold releases.
    let old_info = query(backing as usize);
    assert_eq!(old_info.State, M_COMMIT);
    assert_eq!(old_info.Type, MEM_PRIVATE);
    assert_eq!(old_info.Protect, PAGE_READWRITE);

    // Re-acquiring the GPU alias now resolves to the promoted SharedSection view, coherent with `cpu`.
    let (mut next, mut next_hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut next, &mut next_hold) }, 1);
    assert_eq!(next, gpu.addr() as u64);
    unsafe { (next as *mut u32).write(0x55aa_55aa) };
    assert_eq!(unsafe { cpu.cast::<u32>().read() }, 0x55aa_55aa);

    unsafe { set_backing_invalidation_callback(None) };
    release_physical_backing(next_hold);
    release_physical_backing(hold);
    assert_eq!(unsafe { map(gpu, 1, ptr::null()) }, gpu);
    assert_eq!(unsafe { map(cpu, 1, ptr::null()) }, cpu);
    assert_eq!(unsafe { free(1, &token) }, 1);
    for a in [initial, gpu, cpu] {
        assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn is_physical_backed_does_not_allocate_private_arena_for_unbacked_gpu_alias() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let initial = reserve_aperture(1);
    let gpu = reserve_aperture(1);
    let cpu = reserve_aperture(1);
    assert!(!initial.is_null() && !gpu.is_null() && !cpu.is_null());

    assert_eq!(unsafe { map(initial, 1, &token) }, initial);
    unsafe { initial.cast::<u32>().write(0x1234_5678) };
    let range = PageRange { mode: 0, source: 0, count: 1 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, initial.addr(), 1) }, 0);
    // Copying a GPU alias preserves its alias contents for D3D12 CPU reads (`buffer-remap`).
    assert_eq!(unsafe { gpu.cast::<u32>().read() }, 0x1234_5678);

    // Unmapping `initial` leaves `token` Unbacked while `gpu` remains mapped.
    assert_eq!(unsafe { map(initial, 1, ptr::null()) }, initial);
    assert_eq!(is_physical_backed(gpu.addr() as u64, PAGE as u64), 1);
    assert_eq!(is_physical_backed(initial.addr() as u64, PAGE as u64), 0);

    // Because `is_physical_backed` is read-only and did not allocate a PrivateArena,
    // mapping `cpu` adopts the token directly as MEM_PRIVATE zero-copy.
    assert_eq!(unsafe { map(cpu, 1, &token) }, cpu);
    let info = query(cpu.addr());
    assert_eq!(info.Type, MEM_PRIVATE);
    assert_eq!(info.Protect, PAGE_READWRITE);
    assert_eq!(unsafe { cpu.cast::<u32>().read() }, 0x1234_5678);

    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(gpu.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_eq!(backing, cpu.addr() as u64);

    release_physical_backing(hold);
    assert_eq!(unsafe { map(gpu, 1, ptr::null()) }, gpu);
    assert_eq!(unsafe { map(cpu, 1, ptr::null()) }, cpu);
    assert_eq!(unsafe { free(1, &token) }, 1);
    for a in [initial, gpu, cpu] {
        assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn classify_counts_pages_by_backing_and_hold_without_changing_them() {
    let _guard = crate::physical_pages::backing_mode(false);
    let classify = |at: *mut c_void, pages: usize| {
        let mut kinds = [0u64; CLASSIFY_KINDS];
        let ok = unsafe { classify_physical_range(at.addr() as u64, (pages * PAGE) as u64, &mut kinds) };
        (ok, kinds.map(|bytes| bytes / PAGE as u64))
    };
    let plain = unsafe { VirtualAlloc(ptr::null(), PAGE, M_RESERVE | M_COMMIT, PAGE_READWRITE) };
    assert_eq!(classify(plain, 1).0, 0);
    assert_eq!(unsafe { GetLastError() }, ERROR_NOT_FOUND);
    assert_ne!(unsafe { VirtualFree(plain, 0, MEM_RELEASE) }, 0);

    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let a = reserve_aperture(3);
    let b = reserve_aperture(1);
    let gpu = reserve_aperture(1);
    assert_eq!(unsafe { map(a, 2, tokens.as_ptr()) }, a);
    // Two private views and a page XMem does not map.
    assert_eq!(classify(a, 3), (1, [2, 0, 0, 0, 1, 0]));

    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(a.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_eq!(classify(a, 2), (1, [2, 0, 0, 0, 0, 1]));
    release_physical_backing(hold);

    // A second CPU view promotes the second page to a section on first access.
    let second = unsafe { a.cast::<u8>().add(PAGE) };
    assert_eq!(unsafe { map(b, 1, &tokens[1]) }, b);
    unsafe { b.cast::<u32>().write(7) };
    assert_eq!(classify(a, 2), (1, [1, 0, 1, 0, 0, 0]));
    assert_eq!(unsafe { second.cast::<u32>().read() }, 7);

    // A GPU alias of a token without a CPU view has no backing until acquired,
    // and classifying it does not create one.
    let range = PageRange { mode: 0, source: 0, count: 1 };
    let batch = Batch { destination: gpu.addr(), count: 1, ranges: &range };
    assert_eq!(unsafe { copy_page_mappings(1, &batch, a.addr(), 1) }, 0);
    assert_eq!(unsafe { map(a, 1, ptr::null()) }, a);
    assert_eq!(classify(gpu, 1), (1, [0, 0, 0, 1, 0, 0]));
    assert_eq!(classify(gpu, 1), (1, [0, 0, 0, 1, 0, 0]));

    assert_eq!(unsafe { map(gpu, 1, ptr::null()) }, gpu);
    assert_eq!(unsafe { map(b, 1, ptr::null()) }, b);
    assert_eq!(unsafe { map(second.cast(), 1, ptr::null()) }, second.cast());
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    for at in [a, b, gpu] {
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn second_mapping_of_a_held_page_is_the_same_memory_with_section_backing() {
    let _guard = crate::physical_pages::backing_mode(true);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);
    let a = reserve_aperture(1);
    let b = reserve_aperture(1);
    assert_eq!(unsafe { map(a, 1, &token) }, a);
    assert_eq!(query(a.addr()).Type, MEM_MAPPED);
    unsafe { a.cast::<u32>().write(0xdead_beef) };

    // A host import holds the page before the title maps it again.
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(a.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_eq!(unsafe { map(b, 1, &token) }, b);
    assert_eq!(query(b.addr()).Type, MEM_MAPPED);
    assert_ne!(query(b.addr()).Protect, PAGE_NOACCESS, "the second mapping needs no promotion");
    assert_eq!(unsafe { b.cast::<u32>().read() }, 0xdead_beef);
    unsafe { b.cast::<u32>().write(0xcafe_babe) };
    assert_eq!(unsafe { a.cast::<u32>().read() }, 0xcafe_babe);
    release_physical_backing(hold);

    assert_eq!(unsafe { map(a, 1, ptr::null()) }, a);
    assert_eq!(unsafe { map(b, 1, ptr::null()) }, b);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(b, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn mapping_state_seqlock_tracks_active_and_completed_mutations() {
    let _guard = crate::physical_pages::backing_mode(true);
    let state = unsafe { &*super::physical_mapping_state() };
    let initial = state.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!(initial & 0xffff, 0, "no active mutation at rest");

    {
        let _outer = super::MappingMutationGuard::enter();
        let during_outer = state.load(std::sync::atomic::Ordering::Acquire);
        assert_eq!(during_outer & 0xffff, 1);
        assert!(during_outer > initial);
        {
            let _inner = super::MappingMutationGuard::enter();
            let during_inner = state.load(std::sync::atomic::Ordering::Acquire);
            assert_eq!(during_inner & 0xffff, 2);
            assert!(during_inner > during_outer);
        }
        assert_eq!(state.load(std::sync::atomic::Ordering::Acquire) & 0xffff, 1);
    }
    let after_guard = state.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!(after_guard & 0xffff, 0);
    assert_eq!((after_guard - initial) >> 16, 4);

    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);
    let aperture = reserve_aperture(1);
    assert!(!aperture.is_null());

    let before_map = state.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!(unsafe { map(aperture, 1, &token) }, aperture);
    let after_map = state.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!(after_map & 0xffff, 0);
    assert!(after_map > before_map);

    assert_eq!(unsafe { map(aperture, 1, ptr::null()) }, aperture);
    let after_unmap = state.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!(after_unmap & 0xffff, 0);
    assert!(after_unmap > after_map);

    assert_eq!(unsafe { free(1, &token) }, 1);
    let after_free = state.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!(after_free & 0xffff, 0);
    assert!(after_free > after_unmap);
    assert_ne!(unsafe { VirtualFree(aperture, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn second_cpu_aperture_mapping_eagerly_promotes_unheld_page_to_section() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let cpu1 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    let cpu2 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!cpu1.is_null() && !cpu2.is_null());

    assert_eq!(unsafe { map(cpu1, 1, &token) }, cpu1);
    assert_eq!(query(cpu1.addr()).Type, MEM_PRIVATE);
    unsafe { cpu1.cast::<u32>().write(0x1122_aabb) };

    // Mapping a second CPU aperture (0x21) eagerly promotes the unheld page to SharedSection.
    assert_eq!(unsafe { map(cpu2, 1, &token) }, cpu2);
    assert_eq!(query(cpu1.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu1.addr()).Protect, PAGE_READWRITE);
    assert_eq!(query(cpu2.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu2.addr()).Protect, PAGE_READWRITE);
    assert_eq!(unsafe { cpu2.cast::<u32>().read() }, 0x1122_aabb);
    unsafe { cpu2.cast::<u32>().write(0x3344_ccdd) };
    assert_eq!(unsafe { cpu1.cast::<u32>().read() }, 0x3344_ccdd);

    // A later host import hold on cpu1 does not break access through cpu2.
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(cpu1.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_eq!(unsafe { cpu2.cast::<u32>().read() }, 0x3344_ccdd);
    unsafe { cpu2.cast::<u32>().write(0x5566_eeff) };
    assert_eq!(unsafe { cpu1.cast::<u32>().read() }, 0x5566_eeff);
    release_physical_backing(hold);

    assert_eq!(unsafe { map(cpu1, 1, ptr::null()) }, cpu1);
    assert_eq!(unsafe { map(cpu2, 1, ptr::null()) }, cpu2);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu1, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(cpu2, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn transient_access_hold_does_not_block_secondary_alias_promotion() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let cpu1 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    let cpu2 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!cpu1.is_null() && !cpu2.is_null());

    assert_eq!(unsafe { map(cpu1, 1, &token) }, cpu1);
    unsafe { cpu1.cast::<u32>().write(0x7788_99aa) };

    // Hold cpu1 transiently via TuxBoxAcquirePhysicalAccess (not a GPU import).
    let mut run = BackingRun { address: 0, bytes: 0 };
    let mut run_count = 1u32;
    let mut access_hold = 0u64;
    assert_eq!(
        unsafe { acquire_physical_access(cpu1.addr() as u64, PAGE as u64, &mut run, &mut run_count, &mut access_hold) },
        1
    );
    assert_ne!(access_hold, 0);

    // While transiently held, mapping cpu2 leaves cpu2 as a PAGE_NOACCESS secondary alias.
    assert_eq!(unsafe { map(cpu2, 1, &token) }, cpu2);
    assert_eq!(query(cpu2.addr()).Protect, PAGE_NOACCESS);

    // Release the transient access hold asynchronously; VEH must retry and promote both cleanly.
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(5));
        release_physical_backing(access_hold);
    });

    assert_eq!(unsafe { cpu2.cast::<u32>().read() }, 0x7788_99aa);
    unsafe { cpu2.cast::<u32>().write(0xabcd_ef01) };
    releaser.join().unwrap();

    assert_eq!(query(cpu1.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu2.addr()).Type, MEM_MAPPED);
    assert_eq!(unsafe { cpu1.cast::<u32>().read() }, 0xabcd_ef01);

    assert_eq!(unsafe { map(cpu1, 1, ptr::null()) }, cpu1);
    assert_eq!(unsafe { map(cpu2, 1, ptr::null()) }, cpu2);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu1, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(cpu2, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn adjacent_private_views_in_separate_spans_are_not_merged() {
    const SPAN_CHUNK: usize = 64 * PAGE;
    let _guard = crate::physical_pages::backing_mode(false);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);

    let cpu = unsafe { virtual_alloc(ptr::null_mut(), 3 * SPAN_CHUNK, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!cpu.is_null());
    let boundary = (cpu.addr() + PAGE).next_multiple_of(SPAN_CHUNK);
    let page_before = (boundary - PAGE) as *mut c_void;
    let page_at = boundary as *mut c_void;
    assert!(boundary + PAGE <= cpu.addr() + 3 * SPAN_CHUNK);

    assert_eq!(unsafe { map(page_before, 1, &tokens[0]) }, page_before);
    assert_eq!(unsafe { map(page_at, 1, &tokens[1]) }, page_at);
    assert_ne!(query(page_before.addr()).AllocationBase, query(page_at.addr()).AllocationBase);

    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(
        unsafe { acquire_physical_backing(page_before.addr() as u64, (2 * PAGE) as u64, &mut backing, &mut hold) },
        0
    );
    assert_eq!(unsafe { GetLastError() }, ERROR_NOT_SUPPORTED);

    let mut runs = [BackingRun { address: 0, bytes: 0 }; 4];
    let mut run_count = runs.len() as u32;
    assert_eq!(
        unsafe {
            acquire_physical_backing_runs(
                page_before.addr() as u64,
                (2 * PAGE) as u64,
                runs.as_mut_ptr(),
                &mut run_count,
                &mut hold,
            )
        },
        1
    );
    assert_eq!(run_count, 2);
    assert_eq!(runs[0], BackingRun { address: page_before.addr() as u64, bytes: PAGE as u64 });
    assert_eq!(runs[1], BackingRun { address: page_at.addr() as u64, bytes: PAGE as u64 });
    release_physical_backing(hold);

    assert_eq!(unsafe { map(page_before, 1, ptr::null()) }, page_before);
    assert_eq!(unsafe { map(page_at, 1, ptr::null()) }, page_at);
    assert_eq!(unsafe { free(2, tokens.as_mut_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn secondary_alias_read_succeeds_via_readonly_mirror_while_canonical_span_is_import_held() {
    let _guard = crate::physical_pages::backing_mode(false);
    let mut token = 0u64;
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, &mut token) }, 1);

    let cpu1 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    let cpu2 = unsafe { virtual_alloc(ptr::null_mut(), PAGE, 0x2040_2000, 0x21, PAGE_READWRITE) };
    assert!(!cpu1.is_null() && !cpu2.is_null());

    assert_eq!(unsafe { map(cpu1, 1, &token) }, cpu1);
    unsafe { cpu1.cast::<u32>().write(0x1357_2468) };

    // Hold cpu1 with a real GPU import hold so eager/fault promotion hits ERROR_BUSY.
    let (mut backing, mut hold) = (0u64, 0u64);
    assert_eq!(unsafe { acquire_physical_backing(cpu1.addr() as u64, PAGE as u64, &mut backing, &mut hold) }, 1);
    assert_ne!(hold, 0);

    assert_eq!(unsafe { map(cpu2, 1, &token) }, cpu2);
    assert_eq!(query(cpu2.addr()).Protect, PAGE_NOACCESS);

    // CPU read on the held secondary alias succeeds via PAGE_READONLY mirror while canonical stays MEM_PRIVATE.
    assert_eq!(unsafe { cpu2.cast::<u32>().read() }, 0x1357_2468);
    assert_eq!(query(cpu2.addr()).Protect, PAGE_READONLY);
    assert_eq!(query(cpu1.addr()).Type, MEM_PRIVATE);

    // Releasing the import hold lets the next write trap and promote both views to SharedSection.
    release_physical_backing(hold);
    unsafe { cpu2.cast::<u32>().write(0x2468_1357) };
    assert_eq!(query(cpu1.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu2.addr()).Type, MEM_MAPPED);
    assert_eq!(query(cpu2.addr()).Protect, PAGE_READWRITE);
    assert_eq!(unsafe { cpu1.cast::<u32>().read() }, 0x2468_1357);

    assert_eq!(unsafe { map(cpu1, 1, ptr::null()) }, cpu1);
    assert_eq!(unsafe { map(cpu2, 1, ptr::null()) }, cpu2);
    assert_eq!(unsafe { free(1, &token) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu1, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(cpu2, 0, MEM_RELEASE) }, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc2, which Miri cannot emulate")]
fn a_graphics_reservation_the_cpu_cannot_map_is_still_gpu_address_space() {
    // ProjectScarlett reserves its streamed GPU address space with the graphics
    // profile alone and maps pages into it only from a queue. Without an ID,
    // every one of those page mappings was refused.
    let gpu = unsafe { virtual_alloc(ptr::null_mut(), 4 * PAGE, 0x2040_2000, 0x3, 0x801) };
    assert!(!gpu.is_null(), "reserve failed: {}", unsafe { GetLastError() });
    let page = u64::try_from(PAGE).unwrap();
    let base = gpu.addr() as u64;
    assert_ne!(super::super::reservations::query(base + page, page), 0);
    assert_eq!(super::super::reservations::query(base, 4 * page), super::super::reservations::query(base + page, page));
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc2, which Miri cannot emulate")]
fn a_released_graphics_reservation_loses_its_id_and_a_smaller_one_does_not_take_it() {
    // The check asks about the reservation's last page only, which must still
    // tell a released or re-reserved range from the original.
    let gpu = unsafe { virtual_alloc(ptr::null_mut(), 8 * PAGE, 0x2040_2000, 0x3, 0x801) };
    assert!(!gpu.is_null());
    let (base, page) = (gpu.addr() as u64, u64::try_from(PAGE).unwrap());
    assert_ne!(super::super::reservations::query(base, page), 0);
    assert_ne!(unsafe { VirtualFree(gpu, 0, MEM_RELEASE) }, 0);
    assert_eq!(super::super::reservations::query(base, page), 0);
    // A plain, shorter reservation at the same address is not the old one.
    let again = unsafe { VirtualAlloc(gpu, 4 * PAGE, M_RESERVE, PAGE_NOACCESS) };
    if !again.is_null() {
        assert_eq!(super::super::reservations::query(base, page), 0);
        assert_ne!(unsafe { VirtualFree(again, 0, MEM_RELEASE) }, 0);
    }
}

/// A host that cannot import a section asks for private backing (#656): the
/// next page mapped is private memory, which such a host imports directly,
/// while a page mapped before keeps its section.
#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx, which Miri cannot emulate")]
fn preferring_private_backing_backs_new_mappings_privately() {
    let _guard = crate::physical_pages::backing_mode(true);
    let mut tokens = [0u64; 2];
    let mut count = 2usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let before = reserve_aperture(1);
    let after = reserve_aperture(1);
    assert_eq!(unsafe { map(before, 1, &tokens[0]) }, before);
    assert_eq!(query(before.addr()).Type, MEM_MAPPED);

    assert_eq!(crate::physical_pages::prefer_private_backing(), 1);
    assert_eq!(unsafe { map(after, 1, &tokens[1]) }, after);
    assert_eq!(query(after.addr()).Type, MEM_PRIVATE, "a page mapped after the request is private memory");
    assert_eq!(query(before.addr()).Type, MEM_MAPPED, "a page mapped before keeps its section");
    unsafe { after.cast::<u32>().write(0x0656_0656) };
    assert_eq!(unsafe { after.cast::<u32>().read() }, 0x0656_0656);

    assert_eq!(unsafe { map(before, 1, ptr::null()) }, before);
    assert_eq!(unsafe { map(after, 1, ptr::null()) }, after);
    assert_eq!(unsafe { free(2, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(before, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(after, 0, MEM_RELEASE) }, 0);
}
