use super::*;
use crate::physical_pages::{allocate, free, map};
use crate::virtual_memory::virtual_alloc;
use core::ptr;
use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_range_reports_the_class_of_each_mapped_page_and_unmapped_ones() {
    // Without the Series X split every page is GPU-optimal. Asking for
    // standard pages here would move the allocator for the tests after it.
    let mut tokens = [0u64; 1];
    let mut count = 1usize;
    assert_eq!(unsafe { allocate(super::super::FLAGS, &mut count, tokens.as_mut_ptr()) }, 1);
    let cpu = unsafe { virtual_alloc(ptr::null_mut(), 2 * PAGE, 0x2040_2000, 0x23, 0x2404) };
    assert!(!cpu.is_null());
    assert_eq!(unsafe { map(cpu, 1, tokens.as_ptr()) }, cpu);
    let base = cpu.addr() as u64;
    let page = PAGE as u64;
    let expected = OPTIMAL;
    assert_eq!(memory_classes(base, page), expected);
    assert_eq!(memory_classes(base + 10, 100), expected);
    assert_eq!(memory_classes(base + page, page), OTHER);
    assert_eq!(memory_classes(base, 2 * page), expected | OTHER);
    assert_eq!(memory_classes(base, 0), 0);
    // Leave the shared pool as other tests expect it.
    assert_eq!(unsafe { map(cpu, 1, ptr::null()) }, cpu);
    assert_eq!(unsafe { free(1, tokens.as_ptr()) }, 1);
    assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
}

#[test]
fn the_census_counts_each_class_by_how_the_title_sees_it() {
    let seen = |optimal, cpu_views, aliases, tiled| Seen { optimal, cpu_views, aliases, tiled };
    let [optimal, standard] = tally([
        seen(true, 1, 1, true),
        seen(true, 2, 2, false),
        seen(true, 0, 1, true),
        seen(false, 1, 2, false),
        seen(false, 0, 0, false),
    ]);
    assert_eq!(optimal, Side { pages: 3, cpu_mapped: 2, cpu_aliased: 1, gpu_aliased: 1, tiled: 2 });
    assert_eq!(standard, Side { pages: 2, cpu_mapped: 1, cpu_aliased: 0, gpu_aliased: 1, tiled: 0 });
}

#[test]
fn an_empty_pool_counts_nothing() {
    assert_eq!(tally([]), [Side::default(); 2]);
}
