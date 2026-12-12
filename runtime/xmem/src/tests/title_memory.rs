use super::*;
use crate::virtual_memory::virtual_alloc;
use core::ptr;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualFree};

const PAGE: u64 = 64 << 10;

fn title_bytes() -> [u64; 2] {
    let mut words = [0u64; 2];
    // SAFETY: the export writes two u64s into the local array.
    unsafe { title_memory_bytes(&mut words) };
    words
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn the_provider_sees_the_titles_committed_virtual_memory() {
    // The totals are the process's: other tests running beside this one move
    // them too. An attempt they disturbed is tried again; a wrong count is
    // wrong in every attempt.
    let mut seen = Vec::new();
    for _ in 0..50 {
        let before = title_bytes();
        // SAFETY: a new reservation at an address the OS picks, released below.
        let cpu =
            unsafe { virtual_alloc(ptr::null_mut(), 2 * PAGE as usize, MEM_COMMIT | MEM_RESERVE, 0x1, PAGE_READWRITE) };
        assert!(!cpu.is_null());
        let during = title_bytes();
        // SAFETY: `cpu` is the reservation made above.
        assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
        super::committed::forget_virtual(cpu.addr());
        let after = title_bytes();
        let grew = [during[0].wrapping_sub(before[0]), during[1].wrapping_sub(before[1])];
        if grew == [2 * PAGE; 2] && after == before {
            return;
        }
        seen.push((grew, after == before));
    }
    panic!("all title memory and its virtual share grew by two pages, then went back: {seen:?}");
}

fn title_bases() -> Vec<usize> {
    // SAFETY: a null buffer with no room only asks for the count.
    let count = unsafe { title_allocation_bases(ptr::null_mut(), 0) };
    let mut bases = vec![0usize; count];
    // SAFETY: `bases` holds `count` usizes.
    let written = unsafe { title_allocation_bases(bases.as_mut_ptr(), count) };
    assert_eq!(written, count);
    bases
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn the_provider_can_tell_the_titles_allocations_from_others() {
    use windows_sys::Win32::System::Memory::VirtualAlloc;
    // SAFETY: a new reservation at an address the OS picks, released below.
    let title = unsafe { virtual_alloc(ptr::null_mut(), PAGE as usize, MEM_COMMIT | MEM_RESERVE, 0x1, PAGE_READWRITE) };
    // SAFETY: an ordinary reservation at an address the OS picks, released below.
    let other = unsafe { VirtualAlloc(ptr::null(), PAGE as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!title.is_null() && !other.is_null());
    let bases = title_bases();
    assert!(bases.contains(&title.addr()), "XMemVirtualAlloc reservation");
    assert!(!bases.contains(&other.addr()), "an allocation XMem did not make");
    // SAFETY: each is the reservation made above.
    unsafe {
        assert_ne!(VirtualFree(title, 0, MEM_RELEASE), 0);
        assert_ne!(VirtualFree(other, 0, MEM_RELEASE), 0);
    }
    super::committed::forget_virtual(title.addr());
}
