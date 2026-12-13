use super::promote::promote_export;
use super::tests::Page;
use super::*;
use core::ptr;
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

fn event() -> HANDLE {
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    assert!(!event.is_null());
    event
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_promoted_before_the_gpu_fills_its_copy_is_touched_as_itself() {
    let page = Page::new();
    page.write(0, 0x11);
    let filled = event();
    assert_eq!(promote_export(page.host as u64, page.copy as u64, filled), 1);
    assert_eq!(unsafe { page.copy.read() }, 0, "the GPU fills the copy, not the CPU");
    assert_eq!(current_export(page.host as u64), 0, "until it has, the page holds its bytes");
    assert_eq!(page.read(0), 0x11, "a touch sees the page, not the empty copy");
    assert_eq!(page.touched(), [page.host as u64], "and is reported, so the copy ends or is refreshed");
    page.write(4, 0x22);
    assert_eq!(unsafe { page.host.add(4).read() }, 0x22);
    unsafe { CloseHandle(filled) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_promoted_and_filled_is_guarded_as_any_other() {
    let page = Page::new();
    page.write(0, 0x11);
    let filled = event();
    assert_eq!(promote_export(page.host as u64, page.copy as u64, filled), 1);
    assert_eq!(promote_export(page.host as u64, page.copy as u64, filled), 0, "a page is promoted once");
    // The GPU fills the copy from the page, then GPU work writes the copy.
    unsafe { ptr::copy_nonoverlapping(page.host, page.copy, PAGE) };
    unsafe { page.copy.add(8).write(0x33) };
    unsafe { SetEvent(filled) };
    assert_eq!(current_export(page.host as u64), 1, "the copy holds the bytes now");
    assert_eq!(page.read(8), 0x33, "a touch brings the GPU's writes in");
    assert_eq!(page.read(0), 0x11);
    assert_eq!(page.touched(), [page.host as u64]);
    unsafe { CloseHandle(filled) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_promoted_page_ended_before_its_fill_goes_back_after_it() {
    let page = Page::new();
    let filled = event();
    assert_eq!(promote_export(page.host as u64, page.copy as u64, filled), 1);
    let back = event();
    // The copy back runs on the GPU after the fill, in the same order.
    assert_eq!(demote_export(page.host as u64, back), 1, "an untouched copy goes back");
    unsafe { CloseHandle(back) };
    unsafe { CloseHandle(filled) };
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_page_touched_before_its_fill_is_not_guarded_again_until_the_fill_ran() {
    for write in [false, true] {
        let page = Page::new();
        page.write(0, 0x11);
        let filled = event();
        assert_eq!(promote_export(page.host as u64, page.copy as u64, filled), 1);
        if write {
            page.write(4, 0x22);
        } else {
            assert_eq!(page.read(0), 0x11);
        }
        assert_eq!(page.touched(), [page.host as u64]);
        // Before the fill the copy holds nothing of the page: a guard now
        // would hand its bytes to the next touch.
        assert_eq!(refresh_export(page.host as u64, 1), 0, "the copy ends instead");
        assert_eq!(page.read(0), 0x11, "the page keeps its bytes");
        unsafe { CloseHandle(filled) };
    }
}
