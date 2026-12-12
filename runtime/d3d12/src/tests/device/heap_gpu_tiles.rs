use super::{Recent, VIEW_WINDOW, view_window};
use std::sync::Arc;

#[test]
fn a_view_window_maps_a_window_past_the_view() {
    // ProjectScarlett binds root views in its graphics reservations with no
    // size, and its shaders read past them: one root view 0x41f0 bytes below
    // a window boundary read 0x51f0 bytes past its address. A window that
    // ended at the boundary let that read reach whatever the host placed
    // next, a freed texture's pages (Xid 13). On the console the read lands in
    // the title's own memory.
    let (base, limit) = (0x9_6c00_0000, 0x9_8000_0000);
    let inside = |from: u64, to: u64| from >= base && to <= limit;
    let root = 0x9_6d3f_be10;
    let (start, end) = view_window(root, root + 1, inside).expect("a window in the reservation");
    assert_eq!(start, 0x9_6d00_0000);
    assert!(end - root >= VIEW_WINDOW - 1, "{end:#x} is only {:#x} past {root:#x}", end - root);
    // A view ending on a boundary keeps a window past it as well.
    assert_eq!(view_window(0x9_6d00_0000, 0x9_6d40_0000, inside), Some((0x9_6d00_0000, 0x9_6d80_0000)));
}

#[test]
fn a_view_window_stops_at_the_end_of_its_reservation() {
    // The last window of a reservation has nothing after it to map: the view
    // keeps the window that fits.
    let (base, limit) = (0x9_6c00_0000, 0x9_6d40_0000);
    let inside = |from: u64, to: u64| from >= base && to <= limit;
    assert_eq!(view_window(0x9_6d3f_be10, 0x9_6d3f_be11, inside), Some((0x9_6d00_0000, limit)));
    // A window the reservation does not hold at all is no window.
    assert_eq!(view_window(0x9_6d3f_be10, 0x9_6d40_0010, inside), None);
}

#[test]
fn a_kept_view_buffer_outlives_its_descriptor() {
    // ProjectScarlett writes the same 55 small views again every frame, and
    // each write dropped the buffer the last one made (run 568).
    let mut recent = Recent::new(4);
    let buffer = Arc::new(1u32);
    recent.keep((1, 0x1000), 7, 0x60, buffer.clone());
    let weak = Arc::downgrade(&buffer);
    drop(buffer);
    assert!(weak.upgrade().is_some(), "the kept buffer is still there for the next view");
}

#[test]
fn a_newer_buffer_for_the_same_view_replaces_the_kept_one() {
    let mut recent = Recent::new(4);
    let old = Arc::new(1u32);
    recent.keep((1, 0x1000), 7, 0x60, old.clone());
    let weak = Arc::downgrade(&old);
    drop(old);
    let old = weak;
    recent.keep((1, 0x1000), 7, 0x60, Arc::new(2u32));
    assert!(old.upgrade().is_none());
    assert_eq!(recent.len(), 1);
}

#[test]
fn only_the_newest_view_buffers_are_kept() {
    let mut recent = Recent::new(2);
    let first = Arc::new(1u32);
    recent.keep((1, 0x1000), 7, 0x60, first.clone());
    let weak = Arc::downgrade(&first);
    drop(first);
    let first = weak;
    recent.keep((1, 0x2000), 7, 0x60, Arc::new(2u32));
    recent.keep((1, 0x3000), 7, 0x60, Arc::new(3u32));
    assert!(first.upgrade().is_none(), "the oldest goes past the limit");
    assert_eq!(recent.len(), 2);
}

#[test]
fn a_view_buffer_whose_reservation_went_is_let_go() {
    // A freed reservation's addresses can be reserved again; a kept buffer
    // still binds the old one's tiles.
    let mut recent = Recent::new(4);
    let moved = Arc::new(1u32);
    recent.keep((1, 0x1000), 7, 0x60, moved.clone());
    let weak = Arc::downgrade(&moved);
    drop(moved);
    let moved = weak;
    recent.keep((1, 0x2000), 8, 0x60, Arc::new(2u32));
    // 0x1000 now lies in reservation 9.
    recent.forget_moved(|address, bytes| {
        assert_eq!(bytes, 0x60);
        if address == 0x1000 { 9 } else { 8 }
    });
    assert!(moved.upgrade().is_none());
    assert_eq!(recent.len(), 1);
}
