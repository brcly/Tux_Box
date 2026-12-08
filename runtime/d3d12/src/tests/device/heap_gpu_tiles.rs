use super::{VIEW_WINDOW, view_window};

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
