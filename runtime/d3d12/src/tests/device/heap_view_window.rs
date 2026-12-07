use super::*;

const MIB: u64 = 1 << 20;

/// One reservation, id 7, over `held`.
fn one(held: Range<u64>) -> impl Fn(u64, u64) -> u64 {
    move |address, bytes| if held.start <= address && address + bytes <= held.end { 7 } else { 0 }
}

#[test]
fn a_root_just_below_a_boundary_keeps_its_reach() {
    let base = 0xd_0000_0000;
    let owner = one(base..base + 64 * MIB);
    // A measured fault: a root 0xc3d0 bytes below a 4 MiB boundary, read 0x163d0 bytes past it.
    let root = base + 8 * MIB - 0xc3d0;
    let asked = reach(root, VIEW_WINDOW, &owner);
    assert_eq!(asked, VIEW_WINDOW);
    let window = window(root, asked, &owner).expect("inside one reservation");
    assert_eq!(window, base + 4 * MIB..base + 12 * MIB);
    assert!(window.contains(&(root + 0x163d0)));
    // A view with a size of its own shares the same window, and so the same buffer.
    assert_eq!(super::window(base + 4 * MIB + 0x100, 0x40, &owner), Some(window));
}

#[test]
fn a_window_stops_where_the_reservation_does() {
    let base = 0xd_0000_0000;
    let end = base + 6 * MIB + 0x3_0000;
    let owner = one(base..end);
    assert_eq!(window(base + 4 * MIB + 0x1234, 1, &owner), Some(base + 4 * MIB..end));
    // A root's reach ends with the reservation, on a whole page.
    assert_eq!(reach(base + 6 * MIB + 0x1234, VIEW_WINDOW, &owner), 0x3_0000 - 0x1234);
    assert_eq!(reach(end - 0x10, VIEW_WINDOW, &owner), 0x10);
    assert_eq!(reach(end, VIEW_WINDOW, &owner), 0);
}

#[test]
fn a_view_larger_than_two_boundaries_ends_its_window_after_itself() {
    let base = 0xd_0000_0000;
    let owner = one(base..base + 64 * MIB);
    assert_eq!(window(base + 0x10, 9 * MIB, &owner), Some(base..base + 12 * MIB));
}

#[test]
fn a_view_not_wholly_in_the_reservation_of_its_boundary_has_no_window() {
    let base = 0xd_0000_0000;
    // The reservation begins above the boundary below the view.
    let owner = one(base + MIB..base + 64 * MIB);
    assert_eq!(window(base + 2 * MIB, 0x100, &owner), None);
    // No reservation holds the view.
    assert_eq!(window(base + 65 * MIB, 0x100, &owner), None);
    assert_eq!(reach(base, VIEW_WINDOW, &owner), 0);
}
