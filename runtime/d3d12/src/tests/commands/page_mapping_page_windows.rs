use super::{Choice, WINDOW, Windows, choose};
use std::ops::Range;

const MIB: u64 = 1 << 20;
const BASE: u64 = 0x9_6c00_0000;

fn inside(span: &Range<u64>) -> bool {
    span.start >= BASE && span.end <= BASE + 64 * MIB
}

#[test]
fn textures_in_one_window_share_its_buffer() {
    // ProjectScarlett made a reserved buffer, bound its tiles and waited for
    // the queue for each of ~50,000 textures in 230 s. The first texture in a
    // window makes the window's buffer; the next one there uses it.
    let mut live: Windows<()> = Windows::new();
    let first = BASE + 0x13_0000..BASE + 0x15_0000;
    assert_eq!(choose(&live, 7, &first, inside), Choice::New(BASE..BASE + WINDOW));
    live.insert((7, BASE), (BASE + WINDOW, ()));
    let second = BASE + 0x3f_0000..BASE + 0x40_0000;
    assert_eq!(choose(&live, 7, &second, inside), Choice::Live(BASE));
    // Another reservation's window at the same address is not this one's.
    assert_eq!(choose(&live, 8, &second, inside), Choice::New(BASE..BASE + WINDOW));
}

#[test]
fn a_texture_across_a_window_boundary_gets_a_window_that_holds_it() {
    let mut live: Windows<()> = Windows::new();
    live.insert((7, BASE), (BASE + WINDOW, ()));
    let across = BASE + 0x3f_0000..BASE + 0x41_0000;
    assert_eq!(choose(&live, 7, &across, inside), Choice::New(BASE..BASE + 2 * WINDOW));
    live.insert((7, BASE + 0x10_0000), (BASE + 2 * WINDOW, ()));
    // A later window that holds it is found too, though a window starts before it.
    assert_eq!(choose(&live, 7, &across, inside), Choice::Live(BASE + 0x10_0000));
}

#[test]
fn pages_at_the_edge_of_a_reservation_get_a_buffer_of_their_own() {
    let live: Windows<()> = Windows::new();
    let last = BASE + 64 * MIB - 0x2_0000..BASE + 64 * MIB - 0x8000;
    let edge = |span: &Range<u64>| span.start >= BASE + 62 * MIB && span.end <= BASE + 64 * MIB;
    assert_eq!(choose(&live, 7, &last, edge), Choice::New(last.start..BASE + 64 * MIB));
    let early = BASE + 62 * MIB..BASE + 62 * MIB + 0x1_0000;
    assert_eq!(choose(&live, 7, &early, edge), Choice::New(early));
}

#[test]
fn textures_share_windows_unless_turned_off() {
    assert!(super::on(None));
    assert!(super::on(Some("1")));
    assert!(!super::on(Some("0")));
}
