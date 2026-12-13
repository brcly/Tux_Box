use super::{Candidate, PRESSURE_FRAMES, back_to_card, frame_at, idle, idle_before, under_pressure};
use std::collections::VecDeque;

/// The cutoff is the frame current `idle_ms` ago, found among the frames
/// noted at earlier sweeps: none until the history reaches back that far.
#[test]
fn the_idle_cutoff_is_the_frame_current_the_idle_time_ago() {
    let mut history = VecDeque::new();
    assert_eq!(idle_before(&mut history, 1_000, 10, 30_000), None);
    assert_eq!(idle_before(&mut history, 20_000, 40, 30_000), None);
    assert_eq!(idle_before(&mut history, 31_000, 60, 30_000), Some(10));
    assert_eq!(idle_before(&mut history, 50_000, 90, 30_000), Some(40));
    // Only the newest sample at or before the cutoff is kept.
    assert_eq!(history.front(), Some(&(20_000, 40)));
    assert_eq!(idle_before(&mut history, 61_000, 95, 30_000), Some(60));
}

/// At two frames a second the frame window passes in a minute, at 30 in four
/// seconds: an image is idle only past both it and the wall-time cutoff.
#[test]
fn an_image_is_idle_past_both_the_frame_window_and_the_cutoff() {
    // `used` is the frame of last use plus one; zero is never.
    assert!(idle(0, 500, 0));
    assert!(idle(100, 500, 200));
    assert!(!idle(100, 500, 99), "used after the cutoff frame");
    assert!(!idle(400, 500, 450), "used within the frame window");
    assert!(idle(380, 500, 450));
}

/// The frame current some seconds ago is the newest one noted at or before
/// then; none while the history does not reach back that far.
#[test]
fn the_frame_current_some_time_ago_comes_from_the_history() {
    let history = VecDeque::from([(10_000, 20), (11_000, 22), (12_000, 25)]);
    assert_eq!(frame_at(&history, 9_000), None);
    assert_eq!(frame_at(&history, 11_500), Some(22));
    assert_eq!(frame_at(&history, 12_000), Some(25));
}

/// With the card short of its reserve, idle images go oldest first, those on
/// the card until the shortfall is covered and every idle one in system
/// memory; recently used ones stay.
#[test]
fn under_pressure_the_oldest_idle_images_go_until_the_card_has_its_reserve() {
    let at = |used, card, system| Candidate { used, card, system };
    let frame = 100;
    let before = 90;
    let candidates = [
        at(50, 40, 0),                          // card, older
        at(95, 30, 0),                          // used after `before`: stays
        at(20, 30, 0),                          // card, oldest
        at(60, 0, 25),                          // system: goes whatever the shortfall
        at(80, 50, 0),                          // card, newest idle: not needed
        at(frame - PRESSURE_FRAMES + 1, 10, 0), // within the frame window: stays
    ];
    assert_eq!(under_pressure(&candidates, frame, before, 60, 16), [2, 0, 3]);
    // Without a shortfall only images in system memory go.
    assert_eq!(under_pressure(&candidates, frame, before, 0, 16), [3]);
    // At most `limit` images a sweep.
    assert_eq!(under_pressure(&candidates, frame, before, 1_000, 2), [2, 0]);
}

/// System images in use every frame come back to the card once it has room:
/// most recently used first, while they fit in the room past the margin and
/// in the sweep's cap. Images on the card stay.
#[test]
fn system_images_in_use_go_back_to_the_card_while_it_has_room() {
    const MIB: u64 = 1 << 20;
    let at = |used, card, system| Candidate { used, card, system };
    let candidates = [
        at(99, 0, 40 * MIB),  // used last frame
        at(100, 0, 30 * MIB), // used this frame: first
        at(100, 80 * MIB, 0), // on the card: stays
        at(10, 0, 20 * MIB),  // used long ago: last
    ];
    let margin = 256 * MIB;
    assert_eq!(back_to_card(&candidates, margin + 1_000 * MIB, 64 * MIB), [1, 3]);
    assert_eq!(back_to_card(&candidates, margin + 1_000 * MIB, 1_000 * MIB), [1, 0, 3]);
    // The room past the margin bounds them as the cap does.
    assert_eq!(back_to_card(&candidates, margin + 50 * MIB, 1_000 * MIB), [1, 3]);
    // Without room past the margin none go.
    assert!(back_to_card(&candidates, margin, 1_000 * MIB).is_empty());
    assert!(back_to_card(&candidates, 0, 1_000 * MIB).is_empty());
}
