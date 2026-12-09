use super::{ReadStamp, WINDOW, kept, stamp_ms, within, within_ms};
use std::time::Duration;

#[test]
fn a_read_keeps_a_texture_for_the_window_and_no_longer() {
    // A stamp is the frame of the read plus one; zero is never read.
    assert!(!within(0, 5));
    assert!(within(10 + 1, 10));
    assert!(within(10 + 1, 10 + WINDOW));
    assert!(!within(10 + 1, 10 + WINDOW + 1));
}

#[test]
fn a_read_stamped_after_the_frame_counter_moved_still_counts() {
    // The worker can stamp with a frame newer than the one a batch looks at.
    assert!(within(20 + 1, 19));
}

#[test]
fn a_read_keeps_a_texture_only_for_the_time_window() {
    // A texture read 30 seconds ago is outside the wall-clock window even
    // where the frame window still covers it, so a slow world phase cannot
    // hold the whole scene gathered for the whole run.
    let now = 1_000_000;
    assert!(within_ms(now, now, 10_000));
    assert!(within_ms(now - 9_999, now, 10_000));
    assert!(within_ms(now - 10_000, now, 10_000));
    assert!(!within_ms(now - 10_001, now, 10_000));
    assert!(!within_ms(0, now, 10_000));
}

#[test]
fn a_read_stamped_after_the_clock_was_read_still_counts() {
    // The worker stamps after the batch read the clock; a stamp newer than
    // the comparison counts until it ages past the window.
    assert!(within_ms(2_000_000, 1_000_000, 10_000));
}

#[test]
fn a_zero_time_window_disables_the_time_bound() {
    // `TUXBOX_READ_RESIDENCY_WINDOW_MS=0` keeps the frame window alone: any
    // read stamp passes the time check, an unread texture does not.
    assert!(!within_ms(0, 1_000_000, 0));
    assert!(within_ms(1_000_000, 1_000_000, 0));
}

#[test]
fn a_read_in_the_first_millisecond_still_counts() {
    // Zero means never read, so a read at the very start of the process must
    // still stamp a time the window keeps.
    let first = stamp_ms(Duration::ZERO);
    assert!(within_ms(first, first, 10_000));
    assert!(within_ms(first, stamp_ms(Duration::from_millis(10_000)), 10_000));
}

#[test]
fn a_texture_just_placed_is_kept_before_any_program_reads_it() {
    // The title places a streamed texture shortly before it draws with it. A
    // texture gathered only after its first read would be sampled unbacked,
    // as zeros, by that first draw, so a placement counts as a read for a
    // short while.
    let placed = ReadStamp::placed_at(1_000_000);
    assert!(kept(&placed, 50, 1_000_000, 10_000, 3_000));
    assert!(kept(&placed, 50, 1_003_000, 10_000, 3_000));
    assert!(!kept(&placed, 50, 1_003_001, 10_000, 3_000));
    // A zero placement window turns the presumption off.
    assert!(!kept(&placed, 50, 1_000_000, 10_000, 0));
    // A texture never placed by this rule nor read is left out.
    assert!(!kept(&ReadStamp::default(), 50, 1_000_000, 10_000, 3_000));
}
