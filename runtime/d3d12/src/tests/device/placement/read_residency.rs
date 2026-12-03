use super::{WINDOW, within};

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
