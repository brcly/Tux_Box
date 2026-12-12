use super::{AddressHasher, ReadStamp, Recent, SLACK_MS, WINDOW, kept, read_at, stamp_ms, within, within_ms};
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

#[test]
fn the_recent_index_holds_every_texture_a_gather_would_keep() {
    // A walk leaves out, untouched, a texture the index lacks: it must lack
    // none that `kept` keeps, at any time, however reads were spaced.
    const WINDOW_MS: u64 = 1_000;
    const PLACED_MS: u64 = 300;
    let mut recent = Recent::default();
    let stamps: Vec<ReadStamp> = (0..4).map(|_| ReadStamp::default()).collect();
    let address = |texture: usize| 0x1000 + texture * 0x40;
    // Texture 0 read every 30 ms (within the slack), 1 every 170 ms, 2 once,
    // 3 placed only. Texture 0's last note is at 1,950 ms and its last read at
    // 2,040, so the prune at 3,000 falls between their windows' ends.
    let reads = |texture: usize, at: u64| match texture {
        0 => at.is_multiple_of(30) && at < 2_050,
        1 => at.is_multiple_of(170) && at < 1_500,
        2 => at == 400,
        _ => false,
    };
    stamps[3].set_placed_for_test(50);
    recent.note(address(3), 50 + PLACED_MS);
    let mut frame = 0;
    for now in 1..4_000u64 {
        frame += u64::from(now % 16 == 0);
        for (texture, stamp) in stamps.iter().enumerate() {
            if reads(texture, now)
                && let Some(until) = read_at(stamp, frame, now, WINDOW_MS)
            {
                recent.note(address(texture), until);
            }
        }
        recent.prune(now);
        for (texture, stamp) in stamps.iter().enumerate() {
            if kept(stamp, frame, now, WINDOW_MS, PLACED_MS) {
                assert!(recent.may_have(address(texture)), "texture {texture} kept but not indexed at {now} ms");
            }
        }
    }
    // Long after every read and placement, the index has let all go.
    recent.prune(10_000);
    assert!((0..4).all(|texture| !recent.may_have(address(texture))));
}

#[test]
fn reads_within_the_slack_are_noted_once() {
    let stamp = ReadStamp::default();
    assert_eq!(read_at(&stamp, 1, 10, 1_000), Some(10 + 1_000 + SLACK_MS));
    assert_eq!(read_at(&stamp, 1, 10 + SLACK_MS - 1, 1_000), None);
    assert_eq!(read_at(&stamp, 2, 10 + SLACK_MS, 1_000), Some(10 + SLACK_MS + 1_000 + SLACK_MS));
}

/// Run 504: host page addresses are 64 KiB apart, and their hashes all had
/// the same low bits, which pick a table's bucket. `ahead::plan`'s page map
/// then searched one long chain per read and placement took a third longer.
#[test]
fn page_and_texture_addresses_spread_over_a_tables_buckets() {
    use std::hash::Hasher;
    let low = |step: u64| {
        let buckets: std::collections::HashSet<u64> = (1..=4096u64)
            .map(|i| {
                let mut hasher = AddressHasher::default();
                hasher.write_u64(0x7f00_0000_0000 + i * step);
                hasher.finish() & 4095
            })
            .collect();
        buckets.len()
    };
    for step in [16, 256, 4096, 65536, 1 << 20] {
        assert!(low(step) > 2048, "{step}-byte steps fill only {} of 4096 buckets", low(step));
    }
}
