use super::*;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE;

const MS: u64 = 1_000_000;

/// Every part a timeline reported, in order.
fn follow(timeline: &mut Timeline, reached: &[(u64, u64)], start: Instant) -> Vec<(Use, u64, &'static str)> {
    let mut parts = Vec::new();
    for &(value, at_ms) in reached {
        timeline.reached(value, start + Duration::from_millis(at_ms), &mut |part, ns, kind| {
            parts.push((part, ns, kind));
        });
    }
    parts
}

#[test]
fn an_entry_is_busy_from_its_first_signal_to_its_second() {
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, GUEST_LISTS, start, "");
    timeline.submitted(2, "texture scatter", start, "");
    // Entry 1 runs 0-30 ms, entry 2 right after it, 30-45 ms.
    let parts = follow(&mut timeline, &[(1, 0), (2, 30), (3, 30), (4, 45)], start);
    assert_eq!(
        parts,
        [
            (Use::Title, 30 * MS, GUEST_LISTS),
            (Use::Wait, 0, ""),
            (Use::Idle, 0, ""),
            (Use::TuxBox, 15 * MS, "texture scatter"),
        ]
    );
}

#[test]
fn a_gap_is_idle_until_the_next_entry_is_submitted_and_waiting_after() {
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, GUEST_LISTS, start, "");
    let mut parts = follow(&mut timeline, &[(1, 0), (2, 10)], start);
    // Nothing more is submitted until 25 ms, and the entry starts at 40 ms:
    // 15 ms with nothing to run, then 15 ms held at a fence wait.
    timeline.submitted(2, GUEST_LISTS, start + Duration::from_millis(25), "");
    parts.extend(follow(&mut timeline, &[(3, 40), (4, 50)], start));
    assert_eq!(parts[1..3], [(Use::Wait, 15 * MS, ""), (Use::Idle, 15 * MS, "")]);
}

#[test]
fn a_gap_after_work_already_submitted_is_all_waiting() {
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, GUEST_LISTS, start, "");
    timeline.submitted(2, GUEST_LISTS, start, "");
    let parts = follow(&mut timeline, &[(1, 0), (2, 10), (3, 35), (4, 40)], start);
    assert_eq!(parts[1..3], [(Use::Wait, 25 * MS, ""), (Use::Idle, 0, "")]);
}

#[test]
fn values_reached_together_close_one_entry_and_open_the_next() {
    // The follower wakes late and finds both signals of entry 1 and the first
    // of entry 2 passed: they count as reached when it looked.
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, "texture gather", start, "");
    timeline.submitted(2, GUEST_LISTS, start, "");
    let mut parts = Vec::new();
    timeline.reached_through(3, start + Duration::from_millis(8), &mut |part, ns, kind| parts.push((part, ns, kind)));
    timeline.reached_through(4, start + Duration::from_millis(20), &mut |part, ns, kind| parts.push((part, ns, kind)));
    assert_eq!(
        parts,
        [
            (Use::TuxBox, 0, "texture gather"),
            (Use::Wait, 0, ""),
            (Use::Idle, 0, ""),
            (Use::Title, 12 * MS, GUEST_LISTS),
        ]
    );
}

#[test]
fn only_queues_that_ran_title_lists_count_their_gaps() {
    // A private upload queue waits for work most of the time; that is not time
    // a title queue lost.
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, "texture upload", start, "");
    timeline.submitted(2, "texture upload", start + Duration::from_millis(500), "");
    let parts = follow(&mut timeline, &[(1, 0), (2, 5), (3, 500), (4, 510)], start);
    assert_eq!(parts, [(Use::TuxBox, 5 * MS, "texture upload"), (Use::TuxBox, 10 * MS, "texture upload")]);
}

#[test]
fn a_gap_is_put_down_to_the_waits_issued_before_the_entry() {
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, GUEST_LISTS, start, "");
    timeline.submitted(2, GUEST_LISTS, start, "hold for a title fence label");
    let parts = follow(&mut timeline, &[(1, 0), (2, 10), (3, 30), (4, 40)], start);
    assert_eq!(parts[1], (Use::Wait, 20 * MS, "hold for a title fence label"));
}

#[test]
fn waits_on_a_queue_are_named_once_each() {
    let mut pending = Vec::new();
    note_wait(&mut pending, 1, "image lease");
    note_wait(&mut pending, 1, "hold for a title fence label");
    note_wait(&mut pending, 1, "image lease");
    note_wait(&mut pending, 2, "wait for texture uploads");
    assert_eq!(pending, [(1, "image lease + hold for a title fence label"), (2, "wait for texture uploads")]);
}

#[test]
fn a_frame_takes_what_its_lanes_added() {
    // The only test that touches the shared counters.
    take();
    add(Lane::Direct, Use::Title, 30 * MS, GUEST_LISTS);
    add(Lane::Direct, Use::TuxBox, 5 * MS, "texture scatter");
    add(Lane::Direct, Use::TuxBox, 2 * MS, "texture gather");
    add(Lane::Compute, Use::Wait, 7 * MS, "");
    add(Lane::Copy, Use::Idle, MS, "");
    let frame = take();
    let values = frame.columns();
    assert_eq!(values.split(',').count(), COLUMNS.split(',').count(), "{values}");
    let named: Vec<(&str, &str)> = COLUMNS.split(',').zip(values.split(',')).collect();
    assert!(named.contains(&("gpu_direct_title_ms", "30.000")), "{named:?}");
    assert!(named.contains(&("gpu_direct_tuxbox_ms", "7.000")), "{named:?}");
    assert!(named.contains(&("gpu_compute_wait_ms", "7.000")), "{named:?}");
    assert!(named.contains(&("gpu_copy_idle_ms", "1.000")), "{named:?}");
    assert_eq!(take().columns(), Frame::default().columns());
}

#[test]
fn the_window_summary_names_each_kind_largest_first() {
    let mut window = Window::default();
    window.add(Lane::Direct, Use::Title, 300 * MS, GUEST_LISTS);
    window.add(Lane::Direct, Use::TuxBox, 50 * MS, "texture scatter");
    window.add(Lane::Direct, Use::TuxBox, 90 * MS, "texture gather");
    window.add(Lane::Direct, Use::Wait, 400 * MS, "");
    window.add(Lane::Direct, Use::Wait, 60 * MS, "image lease");
    window.add(Lane::Compute, Use::Idle, 20 * MS, "");
    assert_eq!(
        window.lines(10.0),
        [
            "queue time 10.0s direct: wait 400 ms, guest lists 300 ms, texture gather 90 ms, wait (image lease) 60 ms, \
             texture scatter 50 ms",
            "queue time 10.0s compute: idle 20 ms",
        ]
    );
}

/// Wine cuts a debug line near 300 characters, so a long summary goes on in
/// continuation lines instead of losing its smaller kinds.
#[test]
fn a_long_summary_continues_on_further_lines() {
    let mut window = Window::default();
    const KINDS: [&str; 12] = [
        "wait for this batch's texture publication + wait for an earlier texture publication",
        "hold for a title fence label + image lease",
        "image lease + hold for a title fence label",
        "texture gather",
        "texture regather",
        "texture publication",
        "texture scatter",
        "texture upload",
        "page mapping",
        "label release",
        "tile binding",
        "query resolve",
    ];
    for (index, kind) in KINDS.iter().enumerate() {
        window.add(Lane::Direct, Use::TuxBox, (100 - index as u64) * MS, kind);
    }
    let lines = window.lines(10.0);
    assert!(lines.len() > 1, "{lines:?}");
    assert!(lines.iter().all(|line| line.len() <= 250), "{lines:?}");
    assert!(lines[1].starts_with("queue time 10.0s direct (cont.): "), "{lines:?}");
    let all = lines.join(", ");
    assert!(KINDS.iter().all(|kind| all.contains(&format!("{kind} "))), "{lines:?}");
}

#[test]
fn queue_types_map_to_lanes() {
    assert!(matches!(Lane::of(D3D12_COMMAND_LIST_TYPE_DIRECT.0), Some(Lane::Direct)));
    assert!(matches!(Lane::of(D3D12_COMMAND_LIST_TYPE_COMPUTE.0), Some(Lane::Compute)));
    assert!(matches!(Lane::of(D3D12_COMMAND_LIST_TYPE_COPY.0), Some(Lane::Copy)));
    assert!(Lane::of(D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE.0).is_none());
}

#[test]
fn a_pass_mark_names_the_wait_before_it_and_adds_no_work() {
    let start = Instant::now();
    let mut timeline = Timeline::default();
    timeline.submitted(1, GUEST_LISTS, start, "");
    // Two waits, each marked as the queue passes it, then the next lists.
    timeline.submitted(2, PASSED, start, "image lease");
    timeline.submitted(3, PASSED, start, "hold for a title fence label");
    timeline.submitted(4, GUEST_LISTS, start, "");
    let parts = follow(&mut timeline, &[(1, 0), (2, 10), (3, 14), (4, 14), (5, 40), (6, 40), (7, 41), (8, 50)], start);
    assert_eq!(
        parts,
        [
            (Use::Title, 10 * MS, GUEST_LISTS),
            (Use::Wait, 4 * MS, "image lease"),
            (Use::Idle, 0, ""),
            (Use::Wait, 26 * MS, "hold for a title fence label"),
            (Use::Idle, 0, ""),
            (Use::Wait, MS, ""),
            (Use::Idle, 0, ""),
            (Use::Title, 9 * MS, GUEST_LISTS),
        ]
    );
}
