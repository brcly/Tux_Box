use super::*;
use crate::submit_profile::Stage;

const MS: u64 = 1_000_000;

fn frame(parts: &[(Part, u64)]) -> Frame {
    let mut frame = Frame::default();
    for &(part, value) in parts {
        frame.totals[part as usize] = value;
    }
    frame
}

#[test]
fn submit_stages_add_up_until_the_frame_is_taken() {
    // The only test that touches the shared counters.
    drop(take());
    submit_stage(Stage::Batch, 3 * MS);
    submit_stage(Stage::Batch, 2 * MS);
    submit_stage(Stage::Lock, MS);
    submit_stage(Stage::Placement, 2 * MS);
    submit_stage(Stage::Gap, 50 * MS);
    keep_longest(&LONGEST_WAIT, 7 * MS, || "first".into());
    keep_longest(&LONGEST_WAIT, 5 * MS, || unreachable!("only the longest is described"));
    let taken = take();
    assert_eq!(taken.get(Part::Submit), 5 * MS);
    assert_eq!(taken.get(Part::Submits), 2);
    assert_eq!(taken.get(Part::SubmitLock), MS);
    assert_eq!(taken.get(Part::Placement), 2 * MS);
    assert_eq!(taken.wait, Longest { ns: 7 * MS, what: "first".into() });
    // The gap between batches is not time the title spends in TuxBox.
    assert_eq!(taken.totals.iter().sum::<u64>(), 8 * MS + 2);
    // Submissions on the thread that presents are also counted on their own.
    PRESENTING.with(|on| on.set(true));
    submit_stage(Stage::Batch, 4 * MS);
    PRESENTING.with(|on| on.set(false));
    submit_stage(Stage::Batch, MS);
    let taken = take();
    assert_eq!(taken.get(Part::Submit), 5 * MS);
    assert_eq!(taken.get(Part::PresentingSubmit), 4 * MS);
    let next = take();
    assert_eq!(next.totals, [0; PARTS]);
    assert_eq!(next.wait, Longest::default());
}

#[test]
fn columns_match_their_names() {
    let mut row = frame(&[
        (Part::Submit, 12 * MS),
        (Part::Submits, 4),
        (Part::Pipeline, 2500 * MS),
        (Part::Pipelines, 3),
        (Part::MemoryWait, 5000 * MS),
        (Part::MemoryWaits, 2),
        (Part::Released, 1),
    ]);
    row.pipeline.ns = 2400 * MS;
    row.wait.ns = 5000 * MS;
    let values = row.columns();
    assert_eq!(values.split(',').count(), COLUMNS.split(',').count(), "{values}");
    let named: Vec<(&str, &str)> = COLUMNS.split(',').zip(values.split(',')).collect();
    assert!(named.contains(&("submit_ms", "12.000")), "{named:?}");
    assert!(named.contains(&("pipelines", "3")), "{named:?}");
    assert!(named.contains(&("longest_pipeline_ms", "2400.000")), "{named:?}");
    assert!(named.contains(&("memory_waits_released", "1")), "{named:?}");
    assert!(named.contains(&("longest_memory_wait_ms", "5000.000")), "{named:?}");
    assert!(named.contains(&("presenting_pipeline_ms", "0.000")), "{named:?}");
}

#[test]
fn a_slow_frame_names_its_largest_parts_and_what_took_longest() {
    let mut row = frame(&[
        (Part::Submit, 40 * MS),
        (Part::Submits, 6),
        (Part::Placement, 30 * MS),
        (Part::Pipeline, 9000 * MS),
        (Part::Pipelines, 2),
        (Part::PresentWait, 300 * MS),
        (Part::MemoryWait, 5000 * MS),
        (Part::MemoryWaits, 1),
        (Part::Released, 1),
    ]);
    row.pipeline = Longest { ns: 8800 * MS, what: "slot62 CS 1a2b3c4d".into() };
    row.wait = Longest { ns: 5000 * MS, what: "queue type 0 waiting for 0x10 >= 0x2".into() };
    let line = row.summary(61_500, 9_950.0);
    assert!(line.starts_with("slow frame at 61.5s: 9950 ms; presenting thread: pipelines 0 ms, submits 0 ms, present wait 300 ms; all title threads in TuxBox: pipelines 9000 ms (2), present wait 300 ms, submits 40 ms (6) [lock 0, placement 30, host 0]"), "{line}");
    assert!(line.contains("; longest pipeline 8800 ms: slot62 CS 1a2b3c4d"), "{line}");
    assert!(
        line.contains("; GPU memory waits 1 ending, 5000 ms held, 1 released; longest 5000 ms: queue type 0"),
        "{line}"
    );
    // Fence calls took no time and are left out.
    assert!(!line.contains("fence"), "{line}");
}

#[test]
fn a_slow_frame_with_nothing_in_tuxbox_says_so() {
    let line = frame(&[]).summary(1_000, 400.0);
    assert_eq!(
        line,
        "slow frame at 1.0s: 400 ms; presenting thread: pipelines 0 ms, submits 0 ms, present wait 0 ms; all title threads in TuxBox: under 1 ms"
    );
}

#[test]
fn the_hitch_threshold_defaults_to_a_quarter_second() {
    assert_eq!(parse_hitch(None), 250.0);
    assert_eq!(parse_hitch(Some(" 50 ")), 50.0);
    assert_eq!(parse_hitch(Some("0")), 250.0);
    assert_eq!(parse_hitch(Some("fast")), 250.0);
}
