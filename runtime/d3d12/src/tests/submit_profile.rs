use super::{Profile, Stage, Step};

const SECOND: u64 = 1_000_000_000;

#[test]
fn window_reports_each_queue_stage_and_restarts() {
    let profile = Profile::default();
    assert_eq!(profile.take_window(SECOND), None, "the first call opens the window");
    profile.batch_start(2, 3, SECOND);
    profile.record(2, Stage::Lock, 4_000_000);
    profile.record(2, Stage::Lock, 1_000_000);
    profile.record(2, Stage::Commit, 5_500_000_000);
    profile.batch_end(2, 2 * SECOND);
    profile.batch_start(2, 1, 3 * SECOND);
    assert_eq!(profile.take_window(5 * SECOND), None, "too early");
    let line = profile.take_window(6 * SECOND).expect("window is 5 s old");
    assert_eq!(
        line,
        [
            "submit profile 5.0s compute: lists=4 lock=2x/5.000ms/max4.000ms commit=1x/5500.000ms/max5500.000ms gap=1x/1000.000ms/max1000.000ms"
        ]
    );
    assert_eq!(profile.take_window(7 * SECOND), None, "one caller per window");
    profile.record(0, Stage::Batch, 2_000_000);
    profile.record(3, Stage::Fence, 250_000);
    let lines = profile.take_window(12 * SECOND).expect("next window");
    assert_eq!(
        lines,
        [
            "submit profile 6.0s direct: lists=0 batch=1x/2.000ms/max2.000ms",
            "submit profile 6.0s copy: lists=0 fence=1x/0.250ms/max0.250ms",
        ]
    );
}

#[test]
fn placement_steps_report_per_batch_maxima_on_lines_of_their_own() {
    use super::Tally;
    let profile = Profile::default();
    assert_eq!(profile.take_window(SECOND), None);
    for (mips, bytes) in [(3, 3 << 20), (1, 8 << 20)] {
        let mut tally = Tally::on();
        tally.count(Step::Read, mips, bytes);
        tally.count(Step::Gather, 10, 0);
        assert_eq!(tally.units(Step::Read), (mips, bytes));
        profile.record_tally(&tally);
    }
    let lines = profile.take_window(7 * SECOND).expect("window");
    assert_eq!(
        lines,
        [
            "submit profile 6.0s placement gather: 2x/0.000ms/max0.000ms units=20 0.0MiB/max0.0MiB",
            "submit profile 6.0s placement read: 2x/0.000ms/max0.000ms units=4 11.0MiB/max8.0MiB",
        ]
    );
    let off = Tally::default();
    assert!(off.begin().is_none(), "a tally made while profiling is off times nothing");
}

#[test]
fn placement_counters_flush_callers_and_publications_get_lines() {
    use super::{Count, Tally};
    let profile = Profile::default();
    assert_eq!(profile.take_window(SECOND), None);
    let mut tally = Tally::on();
    tally.note(Count::InPlace, 3, 3 << 20);
    tally.note(Count::UnreadNoAccess, 1, 1 << 20);
    tally.note(Count::Private, 2, 4 << 20);
    tally.note(Count::Held, 1, 1 << 20);
    assert_eq!(tally.counted(Count::InPlace), (3, 3 << 20));
    profile.record_tally(&tally);
    let mut off = Tally::default();
    off.note(Count::InPlace, 5, 5);
    profile.record_tally(&off);
    profile.flush_call(7, || "loader".into());
    profile.flush_call(7, || unreachable!("named once"));
    profile.flush_call(9, String::new);
    profile.publications.count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    profile.publications.total.fetch_add(2_000_000, std::sync::atomic::Ordering::Relaxed);
    let lines = profile.take_window(7 * SECOND).expect("window");
    assert_eq!(
        lines,
        [
            "submit profile 6.0s placement reads: in-place=3/3.0MiB not-xmem=0/0.0MiB refused=0/0.0MiB faulted=0/0.0MiB planes=0/0.0MiB mips=0/0.0MiB",
            "submit profile 6.0s placement unread: unmapped=0/0.0MiB refused=0/0.0MiB noaccess=1/1.0MiB uncommitted=0/0.0MiB other=0/0.0MiB",
            "submit profile 6.0s placement backing: private=2/4.0MiB arena=0/0.0MiB section=0/0.0MiB unbacked=0/0.0MiB unmapped=0/0.0MiB held=1/1.0MiB not-xmem=0/0.0MiB",
            "submit profile 6.0s placement publication: 1x/2.000ms/max0.000ms 0.0MiB",
            "submit profile 6.0s placement flush callers: 0x7(loader)=2 0x9=1",
        ]
    );
    assert_eq!(profile.take_window(13 * SECOND).expect("next window"), Vec::<String>::new(), "counters restart");
}
