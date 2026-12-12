use super::*;

#[test]
fn accumulate_counts_calls_and_saturates_inverted_timestamps() {
    let mut totals = Totals::default();
    let labels = [Arc::from("VS a PS b"), Arc::from("CS c"), Arc::from("VS a PS b")];
    let stamps = [100, 350, 500, 400, 1000, 1250];
    accumulate(&mut totals, "direct", &labels, &[0; 3], &stamps, 1_000_000);
    assert_eq!(totals.frequency, 1_000_000);
    assert_eq!(totals.window_ticks, 500);
    assert_eq!(
        totals.by_label.get(&("direct", Arc::from("VS a PS b"))).map(|entry| (entry.calls, entry.ticks)),
        Some((2, 500))
    );
    assert_eq!(
        totals.by_label.get(&("direct", Arc::from("CS c"))).map(|entry| (entry.calls, entry.ticks)),
        Some((1, 0))
    );
}

#[test]
fn format_window_ranks_pipelines_by_descending_gpu_time() {
    let mut totals = Totals::default();
    let labels = [Arc::from("CS slow"), Arc::from("VS fast"), Arc::from("CS slow")];
    let stamps = [0, 3_000, 3_000, 3_500, 4_000, 5_000];
    accumulate(&mut totals, "direct", &labels, &[0; 3], &stamps, 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(lines[0], "gpu timing window=10.0s timed_us=4500 timed_us_per_s=450 pipelines=2");
    assert_eq!(lines[1], "gpu pso CS slow queue=direct calls=2 total_us=4000 mean_us=2000");
    assert_eq!(lines[2], "gpu pso VS fast queue=direct calls=1 total_us=500 mean_us=500");
}

#[test]
fn a_pipeline_reports_the_groups_its_dispatches_ran() {
    let mut totals = Totals::default();
    let labels = [Arc::from("CS skin"), Arc::from("CS skin"), Arc::from("VS draw"), Arc::from("CS skin")];
    // Group counts; zero is a call whose size is not known (a draw, an indirect dispatch).
    let groups = [40, 120, 0, 0];
    let stamps = [0, 100, 100, 300, 300, 400, 400, 500];
    accumulate(&mut totals, "direct", &labels, &groups, &stamps, 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(
        lines[1],
        "gpu pso CS skin queue=direct calls=3 total_us=400 mean_us=133 groups_mean=80 groups_max=120 sized=2"
    );
    assert_eq!(lines[2], "gpu pso VS draw queue=direct calls=1 total_us=100 mean_us=100");
}

#[test]
fn a_pipeline_on_two_queue_types_reports_each_queue_apart() {
    let mut totals = Totals::default();
    let skin = [Arc::from("CS skin")];
    accumulate(&mut totals, "direct", &skin, &[8], &[0, 300], 1_000_000);
    accumulate(&mut totals, "compute", &skin, &[8], &[0, 100], 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(lines[0], "gpu timing window=10.0s timed_us=400 timed_us_per_s=40 pipelines=2");
    assert_eq!(
        lines[1],
        "gpu pso CS skin queue=direct calls=1 total_us=300 mean_us=300 groups_mean=8 groups_max=8 sized=1"
    );
    assert_eq!(
        lines[2],
        "gpu pso CS skin queue=compute calls=1 total_us=100 mean_us=100 groups_mean=8 groups_max=8 sized=1"
    );
}
