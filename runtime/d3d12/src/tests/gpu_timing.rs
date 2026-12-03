use super::*;

#[test]
fn accumulate_counts_calls_and_saturates_inverted_timestamps() {
    let mut totals = Totals::default();
    let labels = [Arc::from("VS a PS b"), Arc::from("CS c"), Arc::from("VS a PS b")];
    let stamps = [100, 350, 500, 400, 1000, 1250];
    accumulate(&mut totals, &labels, &stamps, 1_000_000);
    assert_eq!(totals.frequency, 1_000_000);
    assert_eq!(totals.window_ticks, 500);
    assert_eq!(totals.by_label.get("VS a PS b"), Some(&(2, 500)));
    assert_eq!(totals.by_label.get("CS c"), Some(&(1, 0)));
}

#[test]
fn format_window_ranks_pipelines_by_descending_gpu_time() {
    let mut totals = Totals::default();
    let labels = [Arc::from("CS slow"), Arc::from("VS fast"), Arc::from("CS slow")];
    let stamps = [0, 3_000, 3_000, 3_500, 4_000, 5_000];
    accumulate(&mut totals, &labels, &stamps, 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(lines[0], "gpu timing window=10.0s timed_us=4500 timed_us_per_s=450 pipelines=2");
    assert_eq!(lines[1], "gpu pso CS slow calls=2 total_us=4000 mean_us=2000");
    assert_eq!(lines[2], "gpu pso VS fast calls=1 total_us=500 mean_us=500");
}
