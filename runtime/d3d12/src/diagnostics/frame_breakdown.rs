//! Where the time between two presents goes, for `TUXBOX_FRAME_LOG`.
//!
//! The title's own threads block inside TuxBox while it submits work, creates
//! pipelines or presents, and the GPU queues stop at title memory waits until
//! the value they need is written. Each is added up here per frame and written
//! as extra columns of the frame log. Submissions and pipeline creations are
//! summed over every thread, and again for the thread that presents: other
//! threads' work overlaps the frame and only delays it through what the
//! presenting thread waits for. A frame slower than `TUXBOX_HITCH_MS`
//! (250 by default) is also logged with its largest parts and what took
//! longest: the pipeline and the memory wait. Nothing is counted while the
//! frame log is off.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// Whether `TUXBOX_FRAME_LOG` is set.
pub(crate) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("TUXBOX_FRAME_LOG").is_some());
    *ON
}

/// Frames at least this long, in milliseconds, are logged with their parts.
pub(crate) fn hitch_ms() -> f64 {
    static MS: LazyLock<f64> = LazyLock::new(|| parse_hitch(std::env::var("TUXBOX_HITCH_MS").ok().as_deref()));
    *MS
}

pub(crate) fn parse_hitch(value: Option<&str>) -> f64 {
    value.and_then(|text| text.trim().parse::<f64>().ok()).filter(|ms| *ms > 0.0).unwrap_or(250.0)
}

/// The counted parts, in column order.
#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// Title `ExecuteCommandLists` calls, whole.
    Submit,
    Submits,
    /// Of those: waiting for the queue's submission lock,
    SubmitLock,
    /// settling placed textures before the host submit,
    Placement,
    /// and the host submit.
    HostSubmit,
    /// Title `Signal` and `Wait` calls on a queue.
    Fence,
    /// Pipeline creation calls, compiles included.
    Pipeline,
    Pipelines,
    /// Waiting for the previous present and for the back buffer to retire.
    PresentWait,
    /// GPU queues held at a title memory wait, summed over the waits that
    /// ended this frame.
    MemoryWait,
    MemoryWaits,
    /// Of those, waits let go after the stall timeout without their value.
    Released,
    /// Pipeline creation and submission on the thread that presents.
    PresentingPipeline,
    PresentingSubmit,
}

const PARTS: usize = 14;

thread_local! {
    /// Set on the thread that presents, at its first present.
    static PRESENTING: Cell<bool> = const { Cell::new(false) };
}

fn presenting() -> bool {
    PRESENTING.with(Cell::get)
}

/// Column names after `frametime_ms`, matching `Frame::columns`.
pub(crate) const COLUMNS: &str = "submit_ms,submits,submit_lock_ms,placement_ms,host_submit_ms,fence_ms,\
pipeline_ms,pipelines,longest_pipeline_ms,present_wait_ms,memory_wait_ms,memory_waits,memory_waits_released,\
longest_memory_wait_ms,presenting_pipeline_ms,presenting_submit_ms";

static TOTALS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// The longest of something this frame, and what it was.
#[derive(Default, Clone, Debug, PartialEq)]
pub(crate) struct Longest {
    pub(crate) ns: u64,
    pub(crate) what: String,
}

static LONGEST_PIPELINE: Mutex<Longest> = Mutex::new(Longest { ns: 0, what: String::new() });
static LONGEST_WAIT: Mutex<Longest> = Mutex::new(Longest { ns: 0, what: String::new() });

fn add(part: Part, value: u64) {
    TOTALS[part as usize].fetch_add(value, Ordering::Relaxed);
}

/// Keep `what` if `ns` is the longest so far. `what` is only called then.
fn keep_longest(cell: &Mutex<Longest>, ns: u64, what: impl FnOnce() -> String) {
    let mut longest = cell.lock().unwrap_or_else(|e| e.into_inner());
    if ns > longest.ns {
        *longest = Longest { ns, what: what() };
    }
}

/// A finished stage of a title submission (see `submit_profile::Stage`).
pub(crate) fn submit_stage(stage: crate::submit_profile::Stage, ns: u64) {
    use crate::submit_profile::Stage;
    let part = match stage {
        Stage::Batch => {
            add(Part::Submits, 1);
            if presenting() {
                add(Part::PresentingSubmit, ns);
            }
            Part::Submit
        }
        Stage::Lock => Part::SubmitLock,
        Stage::Placement => Part::Placement,
        Stage::Host => Part::HostSubmit,
        Stage::Fence => Part::Fence,
        // Inside the batch's own time, which `Batch` already counts.
        Stage::Pin | Stage::Commit | Stage::Shadow => return,
        Stage::Gap => return,
    };
    add(part, ns);
}

/// A finished pipeline creation call. `what` names it, and is only asked for
/// when this is the frame's longest so far.
pub(crate) fn pipeline(ns: u64, what: impl FnOnce() -> String) {
    if !enabled() {
        return;
    }
    add(Part::Pipeline, ns);
    add(Part::Pipelines, 1);
    if presenting() {
        add(Part::PresentingPipeline, ns);
    }
    keep_longest(&LONGEST_PIPELINE, ns, what);
}

/// The present path's wait for the previous present and the back buffer. It
/// also marks the calling thread as the one that presents.
pub(crate) fn present_wait(ns: u64) {
    if enabled() {
        PRESENTING.with(|on| on.set(true));
        add(Part::PresentWait, ns);
    }
}

/// A GPU queue held at a title memory wait for `ns`; `released` when the wait
/// was let go without its value.
pub(crate) fn memory_wait(ns: u64, released: bool, what: impl FnOnce() -> String) {
    if !enabled() {
        return;
    }
    add(Part::MemoryWait, ns);
    add(Part::MemoryWaits, 1);
    if released {
        add(Part::Released, 1);
    }
    keep_longest(&LONGEST_WAIT, ns, what);
}

/// What one frame's parts added up to.
#[derive(Default, Debug)]
pub(crate) struct Frame {
    pub(crate) totals: [u64; PARTS],
    pub(crate) pipeline: Longest,
    pub(crate) wait: Longest,
}

/// The parts since the last call, starting the next frame from zero.
pub(crate) fn take() -> Frame {
    let take = |cell: &Mutex<Longest>| std::mem::take(&mut *cell.lock().unwrap_or_else(|e| e.into_inner()));
    Frame {
        totals: std::array::from_fn(|at| TOTALS[at].swap(0, Ordering::Relaxed)),
        pipeline: take(&LONGEST_PIPELINE),
        wait: take(&LONGEST_WAIT),
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

impl Frame {
    fn get(&self, part: Part) -> u64 {
        self.totals[part as usize]
    }

    /// The values for `COLUMNS`.
    pub(crate) fn columns(&self) -> String {
        let t = |part| ms(self.get(part));
        format!(
            "{:.3},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.3},{},{},{:.3},{:.3},{:.3}",
            t(Part::Submit),
            self.get(Part::Submits),
            t(Part::SubmitLock),
            t(Part::Placement),
            t(Part::HostSubmit),
            t(Part::Fence),
            t(Part::Pipeline),
            self.get(Part::Pipelines),
            ms(self.pipeline.ns),
            t(Part::PresentWait),
            t(Part::MemoryWait),
            self.get(Part::MemoryWaits),
            self.get(Part::Released),
            ms(self.wait.ns),
            t(Part::PresentingPipeline),
            t(Part::PresentingSubmit),
        )
    }

    /// One log line for a slow frame of `frame_ms` that ended `at_ms` after
    /// the first present: the parts that took time, largest first, then the
    /// longest pipeline and memory wait.
    pub(crate) fn summary(&self, at_ms: u128, frame_ms: f64) -> String {
        let mut parts = [
            ("pipelines", self.get(Part::Pipeline), self.get(Part::Pipelines)),
            ("submits", self.get(Part::Submit), self.get(Part::Submits)),
            ("present wait", self.get(Part::PresentWait), 0),
            ("fence calls", self.get(Part::Fence), 0),
        ];
        parts.sort_by_key(|part| std::cmp::Reverse(part.1));
        let mut line = format!(
            "slow frame at {:.1}s: {frame_ms:.0} ms; presenting thread: pipelines {:.0} ms, submits {:.0} ms, present wait {:.0} ms; all title threads in TuxBox:",
            at_ms as f64 / 1000.0,
            ms(self.get(Part::PresentingPipeline)),
            ms(self.get(Part::PresentingSubmit)),
            ms(self.get(Part::PresentWait)),
        );
        let mut any = false;
        for (name, ns, count) in parts.iter().filter(|part| ms(part.1) >= 1.0) {
            any = true;
            let _ = write!(line, " {name} {:.0} ms", ms(*ns));
            if *count != 0 {
                let _ = write!(line, " ({count})");
            }
            if *name == "submits" {
                let _ = write!(
                    line,
                    " [lock {:.0}, placement {:.0}, host {:.0}]",
                    ms(self.get(Part::SubmitLock)),
                    ms(self.get(Part::Placement)),
                    ms(self.get(Part::HostSubmit))
                );
            }
            line.push(',');
        }
        if !any {
            line.push_str(" under 1 ms,");
        }
        line.pop();
        if self.pipeline.ns != 0 {
            let _ = write!(line, "; longest pipeline {:.0} ms: {}", ms(self.pipeline.ns), self.pipeline.what);
        }
        if self.get(Part::MemoryWaits) != 0 {
            let _ = write!(
                line,
                "; GPU memory waits {} ending, {:.0} ms held, {} released; longest {:.0} ms: {}",
                self.get(Part::MemoryWaits),
                ms(self.get(Part::MemoryWait)),
                self.get(Part::Released),
                ms(self.wait.ns),
                self.wait.what
            );
        }
        line
    }
}

#[cfg(test)]
#[path = "../tests/diagnostics/frame_breakdown.rs"]
mod tests;
