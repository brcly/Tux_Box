//! What each GPU queue spends its time on (`TUXBOX_QUEUE_TIME=1`).
//!
//! The copy trace (`copy_trace`) signals a private fence before and after
//! every native submission. With this on, a thread per queue notes when the
//! GPU reaches each signal, so each submission's span on the GPU is known and
//! is added to its kind: the title's lists or TuxBox's own work (gathers,
//! scatters, uploads, readbacks). A gap between two submissions on a queue
//! that runs title lists is idle until the next one was submitted and waiting
//! after that, at a fence wait such as a title label or a texture lease. The
//! waits issued on the queue since its last submission name that waiting.
//! Private TuxBox queues wait for work most of the time, so their gaps are
//! not counted.
//!
//! The frame log gets the sums per queue type as extra columns, summed over
//! the queues of that type and counted in the frame the span ended in. Every
//! 10 s the log names each kind's time per queue type. A span is measured
//! when the follower wakes, which is late by at most the wake-up latency; spans
//! that end together count as reached when it looked.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
};

/// The kind under which title command lists are submitted.
pub(crate) const GUEST_LISTS: &str = "guest lists";

/// The kind of an empty entry put on a queue right after a wait, so the time
/// the queue held there is named for that wait alone (`copy_trace::passed`).
pub(crate) const PASSED: &str = "passed a wait";

const REPORT_SECONDS: f64 = 10.0;

pub(crate) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("TUXBOX_QUEUE_TIME").as_deref() == Ok("1"));
    *ON
}

/// The queue types the frame log separates.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Lane {
    Direct,
    Compute,
    Copy,
}

const LANES: [Lane; 3] = [Lane::Direct, Lane::Compute, Lane::Copy];

impl Lane {
    pub(crate) fn of(kind: i32) -> Option<Self> {
        match kind {
            k if k == D3D12_COMMAND_LIST_TYPE_DIRECT.0 => Some(Self::Direct),
            k if k == D3D12_COMMAND_LIST_TYPE_COMPUTE.0 => Some(Self::Compute),
            k if k == D3D12_COMMAND_LIST_TYPE_COPY.0 => Some(Self::Copy),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Compute => "compute",
            Self::Copy => "copy",
        }
    }
}

/// What a span of a queue's time went to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Use {
    /// Running the title's command lists.
    Title,
    /// Running TuxBox's own work.
    TuxBox,
    /// Holding submitted work at a fence wait.
    Wait,
    /// With nothing submitted.
    Idle,
}

const USES: usize = 4;

/// One queue's submissions, in the order its progress fence passes them. Entry
/// `id` is entered at value `2 * id - 1` and left at `2 * id`.
#[derive(Default)]
pub(crate) struct Timeline {
    /// Each entry's id, kind, when it was handed over and the waits before it.
    submitted: VecDeque<(u64, &'static str, Instant, &'static str)>,
    reached: u64,
    open: Option<(u64, &'static str, Instant)>,
    previous_end: Option<Instant>,
    /// Whether the queue has run title lists, so that its gaps are lost time.
    title: bool,
}

impl Timeline {
    /// Entry `id`, of `kind`, was handed to the queue at `at`, behind the
    /// waits named `waits` (empty for none).
    pub(crate) fn submitted(&mut self, id: u64, kind: &'static str, at: Instant, waits: &'static str) {
        // An entry whose signals never came is dropped with the next ones.
        if self.submitted.len() >= 4096 {
            self.submitted.pop_front();
        }
        self.submitted.push_back((id, kind, at, waits));
    }

    /// Every value up to `done` was reached by `at`.
    pub(crate) fn reached_through(&mut self, done: u64, at: Instant, sink: &mut impl FnMut(Use, u64, &'static str)) {
        for value in self.reached + 1..=done {
            self.reached(value, at, sink);
        }
    }

    /// The progress fence reached `value` at `at`.
    pub(crate) fn reached(&mut self, value: u64, at: Instant, sink: &mut impl FnMut(Use, u64, &'static str)) {
        self.reached = self.reached.max(value);
        let id = value.div_ceil(2);
        if value % 2 == 1 {
            while self.submitted.front().is_some_and(|entry| entry.0 < id) {
                self.submitted.pop_front();
            }
            let (kind, handed, waits) = match self.submitted.front() {
                Some(&(at_id, kind, handed, waits)) if at_id == id => {
                    self.submitted.pop_front();
                    (kind, handed, waits)
                }
                _ => ("unknown", at, ""),
            };
            self.title |= kind == GUEST_LISTS;
            if let Some(end) = self.previous_end.filter(|_| self.title) {
                let gap = nanos(at.saturating_duration_since(end));
                let idle = nanos(handed.saturating_duration_since(end)).min(gap);
                sink(Use::Wait, gap - idle, waits);
                sink(Use::Idle, idle, "");
            }
            self.open = Some((id, kind, at));
        } else if let Some((open, kind, start)) = self.open.take() {
            if open == id && kind != PASSED {
                let part = if kind == GUEST_LISTS { Use::Title } else { Use::TuxBox };
                sink(part, nanos(at.saturating_duration_since(start)), kind);
            }
            self.previous_end = Some(at);
        }
    }
}

fn nanos(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

static TOTALS: [AtomicU64; LANES.len() * USES] = [const { AtomicU64::new(0) }; LANES.len() * USES];

fn slot(lane: Lane, part: Use) -> usize {
    lane as usize * USES + part as usize
}

/// Each kind's time on each queue type, logged every `REPORT_SECONDS`.
#[derive(Default)]
pub(crate) struct Window {
    by_kind: HashMap<(Lane, String), u64>,
}

impl Window {
    pub(crate) fn add(&mut self, lane: Lane, part: Use, ns: u64, kind: &'static str) {
        let name = match part {
            Use::Wait if kind.is_empty() => "wait".to_owned(),
            Use::Wait => format!("wait ({kind})"),
            Use::Idle => "idle".to_owned(),
            Use::Title | Use::TuxBox => kind.to_owned(),
        };
        *self.by_kind.entry((lane, name)).or_default() += ns;
    }

    /// One line per queue type with any time, its kinds largest first.
    pub(crate) fn lines(&self, seconds: f64) -> Vec<String> {
        let mut lines = Vec::new();
        for lane in LANES {
            let mut kinds: Vec<_> = self
                .by_kind
                .iter()
                .filter(|((at, _), ns)| *at == lane && **ns != 0)
                .map(|((_, k), ns)| (k.as_str(), *ns))
                .collect();
            if kinds.is_empty() {
                continue;
            }
            kinds.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            // Wine cuts a debug line near 300 characters.
            let mut line = format!("queue time {seconds:.1}s {}:", lane.name());
            let mut first = true;
            for (kind, ns) in kinds {
                let part = format!("{kind} {:.0} ms", ns as f64 / 1e6);
                if !first && line.len() + part.len() + 2 > 250 {
                    lines.push(line);
                    line = format!("queue time {seconds:.1}s {} (cont.):", lane.name());
                    first = true;
                }
                line.push_str(if first { " " } else { ", " });
                line.push_str(&part);
                first = false;
            }
            lines.push(line);
        }
        lines
    }
}

static WINDOW: Mutex<Option<(Instant, Window)>> = Mutex::new(None);

/// The waits issued on each queue, by its address, since its last submission.
static PENDING: Mutex<Vec<(usize, &'static str)>> = Mutex::new(Vec::new());

/// The same text every time, so a reason costs one allocation for the run.
fn intern(text: &str) -> &'static str {
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(known) = seen.iter().find(|known| **known == text) {
        return known;
    }
    let leaked: &'static str = Box::leak(text.to_owned().into_boxed_str());
    seen.push(leaked);
    leaked
}

/// `queue` was given a wait described by `what`.
pub(crate) fn waited(queue: usize, what: &str) {
    if !enabled() {
        return;
    }
    note_wait(&mut PENDING.lock().unwrap_or_else(|e| e.into_inner()), queue, what);
}

/// Add `what` to `queue`'s waits, once.
fn note_wait(pending: &mut Vec<(usize, &'static str)>, queue: usize, what: &str) {
    match pending.iter_mut().find(|(at, _)| *at == queue) {
        Some((_, waits)) if waits.split(" + ").any(|known| known == what) => {}
        Some((_, waits)) if waits.is_empty() => *waits = intern(what),
        Some((_, waits)) => *waits = intern(&format!("{waits} + {what}")),
        None => pending.push((queue, intern(what))),
    }
}

/// The waits `queue` was given since the last call, empty for none.
pub(crate) fn take_waits(queue: usize) -> &'static str {
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    pending.iter_mut().find(|(at, _)| *at == queue).map_or("", |(_, waits)| std::mem::take(waits))
}

/// Add a span to the frame's totals and to the logged window.
pub(crate) fn add(lane: Lane, part: Use, ns: u64, kind: &'static str) {
    TOTALS[slot(lane, part)].fetch_add(ns, Ordering::Relaxed);
    let now = Instant::now();
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (start, spans) = window.get_or_insert_with(|| (now, Window::default()));
    spans.add(lane, part, ns, kind);
    let seconds = now.saturating_duration_since(*start).as_secs_f64();
    if seconds >= REPORT_SECONDS {
        let lines = spans.lines(seconds);
        *window = None;
        for line in lines {
            super::log(&line);
        }
    }
}

/// Add CPU time a TuxBox worker spent while `lane`'s queue waited for it to
/// the logged window, named `what`. Frame totals are unchanged.
pub(crate) fn note(lane: Lane, what: &'static str, ns: u64) {
    if !enabled() {
        return;
    }
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (_, spans) = window.get_or_insert_with(|| (Instant::now(), Window::default()));
    *spans.by_kind.entry((lane, format!("cpu: {what}"))).or_default() += ns;
}

/// Column names the frame log appends, matching `Frame::columns`.
pub(crate) const COLUMNS: &str = "gpu_direct_title_ms,gpu_direct_tuxbox_ms,gpu_direct_wait_ms,gpu_direct_idle_ms,\
gpu_compute_title_ms,gpu_compute_tuxbox_ms,gpu_compute_wait_ms,gpu_compute_idle_ms,\
gpu_copy_title_ms,gpu_copy_tuxbox_ms,gpu_copy_wait_ms,gpu_copy_idle_ms";

/// The queue time spans that ended in one frame.
#[derive(Default)]
pub(crate) struct Frame {
    totals: [u64; LANES.len() * USES],
}

/// The spans since the last call, starting the next frame from zero.
pub(crate) fn take() -> Frame {
    Frame { totals: std::array::from_fn(|at| TOTALS[at].swap(0, Ordering::Relaxed)) }
}

impl Frame {
    /// The values for `COLUMNS`.
    pub(crate) fn columns(&self) -> String {
        let values: Vec<String> = self.totals.iter().map(|ns| format!("{:.3}", *ns as f64 / 1e6)).collect();
        values.join(",")
    }
}

#[cfg(test)]
#[path = "../tests/diagnostics/queue_time.rs"]
mod tests;
