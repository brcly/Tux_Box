//! CPU time spent submitting guest work, per queue type, for finding where a
//! slow frame waits. `TUXBOX_SUBMIT_PROFILE=1` turns it on; with `TUXBOX_LOG`
//! set, a summary of the last window is logged about every 5 s.
use std::fmt::Write;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Where a submitting thread spends its time.
#[derive(Clone, Copy)]
pub(crate) enum Stage {
    /// A whole `ExecuteCommandLists` call.
    Batch,
    /// Waiting for the queue's submission lock.
    Lock,
    /// Copying CPU writes into shadow heaps on hosts that cannot import section views.
    Shadow,
    /// Pinning each list's descriptor leases.
    Pin,
    /// Settling placement dependencies before the host submit.
    Placement,
    /// Host `ExecuteCommandLists` with its label-wait splits.
    Host,
    /// Handing pinned descriptor tables to the retire fence.
    Commit,
    /// The time between one batch returning and the next arriving.
    Gap,
    /// A title `Signal` or `Wait` on the queue, including its lock.
    Fence,
}

/// Sub-steps of the placement stage, summed over every queue.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    /// Collecting the placed textures viewed in the batch's heaps. Units are
    /// distinct textures, bytes their guest sizes.
    Gather,
    /// Checking each texture against unpublished writes. Units are the
    /// textures left to refresh from guest memory.
    Pending,
    /// Resolving each refreshed texture's guest pages with one XMem call.
    /// Units are textures.
    Resolve,
    /// Copying mips out of guest memory: changed mips, and every mip of a
    /// texture that cannot be digested where it lies. Units are mips.
    Read,
    /// Digesting mips, in guest memory or in their copies. Units are mips.
    Digest,
    /// Recording, waiting for and submitting uploads of changed mips. Units
    /// are changed mips, bytes their footprint sizes.
    Upload,
    /// The detiling inside `Upload`. Bytes are guest bytes detiled.
    Detile,
    /// Queue waits for publications, uploads and other queues' reads. Units
    /// are waits issued.
    Waits,
    /// Recording the readback of textures the batch writes. Units are textures.
    Readback,
    /// A title CPU cache flush refreshing every placed texture. Units are textures.
    Flush,
    /// Asking XMem which watched textures the OS saw written. Units are the
    /// host memory runs scanned.
    Scan,
    /// Noting the batch as a reader of every texture it views, after the host
    /// submit. Units are textures.
    Readers,
    /// Deciding whether the batch runs in phases (`handoffs::plan`). Units
    /// are batches.
    Order,
    /// Planning, recording and issuing the queue-backed copies around the
    /// guest lists, with the host submit inside. Units are images read.
    Copies,
    /// Inside `Copies`: which textures ahead of their pages land first
    /// (`ahead::plan`). Units are images read.
    CopiesPlan,
    /// Inside `Copies`: recording the gathers and publications, and noting
    /// the batch's writers. Units are images read.
    CopiesRecord,
    /// Inside `Copies`: the guest lists with the lease around each label
    /// wait. Units are batches.
    CopiesGuest,
    /// Inside `CopiesRecord`: XMem's scan and which images still hold their
    /// pages' bytes (`unchanged`). Units are images.
    RecordFresh,
    /// Inside `CopiesRecord`: what each image needs, with the pages
    /// publications land on. Units are images.
    RecordMoves,
    /// Inside `CopiesRecord`: each image's hold, and the gathers, scatters
    /// and publications recorded for those that move. Units are images.
    RecordLists,
    /// Inside `CopiesRecord`: after the recording, the deferral marks, the
    /// handoffs and the queue's copy worker. Units are batches.
    RecordTail,
    /// On the publication worker: comparing read back mips, and the title
    /// memory they came from, with the last publication. Units are mips.
    Compare,
    /// On the publication worker: re-tiling mips that were not skipped, and
    /// digesting them. Units are mips, bytes their guest sizes.
    Retile,
    /// On the publication worker: checking title memory again and writing the
    /// re-tiled mips to it. Units are mips.
    Store,
}

const STEPS: usize = 24;
const STEP_NAMES: [&str; STEPS] = [
    "gather",
    "pending",
    "resolve",
    "read",
    "digest",
    "upload",
    "detile",
    "waits",
    "readback",
    "flush",
    "scan",
    "readers",
    "order",
    "copies",
    "copies-plan",
    "copies-record",
    "copies-guest",
    "record-fresh",
    "record-moves",
    "record-lists",
    "record-tail",
    "publish-compare",
    "publish-retile",
    "publish-store",
];

/// What the placement refresh met, as a count and bytes, summed per window.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Mips digested where the title's memory holds them.
    InPlace,
    /// Mips read the old way because their texture is not in XMem memory.
    NotXmem,
    /// ... because XMem refused the texture's range (a page is not mapped).
    Refused,
    /// ... because reading in place faulted, now or on an earlier check, or
    /// the fault handler is missing.
    Faulted,
    /// Refreshed textures and their plane sizes.
    Plane,
    /// Their mips and the bytes those cover.
    Mips,
    /// Mips that could not be read: a page XMem does not map.
    UnreadUnmapped,
    /// ... XMem refused the range for another reason.
    UnreadRefused,
    /// ... a page is `PAGE_NOACCESS` or a guard page.
    UnreadNoAccess,
    /// ... a page is reserved or free.
    UnreadUncommitted,
    /// ... anything else.
    UnreadOther,
    /// Refreshed textures by the XMem backing of their pages, classified once
    /// per window: private CPU views,
    Private,
    /// private arenas (pages with only GPU aliases),
    Arena,
    /// shared sections (pages promoted for a second CPU view),
    Section,
    /// no backing yet,
    Unbacked,
    /// not mapped,
    Unmapped,
    /// pages under a hold (a host import, or another thread's read),
    Held,
    /// and textures not in XMem memory.
    Foreign,
    /// Textures left unchecked, because XMem tracks their pages and nothing
    /// wrote them.
    Unwritten,
    /// Textures checked because a write reached a page of theirs, or their
    /// pages were remapped,
    Written,
    /// ... the provider wrote them or their last check did not settle,
    Noted,
    /// ... a page is under a host import, which the GPU can write,
    WatchHeld,
    /// ... a page is section-backed, with more than one writable view,
    WatchSection,
    /// ... a page is not mapped by XMem,
    WatchUnmapped,
    /// ... a page has no backing yet,
    WatchUnbacked,
    /// ... or a page is in memory the OS does not watch.
    Unwatched,
    /// Textures left unchecked over pages under a host import: no CPU write
    /// reached them and the provider recorded no GPU write to them.
    HeldUnwritten,
    /// Textures checked because the provider recorded a GPU write to their
    /// bytes through a host import.
    GpuWritten,
}

const COUNTS: usize = 28;
const COUNT_LINES: [(&str, &[(Count, &str)]); 4] = [
    (
        "reads",
        &[
            (Count::InPlace, "in-place"),
            (Count::NotXmem, "not-xmem"),
            (Count::Refused, "refused"),
            (Count::Faulted, "faulted"),
            (Count::Plane, "planes"),
            (Count::Mips, "mips"),
        ],
    ),
    (
        "unread",
        &[
            (Count::UnreadUnmapped, "unmapped"),
            (Count::UnreadRefused, "refused"),
            (Count::UnreadNoAccess, "noaccess"),
            (Count::UnreadUncommitted, "uncommitted"),
            (Count::UnreadOther, "other"),
        ],
    ),
    (
        "backing",
        &[
            (Count::Private, "private"),
            (Count::Arena, "arena"),
            (Count::Section, "section"),
            (Count::Unbacked, "unbacked"),
            (Count::Unmapped, "unmapped"),
            (Count::Held, "held"),
            (Count::Foreign, "not-xmem"),
        ],
    ),
    (
        "watch",
        &[
            (Count::Unwritten, "unwritten"),
            (Count::Written, "written"),
            (Count::Noted, "noted"),
            (Count::WatchHeld, "held"),
            (Count::WatchSection, "section"),
            (Count::WatchUnmapped, "unmapped"),
            (Count::WatchUnbacked, "unbacked"),
            (Count::Unwatched, "unwatched"),
            (Count::HeldUnwritten, "held-unwritten"),
            (Count::GpuWritten, "gpu-written"),
        ],
    ),
];

impl Step {
    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        STEP_NAMES[self as usize]
    }
}

/// One batch's placement sub-steps, recorded together so that each step's
/// maximum is per batch.
#[derive(Default)]
pub(crate) struct Tally {
    on: bool,
    /// Nanoseconds, units and bytes.
    steps: [(u64, u64, u64); STEPS],
    counts: [(u64, u64); COUNTS],
}

impl Tally {
    pub(crate) fn new() -> Self {
        Self { on: enabled(), ..Self::default() }
    }

    pub(crate) fn on() -> Self {
        Self { on: true, ..Self::default() }
    }

    pub(crate) fn is_on(&self) -> bool {
        self.on
    }

    /// Adds to a counter of what the refresh met.
    pub(crate) fn note(&mut self, count: Count, units: u64, bytes: u64) {
        if self.on {
            let cell = &mut self.counts[count as usize];
            cell.0 += units;
            cell.1 += bytes;
        }
    }

    #[cfg(test)]
    pub(crate) fn counted(&self, count: Count) -> (u64, u64) {
        self.counts[count as usize]
    }

    /// A start time for `add`, or `None` while profiling is off.
    pub(crate) fn begin(&self) -> Option<u64> {
        self.on.then(now)
    }

    pub(crate) fn add(&mut self, begin: Option<u64>, step: Step, units: u64, bytes: u64) {
        if let Some(begin) = begin {
            let cell = &mut self.steps[step as usize];
            cell.0 += now().saturating_sub(begin);
            cell.1 += units;
            cell.2 += bytes;
        }
    }

    /// Adds units and bytes without time.
    pub(crate) fn count(&mut self, step: Step, units: u64, bytes: u64) {
        if self.on {
            let cell = &mut self.steps[step as usize];
            cell.1 += units;
            cell.2 += bytes;
        }
    }

    #[cfg(test)]
    pub(crate) fn units(&self, step: Step) -> (u64, u64) {
        let cell = self.steps[step as usize];
        (cell.1, cell.2)
    }

    /// Nanoseconds and units of one step.
    #[cfg(test)]
    pub(crate) fn time(&self, step: Step) -> (u64, u64) {
        let cell = self.steps[step as usize];
        (cell.0, cell.1)
    }

    pub(crate) fn finish(self) {
        if self.on {
            PROFILE.record_tally(&self);
        }
    }

    /// Combines per-worker tallies from one parallel batch step. Wall times take
    /// the slowest worker while unit and byte counters are summed.
    pub(crate) fn merge_parallel(&mut self, workers: &[Tally]) {
        if !self.on {
            return;
        }
        for (i, cell) in self.steps.iter_mut().enumerate() {
            cell.0 += workers.iter().map(|w| w.steps[i].0).max().unwrap_or(0);
            for w in workers {
                cell.1 += w.steps[i].1;
                cell.2 += w.steps[i].2;
            }
        }
        for (c, cell) in self.counts.iter_mut().enumerate() {
            for w in workers {
                cell.0 += w.counts[c].0;
                cell.1 += w.counts[c].1;
            }
        }
    }
}

#[derive(Default)]
struct StepCell {
    batches: AtomicU64,
    total: AtomicU64,
    max: AtomicU64,
    units: AtomicU64,
    bytes: AtomicU64,
    max_bytes: AtomicU64,
}

const STAGES: usize = 9;
const NAMES: [&str; STAGES] = ["batch", "lock", "shadow", "pin", "placement", "host", "commit", "gap", "fence"];
/// Queue types by `D3D12_COMMAND_LIST_TYPE`: direct 0, compute 2, copy 3.
const QUEUES: [(usize, &str); 3] = [(0, "direct"), (2, "compute"), (3, "copy")];
const WINDOW_NS: u64 = 5_000_000_000;

#[derive(Default)]
struct Cell {
    count: AtomicU64,
    total: AtomicU64,
    max: AtomicU64,
}

#[derive(Default)]
pub(crate) struct Profile {
    cells: [[Cell; STAGES]; 4],
    lists: [AtomicU64; 4],
    steps: [StepCell; STEPS],
    counts: [(AtomicU64, AtomicU64); COUNTS],
    publications: Cell,
    published_bytes: AtomicU64,
    flushes: std::sync::Mutex<Vec<(u32, String, u64)>>,
    last_end: [AtomicU64; 4],
    window_start: AtomicU64,
}

impl Profile {
    pub(crate) fn record(&self, queue: i32, stage: Stage, ns: u64) {
        let cell = &self.cells[queue.cast_unsigned() as usize & 3][usize::from(stage as u8)];
        cell.count.fetch_add(1, Ordering::Relaxed);
        cell.total.fetch_add(ns, Ordering::Relaxed);
        cell.max.fetch_max(ns, Ordering::Relaxed);
    }

    pub(crate) fn record_tally(&self, tally: &Tally) {
        for (cell, &(ns, units, bytes)) in self.steps.iter().zip(&tally.steps) {
            if ns == 0 && units == 0 && bytes == 0 {
                continue;
            }
            cell.batches.fetch_add(1, Ordering::Relaxed);
            cell.total.fetch_add(ns, Ordering::Relaxed);
            cell.max.fetch_max(ns, Ordering::Relaxed);
            cell.units.fetch_add(units, Ordering::Relaxed);
            cell.bytes.fetch_add(bytes, Ordering::Relaxed);
            cell.max_bytes.fetch_max(bytes, Ordering::Relaxed);
        }
        for (cell, &(units, bytes)) in self.counts.iter().zip(&tally.counts) {
            if units != 0 || bytes != 0 {
                cell.0.fetch_add(units, Ordering::Relaxed);
                cell.1.fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    /// Notes a batch arriving at `now`, and the gap since the last one ended.
    pub(crate) fn batch_start(&self, queue: i32, lists: u32, now: u64) {
        let slot = queue.cast_unsigned() as usize & 3;
        self.lists[slot].fetch_add(lists.into(), Ordering::Relaxed);
        let last = self.last_end[slot].load(Ordering::Relaxed);
        if last != 0 && now > last {
            self.record(queue, Stage::Gap, now - last);
        }
    }

    pub(crate) fn batch_end(&self, queue: i32, now: u64) {
        self.last_end[queue.cast_unsigned() as usize & 3].store(now, Ordering::Relaxed);
    }

    /// One summary line per active queue for the window ending at `now`, once
    /// it is `WINDOW_NS` old. Wine truncates long debug strings, so each queue
    /// gets its own line. Only one caller gets each window; its counters
    /// restart at zero.
    pub(crate) fn take_window(&self, now: u64) -> Option<Vec<String>> {
        let start = self.window_start.load(Ordering::Relaxed);
        if start == 0 {
            let _ = self.window_start.compare_exchange(0, now.max(1), Ordering::Relaxed, Ordering::Relaxed);
            return None;
        }
        if now.saturating_sub(start) < WINDOW_NS
            || self.window_start.compare_exchange(start, now, Ordering::Relaxed, Ordering::Relaxed).is_err()
        {
            return None;
        }
        let window = (now - start) as f64 * 1e-9;
        let mut lines = Vec::new();
        for (slot, name) in QUEUES {
            let lists = self.lists[slot].swap(0, Ordering::Relaxed);
            let taken: Vec<_> = self.cells[slot]
                .iter()
                .map(|cell| {
                    (
                        cell.count.swap(0, Ordering::Relaxed),
                        cell.total.swap(0, Ordering::Relaxed),
                        cell.max.swap(0, Ordering::Relaxed),
                    )
                })
                .collect();
            if taken.iter().all(|&(count, ..)| count == 0) {
                continue;
            }
            let mut line = format!("submit profile {window:.1}s {name}: lists={lists}");
            for (stage, (count, total, max)) in taken.into_iter().enumerate() {
                if count != 0 {
                    let _ = write!(
                        line,
                        " {}={}x/{:.3}ms/max{:.3}ms",
                        NAMES[stage],
                        count,
                        total as f64 * 1e-6,
                        max as f64 * 1e-6
                    );
                }
            }
            lines.push(line);
        }
        // Placement steps get a line each, which keeps every line short.
        for (cell, name) in self.steps.iter().zip(STEP_NAMES) {
            let batches = cell.batches.swap(0, Ordering::Relaxed);
            let (total, max) = (cell.total.swap(0, Ordering::Relaxed), cell.max.swap(0, Ordering::Relaxed));
            let (units, bytes) = (cell.units.swap(0, Ordering::Relaxed), cell.bytes.swap(0, Ordering::Relaxed));
            let max_bytes = cell.max_bytes.swap(0, Ordering::Relaxed);
            if batches != 0 {
                lines.push(format!(
                    "submit profile {window:.1}s placement {name}: {batches}x/{:.3}ms/max{:.3}ms units={units} {:.1}MiB/max{:.1}MiB",
                    total as f64 * 1e-6,
                    max as f64 * 1e-6,
                    bytes as f64 / 1048576.0,
                    max_bytes as f64 / 1048576.0
                ));
            }
        }
        for (name, counts) in COUNT_LINES {
            let taken: Vec<_> = counts
                .iter()
                .map(|&(count, label)| {
                    let cell = &self.counts[count as usize];
                    (label, cell.0.swap(0, Ordering::Relaxed), cell.1.swap(0, Ordering::Relaxed))
                })
                .collect();
            if taken.iter().any(|&(_, units, bytes)| units != 0 || bytes != 0) {
                let mut line = format!("submit profile {window:.1}s placement {name}:");
                for (label, units, bytes) in taken {
                    let _ = write!(line, " {label}={units}/{:.1}MiB", bytes as f64 / 1048576.0);
                }
                lines.push(line);
            }
        }
        let published = self.publications.count.swap(0, Ordering::Relaxed);
        if published != 0 {
            lines.push(format!(
                "submit profile {window:.1}s placement publication: {published}x/{:.3}ms/max{:.3}ms {:.1}MiB",
                self.publications.total.swap(0, Ordering::Relaxed) as f64 * 1e-6,
                self.publications.max.swap(0, Ordering::Relaxed) as f64 * 1e-6,
                self.published_bytes.swap(0, Ordering::Relaxed) as f64 / 1048576.0,
            ));
        }
        let flushes = std::mem::take(&mut *self.flushes.lock().unwrap_or_else(|e| e.into_inner()));
        if !flushes.is_empty() {
            let mut line = format!("submit profile {window:.1}s placement flush callers:");
            for (thread, name, calls) in flushes {
                let _ = write!(line, " {thread:#x}");
                if !name.is_empty() {
                    let _ = write!(line, "({name})");
                }
                let _ = write!(line, "={calls}");
            }
            lines.push(line);
        }
        Some(lines)
    }

    fn flush_call(&self, thread: u32, name: impl FnOnce() -> String) {
        let mut flushes = self.flushes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = flushes.iter_mut().find(|entry| entry.0 == thread) {
            entry.2 += 1;
        } else if flushes.len() < 16 {
            flushes.push((thread, name(), 1));
        } else {
            // Past 16 threads, the rest share one entry.
            match flushes.iter_mut().find(|entry| entry.0 == 0) {
                Some(entry) => entry.2 += 1,
                None => flushes.push((0, "others".into(), 1)),
            }
        }
    }
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
static PROFILE: LazyLock<Profile> = LazyLock::new(Profile::default);

pub(crate) fn enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("TUXBOX_SUBMIT_PROFILE").is_some_and(|v| v == "1"));
    *ENABLED
}

/// Which profile window is open, so that per-texture work is done once per window.
pub(crate) fn window() -> u64 {
    PROFILE.window_start.load(Ordering::Relaxed)
}

/// Notes a `D3DFlushEntireCpuCache` call by the calling thread.
pub(crate) fn flush_call() {
    if !enabled() {
        return;
    }
    use windows::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, GetThreadDescription};
    // SAFETY: it only reads the calling thread's id.
    let thread = unsafe { GetCurrentThreadId() };
    PROFILE.flush_call(thread, || {
        // SAFETY: the pseudo-handle names the calling thread, whose description the call copies into a new
        // string.
        let name = unsafe { GetThreadDescription(GetCurrentThread()) };
        name.ok()
            .map(|name| {
                // SAFETY: `name` is the NUL-terminated string `GetThreadDescription` returned, alive until
                // freed below.
                let text = unsafe { name.to_string() }.unwrap_or_default();
                // SAFETY: `name` was allocated by `GetThreadDescription` for the caller to free with
                // `LocalFree`, and is not used after.
                unsafe {
                    windows::Win32::Foundation::LocalFree(Some(windows::Win32::Foundation::HLOCAL(name.0.cast())))
                };
                text
            })
            .unwrap_or_default()
    });
}

/// Times one publication of GPU-written textures back to title memory.
pub(crate) fn publication<T>(bytes: u64, work: impl FnOnce() -> T) -> T {
    if !enabled() {
        return work();
    }
    let begin = now();
    let result = work();
    let ns = now().saturating_sub(begin);
    PROFILE.publications.count.fetch_add(1, Ordering::Relaxed);
    PROFILE.publications.total.fetch_add(ns, Ordering::Relaxed);
    PROFILE.publications.max.fetch_max(ns, Ordering::Relaxed);
    PROFILE.published_bytes.fetch_add(bytes, Ordering::Relaxed);
    result
}

fn now() -> u64 {
    // Zero means "not yet" in the profile, so time starts at 1 ns.
    u64::try_from(EPOCH.elapsed().as_nanos()).unwrap_or(u64::MAX - 1) + 1
}

/// A running measurement; `None` while profiling is off.
pub(crate) struct Timer(Option<u64>);

/// Whether stages are timed: for this profile, or for the frame log's columns
/// (`diagnostics::frame_breakdown`).
fn timing() -> bool {
    enabled() || crate::diagnostics::frame_breakdown::enabled()
}

/// A finished stage, to this profile and the frame log as each is on.
fn finished(queue: i32, stage: Stage, ns: u64) {
    if enabled() {
        PROFILE.record(queue, stage, ns);
    }
    if crate::diagnostics::frame_breakdown::enabled() {
        crate::diagnostics::frame_breakdown::submit_stage(stage, ns);
    }
}

pub(crate) fn start() -> Timer {
    Timer(timing().then(now))
}

impl Timer {
    pub(crate) fn stop(self, queue: i32, stage: Stage) {
        if let Some(begin) = self.0 {
            finished(queue, stage, now().saturating_sub(begin));
        }
    }
}

/// Times `work` as `stage`.
pub(crate) fn time<T>(queue: i32, stage: Stage, work: impl FnOnce() -> T) -> T {
    let timer = start();
    let result = work();
    timer.stop(queue, stage);
    result
}

/// Starts a batch timer and records the gap since the queue's last batch.
pub(crate) fn batch_start(queue: i32, lists: u32) -> Timer {
    if !timing() {
        return Timer(None);
    }
    let begin = now();
    if enabled() {
        PROFILE.batch_start(queue, lists, begin);
    }
    Timer(Some(begin))
}

pub(crate) fn batch_end(queue: i32, timer: Timer) {
    let Some(begin) = timer.0 else { return };
    let end = now();
    finished(queue, Stage::Batch, end.saturating_sub(begin));
    if !enabled() {
        return;
    }
    PROFILE.batch_end(queue, end);
    for line in PROFILE.take_window(end).into_iter().flatten() {
        crate::diagnostics::log(&line);
    }
}

#[cfg(test)]
#[path = "tests/submit_profile.rs"]
mod tests;
