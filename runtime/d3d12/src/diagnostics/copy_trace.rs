//! Trace the native queue boundaries around placement copies and the guest lists between them.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};
use std::time::Duration;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const KEEP: usize = 4096;
static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("TUXBOX_TRACE_COPY_QUEUE").as_deref() == Ok("1"));
/// The fences also serve `queue_time`, which needs no progress reports.
static FENCED: LazyLock<bool> = LazyLock::new(|| *ENABLED || super::queue_time::enabled());
static TRACKS: Mutex<Vec<Weak<Track>>> = Mutex::new(Vec::new());

pub(crate) fn enabled() -> bool {
    *ENABLED
}

struct Entry {
    lists: Vec<super::gpu_trace::Submitted>,
    id: u64,
    kind: &'static str,
    list: usize,
    batch: u64,
}
#[derive(Default)]
struct History {
    issued: u64,
    observed: u64,
    pending: VecDeque<Entry>,
    reported: Option<u64>,
    retired: Option<Entry>,
}
impl History {
    /// A removed fence no longer provides progress. Keep the last confirmed
    /// completion separate from work that might have run since that sample.
    fn loss_context(&self) -> String {
        let completed = self.observed / 2;
        let describe = |entry: &Entry| format!(" {} list={:#x} tag={:#x}", entry.kind, entry.list, entry.batch);
        let last = self.retired.as_ref().filter(|entry| entry.id == completed).map_or_else(String::new, describe);
        let mut context =
            format!("last observed fence={} completed #{completed}{last} issued={}", self.observed, self.issued);
        if completed < self.issued {
            let next = completed + 1;
            let details = self
                .pending
                .front()
                .filter(|entry| entry.id == next)
                .map_or_else(|| " (description unavailable)".to_owned(), describe);
            let stage = if self.observed.is_multiple_of(2) { "" } else { " (entry observed)" };
            context.push_str(&format!("; first unconfirmed #{next}{details}{stage}"));
        }
        context
    }

    fn submit(&mut self, kind: &'static str, list: usize, batch: u64) -> u64 {
        self.issued += 1;
        if self.pending.len() < KEEP {
            self.pending.push_back(Entry { lists: Vec::new(), id: self.issued, kind, list, batch });
        }
        self.issued
    }
    fn front(&mut self, done: u64) -> Option<(&Entry, &'static str)> {
        // The watcher and submitter may acquire the lock in a different order
        // from their fence reads. A stale sample cannot undo observed progress.
        self.observed = self.observed.max(done);
        let done = self.observed;
        while self.pending.front().is_some_and(|entry| entry.id <= done / 2) {
            self.retired = self.pending.pop_front();
        }
        let entry = self.pending.front().filter(|entry| entry.id == done / 2 + 1)?;
        Some((entry, if done.is_multiple_of(2) { "waiting" } else { "entered" }))
    }
}

/// One progress fence per native queue. Only the diagnostic owns and signals it.
/// A pair of signals surrounds each original ExecuteCommandLists call.
#[derive(Default)]
pub(crate) struct QueueTrace(OnceLock<Option<Arc<Track>>>);

struct Track {
    queue: usize,
    kind: i32,
    fence: ID3D12Fence,
    submit: Mutex<()>,
    history: Mutex<History>,
    failed: AtomicBool,
    /// When the GPU reaches each signal (`queue_time`).
    timeline: Mutex<super::queue_time::Timeline>,
}

impl Track {
    fn new(queue: &ID3D12CommandQueue) -> windows::core::Result<Arc<Self>> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: both objects are live and these calls initialize owned COM references.
        let (kind, fence) = unsafe {
            queue.GetDevice(&mut device)?;
            let fence = device.ok_or(windows::Win32::Foundation::E_POINTER)?.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            (queue.GetDesc().Type.0, fence)
        };
        let track = Arc::new(Self {
            queue: queue.as_raw().addr(),
            kind,
            fence,
            submit: Mutex::default(),
            history: Mutex::default(),
            failed: AtomicBool::new(false),
            timeline: Mutex::default(),
        });
        static WATCH: std::sync::Once = std::sync::Once::new();
        WATCH.call_once(|| {
            if *ENABLED && std::thread::Builder::new().name("TuxBox copy queue trace".into()).spawn(watch).is_err() {
                super::log("copy trace: could not start progress reporting");
            }
        });
        if let Some(lane) = super::queue_time::Lane::of(kind).filter(|_| super::queue_time::enabled()) {
            let followed = Arc::downgrade(&track);
            if std::thread::Builder::new()
                .name("TuxBox queue time".into())
                .spawn(move || follow(&followed, lane))
                .is_err()
            {
                super::log("queue time: could not follow a queue");
            }
        }
        TRACKS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&track));
        Ok(track)
    }

    fn report_loss(&self, reason: &str) {
        let mut history = self.history.lock().unwrap_or_else(|e| e.into_inner());
        if history.reported == Some(u64::MAX) {
            return;
        }
        history.reported = Some(u64::MAX);
        let context = history.loss_context();
        let first = history
            .pending
            .front()
            .filter(|entry| entry.id == history.observed / 2 + 1)
            .map(|entry| (entry.id, entry.lists.clone()));
        drop(history);
        super::log(&format!("copy trace: queue={:#x} type={} {reason}; {context}", self.queue, self.kind));
        if let Some((id, lists)) = first {
            for (index, list) in lists.iter().enumerate() {
                list.report(self.queue, id, index);
            }
        }
    }

    fn report(&self) {
        if self.failed.load(Ordering::Relaxed) {
            return;
        }
        let mut history = self.history.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the track owns this fence through the read.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            drop(history);
            self.report_loss("device removed");
            return;
        }
        let issued = history.issued;
        if history.reported == Some(u64::MAX) || (history.reported == Some(done) && done / 2 == issued) {
            return;
        }
        let repeated = history.reported == Some(done);
        history.reported = Some(done);
        let mut lists = None;
        let status = if let Some((entry, stage)) = history.front(done) {
            if repeated && stage == "entered" && !entry.lists.is_empty() {
                lists = Some((entry.id, entry.lists.clone()));
            }
            format!("{stage} #{} {} list={:#x} tag={:#x}", entry.id, entry.kind, entry.list, entry.batch)
        } else if done / 2 == issued {
            "retired".to_owned()
        } else {
            "oldest pending description unavailable".to_owned()
        };
        let previous =
            history.retired.as_ref().filter(|entry| entry.id == done / 2).map_or_else(String::new, |entry| {
                format!("; last #{} {} list={:#x} tag={:#x}", entry.id, entry.kind, entry.list, entry.batch)
            });
        drop(history);
        super::log(&format!(
            "copy trace: queue={:#x} type={} fence={:p} value={done} issued={issued} {status}{previous}",
            self.queue,
            self.kind,
            self.fence.as_raw()
        ));
        if let Some((id, lists)) = lists {
            for (index, list) in lists.iter().enumerate() {
                list.report(self.queue, id, index);
            }
        }
        // Wine clips long OutputDebugString messages. Keep the wait target and its observed value together.
        if done / 2 < issued
            && let Some(operation) = crate::commands::queue_trace::first_pending(self.queue)
        {
            super::log(&format!("copy trace: queue={:#x} value={done} {operation}", self.queue));
        }
    }
}

/// Note when the GPU reaches each of the track's signals, until the queue goes.
fn follow(track: &Weak<Track>, lane: super::queue_time::Lane) {
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    // SAFETY: no security attributes or name; the event is new. It is never
    // closed: the fence may still hold a registration for it.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return super::log("queue time: no event to follow a queue");
    };
    let (mut reached, mut armed) = (0, 0);
    while let Some(track) = track.upgrade() {
        // SAFETY: the track owns this fence through the read.
        let done = unsafe { track.fence.GetCompletedValue() };
        if done == u64::MAX {
            return;
        }
        if done > reached {
            let now = std::time::Instant::now();
            let mut timeline = track.timeline.lock().unwrap_or_else(|e| e.into_inner());
            timeline.reached_through(done, now, &mut |part, ns, kind| super::queue_time::add(lane, part, ns, kind));
            reached = done;
            continue;
        }
        // One registration per value, however long the queue stays idle.
        if armed != reached + 1 {
            // SAFETY: the fence is live and the event is this thread's, never closed.
            if unsafe { track.fence.SetEventOnCompletion(reached + 1, event) }.is_err() {
                return;
            }
            armed = reached + 1;
        }
        drop(track);
        // SAFETY: the event is this thread's live event. A timeout looks again.
        unsafe { WaitForSingleObject(event, 100) };
    }
}

fn watch() {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let tracks = {
            let mut registry = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
            registry.retain(|track| track.strong_count() != 0);
            registry.iter().filter_map(Weak::upgrade).collect::<Vec<_>>()
        };
        for track in tracks {
            track.report();
        }
    }
}

impl QueueTrace {
    pub(crate) fn around(
        &self,
        queue: &ID3D12CommandQueue,
        kind: &'static str,
        list: usize,
        batch: u64,
        members: impl FnOnce() -> Vec<super::gpu_trace::Submitted>,
        execute: impl FnOnce(),
    ) {
        if !*FENCED {
            return execute();
        }
        let Some(track) = self.0.get_or_init(|| {
            Track::new(queue).inspect_err(|e| super::log(&format!("copy trace: fence setup failed: {e}"))).ok()
        }) else {
            return execute();
        };
        track.around(queue, kind, list, batch, members, execute);
    }

    /// # Safety
    /// The list must be closed, valid for this queue and retained until retirement.
    pub(crate) unsafe fn list(
        &self,
        queue: &ID3D12CommandQueue,
        kind: &'static str,
        list: &ID3D12CommandList,
        batch: u64,
    ) {
        self.around(queue, kind, list.as_raw().addr(), batch, Vec::new, || {
            // SAFETY: required by the caller.
            let executed = crate::device::gpu_order::execute(queue, || unsafe {
                queue.ExecuteCommandLists(&[Some(list.clone())])
            });
            if let Err(error) = executed {
                super::log(&format!("copy trace: {kind} not ordered after tile bindings: {error}"));
            }
        });
    }
}

impl Track {
    fn around(
        &self,
        queue: &ID3D12CommandQueue,
        kind: &'static str,
        list: usize,
        batch: u64,
        members: impl FnOnce() -> Vec<super::gpu_trace::Submitted>,
        execute: impl FnOnce(),
    ) {
        let track = self;
        let _serial = track.submit.lock().unwrap_or_else(|e| e.into_inner());
        if track.failed.load(Ordering::Relaxed) {
            return execute();
        }
        // SAFETY: this track owns the diagnostic fence; no production work waits on it.
        let done = unsafe { track.fence.GetCompletedValue() };
        if done == u64::MAX {
            track.report_loss("device removed");
            return execute();
        }
        let id = {
            let mut history = track.history.lock().unwrap_or_else(|e| e.into_inner());
            if history.reported == Some(u64::MAX) {
                drop(history);
                return execute();
            }
            history.front(done);
            let id = history.submit(kind, list, batch);
            if let Some(entry) = history.pending.back_mut().filter(|e| e.id == id) {
                entry.lists = members();
            }
            id
        };
        if super::queue_time::enabled() {
            let waits = super::queue_time::take_waits(track.queue);
            let mut timeline = track.timeline.lock().unwrap_or_else(|e| e.into_inner());
            timeline.submitted(id, kind, std::time::Instant::now(), waits);
        }
        let signal = |value| {
            // Signals from this trace are serialized.
            if let Err(error) = crate::device::gpu_order::queue_signal(queue, &track.fence, value)
                && !track.failed.swap(true, Ordering::Relaxed)
            {
                super::log(&format!("copy trace: queue={:#x} signal {value} failed: {error}", track.queue));
                track.report_loss("progress signal failed");
            }
        };
        signal(2 * id - 1);
        execute();
        signal(2 * id);
    }
}

/// Under `queue_time`, put an empty entry on `queue` right after a wait was
/// given to it, so the time the queue holds there is named for that wait
/// alone rather than for every wait since its last submission.
pub(crate) fn passed(queue: &ID3D12CommandQueue) {
    if !super::queue_time::enabled() {
        return;
    }
    let key = queue.as_raw().addr();
    let track =
        TRACKS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).find(|t| t.queue == key);
    if let Some(track) = track {
        track.around(queue, super::queue_time::PASSED, 0, 0, Vec::new, || {});
    }
}

#[cfg(test)]
#[path = "../tests/diagnostics/copy_trace.rs"]
mod tests;
