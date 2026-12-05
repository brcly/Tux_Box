//! What each queue's placement workers are blocked on, for the wedge-moment
//! dump: the reader fence and tick a readback worker waits for, and the images
//! a copy worker holds or waits to hold. Diagnostic only; nothing here changes
//! production ordering, and every entry is recorded only under `TUXBOX_LOG`.
//!
//! The copy worker takes one image lock per job (`queue_use`), and the readback
//! worker waits on its queue's reader fence (`publication`). A stalled frame is
//! often a queue whose copy worker holds an image another queue's guest list
//! needs, or whose readback worker waits on a fence its own queue has not
//! reached. Pairing waiters with holders makes that first domino visible.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::core::Interface;

/// Where one queue's copy (`queue_use`) worker is in its job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyPhase {
    /// Has not taken the image lock: waiting for the GPU's arrival signal, or
    /// for another queue to let the images go.
    Waiting,
    /// Holds the image lock: copying, or waiting for the GPU to finish.
    Holding,
}

/// One queue's copy worker state. The fence value is read live at report time,
/// so an entry published before a long wait still shows whether the GPU arrived.
pub(crate) struct CopyState {
    queue: usize,
    phase: CopyPhase,
    /// Whether this job takes the image lock at all.
    hold: bool,
    fence: ID3D12Fence,
    /// The native image keys this job gathers or scatters.
    images: Vec<usize>,
}

// SAFETY: D3D12 fences are free-threaded; the registry only reads their values.
unsafe impl Send for CopyState {}

/// One queue's readback (publication) worker wait: the reader fence and tick it
/// is blocked on. The reader value is read live at report time.
pub(crate) struct ReadbackState {
    queue: usize,
    tick: u64,
    reader: ID3D12Fence,
}

// SAFETY: D3D12 fences are free-threaded; the registry only reads their values.
unsafe impl Send for ReadbackState {}

static COPYS: LazyLock<Mutex<HashMap<usize, CopyState>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static READBACKS: LazyLock<Mutex<HashMap<usize, ReadbackState>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Record that `queue`'s copy worker is `phase` on a job over `images`. The
/// fence and images are cloned only when logging, so production pays nothing.
pub(crate) fn note_copy(queue: usize, phase: CopyPhase, hold: bool, fence: &ID3D12Fence, images: &[usize]) {
    if crate::diagnostics::logging() {
        let state = CopyState { queue, phase, hold, fence: fence.clone(), images: images.to_vec() };
        COPYS.lock().unwrap_or_else(|error| error.into_inner()).insert(queue, state);
    }
}

pub(crate) fn clear_copy(queue: usize) {
    if crate::diagnostics::logging() {
        COPYS.lock().unwrap_or_else(|error| error.into_inner()).remove(&queue);
    }
}

/// Record that `queue`'s readback worker is blocked waiting for `reader` tick.
pub(crate) fn note_readback(queue: usize, tick: u64, reader: &ID3D12Fence) {
    if crate::diagnostics::logging() {
        let state = ReadbackState { queue, tick, reader: reader.clone() };
        READBACKS.lock().unwrap_or_else(|error| error.into_inner()).insert(queue, state);
    }
}

pub(crate) fn clear_readback(queue: usize) {
    if crate::diagnostics::logging() {
        READBACKS.lock().unwrap_or_else(|error| error.into_inner()).remove(&queue);
    }
}

/// A copy worker's state with its fence value read once.
#[derive(Debug)]
pub(crate) struct CopyView {
    pub queue: usize,
    pub phase: CopyPhase,
    pub hold: bool,
    pub fence_now: u64,
    pub images: Vec<usize>,
}

/// A readback worker's wait with its reader value read once.
#[derive(Debug)]
pub(crate) struct ReadbackView {
    pub queue: usize,
    pub tick: u64,
    pub reader: usize,
    pub reader_now: u64,
}

/// Read every registered worker's current fence values once, for analysis.
pub(crate) fn snapshot() -> (Vec<CopyView>, Vec<ReadbackView>) {
    let copys = COPYS.lock().unwrap_or_else(|error| error.into_inner());
    let copies = copys
        .values()
        .map(|state| {
            // SAFETY: the registry owns this fence clone through the read.
            let fence_now = unsafe { state.fence.GetCompletedValue() };
            CopyView {
                queue: state.queue,
                phase: state.phase,
                hold: state.hold,
                fence_now,
                images: state.images.clone(),
            }
        })
        .collect();
    drop(copys);
    let readbacks = READBACKS.lock().unwrap_or_else(|error| error.into_inner());
    let readbacks = readbacks
        .values()
        .map(|state| {
            // SAFETY: the registry owns this fence clone through the read.
            let reader_now = unsafe { state.reader.GetCompletedValue() };
            ReadbackView { queue: state.queue, tick: state.tick, reader: state.reader.as_raw().addr(), reader_now }
        })
        .collect();
    (copies, readbacks)
}

/// One image a copy worker waits to hold, and the queue that holds it.
#[derive(Debug, PartialEq)]
pub(crate) struct Contention {
    pub image: usize,
    pub waiter: usize,
    pub holder: usize,
}

/// Pair each image a worker waits on (past the GPU's arrival, lock set, not yet
/// running) with the queue holding it (running with that image). An image-lock
/// deadlock shows as two queues each waiting on what the other holds; the title
/// fence labels behind them are reported separately by the held-writers dump.
pub(crate) fn contention(copies: &[CopyView]) -> Vec<Contention> {
    let mut holders: HashMap<usize, usize> = HashMap::new();
    for view in copies.iter().filter(|view| view.phase == CopyPhase::Holding && view.hold) {
        for image in &view.images {
            holders.entry(*image).or_insert(view.queue);
        }
    }
    let mut out = Vec::new();
    for view in copies.iter().filter(|view| view.phase == CopyPhase::Waiting && view.hold && view.fence_now >= 1) {
        for image in &view.images {
            if let Some(holder) = holders.get(image) {
                out.push(Contention { image: *image, waiter: view.queue, holder: *holder });
            }
        }
    }
    out
}

/// Log, at the wedge moment, what every queue's workers are blocked on and any
/// image-lock contention, so a stalled frame's first domino is visible.
pub(crate) fn report() {
    let (copies, readbacks) = snapshot();
    for view in &readbacks {
        crate::diagnostics::log(&format!(
            "readback worker queue={:#x} tick={} reader={:#x} now={}",
            view.queue, view.tick, view.reader, view.reader_now
        ));
    }
    for view in &copies {
        let shown: Vec<String> = view.images.iter().take(4).map(|image| format!("{image:#x}")).collect();
        let more = view.images.len().saturating_sub(4);
        let phase = if view.phase == CopyPhase::Holding { "holding" } else { "waiting" };
        crate::diagnostics::log(&format!(
            "copy worker queue={:#x} {phase} hold={} fence now={} images=[{}{}]",
            view.queue,
            view.hold,
            view.fence_now,
            shown.join(" "),
            if more > 0 { format!(" +{more}") } else { String::new() },
        ));
    }
    for found in contention(&copies) {
        crate::diagnostics::log(&format!(
            "image lock {:#x}: queue {:#x} waits, queue {:#x} holds",
            found.image, found.waiter, found.holder
        ));
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/worker_report.rs"]
mod tests;
