//! Where each desktop queue has got to, for explaining a stalled memory wait.
//!
//! After every batch and every fence operation the queue signals a private
//! fence. When a wait stalls, the first operation past that fence's value is
//! the one its queue is stopped on.
use std::collections::VecDeque;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;

/// Operations kept per queue.
const KEEP: usize = 256;

struct Op {
    mark: u64,
    text: String,
    /// The fence and value a title wait or signal named.
    fence: Option<(ID3D12Fence, u64)>,
}

struct Track {
    queue: usize,
    kind: i32,
    progress: ID3D12Fence,
    mark: u64,
    armed: Option<u64>,
    ops: VecDeque<Op>,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Track {}

static TRACKS: Mutex<Vec<Track>> = Mutex::new(Vec::new());

/// Each tracked queue with operations still to complete on the GPU, and the
/// fence value those operations reach.
pub(crate) fn pending_fences() -> Vec<(ID3D12Fence, u64)> {
    let tracks = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
    tracks
        .iter()
        .filter_map(|track| {
            // SAFETY: each private progress fence stays alive in TRACKS.
            let done = unsafe { track.progress.GetCompletedValue() };
            (done < track.mark && done != u64::MAX).then(|| (track.progress.clone(), track.mark))
        })
        .collect()
}

/// Arm a shared wake event on every queue that has uncompleted operations.
pub(super) fn arm_progress_wake(event: windows::Win32::Foundation::HANDLE) {
    let mut tracks = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
    for track in tracks.iter_mut() {
        // SAFETY: each private progress fence stays alive in TRACKS.
        let done = unsafe { track.progress.GetCompletedValue() };
        if done < track.mark && done != u64::MAX {
            let target = done.saturating_add(1);
            if track.armed != Some(target)
                // SAFETY: each private progress fence stays alive in TRACKS; the fence only signals `event`
                // later, and a stale handle makes that fail, not touch memory.
                && unsafe { track.progress.SetEventOnCompletion(target, event) }.is_ok()
            {
                track.armed = Some(target);
            }
        }
    }
}

/// Note a wait TuxBox itself just put on `queue`.
pub(crate) fn waited(queue: &ID3D12CommandQueue, what: &str, fence: &ID3D12Fence, value: u64) {
    {
        use windows::core::Interface;
        crate::diagnostics::queue_time::waited(queue.as_raw().addr(), what);
    }
    crate::diagnostics::copy_trace::passed(queue);
    // SAFETY: the queue is live for this call.
    let kind = unsafe { queue.GetDesc() }.Type.0;
    let _ = note(queue, kind, what.into(), Some((fence.clone(), value)));
}

/// Note an operation just given to `queue`, returning the signaled progress
/// fence and value when recorded.
pub(crate) fn note(
    queue: &ID3D12CommandQueue,
    kind: i32,
    text: String,
    fence: Option<(ID3D12Fence, u64)>,
) -> Option<(ID3D12Fence, u64)> {
    use windows::core::Interface;
    let key = queue.as_raw().addr();
    let mut tracks = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
    let at = match tracks.iter().position(|track| track.queue == key) {
        Some(at) => at,
        None => {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: the queue is live for this call.
            if unsafe { queue.GetDevice(&mut device) }.is_err() {
                return None;
            }
            let device = device?;
            // SAFETY: a plain fence on the queue's device.
            let Ok(progress) = (unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }) else {
                return None;
            };
            tracks.push(Track { queue: key, kind, progress, mark: 0, armed: None, ops: VecDeque::new() });
            tracks.len() - 1
        }
    };
    let track = &mut tracks[at];
    track.mark += 1;
    if crate::device::gpu_order::queue_signal(queue, &track.progress, track.mark).is_err() {
        return None;
    }
    let marker = (track.progress.clone(), track.mark);
    if track.ops.len() >= KEEP {
        track.ops.pop_front();
    }
    track.ops.push_back(Op { mark: track.mark, text, fence });
    drop(tracks);
    super::memory_wait::notify_waiters();
    Some(marker)
}

/// Nearest recorded wait or batch for a copy-trace snapshot of this queue.
pub(crate) fn first_pending(queue: usize) -> Option<String> {
    use windows::core::Interface;
    let tracks = TRACKS.try_lock().ok()?;
    let track = tracks.iter().find(|track| track.queue == queue)?;
    // SAFETY: the track owns the progress fence, and each operation retains its wait fence.
    let done = unsafe { track.progress.GetCompletedValue() };
    let op = track.ops.iter().find(|op| Some(op.mark) == done.checked_add(1))?;
    let wait = op.fence.as_ref().map_or_else(String::new, |(fence, target)| {
        // SAFETY: the recorded operation owns this fence through the read.
        let now = unsafe { fence.GetCompletedValue() };
        format!(" fence={:p} target={target} observed={now}", fence.as_raw())
    });
    Some(format!("queue operation #{} {}{wait}", op.mark, op.text))
}

/// Log, for each queue that is behind, the operations it has not passed.
pub(crate) fn report() {
    let tracks = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
    for track in tracks.iter() {
        // SAFETY: the private fence is live.
        let done = unsafe { track.progress.GetCompletedValue() };
        let behind = track.mark.saturating_sub(done);
        crate::diagnostics::log(&format!(
            "queue {:#x} type {} passed {done} of {} operations",
            track.queue, track.kind, track.mark
        ));
        if behind == 0 {
            continue;
        }
        for op in track.ops.iter().filter(|op| op.mark > done).take(6) {
            let fence = op.fence.as_ref().map_or_else(String::new, |(fence, value)| {
                use windows::core::Interface;
                // SAFETY: the clone keeps the title's fence alive.
                let now = unsafe { fence.GetCompletedValue() };
                format!(" fence {:#x} value {value} (now {now})", fence.as_raw().addr())
            });
            crate::diagnostics::log(&format!("queue {:#x} pending #{}: {}{fence}", track.queue, op.mark, op.text));
        }
    }
}
