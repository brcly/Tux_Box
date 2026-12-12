//! One order for tile bindings and the rest of the GPU's work.
//!
//! A sparse binding that runs beside other GPU work can fault that work
//! (Xid 13, an MMU fault in a warp) or lose the device on NVIDIA 620.85, even
//! when the work never touches the bound resource. Bindings on the queue
//! that runs the work, or fenced against all of it, did not (ProjectScarlett,
//! and the stress test in `tests/device/gpu_order.rs`). So every binding goes
//! to one queue per device, which first waits for the work queued before it;
//! every queue waits for the newest binding before it runs anything more.
//!
//! A queue held at a wait whose signal is not queued yet cannot be waited
//! for: the signal may come from work ordered after the binding. That wait is
//! a gate. A binding waits for a gated queue's work up to the gate only. The
//! work behind it starts when a later signal opens it, and every later signal
//! follows the binding: a queue's through the wait above, the CPU's
//! (`cpu_signal`) by waiting for the binding first.
use crate::diagnostics::queue_ops::{self, Op};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

mod graph;
use graph::{BINDS, Graph};

/// A queue's own fence. `last` follows the newest work queued on it.
struct Track {
    device: usize,
    fence: ID3D12Fence,
    last: u64,
    /// The newest binding the queue waits for.
    seen: u64,
}

/// A device's queue for bindings, and the value its fence reaches after the
/// newest one.
struct Binder {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    /// The line that queued the newest binding (`queue_ops`).
    site: &'static std::panic::Location<'static>,
}

#[derive(Default)]
struct State {
    tracks: HashMap<usize, Track>,
    binders: HashMap<usize, Binder>,
    graph: Graph,
    /// Every fence the graph names.
    fences: HashMap<usize, ID3D12Fence>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The thread holding `STATE`, and since when (`clock` ns), for stall dumps,
/// which must not wait for the lock.
static HOLDER: AtomicU32 = AtomicU32::new(0);
static HELD_SINCE: AtomicU64 = AtomicU64::new(0);

/// A binding not yet seen done, and the queue fences it waits for.
struct Outstanding {
    value: u64,
    fence: ID3D12Fence,
    queued: u64,
    waits: Vec<(usize, ID3D12Fence, u64)>,
}

/// Bindings not yet seen done, oldest first, apart from `STATE` so that a
/// stall dump can read them while the order is held.
static OUTSTANDING: Mutex<VecDeque<Outstanding>> = Mutex::new(VecDeque::new());
const OUTSTANDING_KEPT: usize = 256;

fn clock() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn key<T: Interface>(object: &T) -> usize {
    object.as_raw().addr()
}

/// `STATE`, locked, with its holder noted until the guard drops.
struct Held(MutexGuard<'static, Option<State>>);

impl core::ops::Deref for Held {
    type Target = Option<State>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl core::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HOLDER.store(0, Ordering::Release);
    }
}

fn state() -> Held {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    HELD_SINCE.store(clock(), Ordering::Relaxed);
    // SAFETY: the call takes no arguments.
    HOLDER.store(unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Release);
    Held(guard)
}

/// For a stall dump: the thread holding the order, and each binding not yet
/// done with the queue fences it waits for. Never waits for a lock.
pub(crate) fn report() -> Vec<String> {
    let mut lines = Vec::new();
    let holder = HOLDER.load(Ordering::Acquire);
    if holder != 0 {
        let ms = clock().saturating_sub(HELD_SINCE.load(Ordering::Relaxed)) / 1_000_000;
        lines.push(format!("tile binding order held by tid {holder:04x} for {ms} ms"));
    }
    let Ok(outstanding) = OUTSTANDING.try_lock() else {
        lines.push("tile bindings outstanding: list busy".to_owned());
        return lines;
    };
    let now = clock();
    for binding in outstanding.iter().filter(|binding| completed(&binding.fence) < binding.value) {
        let waits: Vec<String> = binding
            .waits
            .iter()
            .map(|(queue, fence, target)| {
                format!("queue {queue:#x} fence {:p} {target} (now {})", fence.as_raw(), completed(fence))
            })
            .collect();
        lines.push(format!(
            "tile binding {} on fence {:p} (now {}) queued {} ms ago, after: {}",
            binding.value,
            binding.fence.as_raw(),
            completed(&binding.fence),
            now.saturating_sub(binding.queued) / 1_000_000,
            if waits.is_empty() { "nothing".to_owned() } else { waits.join(", ") }
        ));
    }
    lines
}

fn completed(fence: &ID3D12Fence) -> u64 {
    // SAFETY: the fence is live; the call only reads its value.
    unsafe { fence.GetCompletedValue() }
}

impl State {
    fn track(&mut self, queue: &ID3D12CommandQueue) -> Result<&mut Track> {
        let at = key(queue);
        if !self.tracks.contains_key(&at) {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: the queue is live; the call only writes an interface to `device`.
            unsafe { queue.GetDevice(&mut device)? };
            let device = device.ok_or(windows::Win32::Foundation::E_INVALIDARG)?;
            // SAFETY: the device is live, and the call takes values only.
            let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            self.prune();
            self.tracks.insert(at, Track { device: key(&device), fence, last: 0, seen: 0 });
        }
        Ok(self.tracks.get_mut(&at).expect("inserted above"))
    }

    /// Makes `queue` wait for the newest binding on its device.
    fn after_binds(&mut self, queue: &ID3D12CommandQueue) -> Result<&mut Track> {
        let track = self.track(queue)?;
        let device = track.device;
        if let Some(binder) = self.binders.get(&device)
            && self.tracks[&key(queue)].seen < binder.value
        {
            if completed(&binder.fence) < binder.value {
                let asked = queue_ops::clock();
                // SAFETY: the queue and the binder's fence are live, and the wait takes a value.
                unsafe { queue.Wait(&binder.fence, binder.value)? };
                let now = Instant::now();
                queue_ops::count(Op::BindingWait, std::panic::Location::caller(), asked, asked.unwrap_or(now), now);
            }
            let value = binder.value;
            self.tracks.get_mut(&key(queue)).expect("tracked above").seen = value;
        }
        Ok(self.tracks.get_mut(&key(queue)).expect("tracked above"))
    }

    fn note(&mut self, fence: &ID3D12Fence) {
        self.fences.entry(key(fence)).or_insert_with(|| fence.clone());
    }

    fn settle(&mut self) {
        let fences = &self.fences;
        self.graph.settle(|fence| fences.get(&fence).map_or(u64::MAX, completed));
    }

    /// Forgets queues with nothing queued and no gate, and fences nothing names.
    fn prune(&mut self) {
        let graph = &self.graph;
        self.tracks.retain(|&queue, track| graph.gate(queue).is_some() || completed(&track.fence) < track.last);
        self.fences.retain(|&fence, _| graph.names(fence));
    }
}

/// Runs `op`, which queues work on `queue`, after the newest binding.
#[track_caller]
pub(crate) fn execute<R>(queue: &ID3D12CommandQueue, op: impl FnOnce() -> R) -> Result<R> {
    let (site, asked) = (std::panic::Location::caller(), queue_ops::clock());
    let mut state = state();
    let locked = Instant::now();
    let track = state.get_or_insert_default().after_binds(queue)?;
    let result = op();
    track.last += 1;
    // SAFETY: the queue and the track's fence are live, and the call takes a value.
    unsafe { queue.Signal(&track.fence, track.last)? };
    queue_ops::count(Op::Execute, site, asked, locked, Instant::now());
    Ok(result)
}

/// Runs `op`, which queues a signal of `fence` to `value` on `queue`.
#[track_caller]
pub(crate) fn signal(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    op: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let (site, asked) = (std::panic::Location::caller(), queue_ops::clock());
    let mut guard = state();
    let locked = Instant::now();
    let state = guard.get_or_insert_default();
    state.after_binds(queue)?;
    op()?;
    queue_ops::count(Op::Signal, site, asked, locked, Instant::now());
    state.note(fence);
    state.graph.signal(key(queue), key(fence), value);
    state.graph.passed(key(fence), completed(fence));
    Ok(())
}

/// Queues a signal of `fence` to `value` on `queue`.
#[track_caller]
pub(crate) fn queue_signal(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> Result<()> {
    // SAFETY: the queue and fence are live, and the call takes a value.
    signal(queue, fence, value, || unsafe { queue.Signal(fence, value) })
}

/// Runs `op`, which queues a wait for `fence` to reach `value` on `queue`.
#[track_caller]
pub(crate) fn wait(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    op: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let (site, asked) = (std::panic::Location::caller(), queue_ops::clock());
    let mut guard = state();
    let locked = Instant::now();
    let state = guard.get_or_insert_default();
    let before = state.after_binds(queue)?.last;
    op()?;
    queue_ops::count(Op::Wait, site, asked, locked, Instant::now());
    if completed(fence) < value {
        state.note(fence);
        state.graph.wait(key(queue), key(fence), value, before);
    }
    Ok(())
}

/// Queues a wait for `fence` to reach `value` on `queue`.
#[track_caller]
pub(crate) fn queue_wait(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> Result<()> {
    // SAFETY: the queue and fence are live, and the call takes a value.
    wait(queue, fence, value, || unsafe { queue.Wait(fence, value) })
}

/// Runs `op`, which signals a fence from the CPU, once no binding is running.
#[track_caller]
pub(crate) fn cpu_signal(op: impl FnOnce() -> Result<()>) -> Result<()> {
    let (site, asked) = (std::panic::Location::caller(), queue_ops::clock());
    loop {
        let running: Vec<(ID3D12Fence, u64, &'static std::panic::Location<'static>)> = {
            let state = state();
            let running: Vec<_> = state
                .iter()
                .flat_map(|state| state.binders.values())
                .filter(|binder| completed(&binder.fence) < binder.value)
                .map(|binder| (binder.fence.clone(), binder.value, binder.site))
                .collect();
            if running.is_empty() {
                let locked = Instant::now();
                let result = op();
                queue_ops::count(Op::CpuSignal, site, asked, locked, Instant::now());
                return result;
            }
            running
        };
        for (fence, value, bound_at) in running {
            let held = queue_ops::clock();
            crate::diagnostics::WorkerFenceWait::new().wait("tile binding", &fence, value)?;
            let now = Instant::now();
            // The wait is charged to the line that queued the binding.
            queue_ops::count(Op::SignalHeld, bound_at, held, held.unwrap_or(now), now);
        }
    }
}

/// Runs `op`, which queues tile bindings on the queue it is given, once the
/// work queued so far on `device` has run, as far as it can without later
/// submissions. Returns the fence value the bindings reach.
#[track_caller]
pub(crate) fn bind(
    device: &ID3D12Device,
    op: impl FnOnce(&ID3D12CommandQueue) -> Result<()>,
) -> Result<(ID3D12Fence, u64)> {
    Ok(ordered_bind(device, None, op)?.expect("a binding after no queue in particular"))
}

/// As `bind`, and after all of `queue`'s work so far. `None`, without
/// running `op`, while that queue is held at a gate.
#[track_caller]
pub(crate) fn bind_after(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    op: impl FnOnce(&ID3D12CommandQueue) -> Result<()>,
) -> Result<Option<(ID3D12Fence, u64)>> {
    ordered_bind(device, Some(queue), op)
}

#[track_caller]
fn ordered_bind(
    device: &ID3D12Device,
    after: Option<&ID3D12CommandQueue>,
    op: impl FnOnce(&ID3D12CommandQueue) -> Result<()>,
) -> Result<Option<(ID3D12Fence, u64)>> {
    let (site, asked) = (std::panic::Location::caller(), queue_ops::clock());
    let mut guard = state();
    let locked = Instant::now();
    let state = guard.get_or_insert_default();
    state.settle();
    if after.is_some_and(|queue| state.graph.gate(key(queue)).is_some()) {
        return Ok(None);
    }
    let at = key(device);
    if let std::collections::hash_map::Entry::Vacant(entry) = state.binders.entry(at) {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        // SAFETY: the device is live, and the description is a local.
        let queue = unsafe { device.CreateCommandQueue(&desc)? };
        // SAFETY: the device is live, and the call takes values only.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        entry.insert(Binder { queue, fence, value: 0, site });
    }
    let binder = &state.binders[&at];
    let mut waits = Vec::new();
    for (&queue, track) in state.tracks.iter().filter(|(_, track)| track.device == at) {
        let target = state.graph.gate(queue).map_or(track.last, |gate| gate.before);
        if completed(&track.fence) < target {
            // SAFETY: the binder's queue and the track's fence are live, and the wait takes a value.
            unsafe { binder.queue.Wait(&track.fence, target)? };
            waits.push((queue, track.fence.clone(), target));
        }
    }
    let bound = op(&binder.queue);
    let binder = state.binders.get_mut(&at).expect("made above");
    binder.value += 1;
    binder.site = site;
    queue_ops::count(Op::Bind, site, asked, locked, Instant::now());
    let (fence, value) = (binder.fence.clone(), binder.value);
    // SAFETY: the binder's queue and fence are live, and the call takes a value.
    unsafe { binder.queue.Signal(&fence, value)? };
    state.note(&fence);
    state.graph.signal(BINDS, key(&fence), value);
    state.prune();
    {
        let mut outstanding = OUTSTANDING.lock().unwrap_or_else(|e| e.into_inner());
        let done = completed(&fence);
        outstanding.retain(|binding| key(&binding.fence) != key(&fence) || binding.value > done);
        if outstanding.len() >= OUTSTANDING_KEPT {
            outstanding.pop_front();
        }
        outstanding.push_back(Outstanding { value, fence: fence.clone(), queued: clock(), waits });
    }
    bound?;
    Ok(Some((fence, value)))
}

/// How many bindings `device` has queued.
#[cfg(test)]
pub(crate) fn bindings(device: &ID3D12Device) -> u64 {
    state().as_ref().and_then(|state| state.binders.get(&key(device))).map_or(0, |binder| binder.value)
}

/// Waits on the CPU for `fence` to reach `value`.
pub(crate) fn finish(fence: &ID3D12Fence, value: u64) -> Result<()> {
    crate::diagnostics::WorkerFenceWait::new().wait("tile binding", fence, value)
}

#[cfg(test)]
#[path = "../tests/device/gpu_order.rs"]
mod tests;
