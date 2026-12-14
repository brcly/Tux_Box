//! Per-pipeline GPU time (`TUXBOX_GPU_TIMING=1`; off and free by default).
//!
//! Each draw, dispatch, mesh dispatch, `ExecuteIndirect`, and `DispatchRays`
//! on a direct or compute list is bracketed by two timestamp queries from a heap
//! private to that recording. `Close` resolves them into a readback buffer. A
//! submission hands its batches with the queue's fence to `submit`; once the
//! GPU passes that fence, the batches are read and added to a per-pipeline
//! table. Every 10 s the top 20 pipelines by GPU time are logged:
//!   `gpu pso <label> calls=<n> total_us=<t> mean_us=<m>`
//! followed, for a pipeline whose dispatches had a known size, by
//!   ` groups_mean=<g> groups_max=<g> sized=<n>`
//! (thread groups per dispatch over the `sized` calls whose grid was known).
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use windows::Win32::Foundation::E_POINTER;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Result;

/// Timed calls per recording; later calls in the same recording run untimed.
const PAIRS: u32 = 4096;
const REPORT_SECONDS: u64 = 10;
const TOP: usize = 20;

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TUXBOX_GPU_TIMING").as_deref() == Ok("1"))
}

/// `TUXBOX_GPU_MARKERS=1`: name each draw and dispatch for a GPU profiler.
/// The same calls are bracketed by a debug event with the pipeline's label,
/// which vkd3d-proton passes on as a Vulkan debug label where the device has
/// `VK_EXT_debug_utils` (`VKD3D_CONFIG=debug_utils` or `fault`). Nsight
/// Graphics' GPU Trace then splits its counters by label. Off by default.
pub(crate) fn markers() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TUXBOX_GPU_MARKERS").as_deref() == Ok("1"))
}

/// The debug event payload for `label`: PIX's ANSI form, metadata 1.
pub(crate) fn marker_text(label: Option<&Arc<str>>, pipeline: usize) -> Vec<u8> {
    match label {
        Some(label) => label.as_bytes().to_vec(),
        None => format!("pipeline {pipeline:#x}").into_bytes(),
    }
}

/// Open a debug event named `label` on `host` (`markers`).
pub(crate) fn marker_begin(host: &ID3D12GraphicsCommandList, label: Option<&Arc<str>>, pipeline: usize) {
    let text = marker_text(label, pipeline);
    let size = u32::try_from(text.len()).unwrap_or(u32::MAX);
    // SAFETY: the list is open and D3D12 copies the payload during the call.
    unsafe { host.BeginEvent(1, Some(text.as_ptr().cast()), size) };
}

/// Close the debug event `marker_begin` opened on `host`.
pub(crate) fn marker_end(host: &ID3D12GraphicsCommandList) {
    // SAFETY: the list is open and has an event open from `marker_begin`.
    unsafe { host.EndEvent() };
}

/// One pipeline's calls in a window.
#[derive(Default, Debug)]
pub(crate) struct Entry {
    calls: u64,
    ticks: u64,
    /// Calls whose thread-group count was known, and their groups.
    sized: u64,
    groups: u64,
    groups_max: u64,
}

#[derive(Default)]
pub(crate) struct Totals {
    /// Keyed by the queue type a list ran on and the pipeline label.
    by_label: HashMap<(&'static str, Arc<str>), Entry>,
    window_ticks: u64,
    window_start: Option<Instant>,
    frequency: u64,
}

fn totals() -> &'static Mutex<Totals> {
    static TOTALS: OnceLock<Mutex<Totals>> = OnceLock::new();
    TOTALS.get_or_init(Default::default)
}

/// First use of a timestamp heap can initialize every query on the queue.
/// Keep a bounded working set on the owning device, shared by its lists.
#[derive(Clone, Default)]
pub(crate) struct TimerPool(Arc<Mutex<Vec<Storage>>>);

#[derive(Clone)]
struct Storage {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
}

/// Both the reusable recording and each of its submitted batches hold this
/// lease. A reset can release the recording before the GPU has finished.
struct Lease {
    storage: Storage,
    pool: TimerPool,
    uncollected: AtomicUsize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        // A discarded batch (e.g. device removal) cannot prove completion.
        if *self.uncollected.get_mut() != 0 {
            return;
        }
        let mut idle = self.pool.0.lock().unwrap_or_else(|e| e.into_inner());
        // At most 16 MiB of idle readback buffers, plus the query heaps.
        if idle.len() < 256 && idle.try_reserve(1).is_ok() {
            idle.push(self.storage.clone());
        }
    }
}

impl TimerPool {
    pub(crate) fn acquire(&self, list: &ID3D12GraphicsCommandList, queue: &'static str) -> Result<ListTimer> {
        let idle = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let storage = match idle {
            Some(storage) => storage,
            None => Storage::new(list)?,
        };
        Ok(ListTimer {
            lease: Arc::new(Lease { storage, pool: self.clone(), uncollected: AtomicUsize::new(0) }),
            labels: Vec::new(),
            groups: Vec::new(),
            queue,
        })
    }
}

/// One recording's timing state.
pub(crate) struct ListTimer {
    lease: Arc<Lease>,
    labels: Vec<Arc<str>>,
    /// Thread groups of each timed call, zero when not known.
    groups: Vec<u64>,
    queue: &'static str,
}

impl Storage {
    fn new(list: &ID3D12GraphicsCommandList) -> Result<Self> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: `list` is a live command list whose owning device stays alive.
        unsafe { list.GetDevice(&mut device)? };
        let device = device.ok_or(E_POINTER)?;
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: the device is live and the description is a valid timestamp heap.
        unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 },
                &mut heap,
            )?
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(PAIRS) * 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: the device is live and the descriptions are a valid readback buffer.
        unsafe {
            device.CreateCommittedResource(
                &properties,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )?
        };
        let readback = readback.ok_or(E_POINTER)?;
        crate::device::charges::committed(
            &device,
            &readback,
            &properties,
            crate::device::charges::Category::Diagnostics,
        );
        Ok(Self { heap: heap.ok_or(E_POINTER)?, readback })
    }
}

impl ListTimer {
    /// Open a timed call of `groups` thread groups (zero when not known);
    /// returns its pair index, or `None` once the heap is full.
    pub(crate) fn begin(
        &mut self,
        host: &ID3D12GraphicsCommandList,
        label: Option<&Arc<str>>,
        pipeline: usize,
        groups: u64,
    ) -> Option<u32> {
        let index = u32::try_from(self.labels.len()).ok().filter(|&i| i < PAIRS)?;
        self.labels.try_reserve(1).ok()?;
        self.groups.try_reserve(1).ok()?;
        let name = label.cloned().unwrap_or_else(|| Arc::from(format!("pipeline {pipeline:#x}")));
        self.labels.push(name);
        self.groups.push(groups);
        // SAFETY: `host` is open and `index * 2` is inside the heap (`index < PAIRS`).
        unsafe { host.EndQuery(&self.lease.storage.heap, D3D12_QUERY_TYPE_TIMESTAMP, index * 2) };
        Some(index)
    }

    pub(crate) fn end(&self, host: &ID3D12GraphicsCommandList, index: u32) {
        // SAFETY: `host` is open and `index` came from `begin`, so the query is inside the heap.
        unsafe { host.EndQuery(&self.lease.storage.heap, D3D12_QUERY_TYPE_TIMESTAMP, index * 2 + 1) };
    }

    /// At `Close`: copy every recorded timestamp into the readback buffer.
    pub(crate) fn resolve(&self, host: &ID3D12GraphicsCommandList) {
        if !self.labels.is_empty() {
            let count = u32::try_from(self.labels.len()).unwrap_or(PAIRS).min(PAIRS) * 2;
            let storage = &self.lease.storage;
            // SAFETY: `host` is open, the queries were ended on it and the readback holds `PAIRS` pairs.
            unsafe { host.ResolveQueryData(&storage.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count, &storage.readback, 0) };
        }
    }

    /// What one submission of this recording reports once the GPU is done.
    pub(crate) fn batch(&self, frequency: u64) -> Option<Batch> {
        if self.labels.is_empty() {
            return None;
        }
        // Even with no frequency, retain the storage through the fence.
        self.lease.uncollected.fetch_add(1, Ordering::Relaxed);
        Some(Batch {
            lease: self.lease.clone(),
            labels: self.labels.clone(),
            groups: self.groups.clone(),
            queue: self.queue,
            frequency,
        })
    }
}

/// Read once the submission's fence has completed on the GPU.
pub(crate) struct Batch {
    lease: Arc<Lease>,
    labels: Vec<Arc<str>>,
    groups: Vec<u64>,
    queue: &'static str,
    frequency: u64,
}

impl Batch {
    fn collect(self) {
        self.lease.uncollected.fetch_sub(1, Ordering::Relaxed);
        if self.frequency == 0 {
            return;
        }
        let readback = &self.lease.storage.readback;
        let bytes = self.labels.len() * 16;
        let range = D3D12_RANGE { Begin: 0, End: bytes };
        let mut data = core::ptr::null_mut();
        // SAFETY: the submission's fence completed, so the GPU is done with the readback buffer.
        if unsafe { readback.Map(0, Some(&range), Some(&mut data)) }.is_err() || data.is_null() {
            return;
        }
        // SAFETY: `readback` holds `PAIRS * 16` bytes and `labels.len() <= PAIRS`.
        let stamps = unsafe { core::slice::from_raw_parts(data.cast::<u64>(), self.labels.len() * 2) };
        let mut totals = totals().lock().unwrap_or_else(|e| e.into_inner());
        accumulate(&mut totals, self.queue, &self.labels, &self.groups, stamps, self.frequency);
        // SAFETY: the buffer was mapped above and nothing written is kept.
        unsafe { readback.Unmap(0, Some(&D3D12_RANGE::default())) };
        report(&mut totals, Instant::now());
    }
}

struct PendingSubmission {
    fence: ID3D12Fence,
    value: u64,
    batches: Vec<Batch>,
}

// SAFETY: D3D12 fences and readback resources are free-threaded.
unsafe impl Send for PendingSubmission {}

fn pending() -> &'static Mutex<VecDeque<PendingSubmission>> {
    static PENDING: OnceLock<Mutex<VecDeque<PendingSubmission>>> = OnceLock::new();
    PENDING.get_or_init(Default::default)
}

/// Queue timing batches behind `(fence, value)` and process any prior
/// submissions whose GPU fence has completed.
pub(crate) fn submit(fence: ID3D12Fence, value: u64, batches: Vec<Batch>) {
    if !batches.is_empty() {
        let mut queue = pending().lock().unwrap_or_else(|e| e.into_inner());
        queue.push_back(PendingSubmission { fence, value, batches });
    }
    reap();
}

/// Collect timing batches for all GPU submissions whose fences have completed.
pub(crate) fn reap() {
    let mut ready = Vec::new();
    {
        let mut queue = pending().lock().unwrap_or_else(|e| e.into_inner());
        if queue.is_empty() {
            return;
        }
        let mut remaining = VecDeque::with_capacity(queue.len());
        while let Some(entry) = queue.pop_front() {
            // SAFETY: `entry.fence` stays alive until popped and dropped.
            let done = unsafe { entry.fence.GetCompletedValue() };
            if done == u64::MAX {
                // Device was removed; discard unread timestamps.
                continue;
            }
            if done >= entry.value {
                ready.extend(entry.batches);
            } else {
                remaining.push_back(entry);
            }
        }
        *queue = remaining;
    }
    for batch in ready {
        batch.collect();
    }
}

fn accumulate(
    totals: &mut Totals,
    queue: &'static str,
    labels: &[Arc<str>],
    groups: &[u64],
    stamps: &[u64],
    frequency: u64,
) {
    totals.frequency = frequency;
    for ((label, &groups), pair) in labels.iter().zip(groups).zip(stamps.chunks_exact(2)) {
        let ticks = pair[1].saturating_sub(pair[0]);
        let entry = totals.by_label.entry((queue, label.clone())).or_default();
        entry.calls += 1;
        entry.ticks += ticks;
        if groups != 0 {
            entry.sized += 1;
            entry.groups += groups;
            entry.groups_max = entry.groups_max.max(groups);
        }
        totals.window_ticks += ticks;
    }
}

fn format_window(totals: &Totals, seconds: f64) -> Vec<String> {
    let us = |ticks: u64| ticks.saturating_mul(1_000_000) / totals.frequency;
    let mut lines = Vec::with_capacity(1 + totals.by_label.len().min(TOP));
    lines.push(format!(
        "gpu timing window={seconds:.1}s timed_us={} timed_us_per_s={:.0} pipelines={}",
        us(totals.window_ticks),
        us(totals.window_ticks) as f64 / seconds,
        totals.by_label.len()
    ));
    let mut ranked: Vec<_> = totals.by_label.iter().collect();
    ranked.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.1.ticks));
    for ((queue, label), entry) in ranked.into_iter().take(TOP) {
        let mut line = format!(
            "gpu pso {label} queue={queue} calls={} total_us={} mean_us={}",
            entry.calls,
            us(entry.ticks),
            us(entry.ticks) / entry.calls.max(1)
        );
        if let Some(mean) = entry.groups.checked_div(entry.sized) {
            line += &format!(" groups_mean={mean} groups_max={} sized={}", entry.groups_max, entry.sized);
        }
        lines.push(line);
    }
    lines
}

fn report(totals: &mut Totals, now: Instant) {
    let start = *totals.window_start.get_or_insert(now);
    if now.duration_since(start).as_secs() < REPORT_SECONDS || totals.frequency == 0 {
        return;
    }
    let seconds = now.duration_since(start).as_secs_f64();
    for line in format_window(totals, seconds) {
        crate::diagnostics::log(&line);
    }
    totals.by_label.clear();
    totals.window_ticks = 0;
    totals.window_start = Some(now);
}

#[cfg(test)]
#[path = "tests/gpu_timing.rs"]
mod tests;
