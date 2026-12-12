//! Publish the textures a batch's heap write bitmaps name.
//!
//! A draw whose program stores images through views it picks from the heap
//! records the guest slots it stored through in its list's bitmap
//! (`commands::heap_writes`). Submission copies each bitmap into a readback
//! buffer after the batch, and keeps the writable views of those heaps as
//! they were. Once the batch is done the queue's publication worker reads the
//! bits, copies just the textures at those slots on a copy queue of its own,
//! and publishes them. The queue waits for that publication before its next
//! work, as for the textures it read back itself.
use super::Texture;
use super::writeback::{Readback, Spares, readback_buffer, recording, reopen};
use crate::commands::heap_writes::{Heap, Use};
use core::ops::Range;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

const BYTES: u64 = tuxbox_dxbc::heap_writes::BYTES;
/// Each list's bitmap: the write half, then the read half.
const TOTAL: u64 = tuxbox_dxbc::heap_writes::TOTAL;

/// A recording that copies bitmaps and the buffer it copies them into.
pub(super) struct Parts {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    buffer: ID3D12Resource,
    bitmaps: u64,
}

/// Parts whose copies have completed, for the queue's next batch.
pub(super) type Pool = Arc<Mutex<Vec<Parts>>>;

/// Recorded at submission, published by the worker.
pub(super) struct Deferred {
    pub(super) list: ID3D12CommandList,
    parts: Parts,
    pool: Pool,
    /// The bitmaps, kept alive until their copies complete. A reused
    /// readback buffer can hold more, from an earlier batch, after these.
    bitmaps: Vec<ID3D12Resource>,
    /// The heaps the bitmaps' slots are in.
    heaps: Vec<Heap>,
    /// The writable views of those heaps at submission, by handle.
    candidates: Vec<(usize, Arc<Texture>)>,
    /// The heaps reading draws indexed, whose read halves name views to stamp
    /// as read (`read_residency`), and where to find a slot's texture.
    read_heaps: Vec<Heap>,
    views: Arc<super::descriptors::DescriptorMap<super::descriptors::PlacedView>>,
}

impl Deferred {
    /// Copy each list's bitmap into one readback buffer, to run after the batch.
    pub(super) fn record(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        uses: &[Use],
        candidates: Vec<(usize, Arc<Texture>)>,
        views: Arc<super::descriptors::DescriptorMap<super::descriptors::PlacedView>>,
        pool: &Pool,
    ) -> Result<Self> {
        let count = uses.len() as u64;
        // Each list's buffer in the readback buffer: the bitmap, then the
        // loop report while it is on.
        let width = crate::commands::heap_writes::width();
        let reused = {
            let mut spares = super::lock(pool);
            let at = spares.iter().position(|parts| parts.bitmaps >= count);
            at.map(|at| spares.swap_remove(at))
        };
        let parts = match reused.and_then(|parts| {
            let (allocator, list) = reopen((parts.allocator, parts.list))?;
            Some(Parts { allocator, list, ..parts })
        }) {
            Some(parts) => parts,
            None => {
                let (allocator, list) = recording(device, kind)?;
                Parts { allocator, list, buffer: readback_buffer(device, count * width)?, bitmaps: count }
            }
        };
        let mut heaps: Vec<Heap> = Vec::new();
        let mut read_heaps: Vec<Heap> = Vec::new();
        for (index, used) in uses.iter().enumerate() {
            // SAFETY: both buffers are live; the bitmap decayed to COMMON at the
            // end of the batch and promotes to a copy source.
            unsafe { parts.list.CopyBufferRegion(&parts.buffer, index as u64 * width, &used.bitmap, 0, width) };
            heaps.extend(used.heaps.iter().cloned());
            // A program that stores through the bitmap notes its reads too.
            read_heaps.extend(used.heaps.iter().chain(&used.read_heaps).cloned());
        }
        // SAFETY: the list was recorded above and is closed once.
        unsafe { parts.list.Close()? };
        Ok(Self {
            list: parts.list.cast()?,
            parts,
            pool: pool.clone(),
            bitmaps: uses.iter().map(|used| used.bitmap.clone()).collect(),
            heaps,
            candidates,
            read_heaps,
            views,
        })
    }

    /// Read the bitmaps and publish the textures they name. The batch and the
    /// bitmap copies have completed.
    pub(super) fn publish(
        self,
        device: &ID3D12Device,
        copier: &mut Option<Copier>,
        spares: &Arc<Spares>,
    ) -> Result<()> {
        let Self { parts, pool, heaps, candidates, read_heaps, views, bitmaps, .. } = self;
        let width = (crate::commands::heap_writes::width() / 4) as usize;
        let words = bitmaps.len() * width;
        let mut mapped = core::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: words * 4 };
        // SAFETY: the readback buffer is live, and `range` and `mapped` are locals.
        unsafe { parts.buffer.Map(0, Some(&range), Some(&mut mapped))? };
        // SAFETY: the copies into this readback buffer completed; it is only read.
        let data = unsafe { core::slice::from_raw_parts(mapped.cast::<u32>(), words) };
        let (mut unknown, mut slots) = (false, Vec::new());
        let (mut read_past, mut read_slots) = (false, Vec::new());
        for buffer in copied(data, bitmaps.len(), width) {
            let (bitmap, report) = buffer.split_at((TOTAL / 4) as usize);
            if !report.is_empty() {
                crate::device::loop_report::note(report);
            }
            let (stores, reads) = bitmap.split_at((BYTES / 4) as usize);
            let (any, named) = tuxbox_dxbc::heap_writes::decode(stores);
            unknown |= any;
            slots.extend(named);
            if super::read_residency::enabled() {
                let (any, named) = tuxbox_dxbc::heap_writes::decode(reads);
                read_past |= any;
                read_slots.extend(named);
            }
        }
        // SAFETY: the buffer was mapped above, and `data` is not used after.
        unsafe { parts.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        super::lock(&pool).push(parts);
        stamp_reads(read_past, &read_slots, &read_heaps, &views);
        let places: Vec<(Range<usize>, usize)> = heaps.iter().map(|heap| (heap.range.clone(), heap.stride)).collect();
        let written: Vec<Arc<Texture>> =
            named(unknown, &slots, &places, |heap, slot| heaps[heap].position(slot), &candidates)
                .into_iter()
                .cloned()
                .collect();
        if written.is_empty() {
            return Ok(());
        }
        let copier = match copier {
            Some(copier) => copier,
            None => copier.insert(Copier::new(device)?),
        };
        super::lazy::count(&written);
        // Textures nothing but the CPU could read wait for an access.
        let written: Vec<Arc<Texture>> = if super::lazy::mode() == super::lazy::Mode::On {
            written
                .into_iter()
                .filter(|texture| !(super::lazy::reason(texture).is_none() && super::lazy::defer(texture, device)))
                .collect()
        } else {
            written
        };
        if written.is_empty() {
            return Ok(());
        }
        let readback = Readback::record(device, D3D12_COMMAND_LIST_TYPE_COPY, &written, spares)?;
        let result = copier.run("deferred texture readback", &readback.list).and_then(|()| readback.complete());
        readback.recycle();
        result
    }
}

/// The buffers this batch copied into `data`, `width` words each: the first
/// `count`. What follows them in a reused readback buffer is an earlier
/// batch's, and decoding it again would publish and count its slots twice.
pub(super) fn copied(data: &[u32], count: usize, width: usize) -> impl Iterator<Item = &[u32]> {
    data.chunks_exact(width).take(count)
}

/// Whether `bitmaps` must be read back for more than the textures they name:
/// to note reads (`read_residency`) or loop rounds (`device::loop_report`).
pub(super) fn read_back(bitmaps: &[Use]) -> bool {
    (super::read_residency::enabled() && bitmaps.iter().any(|used| !used.read_heaps.is_empty()))
        || (crate::device::loop_report::enabled() && !bitmaps.is_empty())
}

/// Stamp the textures at the host indices read halves name as read now.
fn stamp_reads(
    past: bool,
    slots: &[u32],
    heaps: &[Heap],
    views: &super::descriptors::DescriptorMap<super::descriptors::PlacedView>,
) {
    if past {
        super::read_residency::note_past_heaps();
    }
    if slots.is_empty() || heaps.is_empty() {
        return;
    }
    let places: Vec<(Range<usize>, usize)> = heaps.iter().map(|heap| (heap.range.clone(), heap.stride)).collect();
    // A read names the host index the view sat at, which is already its
    // position in the heap: no index map lies between.
    for handle in handles(slots, &places, |_, index| Some(index)) {
        if let Some(texture) = views.lookup(handle).and_then(|view| view.texture()) {
            super::read_residency::note_read(&texture);
        }
    }
}

/// The worker's own copy queue, for textures a bitmap named after the batch.
pub(super) struct Copier {
    trace: crate::diagnostics::copy_trace::QueueTrace,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
}

impl Copier {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() };
        // SAFETY: plain object creation on a live device.
        let queue = unsafe { device.CreateCommandQueue(&desc)? };
        // SAFETY: `device` is live, and the call takes values only.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Self { queue, fence, value: 0, trace: Default::default() })
    }

    /// Run `list` and wait for it.
    pub(super) fn run(&mut self, kind: &'static str, list: &ID3D12CommandList) -> Result<()> {
        self.value = self.value.checked_add(1).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the queue and fence are this copier's own and live; the list was recorded and closed for a
        // copy queue.
        unsafe {
            self.trace.list(&self.queue, kind, list, self.value);
            crate::device::gpu_order::queue_signal(&self.queue, &self.fence, self.value)?;
            // A null event blocks until the fence reaches the value.
            self.fence.SetEventOnCompletion(self.value, HANDLE::default())?;
            if self.fence.GetCompletedValue() == u64::MAX {
                return Err(E_FAIL.into());
            }
        }
        Ok(())
    }
}

/// The candidates at the slots the bitmaps name: every candidate when one
/// store's slot was unknown. `position(heap, slot)` is where guest slot `slot`
/// sits in `heaps[heap]`. `candidates` is sorted by handle.
pub(super) fn named<'a, T>(
    unknown: bool,
    slots: &[u32],
    heaps: &[(Range<usize>, usize)],
    position: impl Fn(usize, u32) -> Option<u32>,
    candidates: &'a [(usize, T)],
) -> Vec<&'a T> {
    if unknown {
        return candidates.iter().map(|(_, texture)| texture).collect();
    }
    handles(slots, heaps, position)
        .iter()
        .filter_map(|handle| candidates.binary_search_by_key(handle, |(at, _)| *at).ok())
        .map(|index| &candidates[index].1)
        .collect()
}

/// The bits of a batch's bitmaps that would say the view at `handle` was
/// stored through: for each list (by index) whose heaps hold the view, the
/// bit of the guest slot `guest` gives its position, `slot + 1`, or the
/// unknown bit 0 for a slot the bitmap does not name one by one. `None` when
/// a position holds no guest slot or the handle is not on a view, so no bit
/// could say.
pub(super) fn bits_naming(
    handle: usize,
    lists: &[&[(Range<usize>, usize)]],
    guest: impl Fn(usize, usize, u32) -> Option<u32>,
) -> Option<Vec<(usize, u32)>> {
    let mut bits = Vec::new();
    for (list, heaps) in lists.iter().enumerate() {
        for (heap, (range, stride)) in heaps.iter().enumerate() {
            if !range.contains(&handle) {
                continue;
            }
            let offset = handle - range.start;
            if *stride == 0 || !offset.is_multiple_of(*stride) {
                return None;
            }
            let slot = guest(list, heap, u32::try_from(offset / stride).ok()?)?;
            bits.push((list, if slot < tuxbox_dxbc::heap_writes::SLOTS { slot + 1 } else { 0 }));
        }
    }
    Some(bits)
}

/// One list's bitmap bit that, set, says the batch may have written a texture.
#[derive(Clone)]
pub(crate) struct Gate {
    pub(crate) bitmap: ID3D12Resource,
    pub(crate) bit: u32,
}

/// What gates the scatters of the writers a batch only may write: the
/// handles of each candidate's writable views, by native address, and the
/// lists' bitmaps and heaps. A writer's bits are found when its scatter first
/// asks (`of`), on the submitting thread's recording: a batch has ~700
/// candidates and few gated scatters, and finding every candidate's bits took
/// 0.68 ms a batch (run 518).
#[derive(Default)]
pub(crate) struct Gates {
    bitmaps: Vec<ID3D12Resource>,
    heaps: Vec<Vec<Heap>>,
    ranges: Vec<Vec<(Range<usize>, usize)>>,
    handles: HashMap<usize, Vec<usize>>,
    found: Mutex<HashMap<usize, Option<Vec<Gate>>>>,
}

impl Gates {
    pub(super) fn new(uses: &[Use], candidates: &[(usize, Arc<Texture>)]) -> Self {
        let mut handles: HashMap<usize, Vec<usize>> = HashMap::new();
        for (handle, texture) in candidates {
            handles.entry(texture.native.as_raw().addr()).or_default().push(*handle);
        }
        Self {
            bitmaps: uses.iter().map(|used| used.bitmap.clone()).collect(),
            heaps: uses.iter().map(|used| used.heaps.clone()).collect(),
            ranges: uses
                .iter()
                .map(|used| used.heaps.iter().map(|heap| (heap.range.clone(), heap.stride)).collect())
                .collect(),
            handles,
            found: Mutex::new(HashMap::new()),
        }
    }

    /// The bits whose being set (or the unknown bit's) says the batch wrote
    /// the image at native address `image`. `None` for an image the bitmaps
    /// cannot name: it is scattered as before.
    pub(super) fn of(&self, image: usize) -> Option<Vec<Gate>> {
        let handles = self.handles.get(&image)?;
        let mut found = self.found.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        found
            .entry(image)
            .or_insert_with(|| {
                let lists: Vec<&[(Range<usize>, usize)]> = self.ranges.iter().map(Vec::as_slice).collect();
                let guest = |list: usize, heap: usize, position: u32| self.heaps[list][heap].guest_slot(position);
                let bits = gate_bits(handles, &lists, guest)?;
                Some(bits.into_iter().map(|(list, bit)| Gate { bitmap: self.bitmaps[list].clone(), bit }).collect())
            })
            .clone()
    }
}

/// The bits naming every one of an image's view `handles` (`bits_naming`).
/// `None` when one of them cannot be named, or none is in a list's heaps.
pub(super) fn gate_bits(
    handles: &[usize],
    lists: &[&[(Range<usize>, usize)]],
    guest: impl Fn(usize, usize, u32) -> Option<u32>,
) -> Option<Vec<(usize, u32)>> {
    let mut bits = Vec::new();
    for &handle in handles {
        bits.extend(bits_naming(handle, lists, &guest)?);
    }
    (!bits.is_empty()).then_some(bits)
}

/// The heap handles `slots` sit at, each placed by `position` (a guest slot
/// through the index map, or a host index as it is), sorted and without repeats.
pub(super) fn handles(
    slots: &[u32],
    heaps: &[(Range<usize>, usize)],
    position: impl Fn(usize, u32) -> Option<u32>,
) -> Vec<usize> {
    let mut handles: Vec<usize> = heaps
        .iter()
        .enumerate()
        .flat_map(|(heap, (range, stride))| {
            let position = &position;
            slots.iter().filter_map(move |&slot| {
                let handle = (position(heap, slot)? as usize).checked_mul(*stride)?.checked_add(range.start)?;
                (handle < range.end).then_some(handle)
            })
        })
        .collect();
    handles.sort_unstable();
    handles.dedup();
    handles
}

#[cfg(test)]
#[path = "../../tests/device/placement/heap_writes.rs"]
mod tests;
