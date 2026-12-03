//! Fence a private copy queue against the guest queues that read these textures.
use super::budget::Meter;
use super::residency::Held;
use super::{Digest, Texture, committed_in, lock};
use crate::submit_profile::{Step, Tally};
use core::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{collections::VecDeque, sync::Arc};
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, HANDLE};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC};
use windows::core::{HRESULT, Interface, Result};

pub(super) struct Change {
    pub(super) texture: Arc<Texture>,
    pub(super) level: usize,
    pub(super) bytes: Vec<u8>,
    /// The digest of `bytes`, recorded once their upload is queued.
    pub(super) digest: Digest,
}

// These COM objects must survive the asynchronous copy, even if the guest
// drops all associated resource and queue references immediately after Submit.
// Once the copy completes, the buffer and command list are reused.
pub(super) struct Upload {
    buffer: ID3D12Resource,
    capacity: u64,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    executable: ID3D12CommandList,
    /// The images and memory the queued copy writes.
    textures: Vec<Held>,
    /// Bytes of the buffer the queued copy reads, until it completes.
    staging: u64,
}

/// Staging bytes of uploads the transfer queue has not released.
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

pub(super) fn staging_in_flight() -> u64 {
    IN_FLIGHT.load(Ordering::Relaxed)
}

impl Upload {
    /// Let go of what a finished or abandoned copy held.
    fn release(&mut self) {
        self.textures.clear();
        IN_FLIGHT.fetch_sub(std::mem::take(&mut self.staging), Ordering::Relaxed);
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        self.release();
    }
}

/// What work queued on the transfer queue holds until its fence value.
#[allow(dead_code)] // Held only to be dropped.
pub(super) enum Pending {
    Upload(Upload),
    /// Reserved images whose tiles are being mapped.
    Mapping(Vec<Held>),
}

/// Completed uploads kept for reuse, by their buffers' total size. The
/// first flush can queue gigabytes; only this much stays allocated after it.
const IDLE_BYTES: u64 = 256 << 20;

/// Buffer sizes are rounded up so that later batches of similar size fit.
fn upload_capacity(size: u64) -> Option<u64> {
    if size <= 32 << 20 { Some(size.next_power_of_two().max(1 << 20)) } else { size.checked_next_multiple_of(16 << 20) }
}

/// The most bytes, and buffers, kept from uploaded changes for later ones.
const SPARE_BYTES: usize = 64 << 20;
const SPARE_BUFFERS: usize = 64;

/// Buffers that held a change's bytes, oldest first, for the next change.
#[derive(Default)]
pub(super) struct ByteSpares(Vec<Vec<u8>>);

impl ByteSpares {
    /// An empty buffer that holds `bytes` without growing: the smallest spare
    /// that is not much larger, or a new one.
    pub(super) fn take(&mut self, bytes: usize) -> Result<Vec<u8>> {
        let most = bytes.saturating_mul(2).max(bytes.saturating_add(64 << 10));
        let fits = (0..self.0.len())
            .filter(|&i| (bytes..=most).contains(&self.0[i].capacity()))
            .min_by_key(|&i| self.0[i].capacity());
        if let Some(index) = fits {
            return Ok(self.0.remove(index));
        }
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(bytes).map_err(|_| E_OUTOFMEMORY)?;
        Ok(buffer)
    }

    pub(super) fn put(&mut self, mut buffer: Vec<u8>) {
        buffer.clear();
        if buffer.capacity() > SPARE_BYTES || self.0.try_reserve(1).is_err() {
            return;
        }
        self.0.push(buffer);
        while self.kept() > SPARE_BYTES || self.count() > SPARE_BUFFERS {
            self.0.remove(0);
        }
    }

    fn kept(&self) -> usize {
        self.0.iter().map(Vec::capacity).sum()
    }

    fn count(&self) -> usize {
        self.0.len()
    }
}

/// Changed bytes that go into one upload. A title's first flush can change
/// gigabytes, and each upload holds them twice: the bytes read from the title
/// and the staging buffer they are detiled into.
const BATCH_BYTES: usize = 128 << 20;

pub(super) struct Transfer {
    trace: crate::diagnostics::copy_trace::QueueTrace,
    pub(super) queue: ID3D12CommandQueue,
    pub(super) fence: ID3D12Fence,
    next: u64,
    pub(super) failed: Option<HRESULT>,
    pending: VecDeque<(u64, Pending)>,
    idle: Vec<Upload>,
    scratch: super::guest_read::Scratch,
    /// The adapter's memory, asked before images are backed.
    pub(super) meter: Option<Meter>,
    // Kept between submissions so a steady stream of changes does not allocate.
    changes: Vec<Change>,
    check_queue: Vec<Arc<Texture>>,
    spares: ByteSpares,
    offsets: Vec<u64>,
    reader_waits: Vec<(ID3D12Fence, u64)>,
    #[cfg(test)]
    pub(super) buffers_created: usize,
}

impl Transfer {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() };
        Ok(Self {
            trace: Default::default(),
            // SAFETY: `device` is live, and the description is a local.
            queue: unsafe { device.CreateCommandQueue(&desc)? },
            // SAFETY: `device` is live, and the call takes values only.
            fence: unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? },
            next: 0,
            failed: None,
            pending: VecDeque::new(),
            idle: Vec::new(),
            scratch: Default::default(),
            meter: None,
            changes: Vec::new(),
            check_queue: Vec::new(),
            spares: ByteSpares::default(),
            offsets: Vec::new(),
            reader_waits: Vec::new(),
            #[cfg(test)]
            buffers_created: 0,
        })
    }

    pub(super) fn tick(&mut self) -> Result<u64> {
        self.next = self.next.checked_add(1).ok_or(E_FAIL)?;
        Ok(self.next)
    }

    /// Hold `work` until the transfer fence reaches `tick`.
    pub(super) fn keep(&mut self, tick: u64, work: Pending) -> Result<()> {
        self.pending.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
        self.pending.push_back((tick, work));
        Ok(())
    }

    pub(super) fn refresh(
        &mut self,
        device: &ID3D12Device,
        textures: &[Arc<Texture>],
        arrival: super::tracking::Arrival,
        tally: &mut Tally,
    ) -> Result<()> {
        if let Some(error) = self.failed {
            return Err(error.into());
        }
        let mut changes = std::mem::take(&mut self.changes);
        changes.clear();
        let mut bytes = 0;
        // One question to XMem per refresh: which watched textures did the OS
        // see written? The answer lands in each texture's watch. `arrival` is
        // `tracking::arrival()` from before this refresh waited for its turn.
        let begin = tally.begin();
        let scanned = if textures.is_empty() { None } else { super::tracking::scan_since(arrival) };
        tally.add(begin, Step::Scan, scanned.unwrap_or(0).into(), 0);
        // What the GPU wrote is asked as of here.
        let gpu = super::gpu_writes::begin();
        let mut check_queue = std::mem::take(&mut self.check_queue);
        check_queue.clear();
        let publications = super::remapped::PUBLICATIONS.load(Ordering::Acquire);
        for texture in textures {
            if publications != 0 {
                texture.observe_publications(publications);
            }
            // A deferred texture's pages fault on any access, so the title
            // cannot have written them since: an access publishes it first.
            if texture.deferred.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            if scanned.is_some() && texture.unwritten(gpu, tally) {
                continue;
            }
            check_queue.push(texture.clone());
        }
        #[cfg(not(test))]
        let parallel = check_queue.len() >= 32;
        #[cfg(test)]
        let parallel = false;
        if parallel {
            for chunk in check_queue.chunks(1024) {
                let chunk_changes =
                    super::check_pool::check_chunk(chunk, gpu, tally, &mut self.scratch, &mut self.spares)?;
                bytes += chunk_changes.iter().map(|c| c.bytes.len()).sum::<usize>();
                changes.extend(chunk_changes);
                // All of a texture's mips stay in one upload.
                if bytes >= BATCH_BYTES {
                    self.upload(device, &mut changes, tally)?;
                    bytes = 0;
                }
            }
        } else {
            for texture in &check_queue {
                let found = changes.len();
                texture.changed(&mut changes, &mut self.scratch, &mut self.spares, gpu, tally)?;
                bytes += changes[found..].iter().map(|change: &Change| change.bytes.len()).sum::<usize>();
                // All of a texture's mips stay in one upload.
                if bytes >= BATCH_BYTES {
                    self.upload(device, &mut changes, tally)?;
                    bytes = 0;
                }
            }
        }
        check_queue.clear();
        self.check_queue = check_queue;
        self.upload(device, &mut changes, tally)?;
        self.changes = changes;
        Ok(())
    }

    fn upload(&mut self, device: &ID3D12Device, changes: &mut Vec<Change>, tally: &mut Tally) -> Result<()> {
        // SAFETY: this transfer's fence is live; the call only reads its value.
        let completed = unsafe { self.fence.GetCompletedValue() };
        while self.pending.front().is_some_and(|(tick, _)| *tick <= completed) {
            if let Some((_, Pending::Upload(upload))) = self.pending.pop_front() {
                self.recycle(upload);
            }
        }
        if changes.is_empty() {
            return Ok(());
        }
        let begin = tally.begin();
        let uploaded = changes.iter().map(|c| c.texture.mips[c.level].bytes).sum();
        let result = self.submit_upload(device, changes, tally);
        tally.add(begin, Step::Upload, 0, uploaded);
        result
    }

    fn submit_upload(&mut self, device: &ID3D12Device, changes: &mut Vec<Change>, tally: &mut Tally) -> Result<()> {
        tally.count(Step::Upload, changes.len() as u64, 0);
        if crate::diagnostics::display::trace_views() {
            for change in changes.iter() {
                let desc = change.texture.desc;
                if desc.Height == 1 && desc.Width <= 1024 {
                    use windows::core::Interface;
                    crate::diagnostics::recording_error(format_args!(
                        "uploading changed narrow texture {:p}, guest {:#x}, {}x{} format {} subresource {}",
                        change.texture.native.as_raw(),
                        change.texture.address,
                        desc.Width,
                        desc.Height,
                        desc.Format.0,
                        change.level,
                    ));
                }
            }
        }
        let upload = self.record(device, changes, tally)?;
        let mut reader_waits = std::mem::take(&mut self.reader_waits);
        reader_waits.clear();
        for mips in changes.chunk_by(|a, b| Arc::ptr_eq(&a.texture, &b.texture)) {
            // A guest may use a different queue on each submission. Order
            // replacement writes after every outstanding reader of this texture.
            let order = lock(&mips[0].texture.order);
            for (fence, value) in &order.readers {
                // SAFETY: the fence is live; the call only reads its value.
                if unsafe { fence.GetCompletedValue() } < *value && !super::held::blocked(fence, *value) {
                    super::waits::include(&mut reader_waits, fence, *value);
                }
            }
        }
        for (fence, value) in reader_waits.drain(..) {
            // SAFETY: this transfer's queue and the reader's fence are live, and the wait takes a value.
            unsafe { self.queue.Wait(&fence, value)? };
            crate::commands::queue_trace::waited(&self.queue, "upload waits for texture reads", &fence, value);
        }
        self.reader_waits = reader_waits;
        let tick = self.tick()?;
        self.pending.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
        // SAFETY: the queue is live, and the upload list was recorded and closed for a copy queue.
        unsafe {
            self.trace.list(&self.queue, "texture upload", &upload.executable, tick);
        }
        self.pending.push_back((tick, Pending::Upload(upload)));
        // SAFETY: the queue and fence are this transfer's own and live, and the call takes a value.
        if let Err(error) = unsafe { self.queue.Signal(&self.fence, tick) } {
            self.failed = Some(error.code());
            return Err(error);
        }
        for change in changes.drain(..) {
            lock(&change.texture.contents).previous[change.level] = Some(change.digest);
            let mut order = lock(&change.texture.order);
            order.uploaded = tick;
            order.readers.clear();
            drop(order);
            self.spares.put(change.bytes);
        }
        Ok(())
    }

    /// Keeps a completed upload for reuse, up to `IDLE_BYTES` of buffers.
    fn recycle(&mut self, mut upload: Upload) {
        upload.release();
        if self.idle.try_reserve(1).is_err() {
            return;
        }
        self.idle.push(upload);
        let mut idle: u64 = self.idle.iter().map(|u| u.capacity).sum();
        while idle > IDLE_BYTES {
            let Some(largest) = (0..self.idle.len()).max_by_key(|&i| self.idle[i].capacity) else {
                break;
            };
            idle -= self.idle.swap_remove(largest).capacity;
        }
    }

    /// An open command list and a buffer of at least `size` bytes, reused
    /// from a completed upload when one is large enough.
    fn begin(&mut self, device: &ID3D12Device, size: u64) -> Result<Upload> {
        while let Some(index) =
            (0..self.idle.len()).filter(|&i| self.idle[i].capacity >= size).min_by_key(|&i| self.idle[i].capacity)
        {
            let upload = self.idle.swap_remove(index);
            // SAFETY: the fence showed this upload's copy as complete.
            let reset = unsafe { upload.allocator.Reset().and_then(|()| upload.list.Reset(&upload.allocator, None)) };
            if reset.is_ok() {
                return Ok(upload);
            }
        }
        let capacity = upload_capacity(size).ok_or(E_OUTOFMEMORY)?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: capacity,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // Write-combined system memory, as UPLOAD would be without ReBAR: vkd3d puts UPLOAD heaps in its
        // fixed ReBAR budget (1/16 of VRAM), and a large staging buffer there makes later UPLOAD heaps fall
        // back to system memory (#292).
        let staging = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        };
        let buffer = committed_in(
            device,
            crate::device::charges::Category::TextureUpload,
            staging,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )?;
        #[cfg(test)]
        {
            self.buffers_created += 1;
        }
        // SAFETY: `device` is live, and the call takes values only.
        let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)? };
        let list: ID3D12GraphicsCommandList =
            // SAFETY: `device` and `allocator` are live.
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)? };
        Ok(Upload { buffer, capacity, allocator, executable: list.cast()?, list, textures: Vec::new(), staging: 0 })
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        if let Some((tick, _)) = self.pending.back() {
            // Resignal in case the original signal failed after ExecuteCommandLists.
            // SAFETY: the queue and fence are this transfer's own and live; the calls read a value and take
            // one.
            unsafe {
                if self.fence.GetCompletedValue() < *tick && self.queue.Signal(&self.fence, *tick).is_ok() {
                    let _ = self.fence.SetEventOnCompletion(*tick, HANDLE::default());
                }
            }
        }
    }
}

impl Transfer {
    fn record(&mut self, device: &ID3D12Device, changes: &[Change], tally: &mut Tally) -> Result<Upload> {
        let alignment = u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        let mut total = 0u64;
        let offsets = &mut self.offsets;
        offsets.clear();
        offsets.try_reserve(changes.len()).map_err(|_| E_OUTOFMEMORY)?;
        for change in changes {
            let offset = total.checked_next_multiple_of(alignment).ok_or(E_OUTOFMEMORY)?;
            offsets.push(offset);
            total = offset.checked_add(change.texture.mips[change.level].bytes).ok_or(E_OUTOFMEMORY)?;
        }
        let size = usize::try_from(total).ok().filter(|n| *n <= isize::MAX as usize).ok_or(E_OUTOFMEMORY)?;
        let mut upload = self.begin(device, total)?;
        let Upload { buffer, list, textures: destinations, .. } = &mut upload;
        let mut mapped = core::ptr::null_mut();
        let empty = D3D12_RANGE::default();
        // SAFETY: `buffer` is a live upload buffer, and `empty` and `mapped` are locals.
        unsafe {
            buffer.Map(0, Some(&empty), Some(&mut mapped))?;
        }
        // SAFETY: this CPU-writeable buffer covers at least 'size' bytes; no
        // copy from it is pending and the pointer is scoped to the mapping.
        let output = unsafe { core::slice::from_raw_parts_mut(mapped.cast::<u8>(), size) };
        let mut last = core::ptr::null();
        let result: Result<()> = changes.iter().zip(self.offsets.iter().copied()).try_for_each(|(change, offset)| {
            let begin = tally.begin();
            change.detile(&mut output[usize::try_from(offset).expect("64-bit usize")..])?;
            tally.add(begin, Step::Detile, 1, change.bytes.len() as u64);
            let texture = &change.texture;
            let mut footprint = texture.mips[change.level].footprint;
            footprint.Offset = offset;
            let mut src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(buffer.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(texture.native.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: u32::try_from(change.level).expect("a mip level"),
                },
            };
            // SAFETY: both active union fields match their location tags. The
            // batch retains source and destinations until its fence completes.
            unsafe {
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                ManuallyDrop::drop(&mut src.pResource);
                ManuallyDrop::drop(&mut dst.pResource);
            }
            // A texture's changed mips are adjacent.
            if !core::ptr::eq(last, Arc::as_ptr(texture)) {
                destinations.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
                destinations.push(texture.hold());
                last = Arc::as_ptr(texture);
            }
            Ok(())
        });
        // SAFETY: `buffer` was mapped above, and nothing reads the mapping after.
        unsafe {
            buffer.Unmap(0, None);
        }
        result?;
        // SAFETY: the list was recorded above and is closed once.
        unsafe {
            list.Close()?;
        }
        upload.staging = total;
        IN_FLIGHT.fetch_add(total, Ordering::Relaxed);
        Ok(upload)
    }
}

impl Change {
    fn detile(&self, output: &mut [u8]) -> Result<()> {
        let texture = &self.texture;
        if let Some(table) = texture.addresses(self.level) {
            let mip = &texture.mips[self.level];
            let pitch = mip.footprint.Footprint.RowPitch as usize;
            return if table.detile(&self.bytes, mip.source.start, output, pitch) {
                Ok(())
            } else {
                Err(E_INVALIDARG.into())
            };
        }
        texture.layout_runs(self.level, |tiled, linear| {
            output.get_mut(linear).ok_or(E_INVALIDARG)?.copy_from_slice(self.bytes.get(tiled).ok_or(E_INVALIDARG)?);
            Ok(())
        })
    }
}

impl Texture {
    /// Corresponding contiguous byte runs in the tiled Xbox mip and in its
    /// D3D12 footprint. Upload and writeback must use the same addresses.
    pub(super) fn layout_runs(
        &self,
        level: usize,
        mut visit: impl FnMut(std::ops::Range<usize>, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let mip = &self.mips[level];
        let element = mip.element_bytes as usize;
        let pitch = mip.footprint.Footprint.RowPitch as usize;
        let Some(plane) = &self.plane else {
            let source_pitch =
                usize::try_from((mip.source.end - mip.source.start) / u64::from(mip.rows)).expect("64-bit usize");
            let row = mip.elements as usize * element;
            for y in 0..mip.rows as usize {
                visit(y * source_pitch..y * source_pitch + row, y * pitch..y * pitch + row)?;
            }
            return Ok(());
        };
        if self.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            for z in 0..mip.footprint.Footprint.Depth {
                for y in 0..mip.rows {
                    for x in 0..mip.elements {
                        let tiled = usize::try_from(
                            plane.element_offset_in_volume(z, mip.level, u64::from(x), y).ok_or(E_INVALIDARG)?,
                        )
                        .expect("64-bit usize");
                        let linear = (z as usize * mip.rows as usize + y as usize) * pitch + x as usize * element;
                        visit(tiled..tiled + element, linear..linear + element)?;
                    }
                }
            }
            return Ok(());
        }
        if let Some(table) = self.addresses(level) {
            return table.try_for_each_run(|offset, y, x, count| {
                let tiled =
                    usize::try_from(offset.checked_sub(mip.source.start).ok_or(E_INVALIDARG)?).expect("64-bit usize");
                let linear = y as usize * pitch + x as usize * element;
                visit(tiled..tiled + count, linear..linear + count)
            });
        }
        // Without a table, one element at a time.
        for y in 0..mip.rows {
            for x in 0..mip.elements {
                let tiled = plane
                    .element_offset_in_slice(mip.slice, mip.level, x.into(), y)
                    .and_then(|a| a.checked_sub(mip.source.start))
                    .ok_or(E_INVALIDARG)?;
                let tiled = usize::try_from(tiled).expect("64-bit usize");
                let linear = y as usize * pitch + x as usize * element;
                visit(tiled..tiled + element, linear..linear + element)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/upload.rs"]
mod tests;
