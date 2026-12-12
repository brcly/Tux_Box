//! Publish the GPU's texels to the original Xbox pages before the guest fence.
use super::digest::Hasher;
use super::{Contents, Digest, Mip, Texture, committed, lock};
use crate::commands::page_mapping::{TexturePages, texture::TileBytes};
use crate::device::heap::backing::{self, GuestRuns};
use crate::submit_profile::{Step, Tally};
use core::{mem::ManuallyDrop, ops::Range};
use std::sync::{Arc, OnceLock};
use windows::Win32::Foundation::{E_ACCESSDENIED, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, HANDLE, NTSTATUS};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC};
use windows::Win32::System::{Diagnostics::Debug::WriteProcessMemory, Memory::*, Threading::GetCurrentProcess};
use windows::core::{Interface, Result};

#[link(name = "ntdll")]
unsafe extern "system" {
    unsafe fn NtWriteVirtualMemory(
        process: HANDLE,
        address: *mut core::ffi::c_void,
        buffer: *const core::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> NTSTATUS;
}

/// A readback buffer with the allocator and list that copy into it, kept for
/// the queue's next publication once the GPU has finished with them.
pub(super) struct Parts {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    buffer: Arc<ID3D12Resource>,
}

/// One queue's reusable readback parts.
#[derive(Default)]
pub(super) struct Spares {
    /// Whole parts, when each publication has a buffer of its own.
    parts: super::spares::Spares<Parts>,
    /// Recordings without a buffer, when publications share them.
    lists: super::spares::Spares<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    live: super::spares::Live<ID3D12Resource>,
}

/// A recording has no size of its own.
const LIST: u64 = 1;

/// `TUXBOX_READBACK_SHARE=0` gives each publication in flight its own buffer.
fn share_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| super::residency::parse(std::env::var("TUXBOX_READBACK_SHARE").ok().as_deref()))
}

pub(super) struct Readback {
    pub(super) list: ID3D12CommandList,
    parts: Parts,
    capacity: u64,
    spares: Arc<Spares>,
    share: bool,
    size: usize,
    textures: Vec<RecordedTexture>,
}

struct RecordedTexture {
    texture: Arc<Texture>,
    // One footprint offset per mip (including array slices).
    offsets: Vec<u64>,
    // Destination pages as bound for this GPU write.
    pages: Option<Arc<TexturePages>>,
}

impl Parts {
    /// Recordable parts over a spare or shared buffer, or over a new one,
    /// with the buffer's size and whether it is new.
    fn get(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        size: u64,
        spares: &Spares,
        share: bool,
    ) -> Result<(Self, u64, bool)> {
        let now = std::time::Instant::now();
        if share {
            let (allocator, list) = match spares.lists.take(LIST, now).and_then(|(parts, _)| reopen(parts)) {
                Some(parts) => parts,
                None => recording(device, kind)?,
            };
            if let Some((buffer, capacity)) = spares.live.share(size, now) {
                return Ok((Self { allocator, list, buffer }, capacity, false));
            }
            let buffer = Arc::new(readback_buffer(device, size)?);
            spares.live.add(&buffer, size, now);
            return Ok((Self { allocator, list, buffer }, size, true));
        }
        if let Some((Parts { allocator, list, buffer }, capacity)) = spares.parts.take(size, now)
            && let Some((allocator, list)) = reopen((allocator, list))
        {
            return Ok((Self { allocator, list, buffer }, capacity, false));
        }
        let buffer = Arc::new(readback_buffer(device, size)?);
        let (allocator, list) = recording(device, kind)?;
        Ok((Self { allocator, list, buffer }, size, true))
    }
}

pub(super) fn readback_buffer(device: &ID3D12Device, size: u64) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    committed(
        device,
        crate::device::charges::Category::TextureReadback,
        D3D12_HEAP_TYPE_READBACK,
        &desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
}

pub(super) fn recording(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
) -> Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    // SAFETY: the new allocator and command list belong to this device.
    let allocator = unsafe { device.CreateCommandAllocator(kind)? };
    // SAFETY: `device` and `allocator` are live.
    let list = unsafe { device.CreateCommandList(0, kind, &allocator, None)? };
    Ok((allocator, list))
}

/// Reopen a spare for recording. Its last copy has completed on the GPU.
pub(super) fn reopen(
    (allocator, list): (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    // SAFETY: the spare's last copy has completed on the GPU (this function's contract), so the allocator is
    // idle.
    unsafe { allocator.Reset() }.ok()?;
    // SAFETY: the allocator was just reset, and the list's last recording has completed.
    unsafe { list.Reset(&allocator, None) }.ok()?;
    Some((allocator, list))
}

impl Readback {
    pub(super) fn record(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        writers: &[Arc<Texture>],
        spares: &Arc<Spares>,
    ) -> Result<Self> {
        Self::record_with(device, kind, writers, spares, share_enabled())
    }

    /// As `record`, into a buffer of its own: no queue waits for this copy to
    /// be read, so the next readback must not copy over it.
    pub(super) fn record_alone(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        writers: &[Arc<Texture>],
        spares: &Arc<Spares>,
    ) -> Result<Self> {
        Self::record_with(device, kind, writers, spares, false)
    }

    /// With `share`, the buffer may still be in use by an earlier readback
    /// of the same queue. The caller has the queue wait for that one's
    /// publication before it executes this list.
    fn record_with(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        writers: &[Arc<Texture>],
        spares: &Arc<Spares>,
        share: bool,
    ) -> Result<Self> {
        let mut total = 0u64;
        let mut textures = Vec::new();
        for texture in writers {
            let mut offsets = Vec::with_capacity(texture.mips.len());
            for mip in &texture.mips {
                let offset = total
                    .checked_next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into())
                    .ok_or(E_OUTOFMEMORY)?;
                total = offset.checked_add(mip.bytes).ok_or(E_OUTOFMEMORY)?;
                offsets.push(offset);
            }
            textures.push(RecordedTexture { texture: texture.clone(), offsets, pages: texture.mapped_pages() });
        }
        let size = usize::try_from(total).ok().filter(|&n| n <= isize::MAX as usize).ok_or(E_OUTOFMEMORY)?;
        let capacity = super::spares::rounded(total).ok_or(E_OUTOFMEMORY)?;
        let (parts, capacity, created) = Parts::get(device, kind, capacity, spares, share)?;
        if super::readback_stats::enabled() {
            super::readback_stats::recorded(
                kind,
                writers.iter().map(|texture| super::readback_stats::Recorded {
                    key: Arc::as_ptr(texture).addr(),
                    desc: &texture.desc,
                    address: texture.address,
                    subresources: texture.mips.len(),
                    sources: texture.sources.swap(0, std::sync::atomic::Ordering::Relaxed),
                    copied: texture.mips.iter().map(|mip| mip.bytes).sum(),
                }),
                created.then_some(capacity),
            );
        }
        let Parts { list, buffer, .. } = &parts;
        for RecordedTexture { texture, offsets, .. } in &textures {
            for (level, &offset) in offsets.iter().enumerate() {
                let mut footprint = texture.mips[level].footprint;
                footprint.Offset = offset;
                let mut src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(texture.native.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: u32::try_from(level).expect("a mip level"),
                    },
                };
                let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(ID3D12Resource::clone(buffer))),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                // SAFETY: each tag selects its initialized union field. A separate
                // ExecuteCommandLists boundary decays the simultaneous-access image.
                unsafe {
                    list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                    ManuallyDrop::drop(&mut src.pResource);
                    ManuallyDrop::drop(&mut dst.pResource);
                }
            }
        }
        // The buffer and the source textures are retained until the worker
        // has seen this list complete.
        // SAFETY: the list was recorded above and is closed once.
        unsafe { list.Close()? };
        Ok(Self { list: list.cast()?, parts, capacity, spares: spares.clone(), share, size, textures })
    }

    /// Keep the buffer and recording for the queue's next publication. The
    /// native fence covering this list has completed.
    pub(super) fn recycle(self) {
        let now = std::time::Instant::now();
        if self.share {
            let Parts { allocator, list, buffer } = self.parts;
            self.spares.lists.put((allocator, list), LIST, now);
            self.spares.live.done(buffer, now);
        } else {
            self.spares.parts.put(self.parts, self.capacity, now);
        }
    }

    /// Bytes read back.
    pub(super) fn bytes(&self) -> u64 {
        self.size as u64
    }

    /// Read a diagnostic baseline through the mapping used by this recording.
    pub(super) fn snapshot(&self, index: usize, address: u64, size: usize) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        if let Some(pages) = &self.textures.get(index)?.pages {
            bytes.try_reserve_exact(size).ok()?;
            bytes.resize(size, 0);
            pages.read(address, &mut bytes, super::remapped::read_original).ok()?;
            Some(bytes)
        } else {
            snapshot(address, size, &mut bytes).ok()?.then_some(bytes)
        }
    }

    /// Hands `f` each mip read back, laid out as title memory: the texture's
    /// index, the texture, the level, the bytes, and which of them the image
    /// covers when that is not all. Called as `complete` is. Stores nothing.
    pub(super) fn images(
        &self,
        mut f: impl FnMut(usize, &Arc<Texture>, usize, &[u8], Option<&dyn Fn(usize) -> bool>),
    ) -> Result<()> {
        let mut mapped = core::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: self.size };
        // SAFETY: the readback buffer is live, and `range` and `mapped` are locals.
        unsafe { self.parts.buffer.Map(0, Some(&range), Some(&mut mapped))? };
        // SAFETY: as in `complete`.
        let data = unsafe { core::slice::from_raw_parts(mapped.cast::<u8>(), self.size) };
        let result = self.textures.iter().enumerate().try_for_each(|(index, record)| {
            let RecordedTexture { texture, offsets, .. } = record;
            for (level, &offset) in offsets.iter().enumerate() {
                let mip = &texture.mips[level];
                let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
                let mut tiled = Vec::new();
                tiled.try_reserve_exact(size).map_err(|_| E_OUTOFMEMORY)?;
                tiled.resize(size, 0u8);
                let element = mip.element_bytes as usize;
                let mut covered = vec![0u64; size.div_ceil(element).div_ceil(64)];
                let linear = data
                    .get(
                        usize::try_from(offset).expect("64-bit usize")
                            ..usize::try_from(offset + mip.bytes).expect("64-bit usize"),
                    )
                    .ok_or(E_INVALIDARG)?;
                let mut bytes = 0;
                texture.layout_runs(level, |target, source| {
                    tiled
                        .get_mut(target.clone())
                        .ok_or(E_INVALIDARG)?
                        .copy_from_slice(linear.get(source).ok_or(E_INVALIDARG)?);
                    bytes += target.len();
                    mark_valid(&mut covered, target.start / element..target.end / element);
                    Ok(())
                })?;
                let inside = |at: usize| covered[at / element / 64] >> (at / element % 64) & 1 != 0;
                f(index, texture, level, &tiled, if bytes == size { None } else { Some(&inside) });
            }
            Ok(())
        });
        // SAFETY: no CPU writes were made to the GPU readback allocation.
        unsafe { self.parts.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        result
    }

    /// Called after the native fence covering every footprint has completed.
    pub(super) fn complete(&self) -> Result<()> {
        let mut tally = Tally::new();
        let result = self.publish(compare_enabled(), &mut tally);
        tally.finish();
        result
    }

    /// With `compare`, a mip is left alone when the GPU's texels and title
    /// memory are both as its last publication left them.
    fn publish(&self, compare: bool, tally: &mut Tally) -> Result<()> {
        let mut mapped = core::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: self.size };
        // SAFETY: the readback buffer is live, and `range` and `mapped` are locals.
        unsafe { self.parts.buffer.Map(0, Some(&range), Some(&mut mapped))? };
        // SAFETY: this is a completed GPU readback. The mapping covers this
        // allocation, remains live for the loop and is only accessed for reads.
        let data = unsafe { core::slice::from_raw_parts(mapped.cast::<u8>(), self.size) };
        let stats = super::readback_stats::enabled();
        let result = if let Some(threads) = parallel_threads(&self.textures, self.size) {
            publish_parallel(&self.textures, threads, tally, |record, scratch, tally| {
                publish_texture(record, data, compare, stats, scratch, tally)
            })
        } else {
            let mut scratch = Scratch::default();
            self.textures
                .iter()
                .try_for_each(|record| publish_texture(record, data, compare, stats, &mut scratch, tally))
        };
        // SAFETY: no CPU writes were made to the GPU readback allocation.
        unsafe { self.parts.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        result
    }
}

/// Buffers one publishing thread reuses from mip to mip.
#[derive(Default)]
struct Scratch {
    tiled: Vec<u8>,
    valid: Vec<u64>,
    guest: Vec<u8>,
}

/// Re-tiles and stores every mip of one texture read back into `data`.
fn publish_texture(
    record: &RecordedTexture,
    data: &[u8],
    compare: bool,
    stats: bool,
    scratch: &mut Scratch,
    tally: &mut Tally,
) -> Result<()> {
    let RecordedTexture { texture, offsets, pages } = record;
    let Scratch { tiled, valid, guest } = scratch;
    // A deferred texture's pages are inaccessible: open them before reading
    // or writing its title memory. Pages the title changed since deferral
    // get its protection back after the write.
    let _reopen = super::lazy::release(texture);
    let mut state = lock(&texture.contents);
    if state.published.is_empty() {
        state.published.try_reserve_exact(texture.mips.len()).map_err(|_| E_OUTOFMEMORY)?;
        state.published.resize(texture.mips.len(), None);
    }
    let mut title = TitleRuns::default();
    let mut wrote = false;
    for (level, &offset) in offsets.iter().enumerate() {
        let mip = &texture.mips[level];
        let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
        let element = mip.element_bytes as usize;
        let address = usize::try_from(texture.address + mip.source.start).expect("64-bit usize");
        let mut region = if pages.is_none() { Some(query_region(address)?) } else { None };
        // There are no guest bytes to publish if a single unmapped
        // region covers this mip. Recheck on every publication, since
        // the guest can commit backing after creating the texture.
        if region.as_ref().is_some_and(|region| region.0 - address >= size && !mapped_region(&region.1)) {
            state.previous[level] = None;
            wrote = true;
            if stats {
                let key = Arc::as_ptr(texture).addr();
                super::readback_stats::published(key, size as u64, super::readback_stats::Outcome::Unmapped);
            }
            continue;
        }
        let linear = data
            .get(
                usize::try_from(offset).expect("64-bit usize")
                    ..usize::try_from(offset + mip.bytes).expect("64-bit usize"),
            )
            .ok_or(E_INVALIDARG)?;
        let texels = if compare && pages.is_none() {
            let begin = tally.begin();
            let texels = digest_rows(mip, linear).ok_or(E_INVALIDARG)?;
            let same = title.hold(texture, level, &state, texels, guest)?;
            tally.add(begin, Step::Compare, 1, size as u64);
            if same {
                if stats {
                    super::readback_stats::published(
                        Arc::as_ptr(texture).addr(),
                        size as u64,
                        super::readback_stats::Outcome::Skipped,
                    );
                }
                continue;
            }
            Some(texels)
        } else {
            None
        };
        wrote = true;
        let begin = tally.begin();
        tiled.clear();
        tiled.try_reserve_exact(size).map_err(|_| E_OUTOFMEMORY)?;
        tiled.resize(size, 0u8);
        let elements = size.div_ceil(element);
        let dense = u64::from(mip.elements)
            * u64::from(mip.rows)
            * u64::from(mip.footprint.Footprint.Depth)
            * u64::from(mip.element_bytes)
            == size as u64;
        if !dense {
            valid.clear();
            let words = elements.div_ceil(64);
            valid.try_reserve_exact(words).map_err(|_| E_OUTOFMEMORY)?;
            valid.resize(words, 0u64);
        }
        texture.layout_runs(level, |target, source| {
            tiled.get_mut(target.clone()).ok_or(E_INVALIDARG)?.copy_from_slice(linear.get(source).ok_or(E_INVALIDARG)?);
            if !dense {
                mark_valid(valid, target.start / element..target.end / element);
            }
            Ok(())
        })?;
        tally.add(begin, Step::Retile, 1, size as u64);
        let valid = (!dense).then(|| (&valid[..], element));
        let begin = tally.begin();
        let (baseline, outcome) = if let Some(pages) = pages {
            publish_gpu_mip(pages, address as u64, tiled, valid)?;
            // Aliased pages can overwrite earlier texels, and null pages
            // discard them. Recheck the actual bytes before the next GPU use.
            (None, super::readback_stats::Outcome::Changed)
        } else {
            publish_mip(
                address,
                tiled,
                valid,
                region.as_mut().expect("original backing"),
                state.previous[level],
                guest,
            )?
        };
        tally.add(begin, Step::Store, 1, size as u64);
        state.previous[level] = baseline;
        state.published[level] = texels.zip(baseline);
        if stats {
            super::readback_stats::published(Arc::as_ptr(texture).addr(), size as u64, outcome);
        }
    }
    // These writes did not come from the title. The next use of any
    // texture over this memory checks it against the digest kept here.
    if wrote {
        if pages.is_some() {
            super::remapped::PUBLICATIONS.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        texture.note_written();
    }
    Ok(())
}

/// Below this many bytes a batch publishes on its own thread: starting
/// threads would cost more than it saves.
const PARALLEL_BYTES: usize = 8 << 20;

/// How many threads publish this batch, or `None` to publish it in order on
/// this one. Textures whose memory overlaps keep their order, since the later
/// one's bytes must win, so such a batch stays on one thread. Two textures at
/// different title addresses can still share memory: XMem maps one physical
/// page at several addresses. So XMem's pages are compared where they lie on
/// the host, and other memory by its title address.
/// `TUXBOX_PARALLEL_PUBLICATION=0` keeps every batch on one thread.
fn parallel_threads(textures: &[RecordedTexture], bytes: usize) -> Option<usize> {
    if textures.len() < 4
        || bytes < PARALLEL_BYTES
        || std::env::var("TUXBOX_PARALLEL_PUBLICATION").as_deref() == Ok("0")
    {
        return None;
    }
    let mut spans: Vec<(u64, u64, usize)> = Vec::new();
    for (index, RecordedTexture { texture, pages, .. }) in textures.iter().enumerate() {
        if pages.is_some() {
            return None; // Different VAs may publish into the same GPU page.
        }
        let start = texture.mips.iter().map(|mip| mip.source.start).min()?;
        let end = texture.mips.iter().map(|mip| mip.source.end).max()?;
        let (start, end) = (texture.address.checked_add(start)?, texture.address.checked_add(end)?);
        memory_spans(start, end, |from, to| spans.push((from, to, index)))?;
    }
    if shares_memory(&mut spans) {
        return None;
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 8));
    Some(threads.min(textures.len()))
}

/// Calls `span` with each piece of memory behind title memory `start..end`:
/// the host pages of XMem's mapped pages, or the title range itself where the
/// memory is not XMem's. Pages that are not mapped are left out; publication
/// stores nothing there. `None` when XMem cannot resolve the range.
fn memory_spans(start: u64, end: u64, mut span: impl FnMut(u64, u64)) -> Option<()> {
    const PAGE: u64 = 1 << 16;
    let bytes = usize::try_from(end.checked_sub(start)?).ok()?;
    let Some(runs) = backing::guest_runs_mapped(start, bytes).ok()? else {
        span(start, end);
        return Some(());
    };
    let mut at = start;
    while at < end {
        let next = (at & !(PAGE - 1)).checked_add(PAGE)?.min(end);
        let piece = usize::try_from(next - at).ok()?;
        if runs.mapped(at, piece) {
            runs.visit(at, piece, |host, _, length| {
                span(host, host + length as u64);
                Ok::<_, ()>(())
            })?
            .ok()?;
        }
        at = next;
    }
    Some(())
}

/// Whether pieces of two different textures (`(start, end, texture)`) share a
/// byte. Pieces of one texture may touch or overlap each other.
fn shares_memory(spans: &mut [(u64, u64, usize)]) -> bool {
    spans.sort_unstable();
    // The furthest end so far, and the furthest end of any other texture than
    // that one's: a piece overlaps another texture's when the furthest end
    // among the other textures lies past its start.
    let (mut first, mut second): (Option<(u64, usize)>, Option<(u64, usize)>) = (None, None);
    for &(start, end, texture) in spans.iter() {
        let other = match first {
            Some((_, owner)) if owner == texture => second,
            furthest => furthest,
        };
        if other.is_some_and(|(reach, _)| start < reach) {
            return true;
        }
        match first {
            Some((reach, owner)) if owner == texture => first = Some((reach.max(end), owner)),
            Some((reach, _)) if end > reach => (first, second) = (Some((end, texture)), first),
            Some(_) => {
                if second.is_none_or(|(reach, _)| end > reach) {
                    second = Some((end, texture));
                }
            }
            None => first = Some((end, texture)),
        }
    }
    false
}

/// Runs `publish` over `items` on `threads` scoped threads, this one among
/// them, each taking the next item in turn. Stops at the first error.
fn publish_parallel<T: Sync>(
    items: &[T],
    threads: usize,
    tally: &mut Tally,
    publish: impl Fn(&T, &mut Scratch, &mut Tally) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let profile = tally.is_on();
    let work = || {
        let mut own = if profile { Tally::on() } else { Tally::default() };
        let mut scratch = Scratch::default();
        while !failed.load(Ordering::Relaxed) {
            let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
            if let Err(error) = publish(item, &mut scratch, &mut own) {
                failed.store(true, Ordering::Relaxed);
                return (own, Err(error));
            }
        }
        (own, Ok(()))
    };
    let results: Vec<(Tally, Result<()>)> = std::thread::scope(|scope| {
        let handles: Vec<_> =
            (1..threads).filter_map(|_| std::thread::Builder::new().spawn_scoped(scope, work).ok()).collect();
        let mut results = vec![work()];
        for handle in handles {
            results.push(handle.join().unwrap_or_else(|_| (Tally::default(), Err(E_FAIL.into()))));
        }
        results
    });
    let (tallies, outcomes): (Vec<Tally>, Vec<Result<()>>) = results.into_iter().unzip();
    tally.merge_parallel(&tallies);
    outcomes.into_iter().collect()
}

/// `TUXBOX_PUBLICATION_COMPARE=0` re-tiles and publishes every mip read back.
fn compare_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| super::residency::parse(std::env::var("TUXBOX_PUBLICATION_COMPARE").ok().as_deref()))
}

/// The digest of the texels in a mip's rows. The padding between rows is not
/// written by the copy and keeps what the buffer last held.
fn digest_rows(mip: &Mip, linear: &[u8]) -> Option<Digest> {
    let row = mip.elements as usize * mip.element_bytes as usize;
    let pitch = mip.footprint.Footprint.RowPitch as usize;
    let rows = mip.rows as usize * mip.footprint.Footprint.Depth as usize;
    if row == pitch {
        return Some(Digest::of(linear.get(..row * rows)?));
    }
    let mut hasher = Hasher::new();
    for y in 0..rows {
        hasher.update(linear.get(y * pitch..y * pitch + row)?);
    }
    Some(hasher.finish())
}

/// The title memory of one texture, resolved when the first mip needs it.
#[derive(Default)]
struct TitleRuns(Option<std::result::Result<Option<GuestRuns>, ()>>);

impl TitleRuns {
    /// Whether the mip reads back `texels` as at its last publication and
    /// title memory still holds what that publication left there.
    ///
    /// The baseline of a publication is the digest of a whole mip that holds
    /// these texels, so title memory with that digest holds them too, and
    /// publishing them again would store the bytes that are already there. An
    /// upload that has since replaced the baseline, a title store, or another
    /// texture's publication makes one of the comparisons fail.
    fn hold(
        &mut self,
        texture: &Texture,
        level: usize,
        state: &Contents,
        texels: Digest,
        guest: &mut Vec<u8>,
    ) -> Result<bool> {
        let Some((published, baseline)) = state.published[level] else { return Ok(false) };
        if published != texels || state.previous[level] != Some(baseline) {
            return Ok(false);
        }
        let mip = &texture.mips[level];
        let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
        let address = texture.address + mip.source.start;
        let runs = self.0.get_or_insert_with(|| {
            if !super::guarded_copy::available() {
                return Ok(None);
            }
            let start = texture.mips.iter().map(|mip| mip.source.start).min().unwrap_or(0);
            let end = texture.mips.iter().map(|mip| mip.source.end).max().unwrap_or(0);
            backing::guest_runs_mapped(texture.address + start, usize::try_from(end - start).expect("64-bit usize"))
                .map_err(|_| ())
        });
        Ok(match runs {
            Ok(Some(runs)) => {
                runs.mapped(address, size)
                    && super::guest_read::digest_runs(runs.map(), address, size) == Some(baseline)
            }
            Ok(None) => snapshot(address, size, guest)? && Digest::of(guest) == baseline,
            Err(()) => false,
        })
    }
}

/// Replace the elements of `guest` that are `valid` by those of `tiled`.
fn overlay(guest: &mut [u8], tiled: &[u8], valid: &[u64], element: usize) {
    let elements = tiled.len().div_ceil(element);
    let mut first = next_bit(valid, 0, elements, true);
    while first < elements {
        let end = next_bit(valid, first, elements, false);
        let range = first * element..(end * element).min(tiled.len());
        guest[range.clone()].copy_from_slice(&tiled[range]);
        first = next_bit(valid, end, elements, true);
    }
}

fn publish_gpu_mip<T: TileBytes>(
    pages: &TexturePages<T>,
    address: u64,
    tiled: &[u8],
    valid: Option<(&[u64], usize)>,
) -> Result<()> {
    write_elements(tiled.len(), valid, |range| {
        pages.write(address + range.start as u64, &tiled[range], |at, bytes| {
            let address = usize::try_from(at).expect("64-bit usize");
            let mut region = (0, MEMORY_BASIC_INFORMATION::default(), false);
            write_mapped(address, bytes, 0..bytes.len(), &mut region)
        })
    })
}

/// Visit just the texels owned by this mip. Padding and packed neighbours
/// can have a different owner even when they share a GPU page.
fn write_elements(
    size: usize,
    valid: Option<(&[u64], usize)>,
    mut write: impl FnMut(Range<usize>) -> Result<()>,
) -> Result<()> {
    let Some((valid, element)) = valid else { return write(0..size) };
    let elements = size.div_ceil(element);
    let mut first = next_bit(valid, 0, elements, true);
    while first < elements {
        let end = next_bit(valid, first, elements, false);
        write(first * element..(end * element).min(size))?;
        first = next_bit(valid, end, elements, true);
    }
    Ok(())
}

/// Write one detiled mip to title memory at `address` and return the new
/// comparison baseline with what the publication did. `valid` marks the
/// elements the GPU image covers when the mip has holes; without it every
/// byte is the GPU's. `previous` is the baseline from the last upload or
/// publication.
fn publish_mip(
    address: usize,
    tiled: &[u8],
    valid: Option<(&[u64], usize)>,
    region: &mut Region,
    previous: Option<Digest>,
    guest: &mut Vec<u8>,
) -> Result<(Option<Digest>, super::readback_stats::Outcome)> {
    use super::readback_stats::Outcome;
    let size = tiled.len();
    // Without holes every byte of the mip is the GPU's.
    let whole = valid.is_none().then(|| Digest::of(tiled));
    // A pass that did not change the texture, or rewrote the same texels,
    // reads back what title memory last held. While the title's bytes are
    // still those, writing them again changes nothing: leave the pages alone,
    // as the console's GPU leaves them for a CPU write watch.
    if let Some(digest) = whole
        && previous == Some(digest)
        && snapshot(address as u64, size, guest)?
        && Digest::of(guest) == digest
    {
        return Ok((previous, Outcome::Skipped));
    }
    // Coalesce adjacent texels in physical address order. Never write row
    // padding, partial-tile holes or neighbouring mips.
    let mut xmem = XmemPages::of(address, size);
    write_elements(size, valid, |range| {
        if xmem.as_mut().is_some_and(|pages| pages.write(address, tiled, range.clone())) {
            return Ok(());
        }
        write_mapped(address, tiled, range, region)
    })?;
    // upload::refresh compares the entire physical mip. A whole mip now holds
    // the GPU's bytes, and a CPU write landing after this publication is the
    // title's, to be uploaded. A mip with holes takes its padding from guest
    // memory, and no more: a title write over the GPU's elements is not part
    // of what was published.
    let baseline = match valid {
        None => whole,
        Some((valid, element)) => snapshot(address as u64, size, guest)?.then(|| {
            overlay(guest, tiled, valid, element);
            Digest::of(guest)
        }),
    };
    let outcome = if baseline.is_some() && baseline == previous { Outcome::Rewritten } else { Outcome::Changed };
    Ok((baseline, outcome))
}

/// Read `size` guest bytes at `address` into `output`.
pub(super) fn snapshot(address: u64, size: usize, output: &mut Vec<u8>) -> Result<bool> {
    output.clear();
    output.try_reserve_exact(size).map_err(|_| E_OUTOFMEMORY)?;
    output.resize(size, 0);
    if !super::super::heap::backing::read_guest_bytes(address, output) {
        output.clear();
        return Ok(false);
    }
    Ok(true)
}

fn mark_valid(valid: &mut [u64], mut range: Range<usize>) {
    while range.start < range.end {
        let bit = range.start % 64;
        let count = range.len().min(64 - bit);
        valid[range.start / 64] |= (u64::MAX >> (64 - count)) << bit;
        range.start += count;
    }
}

fn next_bit(valid: &[u64], mut at: usize, limit: usize, set: bool) -> usize {
    while at < limit {
        let word = valid[at / 64];
        let matches = if set { word } else { !word };
        let bit = at % 64;
        let next = (matches & (u64::MAX << bit)).trailing_zeros() as usize;
        at = at - bit + next;
        if next < 64 {
            break;
        }
    }
    at.min(limit)
}

/// Where a run of pages with one state and protection ends, that state, and
/// whether a plain store may publish into it.
type Region = (usize, MEMORY_BASIC_INFORMATION, bool);

fn query_region(address: usize) -> Result<Region> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQuery probes the address and fills a local structure.
    if unsafe { VirtualQuery(Some(address as *const _), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return Err(E_FAIL.into());
    }
    let end =
        (info.BaseAddress as usize).checked_add(info.RegionSize).filter(|&end| end > address).ok_or(E_INVALIDARG)?;
    Ok((end, info, stores_directly(&info)))
}

/// Ordinary committed read-write data pages take a plain store. A write-watch
/// region keeps the native write, so what the title's watch records for a
/// published texture stays as it was on every host: a watch that Wine keeps
/// with page protection misses the native write but would record a store.
fn stores_directly(info: &MEMORY_BASIC_INFORMATION) -> bool {
    info.State == MEM_COMMIT
        && info.Protect == PAGE_READWRITE
        && super::guarded_copy::available()
        && !watched(info.BaseAddress)
}

/// `TUXBOX_PUBLICATION_STORE=0` keeps the native write for XMem's pages.
fn store_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| super::residency::parse(std::env::var("TUXBOX_PUBLICATION_STORE").ok().as_deref()))
}

/// One mip's pages where XMem holds their bytes, resolved once for all of its
/// runs. `None` when they are not all XMem's and mapped.
///
/// The native write is a request to Wine's server for every run, even in this
/// process. A store needs none. The watch XMem keeps on its own private memory
/// is not for the title to read, and the publication is already noted as a
/// write (`Texture::note_written`), so a store it records as well costs a check
/// at most. A page committed in a reservation of the title's own can carry the
/// title's watch, which keeps the native write as in `stores_directly`, and so
/// do pages that are not plain read-write data.
struct XmemPages {
    runs: GuestRuns,
    /// The last host region queried.
    host: Region,
}

impl XmemPages {
    fn of(address: usize, size: usize) -> Option<Self> {
        if size == 0 || !store_enabled() || !super::guarded_copy::available() {
            return None;
        }
        let runs = backing::guest_runs(address as u64, size).ok()??;
        Some(Self { runs, host: (0, MEMORY_BASIC_INFORMATION::default(), false) })
    }

    /// False when a piece could not be written; the caller then writes the
    /// whole range as it did before.
    fn write(&mut self, address: usize, bytes: &[u8], range: Range<usize>) -> bool {
        let (runs, host) = (&self.runs, &mut self.host);
        let visited = runs.visit((address + range.start) as u64, range.len(), |at, offset, length| {
            let (mut at, mut piece) =
                (usize::try_from(at).expect("64-bit usize"), &bytes[range.start + offset..][..length]);
            while !piece.is_empty() {
                let queried = &host.1;
                if at >= host.0 || at < queried.BaseAddress.addr() {
                    *host = query_region(at)?;
                }
                let (now, rest) = piece.split_at((host.0 - at).min(piece.len()));
                let plain = host.2 || xmem_watched(&host.1);
                // The store passes XMem's guards: it tells XMem (`as_kernel_write`).
                let copy = || {
                    // SAFETY: the run stays mapped while `runs` holds it, and a
                    // fault on a page the title protected meanwhile is reported.
                    unsafe { super::guarded_copy::copy(at as *mut u8, now) }
                };
                if !(plain && backing::as_kernel_write(at as u64, now.len(), copy)) {
                    backing::write_host_slice(at as u64, now)?;
                }
                (at, piece) = (at + now.len(), rest);
            }
            Ok::<_, windows::core::Error>(())
        });
        matches!(visited, Some(Ok(())))
    }
}

/// Whether a watched region of plain data pages is memory XMem allocated, not a
/// page it committed in a reservation of the title's. Titles reserve with no
/// access, XMem with the protection it commits.
fn xmem_watched(info: &MEMORY_BASIC_INFORMATION) -> bool {
    info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE && info.AllocationProtect != PAGE_NOACCESS
}

/// Whether the region records CPU writes for GetWriteWatch. The query fails on
/// a region that was not allocated with MEM_WRITE_WATCH, and with no reset
/// flag it leaves the record alone.
fn watched(base: *mut core::ffi::c_void) -> bool {
    let (mut address, mut count, mut granularity) = (core::ptr::null_mut(), 1usize, 0u32);
    // SAFETY: the outputs are locals sized for one address.
    unsafe { GetWriteWatch(0, base, 4096, Some(&mut address), Some(&mut count), Some(&mut granularity)) == 0 }
}

fn mapped_region(info: &MEMORY_BASIC_INFORMATION) -> bool {
    info.State == MEM_COMMIT && info.Protect.0 & 0xff != PAGE_NOACCESS.0
}

/// A kernel write XMem was told about. A page it watches by protection is
/// writable from `TuxBoxPrepareKernelWrite` until this is dropped
/// (`TuxBoxFinishKernelWrite`), so a scan meanwhile cannot fail the write.
/// An older XMem lacks the exports and protects nothing.
struct KernelWrite {
    address: usize,
    bytes: usize,
}

type KernelWriteFn = unsafe extern "system" fn(u64, u64);

fn kernel_write_exports() -> Option<(KernelWriteFn, KernelWriteFn)> {
    static EXPORTS: std::sync::OnceLock<Option<(KernelWriteFn, KernelWriteFn)>> = std::sync::OnceLock::new();
    // SAFETY: a module lookup and export lookups by NUL-terminated literal names; xmem exports both functions
    // with the signature `KernelWriteFn` declares.
    *EXPORTS.get_or_init(|| unsafe {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        let module = GetModuleHandleW(windows::core::w!("xmem.dll")).ok()?;
        let prepare = GetProcAddress(module, windows::core::s!("TuxBoxPrepareKernelWrite"))?;
        let finish = GetProcAddress(module, windows::core::s!("TuxBoxFinishKernelWrite"))?;
        Some((
            core::mem::transmute::<unsafe extern "system" fn() -> isize, KernelWriteFn>(prepare),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, KernelWriteFn>(finish),
        ))
    })
}

impl KernelWrite {
    fn new(address: usize, bytes: usize) -> Self {
        if let Some((prepare, _)) = kernel_write_exports()
            && bytes != 0
        {
            // SAFETY: xmem's export, with plain integer arguments.
            unsafe { prepare(address as u64, bytes as u64) };
        }
        Self { address, bytes }
    }
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if let Some((_, finish)) = kernel_write_exports()
            && self.bytes != 0
        {
            // SAFETY: xmem's export, with plain integer arguments.
            unsafe { finish(self.address as u64, self.bytes as u64) };
        }
    }
}

/// Xbox can reserve a GPU address with no accessible CPU backing. Preserve its
/// native texture until pages are supplied. Never change guest page protection.
fn write_mapped(base: usize, bytes: &[u8], range: Range<usize>, region: &mut Region) -> Result<()> {
    if let Some(addr) = base.checked_add(range.start)
        && let Some(result) =
            super::super::heap::backing::try_write_xmem_bytes(addr as u64, &bytes[range.start..range.end])
    {
        return result;
    }
    let _kernel_write = base.checked_add(range.start).map(|start| KernelWrite::new(start, range.end - range.start));
    let mut at = range.start;
    while at < range.end {
        let addr = base.checked_add(at).ok_or(E_INVALIDARG)?;
        // Runs visit increasing physical addresses. Reuse the protection scan
        // for the spans in this region until crossing into a different one.
        if addr >= region.0 {
            *region = query_region(addr)?;
        }
        let end = (region.0 - base).min(range.end);
        let info = &region.1;
        if mapped_region(info) {
            let access = PAGE_PROTECTION_FLAGS(info.Protect.0 & 0xff);
            if info.Protect.contains(PAGE_GUARD)
                || !matches!(access, PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
            {
                return Err(E_ACCESSDENIED.into());
            }
            let block = &bytes[at..end];
            let mut written = 0;
            // SAFETY: the source is an owned initialized slice. Guest mappings
            // remain owned by the guest until the submission fence completes.
            // Plain data pages take a store: under Wine the native write is a
            // request to the server for every run, even in this process. The
            // guest can still unmap the pages after the query above, so the
            // store reports a fault as the native write does. Write-watch and
            // copy-on-write pages keep the native write, which also saves
            // Wine's region scan. Keep the instruction-cache flush for
            // executable mappings.
            unsafe {
                if region.2 {
                    if !super::guarded_copy::copy(addr as *mut u8, block) {
                        return Err(E_FAIL.into());
                    }
                    written = block.len();
                } else if matches!(access, PAGE_READWRITE | PAGE_WRITECOPY) {
                    let status = NtWriteVirtualMemory(
                        GetCurrentProcess(),
                        addr as *mut _,
                        block.as_ptr().cast(),
                        block.len(),
                        &mut written,
                    );
                    if status.0 < 0 {
                        return Err(E_FAIL.into());
                    }
                } else {
                    WriteProcessMemory(
                        GetCurrentProcess(),
                        addr as *const _,
                        block.as_ptr().cast(),
                        block.len(),
                        Some(&mut written),
                    )?;
                }
            };
            if written != block.len() {
                return Err(E_FAIL.into());
            }
        }
        at = end;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/device/placement_writeback.rs"]
mod tests;
