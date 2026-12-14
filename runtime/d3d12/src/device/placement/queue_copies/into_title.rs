//! Publish host-backed textures the GPU wrote into title memory on their own
//! queue.
//!
//! A placed texture in the title's committed memory has no pages on the GPU.
//! Its writes reached title memory through a readback: the queue copied the
//! image to a readback buffer, and a worker thread re-tiled the texels and
//! stored them, 0.7–0.95 s of every 5 s in ProjectScarlett's world. The queue
//! waited for the worker after every batch that wrote one.
//!
//! Here the queue does it instead, as it scatters a texture with pages: the
//! kernel lays the image out in Xbox order in video memory, and one copy per
//! range takes it to a host buffer over the texture's title memory
//! ([`Target`]). Bytes between the texture's runs are copied in first and
//! kept. Later work on the queue is ordered after it, and other queues wait
//! for the queue's own fence.
use super::*;

mod digest;

/// `TUXBOX_GPU_PUBLICATION=1` publishes on the queue where it can.
pub(in super::super) fn enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_GPU_PUBLICATION").is_ok_and(|value| value == "1"));
    *ENABLED
}

/// A host buffer over title memory: its byte 0 is title address `base`, and
/// it reaches `end`. `base` is the 64 KiB page of a texture's first byte.
#[derive(Clone)]
pub(in super::super) struct Target {
    pub(in super::super) buffer: ID3D12Resource,
    pub(in super::super) base: u64,
    pub(in super::super) end: u64,
}

/// A recorded publication, and what it uses until the GPU has run it.
pub(in super::super) struct Published {
    pub(in super::super) list: ID3D12CommandList,
    /// What the list left in title memory, for the publication worker.
    pub(in super::super) baseline: Option<Baseline>,
    _holds: QueuedCopies,
    _targets: Vec<ID3D12Resource>,
}

/// A copy of the bytes a publication left in each mip's title memory, taken
/// on the queue right after it. Once the queue has run it, their digests
/// become the mips' `previous`, as the CPU publication's baseline does: a
/// later check then uploads only what something else wrote there since. A
/// digest of title memory itself, taken then, could include such a write.
pub(in super::super) struct Baseline {
    buffer: Option<ID3D12Resource>,
    readbacks: Arc<Readbacks>,
    /// Each mip, and where the buffer holds its bytes, or with `chunked` its
    /// chunks' lanes (`digest`).
    mips: Vec<(Arc<Texture>, usize, Range<u64>)>,
    chunked: bool,
}

impl Baseline {
    /// Whether the GPU digested the mips, and only their chunks' lanes come back.
    #[cfg(test)]
    pub(in super::super) fn chunked(&self) -> bool {
        self.chunked
    }

    /// Gives each mip the digest of its copied bytes. The queue has run the
    /// publication.
    pub(in super::super) fn complete(mut self) -> Result<()> {
        let buffer = self.buffer.take().expect("a baseline has its buffer until it completes");
        let end = self.mips.iter().map(|(.., at)| at.end).max().unwrap_or(0);
        let range = D3D12_RANGE { Begin: 0, End: usize::try_from(end).expect("64-bit usize") };
        let mut mapped = core::ptr::null_mut();
        // SAFETY: the readback buffer is live, and the GPU has finished writing the range read.
        unsafe { buffer.Map(0, Some(&range), Some(&mut mapped))? };
        for (texture, level, at) in &self.mips {
            let (start, end) = (
                usize::try_from(at.start).expect("64-bit usize"),
                range.End.min(usize::try_from(at.end).expect("64-bit usize")),
            );
            // SAFETY: the mapping covers `range`, which holds every mip's bytes or lanes.
            let bytes = unsafe { core::slice::from_raw_parts(mapped.cast::<u8>().add(start), end - start) };
            let digest = if self.chunked {
                let lanes: Vec<[u64; 4]> = bytes
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|chunk| core::array::from_fn(|lane| u64::from_le_bytes(chunk.as_chunks::<8>().0[lane])))
                    .collect();
                let source = &texture.mips[*level].source;
                Digest::from_chunks(&lanes, usize::try_from(source.end - source.start).expect("64-bit usize"))
            } else {
                Digest::of(bytes)
            };
            lock(&texture.contents).previous[*level] = Some(digest);
        }
        // SAFETY: mapped above; nothing was written.
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        self.readbacks.put(buffer);
        Ok(())
    }
}

impl Drop for Baseline {
    fn drop(&mut self) {
        // Not completed: the GPU may still write it, so it is not reused.
        if let Some(buffer) = self.buffer.take() {
            core::mem::forget(buffer);
        }
    }
}

/// Readback buffers for baselines, kept for the queue's next publications.
#[derive(Default)]
pub(in super::super) struct Readbacks(Mutex<Vec<(u64, ID3D12Resource)>>);

/// Readback buffers kept.
const KEPT: usize = 8;

impl Readbacks {
    fn take(&self, device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
        let mut kept = lock(&self.0);
        if let Some(at) = kept
            .iter()
            .enumerate()
            .filter(|(_, (size, _))| *size >= bytes)
            .min_by_key(|(_, (size, _))| *size)
            .map(|(at, _)| at)
        {
            return Ok(kept.swap_remove(at).1);
        }
        drop(kept);
        super::super::writeback::readback_buffer(device, bytes.next_power_of_two().max(64 << 10))
    }

    fn put(&self, buffer: ID3D12Resource) {
        // SAFETY: the buffer is live; `GetDesc` only reads it.
        let size = unsafe { buffer.GetDesc() }.Width;
        let mut kept = lock(&self.0);
        if kept.len() >= KEPT {
            // The smallest goes.
            let Some(at) = kept.iter().enumerate().min_by_key(|(_, (size, _))| *size).map(|(at, _)| at) else { return };
            if kept[at].0 >= size {
                return;
            }
            kept.swap_remove(at);
        }
        kept.push((size, buffer));
    }
}

/// Records every one of `textures` going from its image to its title memory,
/// through the buffer `target` gives for it, in order, so the later of two
/// textures over the same bytes wins. `None` when one cannot go this way: a
/// copy queue cannot run the kernel, and a texture needs its whole image and
/// a buffer from its first page over all its bytes. The CPU then publishes
/// them all, keeping their order.
pub(in super::super) fn record(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    scratch: &QueueScratch,
    readbacks: &Arc<Readbacks>,
    textures: &[Arc<Texture>],
    mut target: impl FnMut(&Texture) -> Option<Target>,
) -> Result<Option<Published>> {
    if kind == D3D12_COMMAND_LIST_TYPE_COPY || textures.is_empty() {
        return Ok(None);
    }
    let mut targets = Vec::with_capacity(textures.len());
    let (mut bytes, mut page_span) = (0, 0);
    for texture in textures {
        if texture.residency.first() != 0 {
            return Ok(None);
        }
        let Some(found) = target(texture) else { return Ok(None) };
        let end = texture.address.checked_add(texture.size).ok_or(E_INVALIDARG)?;
        if found.base != texture.address & !u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES - 1) || found.end < end {
            return Ok(None);
        }
        let mut footprints = 0;
        for mip in &texture.mips {
            footprints = next_footprint(footprints, mip.bytes)?.end;
        }
        bytes = bytes.max(footprints);
        let subpage = texture.address - found.base;
        let last = texture.mips.iter().map(|mip| mip.source.end).max().unwrap_or(0);
        page_span = page_span.max(subpage.checked_add(last).ok_or(E_INVALIDARG)?);
        targets.push(found);
    }
    // The GPU digests the mips where every one is within its kernel's reach.
    let kernel = digest::kernel(device).filter(|_| {
        textures.iter().zip(&targets).all(|(texture, found)| {
            let subpage = texture.address - found.base;
            texture.mips.iter().all(|mip| digest::fits(subpage + mip.source.start, mip.source.end - mip.source.start))
        })
    });
    // Each mip's bytes in the baseline, or its chunks' lanes, one after another.
    let mut copied = Vec::new();
    let mut baseline_bytes = 0;
    for texture in textures {
        for (level, mip) in texture.mips.iter().enumerate() {
            let bytes = mip.source.end - mip.source.start;
            let at = if kernel.is_some() {
                let at = baseline_bytes..baseline_bytes + digest::lanes_bytes(bytes);
                baseline_bytes = at.end;
                at
            } else {
                let at = baseline_bytes..baseline_bytes + bytes;
                baseline_bytes = at.end.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into());
                at
            };
            copied.push((texture.clone(), level, at));
        }
    }
    let baseline = readbacks.take(device, baseline_bytes.max(1))?;
    let lanes = match kernel {
        Some(_) => Some(scratch.at_least(device, Slot::Digests, baseline_bytes.max(digest::LANES), true)?),
        None => None,
    };
    let mut holds = QueuedCopies::default();
    let staging = scratch.at_least(device, Slot::Pages, page_span, true)?;
    let recordings = scratch.1.clone();
    let footprints = scratch.at_least(device, Slot::Footprints, bytes, true)?;
    let list = recordings.list(device, kind, &mut holds)?;
    let mut states = States(Vec::new());
    let read_state = D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let mut copies = copied.iter();
    holds.batch = Some(textures.into());
    holds.heaps.reserve(textures.len());
    for (texture, found) in textures.iter().zip(&targets) {
        holds.heaps.extend(texture.held_heaps());
        let subpage = texture.address - found.base;
        let mips = mip_moves(device, texture, subpage, true, false, &mut holds.tables)?;
        scatter_into(
            &list,
            &mut states,
            texture,
            &mips,
            &footprints,
            Some(&staging),
            &found.buffer,
            subpage,
            read_state,
            None,
        )?;
        // What title memory now holds, before a later texture of the batch
        // stores over it.
        if let (Some(kernel), Some(lanes)) = (&kernel, &lanes) {
            let sources = digest_sources(&mips);
            for (move_, (.., at)) in mips.iter().zip(copies.by_ref()) {
                let bytes = move_.mip.source.end - move_.mip.source.start;
                let source = if sources(move_) { &staging } else { &found.buffer };
                states.to(&list, source, read_state);
                states.to(&list, lanes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                kernel.record(&list, source, move_.start, bytes, lanes, at.start);
            }
        } else {
            states.to(&list, &found.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (mip, (.., at)) in texture.mips.iter().zip(copies.by_ref()) {
                // SAFETY: the mip lies inside the buffer (checked above), and `at` inside the baseline.
                unsafe {
                    list.CopyBufferRegion(
                        &baseline,
                        at.start,
                        &found.buffer,
                        subpage + mip.source.start,
                        at.end - at.start,
                    )
                };
            }
        }
    }
    if let Some(lanes) = &lanes {
        states.to(&list, lanes, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: both buffers hold `baseline_bytes`, and the lanes were written above.
        unsafe { list.CopyBufferRegion(&baseline, 0, lanes, 0, baseline_bytes) };
    }
    states.finish(&list);
    let list = close(&list)?;
    holds.scratch = Some(footprints);
    holds.staging = Some(staging);
    holds.lanes = lanes;
    holds.give_back(&recordings);
    let baseline = Some(Baseline {
        buffer: Some(baseline),
        readbacks: readbacks.clone(),
        mips: copied,
        chunked: kernel.is_some(),
    });
    Ok(Some(Published {
        list,
        baseline,
        _holds: holds,
        _targets: targets.into_iter().map(|found| found.buffer).collect(),
    }))
}

/// Whether a mip's bytes are digested from staging, where the scatter left
/// them in video memory, rather than from title memory over the bus: a mip
/// the kernel moved is staged whole, unless a mip copied run by run after the
/// staged copy back shares bytes with it.
fn digest_sources<'m>(mips: &'m [MipMove<'_>]) -> impl Fn(&MipMove<'_>) -> bool + 'm {
    let range = |mip: &MipMove<'_>| mip.start..mip.start + (mip.mip.source.end - mip.mip.source.start);
    move |mip| {
        let own = range(mip);
        matches!(mip.way, Move::Kernel(_))
            && !mips.iter().any(|other| {
                let theirs = range(other);
                matches!(other.way, Move::Copies(_)) && theirs.start < own.end && own.start < theirs.end
            })
    }
}

/// Publications the GPU may still be running on one queue, each with the
/// value of the queue's fence that follows it.
#[derive(Default)]
pub(in super::super) struct InFlight(Mutex<Vec<(u64, Published)>>);

impl InFlight {
    /// Keeps `published` until the queue's fence reaches `tick`.
    pub(in super::super) fn keep(&self, tick: u64, published: Published) {
        lock(&self.0).push((tick, published));
    }

    /// Lets go of those the queue's fence, now at `completed`, has passed.
    pub(in super::super) fn retire(&self, completed: u64) {
        let done: Vec<_> = {
            let mut kept = lock(&self.0);
            kept.extract_if(.., |(tick, _)| *tick <= completed).collect()
        };
        // Dropped outside the lock: recordings go back to their queue.
        drop(done);
    }
}

/// Title memory imported for publication, kept between batches: making an
/// import pins its pages and costs a driver call, and the title writes the
/// same render targets every frame. Each import starts at a texture's first
/// 64 KiB page. The least recently used go once they reach `BUDGET` bytes.
#[derive(Default)]
pub(in super::super) struct Targets(Mutex<TargetCache>);

#[derive(Default)]
struct TargetCache {
    /// By first page: where it ends, the buffer, and when it was last used.
    imports: BTreeMap<u64, (u64, ID3D12Resource, u64)>,
    /// First pages whose import failed, not tried again.
    refused: HashSet<u64>,
    bytes: u64,
    clock: u64,
}

/// Title memory imported for publication on one queue.
const BUDGET: u64 = 2 << 30;
/// First pages remembered as refused.
const REFUSED: usize = 4096;

impl Targets {
    /// A buffer from `base` over at least `end`, made by `make` unless one is
    /// kept. `None` when `make` failed for `base` before.
    fn get(&self, base: u64, end: u64, make: impl FnOnce(u64, u64) -> Result<ID3D12Resource>) -> Option<Target> {
        let mut cache = lock(&self.0);
        cache.clock += 1;
        let now = cache.clock;
        if let Some((kept, buffer, used)) = cache.imports.get_mut(&base).filter(|(kept, ..)| *kept >= end) {
            *used = now;
            return Some(Target { buffer: buffer.clone(), base, end: *kept });
        }
        if cache.refused.contains(&base) {
            return None;
        }
        let Ok(buffer) = make(base, end) else {
            if cache.refused.len() >= REFUSED {
                cache.refused.clear();
            }
            cache.refused.insert(base);
            return None;
        };
        if let Some((old, ..)) = cache.imports.insert(base, (end, buffer.clone(), now)) {
            cache.bytes -= old - base;
        }
        cache.bytes += end - base;
        // A batch in flight holds the buffers it uses (`Published`).
        while cache.bytes > BUDGET {
            let Some((&oldest, _)) = cache.imports.iter().min_by_key(|(_, (.., used))| *used) else { break };
            if let Some((gone, ..)) = cache.imports.remove(&oldest) {
                cache.bytes -= gone - oldest;
            }
        }
        Some(Target { buffer, base, end })
    }
}

/// Whether every page of `range` is committed read-write memory: where the
/// CPU publication stores, and not a page a deferred texture closed.
fn writable(range: Range<u64>) -> bool {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery};
    let mut at = range.start;
    while at < range.end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery probes any address and fills a local structure.
        if unsafe { VirtualQuery(Some(at as *const _), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0
            || info.State != MEM_COMMIT
            || info.Protect != PAGE_READWRITE
        {
            return false;
        }
        at = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
    }
    true
}

/// Records the publication of a batch's `textures` on its queue, all or none
/// (see [`record`]), and leaves their records as the CPU publication would.
pub(in super::super) fn publish(
    device: &crate::device::Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    access: &super::super::publication::QueueAccess,
    textures: &[Arc<Texture>],
) -> Result<Option<Published>> {
    // A host whose GPU reads a copy of title memory would store into the copy.
    let mirrored = || crate::device::host_profile::needs_mirror(crate::device::host_profile::section_import(device));
    if !enabled() || textures.is_empty() || mirrored() {
        return Ok(None);
    }
    let tile = u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
    let published =
        record(&device.native, kind, &access.title_scratch, &access.title_readbacks, textures, |texture| {
            // Remapped pages and deferred textures keep their own way.
            if texture.mapped_pages().is_some() || texture.has_page_table() || texture.deferred.load(Ordering::Acquire)
            {
                return None;
            }
            let end = texture.address.checked_add(texture.size)?;
            if !writable(texture.address..end) {
                return None;
            }
            let base = texture.address & !(tile - 1);
            access
                .title_targets
                .get(base, end.next_multiple_of(tile), |base, end| crate::device::heap::title_buffer(device, base, end))
        })?;
    if published.is_some() {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&FIRST, || "published a guest-backed placed texture on its queue".into());
        published_on_queue(textures);
    }
    Ok(published)
}

/// What the CPU publication does once it has stored (`Texture::note_written`),
/// at recording: the GPU's stores reach no watch, so every image over these
/// bytes is told. A texture no other of the batch lands on then holds what its
/// title memory will, and keeps its record, as a scattered image does
/// (`sole_lander`). Its digests describe bytes that are no longer there.
pub(in super::super) fn published_on_queue(textures: &[Arc<Texture>]) {
    for texture in textures {
        tracking::note(texture.address, texture.size);
        let mut contents = lock(&texture.contents);
        contents.previous.iter_mut().for_each(|digest| *digest = None);
        contents.published.iter_mut().for_each(|digest| *digest = None);
    }
    for texture in textures {
        let pages = super::super::lazy::pages_of(&texture.range());
        let alone = textures.iter().filter(|other| !Arc::ptr_eq(other, texture)).all(|other| {
            let theirs = super::super::lazy::pages_of(&other.range());
            theirs.end <= pages.start || pages.end <= theirs.start
        });
        match texture.watch.get() {
            Some(Some(watch)) if alone => {
                watch.rearm();
            }
            _ => texture.noted.store(true, Ordering::Release),
        }
    }
}
