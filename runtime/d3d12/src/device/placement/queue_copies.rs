//! Move between Xbox page order and native image footprints on the guest queue.
use super::*;
use crate::commands::page_mapping::PendingBindings;
use std::collections::{HashMap, HashSet};
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// The bitmap bits gating each candidate writer's scatter, by native address
/// (`heap_writes::gates`).
pub(super) type Gates = std::collections::HashMap<usize, Vec<super::heap_writes::Gate>>;

mod detile;
pub(super) mod into_title;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    tiled: u64,
    linear: u64,
    bytes: u64,
}

fn runs(
    tiled: Range<u64>,
    linear: Range<u64>,
    walk: impl FnOnce(&mut dyn FnMut(Range<usize>, Range<usize>) -> Result<()>) -> Result<()>,
    mut emit: impl FnMut(Run),
) -> Result<()> {
    let mut last: Option<Run> = None;
    walk(&mut |src, dst| {
        if src.is_empty()
            || src.len() != dst.len()
            || src.end as u64 > tiled.end - tiled.start
            || dst.end as u64 > linear.end - linear.start
        {
            return Err(windows::core::Error::from_hresult(E_INVALIDARG));
        }
        let run = Run {
            tiled: tiled.start + src.start as u64,
            linear: linear.start + dst.start as u64,
            bytes: src.len() as u64,
        };
        if let Some(prev) = last.as_mut()
            && prev.tiled + prev.bytes == run.tiled
            && prev.linear + prev.bytes == run.linear
        {
            prev.bytes += run.bytes;
        } else if let Some(finished) = last.replace(run) {
            emit(finished);
        }
        Ok(())
    })?;
    if let Some(run) = last {
        emit(run);
    }
    Ok(())
}

/// The recorded copies of one batch, and what they use until the GPU has run
/// them: the owner drops this once their fence has passed.
#[derive(Default)]
pub(super) struct QueuedCopies {
    pub(super) before: Vec<ID3D12CommandList>,
    pub(super) after: Vec<ID3D12CommandList>,
    /// The allocators and lists recorded, given back to their queue's
    /// `Recordings` when these copies are dropped, if they recorded fully.
    recordings: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    spares: Option<Arc<Recordings>>,
    textures: Vec<(Arc<Texture>, residency::Held)>,
    scratch: Option<ID3D12Resource>,
    staging: Option<ID3D12Resource>,
    tables: Vec<(detile::Kernel, Arc<detile::Table>)>,
    /// The images these copies write or read (`queue_use::held_images`).
    pub(super) moved: Vec<usize>,
}

impl QueuedCopies {
    /// Gives the recordings back to `recordings` when these copies are
    /// dropped, which their owner does once their fence has passed.
    fn give_back(&mut self, recordings: &Arc<Recordings>) {
        self.spares = Some(recordings.clone());
    }
}

impl Drop for QueuedCopies {
    fn drop(&mut self) {
        if let Some(spares) = self.spares.take() {
            let now = std::time::Instant::now();
            for recording in self.recordings.drain(..) {
                spares.0.put(recording, 1, now);
            }
        }
    }
}

/// A queue's allocators and lists, for its later batches. Each batch made
/// new ones for its publication, gather and scatter: ~0.3 ms each in
/// vkd3d-proton (run 362).
#[derive(Default)]
pub(crate) struct Recordings(super::spares::Spares<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>);

impl Recordings {
    /// A list open for recording, from a recording given back or a new one,
    /// kept by `copies`.
    fn list(
        &self,
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        copies: &mut QueuedCopies,
    ) -> Result<ID3D12GraphicsCommandList> {
        let spare = self.0.take(1, std::time::Instant::now()).and_then(|(parts, _)| writeback::reopen(parts));
        let (allocator, list) = match spare {
            Some(parts) => parts,
            None => writeback::recording(device, kind)?,
        };
        copies.recordings.push((allocator, list.clone()));
        Ok(list)
    }
}

/// Each queue keeps one scratch buffer for every batch it runs. A batch's
/// copies sit between two gates of its queue (`queue_use`), so the batches of
/// one queue never use it at once; and each texture's mips pass through it in
/// turn, so it holds the largest texture rather than a whole batch. One
/// buffer per batch, sized to all its textures, let batches waiting behind
/// label waits hold gigabytes until the driver ran out of memory. The queue's
/// copy worker shares it, to record a gather after a label wait.
///
/// A second buffer holds a copy of a scattered texture's pages (`Slot::Pages`).
/// The queue's spare recordings go with them.
#[derive(Clone, Default)]
pub(crate) struct QueueScratch(Arc<Mutex<[Option<ID3D12Resource>; 2]>>, Arc<Recordings>);

/// Which of a queue's scratch buffers.
#[derive(Clone, Copy)]
enum Slot {
    /// The image's mips, each at its linear footprint.
    Footprints = 0,
    /// A scattered image's pages in Xbox order, at their offsets in the queue backing.
    Pages = 1,
}

/// Page ranges sorted, with overlapping and adjacent ranges joined. Packed
/// mips can share bytes, and one copy of each byte keeps the copies apart.
fn merged(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_by_key(|range| range.start);
    let mut joined: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges.into_iter().filter(|range| !range.is_empty()) {
        match joined.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => joined.push(range),
        }
    }
    joined
}

/// Scratch grows in steps of this size.
const SCRATCH_STEP: u64 = 16 << 20;

fn width(buffer: &ID3D12Resource) -> u64 {
    // SAFETY: the resource is live; the call only reads its description.
    unsafe { buffer.GetDesc() }.Width
}

impl QueueScratch {
    /// The queue's buffer, made larger first when it cannot hold `bytes`.
    fn at_least(&self, device: &ID3D12Device, which: Slot, bytes: u64, unordered: bool) -> Result<ID3D12Resource> {
        let mut slots = lock(&self.0);
        let slot = &mut slots[which as usize];
        if let Some(buffer) = slot.as_ref().filter(|buffer| width(buffer) >= bytes) {
            return Ok(buffer.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.checked_next_multiple_of(SCRATCH_STEP).ok_or(E_OUTOFMEMORY)?,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if unordered { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        // Batches already recorded keep the smaller buffer alive.
        let buffer = charged_buffer(device, crate::device::charges::Category::Staging, &desc)?;
        *slot = Some(buffer.clone());
        Ok(buffer)
    }
}

/// Buffer states inside one recording. Every buffer starts the list in the
/// common state, and is returned to it at the end.
struct States(Vec<(ID3D12Resource, D3D12_RESOURCE_STATES)>);

impl States {
    fn to(&mut self, list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource, state: D3D12_RESOURCE_STATES) {
        let at = match self.0.iter().position(|(known, _)| known.as_raw() == resource.as_raw()) {
            Some(at) => at,
            None => {
                self.0.push((resource.clone(), D3D12_RESOURCE_STATE_COMMON));
                self.0.len() - 1
            }
        };
        let before = self.0[at].1;
        if before != state {
            barrier(list, resource, before, state);
            self.0[at].1 = state;
        }
    }

    fn finish(mut self, list: &ID3D12GraphicsCommandList) {
        for (resource, state) in std::mem::take(&mut self.0) {
            if state != D3D12_RESOURCE_STATE_COMMON {
                barrier(list, &resource, state, D3D12_RESOURCE_STATE_COMMON);
            }
        }
    }
}

fn barrier(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    // SAFETY: the list is open, and the barrier names a live buffer in the
    // state this recording left it in.
    unsafe { list.ResourceBarrier(std::slice::from_ref(&barrier)) };
    // SAFETY: the union holds the transition written above; its resource
    // reference is released once, after the call.
    unsafe {
        let mut transition = ManuallyDrop::take(&mut barrier.Anonymous.Transition);
        ManuallyDrop::drop(&mut transition.pResource);
    }
}

fn close(list: &ID3D12GraphicsCommandList) -> Result<ID3D12CommandList> {
    // SAFETY: this is our private recording, closed exactly once.
    unsafe { list.Close()? };
    list.cast()
}

fn next_footprint(end: u64, bytes: u64) -> Result<Range<u64>> {
    let start = end.checked_next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into()).ok_or(E_OUTOFMEMORY)?;
    Ok(start..start.checked_add(bytes).ok_or(E_OUTOFMEMORY)?)
}

/// What a queue-backed image's last gather saw: `gpu_writes`' counter, the
/// tiles that had memory, and the host page the GPU read under each of the
/// image's pages, with XMem's watch over them.
pub(super) struct Gathered {
    seen: u64,
    tiles: u32,
    /// `None` is a null tile.
    pages: Vec<Option<u64>>,
    /// One watch per run of adjacent host pages.
    watches: Vec<tracking::Watch>,
    /// The generations of the page tables, queued remaps and GPU writes at
    /// which the image was last found unchanged (`unchanged`).
    checked: Option<((u64, u64), u64)>,
    /// A scatter of the image was recorded since: it gathers again. The
    /// record stays for its watches, which the next gather takes over when
    /// the pages are the same rather than ending them and asking XMem anew.
    stale: bool,
}

/// `TUXBOX_GATHER_ALWAYS=1` gathers every image every batch, as before.
fn gather_always() -> bool {
    static ALWAYS: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_GATHER_ALWAYS").as_deref() == Ok("1"));
    *ALWAYS
}

/// The host page the GPU reads under each of the image's pages. The image's
/// own address can keep a CPU view of other pages: a queue page mapping
/// changes only what the GPU sees there (#656).
pub(super) fn gpu_hosts(texture: &Texture) -> Option<Vec<Option<u64>>> {
    let offset = texture.queue_offset() + texture.range().start % 65536;
    texture.queue_mapping()?.page_hosts(offset..offset + texture.size).ok()
}

/// The runs of adjacent host pages among `pages`; null tiles have none.
fn host_runs(pages: &[Option<u64>]) -> Vec<Range<u64>> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for &host in pages.iter().flatten() {
        match runs.last_mut() {
            Some(run) if run.end == host => run.end += 65536,
            _ => runs.push(host..host + 65536),
        }
    }
    runs
}

/// Watch each run of adjacent host pages, or nothing if XMem cannot.
fn watch_pages(pages: &[Option<u64>]) -> Option<Vec<tracking::Watch>> {
    host_runs(pages).into_iter().map(|run| tracking::Watch::new(run.start, run.end - run.start)).collect()
}

/// Whether an image still holds its pages' bytes from its last gather, with
/// no queued remap over them (`pending`). Nothing may have changed them
/// since: the GPU still reads the same host pages, no CPU write or mapping
/// change reached them (XMem's watch says so, `Held` meaning only that the
/// GPU could write them), no GPU write the provider recorded over the range,
/// and no mip given memory since. A scatter of another image over the same
/// pages notes its range to XMem.
///
/// Every batch asks this of each image it binds, about a thousand in
/// ProjectScarlett's world, so the answers about pages, remaps and GPU
/// writes are kept with the generations they were found at. The watches and
/// the tiles are asked every time.
/// `counter` is this batch's `gpu_writes::begin()`: once no GPU write is found
/// up to it, the next check looks no further back.
fn unchanged(texture: &Texture, pending: &PendingBindings, counter: u64) -> bool {
    let mut gathered = lock(&texture.gathered);
    let Some(last) = gathered.as_mut().filter(|last| !last.stale) else { return false };
    if !last.watches.iter().all(|watch| matches!(watch.state(), tracking::State::Clean | tracking::State::Held))
        || last.tiles != texture.residency.backed_tiles()
    {
        return false;
    }
    // Read before the checks: a change during them moves a generation on.
    let now = (crate::commands::page_mapping::generations(), gpu_writes::generation());
    if last.checked == Some(now) {
        return true;
    }
    let same = !pending.touches(&texture.range())
        && gpu_hosts(texture).is_some_and(|pages| pages == last.pages)
        && !gpu_writes::written_any_since_moving(core::slice::from_ref(&texture.range()), &mut last.seen, counter);
    if same {
        last.checked = Some(now);
    }
    same
}

/// Arm the watches before the GPU reads the pages: a write after this is seen.
fn note_gather(texture: &Texture, seen: u64) {
    let mut gathered = lock(&texture.gathered);
    let last = gathered.take();
    let Some(pages) = gpu_hosts(texture) else {
        return;
    };
    let watches = match last {
        Some(last) if last.pages == pages => Some(last.watches),
        _ => watch_pages(&pages),
    };
    let Some(watches) = watches else {
        return;
    };
    for watch in &watches {
        watch.arm_for_gather();
    }
    *gathered =
        Some(Gathered { seen, tiles: texture.residency.backed_tiles(), pages, watches, checked: None, stale: false });
}

/// How many of a batch's scattered images land on each host page, each image
/// once however many of its pages share one.
pub(super) fn landing_counts<'a>(landers: impl IntoIterator<Item = &'a [Option<u64>]>) -> HashMap<u64, u32> {
    let mut counts = HashMap::new();
    for pages in landers {
        let own: HashSet<u64> = pages.iter().flatten().copied().collect();
        for page in own {
            *counts.entry(page).or_insert(0) += 1;
        }
    }
    counts
}

/// Whether an image over `pages` (`None` if unknown) has a page another
/// publication of the batch lands on. `own` says whether it is published
/// itself: its own landing leaves the pages holding what the image does,
/// except at a null page, where the store is dropped.
pub(super) fn landed_on(landing: &HashMap<u64, u32>, pages: Option<&[Option<u64>]>, own: bool) -> bool {
    let Some(pages) = pages else { return !landing.is_empty() };
    pages.iter().any(|page| match page {
        None => own,
        Some(page) => landing.get(page).is_some_and(|&count| count > u32::from(own)),
    })
}

/// Whether a scattered image's pages hold what it does once its scatter has
/// landed: every page is backed, and no other scatter of the batch lands on
/// one (`landing_counts`).
pub(super) fn sole_lander(counts: &HashMap<u64, u32>, pages: &[Option<u64>]) -> bool {
    !pages.is_empty() && pages.iter().all(|page| page.is_some_and(|page| counts.get(&page) == Some(&1)))
}

/// What one image of a batch needs (see `moves`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Moves {
    /// Its pages to the image, before the batch.
    pub(super) gather: bool,
    /// The image to its pages, after the batch.
    pub(super) after: bool,
    /// The image to its pages, before any gather: its publication.
    pub(super) before: bool,
}

/// What is known about one image of a batch.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Seen {
    /// The batch binds it, rather than only publishing it.
    pub(super) read: bool,
    /// The batch may write it.
    pub(super) writes: bool,
    /// Its pages still hold what it last gathered (`unchanged`).
    pub(super) fresh: bool,
    /// It is ahead of its pages and their current copy (`ahead`).
    pub(super) current: bool,
    /// A publication in this batch lands on one of its pages.
    pub(super) touched: bool,
    /// It is published in this batch.
    pub(super) published: bool,
}

/// Without deferral a writer gathers and scatters every time. With it, a
/// writer leaves its pages behind (`ahead`), and an image ahead of them never
/// gathers: its pages are older than it.
pub(super) fn moves(seen: Seen, defer: bool) -> Moves {
    let after = seen.writes && !defer;
    Moves {
        gather: seen.read && !seen.current && (!seen.fresh || seen.touched || after),
        after,
        before: seen.published,
    }
}

/// What a batch's copies do about images ahead of their pages.
pub(super) struct Deferral<'a> {
    /// Images to publish before the gathers, in order.
    pub(super) publish: &'a [Arc<Texture>],
    /// Reads that are their pages' current copy, by `ahead::key`.
    pub(super) current: &'a HashSet<usize>,
    /// Whether writers leave their scatter to a later publication.
    pub(super) defer: bool,
}

/// How one mip moves between its pages and its footprint in scratch.
enum Move {
    Kernel((detile::Kernel, Arc<detile::Table>)),
    Copies(Vec<Run>),
}

/// How one mip of a texture moves between its pages and scratch.
struct MipMove<'t> {
    level: usize,
    mip: &'t Mip,
    /// Where the mip's linear footprint lies in scratch.
    footprint: Range<u64>,
    /// Where the mip starts in the pages.
    start: u64,
    way: Move,
}

/// How each mip of `texture` moves, with its plane at `subpage` in its pages.
/// A kernel's tables go to `tables`, to be held until the GPU has run it.
fn mip_moves<'t>(
    device: &ID3D12Device,
    texture: &'t Texture,
    subpage: u64,
    dispatches: bool,
    gated: bool,
    tables: &mut Vec<(detile::Kernel, Arc<detile::Table>)>,
) -> Result<Vec<MipMove<'t>>> {
    let mut mips = Vec::with_capacity(texture.mips.len());
    let mut end = 0;
    for (level, mip) in texture.mips.iter().enumerate() {
        let footprint = next_footprint(end, mip.bytes)?;
        end = footprint.end;
        let start = subpage.checked_add(mip.source.start).ok_or(E_INVALIDARG)?;
        let limit = subpage.checked_add(mip.source.end).ok_or(E_INVALIDARG)?;
        let collect = || -> Result<Vec<Run>> {
            let mut found = Vec::new();
            runs(
                start..limit,
                footprint.clone(),
                |visit| texture.layout_runs(level, visit),
                |run| {
                    found.push(run);
                },
            )?;
            Ok(found)
        };
        let kernel = if dispatches {
            detile::prepare(device, texture, level, gated, || {
                // The table holds offsets from the mip's first byte in both layouts.
                Ok(collect()?
                    .into_iter()
                    .map(|run| Run { tiled: run.tiled - start, linear: run.linear - footprint.start, bytes: run.bytes })
                    .collect())
            })?
        } else {
            None
        };
        let way = match kernel {
            Some(kernel) => {
                tables.push(kernel.clone());
                Move::Kernel(kernel)
            }
            None => Move::Copies(collect()?),
        };
        mips.push(MipMove { level, mip, footprint, start, way });
    }
    Ok(mips)
}

/// Copies mip `level` of `texture` between its image and `scratch`, where
/// its linear footprint lies at `footprint`.
fn image_copy(
    list: &ID3D12GraphicsCommandList,
    scratch: &ID3D12Resource,
    texture: &Texture,
    level: usize,
    footprint: &Range<u64>,
    mip: &Mip,
    to_image: bool,
) {
    let mut linear = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(scratch.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: footprint.start, ..mip.footprint },
        },
    };
    let mut image = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(texture.native.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: u32::try_from(level).expect("subresource index") },
    };
    // SAFETY: both union tags describe the active fields; the recordings
    // retain the native resource and its backing heaps through completion.
    unsafe {
        if to_image {
            list.CopyTextureRegion(&image, 0, 0, 0, &linear, None);
        } else {
            list.CopyTextureRegion(&linear, 0, 0, 0, &image, None);
        }
        ManuallyDrop::drop(&mut image.pResource);
        ManuallyDrop::drop(&mut linear.pResource);
    }
}

/// Records `texture`'s image going to `raw`, its pages, where its plane
/// starts at `subpage`: through `scratch`, and through `staging` for the
/// mips the kernel moves. `staging` holds at least as many bytes as the
/// texture's pages in `raw`. A gated move runs once per gate.
#[allow(clippy::too_many_arguments)]
fn scatter_into(
    scatter: &ID3D12GraphicsCommandList,
    scatter_states: &mut States,
    texture: &Texture,
    mips: &[MipMove<'_>],
    scratch: &ID3D12Resource,
    staging: Option<&ID3D12Resource>,
    raw: &ID3D12Resource,
    subpage: u64,
    read_state: D3D12_RESOURCE_STATES,
    gated: Option<&[super::heap_writes::Gate]>,
) -> Result<()> {
    // The image to scratch, then scratch to the pages.
    scatter_states.to(scatter, scratch, D3D12_RESOURCE_STATE_COPY_DEST);
    for MipMove { level, mip, footprint, .. } in mips {
        image_copy(scatter, scratch, texture, *level, footprint, mip, false);
    }
    scatter_states.to(scatter, scratch, read_state);
    // The kernel's stores land in a copy of the pages in video
    // memory, which goes back in one copy per range. The pages are
    // usually host memory over the bus, where the kernel's stores
    // ran at a tenth of a plain copy's speed or less. The copy
    // first takes the pages' bytes, so those between runs are kept.
    let staged = merged(
        mips.iter()
            .filter(|mip| matches!(mip.way, Move::Kernel(_)))
            .map(|mip| mip.start..mip.start + (mip.mip.source.end - mip.mip.source.start))
            .collect(),
    );
    let pages = match staging.filter(|_| !staged.is_empty()) {
        Some(staging) => {
            scatter_states.to(scatter, raw, D3D12_RESOURCE_STATE_COPY_SOURCE);
            scatter_states.to(scatter, staging, D3D12_RESOURCE_STATE_COPY_DEST);
            for range in &staged {
                // SAFETY: the range lies inside the texture's pages, and staging was sized to them.
                unsafe { scatter.CopyBufferRegion(staging, range.start, raw, range.start, range.end - range.start) };
            }
            staging
        }
        None => raw,
    };
    for MipMove { mip, footprint, start, way, .. } in mips {
        if let Move::Kernel(kernel) = way {
            let pitch = mip.footprint.Footprint.RowPitch;
            scatter_states.to(scatter, pages, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let to = (pages, subpage, *start);
            let from = (scratch, footprint.start, pitch);
            match gated {
                // Once per list whose bitmap could name it: a second
                // move writes the same bytes again.
                Some(gates) => {
                    for gate in gates {
                        detile::record(scatter, kernel, to, from, false, Some((&gate.bitmap, gate.bit)))?;
                    }
                }
                None => detile::record(scatter, kernel, to, from, false, None)?,
            }
        }
    }
    if pages.as_raw() != raw.as_raw() {
        scatter_states.to(scatter, pages, D3D12_RESOURCE_STATE_COPY_SOURCE);
        scatter_states.to(scatter, raw, D3D12_RESOURCE_STATE_COPY_DEST);
        for range in &staged {
            // SAFETY: as for the copy into staging, the other way.
            unsafe { scatter.CopyBufferRegion(raw, range.start, pages, range.start, range.end - range.start) };
        }
    }
    // After the staged copy back, which would otherwise restore
    // the old bytes of a packed mip these runs share pages with.
    for MipMove { way, .. } in mips {
        if let Move::Copies(found) = way {
            scatter_states.to(scatter, raw, D3D12_RESOURCE_STATE_COPY_DEST);
            for run in found {
                // SAFETY: the reverse copy uses the same run, excluding tile and row padding.
                unsafe { scatter.CopyBufferRegion(raw, run.tiled, scratch, run.linear, run.bytes) };
            }
        }
    }
    Ok(())
}

impl QueuedCopies {
    pub(super) fn record(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        scratch: &QueueScratch,
        reads: &[Arc<Texture>],
        writes: &[Arc<Texture>],
        gates: &Gates,
        may_skip: Option<&PendingBindings>,
        deferral: &Deferral<'_>,
        tally: &mut crate::submit_profile::Tally,
    ) -> Result<Self> {
        let mut holds = Self::default();
        if reads.is_empty() && deferral.publish.is_empty() {
            return Ok(holds);
        }
        let dispatches = kind != D3D12_COMMAND_LIST_TYPE_COPY;
        let writers: HashSet<_> = writes.iter().map(Arc::as_ptr).collect();
        let published: HashSet<_> = deferral.publish.iter().map(Arc::as_ptr).collect();
        // Published images the batch does not bind move too.
        let read_count = reads.len();
        let reads: Vec<Arc<Texture>> = reads
            .iter()
            .chain(deferral.publish.iter().filter(|t| !reads.iter().any(|r| Arc::ptr_eq(r, t))))
            .cloned()
            .collect();
        let reads = &reads[..];
        let may_skip = may_skip.filter(|_| !gather_always());
        let begin = tally.begin();
        if may_skip.is_some() && reads.iter().any(|texture| lock(&texture.gathered).as_ref().is_some_and(|g| !g.stale))
        {
            // XMem's marks of CPU writes arrive with a scan.
            tracking::scan_since(tracking::arrival());
        }
        // Use one fence snapshot for this recording. A completion seen later
        // keeps overlapping textures eligible for a new gather.
        let seen = gpu_writes::begin();
        // A queued remap changes only the images over its pages.
        // A queued remap changes only the images over its pages.
        let fresh: Vec<bool> =
            reads.iter().map(|texture| may_skip.is_some_and(|pending| unchanged(texture, pending, seen))).collect();
        tally.add(begin, crate::submit_profile::Step::RecordFresh, reads.len() as u64, 0);
        let begin = tally.begin();
        // A publication lands on pages other images may have gathered.
        let published_pages: Vec<Vec<Option<u64>>> = deferral.publish.iter().filter_map(|t| gpu_hosts(t)).collect();
        let landing = landing_counts(published_pages.iter().map(Vec::as_slice));
        let plan: Vec<Moves> = reads
            .iter()
            .zip(&fresh)
            .enumerate()
            .map(|(index, (texture, &fresh))| {
                let seen = Seen {
                    read: index < read_count,
                    writes: writers.contains(&Arc::as_ptr(texture)),
                    fresh,
                    current: deferral.current.contains(&super::ahead::key(texture)),
                    touched: !landing.is_empty()
                        && landed_on(
                            &landing,
                            gpu_hosts(texture).as_deref(),
                            published.contains(&Arc::as_ptr(texture)),
                        ),
                    published: published.contains(&Arc::as_ptr(texture)),
                };
                moves(seen, deferral.defer)
            })
            .collect();
        tally.add(begin, crate::submit_profile::Step::RecordMoves, reads.len() as u64, 0);
        // Each texture moves through scratch on its own: size it to the largest.
        let (mut bytes, mut page_span) = (0, 0);
        for (texture, moves) in reads.iter().zip(&plan) {
            let writes = moves.after || moves.before;
            if !moves.gather && !writes {
                continue;
            }
            // A writeback may only scatter mips for which the host image has storage.
            if texture.residency.first() != 0 {
                return Err(E_OUTOFMEMORY.into());
            }
            let mut end = 0;
            for mip in &texture.mips {
                end = next_footprint(end, mip.bytes)?.end;
            }
            bytes = bytes.max(end);
            if writes && dispatches {
                let subpage =
                    texture.queue_offset() + texture.address % u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
                let last = texture.mips.iter().map(|mip| mip.source.end).max().unwrap_or(0);
                page_span = page_span.max(subpage.checked_add(last).ok_or(E_INVALIDARG)?);
            }
        }
        if bytes == 0 {
            holds.textures = reads.iter().map(|texture| (texture.clone(), texture.hold())).collect();
            return Ok(holds);
        }
        let staging = (page_span != 0).then(|| scratch.at_least(device, Slot::Pages, page_span, true)).transpose()?;
        let recordings = scratch.1.clone();
        let scratch = scratch.at_least(device, Slot::Footprints, bytes, dispatches)?;
        let mut recording = || recordings.list(device, kind, &mut holds);
        let publication = (!deferral.publish.is_empty()).then(&mut recording).transpose()?;
        let gather = recording()?;
        let scatter = plan.iter().any(|moves| moves.after).then(&mut recording).transpose()?;
        // Images whose scatter or publication this batch records, over which pages.
        let mut scattered: Vec<(&Arc<Texture>, Vec<Option<u64>>)> = Vec::new();
        let (mut gather_states, mut scatter_states) = (States(Vec::new()), States(Vec::new()));
        let mut publication_states = States(Vec::new());
        // A copy queue's barriers name copy states only.
        let read_state = if dispatches {
            D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        for (texture, moves) in reads.iter().zip(&plan) {
            let raw = texture.queue_backing().ok_or(E_INVALIDARG)?;
            let subpage = texture.queue_offset() + texture.address % u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
            // Only a writer the batch may not have written is gated. A
            // publication is not: its batch's bitmaps are gone, and its image
            // is its pages' current copy.
            let gated = if moves.after && !moves.before { gates.get(&texture.native.as_raw().addr()) } else { None };
            holds.textures.push((texture.clone(), texture.hold()));
            if !moves.gather && !moves.after && !moves.before {
                continue;
            }
            holds.moved.push(texture.native.as_raw().addr());
            let mips = mip_moves(device, texture, subpage, dispatches, gated.is_some(), &mut holds.tables)?;
            if moves.gather {
                // Pages to scratch, then scratch to the image. Reads of the
                // pages promote from the common state; scratch is ours.
                for MipMove { mip, footprint, start, way, .. } in &mips {
                    let pitch = mip.footprint.Footprint.RowPitch;
                    match way {
                        Move::Kernel(kernel) => {
                            gather_states.to(&gather, &scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                            detile::record(
                                &gather,
                                kernel,
                                (raw, subpage, *start),
                                (&scratch, footprint.start, pitch),
                                true,
                                None,
                            )?;
                        }
                        Move::Copies(found) => {
                            gather_states.to(&gather, &scratch, D3D12_RESOURCE_STATE_COPY_DEST);
                            for run in found {
                                // SAFETY: the checked mip ranges lie inside the raw buffer and scratch footprint.
                                unsafe { gather.CopyBufferRegion(&scratch, run.linear, raw, run.tiled, run.bytes) };
                            }
                        }
                    }
                }
                gather_states.to(&gather, &scratch, D3D12_RESOURCE_STATE_COPY_SOURCE);
                for MipMove { level, mip, footprint, .. } in &mips {
                    image_copy(&gather, &scratch, texture, *level, footprint, mip, true);
                }
                note_gather(texture, seen);
            }
            for (scatter, scatter_states) in [
                (publication.as_ref().filter(|_| moves.before), &mut publication_states),
                (scatter.as_ref().filter(|_| moves.after), &mut scatter_states),
            ] {
                let Some(scatter) = scatter else { continue };
                let gates = gated.map(Vec::as_slice);
                scatter_into(
                    scatter,
                    scatter_states,
                    texture,
                    &mips,
                    &scratch,
                    staging.as_ref(),
                    raw,
                    subpage,
                    read_state,
                    gates,
                )?;
                // Other images over these pages, at this address or another,
                // must gather again. A queue mapping can put the pages the GPU
                // wrote at other host addresses than the image's own, so mark
                // those too.
                tracking::note(texture.address, texture.size);
                for run in gpu_hosts(texture).as_deref().map(host_runs).unwrap_or_default() {
                    tracking::note(run.start, run.end - run.start);
                }
                // So must this one: a store to a null page is dropped, which
                // leaves the image holding bytes its pages do not. One whose
                // pages are all its own takes its record back below.
                if let Some(last) = lock(&texture.gathered).as_mut() {
                    last.stale = true;
                }
            }
            if (moves.before || moves.after)
                && let Some(pages) = gpu_hosts(texture)
            {
                scattered.push((texture, pages));
            }
        }
        // An image whose scatter alone lands on its pages, all backed, leaves
        // them holding what it does: it need not gather them back. Its own
        // note marked its watches; arm them again past it. This comes after
        // every note of the batch, so another image's still counts.
        let counts = landing_counts(scattered.iter().map(|(_, pages)| pages.as_slice()));
        for (texture, pages) in &scattered {
            if !sole_lander(&counts, pages) {
                continue;
            }
            if let Some(last) = lock(&texture.gathered).as_mut().filter(|last| last.pages == *pages) {
                for watch in &last.watches {
                    watch.arm_for_gather();
                }
                last.checked = None;
                last.stale = false;
            }
        }
        gather_states.finish(&gather);
        if let Some(publication) = publication {
            publication_states.finish(&publication);
            holds.before.push(close(&publication)?);
        }
        holds.before.push(close(&gather)?);
        if let Some(scatter) = scatter {
            scatter_states.finish(&scatter);
            holds.after = vec![close(&scatter)?];
        }
        holds.scratch = Some(scratch);
        holds.staging = staging;
        holds.give_back(&recordings);
        Ok(holds)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/queue_copies.rs"]
mod tests;
