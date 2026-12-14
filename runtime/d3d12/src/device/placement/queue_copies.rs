//! Move between Xbox page order and native image footprints on the guest queue.
use super::*;
use crate::commands::page_mapping::PendingBindings;
use std::collections::HashSet;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// The bitmap bits gating each candidate writer's scatter, by native address
/// (`heap_writes::gates`).
pub(super) use super::heap_writes::Gates;

mod detile;
pub(super) mod into_title;
mod landing;
mod same_bytes;
pub(super) use landing::{Footprint, Landing, landed_on, sole_lander};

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
    /// Keep the batch and any publications outside it through the fence.
    batch: Option<Arc<[Arc<Texture>]>>,
    extra: Vec<Arc<Texture>>,
    heaps: Vec<Arc<Vec<residency::Piece>>>,
    scratch: Option<ID3D12Resource>,
    staging: Option<ID3D12Resource>,
    gather_pages: Option<ID3D12Resource>,
    /// The published mips' chunk lanes (`into_title::digest`).
    lanes: Option<ID3D12Resource>,
    tables: Vec<(detile::Kernel, Arc<detile::Table>)>,
    /// The images these copies write or read (`queue_use::held_images`).
    pub(super) moved: Vec<usize>,
    /// Those of them scattered after the batch, which stay held until then.
    pub(super) scattered: Vec<usize>,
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
///
/// Each buffer keeps the size of the largest copy its queue made: the large
/// targets a frame copies pass through every queue's scratch every few
/// seconds, so a buffer let go when idle was made again (run 399).
#[derive(Clone)]
pub(crate) struct QueueScratch(Arc<ScratchSlots>, Arc<Recordings>);

type ScratchSlots = Mutex<[Option<ID3D12Resource>; 4]>;

/// Every queue's scratch, for the ledger (`scratch_text`).
static ALL_SCRATCH: Mutex<Vec<std::sync::Weak<ScratchSlots>>> = Mutex::new(Vec::new());

impl Default for QueueScratch {
    fn default() -> Self {
        let slots = Arc::<ScratchSlots>::default();
        let mut all = lock(&ALL_SCRATCH);
        all.retain(|slots| slots.strong_count() != 0);
        all.push(Arc::downgrade(&slots));
        Self(slots, Arc::default())
    }
}

/// The scratch buffers the queues keep, and their bytes.
pub(super) fn scratch_text() -> String {
    let all: Vec<_> = lock(&ALL_SCRATCH).iter().filter_map(std::sync::Weak::upgrade).collect();
    let (mut kept, mut bytes) = (0, 0);
    for slots in all {
        for buffer in lock(&slots).iter().flatten() {
            kept += 1;
            bytes += width(buffer);
        }
    }
    format!("{kept} buffers ({} MiB)", bytes >> 20)
}

/// Which of a queue's scratch buffers.
#[derive(Clone, Copy)]
enum Slot {
    /// The image's mips, each at its linear footprint.
    Footprints = 0,
    /// A scattered image's pages in Xbox order, at their offsets in the queue backing.
    Pages = 1,
    /// A gathered image's pages, the same way.
    GatherPages = 2,
    /// The lanes of published mips' chunks (`into_title::digest`).
    Digests = 3,
}

impl Slot {
    /// The step the slot's buffer grows in: the lanes are small.
    fn step(self) -> u64 {
        match self {
            Self::Digests => 1 << 20,
            Self::Footprints | Self::Pages | Self::GatherPages => SCRATCH_STEP,
        }
    }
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

/// The ranges staging takes from the pages before the kernel runs: those of
/// mips whose runs leave bytes the kernel does not write, given as each mip's
/// range and whether its runs cover all of it, or every range of a gated move.
fn kept(mips: impl Iterator<Item = (Range<u64>, bool)>, gated: bool) -> Vec<Range<u64>> {
    merged(mips.filter(|(_, whole)| gated || !whole).map(|(range, _)| range).collect())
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
            Width: bytes.checked_next_multiple_of(which.step()).ok_or(E_OUTOFMEMORY)?,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if unordered { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        // Batches already recorded keep the smaller buffer alive.
        let buffer = charged_buffer(device, crate::device::charges::Category::Scratch, &desc)?;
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
    /// The generations of the page tables and queued remaps at which the
    /// image's pages were last found the same, and of GPU writes at which
    /// none was found over it (`unchanged`). Each is kept on its own: GPU
    /// writes move on nearly every batch, and with them each image's pages
    /// were read again under its mapping's lock (run 395).
    paged: Option<(u64, u64)>,
    written: Option<u64>,
    /// The digest of the image's bytes at this gather, kept once a watch
    /// had it gather (`same_bytes`), and whether the next gather takes one.
    bytes: Option<Digest>,
    digest_next: bool,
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
    let mut pages = Vec::new();
    gpu_hosts_into(texture, &mut pages)?;
    Some(pages)
}

pub(super) fn gpu_hosts_into(texture: &Texture, pages: &mut Vec<Option<u64>>) -> Option<()> {
    debug_assert!(pages.is_empty());
    let offset = texture.queue_offset() + texture.range().start % 65536;
    texture.queue_mapping()?.page_hosts(offset..offset + texture.size, pages).ok()
}

/// The runs of adjacent host bytes an image covers over `pages`; null tiles
/// have none. Small images share 64 KiB pages, and a large one's first and
/// last pages hold its neighbours' bytes: watched and noted by whole page,
/// each publication of one had the others gather again (run 511: a 2560x1440
/// target ~160 times per 10 s for the small targets beside it).
pub(super) fn host_byte_runs(footprint: Footprint<'_>) -> Vec<Range<u64>> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for (host, span) in footprint.spans() {
        let Some(host) = host else { continue };
        let bytes = host + span.start..host + span.end;
        match runs.last_mut() {
            Some(run) if run.end == bytes.start => run.end = bytes.end,
            _ => runs.push(bytes),
        }
    }
    runs
}

/// Watch each run of the image's bytes over `pages`, or nothing if XMem
/// cannot.
fn watch_bytes(texture: &Texture, pages: &[Option<u64>]) -> Option<Vec<tracking::Watch>> {
    host_byte_runs(Footprint::of(texture, pages))
        .into_iter()
        .map(|run| tracking::Watch::new(run.start, run.end - run.start))
        .collect()
}

/// A scatter that alone lands on its image's bytes, all backed, leaves the
/// pages holding what the image does: the image keeps, or now has, a record
/// over them, armed past the scatter's own notes.
fn take_back(texture: &Arc<Texture>, pages: &[Option<u64>], seen: u64) {
    // Its scatter leaves its pages as its shared tiles hold them.
    if let Some(pieces) = texture.residency.shared_backing() {
        super::shared_tiles::filled(&pieces, seen);
    }
    let mut gathered = lock(&texture.gathered);
    match (takeback(gathered.as_ref().map(|last| last.pages.as_slice()), pages), gathered.as_mut()) {
        (Takeback::Same, Some(last)) => {
            for watch in &last.watches {
                watch.arm_for_gather();
            }
            (last.paged, last.written) = (None, None);
            // Its scatter leaves what the image holds, which no digest read.
            last.digest_next |= last.bytes.take().is_some();
            last.stale = false;
        }
        // A render target the GPU only wrote never gathered, so each read
        // after its publication gathered it back (run 474: most of 20,000
        // gathers per 10 s, the largest 2560x1440 targets).
        _ => {
            if let Some(watches) = watch_bytes(texture, pages) {
                for watch in &watches {
                    watch.arm_for_gather();
                }
                *gathered = Some(Gathered {
                    seen,
                    tiles: texture.residency.backed_tiles(),
                    pages: pages.to_vec(),
                    watches,
                    paged: None,
                    written: None,
                    bytes: None,
                    digest_next: false,
                    stale: false,
                });
            }
        }
    }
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
fn unchanged(texture: &Texture, pending: &PendingBindings, counter: u64, scratch: &mut Vec<Option<u64>>) -> bool {
    let mut gathered = lock(&texture.gathered);
    let Some(last) = gathered.as_mut().filter(|last| !last.stale) else { return false };
    if !last.watches.iter().all(|watch| matches!(watch.state(), tracking::State::Clean | tracking::State::Held))
        && !same_bytes_since(texture, last)
    {
        last.digest_next |=
            last.watches.iter().all(|watch| watch.state() != tracking::State::Check || watch.written_only());
        return false;
    }
    if last.tiles != texture.residency.backed_tiles() {
        return false;
    }
    // Read before the checks: a change during them moves a generation on.
    let (paged, written) = (crate::commands::page_mapping::generations(), gpu_writes::generation());
    scratch.clear();
    let same_pages = last.paged == Some(paged)
        || !pending.touches(&texture.range()) && gpu_hosts_into(texture, scratch).is_some() && *scratch == last.pages;
    if !same_pages {
        return false;
    }
    last.paged = Some(paged);
    let unwritten = last.written == Some(written)
        || !gpu_writes::written_any_since_moving(core::slice::from_ref(&texture.range()), &mut last.seen, counter);
    if unwritten {
        last.written = Some(written);
    }
    unwritten
}

/// Whether bytes the watches say were written still hold what the last
/// gather read: then the watches are armed again and the image's other
/// checks decide. Only for an image with a digest, and watches that mark a
/// write and nothing else.
fn same_bytes_since(texture: &Texture, last: &Gathered) -> bool {
    let Some(before) = last.bytes else { return false };
    if !last.watches.iter().all(|watch| watch.state() != tracking::State::Check || watch.written_only()) {
        return false;
    }
    // Armed before the read: a write after it is seen next time.
    for watch in &last.watches {
        watch.arm_for_gather();
    }
    same_bytes::digest(texture, &last.pages) == Some(before)
}

/// The host pages the GPU read under the image at its last gather, without
/// making a page buffer it has none of.
pub(super) fn gathered_pages(texture: &Texture) -> Vec<u64> {
    lock(&texture.gathered).as_ref().map(|last| last.pages.iter().flatten().copied().collect()).unwrap_or_default()
}

/// Arm the watches before the GPU reads the pages: a write after this is seen.
fn note_gather(texture: &Texture, seen: u64) {
    let mut gathered = lock(&texture.gathered);
    let last = gathered.take();
    let Some(pages) = gpu_hosts(texture) else {
        return;
    };
    let digested = last.as_ref().is_some_and(|last| last.digest_next || last.bytes.is_some());
    let watches = match last {
        Some(last) if last.pages == pages => Some(last.watches),
        _ => watch_bytes(texture, &pages),
    };
    let Some(watches) = watches else {
        return;
    };
    for watch in &watches {
        watch.arm_for_gather();
    }
    // Read after the watches are armed, as the gather's copy reads them.
    let bytes = if digested { same_bytes::digest(texture, &pages) } else { None };
    *gathered = Some(Gathered {
        seen,
        tiles: texture.residency.backed_tiles(),
        pages,
        watches,
        paged: None,
        written: None,
        bytes,
        digest_next: digested && bytes.is_none(),
        stale: false,
    });
    drop(gathered);
    // A gather fills the image's shared tiles with their pages' bytes.
    super::shared_tiles::gathered(texture, seen);
}

/// What a sole lander's gather record becomes once its scatter is recorded.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Takeback {
    /// Its record over the same pages: armed again past its own note.
    Same,
    /// A new record over its pages: it never gathered, or gathered other
    /// pages. Its scatter leaves them holding what it does all the same.
    Fresh,
}

pub(super) fn takeback(last: Option<&[Option<u64>]>, pages: &[Option<u64>]) -> Takeback {
    if last == Some(pages) { Takeback::Same } else { Takeback::Fresh }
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
    pub(super) current: &'a super::ahead::Keys,
    /// Whether writers leave their scatter to a later publication.
    pub(super) defer: bool,
    /// When the plan's scan arrived (`queue_use::plan_after_scan`); a
    /// recording that had none scans for itself.
    pub(super) arrival: Option<tracking::Arrival>,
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
    // first takes the pages' bytes where the runs leave gaps, so
    // those between runs are kept.
    let kernel_mips = || {
        mips.iter().filter_map(|mip| match &mip.way {
            Move::Kernel((_, table)) => {
                let bytes = mip.mip.source.end - mip.mip.source.start;
                Some((mip.start..mip.start + bytes, table.covers(bytes)))
            }
            Move::Copies(_) => None,
        })
    };
    let staged = merged(kernel_mips().map(|(range, _)| range).collect());
    let pages = match staging.filter(|_| !staged.is_empty()) {
        Some(staging) => {
            scatter_states.to(scatter, raw, D3D12_RESOURCE_STATE_COPY_SOURCE);
            scatter_states.to(scatter, staging, D3D12_RESOURCE_STATE_COPY_DEST);
            for range in &kept(kernel_mips(), gated.is_some()) {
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
        reads: &Arc<[Arc<Texture>]>,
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
        holds.batch = Some(reads.clone());
        let reads: Vec<_> =
            reads.iter().chain(deferral.publish.iter().filter(|t| !reads.iter().any(|r| Arc::ptr_eq(r, t)))).collect();
        holds.extra.extend(reads[read_count..].iter().copied().cloned());
        let may_skip = may_skip.filter(|_| !gather_always());
        let begin = tally.begin();
        if may_skip.is_some() && reads.iter().any(|texture| lock(&texture.gathered).as_ref().is_some_and(|g| !g.stale))
        {
            // XMem's marks of CPU writes arrive with a scan.
            tracking::scan_since(deferral.arrival.unwrap_or_else(tracking::arrival));
        }
        // Use one fence snapshot for this recording. A completion seen later
        // keeps overlapping textures eligible for a new gather.
        let seen = gpu_writes::begin();
        // A queued remap changes only the images over its pages.
        let mut page_list = Vec::new();
        let fresh: Vec<bool> = reads
            .iter()
            .map(|texture| may_skip.is_some_and(|pending| unchanged(texture, pending, seen, &mut page_list)))
            .collect();
        tally.add(begin, crate::submit_profile::Step::RecordFresh, reads.len() as u64, 0);
        let begin = tally.begin();
        // A publication lands on pages other images may have gathered.
        let published_pages: Vec<(&Arc<Texture>, Vec<Option<u64>>)> =
            deferral.publish.iter().filter_map(|t| Some((t, gpu_hosts(t)?))).collect();
        let landing = Landing::new(published_pages.iter().map(|(t, pages)| Footprint::of(t, pages)));
        let plan: Vec<Moves> = reads
            .iter()
            .zip(&fresh)
            .enumerate()
            .map(|(index, (texture, &fresh))| {
                page_list.clear();
                let seen = Seen {
                    read: index < read_count,
                    writes: writers.contains(&Arc::as_ptr(texture)),
                    fresh,
                    current: deferral.current.contains(&super::ahead::key(texture)),
                    touched: !landing.is_empty()
                        && landed_on(
                            &landing,
                            gpu_hosts_into(texture, &mut page_list).map(|()| Footprint::of(texture, &page_list)),
                            published.contains(&Arc::as_ptr(texture)),
                        ),
                    published: published.contains(&Arc::as_ptr(texture)),
                };
                moves(seen, deferral.defer)
            })
            .collect();
        tally.add(begin, crate::submit_profile::Step::RecordMoves, reads.len() as u64, 0);
        let lists = tally.begin();
        // Each texture moves through scratch on its own: size it to the largest.
        let (mut bytes, mut page_span, mut gather_span) = (0, 0, 0);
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
            if dispatches {
                let subpage =
                    texture.queue_offset() + texture.address % u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
                let last = texture.mips.iter().map(|mip| mip.source.end).max().unwrap_or(0);
                let span = subpage.checked_add(last).ok_or(E_INVALIDARG)?;
                if writes {
                    page_span = page_span.max(span);
                }
                if moves.gather {
                    gather_span = gather_span.max(span);
                }
            }
        }
        if bytes == 0 {
            holds.heaps.reserve(reads.len());
            holds.heaps.extend(reads.iter().filter_map(|texture| texture.held_heaps()));
            tally.add(lists, crate::submit_profile::Step::RecordLists, reads.len() as u64, 0);
            return Ok(holds);
        }
        let staging = (page_span != 0).then(|| scratch.at_least(device, Slot::Pages, page_span, true)).transpose()?;
        let gather_pages =
            (gather_span != 0).then(|| scratch.at_least(device, Slot::GatherPages, gather_span, false)).transpose()?;
        let recordings = scratch.1.clone();
        let scratch = scratch.at_least(device, Slot::Footprints, bytes, dispatches)?;
        let mut recording = || recordings.list(device, kind, &mut holds);
        let publication = (!deferral.publish.is_empty()).then(&mut recording).transpose()?;
        let gather = recording()?;
        let scatter = plan.iter().any(|moves| moves.after).then(&mut recording).transpose()?;
        // The pages under each image whose scatter or publication this batch
        // records, and which of them land alone on their bytes, all backed:
        // those leave their pages holding what they do, and need not gather
        // them back. Decided before any scatter is noted, so that no check on
        // another thread finds such an image stale in between: one taken back
        // only after the whole batch was recorded was gathered again ~40 times
        // per 10 s by the other queue (run 515, the small render targets).
        let landers: Vec<Option<Vec<Option<u64>>>> = reads
            .iter()
            .zip(&plan)
            .map(|(texture, moves)| (moves.before || moves.after).then(|| gpu_hosts(texture)).flatten())
            .collect();
        let counts = Landing::new(
            reads.iter().zip(&landers).filter_map(|(texture, pages)| Some(Footprint::of(texture, pages.as_ref()?))),
        );
        let (mut gather_states, mut scatter_states) = (States(Vec::new()), States(Vec::new()));
        let mut publication_states = States(Vec::new());
        // A copy queue's barriers name copy states only.
        let read_state = if dispatches {
            D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        holds.heaps.reserve(reads.len());
        for (index, (texture, moves)) in reads.iter().copied().zip(&plan).enumerate() {
            let sole = landers[index].as_ref().is_some_and(|pages| sole_lander(&counts, Footprint::of(texture, pages)));
            let raw = texture.queue_backing().ok_or(E_INVALIDARG)?;
            let subpage = texture.queue_offset() + texture.address % u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
            // Only a writer the batch may not have written is gated. A
            // publication is not: its batch's bitmaps are gone, and its image
            // is its pages' current copy.
            let gated = if moves.after && !moves.before { gates.of(texture.native.as_raw().addr()) } else { None };
            holds.heaps.extend(texture.held_heaps());
            if !moves.gather && !moves.after && !moves.before {
                continue;
            }
            holds.moved.push(texture.native.as_raw().addr());
            if moves.after {
                holds.scattered.push(texture.native.as_raw().addr());
            }
            let mips = mip_moves(device, texture, subpage, dispatches, gated.is_some(), &mut holds.tables)?;
            if moves.gather {
                // Pages to scratch, then scratch to the image. Reads of the
                // pages promote from the common state; scratch is ours. The
                // kernel reads a copy of the pages in video memory: the pages
                // are usually host memory, where its scattered reads ran far
                // slower than one copy of the whole range.
                let staged = merged(
                    mips.iter()
                        .filter(|mip| matches!(mip.way, Move::Kernel(_)))
                        .map(|mip| mip.start..mip.start + (mip.mip.source.end - mip.mip.source.start))
                        .collect(),
                );
                let source = match gather_pages.as_ref().filter(|_| !staged.is_empty()) {
                    Some(pages) => {
                        gather_states.to(&gather, raw, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        gather_states.to(&gather, pages, D3D12_RESOURCE_STATE_COPY_DEST);
                        for range in &staged {
                            // SAFETY: the range lies inside the texture's pages, and the copy was sized to them.
                            unsafe {
                                gather.CopyBufferRegion(pages, range.start, raw, range.start, range.end - range.start)
                            };
                        }
                        gather_states.to(&gather, pages, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                        pages
                    }
                    None => raw,
                };
                for MipMove { mip, footprint, start, way, .. } in &mips {
                    let pitch = mip.footprint.Footprint.RowPitch;
                    match way {
                        Move::Kernel(kernel) => {
                            gather_states.to(&gather, &scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                            detile::record(
                                &gather,
                                kernel,
                                (source, subpage, *start),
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
                let gates = gated.as_deref();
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
                // Other images over these bytes, at this address or another,
                // must gather again; those beside them on the same pages need
                // not. A queue mapping can put the pages the GPU wrote at
                // other host addresses than the image's own, so mark those too.
                tracking::note(texture.address, texture.size);
                for run in landers[index]
                    .as_deref()
                    .map(|pages| host_byte_runs(Footprint::of(texture, pages)))
                    .unwrap_or_default()
                {
                    tracking::note(run.start, run.end - run.start);
                }
                // So must this one, unless it lands alone: a store to a null
                // page is dropped, which leaves the image holding bytes its
                // pages do not.
                if !sole && let Some(last) = lock(&texture.gathered).as_mut() {
                    last.stale = true;
                }
            }
            // Its own notes marked its watches: arm them again past them. No
            // other scatter of the batch lands on its bytes.
            if sole && let Some(pages) = &landers[index] {
                take_back(texture, pages, seen);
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
        holds.gather_pages = gather_pages;
        holds.give_back(&recordings);
        tally.add(lists, crate::submit_profile::Step::RecordLists, reads.len() as u64, 0);
        Ok(holds)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/queue_copies.rs"]
mod tests;
