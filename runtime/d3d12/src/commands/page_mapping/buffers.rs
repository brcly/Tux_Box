//! Per-device GPU overrides and live desktop reserved buffers that cover each guest VA.
use super::companion::Companion;
use super::pending::{Pending, PendingPages};
use super::reset::Changes;
use super::retirement::{Holds, Job, Retirement};
use super::{Mapping, PAGE, Queue, QueueActivity, TexturePages};
use crate::device::placement::{Texture, TextureRemapGuard};
use crate::device::{self, Device, GpuTile};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HRESULT, Result};

pub(crate) struct BufferMapping {
    native: ID3D12Resource,
    serial: u64,
    range: Range<u64>,
    reservation: u64,
    tiles: Arc<Mutex<Vec<Option<GpuTile>>>>,
}

/// Format views of one desktop image use the same GPU pages and transfer path.
pub(crate) struct TextureBacking {
    reservation: u64,
    pub(crate) buffer: Companion<BufferMapping>,
    /// Where the texture's first page lies in `buffer`, which a window
    /// shares with other textures (`windows`).
    pub(crate) offset: u64,
}

/// `TUXBOX_DEFER_PAGE_BUFFERS=0` makes a placed texture's page buffer with the
/// texture, as before (`companion`).
fn defer_page_buffers() -> bool {
    static DEFER: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_DEFER_PAGE_BUFFERS").as_deref() != Ok("0"));
    *DEFER
}

/// Makes the page buffer over `count` pages from `base` when first asked for.
fn deferred_page_buffer(device: &Device, base: u64, count: u32) -> super::companion::Make<BufferMapping> {
    struct Owner(*const Device);
    // SAFETY: a guest device is free-threaded and outlives the textures it places.
    unsafe impl Send for Owner {}
    // SAFETY: as above.
    unsafe impl Sync for Owner {}
    impl Owner {
        fn device(&self) -> &Device {
            // SAFETY: the device outlives the textures it places.
            unsafe { &*self.0 }
        }
    }
    let owner = Owner(device);
    Box::new(move || {
        let device = owner.device();
        let Some(native) = device::texture_page_buffer(device, u64::from(count) * PAGE)? else {
            return Ok(None);
        };
        device.state.gpu_mappings.register_buffer(device, base, count, &native).map(Some)
    })
}

/// A native image placed in a GPU reservation. Its texels live in device memory
/// in the host's layout, as for any driver-tiled image (`heap::placed_image`):
/// the title reaches them through GPU work and views, not through the pages
/// under it. Placing it over mapped pages, and remapping pages under it, leave
/// the image as it is.
pub(crate) struct FixedPlacement {
    range: Range<u64>,
    reservation: u64,
}

#[derive(Clone)]
struct SourcePage {
    reservation: u64,
    address: u64,
    physical: core::result::Result<Option<GpuTile>, HRESULT>,
}

impl SourcePage {
    fn resolve(&self, table: &HashMap<u64, Overrides>) -> Result<Option<GpuTile>> {
        match table.get(&self.reservation).and_then(|record| record.pages.get(&self.address)) {
            Some(tile) => Ok(tile.clone()),
            None => Ok(self.physical.clone()?),
        }
    }
}

struct Update {
    source: Option<SourcePage>,
    reservation: u64,
    tile: Option<GpuTile>,
}

struct Overrides {
    sample_address: u64,
    pages: BTreeMap<u64, Option<GpuTile>>,
}

struct TextureMapping {
    texture: Weak<Texture>,
    reservation: u64,
    range: Range<u64>,
    reset: bool,
}

impl TextureMapping {
    fn pages(&self) -> Range<u64> {
        (self.range.start & !(PAGE - 1))..self.range.end
    }

    fn overlap(&self, changes: &BTreeMap<u64, Update>) -> Option<Range<u64>> {
        let (&va, _) = changes
            .range(self.pages())
            .find(|(_, update)| self.reservation == 0 || update.reservation == self.reservation)?;
        Some(va.max(self.range.start)..(va + PAGE).min(self.range.end))
    }
}

#[derive(Default)]
struct State {
    published: HashMap<u64, Overrides>,
    last_buffer: u64,
    reservations: HashMap<u64, Overrides>,
    pending: Pending,
    last_submission: u64,
    buffers: Vec<Weak<BufferMapping>>,
    fixed: Vec<Weak<FixedPlacement>>,
    textures: HashMap<usize, TextureMapping>,
    windows: super::page_windows::Windows<Arc<BufferMapping>>,
    /// Buffers, fixed placements and textures added since dead ones were
    /// last dropped (`prune_dead`).
    added: usize,
    refresh: Vec<Range<u64>>,
    /// Live binds of pages' video-memory copies the buffers' tiles may not
    /// show yet, as they publish later (`vram`).
    copy_binds: Vec<vram::CopyBind>,
}

#[derive(Default)]
pub(crate) struct Buffers {
    state: Arc<Mutex<State>>,
    /// `State::pending`'s pages, kept here so that asking about them never
    /// takes the state's lock.
    pending: OnceLock<PendingPages>,
    resets: OnceLock<Arc<Changes>>,
    needs_refresh: std::sync::atomic::AtomicBool,
    tracks_textures: std::sync::atomic::AtomicBool,
    has_updates: std::sync::atomic::AtomicBool,
}

/// Moves on after any buffer's tiles change, so a cached view of them can
/// tell it is still current.
static TILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Moves on after a queued remap is added to or leaves `State::pending`.
static PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The generation of every buffer's tiles and of the queued remaps. While it
/// stays the same, `page_hosts` and `PendingBindings::touches` answer as
/// before.
pub(crate) fn generations() -> (u64, u64) {
    (TILES.load(Ordering::Acquire), PENDING.load(Ordering::Acquire))
}

fn tiles_changed() {
    TILES.fetch_add(1, Ordering::AcqRel);
}

/// Whether a queued remap is still to be published.
#[derive(Clone)]
pub(crate) struct PendingBindings(PendingPages);

impl PendingBindings {
    pub(crate) fn any(&self) -> bool {
        self.0.any()
    }

    /// Whether a queued remap not yet published changes a page under `range`.
    /// A remap elsewhere leaves what the range's pages hold as it was.
    pub(crate) fn touches(&self, range: &Range<u64>) -> bool {
        self.0.touches((range.start & !(PAGE - 1))..range.end)
    }
}

impl State {
    /// Drop buffers, fixed placements and textures that are gone, once as
    /// many were added as are held. Their readers skip dead ones; walking
    /// them all at each placed image the title made cost 11% of the
    /// submitting thread (run 392).
    fn prune_dead(&mut self) {
        if self.added < (self.buffers.len() + self.fixed.len() + self.textures.len()).max(64) {
            return;
        }
        self.buffers.retain(|weak| weak.strong_count() != 0);
        self.fixed.retain(|weak| weak.strong_count() != 0);
        self.textures.retain(|_, mapping| mapping.texture.strong_count() != 0);
        self.added = 0;
    }

    fn prune(&mut self) {
        self.prune_dead();
        for table in [&mut self.reservations, &mut self.published] {
            table.retain(|&id, record| device::gpu_reservation(record.sample_address, 1) == id);
        }
        self.windows.retain(|&(id, start), _| device::gpu_reservation(start, 1) == id);
    }

    /// The page buffer a texture over `pages` of `reservation` reads its
    /// bytes through, and the offset of its first page there: a window it
    /// shares with the textures near it (`windows`).
    fn texture_window(
        &mut self,
        device: &Device,
        reservation: u64,
        pages: Range<u64>,
    ) -> Result<Option<(Arc<BufferMapping>, u64)>> {
        use super::page_windows::{Choice, choose};
        let span = match choose(&self.windows, reservation, &pages, |span| {
            device::gpu_reservation(span.start, span.end - span.start) == reservation
        }) {
            Choice::Live(start) => {
                let (_, window) = &self.windows[&(reservation, start)];
                return Ok(Some((window.clone(), pages.start - start)));
            }
            Choice::New(span) => span,
        };
        let bytes = span.end - span.start;
        let count = u32::try_from(bytes / PAGE).map_err(|_| E_INVALIDARG)?;
        let Some(native) = device::texture_page_buffer(device, bytes)? else {
            return Ok(None);
        };
        let window = self.register_buffer(device, span.start, span.end, count, reservation, &native)?;
        self.windows.insert((reservation, span.start), (span.end, window.clone()));
        Ok(Some((window, pages.start - span.start)))
    }

    fn invalidate(&mut self, range: Range<u64>) {
        let pages = (range.start & !(PAGE - 1))..range.end;
        // Keep the need to reinstall the snapshot even if this reset
        // was first discovered by a CPU-side geometry read.
        for mapping in self.textures.values_mut() {
            let start = mapping.pages().start.max(pages.start);
            let end = mapping.range.end.min(pages.end);
            if start >= end {
                continue;
            }
            let affected = |record: &Overrides| record.pages.range(start..end).next().is_some();
            mapping.reset |= if mapping.reservation == 0 {
                self.published.values().any(affected)
            } else {
                self.published.get(&mapping.reservation).is_some_and(affected)
            };
        }
        for table in [&mut self.reservations, &mut self.published] {
            for record in table.values_mut() {
                record.pages.retain(|&page, _| page >= range.end || page + PAGE <= range.start);
            }
        }
        self.refresh.push(range);
    }

    fn snapshot(&self, reservation: u64, span: Range<u64>) -> TexturePages {
        let pages = (span.start & !(PAGE - 1))..span.end;
        if reservation == 0 {
            // Each live reservation contributes only its explicit overrides. Gaps use the
            // original guest bytes, including a partial page at either end of the image.
            let overrides = self.published.iter().filter_map(|(&id, record)| {
                let mut entries = record.pages.range(pages.clone()).peekable();
                entries.peek()?;
                (device::gpu_reservation(record.sample_address, 1) == id).then_some(entries)
            });
            return TexturePages::new(span, overrides.flatten().map(|(&va, tile)| (va, tile.clone())));
        }
        let overrides =
            self.published.get(&reservation).into_iter().flat_map(|record| record.pages.range(pages.clone()));
        TexturePages::new(span, overrides.map(|(&va, page)| (va, page.clone())))
    }

    fn check_pending_placement(&self, reservation: u64, pages: Range<u64>, has_buffer: bool) -> Result<()> {
        if reservation != 0 && has_buffer {
            return Ok(());
        }
        if self.pending.keys().any(|(id, va)| (reservation == 0 || *id == reservation) && pages.contains(va)) {
            return Err(windows::core::Error::from_hresult(E_NOTIMPL));
        }
        Ok(())
    }

    fn refresh_cpu_pages(&mut self, device: &Device, guard: &TextureRemapGuard<'_>) -> Result<()> {
        if self.refresh.is_empty() {
            return Ok(());
        }
        for mapping in self.textures.values().filter(|m| m.reset) {
            if let Some(texture) = mapping.texture.upgrade()
                && !texture.has_queue_backing()
            {
                guard.can_remap(&texture)?;
            }
        }
        // A CPU map is visible to any later submission, even on a different queue.
        // Complete these tile updates on the provider's initialization queue before use.
        let mut resets = Vec::new();
        for buffer in self.buffers.iter().filter_map(Weak::upgrade) {
            let mut changed = BTreeMap::new();
            for range in &self.refresh {
                let first = (range.start & !(PAGE - 1)).max(buffer.range.start);
                let end = range.end.min(buffer.range.end);
                if first >= end || device::gpu_reservation(first, end - first) != buffer.reservation {
                    continue;
                }
                for va in (first..end).step_by(65536) {
                    let index = u32::try_from((va - buffer.range.start) / PAGE).expect("registered u32 tile count");
                    if let std::collections::btree_map::Entry::Vacant(entry) = changed.entry(index) {
                        entry.insert(self.tile(device, buffer.reservation, va)?);
                    }
                }
            }
            if !changed.is_empty() {
                resets.push((buffer, changed.into_iter().collect::<Vec<_>>()));
            }
        }
        let binds: Vec<_> = resets.iter().map(|(buffer, changed)| (&buffer.native, changed.as_slice())).collect();
        device::reset_gpu_tiles(device, &binds)?;
        for (buffer, changed) in resets {
            let mut tiles = buffer.tiles.lock().unwrap_or_else(|e| e.into_inner());
            for (index, tile) in changed {
                tiles[index as usize] = tile;
            }
            tiles_changed();
        }
        for mapping in self.textures.values().filter(|m| m.reset) {
            if let Some(texture) = mapping.texture.upgrade()
                && !texture.has_queue_backing()
            {
                texture.install_pages(self.snapshot(mapping.reservation, mapping.range.clone()));
            }
        }
        for mapping in self.textures.values_mut() {
            mapping.reset = false;
        }
        self.refresh.clear();
        Ok(())
    }

    fn gpu_updates(
        &self,
        device: &Device,
        mappings: &[Mapping],
        source: u64,
        pages: u32,
        changes: &mut BTreeMap<u64, Update>,
    ) -> Result<()> {
        let mut sources = HashMap::new();
        let pool_bytes = u64::from(pages) * PAGE;
        let pool = device::gpu_reservation(source, pool_bytes);
        // The Gen9 command takes a GPU VA, including physical XMem pools used
        // without a registration cookie by existing guests. Every such source
        // tile must resolve to a held physical page.
        let registered = device.state.page_pools.contains_range(source, source + pool_bytes);
        for mapping in mappings {
            let id = device::gpu_reservation(mapping.destination, mapping.end - mapping.destination);
            if id == 0 {
                return Err(E_INVALIDARG.into());
            }
            if self.fixed.iter().filter_map(Weak::upgrade).any(|fixed| {
                fixed.reservation == id && fixed.range.start < mapping.end && mapping.destination < fixed.range.end
            }) {
                static REMAPPED: std::sync::Once = std::sync::Once::new();
                crate::diagnostics::log_once(&REMAPPED, || {
                    format!(
                        "page mapping {:#x}..{:#x} under a placed image; the image keeps its device memory",
                        mapping.destination, mapping.end
                    )
                });
            }
            let mut va = mapping.destination;
            for range in &mapping.ranges {
                for index in range.sources() {
                    let (tile, deferred) = if let Some(index) = index {
                        let address = source + u64::from(index) * PAGE;
                        let page = sources.entry(address).or_insert_with(|| SourcePage {
                            reservation: pool,
                            address,
                            physical: device::gpu_tile(device, address).map_err(|error| error.code()),
                        });
                        let tile = page.resolve(&self.reservations)?;
                        let from_gpu = self.reservations.get(&pool).is_some_and(|r| r.pages.contains_key(&address));
                        if !registered && tile.is_none() && !from_gpu {
                            return Err(E_INVALIDARG.into());
                        }
                        (tile, (pool != 0).then(|| page.clone()))
                    } else {
                        (None, None)
                    };
                    changes.insert(va, Update { reservation: id, tile, source: deferred });
                    va += PAGE;
                }
            }
        }
        Ok(())
    }

    /// Binds `changes` in the buffers that exist, after all earlier work on
    /// `queue`. False, binding nothing, while the queue is held at a wait
    /// for a signal not queued yet: the publication then binds them all once
    /// the queue gets there.
    fn bind_live(
        &mut self,
        device: &Device,
        queue: &Queue,
        changes: &BTreeMap<u64, Update>,
        flags: D3D12_TILE_MAPPING_FLAGS,
    ) -> (Holds, Result<bool>) {
        let mut holds = Holds::default();
        let mut live = Vec::new();
        for buffer in self.buffers.iter().filter_map(Weak::upgrade) {
            let mut touched = false;
            let tiles = buffer.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let mut binds = Vec::new();
            for (&va, update) in changes.range(buffer.range.clone()) {
                if update.reservation != buffer.reservation {
                    continue;
                }
                let index = buffer.index(va);
                if let Some(old) = &tiles[index as usize] {
                    holds.tiles.push(old.clone());
                }
                if update.source.is_none() {
                    binds.push((index, update.tile.as_ref()));
                }
                touched = true;
            }
            drop(tiles);
            if !binds.is_empty() {
                live.push((buffer.clone(), binds));
            }
            if touched {
                holds.resources.push(buffer);
            }
        }
        if !holds.resources.is_empty() {
            // Signal/send failure cannot release heaps referenced by native binds.
            holds.tiles.extend(
                changes.values().filter(|change| change.source.is_none()).filter_map(|change| change.tile.clone()),
            );
        }
        if live.is_empty() {
            return (holds, Ok(true));
        }
        let bound = crate::device::gpu_order::bind_after(&device.native, &queue.native, |bind| {
            for (buffer, binds) in &live {
                update_tiles(bind, &buffer.native, binds, flags);
            }
            Ok(())
        });
        if let Ok(Some(_)) = &bound {
            self.note_copy_binds(&live);
        }
        (holds, bound.map(|bound| bound.is_some()))
    }

    fn store(table: &mut HashMap<u64, Overrides>, changes: &BTreeMap<u64, Update>) {
        for (&va, update) in changes {
            table
                .entry(update.reservation)
                .or_insert_with(|| Overrides { sample_address: va, pages: BTreeMap::new() })
                .pages
                .insert(va, update.tile.clone());
        }
    }

    /// With the placement and page-table locks held and earlier queue work
    /// retired, no deferred publication or queue gate is needed for textures.
    fn publish_textures(
        &mut self,
        device: &Device,
        queue: &Queue,
        textures: Vec<(Arc<Texture>, u64, Range<u64>)>,
        changes: &mut BTreeMap<u64, Update>,
        flags: D3D12_TILE_MAPPING_FLAGS,
    ) -> Result<()> {
        if !self.buffers.is_empty() {
            // Allocate the fence before the first irreversible native bind.
            // SAFETY: the queue retains its live device.
            let fence: ID3D12Fence = unsafe { device.native.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            let (holds, bound) = self.bind_live(device, queue, changes, flags);
            let bound = match bound {
                Ok(bound) => bound,
                Err(error) => {
                    std::mem::forget(holds);
                    super::super::submit::reject(queue, error.code());
                    return Err(error);
                }
            };
            if !holds.resources.is_empty() {
                // Only this call's own binds precede the signal; a title wait
                // cannot intervene while its queue's submission lock is held.
                let result = crate::device::gpu_order::queue_signal(&queue.native, &fence, 1).and_then(|()| {
                    crate::diagnostics::WorkerFenceWait::new().wait("texture page mapping", &fence, 1)?;
                    // SAFETY: the live fence reports removal as UINT64_MAX.
                    if unsafe { fence.GetCompletedValue() } == u64::MAX {
                        return Err(windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED.into());
                    }
                    self.bind_published(&device.native, self.last_buffer, !bound, changes)
                });
                if let Err(error) = result {
                    std::mem::forget(holds);
                    super::super::submit::reject(queue, error.code());
                    return Err(error);
                }
            }
        }
        Self::store(&mut self.reservations, changes);
        Self::store(&mut self.published, changes);
        for (texture, id, span) in textures {
            texture.install_pages(self.snapshot(id, span));
        }
        Ok(())
    }

    /// Binds what `bind_live` left: buffers made after it was `issued`,
    /// pages from a deferred source, and with `all` every change.
    fn bind_published(
        &self,
        native: &ID3D12Device,
        issued: u64,
        all: bool,
        changes: &mut BTreeMap<u64, Update>,
    ) -> Result<()> {
        for update in changes.values_mut() {
            if let Some(source) = &update.source {
                update.tile = source.resolve(&self.published)?;
            }
        }
        // Every buffer stays locked from its bind until the queue has run it,
        // so a reader of its tiles never sees one the GPU does not have yet.
        let buffers: Vec<_> = self.buffers.iter().filter_map(Weak::upgrade).collect();
        let mut locked = Vec::new();
        for buffer in &buffers {
            let mut binds = Vec::new();
            let mut held = buffer.tiles.lock().unwrap_or_else(|e| e.into_inner());
            for (&va, update) in
                changes.range(buffer.range.clone()).filter(|(_, u)| u.reservation == buffer.reservation)
            {
                let index = buffer.index(va);
                if all || buffer.serial > issued || update.source.is_some() {
                    binds.push((index, update.tile.clone()));
                } else {
                    held[index as usize] = update.tile.clone();
                    tiles_changed();
                }
            }
            if !binds.is_empty() {
                locked.push((buffer, held, binds));
            }
        }
        let resets: Vec<_> = locked.iter().map(|(buffer, _, binds)| (&buffer.native, binds.as_slice())).collect();
        if let Err(error) = device::reset_native_gpu_tiles(native, &resets) {
            // A failed wait can follow a native bind. Keep both the
            // resources with their old heap markers and the new heaps.
            for (buffer, _, binds) in locked {
                std::mem::forget(Arc::clone(buffer));
                std::mem::forget(binds);
            }
            return Err(error);
        }
        for (_, mut held, binds) in locked {
            for (index, tile) in binds {
                held[index as usize] = tile;
            }
            tiles_changed();
        }
        Ok(())
    }

    fn publish(
        &mut self,
        native: &ID3D12Device,
        issued: u64,
        all: bool,
        submission: u64,
        changes: &mut BTreeMap<u64, Update>,
    ) -> Result<()> {
        let result = self.bind_published(native, issued, all, changes);
        if result.is_ok() {
            Self::store(&mut self.published, changes);
        }
        self.finish(submission, changes);
        result
    }

    /// Reconcile with the last published value while preserving any newer
    /// projections. A failed or abandoned job reaches here without publishing.
    fn finish(&mut self, submission: u64, changes: &BTreeMap<u64, Update>) {
        for (&va, update) in changes.iter() {
            let key = (update.reservation, va);
            let outstanding = self.pending.get_mut(&key).expect("issued mapping");
            outstanding.0 -= 1;
            if (outstanding.0 == 0 || outstanding.1 == submission)
                && let Some(record) = self.reservations.get_mut(&update.reservation)
            {
                if let Some(tile) = self.published.get(&update.reservation).and_then(|r| r.pages.get(&va)) {
                    record.pages.insert(va, tile.clone());
                } else {
                    record.pages.remove(&va);
                }
            }
            if outstanding.0 == 0 {
                self.pending.remove(&key);
                PENDING.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    /// Register a new native resource against the presently published table.
    /// A queued mapping also binds resources created before its fence retires.
    fn register_buffer(
        &mut self,
        device: &Device,
        base: u64,
        end: u64,
        count: u32,
        reservation: u64,
        native: &ID3D12Resource,
    ) -> Result<Arc<BufferMapping>> {
        if reservation == 0 {
            return Err(E_INVALIDARG.into());
        }
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(count as usize).map_err(|_| E_OUTOFMEMORY)?;
        for i in 0..count {
            let va = base + u64::from(i) * PAGE;
            tiles.push(match self.published.get(&reservation).and_then(|r| r.pages.get(&va)) {
                Some(tile) => tile.clone(),
                None => device::gpu_tile(device, va)?,
            });
        }
        let tiles = Arc::new(Mutex::new(tiles));
        device::hold_gpu_tiles(native, &tiles)?;
        device::initialize_gpu_tiles(device, native, &tiles.lock().unwrap_or_else(|e| e.into_inner()))?;
        self.last_buffer = self.last_buffer.checked_add(1).ok_or(E_OUTOFMEMORY)?;
        let mapping = Arc::new(BufferMapping {
            native: native.clone(),
            serial: self.last_buffer,
            range: base..end,
            reservation,
            tiles,
        });
        self.buffers.push(Arc::downgrade(&mapping));
        self.added += 1;
        Ok(mapping)
    }

    fn tile(&self, device: &Device, id: u64, va: u64) -> Result<Option<GpuTile>> {
        if let Some(tile) = self.reservations.get(&id).and_then(|record| record.pages.get(&va)) {
            return Ok(tile.clone());
        }
        device::gpu_tile(device, va)
    }
}

/// The worker can disappear or fail its fence wait before invoking the
/// publication callback. Releasing an unconsumed job cancels its projections.
struct Publication {
    state: Arc<Mutex<State>>,
    submission: u64,
    changes: Option<BTreeMap<u64, Update>>,
    /// The queue's own binding did not happen (`bind_live`).
    all: bool,
}

impl Publication {
    fn publish(mut self, native: &ID3D12Device, issued: u64) -> Result<()> {
        let mut changes = self.changes.take().expect("one publication per job");
        self.state.lock().unwrap_or_else(|e| e.into_inner()).publish(
            native,
            issued,
            self.all,
            self.submission,
            &mut changes,
        )
    }
}

impl Drop for Publication {
    fn drop(&mut self) {
        if let Some(changes) = &self.changes {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).finish(self.submission, changes);
        }
    }
}

impl BufferMapping {
    /// The GPU reservation the buffer follows.
    pub(crate) fn reservation(&self) -> u64 {
        self.reservation
    }

    /// Append the host page under each 64 KiB page `offsets` touch, through the last
    /// published tiles: what the GPU reads there. `None` is a null tile.
    pub(crate) fn page_hosts(&self, offsets: Range<u64>, hosts: &mut Vec<Option<u64>>) -> Result<()> {
        let tiles = self.tiles.lock().unwrap_or_else(|e| e.into_inner());
        if offsets.end > self.range.end - self.range.start || offsets.start > offsets.end {
            return Err(E_INVALIDARG.into());
        }
        let pages = offsets.start / PAGE..offsets.end.div_ceil(PAGE);
        let tiles = &tiles[usize::try_from(pages.start).expect("buffer tile index")
            ..usize::try_from(pages.end).expect("buffer tile index")];
        hosts.extend(tiles.iter().map(|tile| tile.as_ref().map(|tile| tile.host_address())));
        Ok(())
    }

    /// Resolve offsets in this reserved buffer through its last published tiles.
    pub(crate) fn physical_ranges(&self, offsets: Range<u64>, mut emit: impl FnMut(Range<u64>)) -> Result<bool> {
        let tiles = self.tiles.lock().unwrap_or_else(|e| e.into_inner());
        if offsets.end > self.range.end - self.range.start {
            return Err(E_INVALIDARG.into());
        }
        let mut has_null = false;
        let mut at = offsets.start;
        while at < offsets.end {
            let within = at % PAGE;
            let count = (PAGE - within).min(offsets.end - at);
            match &tiles[usize::try_from(at / PAGE).expect("buffer tile index")] {
                Some(tile) => {
                    let base = tile.host_address() + within;
                    emit(base..base + count);
                }
                None => has_null = true,
            }
            at += count;
        }
        Ok(has_null)
    }

    pub(crate) fn native(&self) -> &ID3D12Resource {
        &self.native
    }

    fn index(&self, va: u64) -> u32 {
        u32::try_from((va - self.range.start) / PAGE).expect("registered u32 tile count")
    }
}

impl Buffers {
    /// Read GPU virtual addresses that TuxBox decodes on the CPU, including
    /// geometry packed in a console-specific format.
    pub(crate) fn read_bytes(&self, mut address: u64, mut out: &mut [u8]) -> bool {
        if self.resets.get().is_none() || out.is_empty() {
            return device::read_title_bytes(address, out);
        }
        if address.checked_add(out.len() as u64).is_none() {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.collect_resets(&mut state);
        if state.reservations.is_empty() {
            drop(state);
            return device::read_title_bytes(address, out);
        }
        while !out.is_empty() {
            let base = address & !(PAGE - 1);
            let offset = address - base;
            let count = out.len().min(usize::try_from(PAGE - offset).expect("one tile"));
            let (chunk, rest) = out.split_at_mut(count);
            let id = device::gpu_reservation(address, count as u64);
            let mapped = state.reservations.get(&id).and_then(|r| r.pages.get(&base));
            let read = match mapped {
                Some(Some(tile)) => tile.read(offset, chunk),
                Some(None) => false,
                None => device::read_title_bytes(address, chunk),
            };
            if !read {
                return false;
            }
            address += count as u64;
            out = rest;
        }
        true
    }

    fn collect_resets(&self, state: &mut State) {
        if let Some(changes) = self.resets.get()
            && changes.pending()
        {
            for range in changes.take() {
                state.invalidate(range);
            }
            self.needs_refresh.store(true, Ordering::Release);
        }
    }

    pub(in crate::commands) fn refresh(&self, device: &Device) -> Result<()> {
        if self.needs_refresh.load(Ordering::Acquire) || self.resets.get().is_some_and(|c| c.pending()) {
            let guard = device.state.placements.lock_texture_remaps();
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.collect_resets(&mut state);
            state.refresh_cpu_pages(device, &guard)?;
            self.needs_refresh.store(false, Ordering::Release);
        }
        Ok(())
    }

    pub(crate) fn bindings_pending(&self) -> bool {
        self.pending_bindings().any()
    }

    /// [`Self::bindings_pending`] for another thread to ask later.
    pub(crate) fn pending_bindings(&self) -> PendingBindings {
        PendingBindings(
            self.pending.get_or_init(|| self.state.lock().unwrap_or_else(|e| e.into_inner()).pending.pages()).clone(),
        )
    }

    pub(in crate::commands) fn tracks_textures(&self) -> bool {
        self.tracks_textures.load(Ordering::Acquire)
    }

    /// A texture created after a mapping can need proof that preceding queue work retired.
    pub(in crate::commands) fn needs_signal_checkpoint(&self) -> bool {
        self.tracks_textures() || self.has_updates.load(Ordering::Acquire)
    }

    /// Registers a placed texture's backing. A new texture is registered before
    /// it is put in the image map (`Placements::place`), so a cache flush never
    /// finds one whose backing is not yet known.
    pub(crate) fn register_texture(&self, device: &Device, texture: &Arc<Texture>) -> Result<()> {
        let span = texture.range();
        let reservation = device::gpu_reservation(span.start, span.end - span.start);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let key = Arc::as_ptr(texture).addr();
        if let Some(existing) = state.textures.get(&key)
            && existing.texture.strong_count() != 0
        {
            if existing.reservation != reservation {
                texture_rejection(texture, &span, None, "changed reservation for a live texture");
                return Err(E_NOTIMPL.into());
            }
            return Ok(());
        }
        self.resets.get_or_init(Changes::subscribe);
        self.collect_resets(&mut state);
        state.added += 1;
        state.prune_dead();
        let pages = (span.start & !(PAGE - 1))..span.end;
        let mut offset = 0;
        let mapping = if let Some(backing) = texture.queue_mapping.get() {
            if backing.reservation != reservation {
                texture_rejection(texture, &span, None, "changed reservation for a shared image");
                return Err(E_NOTIMPL.into());
            }
            offset = backing.offset;
            None
        } else if reservation != 0 && super::page_windows::enabled() {
            let end = span.end.checked_next_multiple_of(PAGE).ok_or(E_INVALIDARG)?;
            Some(Companion::Made(match state.texture_window(device, reservation, pages.start..end) {
                Err(error) if error.code() == E_NOTIMPL => None,
                result => result?.map(|(window, at)| {
                    offset = at;
                    window
                }),
            }))
        } else if reservation != 0 && defer_page_buffers() && device::supports_texture_page_buffers(device) {
            let end = span.end.checked_next_multiple_of(PAGE).ok_or(E_INVALIDARG)?;
            let count = u32::try_from((end - pages.start) / PAGE).map_err(|_| E_INVALIDARG)?;
            Some(Companion::deferred(deferred_page_buffer(device, pages.start, count)))
        } else if reservation != 0 {
            let end = span.end.checked_next_multiple_of(PAGE).ok_or(E_INVALIDARG)?;
            let bytes = end - pages.start;
            let count = u32::try_from(bytes / PAGE).map_err(|_| E_INVALIDARG)?;
            Some(Companion::Made(
                match device::texture_page_buffer(device, bytes)?
                    .map(|native| state.register_buffer(device, pages.start, end, count, reservation, &native))
                    .transpose()
                {
                    // The host may substitute memory on import. The CPU-backed
                    // translated image still works for already retired queue uses.
                    Err(error) if error.code() == E_NOTIMPL => None,
                    result => result?,
                },
            ))
        } else {
            Some(Companion::Made(None))
        };
        // A format view shares the first view's backing (`Texture::shared`).
        let planned = mapping.as_ref().map_or_else(|| texture.has_queue_backing(), Companion::planned);
        state.check_pending_placement(reservation, pages, planned).inspect_err(|_| {
            texture_rejection(texture, &span, None, "mapping awaiting queue publication");
        })?;
        if reservation != 0 {
            if !planned {
                texture.install_pages(state.snapshot(reservation, span.clone()));
            }
            self.tracks_textures.store(true, Ordering::Release);
        } else if !state.published.is_empty() {
            let pages = state.snapshot(0, span.clone());
            if !pages.is_empty() {
                texture.install_pages(pages);
                self.tracks_textures.store(true, Ordering::Release);
            }
        }
        if let Some(buffer) = mapping {
            let _ = texture.queue_mapping.set(TextureBacking { reservation, buffer, offset });
        }
        state
            .textures
            .insert(key, TextureMapping { texture: Arc::downgrade(texture), reservation, range: span, reset: false });
        Ok(())
    }

    pub(crate) fn register_buffer(
        &self,
        device: &Device,
        base: u64,
        count: u32,
        native: &ID3D12Resource,
    ) -> Result<Arc<BufferMapping>> {
        let bytes = u64::from(count) * PAGE;
        let end = base.checked_add(bytes).ok_or(E_INVALIDARG)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.resets.get_or_init(Changes::subscribe);
        self.collect_resets(&mut state);
        state.prune();
        let reservation = device::gpu_reservation(base, bytes);
        state.register_buffer(device, base, end, count, reservation, native)
    }

    pub(crate) fn fixed_placement(&self, base: u64, bytes: u64) -> Result<Arc<FixedPlacement>> {
        let end = base.checked_add(bytes).ok_or(E_INVALIDARG)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.resets.get_or_init(Changes::subscribe);
        self.collect_resets(&mut state);
        state.prune_dead();
        let reservation = device::gpu_reservation(base, bytes);
        if bytes != 0
            && state
                .reservations
                .get(&reservation)
                .is_some_and(|record| record.pages.range((base & !(PAGE - 1))..end).next().is_some())
        {
            static OVER_PAGES: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&OVER_PAGES, || {
                format!("image placed over mapped pages {base:#x}..{end:#x}; it keeps its own device memory")
            });
        }
        let fixed = Arc::new(FixedPlacement { range: base..end, reservation });
        if reservation != 0 {
            state.fixed.push(Arc::downgrade(&fixed));
            state.added += 1;
        }
        Ok(fixed)
    }

    pub(super) fn apply(
        &self,
        device: &Device,
        queue: &Queue,
        mappings: &[Mapping],
        source: u64,
        pages: u32,
        flags: D3D12_TILE_MAPPING_FLAGS,
        activity: &mut QueueActivity,
    ) -> Result<()> {
        // Submission preparation takes this same lock before looking up guest
        // addresses. Hold it through publication so no list stages stale bytes.
        let guard = device.state.placements.lock_texture_remaps();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.resets.get_or_init(Changes::subscribe);
        self.collect_resets(&mut state);
        state.prune();
        let mut changes = BTreeMap::new();
        state.refresh_cpu_pages(device, &guard)?;
        state.gpu_updates(device, mappings, source, pages, &mut changes)?;
        self.needs_refresh.store(false, Ordering::Release);
        if changes.is_empty() {
            return Ok(());
        }
        self.has_updates.store(true, Ordering::Release);
        let mut host_textures = Vec::new();
        for mapping in state.textures.values() {
            let Some(texture) = mapping.texture.upgrade() else { continue };
            let Some(overlap) = mapping.overlap(&changes) else { continue };
            // The companion is a live BufferMapping. The native queue changes
            // its tiles between old and new readers, including behind a wait.
            if texture.has_queue_backing() {
                continue;
            }
            if !state.pending.is_empty() || !activity.retired(queue)? {
                texture_rejection(&texture, &overlap, Some(queue), "earlier queue work or page mapping");
                return Err(E_NOTIMPL.into());
            }
            guard.can_remap(&texture).inspect_err(|_| {
                texture_rejection(&texture, &overlap, Some(queue), "outstanding placed texture access");
            })?;
            host_textures.push((texture, mapping.reservation, mapping.range.clone()));
        }
        // A fresh queue, or one demonstrably past all earlier work, can bind
        // held physical pages directly. Otherwise a later GPU remap (even the
        // first one at that VA) can precede the copy through a guest fence.
        if changes.values().any(|u| u.source.is_some()) && activity.retired(queue)? {
            for update in changes.values_mut() {
                if let Some(source) = update.source.take() {
                    update.tile = source.resolve(&state.published)?;
                }
            }
        }
        if !host_textures.is_empty() {
            self.tracks_textures.store(true, Ordering::Release);
            return state.publish_textures(device, queue, host_textures, &mut changes, flags);
        }
        let worker = Retirement::for_queue(queue)?;
        // The native queue executes tile updates for buffers that already exist. The fence
        // also orders placement at this VA when no native resource exists yet.
        // SAFETY: the device is the guest queue's live native device.
        let fence: ID3D12Fence = unsafe { device.native.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let submission = state.last_submission.checked_add(1).ok_or(E_OUTOFMEMORY)?;
        state.last_submission = submission;
        let (holds, bound) = state.bind_live(device, queue, &changes, flags);
        let bound = match bound {
            Ok(bound) => bound,
            Err(error) => {
                std::mem::forget(holds);
                super::super::submit::reject(queue, error.code());
                return Err(error);
            }
        };
        *activity = QueueActivity::Work;
        if let Err(error) = crate::device::gpu_order::queue_signal(&queue.native, &fence, 1) {
            std::mem::forget(holds);
            super::super::submit::reject(queue, error.code());
            return Err(error);
        }
        for (&va, update) in &changes {
            state.pending.issue((update.reservation, va), submission);
        }
        PENDING.fetch_add(1, Ordering::AcqRel);
        State::store(&mut state.reservations, &changes);
        // SAFETY: the fence is live. At 1 all earlier queue operations have finished.
        if unsafe { fence.GetCompletedValue() } == 1 {
            let issued = state.last_buffer;
            return state
                .publish(&device.native, issued, !bound, submission, &mut changes)
                .inspect_err(|error| super::super::submit::reject(queue, error.code()));
        }
        let publication = Publication { state: self.state.clone(), submission, changes: Some(changes), all: !bound };
        let issued = state.last_buffer;
        let native = device.native.clone();
        let job =
            Job::new(&fence, holds, queue.state.placement.error.clone(), move || publication.publish(&native, issued));
        drop(state);
        worker.send(job).inspect_err(|error| super::super::submit::reject(queue, error.code()))?;
        // Work submitted after the mapping, including a title fence signal, must see
        // it in every buffer created while earlier queue work was still in flight.
        // The worker signals this fence after publishing the new bindings.
        crate::device::gpu_order::queue_wait(&queue.native, &fence, 2)
            .inspect_err(|error| super::super::submit::reject(queue, error.code()))?;
        super::super::queue_trace::waited(&queue.native, "page mapping publication", &fence, 2);
        Ok(())
    }
}

fn texture_rejection(texture: &Texture, overlap: &Range<u64>, queue: Option<&Queue>, reason: &str) {
    if crate::diagnostics::logging() {
        let desc = &texture.desc;
        crate::diagnostics::log(&format!(
            "translated texture page mapping rejected: {reason}, queue={:?} overlap={:#x}..{:#x} dimension={} {}x{}x{} format={} layout={:#x}",
            queue.map(|q| q.state.kind.0),
            overlap.start,
            overlap.end,
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.Format.0,
            desc.Layout.0
        ));
    }
}

/// Bind many tiles of one reserved buffer. Tiles that follow each other in the
/// buffer and in the same heap become one range, and each heap (or the null
/// mapping) is one `UpdateTileMappings`: a host sparse bind per call is what
/// the queue waits for, where the console only writes page-table entries.
pub(crate) fn update_tiles(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    tiles: &[(u32, Option<&GpuTile>)],
    flags: D3D12_TILE_MAPPING_FLAGS,
) {
    for (heap, runs) in tile_runs(tiles) {
        let coordinates: Vec<_> =
            runs.iter().map(|run| D3D12_TILED_RESOURCE_COORDINATE { X: run.index, ..Default::default() }).collect();
        let sizes: Vec<_> =
            runs.iter().map(|run| D3D12_TILE_REGION_SIZE { NumTiles: run.count, ..Default::default() }).collect();
        let kind = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
        let kinds = vec![kind; runs.len()];
        let starts: Vec<u32> = runs.iter().map(|run| run.offset).collect();
        let counts: Vec<u32> = runs.iter().map(|run| run.count).collect();
        let regions = u32::try_from(runs.len()).expect("tile runs fit a u32");
        // SAFETY: each coordinate and size names a run of tiles inside this registered reserved buffer, and
        // the matching range starts at the run's first tile in `heap` (or is a null mapping without one), with
        // the same tile count; every array holds `regions` entries.
        unsafe {
            queue.UpdateTileMappings(
                resource,
                regions,
                Some(coordinates.as_ptr()),
                Some(sizes.as_ptr()),
                heap.as_ref(),
                regions,
                Some(kinds.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                flags,
            );
        }
    }
}

/// A run of buffer tiles bound to consecutive tiles of one heap.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TileRun {
    pub(crate) index: u32,
    pub(crate) offset: u32,
    pub(crate) count: u32,
}

/// Group `tiles` into runs, then the runs by heap (`None` for null tiles), in
/// the order each heap first appears.
pub(crate) fn tile_runs(tiles: &[(u32, Option<&GpuTile>)]) -> Vec<(Option<ID3D12Heap>, Vec<TileRun>)> {
    let mut sorted: Vec<_> = tiles.to_vec();
    sorted.sort_by_key(|&(index, _)| index);
    let mut groups: Vec<(Option<ID3D12Heap>, Vec<TileRun>)> = Vec::new();
    let mut last: Option<(Option<usize>, u32, u32)> = None;
    for (index, tile) in sorted {
        let bound = tile.map(GpuTile::bound);
        let heap = bound.as_ref().map(|(heap, _)| windows::core::Interface::as_raw(heap).addr());
        let offset = bound.as_ref().map_or(0, |&(_, offset)| offset);
        let follows = last.is_some_and(|(h, i, o)| h == heap && i + 1 == index && (heap.is_none() || o + 1 == offset));
        let at = match groups
            .iter()
            .position(|(g, _)| g.as_ref().map(|h| windows::core::Interface::as_raw(h).addr()) == heap)
        {
            Some(at) => at,
            None => {
                groups.push((bound.map(|(heap, _)| heap), Vec::new()));
                groups.len() - 1
            }
        };
        let runs = &mut groups[at].1;
        match runs.last_mut() {
            Some(run) if follows => run.count += 1,
            _ => runs.push(TileRun { index, offset, count: 1 }),
        }
        last = Some((heap, index, offset));
    }
    groups
}

mod vram;
pub(crate) use vram::before_release as vram_before_release;

#[cfg(test)]
#[path = "../../tests/commands/page_mapping_publication.rs"]
mod tests;
