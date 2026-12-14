//! Host tile heaps for the Xbox GPU page table. A physical backing hold lives
//! on each heap, independently of the CPU mapping at the destination VA.
use super::*;
use windows::Win32::Foundation::ERROR_INVALID_ADDRESS;

pub(crate) mod vram_tiles;

pub(super) const TILE_BYTES: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;

/// XMem hands out physical pages in 2 MiB clusters of 32 tiles and maps each
/// cluster once as a shared GPU view. A title streams by remapping these pages constantly (on the
/// console a page-table write), and a host heap per page made every remap its
/// own sparse bind and every page its own driver allocation. Tiles of one
/// cluster share a heap instead, so a run of pages is one bound range.
const CLUSTER_BYTES: u64 = 2 << 20;

/// A mapping this small is one of XMem's shared GPU views of a section and is
/// imported whole: every page of it then shares one heap.
const WHOLE_VIEW_BYTES: u64 = 256 << 20;

#[derive(Clone)]
pub(crate) struct GpuTile {
    piece: Arc<pages::PieceHeap>,
    /// The tile's index inside `piece`.
    offset: u32,
    address: u64,
    /// The page's own XMem hold and lazy-publication pin, when `piece` is a
    /// cluster heap the page shares with others.
    _page: Option<Arc<PageHold>>,
    /// What every tile of this host page shares: its copy in video memory,
    /// while it has one (`vram_tiles`).
    slot: Option<Arc<vram_tiles::Attachment>>,
}

struct PageHold {
    _guard: Arc<BackingGuard>,
    _pin: super::super::placement::lazy::UserptrPin,
}

impl GpuTile {
    pub(crate) fn host_address(&self) -> u64 {
        self.address
    }

    pub(crate) fn read(&self, offset: u64, out: &mut [u8]) -> bool {
        offset.checked_add(out.len() as u64).is_some_and(|end| end <= TILE_BYTES)
            && (vram_tiles::read(self, offset, out) || backing::read_host(self.address + offset, out).is_ok())
    }

    pub(crate) fn write(&self, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        if offset.checked_add(bytes.len() as u64).is_none_or(|end| end > TILE_BYTES) {
            return Err(E_INVALIDARG.into());
        }
        if vram_tiles::write(self, offset, bytes) == vram_tiles::Wrote::Home {
            return Ok(());
        }
        backing::write_host_slice(self.address + offset, bytes)
    }

    /// The heap GPU work reaches this page in, and the page's index there for
    /// an `UpdateTileMappings` range start: its copy in video memory while it
    /// has one (`vram_tiles`).
    pub(crate) fn bound(&self) -> (ID3D12Heap, u32) {
        match self.page_slot().and_then(|slot| slot.copy()) {
            Some(copy) => copy.bound(),
            None => (self.piece.native.clone(), self.offset),
        }
    }

    /// The host page's own heap, which `offset` indexes.
    fn host_heap(&self) -> &ID3D12Heap {
        &self.piece.native
    }

    /// A tile of `heap`, at index `offset`, for the host page at `address`.
    #[cfg(test)]
    pub(crate) fn for_test(heap: ID3D12Heap, offset: u32, address: u64) -> Self {
        Self { piece: Arc::new(pages::PieceHeap { native: heap }), offset, address, _page: None, slot: None }
    }

    /// The slot this page's tiles share, while copies are on.
    pub(crate) fn page_slot(&self) -> Option<&Arc<vram_tiles::PageSlot>> {
        self.slot.as_ref().map(|attached| &attached.slot)
    }
}

/// The host range one heap should import for the page at `page`: the whole
/// mapping holding it when that is small (XMem's shared 2 MiB section views),
/// or the 2 MiB-aligned window around it inside a larger allocation. `None`
/// when that range is not committed, shared memory the GPU can read directly.
fn shared_window(device: &Device, page: u64) -> Option<(u64, u64)> {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let query = |at: u64| {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery only inspects the memory map and fills a local record.
        let filled = unsafe { VirtualQuery(Some(at as _), &mut region, size_of_val(&region)) };
        (filled != 0).then_some(region)
    };
    let own = query(page)?;
    let allocation = own.AllocationBase as u64;
    let first = query(allocation)?;
    let span = allocation..allocation.checked_add(first.RegionSize as u64)?;
    if first.State != MEM_COMMIT || !span.contains(&page) {
        return None;
    }
    let (start, end) = if span.end - span.start <= WHOLE_VIEW_BYTES {
        (span.start, span.end)
    } else {
        let start = (page & !(CLUSTER_BYTES - 1)).max(span.start);
        (start, start.checked_add(CLUSTER_BYTES)?.min(span.end))
    };
    let mirrored = shadow::contains_mapped_pages(start, end - start)
        && super::super::host_profile::needs_mirror(super::super::host_profile::section_import(device));
    (start.is_multiple_of(TILE_BYTES)
        && end.is_multiple_of(TILE_BYTES)
        && validate_shared_range(start, end).is_ok()
        && !mirrored)
        .then_some((start, end - start))
}

pub(in crate::device) fn unbacked_reservation_page(address: u64) -> bool {
    use windows::Win32::System::Memory::{MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut region = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQuery only inspects the memory map and fills a local record.
    let queried = unsafe { VirtualQuery(Some(address as _), &mut region, size_of_val(&region)) };
    queried != 0
        && region.State == MEM_RESERVE
        && (region.BaseAddress as u64)
            .checked_add(region.RegionSize as u64)
            .is_some_and(|end| address.checked_add(TILE_BYTES).is_some_and(|page_end| end >= page_end))
        && gpu_reservation(address, TILE_BYTES) != 0
}

/// Import one physical page. A reservation without a backing starts with a
/// NULL tile. An ordinary host pointer has no XMem hold that pins its memory.
pub(crate) fn gpu_tile(device: &Device, address: u64) -> windows::core::Result<Option<GpuTile>> {
    if !address.is_multiple_of(TILE_BYTES) || address.checked_add(TILE_BYTES).is_none() {
        return Err(E_INVALIDARG.into());
    }
    super::super::placement::held_pages_watchable(|| super::super::host_profile::quiet_imports(device));
    let backing = match backing::acquire_tile(address) {
        Ok(backing::AcquiredBacking::Contiguous(value)) => value,
        Ok(backing::AcquiredBacking::Scattered { .. }) => return Err(E_INVALIDARG.into()),
        // XMem can keep an unmapped CPU view committed for an earlier import.
        // Its physical page table is authoritative for an aperture it owns.
        Err(e)
            if e.code() == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0)
                && gpu_reservation(address, TILE_BYTES) != 0 =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    let Some(guard) = BackingGuard::new(None, backing.hold) else {
        return if unbacked_reservation_page(address) { Ok(None) } else { Err(E_NOTIMPL.into()) };
    };
    let base = backing.address;
    let end = base.checked_add(TILE_BYTES).ok_or(E_INVALIDARG)?;
    let userptr = super::super::placement::lazy::pin_userptr(base..end);
    validate_shared_range(base, end)?;
    if shadow::contains_mapped_pages(base, TILE_BYTES)
        && super::super::host_profile::needs_mirror(super::super::host_profile::section_import(device))
    {
        // A CPU-to-GPU mirror would lose writes through an alias on another queue.
        return Err(E_NOTIMPL.into());
    }
    let api = device.native.cast::<ID3D12Device13>().map_err(|_| E_NOTIMPL)?;
    if let Some((window, bytes)) = shared_window(device, base).filter(|&(_, bytes)| bytes > TILE_BYTES)
        && let Ok(piece) = device.state.page_pools.direct_piece(&api, window, bytes, &guard, "GPU page cluster", None)
    {
        let offset = u32::try_from((base - window) / TILE_BYTES).map_err(|_| E_INVALIDARG)?;
        let page = Arc::new(PageHold { _guard: guard, _pin: userptr });
        let tile = GpuTile { piece, offset, address: base, _page: Some(page), slot: None };
        return Ok(Some(vram_tiles::attach(&device.native, tile)));
    }
    device
        .state
        .page_pools
        .direct_piece(&api, base, TILE_BYTES, &guard, "GPU page mapping", Some(userptr))
        .map(|piece| GpuTile { piece, offset: 0, address: base, _page: None, slot: None })
        .map(|tile| Some(vram_tiles::attach(&device.native, tile)))
}

fn gpu_tile_tier(device: &Device) -> D3D12_TILED_RESOURCES_TIER {
    *device.state.gpu_tiles.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: the feature record is a writable local of the supplied size.
        let result = unsafe {
            device.native.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                u32::try_from(size_of_val(&options)).expect("a small record"),
            )
        };
        if result.is_ok() && device.native.cast::<ID3D12Device13>().is_ok() {
            options.TiledResourcesTier
        } else {
            D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED
        }
    })
}

pub(crate) fn supports_gpu_tiles(device: &Device) -> bool {
    gpu_tile_tier(device).0 >= D3D12_TILED_RESOURCES_TIER_1.0
}

/// Whether `texture_page_buffer` can give a buffer on this host.
pub(crate) fn supports_texture_page_buffers(device: &Device) -> bool {
    gpu_tile_tier(device).0 >= D3D12_TILED_RESOURCES_TIER_2.0
}

/// A private view of the same GPU pages as the translated image. A gather
/// can touch an unbound tile, whose zero reads and discarded stores need tier 2.
pub(crate) fn texture_page_buffer(device: &Device, bytes: u64) -> windows::core::Result<Option<ID3D12Resource>> {
    if gpu_tile_tier(device).0 < D3D12_TILED_RESOURCES_TIER_2.0 {
        return Ok(None);
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // A scatter dispatch writes the texture's bytes back in page order.
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut native = None;
    // SAFETY: the descriptor and output storage are valid for this call.
    unsafe { device.native.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut native)? };
    native.map(Some).ok_or_else(|| E_POINTER.into())
}

/// The GPU mapping can change under a recorded list, so its native resource
/// and GPU virtual address must remain stable for the life of the placement.
pub(super) fn sparse_buffer(
    device: &Device,
    address: u64,
    guest: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    publish: bool,
) -> windows::core::Result<Option<(ID3D12Resource, super::super::ResourceState)>> {
    Ok(sparse_address(device, address, guest, state, publish)?.map(|(native, buffer)| {
        (native, super::super::ResourceState::from(super::super::Backing::Addressed(buffer, *guest)))
    }))
}

/// A view named by a GPU-only address has no guest resource behind it. Give it
/// a sparse buffer that follows the reservation's page mappings, and publish
/// it so later views of the same range share it. The descriptor that holds
/// the view keeps it alive.
/// Views of a GPU reservation are created a few at a time by the thousand
/// while a title streams. A sparse buffer per view cost its own reserved
/// resource, tile binds and queue wait on the creating thread, so read-only
/// views share one buffer per window of the reservation.
const VIEW_WINDOW: u64 = 4 << 20;

struct WindowView {
    end: u64,
    flags: D3D12_RESOURCE_FLAGS,
    reservation: u64,
    buffer: std::sync::Weak<super::super::views::TextureAddress>,
}

type WindowViews = std::collections::HashMap<(usize, u64), Vec<WindowView>>;

static WINDOW_VIEWS: std::sync::LazyLock<std::sync::Mutex<WindowViews>> = std::sync::LazyLock::new(Default::default);

/// The window, as start and end, that a read-only view of `address..end`
/// shares: from the window boundary below `address` to a whole window past
/// `end`, or to the boundary at or after `end` where the reservation stops
/// sooner. `same(start, end)` says whether one reservation holds a range.
/// `None` when it holds no such window.
///
/// A root view has no size, and ProjectScarlett's shaders read records past
/// one: 0x51f0 bytes past a root view 0x41f0 below a boundary. A window that
/// ended at the boundary let the read reach whatever the host placed next, a
/// freed texture's pages (Xid 13). On the console it is the title's memory.
fn view_window(address: u64, end: u64, same: impl Fn(u64, u64) -> bool) -> Option<(u64, u64)> {
    let start = address & !(VIEW_WINDOW - 1);
    let fits = end.checked_next_multiple_of(VIEW_WINDOW)?;
    let reach = end.checked_add(VIEW_WINDOW)?.checked_next_multiple_of(VIEW_WINDOW)?;
    [reach, fits].into_iter().find(|&window_end| same(start, window_end)).map(|window_end| (start, window_end))
}

/// Exact view buffers made lately, kept alive past their descriptors so that
/// `covering_buffer` finds them for the next view of the same bytes.
/// ProjectScarlett writes the same small writable views again every frame
/// (run 568: 55 addresses, 96–576 bytes, 2,200–2,350 buffers per 10 s, each
/// made again under 1 s after the last). A descriptor alone held each buffer,
/// so the write dropped it, and the next view made a new sparse buffer whose
/// tile binding held the CPU signals queued behind it (2.6–3.5 s per 10 s,
/// run 567).
const RECENT_VIEWS: usize = 256;

/// The newest buffers by device and address, each with the reservation and
/// byte count it was made for.
pub(super) struct Recent<T> {
    kept: std::collections::HashMap<(usize, u64), (u64, u64, Arc<T>)>,
    order: std::collections::VecDeque<(usize, u64)>,
    limit: usize,
}

impl<T> Recent<T> {
    pub(super) fn new(limit: usize) -> Self {
        Self { kept: Default::default(), order: Default::default(), limit }
    }

    /// Keeps `buffer` in place of any older one for `key`, and lets the
    /// oldest go past the limit.
    pub(super) fn keep(&mut self, key: (usize, u64), reservation: u64, bytes: u64, buffer: Arc<T>) {
        if self.kept.insert(key, (reservation, bytes, buffer)).is_some() {
            self.order.retain(|kept| *kept != key);
        }
        self.order.push_back(key);
        while self.order.len() > self.limit {
            if let Some(oldest) = self.order.pop_front() {
                self.kept.remove(&oldest);
            }
        }
    }

    /// Lets go of every buffer whose bytes `current(address, bytes)` no
    /// longer puts in the reservation it was made for.
    pub(super) fn forget_moved(&mut self, current: impl Fn(u64, u64) -> u64) {
        self.kept.retain(|&(_, address), (reservation, bytes, _)| current(address, *bytes) == *reservation);
        let kept = &self.kept;
        self.order.retain(|key| kept.contains_key(key));
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.kept.len()
    }
}

static RECENT: std::sync::LazyLock<std::sync::Mutex<Recent<super::super::views::TextureAddress>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(Recent::new(RECENT_VIEWS)));

pub(crate) fn gpu_buffer_for_view(
    device: &Device,
    address: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    read_only: bool,
) -> windows::core::Result<Option<Arc<super::super::views::TextureAddress>>> {
    let desc = |width| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let exact = || {
        let made = sparse_address(device, address, &desc(bytes), D3D12_RESOURCE_STATE_COMMON, true)
            .map(|found| found.map(|(_, buffer)| buffer));
        if let Ok(Some(buffer)) = &made {
            let mut recent = RECENT.lock().unwrap_or_else(|error| error.into_inner());
            recent.forget_moved(gpu_reservation);
            recent.keep(
                (device.native.as_raw().addr(), address),
                gpu_reservation(address, bytes),
                bytes,
                buffer.clone(),
            );
        }
        made
    };
    let end = address.checked_add(bytes).ok_or(E_INVALIDARG)?;
    let reservation = gpu_reservation(address, bytes);
    // A store widens what write tracking watches to the whole buffer, and a
    // shared window is never published, so a GPU write through it would not
    // reach title memory: a label the CPU polls stayed zero.
    if !read_only || flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        return exact();
    }
    let window = (reservation != 0)
        .then(|| view_window(address, end, |from, to| gpu_reservation(from, to - from) == reservation))
        .flatten();
    let Some((start, window_end)) = window else {
        return exact();
    };
    let key = (device.native.as_raw().addr(), start);
    let lock = || WINDOW_VIEWS.lock().unwrap_or_else(|error| error.into_inner());
    let cached = |views: &WindowViews| {
        views.get(&key).and_then(|list| {
            list.iter().find_map(|view| {
                (view.end >= window_end && view.flags.contains(flags) && view.reservation == reservation)
                    .then(|| view.buffer.upgrade())
                    .flatten()
            })
        })
    };
    if let Some(found) = cached(&lock()) {
        return Ok(Some(found));
    }
    // Made without the lock: creation waits for the GPU, and other views
    // must not wait behind it. Two threads may both make one; the later
    // finds the first and drops its own.
    let Some((_, buffer)) =
        sparse_address(device, start, &desc(window_end - start), D3D12_RESOURCE_STATE_COMMON, false)?
    else {
        return exact();
    };
    let mut views = lock();
    if let Some(found) = cached(&views) {
        return Ok(Some(found));
    }
    let list = views.entry(key).or_default();
    list.retain(|view| view.buffer.strong_count() != 0);
    list.push(WindowView { end: window_end, flags, reservation, buffer: Arc::downgrade(&buffer) });
    Ok(Some(buffer))
}

fn sparse_address(
    device: &Device,
    address: u64,
    guest: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    publish: bool,
) -> windows::core::Result<Option<(ID3D12Resource, Arc<super::super::views::TextureAddress>)>> {
    let base = address & !(TILE_BYTES - 1);
    let offset = address - base;
    let width = offset.checked_add(guest.Width).ok_or(E_INVALIDARG)?;
    let size = width.checked_next_multiple_of(TILE_BYTES).ok_or(E_INVALIDARG)?;
    if guest.Width == 0 || gpu_reservation(base, size) == 0 {
        return Ok(None);
    }
    if !supports_gpu_tiles(device) {
        return Ok(None);
    }
    let tiles = u32::try_from(size / TILE_BYTES).map_err(|_| E_INVALIDARG)?;
    let desc = D3D12_RESOURCE_DESC {
        Width: width,
        Alignment: 0,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAGS(guest.Flags.0 & super::super::format::HOST_FLAGS),
        ..*guest
    };
    let mut native = None;
    // SAFETY: the native description and output are locals.
    unsafe { device.native.CreateReservedResource(&desc, state, None, &mut native)? };
    let native: ID3D12Resource = native.ok_or(E_POINTER)?;
    let mapping = device.state.gpu_mappings.register_buffer(device, base, tiles, &native)?;
    use super::super::placement::gpu_writes::{Reach, writable};
    let reach =
        if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) { Reach::Unordered } else { Reach::Named };
    writable(address..base.checked_add(width).ok_or(E_INVALIDARG)?, reach, &mapping);
    device.state.shader_imports.add(
        &native,
        base,
        width,
        desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        crate::device::shader_buffers::Backing::Sparse(Arc::downgrade(&mapping)),
    );
    let buffer = super::super::views::TextureAddress::mapped_buffer(device, &native, address, offset, mapping, publish);
    Ok(Some((native, buffer)))
}

/// A buffer addressed only by a recorded command has no guest-created
/// resource to keep its GPU mapping registered. Retain its ordinary resource
/// proxy with the allocator until the recording completes.
pub(crate) fn gpu_buffer_for_recording(
    device: &Device,
    address: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<Option<(ID3D12Resource, u64)>> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let Some((native, state)) = sparse_buffer(device, address, &desc, D3D12_RESOURCE_STATE_COMMON, false)? else {
        return Ok(None);
    };
    // SAFETY: the buffer is live and the call only reads its GPU address.
    let gpu = unsafe { native.GetGPUVirtualAddress() }.checked_add(address % TILE_BYTES).ok_or(E_INVALIDARG)?;
    let mut holder = core::ptr::null_mut();
    // SAFETY: RESOURCE is the guest resource table for this state. Wrap passes
    // its one COM reference to the local output, then to the allocator's holder.
    unsafe {
        wrap_pageable(Ok(native), &RESOURCE, device, state, &mut holder).ok()?;
        Ok(Some((ID3D12Resource::from_raw(holder), gpu)))
    }
}

#[cfg(test)]
#[path = "../../tests/device/heap_gpu_tiles.rs"]
mod tests;
