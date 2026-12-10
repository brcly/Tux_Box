//! Importing title memory as a buffer.
use super::*;

// This trace identifies which provider path called the native import API.
// Opt-in and capped; never log the host address or alter the return code.
pub(super) fn trace_import_failure(source: &'static str, api: &'static str, size: u64, status: HRESULT) {
    use crate::diagnostics::{Seen, Sighting};
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_TRACE_HEAP_IMPORTS").as_deref() == Ok("1"));
    static SEEN: Seen<(&'static str, &'static str, u64, u32, u64)> = Seen::new(256);
    if !*ENABLED || !crate::diagnostics::logging() {
        return;
    }
    let caller = crate::survey::title_rva().unwrap_or(0) as u64;
    let key = (source, api, size, status.0.cast_unsigned(), caller);
    match SEEN.sight(&key) {
        Sighting::New => crate::diagnostics::log(&format!(
            "heap import failure source={source} api={api} bytes={size} hr={:#010x} caller={caller:#x}",
            status.0.cast_unsigned()
        )),
        Sighting::Full => crate::diagnostics::log("heap import trace capped at 256 distinct failures"),
        Sighting::Repeat => (),
    }
}

// This holder is also the key for the weak single-page import cache. Its
// last native resource releases both the heap reference and the VA pin.
// Native heaps own their `BackingGuard` (`ShadowPages` + `Hold`) via
// `SetPrivateDataInterface`, so the host memory stays pinned until every
// native heap reference (including vkd3d-proton's internal `resource->heap`
// during resource destruction) is released.
pub(in super::super) struct ImportedHeap {
    pub(super) native: ID3D12Heap,
    piece_heaps: Vec<Arc<super::pages::PieceHeap>>,
    pub(super) _pin: ImportPin,
    // The host memory the heap was imported from (or mirrors).
    memory: u64,
    // The pages the GPU reads stay mapped while the heap lives: a host copy of
    // them (see `shadowed`), or title pages under an xmem hold.
    held: bool,
}

impl ImportedHeap {
    pub(super) fn direct(
        native: ID3D12Heap,
        pin: ImportPin,
        backing: super::backing::Backing,
    ) -> windows::core::Result<Self> {
        let held = backing.hold.is_some();
        if let Some(guard) = BackingGuard::new(None, backing.hold) {
            attach_heap_guard(&native, &guard)?;
        }
        Ok(Self { native, piece_heaps: Vec::new(), _pin: pin, memory: backing.address, held })
    }

    pub(in super::super) fn pages_held(&self) -> bool {
        self.held
    }

    pub(super) fn shadowed(
        native: ID3D12Heap,
        pin: ImportPin,
        shadow: Arc<super::shadow::ShadowPages>,
        backing: super::backing::Backing,
    ) -> windows::core::Result<Self> {
        if let Some(guard) = BackingGuard::new(Some(shadow), backing.hold) {
            attach_heap_guard(&native, &guard)?;
        }
        Ok(Self { native, piece_heaps: Vec::new(), _pin: pin, memory: backing.address, held: true })
    }

    pub(super) fn scattered(
        native: ID3D12Heap,
        piece_heaps: Vec<Arc<super::pages::PieceHeap>>,
        pin: ImportPin,
    ) -> Self {
        Self {
            native,
            piece_heaps,
            _pin: pin,
            memory: 0,
            // Its pieces are opened under the buffer's xmem hold.
            held: true,
        }
    }

    /// Whether a later import of the same guest pages, now backed by
    /// `memory`, can reuse this heap.
    pub(super) fn reusable_for(&self, memory: u64) -> bool {
        self.piece_heaps.is_empty() && self.is_live() && self.memory == memory
    }
}

/// Import a 64 KiB-aligned buffer whose XMem backings span multiple discrete
/// host runs by mapping each piece heap into a `CreateReservedResource` buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn import_scattered_buffer(
    native_device: &ID3D12Device,
    page_pools: &super::pages::PagePools,
    offset: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    runs: Vec<super::backing::BackingRun>,
    hold: super::backing::Hold,
    pin: ImportPin,
    source: &'static str,
    check_mirror: bool,
) -> windows::core::Result<(ID3D12Resource, Arc<ImportedBuffer>)> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    // Declare `guard` before `piece_heaps`, `heaps`, and `resource` so error drops
    // release `resource`, then `heaps`/`piece_heaps`, and local `guard` last.
    let guard = BackingGuard::new(None, Some(hold)).expect("hold present");
    let granularity = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    if offset != 0 || runs.len() < 2 || desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width == 0 {
        return Err(E_NOTIMPL.into());
    }
    let sized: ID3D12Device13 = native_device.cast().map_err(|_| E_NOTIMPL)?;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the feature record is a local of the size passed.
    if unsafe {
        native_device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            u32::try_from(size_of_val(&options)).expect("a small record"),
        )
    }
    .is_err()
        || options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_1.0
    {
        return Err(E_NOTIMPL.into());
    }
    let mut piece_heaps = Vec::new();
    let mut heaps = Vec::new();
    piece_heaps.try_reserve_exact(runs.len()).map_err(|_| E_OUTOFMEMORY)?;
    heaps.try_reserve_exact(runs.len()).map_err(|_| E_OUTOFMEMORY)?;
    let pin_live = pin.live_flag();
    for run in &runs {
        let end = run.address.checked_add(run.bytes).ok_or(E_INVALIDARG)?;
        let userptr_pin = super::super::placement::lazy::pin_userptr(run.address..end);
        validate_shared_range(run.address, end)?;
        let mirror = check_mirror && super::shadow::contains_mapped_pages(run.address, run.bytes);
        let piece = page_pools.import_piece(
            &sized,
            run.address,
            run.bytes,
            &guard,
            Arc::clone(&pin_live),
            source,
            mirror,
            Some(userptr_pin),
        )?;
        let tiles = u32::try_from(run.bytes / granularity).map_err(|_| E_INVALIDARG)?;
        heaps.push((piece.native.clone(), tiles));
        piece_heaps.push(piece);
    }
    let reserved_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: desc.Width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 & super::super::format::HOST_FLAGS),
    };
    let mut resource = None;
    // SAFETY: `reserved_desc` is a local and `resource` a local output.
    unsafe { native_device.CreateReservedResource(&reserved_desc, state, None, &mut resource)? };
    let resource: ID3D12Resource = resource.ok_or(E_POINTER)?;
    super::super::allocation::map_reserved_tiles(native_device, &resource, &heaps)?;
    drop(heaps);
    let primary = piece_heaps[0].native.clone();
    let heap = Arc::new(ImportedHeap::scattered(primary, piece_heaps, pin));
    let import = match attach_import(&resource, &heap) {
        Ok(import) => import,
        Err(error) => {
            drop(resource);
            return Err(error);
        }
    };
    static SCATTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    trace_buffer_path("imported_scattered", &SCATTERED, source, desc.Width);
    Ok((resource, import))
}

// Slot 44 places a tiled resource at a title-selected virtual address. An
// unrelated allocation would lose texture contents and subsequent page remaps.
pub(in super::super) fn import_buffer_with_heap(
    device: &Device,
    address: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    source: &'static str,
) -> windows::core::Result<(ID3D12Resource, Arc<ImportedHeap>)> {
    // XMem stops watching imported pages for CPU writes unless told that
    // this host's imports leave the write watch alone. Say so before the
    // import takes its hold.
    super::super::placement::held_pages_watchable(|| super::super::host_profile::quiet_imports(device));
    let import = import_buffer(device, address, desc, state, source)?;
    guard_fixed_resource(device, address, desc.Width, &import.0)?;
    // The GPU can write this memory with no CPU store for a write watch to
    // see, so a placed texture over these bytes goes by the provider's
    // records. How far they reach depends on who asked: only a buffer placed
    // with a layout has a proxy that names its guest range in a copy.
    use super::super::placement::gpu_writes::{Reach, writable};
    let unordered = desc.Flags.0 & super::super::format::HOST_FLAGS & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    let reach = match source {
        "place_virtual_layout" | "view" if unordered => Reach::Unordered,
        "place_virtual_layout" | "view" => Reach::Named,
        _ => Reach::Unnamed,
    };
    writable(address..address.saturating_add(desc.Width), reach, &import.1);
    device.state.shader_imports.add(
        &import.0,
        address,
        desc.Width,
        unordered,
        crate::device::shader_buffers::Backing::Fixed(Arc::downgrade(&import.1)),
    );
    Ok((import.0, import.1.heap.clone()))
}

/// A buffer over title memory from `base`, a 64 KiB page, to `end`, for the
/// provider's own copies into it (`queue_copies::into_title`). It is no title
/// import: nothing notes it as GPU-written memory (`gpu_writes`), so it keeps
/// no texture from waiting to be published (`lazy`).
pub(in super::super) fn title_buffer(device: &Device, base: u64, end: u64) -> windows::core::Result<ID3D12Resource> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    // As for a title import: XMem is told first whether this host's imports
    // leave its write watch alone.
    super::super::placement::held_pages_watchable(|| super::super::host_profile::quiet_imports(device));
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: end.checked_sub(base).ok_or(E_INVALIDARG)?,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // The resource keeps its import alive (`attach_import`).
    import_buffer(device, base, &desc, D3D12_RESOURCE_STATE_COMMON, "publication").map(|(resource, _)| resource)
}

fn import_buffer(
    device: &Device,
    address: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    source: &'static str,
) -> windows::core::Result<(ID3D12Resource, Arc<ImportedBuffer>)> {
    use windows::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};

    let granularity = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let base = address & !(granularity - 1);
    let offset = address - base;
    // The console also places small buffers directly at sub-page addresses.
    // Let the host validate its actual tight alignment for the selected offset.
    let tight = if !offset.is_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)) {
        D3D12_RESOURCE_FLAGS(0x400)
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    // Console-only bits stay on the guest's description, not the host's.
    let host_desc = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 & super::super::format::HOST_FLAGS)
            | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
            | tight,
        ..*desc
    };
    // SAFETY: the description is a local; the call only computes a size.
    let info = unsafe { device.native.GetResourceAllocationInfo(0, &[host_desc]) };
    if info.SizeInBytes == u64::MAX || info.Alignment == 0 || !offset.is_multiple_of(info.Alignment) {
        return Err(E_INVALIDARG.into());
    }
    let size = offset
        .checked_add(info.SizeInBytes)
        .and_then(|end| end.checked_next_multiple_of(granularity))
        .ok_or(E_INVALIDARG)?;
    crate::diagnostics::watch("imported buffer", address, info.SizeInBytes, || {
        format!("width={:#x} flags={:#x} state={:#x}", desc.Width, desc.Flags.0, state.0)
    });
    let pin = GPU_APERTURE.pin(base, size)?;
    // GPU work through a host import must see the same bytes as GPU tiles:
    // these pages leave video memory and stay out (`vram_tiles`).
    super::gpu_tiles::vram_tiles::claim_guest(base, size);
    // Import the memory behind these pages: the address may be one of several
    // GPU aliases of it (see `backing`). Without XMem's backing exports this
    // is the address itself.
    let backing = match super::backing::acquire_backing(base, size)? {
        super::backing::AcquiredBacking::Contiguous(backing) => backing,
        super::backing::AcquiredBacking::Scattered { runs, hold } => {
            super::super::host_profile::report(device);
            let check_mirror =
                super::super::host_profile::needs_mirror(super::super::host_profile::section_import(device));
            return import_scattered_buffer(
                &device.native,
                &device.state.page_pools,
                offset,
                desc,
                state,
                runs,
                hold,
                pin,
                source,
                check_mirror,
            );
        }
    };
    let memory = backing.address;
    let end = memory.checked_add(size).ok_or(E_INVALIDARG)?;
    let mut userptr_pin = Some(super::super::placement::lazy::pin_userptr(memory..end));
    validate_shared_range(memory, end)?;
    super::super::host_profile::report(device);
    // A host whose GPU cannot read the guest's section views gets a mirrored copy.
    let mirror = super::super::host_profile::needs_mirror(super::super::host_profile::section_import(device))
        && super::shadow::contains_mapped_pages(memory, size);
    // A guest can place thousands of tiny resources in one multi-GiB XMem
    // reservation. Pin only the pages needed by this resource on the adapter.
    let heap = if let Ok(sized) = device.native.cast::<ID3D12Device13>() {
        device.state.page_pools.import(&sized, base, backing, size, pin, source, mirror, userptr_pin)?
    } else {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: the query writes at most the size passed into the local `MEMORY_BASIC_INFORMATION`, for any
        // address.
        if unsafe { VirtualQuery(Some(memory as _), &mut region, size_of_val(&region)) } == 0
            || region.AllocationBase as u64 != memory
            || region.RegionSize as u64 != size
        {
            return Err(E_NOTIMPL.into());
        }
        let host: ID3D12Device3 = device.native.cast()?;
        if mirror {
            super::shadow::open_shadow_legacy(&host, backing, size, pin, source)?
        } else {
            // SAFETY: `region` came from VirtualQuery on committed memory, so `AllocationBase` starts a live
            // allocation in this process for the driver to map.
            let native = unsafe { host.OpenExistingHeapFromAddress(region.AllocationBase) }.inspect_err(|error| {
                trace_import_failure(source, "legacy", size, error.code());
            })?;
            if let Some(pin) = userptr_pin.take() {
                attach_userptr_pin(&native, pin)?;
            }
            Arc::new(ImportedHeap::direct(native, pin, backing)?)
        }
    };
    let mut resource = None;
    // SAFETY: the heap is live, the description a local, and the output a local.
    unsafe { device.native.CreatePlacedResource(&heap.native, offset, &host_desc, state, None, &mut resource)? };
    let resource: ID3D12Resource = resource.ok_or(E_POINTER)?;
    // Placed resources borrow their heap. Keep the imported CPU allocation's
    // heap alive through the final native resource reference (including views).
    let import = attach_import(&resource, &heap)?;
    static IMPORTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    trace_buffer_path("imported", &IMPORTED, source, desc.Width);
    Ok((resource, import))
}

pub(super) fn device_buffer(
    device: &Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let host =
        D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 & super::super::format::HOST_FLAGS), ..*desc };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let mut native = None;
    // SAFETY: the heap properties and description are locals, and `native` a local output.
    unsafe { device.native.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &host, state, None, &mut native)? };
    let native: ID3D12Resource = native.ok_or(windows::core::Error::from(E_POINTER))?;
    crate::device::charges::committed(&device.native, &native, &heap, crate::device::charges::Category::ImportCopy);
    Ok(native)
}

// A late commitment must return the heap as well as the resource. The
// layout-based guest address registry uses that heap to reject stale imports.
pub(super) fn import_with_commit(
    device: &Device,
    address: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    source: &'static str,
) -> windows::core::Result<(ID3D12Resource, Arc<ImportedHeap>)> {
    match import_buffer_with_heap(device, address, desc, state, source) {
        Ok(import) => Ok(import),
        Err(error) => {
            // GPU-mappable reservations have an independent CPU mapping. An
            // unsuccessful GPU import must not commit an unmapped CPU page.
            if gpu_reservation(address, desc.Width) != 0 {
                return Err(error);
            }
            let base = address & !0xffff;
            let offset = address - base;
            // Match the native import's size/alignment query. Do not commit
            // guessed ranges for invalid descriptors or overflowing addresses.
            let tight = if offset != 0 { D3D12_RESOURCE_FLAGS(0x400) } else { D3D12_RESOURCE_FLAG_NONE };
            let legacy = D3D12_RESOURCE_DESC {
                Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 & super::super::format::HOST_FLAGS),
                ..*desc
            };
            let host =
                D3D12_RESOURCE_DESC { Flags: legacy.Flags | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | tight, ..legacy };
            // SAFETY: the description is a local; the call only computes a size.
            let info = unsafe { device.native.GetResourceAllocationInfo(0, &[host]) };
            let size = (info.SizeInBytes != u64::MAX && info.Alignment != 0 && offset.is_multiple_of(info.Alignment))
                .then(|| offset.checked_add(info.SizeInBytes)?.checked_next_multiple_of(65536))
                .flatten()
                .or_else(|| {
                    // Preserve the legacy commitment attempt for stand-in
                    // compatibility when host import alignment is unavailable.
                    // Strict diagnostic mode never commits a guessed span.
                    if strict_buffer_import() {
                        return None;
                    }
                    // SAFETY: the description is a local; the call only computes a size.
                    let info = unsafe { device.native.GetResourceAllocationInfo(0, std::slice::from_ref(&legacy)) };
                    let bytes = if info.SizeInBytes == u64::MAX { desc.Width } else { info.SizeInBytes };
                    offset.checked_add(bytes)?.checked_next_multiple_of(65536)
                });
            if let Some(size) = size
                && let Some(import) = retry_with_committed_pages(base, size, || {
                    import_buffer_with_heap(device, address, desc, state, source)
                })
            {
                static COMMITTED: std::sync::Once = std::sync::Once::new();
                crate::diagnostics::log_once(&COMMITTED, || {
                    format!("placed buffer at {address:#x} bytes={} committed reserved guest pages", desc.Width)
                });
                static RETRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                trace_buffer_path("commit_retry", &RETRIED, source, desc.Width);
                return Ok(import);
            }
            Err(error)
        }
    }
}

// Commit the guest pages this import needs and retry once. A failed retry
// leaves those pages committed, as before. `None` means nothing there was
// reserved, or the retry failed; either way the caller keeps the original
// error.
fn retry_with_committed_pages<T>(
    base: u64,
    bytes: u64,
    mut import: impl FnMut() -> windows::core::Result<T>,
) -> Option<T> {
    // Hold the title's hang watchdog across the commit-and-retry block: a
    // native import over committed guest pages can outlast it. The initial
    // import attempt never pauses the title.
    let _pause = crate::title_watchdog::pause();
    let commit = GuestCommit::commit(base, bytes)?;
    match import() {
        Ok(import) => Some(import),
        Err(_) => {
            let committed = commit.bytes();
            static FAILED: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FAILED, || {
                format!("buffer import failed after committing {committed} guest page bytes; kept them committed")
            });
            None
        }
    }
}

pub(super) fn buffer_standin(
    device: &Device,
    address: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    source: &'static str,
    error: windows::core::Error,
) -> windows::core::Result<ID3D12Resource> {
    static FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static REJECTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if strict_buffer_import() {
        trace_buffer_path("strict_rejected", &REJECTED, source, desc.Width);
        return Err(error);
    }
    let native = device_buffer(device, desc, state)?;
    guard_fixed_resource(device, address, desc.Width, &native)?;
    trace_buffer_path("device_standin", &FALLBACK, source, desc.Width);
    static DEVICE: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&DEVICE, || {
        format!(
            "placed buffer at {address:#x} bytes={} is not importable guest memory ({:?}); using a device buffer",
            desc.Width,
            error.code()
        )
    });
    Ok(native)
}

impl ImportedHeap {
    /// False once a page remap replaced the pages this heap was imported from.
    pub(in super::super) fn is_live(&self) -> bool {
        self._pin.is_live()
    }

    pub(in super::super) fn buffer_alias(
        self: &Arc<Self>,
        device: &ID3D12Device,
        offset: u64,
        width: u64,
        stride: u32,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> windows::core::Result<(ID3D12Resource, u64)> {
        if !self.piece_heaps.is_empty() {
            return Err(E_NOTIMPL.into());
        }
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAGS(0x400) | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | flags,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: the description is a local; the call only computes a size.
        let align = unsafe { device.GetResourceAllocationInfo(0, &[desc]) }.Alignment;
        if !align.is_power_of_two() {
            return Err(E_INVALIDARG.into());
        }
        let stride = u64::from(stride);
        let first = (0..align.min(offset / stride + 1))
            .find(|n| (offset - n * stride).is_multiple_of(align))
            .ok_or(E_INVALIDARG)?;
        let start = offset - first * stride;
        desc.Width = width.checked_add(first * stride).ok_or(E_INVALIDARG)?;
        // SAFETY: the description is a local; the call only computes a size.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
        if info.Alignment == 0 || !start.is_multiple_of(info.Alignment)
            // SAFETY: the resource is live; the call only reads its description.
            || start.checked_add(info.SizeInBytes).is_none_or(|end| end > unsafe { self.native.GetDesc() }.SizeInBytes)
        {
            return Err(E_INVALIDARG.into());
        }
        let mut alias = None;
        // SAFETY: the heap is live, the description a local, and the output a local.
        unsafe {
            device.CreatePlacedResource(&self.native, start, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut alias)?
        };
        let alias = alias.ok_or(E_POINTER)?;
        attach_import(&alias, self)?;
        Ok((alias, first))
    }
}

#[cfg(test)]
#[path = "../../tests/device/heap_import.rs"]
mod tests;
