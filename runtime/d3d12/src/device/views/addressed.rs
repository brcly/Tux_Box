//! Views of buffers and textures named by guest address.
use super::*;
use crate::device::Access;

#[repr(C)]
pub(in super::super) struct AddressSrv {
    pub(super) view: D3D12_SHADER_RESOURCE_VIEW_DESC,
    pub(super) address: u64,
}

/// A live buffer already registered over `bytes` at `address`, without importing.
/// The nearest entry can be a smaller resource placed inside an earlier import,
/// so a few preceding entries are checked. Reusing the covering import matters:
/// on hosts that mirror section-backed pages, a second import is a separate copy.
fn covering_buffer(
    device: &Device,
    address: u64,
    bytes: u64,
    stride: u32,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<std::sync::Arc<TextureAddress>> {
    let at = usize::try_from(address).expect("64-bit usize");
    device.state.texture_addresses.preceding_entries(at, 8).into_iter().find(|entry| {
        if entry.is_stale() {
            return false;
        }
        // A buffer over a reservation outlives its view (`gpu_tiles::Recent`);
        // the reservation may have gone and another taken its addresses.
        if entry
            .gpu_mapping
            .as_ref()
            .is_some_and(|mapping| super::super::gpu_reservation(address, bytes) != mapping.reservation())
        {
            return false;
        }
        // SAFETY: the resource is live; the call only reads its description.
        let host = unsafe { entry.native.GetDesc() };
        host.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && host.Flags.0 & flags.0 == flags.0
            && entry.offset(address).is_multiple_of(u64::from(stride))
            && entry.offset(address).checked_add(bytes).is_some_and(|end| end <= host.Width)
    })
}

/// `read_only`: only a shader reads the buffer (an SRV), so a GPU
/// reservation's view may share a window buffer that is never published.
/// Anything the GPU writes, such as a label, needs a buffer of its own.
pub(super) fn buffer_at(
    device: &Device,
    address: u64,
    bytes: u64,
    stride: u32,
    required: bool,
    flags: D3D12_RESOURCE_FLAGS,
    read_only: bool,
) -> windows::core::Result<Option<std::sync::Arc<TextureAddress>>> {
    located_buffer(device, address, bytes, stride, required, flags, read_only, Access::Gpu)
}

/// `buffer_at` for `access`: a buffer the CPU maps is an import of committed
/// memory wherever XMem mapped it (`gpu_page_for`).
#[allow(clippy::too_many_arguments)]
fn located_buffer(
    device: &Device,
    address: u64,
    bytes: u64,
    stride: u32,
    required: bool,
    flags: D3D12_RESOURCE_FLAGS,
    read_only: bool,
    access: Access,
) -> windows::core::Result<Option<std::sync::Arc<TextureAddress>>> {
    use windows::Win32::Foundation::E_INVALIDARG;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    // An address view of no elements still names a buffer. At a page start no
    // import covers, 0 bytes made a buffer of width 0, which the host refuses,
    // and the view's creation failed. One byte imports one 64 KiB page.
    let bytes = bytes.max(1);
    // Only an import has a CPU mapping.
    let reachable = |entry: &std::sync::Arc<TextureAddress>| access == Access::Gpu || entry.buffer_heap.is_some();
    if let Some(entry) = covering_buffer(device, address, bytes, stride, flags).filter(reachable) {
        return Ok(Some(entry));
    }
    // FirstElement is measured in whole records. If the guest's suballocation
    // starts between records relative to a 64 KiB page, place the buffer at
    // the guest byte offset using the adapter's tight buffer alignment.
    let nearest = address & !0xffff;
    let tight = !(address - nearest).is_multiple_of(u64::from(stride));
    let Some(region) = committed_region(address, |at| super::super::gpu_page_for(at, access), query_region) else {
        if super::super::gpu_reservation(address, bytes) != 0 {
            // A guest GPU-only VA cannot be sent directly to a desktop GPU. A
            // sparse buffer over the reservation follows its page mappings.
            return match super::super::gpu_buffer_for_view(device, address, bytes, flags, read_only)? {
                Some(buffer) => Ok(Some(buffer)),
                None => Err(windows::Win32::Foundation::E_NOTIMPL.into()),
            };
        }
        return if required { Err(E_INVALIDARG.into()) } else { Ok(None) };
    };
    let host = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let origin = region.AllocationBase.addr() as u64;
    let import = |page: u64, tight: bool| -> windows::core::Result<std::sync::Arc<TextureAddress>> {
        let mut host = host;
        // D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT (Agility SDK 617).
        host.Flags = D3D12_RESOURCE_FLAGS(flags.0 | if tight { 0x400 } else { 0 });
        host.Width = bytes.checked_add(address - page).ok_or(E_INVALIDARG)?;
        if !tight {
            host.Width = host.Width.checked_next_multiple_of(65536).ok_or(E_INVALIDARG)?;
        }
        let (native, heap) =
            super::super::heap::import_buffer_with_heap(device, page, &host, D3D12_RESOURCE_STATE_COMMON, "view")?;
        Ok(TextureAddress::with_heap(
            device,
            &native,
            usize::try_from(page).expect("64-bit usize"),
            false,
            None,
            None,
            None,
            0,
            Some(heap),
        ))
    };
    if !tight {
        return import(nearest, false).map(Some);
    }
    let mut probe = host;
    probe.Flags = D3D12_RESOURCE_FLAGS(flags.0 | 0x400) | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    // SAFETY: the description is a local; the call only computes a size.
    let info = unsafe { device.native.GetResourceAllocationInfo(0, std::slice::from_ref(&probe)) };
    let close = if info.Alignment == 0 || info.SizeInBytes == u64::MAX {
        None
    } else {
        // Search no further than a single period of the alignment congruence.
        (0..info.Alignment.min((address - origin) / u64::from(stride) + 1))
            .map(|n| address - n * u64::from(stride))
            .find(|&base| (base - origin).is_multiple_of(info.Alignment))
    };
    let first = match close {
        Some(page) => import(page, true),
        None => Err(E_INVALIDARG.into()),
    };
    let error = match first {
        Ok(entry) => return Ok(Some(entry)),
        Err(error) => error,
    };
    // No nearby start works. An earlier page boundary of the same allocation
    // can still put the view on a whole element.
    let earlier = earlier_page(address, stride, origin);
    let second = earlier.map(|page| import(page, false));
    static NOTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if NOTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
        crate::diagnostics::log(&format!(
            "buffer import at {address:#x} bytes={bytes:#x} stride={stride}: tight start {close:?} alignment={:#x} failed {:?}; allocation={origin:#x} region={:#x}; earlier page {earlier:?} {}",
            info.Alignment,
            error.code(),
            region.RegionSize,
            match &second {
                Some(Ok(_)) => "worked",
                Some(Err(_)) => "failed",
                None => "unavailable",
            }
        ));
    }
    match second {
        Some(result) => result.map(Some),
        None => Err(error),
    }
}

/// The closest 64 KiB boundary at or after `origin` from which `address` is a
/// whole number of elements away.
pub(super) fn earlier_page(address: u64, stride: u32, origin: u64) -> Option<u64> {
    let stride = u64::from(stride.max(1));
    let nearest = address & !0xffff;
    // Page offsets repeat modulo the stride within `stride` pages.
    (0..stride)
        .map_while(|pages| nearest.checked_sub(pages * 65536).filter(|&page| page >= origin))
        .find(|&page| (address - page).is_multiple_of(stride))
}

/// How far past a root SRV or UAV address the host maps title memory. A root
/// descriptor has no size, and a console shader reads title memory as far past
/// it as the title placed data: ProjectScarlett reads per-instance records
/// 80 KiB past one. A one-page import faults there, or reads whatever import
/// the host placed next to it.
pub(super) const ROOT_VIEW_REACH: u64 = 4 << 20;

/// The memory region at `at`, as VirtualQuery reports it.
fn query_region(at: u64) -> Option<windows::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut region = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: the query writes at most the size passed into the local `MEMORY_BASIC_INFORMATION`, for any
    // address.
    (unsafe { VirtualQuery(Some(at as _), &mut region, size_of_val(&region)) } != 0).then_some(region)
}

/// The region at `at` when it is committed memory to import. A page XMem
/// keeps in a graphics reservation without mapping it (`unmapped_gpu_page`)
/// is not, and is answered without `query`, which is slow there (see
/// `unmapped_gpu_page` in the heap module). Nor is a page of a graphics heap
/// XMem made of its own pages (`gpu_page`): a view there takes the
/// reservation's page-mapped buffer, as its textures do.
pub(super) fn committed_region(
    at: u64,
    gpu_page: impl FnOnce(u64) -> bool,
    query: impl FnOnce(u64) -> Option<windows::Win32::System::Memory::MEMORY_BASIC_INFORMATION>,
) -> Option<windows::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    if gpu_page(at) {
        return None;
    }
    query(at).filter(|region| region.State == windows::Win32::System::Memory::MEM_COMMIT)
}

/// The import, as start and length, that maps a root SRV or UAV at `address`:
/// whole 64 KiB pages of the committed run holding it, which begins in the
/// allocation at `allocation` and ends at `end`. The import starts at a
/// reach-aligned page, so that later bindings nearby reuse it, when the memory
/// from there to `address` is committed (`committed_end` gives the end of the
/// committed run at an address, `None` if it is not committed), and otherwise
/// at the address's own page. It spans twice the reach, clipped to the run.
/// `None` when no whole committed page holds `address`.
/// The allocation holding committed `at`, and where the committed run from
/// `at` ends, or `limit` once it reaches that far. `None` when `at` is not
/// committed. The run goes on through every region of the same allocation:
/// VirtualQuery splits a run where only the protection changes, as it does
/// around a page XMem's section watch keeps read-only, and a root window must
/// not shrink with it.
pub(super) fn committed_run(at: u64, limit: u64) -> Option<(u64, u64)> {
    use windows::Win32::System::Memory::MEMORY_BASIC_INFORMATION;
    let committed = |at: u64| committed_region(at, |at| super::super::gpu_page_for(at, Access::Gpu), query_region);
    // `BaseAddress` is the queried page; the region continues for `RegionSize`.
    let region_end =
        |region: &MEMORY_BASIC_INFORMATION| (region.BaseAddress.addr() as u64).checked_add(region.RegionSize as u64);
    let first = committed(at)?;
    let mut end = region_end(&first)?;
    while end < limit
        && let Some(next) = committed(end)
        && next.AllocationBase == first.AllocationBase
    {
        end = region_end(&next)?;
    }
    Some((first.AllocationBase.addr() as u64, end))
}

pub(super) fn root_view_window(
    address: u64,
    allocation: u64,
    end: u64,
    committed_end: impl FnOnce(u64) -> Option<u64>,
) -> Option<(u64, u64)> {
    let page = address & !0xffff;
    let lowest = allocation.checked_next_multiple_of(0x10000)?;
    let mut start = (address & !(ROOT_VIEW_REACH - 1)).max(lowest).min(page);
    if start < page && committed_end(start).is_none_or(|run_end| run_end <= address) {
        start = page;
    }
    let span =
        start.checked_add(2 * ROOT_VIEW_REACH).map_or(end, |limit| limit.min(end)).saturating_sub(start) & !0xffff;
    (start <= address && address < start + span).then_some((start, span))
}

/// The buffer a root view at `address` binds: a live one that `covering`
/// finds over the given reach of bytes from `address`, or a new import of
/// the `(start, span)` that `window` returns. `None` when `window` finds no
/// committed memory there.
pub(super) fn root_view_import<T>(
    address: u64,
    mut covering: impl FnMut(u64) -> Option<T>,
    window: impl FnOnce() -> Option<(u64, u64)>,
    import: impl FnOnce(u64, u64) -> windows::core::Result<T>,
) -> windows::core::Result<Option<T>> {
    // The window reaches at most `ROOT_VIEW_REACH` past the address, so a
    // live buffer over all of that serves any window, and finding one first
    // skips the VirtualQuery walk: each call takes Wine's address-space lock,
    // and XMem's section watch splits title memory into many regions to walk.
    if address != 0
        && let Some(found) = covering(ROOT_VIEW_REACH)
    {
        return Ok(Some(found));
    }
    let Some((start, span)) = window() else {
        return Ok(None);
    };
    let reach = ROOT_VIEW_REACH.min(start + span - address);
    covering(reach).map_or_else(|| import(start, span), Ok).map(Some)
}

/// A buffer whose `GetGPUVirtualAddress` value is `address`. That value is a
/// host GPU address, not title memory: widening it to the root-view window
/// imports whatever committed range the number falls in, and NVIDIA rejects
/// the command list (`0x80070057`) when that import is not a buffer.
fn recorded_buffer(
    device: &Device,
    address: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<std::sync::Arc<TextureAddress>> {
    let at = usize::try_from(address).expect("64-bit usize");
    device.state.texture_addresses.preceding_entries(at, 8).into_iter().find(|entry| {
        if entry.is_stale() || entry.buffer_heap.is_some() {
            return false;
        }
        // SAFETY: the resource is live; the call only reads its description.
        let host = unsafe { entry.native.GetDesc() };
        host.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && host.Flags.0 & flags.0 == flags.0
            && entry.offset(address) < host.Width
    })
}

/// The host address of a root SRV or UAV at title address `address`, with up
/// to `ROOT_VIEW_REACH` bytes behind it mapped (see `root_view_window`) in a
/// buffer with `flags`. An address outside committed memory is resolved as
/// before. A non-null address waits for a pending page mapping over that
/// window before the query, so the span and any reused import are the mapping
/// that has landed. An address already reported for a buffer binds that buffer.
///
/// # Safety
///
/// `device_ptr` must point to a live guest `Device`.
pub(crate) unsafe fn root_view_address(
    device_ptr: *mut c_void,
    address: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<(Option<ID3D12Resource>, u64)> {
    use windows::Win32::Foundation::E_INVALIDARG;
    // SAFETY: the caller passes a live guest `Device` (`# Safety`).
    let device = unsafe { &*device_ptr.cast::<Device>() };
    if let Some(entry) = recorded_buffer(device, address, flags) {
        // SAFETY: the resource is live; the call only reads its GPU address.
        let host = unsafe { entry.native.GetGPUVirtualAddress() } + entry.offset(address);
        device.state.command_imports.lock().unwrap_or_else(|e| e.into_inner()).keep(&entry);
        return Ok((Some(entry.native.clone()), host));
    }
    let limit = (address & !(ROOT_VIEW_REACH - 1)).saturating_add(2 * ROOT_VIEW_REACH);
    let window = || {
        (address != 0).then(|| committed_run(address, limit)).flatten().and_then(|(allocation, end)| {
            root_view_window(address, allocation, end, |start| committed_run(start, limit).map(|(_, end)| end))
        })
    };
    // A root SRV or CBV is only read, so one in a GPU reservation can share a
    // window buffer: a buffer of its own per draw made the render thread
    // create, bind and wait for a sparse buffer each time.
    let read_only = !flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let entry = root_view_import(
        address,
        |reach| covering_buffer(device, address, reach, 1, flags),
        window,
        |start, span| buffer_at(device, start, span, 1, false, flags, read_only)?.ok_or(E_INVALIDARG.into()),
    )?;
    let Some(entry) = entry else {
        return imported(device, address, 1, flags, read_only);
    };
    // SAFETY: the resource is live; the call only reads its GPU address.
    let host = unsafe { entry.native.GetGPUVirtualAddress() } + entry.offset(address);
    device.state.command_imports.lock().unwrap_or_else(|e| e.into_inner()).keep(&entry);
    Ok((Some(entry.native.clone()), host))
}

/// # Safety
///
/// `device` must point to a live guest `Device`.
pub(crate) unsafe fn command_buffer_address(
    device: *mut c_void,
    address: u64,
    bytes: u64,
) -> windows::core::Result<(Option<ID3D12Resource>, u64)> {
    // SAFETY: forwarded from the caller (`# Safety`).
    unsafe { command_buffer_address_flags(device, address, bytes, D3D12_RESOURCE_FLAG_NONE) }
}

/// As `command_buffer_address`, for a command that needs `flags` on the buffer.
///
/// # Safety
///
/// `device` must point to a live guest `Device`.
pub(crate) unsafe fn command_buffer_address_flags(
    device: *mut c_void,
    address: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<(Option<ID3D12Resource>, u64)> {
    // SAFETY: the caller passes a live guest `Device` (`# Safety`).
    imported(unsafe { &*device.cast::<Device>() }, address, bytes, flags, false)
}

/// As `command_buffer_address`, for a buffer the CPU reads through its own
/// mapping (`Map`), such as the word a memory wait compares.
///
/// # Safety
///
/// `device` must point to a live guest `Device`.
pub(crate) unsafe fn mapped_buffer_address(
    device: *mut c_void,
    address: u64,
    bytes: u64,
) -> windows::core::Result<(Option<ID3D12Resource>, u64)> {
    // SAFETY: the caller passes a live guest `Device` (`# Safety`).
    let device = unsafe { &*device.cast::<Device>() };
    let Some(buffer) =
        located_buffer(device, address, bytes, 1, false, D3D12_RESOURCE_FLAG_NONE, false, Access::Mapped)?
    else {
        return Ok((None, address));
    };
    // SAFETY: the resource is live; the call only reads its GPU address.
    let host = unsafe { buffer.native.GetGPUVirtualAddress() } + buffer.offset(address);
    device.state.command_imports.lock().unwrap_or_else(|e| e.into_inner()).keep(&buffer);
    Ok((Some(buffer.native.clone()), host))
}

fn imported(
    device: &Device,
    address: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    read_only: bool,
) -> windows::core::Result<(Option<ID3D12Resource>, u64)> {
    let Some(buffer) = buffer_at(device, address, bytes, 1, false, flags, read_only)? else {
        return Ok((None, address));
    };
    // SAFETY: the resource is live; the call only reads its GPU address.
    let host = unsafe { buffer.native.GetGPUVirtualAddress() } + buffer.offset(address);
    device.state.command_imports.lock().unwrap_or_else(|e| e.into_inner()).keep(&buffer);
    Ok((Some(buffer.native.clone()), host))
}

/// Where a linear CPU upload should land. Textures are resolved before buffers
/// so a placed image is not imported as a buffer over its guest pages.
pub(crate) enum LinearResource {
    Buffer { resource: ID3D12Resource, offset: u64 },
    Texture { resource: ID3D12Resource, placed: Option<std::sync::Arc<super::super::placement::Texture>>, offset: u64 },
}

pub(super) fn texture_address_covering(device: &Device, address: u64, bytes: u64) -> Option<LinearResource> {
    let entry = device.state.texture_addresses.preceding(usize::try_from(address).expect("64-bit usize"))?;
    // SAFETY: the resource is live; the call only reads its description.
    let desc = unsafe { entry.native.GetDesc() };
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || address < entry.base as u64 {
        return None;
    }
    let offset = address - entry.base as u64;
    let end = offset.checked_add(bytes)?;
    let info = super::super::allocation::allocation_info_for(&device.native, 0, &desc);
    let covers =
        if info.SizeInBytes != 0 && info.SizeInBytes != u64::MAX { end <= info.SizeInBytes } else { offset == 0 };
    covers.then(|| LinearResource::Texture { resource: entry.native.clone(), placed: None, offset })
}

/// # Safety
///
/// `device_ptr` must point to a live guest `Device`.
pub(crate) unsafe fn linear_resource(
    device_ptr: *mut c_void,
    address: u64,
    bytes: u64,
) -> windows::core::Result<LinearResource> {
    use windows::Win32::Foundation::E_INVALIDARG;
    if address == 0 || bytes == 0 {
        return Err(E_INVALIDARG.into());
    }
    // SAFETY: the caller passes a live guest `Device` (`# Safety`).
    let device = unsafe { &*device_ptr.cast::<Device>() };
    if let Some(texture) = device.state.placements.covering(address, bytes) {
        return Ok(LinearResource::Texture {
            offset: address - texture.address,
            resource: texture.native.clone(),
            placed: Some(texture),
        });
    }
    if let Some(texture) = texture_address_covering(device, address, bytes) {
        return Ok(texture);
    }
    // SAFETY: forwarded from the caller (`# Safety`).
    let (buffer, host) = unsafe { command_buffer_address(device_ptr, address, bytes)? };
    let Some(buffer) = buffer else {
        crate::diagnostics::recording_error(format_args!(
            "slot 62 address {address:#x} ({bytes:#x} bytes) is not a buffer or texture"
        ));
        return Err(E_INVALIDARG.into());
    };
    // SAFETY: the resource is live; the call only reads its GPU address.
    let base = unsafe { buffer.GetGPUVirtualAddress() };
    let Some(offset) = host.checked_sub(base) else {
        return Err(E_INVALIDARG.into());
    };
    Ok(LinearResource::Buffer { resource: buffer, offset })
}

pub(super) fn buffer_stride(view: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<u32> {
    // SAFETY: every arm of this union is plain data (integers or an optional interface pointer the title
    // supplied), so reading the arm its type names is defined.
    let buffer = unsafe { view.Anonymous.Buffer };
    element_stride(view.Format.0, buffer.StructureByteStride)
}

pub(super) fn element_stride(format: i32, structure_stride: u32) -> Option<u32> {
    if structure_stride != 0 {
        return (structure_stride <= 2048).then_some(structure_stride);
    }
    Some(match format {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 67 | 87..=93 => 4,
        48..=59 | 85 | 86 | 115 => 2,
        60..=65 => 1,
        _ => return None,
    })
}

pub(super) fn rebase_view(window: (u64, u64), format: i32, structure_stride: u32, first: u64, elements: u32) -> u64 {
    let (prefix, width) = window;
    let stride = element_stride(format, structure_stride)
        .map(u64::from)
        .unwrap_or_else(|| fail_call(format_args!("unsupported placed buffer view stride for format {format}")));
    if !prefix.is_multiple_of(stride) || first.checked_add(u64::from(elements)).is_none_or(|end| end > width / stride) {
        fail_call(format_args!(
            "placed buffer view outside element range: prefix={prefix}, width={width}, stride={stride}, first={first}, count={elements}"
        ));
    }
    first + prefix / stride
}

pub(super) enum PlacedView<'a> {
    Elements(u64, Option<ID3D12Resource>),
    Displaced(&'a AddressViews, u64, u32),
}

pub(super) fn placed_view<'a>(
    device: &'a Device,
    address: &TextureAddress,
    width: u64,
    format: i32,
    stride: u32,
    first: u64,
    count: u32,
    view_flags: i32,
    flags: D3D12_RESOURCE_FLAGS,
) -> PlacedView<'a> {
    // Check the guest view against its own allocation before importing an alias.
    let first = rebase_view((0, width), format, stride, first, count);
    let element = element_stride(format, stride).expect("validated element stride");
    if address.buffer_offset.is_multiple_of(element.into()) {
        return PlacedView::Elements(first + address.buffer_offset / u64::from(element), None);
    }
    let mode = AddressViews::get(device);
    if mode.supports(format, view_flags, stride, count) {
        return PlacedView::Displaced(mode, address.buffer_offset, element);
    }
    // FirstElement advances by whole records. An alternate buffer placed on
    // the same XMem pages can supply the missing byte displacement.
    let base = address.base as u64;
    let heap = address.buffer_heap.as_ref().unwrap_or_else(|| {
        fail_call(format_args!("reserved buffer with a displaced view needs byte-offset descriptor support"))
    });
    let heap_base = (base - address.buffer_offset) & !65535;
    let (alias, extra) =
        heap.buffer_alias(&device.native, base - heap_base, width, element, flags).unwrap_or_else(|e| {
            fail_call(format_args!("buffer view alias at {base:#x} width={width} stride={element}: {:?}", e.code()))
        });
    PlacedView::Elements(first + extra, Some(alias))
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn address_srv(
    device: &Device,
    resource_desc: &D3D12_RESOURCE_DESC,
    desc: &AddressSrv,
    mut handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let _write = super::super::descriptor_paging::Write::new(&device.state.descriptor_arenas, &mut handle);
    let stride = (desc.view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER).then(|| buffer_stride(&desc.view)).flatten();
    super::creation::record_stride(device, &_write, handle, stride);
    check_destination(handle);
    let mut view = desc.view;
    let mut byte_view = None;
    let buffer_view =
        resource_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER;
    let imported = if desc.address != 0 && buffer_view {
        let stride = buffer_stride(&view)
            .unwrap_or_else(|| fail_call(format_args!("unsupported address SRV format {}", view.Format.0)));
        // SAFETY: every arm of this union is plain data (integers or an optional interface pointer the title
        // supplied), so reading the arm its type names is defined.
        let buffer = unsafe { view.Anonymous.Buffer };
        rebase_view(
            (0, resource_desc.Width),
            view.Format.0,
            buffer.StructureByteStride,
            buffer.FirstElement,
            buffer.NumElements,
        );
        // Byte-offset descriptors can share the original pages even when no
        // host placement boundary is a whole number of records from the VA.
        let mode = AddressViews::get(device);
        let placement_stride =
            if mode.supports(view.Format.0, buffer.Flags.0, buffer.StructureByteStride, buffer.NumElements) {
                1
            } else {
                stride
            };
        let region = || {
            use windows::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            let mut r = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: the query writes at most the size passed into the local `MEMORY_BASIC_INFORMATION`, for
            // any address.
            unsafe { VirtualQuery(Some(desc.address as _), &mut r, size_of_val(&r)) };
            (r.AllocationBase.addr(), r.BaseAddress.addr(), r.RegionSize, r.State.0, r.Protect.0)
        };
        let entry = match buffer_at(
            device,
            desc.address,
            resource_desc.Width,
            placement_stride,
            true,
            D3D12_RESOURCE_FLAG_NONE,
            true,
        ) {
            Ok(Some(entry)) => entry,
            Ok(None) => fail_call(format_args!(
                "import SRV at {:#x} produced no buffer ({} bytes)",
                desc.address, resource_desc.Width
            )),
            Err(error) => match srv_mirror(device, desc.address, resource_desc.Width) {
                Ok(created) => created,
                Err(mirror_error) => fail_call(format_args!(
                    "import SRV at {:#x}, {} bytes stride={stride} fmt={} first={} count={} failed {:?} (mirror {:?}; {}; region {:#x?}, placement stride {})",
                    desc.address,
                    resource_desc.Width,
                    view.Format.0,
                    buffer.FirstElement,
                    buffer.NumElements,
                    error.code(),
                    mirror_error.code(),
                    mode.name(),
                    region(),
                    placement_stride
                )),
            },
        };
        let offset = entry.offset(desc.address);
        if offset.is_multiple_of(u64::from(stride)) {
            view.Anonymous.Buffer.FirstElement = buffer.FirstElement + offset / u64::from(stride);
        } else {
            byte_view = Some((mode, offset, stride));
        }
        Some(entry)
    } else {
        None
    };
    let existing = if buffer_view {
        None
    } else {
        device.state.texture_addresses.preceding(usize::try_from(desc.address).expect("64-bit usize")).filter(|entry| {
            // SAFETY: the resource is live; the call only reads its description.
            unsafe { entry.native.GetDesc() }.Dimension == resource_desc.Dimension && entry.offset(desc.address) == 0
        })
    };
    let placed = if desc.address != 0 && existing.is_none() && imported.is_none() {
        Some(device.state.placements.mapped_texture(device, desc.address, resource_desc,
            D3D12_RESOURCE_STATE_COMMON, None)
            .unwrap_or_else(|e| fail_call(format_args!("address-only texture SRV at {:#x}, {}x{} format={} layout={:#x} dimension={} slices={} mips={} samples={}/{} alignment={:#x} flags={:#x} view={}: {:?}", desc.address, resource_desc.Width, resource_desc.Height, resource_desc.Format.0, resource_desc.Layout.0, resource_desc.Dimension.0, resource_desc.DepthOrArraySize, resource_desc.MipLevels, resource_desc.SampleDesc.Count, resource_desc.SampleDesc.Quality, resource_desc.Alignment, resource_desc.Flags.0, view.ViewDimension.0, e.code()))))
    } else {
        None
    };
    let owner = placed.clone().map(|texture| DescriptorBacking::Placed { _texture: texture }).or_else(|| {
        imported
            .as_ref()
            .or(existing.as_ref())
            .cloned()
            .map(|address| DescriptorBacking::Registered { _address: address, _counter: None })
    });
    let access = imported.as_ref().and_then(|entry| {
        let stride = u64::from(buffer_stride(&desc.view)?);
        // SAFETY: imported is only set for a buffer SRV.
        let buffer = unsafe { desc.view.Anonymous.Buffer };
        super::super::shader_buffers::BufferUse::view(
            &entry.native,
            entry.offset(desc.address).saturating_add(buffer.FirstElement.saturating_mul(stride)),
            u64::from(buffer.NumElements) * stride,
            false,
        )
    });
    device.state.imported_views.store(handle.ptr, DescriptorBacking::srv(owner, access, Some(&view)));
    device.state.blas.views.store(handle.ptr, None);
    device.state.placements.views.set(handle.ptr, placed.as_ref(), false);
    let native = existing
        .as_ref()
        .map(|e| &e.native)
        .or_else(|| placed.as_ref().map(|p| &p.native))
        .or_else(|| imported.as_ref().map(|e| &e.native));
    crate::diagnostics::display::texture_view(handle.ptr, native, Some(view.Format.0));
    if let Some((mode, offset, stride)) = byte_view {
        mode.create_srv(device, native.expect("buffer import retained"), view, offset, stride, handle).unwrap_or_else(
            |e| {
                fail_call(format_args!(
                    "byte-offset SRV at {:#x} offset={offset} stride={stride}: {:?}",
                    desc.address,
                    e.code()
                ))
            },
        );
    } else {
        // SAFETY: `view` is a local description, `native` null or a live resource, and `handle` the title's
        // CPU descriptor handle (the proxy contract).
        unsafe { device.native.CreateShaderResourceView(native, Some(&view), handle) };
    }
}

/// `D3D12XBOX_UNORDERED_ACCESS_VIEW_DESC`: the standard description followed
/// by the buffer's address, an optional counter address and a memory type.
#[repr(C)]
pub(in super::super) struct AddressUav {
    pub(super) view: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    pub(super) address: u64,
    pub(super) counter_address: u64,
    pub(super) memory_type: u32,
}

/// CreatePlacedRawUnorderedAccessViewX (device slot 71): a buffer UAV at a
/// guest address. The imported buffer must allow unordered access, so an
/// earlier read-only import of the same pages is not reused. A start that no
/// import puts on a whole element takes a byte-offset descriptor where the
/// host has one, as address SRVs do. Texture UAVs and counters are refused
/// rather than guessed.
///
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn address_uav(
    device: &Device,
    resource_desc: &D3D12_RESOURCE_DESC,
    desc: &AddressUav,
    mut handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let _write = super::super::descriptor_paging::Write::new(&device.state.descriptor_arenas, &mut handle);
    let stride = (desc.view.ViewDimension == D3D12_UAV_DIMENSION_BUFFER)
        // SAFETY: every arm of this union is plain data (integers or an optional interface pointer the title
        // supplied), so reading the arm its type names is defined.
        .then(|| element_stride(desc.view.Format.0, unsafe { desc.view.Anonymous.Buffer }.StructureByteStride))
        .flatten();
    super::creation::record_stride(device, &_write, handle, stride);
    check_destination(handle);
    if desc.address == 0
        || desc.counter_address != 0
        || resource_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || desc.view.ViewDimension != D3D12_UAV_DIMENSION_BUFFER
    {
        fail_call(format_args!(
            "unsupported address UAV: address={:#x} counter={:#x} resource dimension={} view dimension={}",
            desc.address, desc.counter_address, resource_desc.Dimension.0, desc.view.ViewDimension.0
        ));
    }
    let mut view = desc.view;
    // SAFETY: every arm of this union is plain data (integers or an optional interface pointer the title
    // supplied), so reading the arm its type names is defined.
    let buffer = unsafe { view.Anonymous.Buffer };
    let stride = element_stride(view.Format.0, buffer.StructureByteStride)
        .unwrap_or_else(|| fail_call(format_args!("unsupported address UAV format {}", view.Format.0)));
    rebase_view(
        (0, resource_desc.Width),
        view.Format.0,
        buffer.StructureByteStride,
        buffer.FirstElement,
        buffer.NumElements,
    );
    let mode = AddressViews::get(device);
    let placement_stride =
        if mode.supports(view.Format.0, buffer.Flags.0, buffer.StructureByteStride, buffer.NumElements) {
            1
        } else {
            stride
        };
    let entry = match buffer_at(
        device,
        desc.address,
        resource_desc.Width,
        placement_stride,
        true,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        false,
    ) {
        Ok(Some(entry)) => entry,
        Ok(None) => fail_call(format_args!(
            "import UAV at {:#x} produced no buffer ({} bytes)",
            desc.address, resource_desc.Width
        )),
        Err(error) => fail_call(format_args!(
            "import UAV at {:#x}, {} bytes stride={stride} fmt={} first={} count={} failed {:?}",
            desc.address,
            resource_desc.Width,
            view.Format.0,
            buffer.FirstElement,
            buffer.NumElements,
            error.code()
        )),
    };
    let offset = entry.offset(desc.address);
    let byte_view = !offset.is_multiple_of(u64::from(stride));
    if byte_view && placement_stride != 1 {
        fail_call(format_args!(
            "address UAV at {:#x} starts {offset} bytes into its buffer, not a whole {stride}-byte element",
            desc.address
        ));
    }
    if !byte_view {
        view.Anonymous.Buffer.FirstElement = buffer.FirstElement + offset / u64::from(stride);
    }
    if let Some(raw) = super::super::allocation::packed_uav_raw_format(view.Format)
        && !super::super::dxgi::supports_native_packed_uav(device, view.Format)
    {
        view.Format = raw;
    }
    crate::diagnostics::display::texture_view(handle.ptr, None, None);
    device.state.imported_views.store(
        handle.ptr,
        DescriptorBacking::buffer(
            Some(DescriptorBacking::Registered { _address: entry.clone(), _counter: None }),
            super::super::shader_buffers::BufferUse::view(
                &entry.native,
                offset.saturating_add(buffer.FirstElement.saturating_mul(u64::from(stride))),
                u64::from(buffer.NumElements) * u64::from(stride),
                true,
            ),
            None,
        ),
    );
    device.state.blas.views.store(handle.ptr, None);
    device.state.placements.views.set(handle.ptr, None, true);
    if byte_view {
        mode.create_uav(device, &entry.native, None, view, offset, stride, handle).unwrap_or_else(|e| {
            fail_call(format_args!(
                "byte-offset UAV at {:#x} offset={offset} stride={stride}: {:?}",
                desc.address,
                e.code()
            ))
        });
    } else {
        // SAFETY: `view` is a local description, `entry.native` a live resource, and `handle` the title's CPU
        // descriptor handle (the proxy contract).
        unsafe { device.native.CreateUnorderedAccessView(Some(&entry.native), None, Some(&view), handle) };
    }
}
