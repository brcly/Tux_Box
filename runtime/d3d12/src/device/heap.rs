//! Device memory heaps and resources sharing their native GPU allocation.
pub(in super::super) mod backing;
mod gpu_tiles;
mod import;
mod pages;
pub(crate) use backing::{Access, gpu_page_for, gpu_reservation};
pub(super) use gpu_tiles::unbacked_reservation_page;
pub(crate) use gpu_tiles::{
    GpuTile, gpu_buffer_for_recording, gpu_buffer_for_view, gpu_tile, supports_gpu_tiles,
    supports_texture_page_buffers, texture_page_buffer, vram_tiles,
};
mod render_ledger;
mod shadow;
mod virtual_place;
pub(super) use import::ImportedHeap;
use import::buffer_standin;
pub(super) use import::import_buffer_with_heap;
use import::import_with_commit;
pub(super) use import::title_buffer;
use import::trace_import_failure;
pub(super) use pages::PagePools;
pub(super) use pages::register_pages;
pub(super) use shadow::is_guest_readable;
pub(crate) use shadow::{has_shadow_imports, sync_shadow_imports};
pub(super) use virtual_place::place_virtual;
pub(super) use virtual_place::place_virtual_layout;

use super::{Device, Out, RESOURCE, identity, wrap_pageable};
use crate::commands::page_mapping::{GPU_APERTURE, ImportPin};
use crate::proxy::{Proxy, Slots, check_output, child_slots, unwrap};
use core::ffi::c_void;
use std::sync::Arc;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{ID3D12Pageable, *};
use windows::core::{GUID, HRESULT, Interface};

// Distinguish a successful import from a successful but unrelated device
// allocation. Keep default behaviour unchanged; strict mode is for diagnosis.
fn trace_buffer_path(path: &'static str, count: &std::sync::atomic::AtomicU64, source: &'static str, bytes: u64) {
    use std::sync::atomic::Ordering;
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_TRACE_BUFFER_BACKING").as_deref() == Ok("1"));
    if !*ENABLED || !crate::diagnostics::logging() {
        return;
    }
    let n = count.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    if n <= 8 || n.is_power_of_two() {
        crate::diagnostics::log(&format!("buffer backing path={path} count={n} source={source} bytes={bytes}"));
    }
}

fn strict_buffer_import() -> bool {
    static STRICT: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_REQUIRE_BUFFER_IMPORT").as_deref() == Ok("1"));
    *STRICT
}

const IMPORTED_HEAP: GUID = GUID::from_u128(0xc2a3c751_1d00_470c_8efd_5da145efd165);
const IMPORTED_BACKING: GUID = GUID::from_u128(0x8e4b912c_7a3f_4d9e_b512_6c8a0f3d2e19);
const USERPTR_RANGE: GUID = GUID::from_u128(0x9b7e2f41_3a6c_4d18_8f02_5e1c9d4a7b31);
const COMMITTED: GUID = GUID::from_u128(0x071c1ab8_fb96_4e54_b08a_a8ad2ddf7cfa);

pub(super) struct BackingGuard {
    _shadow: Option<Arc<shadow::ShadowPages>>,
    _backing: Option<backing::Hold>,
    _parent: Option<Arc<BackingGuard>>,
}

impl BackingGuard {
    fn new(shadow: Option<Arc<shadow::ShadowPages>>, backing: Option<backing::Hold>) -> Option<Arc<Self>> {
        if shadow.is_none() && backing.is_none() {
            return None;
        }
        Some(Arc::new(Self { _shadow: shadow, _backing: backing, _parent: None }))
    }

    fn with_parent(shadow: Arc<shadow::ShadowPages>, parent: &Arc<BackingGuard>) -> Arc<Self> {
        Arc::new(Self { _shadow: Some(shadow), _backing: None, _parent: Some(Arc::clone(parent)) })
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs), for an internal unit proxy's `QueryInterface`.
unsafe extern "system" fn unknown_query<N, S>(
    this: *mut Proxy<N, S>,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null (checked above) and writable (the proxy contract).
    unsafe { out.write(core::ptr::null_mut()) };
    if iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `iid` is non-null (checked above) and points to a GUID (the proxy contract).
    if unsafe { iid.read_unaligned() } != windows::core::IUnknown::IID {
        return windows::Win32::Foundation::E_NOINTERFACE;
    }
    // SAFETY: `this` is a live proxy, and `out` non-null and writable (the proxy contract).
    unsafe {
        crate::proxy::add_ref(this);
        out.write(this.cast());
    }
    windows::Win32::Foundation::S_OK
}

/// # Safety
///
/// `slots` must be a static vtable matching `unknown_query::<(), T>`, `add_ref::<(), T>`, `release::<(), T>`.
unsafe fn attach_marker<T: 'static>(
    heap: &ID3D12Object,
    slots: &'static Slots<3>,
    guid: &GUID,
    state: T,
) -> windows::core::Result<()> {
    let mut out = core::ptr::null_mut();
    // SAFETY: `slots` is the static vtable for unit proxies holding `T` (guaranteed by caller), and `out` is
    // a local; the new proxy's one reference passes to `marker`, and the heap takes its own.
    unsafe {
        crate::proxy::allocate(slots, &[], (), None, state, &mut out).ok()?;
        let marker = windows::core::IUnknown::from_raw(out);
        heap.SetPrivateDataInterface(guid, &marker)
    }
}

const BOUND_TILES: GUID = GUID::from_u128(0xf40658e3_c6f6_4793_ae2e_2d64354a353d);

pub(crate) fn has_bound_tiles(native: &ID3D12Resource) -> bool {
    let mut size = 0;
    // SAFETY: a null data pointer queries the size without taking an interface reference.
    let result = unsafe { native.GetPrivateData(&BOUND_TILES, &mut size, None) };
    size as usize == size_of::<usize>()
        && (result.is_ok() || result.is_err_and(|e| e.code() == windows::Win32::Graphics::Dxgi::DXGI_ERROR_MORE_DATA))
}

/// Native recording allocators can retain a reserved buffer after a guest
/// resource is gone. Its bound tile heaps must survive with that reference.
/// The marker owns the tile list alone, so it cannot own the resource itself.
pub(crate) fn hold_gpu_tiles(
    native: &ID3D12Resource,
    tiles: &Arc<std::sync::Mutex<Vec<Option<GpuTile>>>>,
) -> windows::core::Result<()> {
    type Tiles = Arc<std::sync::Mutex<Vec<Option<GpuTile>>>>;
    static SLOTS: Slots<3> = [
        crate::slot!(unknown_query::<(), Tiles>),
        crate::slot!(crate::proxy::add_ref::<(), Tiles>),
        crate::slot!(crate::proxy::release::<(), Tiles>),
    ];
    // SAFETY: SLOTS is the IUnknown table for unit proxies holding Tiles.
    unsafe { attach_marker(native, &SLOTS, &BOUND_TILES, Arc::clone(tiles)) }
}

// Driver-tiled images and buffers imported without sparse binding cannot
// change their backing. Keep their ranges registered for the host resource's lifetime.
pub(super) fn guard_fixed_resource(
    device: &Device,
    address: u64,
    bytes: u64,
    native: &ID3D12Resource,
) -> windows::core::Result<()> {
    if gpu_reservation(address, bytes) == 0 {
        return Ok(());
    }
    type Guard = Arc<crate::commands::page_mapping::FixedPlacement>;
    const FIXED: GUID = GUID::from_u128(0x684deb46_8174_404f_a9f8_16030b96a2af);
    static SLOTS: Slots<3> = [
        crate::slot!(unknown_query::<(), Guard>),
        crate::slot!(crate::proxy::add_ref::<(), Guard>),
        crate::slot!(crate::proxy::release::<(), Guard>),
    ];
    let guard = device.state.gpu_mappings.fixed_placement(address, bytes)?;
    // SAFETY: SLOTS is the IUnknown table for unit proxies holding Guard.
    unsafe { attach_marker(native, &SLOTS, &FIXED, guard) }
}

fn attach_heap_guard(heap: &ID3D12Heap, guard: &Arc<BackingGuard>) -> windows::core::Result<()> {
    static GUARD_SLOTS: Slots<3> = [
        crate::slot!(unknown_query::<(), Arc<BackingGuard>>),
        crate::slot!(crate::proxy::add_ref::<(), Arc<BackingGuard>>),
        crate::slot!(crate::proxy::release::<(), Arc<BackingGuard>>),
    ];
    // SAFETY: `GUARD_SLOTS` matches `Arc<BackingGuard>` unit proxies.
    unsafe { attach_marker(heap, &GUARD_SLOTS, &IMPORTED_BACKING, guard.clone()) }
}

fn attach_userptr_pin(heap: &ID3D12Heap, pin: super::placement::lazy::UserptrPin) -> windows::core::Result<()> {
    static PIN_SLOTS: Slots<3> = [
        crate::slot!(unknown_query::<(), super::placement::lazy::UserptrPin>),
        crate::slot!(crate::proxy::add_ref::<(), super::placement::lazy::UserptrPin>),
        crate::slot!(crate::proxy::release::<(), super::placement::lazy::UserptrPin>),
    ];
    // SAFETY: `PIN_SLOTS` matches `UserptrPin` unit proxies.
    unsafe { attach_marker(heap, &PIN_SLOTS, &USERPTR_RANGE, pin) }
}

/// One native buffer's lifetime. A cached heap can back many successive buffers.
pub(super) struct ImportedBuffer {
    pub(super) heap: Arc<ImportedHeap>,
}

fn attach_import(resource: &ID3D12Resource, heap: &Arc<ImportedHeap>) -> windows::core::Result<Arc<ImportedBuffer>> {
    let buffer = Arc::new(ImportedBuffer { heap: heap.clone() });
    static MARKER: Slots<8> = child_slots::<ID3D12Heap, Arc<ImportedBuffer>, 8>();
    let mut out = core::ptr::null_mut();
    // SAFETY: `MARKER` is the table for heap proxies with an import state, and `out` is a local; the new
    // proxy's one reference passes to `marker`, and the resource takes its own.
    unsafe {
        crate::proxy::allocate(&MARKER, &[], heap.native.clone(), None, buffer.clone(), &mut out).ok()?;
        let marker = windows::core::IUnknown::from_raw(out);
        resource.SetPrivateDataInterface(&IMPORTED_HEAP, &marker)?;
    }
    Ok(buffer)
}

type Heap = Proxy<ID3D12Heap, D3D12_HEAP_DESC>;
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn get_desc(heap: &Heap, out: *mut D3D12_HEAP_DESC) -> *mut D3D12_HEAP_DESC {
    // SAFETY: `out` is the struct return pointer, writable for one description (the proxy contract).
    unsafe { out.write(heap.state) };
    out
}
// GetDesc is slot 8. A protected-session query and a GPU address follow it.
// A shorter table would read off the end, so those calls fail closed.
static HEAP: Slots<11> = {
    let mut table = child_slots::<ID3D12Heap, D3D12_HEAP_DESC, 11>();
    table[8] = crate::slot!(get_desc);
    table
};

/// # Safety
///
/// `object` must be null or a live guest COM object, and `owner` the guest device that would own it.
pub(super) unsafe fn memory_heap<'a>(object: *mut c_void, owner: *mut c_void) -> Option<&'a ID3D12Heap> {
    // SAFETY: unwrap checks the heap vtable and the owning device.
    unsafe { unwrap::<ID3D12Heap, D3D12_HEAP_DESC>(object, owner, &HEAP).map(|heap| &heap.native) }
}

/// # Safety
///
/// `object` must be null or a live guest COM object, and `owner` the guest device that would own it.
pub(super) unsafe fn pageable(object: *mut c_void, owner: *mut c_void) -> Option<ID3D12Pageable> {
    // SAFETY: each unwrap checks the vtable and the owning device. These four
    // objects are pageable, and the cast keeps a reference for the caller.
    unsafe {
        if let Some(resource) = super::resource(object, owner) {
            resource.cast().ok()
        } else if let Some(heap) = unwrap::<ID3D12Heap, D3D12_HEAP_DESC>(object, owner, &HEAP) {
            heap.native.cast().ok()
        } else if let Some(heap) = super::descriptor_heap(object, owner) {
            heap.native.cast().ok()
        } else if let Some(heap) = super::queries::native(object, owner) {
            heap.cast().ok()
        } else {
            None
        }
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create(
    device: &Device,
    desc: *const D3D12_HEAP_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12Heap>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `desc` is null or the title's heap description (the proxy contract).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.SizeInBytes == 0 {
        return E_INVALIDARG;
    }
    if !matches!(desc.Properties.Type, D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK) {
        return E_NOTIMPL;
    }
    let mut native = None;
    // SAFETY: the native device is live, the description is the title's own for this call, and `native` a
    // local `Option` the call fills.
    if let Err(error) = unsafe { device.native.CreateHeap::<ID3D12Heap>(desc, &mut native) } {
        return error.code();
    }
    let Some(native) = native else {
        return E_POINTER;
    };
    super::charges::heap(&native, super::charges::Category::TitleHeap);
    // GetDesc reflects the size and alignment the driver actually granted.
    // SAFETY: `native` is the live heap created above; `GetDesc` only reads it.
    let actual = unsafe { native.GetDesc() };
    // SAFETY: `HEAP` is the table for heap proxies with a description state, and `out` was checked above (the
    // proxy contract).
    unsafe { wrap_pageable(Ok(native), &HEAP, device, actual, out) }
}

// At RVA 0x57a4b6a Frosty calls Device5 slot 85 with a pageable and
// D3D12_RESIDENCY_PRIORITY_HIGH after allocating an acceleration-structure buffer.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn residency_priority(
    device: &Device,
    count: u32,
    objects: *const *mut c_void,
    priorities: *const D3D12_RESIDENCY_PRIORITY,
) -> HRESULT {
    if count != 0 && (objects.is_null() || priorities.is_null()) {
        return E_INVALIDARG;
    }
    let Some(host) = device.state.pipeline_device.as_ref() else {
        return E_NOTIMPL;
    };
    let owner = identity(device).as_raw();
    let mut native = Vec::new();
    let mut levels = Vec::new();
    if native.try_reserve_exact(count as usize).is_err() || levels.try_reserve_exact(count as usize).is_err() {
        return E_OUTOFMEMORY;
    }
    // The console takes any pageable. The desktop runtime takes only heaps and
    // committed resources: a placed, reserved or display resource, a descriptor
    // heap or a query heap fails with E_INVALIDARG and removes the device
    // (DXGI_ERROR_INVALID_CALL). A priority is a hint, so it is dropped for those.
    for i in 0..count as usize {
        // SAFETY: the guest supplies count borrowed COM pointers. Each unwrap
        // verifies our vtable and owning device before accessing a native pointer.
        let object = unsafe { objects.add(i).read() };
        // SAFETY: `unwrap` and the lookups check the vtable and owning device before touching any native
        // pointer, so each object is a live COM object of this device or refused.
        let pageable = unsafe {
            if let Some(resource) = super::resource(object, owner) {
                committed(resource).then(|| resource.as_raw())
            } else if let Some(heap) = unwrap::<ID3D12Heap, D3D12_HEAP_DESC>(object, owner, &HEAP) {
                Some(heap.native.as_raw())
            } else if super::descriptor_heap(object, owner).is_some() || super::queries::native(object, owner).is_some()
            {
                None
            } else {
                return E_INVALIDARG;
            }
        };
        if let Some(pageable) = pageable {
            native.push(pageable);
            // SAFETY: the guest supplies count priorities beside the objects.
            levels.push(unsafe { priorities.add(i).read() });
        }
    }
    if native.is_empty() {
        return S_OK;
    }
    // SAFETY: heaps and resources derive from ID3D12Pageable. The guest owns
    // their references until the host call returns.
    unsafe {
        (host.vtable().base__.SetResidencyPriority)(
            host.as_raw(),
            u32::try_from(native.len()).expect("a batch of pageables"),
            native.as_ptr(),
            levels.as_ptr(),
        )
    }
}

/// Marks a host resource that owns its memory, which residency priorities may name.
pub(super) fn mark_committed(resource: &ID3D12Resource, flags: D3D12_HEAP_FLAGS) {
    if flags.contains(D3D12_HEAP_FLAG_ALLOW_DISPLAY) {
        return;
    }
    let mark = 1u8;
    // A resource left unmarked only loses its priority hint.
    // SAFETY: `resource` is live, and the mark is a local byte the call copies.
    let _ = unsafe { resource.SetPrivateData(&COMMITTED, 1, Some(core::ptr::from_ref(&mark).cast())) };
}

pub(crate) fn committed(resource: &ID3D12Resource) -> bool {
    let (mut size, mut mark) = (1u32, 0u8);
    // SAFETY: `resource` is live, and `size` and `mark` are locals the call fills, `size` saying one byte.
    unsafe { resource.GetPrivateData(&COMMITTED, &mut size, Some(core::ptr::from_mut(&mut mark).cast())) }.is_ok()
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn place(
    device: &Device,
    heap: *mut c_void,
    offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    initial: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12Resource>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `heap` is null or a live guest COM object (the proxy contract), `HEAP` the heap proxies' table
    // and the identity this device's, as `unwrap` requires.
    let Some(heap): Option<&Heap> = (unsafe { unwrap(heap, identity(device).as_raw(), &HEAP) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: `desc` is null or the title's resource description (the proxy contract).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if !matches!(
        desc.Dimension,
        D3D12_RESOURCE_DIMENSION_BUFFER
            | D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) {
        return E_NOTIMPL;
    }
    // A guest byte offset has to fit the host allocation, including padding.
    let initial = super::format::host_initial_state(desc, initial);
    let primary = super::depth::primary(desc);
    if primary.is_some()
        && (heap.state.Properties.Type != D3D12_HEAP_TYPE_DEFAULT
            || initial.contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
    {
        return E_NOTIMPL;
    }
    let mut host = primary.unwrap_or(*desc);
    host.Flags.0 &= super::format::HOST_FLAGS;
    let allocation = |host: &D3D12_RESOURCE_DESC| super::allocation::allocation_info_for(&device.native, 0, host);
    let fits = |info: &D3D12_RESOURCE_ALLOCATION_INFO| {
        info.SizeInBytes != u64::MAX
            && info.Alignment != 0
            && offset.is_multiple_of(info.Alignment)
            && offset.checked_add(info.SizeInBytes).is_some_and(|end| end <= heap.state.SizeInBytes)
    };
    let mut info = allocation(&host);
    let small_msaa = u64::from(D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT);
    if host.SampleDesc.Count > 1
        && host.Alignment == 0
        && offset.is_multiple_of(small_msaa)
        && (!fits(&info) || info.Alignment > heap.state.Alignment)
    {
        // The guest can suballocate MSAA targets on 64 KiB boundaries. Ask
        // this adapter whether it can place this image at the exact guest offset.
        let small = D3D12_RESOURCE_DESC { Alignment: small_msaa, ..host };
        let small_info = allocation(&small);
        if small_info.Alignment == small_msaa && fits(&small_info) {
            host = small;
            info = small_info;
        }
    }
    let report = |step, status: HRESULT| {
        crate::diagnostics::log_once(&std::sync::Once::new(), || {
            format!(
                "placed resource {step} {:#010x} offset={offset:#x} heap={:#x}/{:#x} host={:#x}/{:#x} {}x{}x{} fmt={} samples={} flags={:#x} align={:#x} state={:#x} clear={:?}",
                status.0,
                heap.state.SizeInBytes,
                heap.state.Alignment,
                info.SizeInBytes,
                info.Alignment,
                host.Width,
                host.Height,
                host.DepthOrArraySize,
                host.Format.0,
                host.SampleDesc.Count,
                host.Flags.0,
                host.Alignment,
                initial.0,
                // SAFETY: `clear` is null or the title's clear value (the proxy contract).
                unsafe { clear.as_ref() }.map(|c| c.Format.0),
            )
        });
        status
    };
    if !fits(&info) {
        return report("range", E_INVALIDARG);
    }
    // SAFETY: `clear` is null or the title's clear value (`# Safety`).
    let host_clear = unsafe { super::format::host_clear(clear) };
    let clear_ptr = host_clear.as_ref().map_or(clear, core::ptr::from_ref);
    let host_initial = super::host_state(initial, desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
    let packed = super::allocation::packed_uav_formats(host.Format, host.Flags);
    let mut native = None;
    if !packed.is_empty() && !super::dxgi::supports_native_packed_uav(device, host.Format) {
        let Ok(api) = device.native.cast::<ID3D12Device10>() else {
            return report("host", E_NOTIMPL);
        };
        if !super::allocation::valid_initial_texture_state(host_initial, host.Flags) {
            return report("host", E_INVALIDARG);
        }
        let host1 = super::allocation::resource_desc1(&host);
        // SAFETY: the heap and the descriptions are live for this call, and `native` is a local `Option` the
        // call fills.
        if let Err(error) = unsafe {
            api.CreatePlacedResource2::<_, ID3D12Resource>(
                &heap.native,
                offset,
                &host1,
                D3D12_BARRIER_LAYOUT_COMMON,
                clear_ptr.as_ref().map(core::ptr::from_ref),
                Some(packed),
                &mut native,
            )
        } {
            return report("host", error.code());
        }
        if let Some(res) = native.as_ref()
            && let Err(hr) = super::allocation::transition_initial_state(device, res, host_initial, host.Flags)
        {
            return report("host", hr);
        }
    // SAFETY: the heap and the descriptions are live for this call, and `native` is a local `Option` the call
    // fills.
    } else if let Err(error) = unsafe {
        device.native.CreatePlacedResource::<_, ID3D12Resource>(
            &heap.native,
            offset,
            &host,
            host_initial,
            Some(clear_ptr),
            &mut native,
        )
    } {
        return report("host", error.code());
    }
    // SAFETY: `out` was checked above (the proxy contract), as `depth::wrap` requires.
    unsafe { super::depth::wrap::<false>(device, &heap.state.Properties, desc, primary.as_ref(), initial, native, out) }
}

// The reserved spans of a guest range an import committed for itself. A failed
// import leaves them committed, as the title can still use them. Pages the
// title had already committed are never touched.
struct GuestCommit {
    spans: Vec<(u64, u64)>,
}

impl GuestCommit {
    /// Commit the reserved spans of `start..start + bytes`. `None` when nothing
    /// there is reserved: an import failing over committed pages is not a
    /// missing-pages failure, so it must not commit or retry at all.
    fn commit(start: u64, bytes: u64) -> Option<Self> {
        use windows::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        if bytes == 0 || bytes > 1 << 30 || start.checked_add(bytes).is_none() {
            return None;
        }
        let mut commit = Self { spans: Vec::new() };
        for (span_start, span_bytes) in reserved_spans(start, bytes) {
            // Commit only this view. The surrounding reservation stays a
            // reservation.
            // SAFETY: the span was just queried as MEM_RESERVE in this process.
            if unsafe {
                VirtualAlloc(
                    Some(span_start as _),
                    usize::try_from(span_bytes).expect("64-bit usize"),
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .is_null()
            {
                // The caller learns nothing changed; it keeps the original
                // error. Spans committed so far stay committed.
                return None;
            }
            commit.spans.push((span_start, span_bytes));
        }
        if commit.spans.is_empty() { None } else { Some(commit) }
    }

    fn bytes(&self) -> u64 {
        self.spans.iter().map(|&(_, bytes)| bytes).sum()
    }
}

/// Merged spans of `start..start + bytes` whose pages are still only reserved.
fn reserved_spans(start: u64, bytes: u64) -> Vec<(u64, u64)> {
    use windows::Win32::System::Memory::{MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let end = start + bytes;
    let mut cursor = start;
    while cursor < end {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: the query only reads this process's memory map.
        if unsafe { VirtualQuery(Some(cursor as _), &mut region, size_of_val(&region)) } == 0 {
            return spans;
        }
        let found = (region.BaseAddress as u64).max(cursor);
        let next = (region.BaseAddress as u64).saturating_add(region.RegionSize as u64).min(end);
        if next <= cursor {
            return spans;
        }
        if region.State == MEM_RESERVE {
            match spans.last_mut() {
                Some(last) if last.0 + last.1 == found => last.1 += next - found,
                _ => spans.push((found, next - found)),
            }
        }
        cursor = next;
    }
    spans
}

fn commit_guest_pages(start: u64, bytes: u64) -> bool {
    // A placed image keeps the pages it was placed in.
    if GuestCommit::commit(start, bytes).is_some() {
        return true;
    }
    // Nothing was reserved: the range is already committed or was never
    // there, and committing it again would not help.
    start.checked_add(bytes).is_some_and(|end| validate_shared_range(start, end).is_ok())
}

fn import_or_back(
    device: &Device,
    address: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    source: &'static str,
) -> windows::core::Result<ID3D12Resource> {
    match import_with_commit(device, address, desc, state, source) {
        Ok((native, _)) => Ok(native),
        Err(error) => buffer_standin(device, address, desc, state, source, error),
    }
}

pub(super) struct RenderHeap {
    native: ID3D12Heap,
    end: u64,
}

// Device-local heaps for images placed at guest addresses whose texels the
// guest only reaches through the GPU. Keyed by guest address so later images
// at the same address alias, as they do in console memory.
//
// Releasing an image does not free console memory: the title still owns the
// range, may read it through descriptors it made earlier, and may place another
// image there that sees the old texels. So a heap stays while an image uses it
// or any page of its guest range is still committed (#323).
#[derive(Default)]
pub(super) struct RenderHeaps(
    std::sync::Mutex<std::collections::BTreeMap<u64, std::sync::Arc<RenderHeap>>>,
    std::sync::OnceLock<bool>,
);

impl RenderHeaps {
    /// Resource heap tier 2 lets one heap hold every image category, so a
    /// render target and a sampled texture can alias the same guest range.
    fn mixed(&self, device: &ID3D12Device) -> bool {
        *self.1.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            // SAFETY: `options` is a local of the size passed.
            unsafe {
                device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut options).cast(),
                    u32::try_from(size_of_val(&options)).expect("a small record"),
                )
            }
            .is_ok()
                && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0
        })
    }

    fn acquire(
        &self,
        device: &ID3D12Device,
        address: u64,
        end: u64,
        alignment: u64,
        renderable: bool,
    ) -> windows::core::Result<(std::sync::Arc<RenderHeap>, u64)> {
        use std::sync::Arc;
        let mixed = self.mixed(device);
        if !renderable && !mixed {
            return Err(E_NOTIMPL.into());
        }
        let mut heaps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&base, heap| Arc::strong_count(heap) > 1 || any_committed(base, heap.end));
        if let Some((&base, heap)) = heaps.range(..end).next_back()
            && heap.end > address
            && base <= address
            && end <= heap.end
            && (address - base).is_multiple_of(alignment)
        {
            return Ok((heap.clone(), address - base));
        }
        // The title reuses guest memory for a larger or differently placed
        // image. Cover every overlapping heap's range with a new heap so later
        // placements here alias each other. Earlier images keep their heap.
        let (mut start, mut stop) = (address, end);
        for (&base, heap) in heaps.range(..end) {
            if heap.end > address {
                start = start.min(base);
                stop = stop.max(heap.end);
            }
        }
        if !(address - start).is_multiple_of(alignment) {
            start = address;
        }
        let overlapped: Vec<u64> = heaps.range(start..stop).map(|(&base, _)| base).collect();
        for base in overlapped {
            heaps.remove(&base);
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: stop - start,
            Alignment: alignment.max(65536),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            },
            Flags: if mixed {
                D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES
            } else {
                D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES
            },
        };
        let mut native = None;
        // SAFETY: `device` is live, the description is a local, and `native` a local `Option` the call fills.
        unsafe { device.CreateHeap(&desc, &mut native)? };
        let native: ID3D12Heap = native.ok_or(E_POINTER)?;
        super::charges::heap(&native, super::charges::Category::RenderHeap);
        let heap = Arc::new(RenderHeap { native, end: stop });
        heaps.insert(start, heap.clone());
        Ok((heap, address - start))
    }
}

/// Whether any page in `start..end` is committed guest memory.
fn any_committed(start: u64, end: u64) -> bool {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut cursor = start;
    while cursor < end {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery only inspects the process memory map.
        if unsafe { VirtualQuery(Some(cursor as _), &mut region, size_of_val(&region)) } == 0 {
            return false;
        }
        if region.State == MEM_COMMIT {
            return true;
        }
        match (region.BaseAddress as u64).checked_add(region.RegionSize as u64) {
            Some(next) if next > cursor => cursor = next,
            _ => return false,
        }
    }
    false
}

/// # Safety
///
/// `clear` must be null or one clear value, `out` writable for the created interface pointer, and `address`
/// title memory the title placed the resource at.
unsafe fn place_gpu_target(
    device: &Device,
    address: u64,
    desc: &D3D12_RESOURCE_DESC,
    initial: D3D12_BARRIER_LAYOUT,
    clear: *const D3D12_CLEAR_VALUE,
    out: Out,
) -> HRESULT {
    let initial = super::format::host_initial_layout(desc, initial);
    let primary = super::depth::primary(desc);
    let initial = if primary.is_some() && initial == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS {
        // A paired depth image the title starts in unordered access: its
        // companion takes the writes, and the depth surface waits in COPY_SOURCE
        // as the committed path parks it. A two-plane pair cannot start there.
        let Some(parked) =
            super::depth::paired(desc).then(|| super::depth::host_initial_layout(desc, initial)).flatten()
        else {
            return E_NOTIMPL;
        };
        parked
    } else {
        initial
    };
    let mut host = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 & 0x1ff),
        ..Default::default()
    };
    if let Some(primary) = &primary {
        host.Format = primary.Format;
        host.Flags = primary.Flags;
    }
    // SAFETY: `clear` is null or the title's clear value (`# Safety`).
    let host_clear = unsafe { super::format::host_clear(clear) };
    let clear = host_clear.as_ref().map_or(clear, core::ptr::from_ref);
    let mut step = "alignment";
    let mut render_heap = None;
    let result = (|| -> windows::core::Result<ID3D12Resource> {
        let api: ID3D12Device13 = device.native.cast()?;
        let formats = if super::dxgi::supports_native_packed_uav(device, host.Format) {
            &[][..]
        } else {
            super::allocation::packed_uav_formats(host.Format, host.Flags)
        };
        let requirements = |desc: &D3D12_RESOURCE_DESC1| {
            (!formats.is_empty())
                .then(|| super::allocation::packed_requirements(&device.native, 0, desc))
                .flatten()
                // SAFETY: `desc` is a local description, and no per-resource output is asked for.
                .unwrap_or_else(|| unsafe { api.GetResourceAllocationInfo2(0, 1, desc, None) })
        };
        let mut allocation = requirements(&host);
        if desc.SampleDesc.Count == 1
            && desc.Alignment == 0
            && address.is_multiple_of(u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT))
            && allocation.Alignment > u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT)
            && !address.is_multiple_of(allocation.Alignment)
        {
            let mut small = host;
            small.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
            let small_allocation = requirements(&small);
            if small_allocation.SizeInBytes != u64::MAX && small_allocation.Alignment == small.Alignment {
                host = small;
                allocation = small_allocation;
            }
        }
        let small = u64::from(D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT);
        if desc.SampleDesc.Count > 1
            && desc.Alignment == 0
            && address.is_multiple_of(small)
            && allocation.Alignment > small
            && !address.is_multiple_of(allocation.Alignment)
        {
            host.Alignment = small;
            allocation = requirements(&host);
        }
        if allocation.Alignment == 0
            || allocation.SizeInBytes == u64::MAX
            || !address.is_multiple_of(allocation.Alignment)
        {
            crate::diagnostics::recording_error(format_args!(
                "adapter image requirements {:#x}/{:#x}, array={} mips={} format={} samples={}/{}",
                allocation.SizeInBytes,
                allocation.Alignment,
                desc.DepthOrArraySize,
                desc.MipLevels,
                desc.Format.0,
                desc.SampleDesc.Count,
                desc.SampleDesc.Quality
            ));
            return Err(E_INVALIDARG.into());
        }
        let renderable =
            (host.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0;
        step = "guest memory";
        crate::diagnostics::watch("device-memory image", address, allocation.SizeInBytes, || {
            format!(
                "{}x{}x{} format={} flags={:#x}",
                desc.Width, desc.Height, desc.DepthOrArraySize, desc.Format.0, desc.Flags.0
            )
        });
        let footprint = address.checked_add(allocation.SizeInBytes).ok_or(E_INVALIDARG)?;
        if gpu_reservation(address, allocation.SizeInBytes) == 0
            && validate_shared_range(address, footprint).is_err()
            && !backing::is_backed_range(address, footprint)
        {
            let base = address & !0xffff;
            let end = footprint.saturating_add(0xffff) & !0xffff;
            if !commit_guest_pages(base, end.saturating_sub(base))
                || (validate_shared_range(address, footprint).is_err() && !backing::is_backed_range(address, footprint))
            {
                static RESERVED: std::sync::Once = std::sync::Once::new();
                crate::diagnostics::log_once(&RESERVED, || {
                    format!("placed GPU image at {address:#x} is not committed guest memory; keeping a device image")
                });
            }
        }
        // A heap opened from guest memory holds only buffers. Driver-tiled
        // images live in device memory; the guest reaches their texels through
        // GPU copies and views, not through its CPU mapping of this range.
        step = "host heap";
        let (entry, offset) = device.state.render_heaps.acquire(
            &device.native,
            address,
            address + allocation.SizeInBytes,
            allocation.Alignment,
            renderable,
        )?;
        let heap = entry.native.clone();
        render_heap = Some(entry);
        step = "host placement";
        let mut resource = None;
        // SAFETY: `heap` is live, and the description, clear value and formats are locals or the title's for
        // this call; `resource` is a local `Option` the call fills.
        unsafe {
            api.CreatePlacedResource2(
                &heap,
                offset,
                &host,
                initial,
                clear.as_ref().map(core::ptr::from_ref),
                (!formats.is_empty()).then_some(formats),
                &mut resource,
            )?
        };
        let resource: ID3D12Resource = resource.ok_or(E_POINTER)?;
        guard_fixed_resource(device, address, allocation.SizeInBytes, &resource)?;
        // SAFETY: `resource` and `heap` are live; the resource takes its own reference to the heap.
        unsafe { resource.SetPrivateDataInterface(&IMPORTED_HEAP, &heap)? };
        if crate::diagnostics::display::enabled() && renderable && desc.Width >= 1920 {
            crate::diagnostics::log_once(&std::sync::Once::new(), || {
                format!(
                    "placed render image res={:#x} at {address:#x}+{:#x} {}x{} format={}",
                    windows::core::Interface::as_raw(&resource) as usize,
                    allocation.SizeInBytes,
                    desc.Width,
                    desc.Height,
                    desc.Format.0
                )
            });
        }
        if !renderable {
            static SAMPLED: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&SAMPLED, || {
                format!(
                    "driver-tiled sampled image in device memory at {address:#x}: {}x{} format={} (guest CPU writes to this range are not uploaded)",
                    desc.Width, desc.Height, desc.Format.0
                )
            });
        }
        Ok(resource)
    })();
    let native = match result {
        Ok(resource) => resource,
        Err(e) => {
            static BAD_IMAGE: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&BAD_IMAGE, || {
                format!(
                    "placed GPU image {step} at {address:#x} {}x{} format={} flags={:#x} alignment={} initial={} failed {:?}",
                    desc.Width,
                    desc.Height,
                    desc.Format.0,
                    desc.Flags.0,
                    desc.Alignment,
                    initial.0,
                    e.code()
                )
            });
            return e.code();
        }
    };
    let depth = if let Some(primary) = primary.as_ref().filter(|_| super::depth::paired(desc)) {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        match super::depth::Pair::new(&device.native, &heap, desc, primary) {
            Ok(pair) => Some(Box::new(pair)),
            Err(error) => return error.code(),
        }
    } else {
        None
    };
    let backing = super::views::TextureAddress::with_heap(
        device,
        &native,
        usize::try_from(address).expect("64-bit usize"),
        false,
        None,
        render_heap,
        depth,
        0,
        None,
    );
    // SAFETY: `RESOURCE` is the table for resource proxies with this state, and `out` was checked above (the
    // proxy contract).
    unsafe {
        wrap_pageable(
            Ok(native),
            &RESOURCE,
            device,
            super::ResourceState::from(super::Backing::Addressed(backing, *desc)),
            out,
        )
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn committed_layout(
    device: &Device,
    heap: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    guest: *const D3D12_RESOURCE_DESC,
    initial: D3D12_BARRIER_LAYOUT,
    clear: *const D3D12_CLEAR_VALUE,
    protected: *mut c_void,
    count: u32,
    formats: *const windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12Resource>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `heap` and `guest` are null or the title's heap properties and description (the proxy
    // contract).
    let (Some(heap), Some(desc)) = (unsafe { (heap.as_ref(), guest.as_ref()) }) else { return E_INVALIDARG };
    if !protected.is_null() {
        return E_NOTIMPL;
    }
    if count > 0 && formats.is_null() {
        return E_INVALIDARG;
    }
    let packed = super::allocation::packed_uav_formats(desc.Format, desc.Flags);
    let needs_cast = !packed.is_empty() && !super::dxgi::supports_native_packed_uav(device, desc.Format);
    let mut merged_castable = Vec::new();
    let castable = if count == 0 {
        needs_cast.then_some(packed)
    } else {
        // SAFETY: `formats` is non-null with a non-zero `count` (checked above) and holds `count` formats
        // (the proxy contract).
        let caller = unsafe { std::slice::from_raw_parts(formats, count as usize) };
        if needs_cast && packed.iter().any(|fmt| !caller.contains(fmt)) {
            merged_castable.extend_from_slice(caller);
            for &fmt in packed {
                if !merged_castable.contains(&fmt) {
                    merged_castable.push(fmt);
                }
            }
            Some(merged_castable.as_slice())
        } else {
            Some(caller)
        }
    };
    // A float depth plane with a writable companion is not created through this entry point.
    let paired = super::depth::paired(desc);
    let translated = super::depth::primary(desc).filter(|_| !paired || desc.Format == super::format::D16_UNORM_S8_UINT);
    let initial = super::format::host_initial_layout(desc, initial);
    // SAFETY: `clear` is null or the title's clear value (`# Safety`).
    let host_clear = unsafe { super::format::host_clear(clear) };
    let clear = host_clear.as_ref().map_or(clear, core::ptr::from_ref);
    let host = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: translated.map_or(desc.Format, |t| t.Format),
        SampleDesc: desc.SampleDesc,
        Layout: if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && desc.Layout.0 >= 0x100 {
            D3D12_TEXTURE_LAYOUT_UNKNOWN
        } else {
            desc.Layout
        },
        Flags: translated.map_or(D3D12_RESOURCE_FLAGS(desc.Flags.0 & 0x1ff), |t| t.Flags),
        ..Default::default()
    };
    static FIRST_DISPLAY: std::sync::Once = std::sync::Once::new();
    if flags.contains(D3D12_HEAP_FLAG_ALLOW_DISPLAY) {
        crate::diagnostics::log_once(&FIRST_DISPLAY, || {
            format!(
                "display resource {}x{} format={} layout={:#x} flags={:#x} initial={}",
                desc.Width, desc.Height, desc.Format.0, desc.Layout.0, desc.Flags.0, initial.0
            )
        });
    }
    let api: ID3D12Device10 = match device.native.cast() {
        Ok(device) => device,
        Err(e) => return e.code(),
    };
    let mut native = None;
    // SAFETY: the native device is live, the descriptions are locals or the title's for this call, and
    // `native` is a local `Option` the call fills.
    if let Err(error) = unsafe {
        api.CreateCommittedResource3::<_, ID3D12Resource>(
            heap,
            flags,
            &host,
            initial,
            clear.as_ref().map(core::ptr::from_ref),
            None,
            castable,
            &mut native,
        )
    } {
        crate::diagnostics::recording_error(format_args!(
            "committed resource dim={} size={}x{} fmt={} layout={:#x} flags={:#x} initial={} heap={:#x} failed {:?}",
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.Format.0,
            desc.Layout.0,
            desc.Flags.0,
            initial.0,
            flags.0,
            error.code()
        ));
        return error.code();
    }
    let Some(native) = native else {
        return E_POINTER;
    };
    super::charges::committed(&device.native, &native, heap, super::charges::Category::TitleCommitted);
    if flags.contains(D3D12_HEAP_FLAG_ALLOW_DISPLAY) {
        crate::diagnostics::display::mark_resource(native.as_raw());
    }
    let backing = if flags.contains(D3D12_HEAP_FLAG_ALLOW_DISPLAY) {
        // Scanout allocations go through the title's D3D large-page allocator.
        // Keep the tiled guest extent and its native render target paired.
        let plane = match super::placement::color_plane(desc) {
            Ok(plane) => plane,
            Err(e) => {
                crate::diagnostics::recording_error(format_args!("display surface layout {:?}", e.code()));
                return e.code();
            }
        };
        let memory = match super::title_memory::GuestMemory::allocate(
            usize::try_from(plane.size).expect("64-bit usize"),
            0x3080_8000,
        ) {
            Ok(memory) => memory,
            Err(e) => {
                crate::diagnostics::recording_error(format_args!(
                    "display allocation {} bytes failed {:?}",
                    plane.size,
                    e.code()
                ));
                return e.code();
            }
        };
        crate::diagnostics::log_once(&std::sync::Once::new(), || {
            format!("display surface res={:#x} at {:#x}+{:#x}", native.as_raw() as usize, memory.address, plane.size)
        });
        let address = super::views::TextureAddress::at(device, &native, memory.address, false, Some(memory));
        super::Backing::Addressed(address, *desc)
    } else if let Some(primary) = translated.as_ref().filter(|_| paired) {
        match super::depth::Pair::new(&device.native, heap, desc, primary) {
            Ok(pair) => super::Backing::Depth(Box::new(pair)),
            Err(error) => return error.code(),
        }
    } else if translated.is_some() {
        super::Backing::Translated(*desc)
    } else {
        super::Backing::ConsoleLayout(desc.Layout, desc.Flags)
    };
    // SAFETY: `RESOURCE` is the table for resource proxies with this state, and `out` was checked above (the
    // proxy contract).
    unsafe { wrap_pageable(Ok(native), &RESOURCE, device, super::ResourceState::from(backing), out) }
}

fn validate_shared_range(start: u64, end: u64) -> windows::core::Result<()> {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery};
    let mut cursor = start;
    while cursor < end {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery only reads the address space map; `region` is a local of the size passed.
        if unsafe { VirtualQuery(Some(cursor as _), &mut region, size_of_val(&region)) } == 0 {
            return Err(E_INVALIDARG.into());
        }
        vram_tiles::title_protection(cursor, &mut region);
        if region.State != MEM_COMMIT || region.Protect != PAGE_READWRITE {
            return Err(E_INVALIDARG.into());
        }
        cursor = (region.BaseAddress as u64).checked_add(region.RegionSize as u64).ok_or(E_INVALIDARG)?;
    }
    Ok(())
}

pub(super) extern "system" fn unregister_pages(device: &Device, token: usize) {
    device.state.page_pools.pools.lock().unwrap_or_else(|e| e.into_inner()).remove(&token);
}

#[path = "heap_page_cache.rs"]
mod heap_page_cache;
use heap_page_cache::{PageCache, PieceCaches, span_key};

struct PagePool {
    start: u64,
    end: u64,
    pages: PageCache<ImportedHeap>,
}
