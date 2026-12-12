//! Xbox device and pageable-object slots for the x64 guest ABI.
//!
//! Each entry borrows its receiver for the duration of the COM call. The guest
//! holds live references to its arguments and provides storage for output
//! pointers. Only the guest device identity is handed back to child objects.

mod queues;
mod resources;
use queues::ComputeQueueDesc;
use queues::ListDesc;
use queues::create_list_x;
use queues::create_queue;
use queues::create_queue_x;
use queues::supported_queue_kind;
use resources::create_heap;
use resources::create_resource;
use resources::gpu_address;
use resources::heap_properties;
pub(crate) use resources::host_state;
use resources::map_resource;
use resources::resource_desc;
use resources::unmap_resource;

use core::ffi::c_void;
use core::ptr::NonNull;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_POINTER, LUID};
use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_12_0, Direct3D12::*};
use windows::core::{GUID, HRESULT, IUnknown, Interface, InterfaceRef, Result};

use crate::commands::{wrap_command_list, wrap_command_queue};
use crate::proxy::{Proxy, Slot, Slots, allocate, check_output, child_slots, object_slots, unwrap};

pub(crate) mod allocation;
pub(crate) mod blas;
pub(crate) mod charges;
pub(crate) mod compute;
mod compute_scene;
mod compute_split;
mod compute_table;
pub(crate) mod console_heap;
mod deferred;
pub(crate) mod depth;
mod descriptor_copy;
pub(crate) mod descriptor_paging;
mod dxc;
mod dxgi;
pub(crate) mod fallback;
mod features;
mod fence;
pub(crate) mod format;
pub(crate) mod frame_events;
pub(crate) mod gpu_order;
mod graphics;
mod heap;
pub(crate) use allocation::{initialize_gpu_tiles, order_after_tile_binds, reset_gpu_tiles, reset_native_gpu_tiles};
pub(crate) use heap::{
    Access, GpuTile, gpu_buffer_for_recording, gpu_buffer_for_view, gpu_page_for, gpu_reservation, gpu_tile,
    hold_gpu_tiles, supports_gpu_tiles, supports_texture_page_buffers, texture_page_buffer, vram_tiles,
};
pub(crate) mod host_profile;
pub(crate) mod indirect;
pub(crate) mod late_pipeline;
pub(crate) mod loop_report;
pub(crate) mod media;
mod mesh_table;
pub(crate) mod placement;
mod pso_record;
pub(crate) mod queries;
pub(crate) mod ray_build;
mod ray_compile;
mod ray_pipeline;
pub(crate) mod rectangle;
mod reserved;
pub(crate) mod shader_buffers;
mod shader_cache;
mod state_object;
pub(crate) mod stencil;
mod stream;
mod title_memory;
mod views;
pub(crate) use heap::{committed as committed_resource, has_bound_tiles};
pub(crate) use heap::{has_shadow_imports, sync_shadow_imports};

/// Read title memory as the title's CPU sees it. A page of XMem physical
/// memory can be mapped at several addresses, and the address a title gives
/// the GPU may hold only a copy made when it was mapped, which later CPU
/// writes do not reach. Such a range is read from the page's own memory.
/// Returns false if any byte cannot be read.
pub(crate) fn read_title_bytes(address: u64, out: &mut [u8]) -> bool {
    heap::backing::read_guest_bytes(address, out)
}
pub(crate) use views::{
    LinearResource, clear_buffer_alias, command_buffer_address, command_buffer_address_flags, is_constant_buffer,
    linear_resource, mapped_buffer_address, root_view_address, snapshot_cbv_mirrors,
};

pub(crate) type Device = Proxy<ID3D12Device, dxgi::DxgiDevice>;
pub(crate) enum Backing {
    Native,
    ConsoleLayout(D3D12_TEXTURE_LAYOUT, D3D12_RESOURCE_FLAGS),
    Addressed(std::sync::Arc<views::TextureAddress>, D3D12_RESOURCE_DESC),
    Placed(std::sync::Arc<placement::Texture>),
    Depth(Box<depth::Pair>),
    /// A host image in a different format family; reports the guest description.
    Translated(D3D12_RESOURCE_DESC),
}
impl Backing {
    pub(crate) fn placed(&self) -> Option<&std::sync::Arc<placement::Texture>> {
        match self {
            Self::Placed(texture) => Some(texture),
            Self::Native | Self::ConsoleLayout(..) | Self::Addressed(..) | Self::Depth(_) | Self::Translated(_) => None,
        }
    }
    pub(crate) fn depth(&self) -> Option<&depth::Pair> {
        match self {
            Self::Depth(pair) => Some(pair),
            Self::Addressed(address, _) => address.depth.as_deref(),
            Self::Native | Self::ConsoleLayout(..) | Self::Placed(_) | Self::Translated(_) => None,
        }
    }
}
pub(crate) struct ResourceState {
    backing: Backing,
    texture_address: std::sync::OnceLock<std::sync::Arc<views::TextureAddress>>,
    blas_buffer: Option<blas::Registration>,
    stencil: std::sync::OnceLock<std::sync::Arc<stencil::Surface>>,
}
impl ResourceState {
    /// Guest description of an image whose host format family differs.
    pub(crate) fn translated(&self) -> Option<&D3D12_RESOURCE_DESC> {
        match &self.backing {
            Backing::Translated(guest) | Backing::Addressed(_, guest)
                if !depth::paired(guest) && format::substitute(guest).is_some() =>
            {
                Some(guest)
            }
            Backing::Native
            | Backing::ConsoleLayout(..)
            | Backing::Addressed(..)
            | Backing::Placed(_)
            | Backing::Depth(_)
            | Backing::Translated(_) => None,
        }
    }
    /// A Scarlett depth image whose unordered access has no host backing yet:
    /// its UAVs are null and unordered-access states use COMMON on the host.
    pub(crate) fn unbacked_uav(&self) -> bool {
        self.translated().is_some_and(format::is_depth)
    }
    pub(crate) fn buffer_window(&self) -> Option<(u64, u64)> {
        if let Backing::Addressed(address, desc) = &self.backing
            && address.buffer_offset != 0
        {
            Some((address.buffer_offset, desc.Width))
        } else {
            None
        }
    }
    pub(crate) fn guest_address(&self) -> Option<u64> {
        if let Backing::Addressed(address, _) = &self.backing {
            return Some(address.base as u64);
        }
        self.texture_address.get().map(|address| address.base as u64)
    }
}
impl From<Backing> for ResourceState {
    fn from(backing: Backing) -> Self {
        Self { backing, texture_address: Default::default(), blas_buffer: None, stencil: Default::default() }
    }
}
impl core::ops::Deref for ResourceState {
    type Target = Backing;
    fn deref(&self) -> &Backing {
        &self.backing
    }
}

pub(crate) type Resource = Proxy<ID3D12Resource, ResourceState>;
type Out = *mut *mut c_void;

/// # Safety
///
/// `guest` must be null or a live guest COM object, and `owner` the guest device that would own it.
pub(crate) unsafe fn ray_state<'a>(guest: *mut c_void, owner: *mut c_void) -> Option<&'a ID3D12StateObject> {
    // SAFETY: `guest` is null or a live guest COM object and `owner` its device (`# Safety`), as
    // `state_object::native` requires.
    unsafe { state_object::native(guest, owner) }
}

fn identity(device: &Device) -> InterfaceRef<'_, IUnknown> {
    // SAFETY: A device proxy begins with the device table, whose first three
    // slots implement IUnknown. The borrowed identity cannot outlive device.
    unsafe { InterfaceRef::from_raw(NonNull::from(device).cast()) }
}

/// # Safety
///
/// `out` must be null or writable (the proxy contract), and `table` built for `N` and `S`.
unsafe fn wrap_pageable<N: Interface, S>(
    created: Result<N>,
    table: &'static [Slot],
    parent: &Device,
    state: S,
    out: Out,
) -> HRESULT {
    match created {
        // SAFETY: `table` was built for `N` and `S` and `out` is null or writable (`# Safety`), as `allocate`
        // requires.
        Ok(native) => unsafe {
            allocate(
                table,
                &[ID3D12DeviceChild::IID, ID3D12Pageable::IID, N::IID],
                native,
                Some(&identity(parent)),
                state,
                out,
            )
        },
        Err(error) => error.code(),
    }
}

pub(crate) type MediaResources = std::sync::Arc<std::sync::Mutex<Vec<ID3D12Pageable>>>;
pub(crate) type Allocator = Proxy<ID3D12CommandAllocator, MediaResources>;

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn reset_allocator(this: &Allocator) -> HRESULT {
    let host = &this.native;
    let mut sources = this.state.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: `host` is this proxy's live native allocator, and `Reset` takes only `this`.
    let status = unsafe { (host.vtable().Reset)(host.as_raw()) };
    if status.is_ok() {
        sources.clear();
        crate::commands::list_memory::release(std::sync::Arc::as_ptr(&this.state) as usize);
    }
    status
}

// The Xbox callback supplies additional command-buffer pages on demand.
// Native D3D12 allocators obtain their own storage, so recording translated
// commands never requests a guest page.
extern "system" fn set_allocator_callback(_: &Allocator, _: *const c_void, _: *mut c_void) {}

static ALLOCATOR: Slots<16> = {
    let mut slots = child_slots::<ID3D12CommandAllocator, MediaResources, 16>();
    slots[8] = crate::slot!(reset_allocator);
    slots[9] = crate::slot!(set_allocator_callback);
    slots
};

static RESOURCE: Slots<32> = {
    let mut slots = child_slots::<ID3D12Resource, ResourceState, 32>();
    slots[8] = crate::slot!(map_resource);
    slots[9] = crate::slot!(unmap_resource);
    slots[10] = crate::slot!(resource_desc);
    slots[11] = crate::slot!(gpu_address);
    slots[14] = crate::slot!(heap_properties);
    slots
};

// Scarlett returns the address directly in RAX. The native method writes a
// D3D12_CPU_DESCRIPTOR_HANDLE to a hidden return buffer.
pub(crate) struct DescriptorHeapState {
    cpu_start: usize,
    pub(crate) arena: Option<std::sync::Arc<descriptor_paging::Arena>>,
    pub(crate) desc: D3D12_DESCRIPTOR_HEAP_DESC,
    pub(crate) placed_views: Option<placement::DescriptorRange<placement::PlacedView>>,
    _depth_views: Option<placement::HeapViews<stencil::Surface>>,
    _placed_targets: Option<placement::HeapViews<placement::Texture>>,
    _imported_views: Option<placement::DescriptorRange<views::DescriptorBacking>>,
    _scene_views: Option<placement::DescriptorRange<blas::SceneView>>,
    _view_strides: Option<placement::DescriptorRange<u32>>,
}
type DescriptorHeap = Proxy<ID3D12DescriptorHeap, DescriptorHeapState>;

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn cpu_handle(this: &DescriptorHeap) -> usize {
    this.state.cpu_start
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn gpu_handle(this: &DescriptorHeap) -> u64 {
    // The console returns a null handle for a heap shaders can't see. The
    // desktop runtime returns an undefined, often nonzero, value there.
    if !this.state.desc.Flags.contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
        return 0;
    }
    // SAFETY: `this.native` is a live descriptor heap; the call only reads its start handle.
    this.state
        .arena
        .as_ref()
        .map_or_else(|| unsafe { this.native.GetGPUDescriptorHandleForHeapStart().ptr }, |arena| arena.base() as u64)
}

// FD3D12SubAllocatedOnlineHeap::AllocateBlock passes writable storage in RDX.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn heap_desc(
    this: &DescriptorHeap,
    out: *mut D3D12_DESCRIPTOR_HEAP_DESC,
) -> *mut D3D12_DESCRIPTOR_HEAP_DESC {
    // SAFETY: `out` is the title's writable description (`# Safety`).
    unsafe { out.write(this.state.desc) };
    out
}

static HEAP: Slots<16> = {
    let mut slots = child_slots::<ID3D12DescriptorHeap, DescriptorHeapState, 16>();
    slots[8] = crate::slot!(heap_desc);
    slots[9] = crate::slot!(cpu_handle);
    slots[10] = crate::slot!(gpu_handle);
    slots
};

/// # Safety
///
/// `object` must be null or a live COM object, and `device` the live guest device that would own it.
pub(crate) unsafe fn descriptor_heap<'a>(object: *mut c_void, device: *mut c_void) -> Option<&'a DescriptorHeap> {
    // SAFETY: `object` is null or a live COM object and `device` its guest device (`# Safety`), as `unwrap`
    // requires; the table matches the proxy type.
    unsafe { unwrap(object, device, &HEAP) }
}

/// Borrows a native resource while the caller holds the guest object alive.
///
/// # Safety
/// Non-null objects must have a readable COM vtable pointer and stay alive for
/// the returned borrow. `device` is the expected guest device identity.
pub(crate) unsafe fn resource<'a>(object: *mut c_void, device: *mut c_void) -> Option<&'a ID3D12Resource> {
    // SAFETY: `object` is null or a live COM object and `device` its guest device (`# Safety`), as
    // `resource_proxy` requires.
    unsafe { resource_proxy(object, device) }.map(|proxy| &proxy.native)
}

/// # Safety
///
/// `object` must be null or a live COM object, and `device` the live guest device that would own it.
pub(crate) unsafe fn resource_proxy<'a>(object: *mut c_void, device: *mut c_void) -> Option<&'a Resource> {
    // SAFETY: `object` is null or a live COM object and `device` its guest device (`# Safety`), as `unwrap`
    // requires; the table matches the proxy type.
    unsafe { unwrap(object, device, &RESOURCE) }
}

/// # Safety
///
/// `object` must be null or a live COM object, and `device` the live guest device that would own it.
pub(crate) unsafe fn memory_heap<'a>(object: *mut c_void, device: *mut c_void) -> Option<&'a ID3D12Heap> {
    // SAFETY: `object` is null or a live COM object and `device` its guest device (`# Safety`), as
    // `heap::memory_heap` requires.
    unsafe { heap::memory_heap(object, device) }
}

/// Borrows a native fence under the same ownership contract as [`resource`].
///
/// # Safety
///
/// `object` must be null or a live COM object, and `device` the live guest device that would own it.
pub(crate) unsafe fn fence<'a>(object: *mut c_void, device: *mut c_void) -> Option<&'a ID3D12Fence> {
    // SAFETY: `object` is null or a live COM object and `device` its guest device (`# Safety`), as
    // `fence::native` requires.
    unsafe { fence::native(object, device) }
}

/// Borrows a native allocator under the same ownership contract as [`resource`].
///
/// # Safety
///
/// `object` must be null or a live COM object, and `device` the live guest device that would own it.
pub(crate) unsafe fn allocator<'a>(object: *mut c_void, device: *mut c_void) -> Option<&'a Allocator> {
    // SAFETY: `object` is null or a live COM object and `device` its guest device (`# Safety`), as `unwrap`
    // requires; the table matches the proxy type.
    unsafe { unwrap(object, device, &ALLOCATOR) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn create_allocator(
    this: &Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are the title's, null or valid (`# Safety`), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12CommandAllocator>(iid, out) };
    if status.is_err() {
        return status;
    }
    if !supported_queue_kind(kind) {
        return E_NOTIMPL;
    }
    // SAFETY: `out` was checked by `check_output` above, and the table matches the created interface and
    // state, as `wrap_pageable` requires.
    unsafe {
        wrap_pageable(
            this.native.CreateCommandAllocator::<ID3D12CommandAllocator>(kind),
            &ALLOCATOR,
            this,
            MediaResources::default(),
            out,
        )
    }
}

fn guest_increment_size(this: &Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
    // SAFETY: `this.native` is a live device; the call only reads a constant.
    let native = unsafe { this.native.GetDescriptorHandleIncrementSize(kind) };
    if this.state.device11_queue
        && kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        && (native as usize) >= descriptor_paging::INLINE_BYTES
        && (native as usize).is_multiple_of(descriptor_paging::INLINE_BYTES)
    {
        u32::try_from(descriptor_paging::INLINE_BYTES).expect("a small record")
    } else {
        native
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn increment_size(this: &Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
    guest_increment_size(this, kind)
}

pub(crate) const BUFFER_READ_BITS: i32 =
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 | D3D12_RESOURCE_STATE_INDEX_BUFFER.0;

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn create_fence(
    this: &Device,
    initial: u64,
    flags: D3D12_FENCE_FLAGS,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are the title's, null or valid (`# Safety`), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12Fence>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `out` was checked by `check_output` above, and the table matches the created interface and
    // state, as `wrap_pageable` requires.
    unsafe {
        wrap_pageable(
            this.native.CreateFence::<ID3D12Fence>(initial, flags),
            &fence::TABLE,
            this,
            fence::State::new(),
            out,
        )
    }
}

// The provider exposes one guest node and accepts node masks for that node.
extern "system" fn node_count(_: &Device) -> u32 {
    1
}

extern "system" fn device_removed_reason(this: &Device) -> HRESULT {
    // SAFETY: the proxy owns the native device throughout this query.
    unsafe { (this.native.vtable().GetDeviceRemovedReason)(this.native.as_raw()) }
}

// The Series function table returns the eight-byte LUID in RAX.
extern "system" fn adapter_luid(this: &Device) -> LUID {
    // SAFETY: the proxy owns the native device throughout this query.
    unsafe { this.native.GetAdapterLuid() }
}

const _: () = assert!(size_of::<ListDesc>() == 16 && size_of::<ComputeQueueDesc>() == 16);

pub(crate) type DisposeCallback = unsafe extern "system" fn(*mut c_void, *mut c_void);

/// Accept the controlling guest device identity. Other COM object layouts
/// cannot contain the device's callback slot.
///
/// # Safety
///
/// `device` must be null or a live COM object; `callback` and `context` must stay valid until replaced or the
/// device is released.
pub(crate) unsafe fn set_dispose_callback(
    device: *mut c_void,
    callback: Option<DisposeCallback>,
    context: *mut c_void,
) -> HRESULT {
    // SAFETY: `device` is non-null and a live COM object (`# Safety`), so its first word, the vtable pointer,
    // is readable.
    if device.is_null() || unsafe { device.cast::<*const Slot>().read_unaligned() } != DEVICE.as_ptr() {
        return E_INVALIDARG;
    }
    // SAFETY: `device` carries the device vtable (checked above), so it is a live `Device` proxy.
    let state = unsafe { &(*device.cast::<Device>()).state };
    *state.disposal.lock().unwrap_or_else(|e| e.into_inner()) =
        callback.map(|callback| (callback, context.expose_provenance()));
    HRESULT(0)
}

// Release Series drivers do not implement the validation driver's error filters.
extern "system" fn set_debug_error_filter(_: &Device, _: u32, _: u32) -> HRESULT {
    E_NOTIMPL
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn release_device(this: *mut Device) -> u32 {
    // SAFETY: `this` is the live device proxy the title releases (`# Safety`), as `release_with` requires.
    unsafe {
        crate::proxy::release_with(this, || {
            let hook = (*this).state.disposal.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((callback, context)) = hook {
                callback(this.cast(), core::ptr::with_exposed_provenance_mut(context));
            }
            if let Some(host) = (*this).state.pipeline_device.as_ref() {
                stream::purge_device(host.as_raw() as usize);
            }
        })
    }
}

/// Add this thread's pipeline to the per-run failure record if it failed or got
/// a stand-in.
///
/// # Safety
/// The guest shaders given to `failures::stage` must still be readable.
pub(super) unsafe fn record_pipeline(path: &str, status: HRESULT, started: std::time::Instant) {
    let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    // SAFETY: forwarded from the caller, before `finish` lets the stages go.
    crate::diagnostics::frame_breakdown::pipeline(ns, || {
        // SAFETY: forwarded from the caller (`# Safety`): the stages given to `failures::stage` are still
        // readable.
        format!("{path} {}", unsafe { crate::failures::describe(shader_cache::source_digest) })
    });
    // SAFETY: forwarded from the caller.
    let started = unsafe { crate::failures::finish(path, status.0, shader_cache::source_digest) };
    if let Some(file) = started {
        crate::diagnostics::log(&format!("pipeline failures are recorded in {}", file.display()));
    }
}

static DEVICE: Slots<160> = {
    let mut slots = object_slots::<ID3D12Device, dxgi::DxgiDevice, 160>();
    slots[0] = crate::slot!(dxgi::query);
    slots[2] = crate::slot!(release_device);
    slots[7] = crate::slot!(node_count);
    slots[8] = crate::slot!(create_queue);
    slots[9] = crate::slot!(create_allocator);
    slots[13] = crate::slot!(features::query);
    slots[14] = crate::slot!(create_heap);
    slots[15] = crate::slot!(increment_size);
    slots[16] = crate::slot!(compute::create_root_signature);
    slots[17] = crate::slot!(views::cbv);
    slots[18] = crate::slot!(views::srv);
    slots[19] = crate::slot!(views::uav);
    slots[20] = crate::slot!(views::rtv);
    slots[21] = crate::slot!(views::dsv);
    slots[22] = crate::slot!(views::sampler);
    slots[23] = crate::slot!(descriptor_copy::ranges);
    slots[24] = crate::slot!(descriptor_copy::simple);
    slots[25] = crate::slot!(allocation::info);
    slots[26] = crate::slot!(allocation::custom_heap_properties);
    slots[27] = crate::slot!(traced::committed::<false>);
    slots[28] = crate::slot!(heap::create);
    slots[29] = crate::slot!(traced::place);
    slots[30] = crate::slot!(traced::reserved);
    slots[34] = crate::slot!(reserved::make_resident);
    slots[35] = crate::slot!(reserved::evict);
    slots[36] = crate::slot!(create_fence);
    slots[37] = crate::slot!(device_removed_reason);
    slots[38] = crate::slot!(allocation::footprints);
    slots[39] = crate::slot!(queries::create_heap);
    slots[41] = crate::slot!(indirect::create_signature);
    slots[42] = crate::slot!(reserved::tiling);
    slots[43] = crate::slot!(adapter_luid);
    slots[44] = crate::slot!(traced::place_virtual);
    slots[48] = crate::slot!(create_queue_x);
    // Precompiled graphics PSO with separate driver metadata and GPU shader addresses.
    slots[57] = crate::slot!(compute::deserialize_pipeline_x);
    slots[60] = crate::slot!(graphics::create_pipeline);
    slots[61] = crate::slot!(views::sampler_x);
    slots[62] = crate::slot!(compute::create_pipeline_x);
    slots[67] = crate::slot!(compute::deserialize_pipeline_x);
    slots[69] = crate::slot!(set_debug_error_filter);
    slots[70] = crate::slot!(views::address_srv);
    slots[71] = crate::slot!(views::address_uav);
    slots[73] = crate::slot!(create_list_x);
    slots[74] = crate::slot!(heap::register_pages);
    slots[75] = crate::slot!(heap::unregister_pages);
    slots[76] = crate::slot!(traced::committed::<true>);
    slots[78] = crate::slot!(frame_events::interval);
    slots[79] = crate::slot!(frame_events::schedule);
    slots[80] = crate::slot!(frame_events::wait);
    slots[81] = crate::slot!(frame_events::statistics);
    slots[85] = crate::slot!(heap::residency_priority);
    slots[86] = crate::slot!(stream::create_pipeline);
    slots[101] = crate::slot!(ray_pipeline::create);
    slots[102] = crate::slot!(ray_build::prebuild);
    slots[106] = crate::slot!(ray_pipeline::add);
    slots[108] = crate::slot!(allocation::info2);
    slots[115] = crate::slot!(state_object::deserialize);
    slots[127] = crate::slot!(traced::committed_layout);
    slots[133] = crate::slot!(traced::place_virtual_layout);
    slots
};

pub(crate) const DEVICE_INTERFACES: &[GUID] = &[
    ID3D12Device::IID,
    ID3D12Device1::IID,
    ID3D12Device2::IID,
    ID3D12Device3::IID,
    ID3D12Device4::IID,
    ID3D12Device5::IID,
    ID3D12Device6::IID,
    ID3D12Device7::IID,
    state_object::DEVICE8,
    ID3D12Device9::IID,
    ID3D12Device10::IID,
    ID3D12Device11::IID,
];

/// # Safety
/// `adapter` must be null or a borrowed DXGI adapter. The caller must supply
/// a cleared, writable output pointer for the new guest device reference.
pub(crate) unsafe fn create(adapter: *mut c_void, requested: GUID, out: Out) -> HRESULT {
    let mut native = None;
    // SAFETY: The public factory validated its arguments. A null adapter
    // selects D3D12's default, otherwise it remains borrowed for this call.
    if let Err(error) = unsafe {
        D3D12CreateDevice::<_, ID3D12Device>(IUnknown::from_raw_borrowed(&adapter), D3D_FEATURE_LEVEL_12_0, &mut native)
    } {
        return error.code();
    }
    let Some(native) = native else {
        return E_POINTER;
    };
    crate::diagnostics::device_created(&native);
    host_profile::steer_xmem_backing(&native);
    // SAFETY: the caller holds the selected adapter through factory return.
    let pipeline_device = native.cast::<ID3D12Device2>().ok();
    let interfaces: &'static [GUID] = if native.cast::<ID3D12Device11>().is_ok() {
        DEVICE_INTERFACES
    } else if native.cast::<ID3D12Device10>().is_ok() {
        &DEVICE_INTERFACES[..11]
    } else if native.cast::<ID3D12Device9>().is_ok() {
        &DEVICE_INTERFACES[..10]
    } else if native.cast::<ID3D12Device8>().is_ok() {
        &DEVICE_INTERFACES[..9]
    } else if native.cast::<ID3D12Device7>().is_ok() {
        &DEVICE_INTERFACES[..8]
    } else if native.cast::<ID3D12Device6>().is_ok() {
        &DEVICE_INTERFACES[..7]
    } else if native.cast::<ID3D12Device5>().is_ok() {
        &DEVICE_INTERFACES[..6]
    } else if pipeline_device.is_some() {
        &[ID3D12Device::IID, ID3D12Device1::IID, ID3D12Device2::IID]
    } else {
        &[ID3D12Device::IID]
    };
    if !interfaces.contains(&requested) {
        return windows::Win32::Foundation::E_NOINTERFACE;
    }
    let state = match dxgi::DxgiDevice::new(
        // SAFETY: `adapter` is null or the live adapter the device was created on, borrowed only for this
        // call.
        unsafe { IUnknown::from_raw_borrowed(&adapter) },
        pipeline_device,
        requested == ID3D12Device11::IID,
    ) {
        Ok(state) => state,
        Err(err) => return err.code(),
    };
    // SAFETY: `DEVICE` was built for the device proxy's types, and `out` was checked writable above, as
    // `allocate` requires.
    unsafe { allocate(&DEVICE, interfaces, native, None, state, out) }
}

/// Resource-creation slots, reporting failed descriptions (see diagnostics).
mod traced {
    use super::{Device, Out, create_resource, heap};
    use core::ffi::c_void;
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_FORMAT};
    use windows::core::{GUID, HRESULT};

    /// # Safety
    ///
    /// `desc` must be null or point to a readable resource description.
    unsafe fn report(slot: u32, status: HRESULT, initial: i32, desc: *const D3D12_RESOURCE_DESC) -> HRESULT {
        // SAFETY: `desc` is null or readable (`# Safety`).
        crate::diagnostics::resource_failure(slot, status, initial, unsafe { desc.as_ref() });
        status
    }

    /// # Safety
    ///
    /// The proxy contract (`proxy` module docs).
    pub(super) unsafe extern "system" fn committed<const EXTENDED: bool>(
        device: &Device,
        properties: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC,
        initial: D3D12_RESOURCE_STATES,
        clear: *const D3D12_CLEAR_VALUE,
        iid: *const GUID,
        out: Out,
    ) -> HRESULT {
        // SAFETY: the slot's arguments come under the proxy contract (`# Safety`), as `create_resource`
        // requires.
        let status = unsafe { create_resource::<EXTENDED>(device, properties, flags, desc, initial, clear, iid, out) };
        // SAFETY: `desc` is null or the title's description (`# Safety`).
        unsafe { report(if EXTENDED { 76 } else { 27 }, status, initial.0, desc) }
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
        // SAFETY: the slot's arguments come under the proxy contract (`# Safety`), as the creation call and
        // `report` require.
        unsafe { report(29, heap::place(device, heap, offset, desc, initial, clear, iid, out), initial.0, desc) }
    }

    /// # Safety
    ///
    /// The proxy contract (`proxy` module docs).
    pub(super) unsafe extern "system" fn reserved(
        device: &Device,
        desc: *const D3D12_RESOURCE_DESC,
        initial: D3D12_RESOURCE_STATES,
        clear: *const D3D12_CLEAR_VALUE,
        iid: *const GUID,
        out: Out,
    ) -> HRESULT {
        // SAFETY: the slot's arguments come under the proxy contract (`# Safety`), as the creation call and
        // `report` require.
        unsafe { report(30, super::reserved::create(device, desc, initial, clear, iid, out), initial.0, desc) }
    }

    /// # Safety
    ///
    /// The proxy contract (`proxy` module docs).
    pub(super) unsafe extern "system" fn place_virtual(
        device: &Device,
        address: u64,
        desc: *const D3D12_RESOURCE_DESC,
        initial: D3D12_RESOURCE_STATES,
        clear: *const D3D12_CLEAR_VALUE,
        iid: *const GUID,
        out: Out,
    ) -> HRESULT {
        // SAFETY: the slot's arguments come under the proxy contract (`# Safety`), as the creation call and
        // `report` require.
        unsafe { report(44, heap::place_virtual(device, address, desc, initial, clear, iid, out), initial.0, desc) }
    }

    /// # Safety
    ///
    /// The proxy contract (`proxy` module docs).
    pub(super) unsafe extern "system" fn committed_layout(
        device: &Device,
        properties: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC,
        initial: D3D12_BARRIER_LAYOUT,
        clear: *const D3D12_CLEAR_VALUE,
        protected: *mut c_void,
        count: u32,
        formats: *const DXGI_FORMAT,
        iid: *const GUID,
        out: Out,
    ) -> HRESULT {
        // SAFETY: the slot's arguments come under the proxy contract (`# Safety`), as
        // `heap::committed_layout` requires.
        let status = unsafe {
            heap::committed_layout(device, properties, flags, desc, initial, clear, protected, count, formats, iid, out)
        };
        // SAFETY: `desc` is null or the title's description (`# Safety`).
        unsafe { report(127, status, initial.0, desc) }
    }

    /// # Safety
    ///
    /// The proxy contract (`proxy` module docs).
    pub(super) unsafe extern "system" fn place_virtual_layout(
        device: &Device,
        address: u64,
        desc: *const D3D12_RESOURCE_DESC,
        layout: D3D12_BARRIER_LAYOUT,
        clear: *const D3D12_CLEAR_VALUE,
        iid: *const GUID,
        out: Out,
    ) -> HRESULT {
        // SAFETY: the slot's arguments come under the proxy contract (`# Safety`), as the creation call and
        // `report` require.
        unsafe {
            report(133, heap::place_virtual_layout(device, address, desc, layout, clear, iid, out), layout.0, desc)
        }
    }
}
