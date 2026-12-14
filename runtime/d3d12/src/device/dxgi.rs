//! The DXGI interface is embedded in the guest device and shares its reference count.
use super::{Device, Out};
use crate::proxy;
use core::{ffi::c_void, mem::offset_of, ptr};
use std::sync::OnceLock;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_POINTER, S_OK};
use windows::Win32::Graphics::{
    Direct3D12::{ID3D12Device2, ID3D12Object},
    Dxgi::*,
};
use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface, Result};

#[repr(C)]
pub(crate) struct DxgiDevice {
    vtable: &'static IDXGIDevice1_Vtbl,
    reserved: usize,
    // Xbox inline descriptor helpers read this byte before choosing slot 24.
    // A desktop CPU descriptor handle is opaque, so request the device API.
    use_descriptor_api: u8,
    pub(super) device11_queue: bool,
    adapter: OnceLock<IDXGIAdapter>,
    pub(crate) descriptor_arenas: std::sync::Arc<super::descriptor_paging::Registry>,
    pub(super) pipeline_device: Option<ID3D12Device2>,
    pub(super) render_heaps: super::heap::RenderHeaps,
    pub(crate) page_pools: super::heap::PagePools,
    pub(super) gpu_tiles: OnceLock<windows::Win32::Graphics::Direct3D12::D3D12_TILED_RESOURCES_TIER>,
    pub(crate) gpu_mappings: crate::commands::page_mapping::Buffers,
    pub(super) shader_imports: super::shader_buffers::Imports,
    pub(super) imported_views: std::sync::Arc<super::placement::DescriptorMap<super::views::DescriptorBacking>>,
    /// Console buffer strides of CBV/SRV/UAV views by native CPU handle, so
    /// copies into a paged heap carry them (see `descriptor_paging::strides`).
    pub(super) view_strides: std::sync::Arc<super::placement::DescriptorMap<u32>>,
    pub(super) byte_offset_views: OnceLock<super::views::AddressViews>,
    pub(super) texture_addresses: std::sync::Arc<super::placement::Views<super::views::TextureAddress>>,
    /// Buffers imported for commands that address guest memory directly, kept
    /// so the next command at that address reaches the same import (see
    /// `views::CommandImports`).
    pub(super) command_imports: std::sync::Mutex<super::views::CommandImports>,
    pub(super) blas: super::blas::Buffers,
    pub(super) media: super::media::Sources,
    pub(crate) placements: super::placement::Placements,
    pub(super) emulate_stencil: OnceLock<bool>,
    packed_uav_native: OnceLock<(bool, bool)>,
    pub(super) init_transition: std::sync::Mutex<Option<super::allocation::InitTransition>>,
    pub(super) tile_binds: super::allocation::TileBinds,
    pub(super) host: super::host_profile::Probes,
    pub(super) depth_views: std::sync::Arc<super::placement::Views<super::stencil::Surface>>,
    pub(super) disposal: std::sync::Mutex<Option<(super::DisposeCallback, usize)>>,
    pub(super) frames: super::frame_events::FrameEvents,
    pub(super) deferred: super::deferred::Deferred,
    pub(super) timer_pool: crate::gpu_timing::TimerPool,
}

const _: () = assert!(offset_of!(Device, state) + offset_of!(DxgiDevice, use_descriptor_api) == 0x18);

impl DxgiDevice {
    pub(super) fn new(
        selected: Option<&IUnknown>,
        pipeline_device: Option<ID3D12Device2>,
        device11_queue: bool,
    ) -> Result<Self> {
        let adapter = match selected {
            Some(selected) => OnceLock::from(selected.cast::<IDXGIAdapter>()?),
            None => OnceLock::new(),
        };
        Ok(Self {
            vtable: &TABLE,
            reserved: 0,
            use_descriptor_api: 1,
            device11_queue,
            adapter,
            descriptor_arenas: Default::default(),
            pipeline_device,
            render_heaps: Default::default(),
            page_pools: Default::default(),
            gpu_mappings: Default::default(),
            gpu_tiles: OnceLock::new(),
            shader_imports: Default::default(),
            imported_views: std::sync::Arc::new(super::placement::DescriptorMap::noting(
                super::views::DescriptorBacking::buffer_uses,
            )),
            view_strides: Default::default(),
            texture_addresses: Default::default(),
            command_imports: Default::default(),
            byte_offset_views: Default::default(),
            emulate_stencil: Default::default(),
            packed_uav_native: Default::default(),
            init_transition: std::sync::Mutex::new(None),
            tile_binds: Default::default(),
            host: Default::default(),
            depth_views: Default::default(),
            frames: Default::default(),
            deferred: Default::default(),
            timer_pool: Default::default(),
            disposal: Default::default(),
            blas: Default::default(),
            media: Default::default(),
            placements: Default::default(),
        })
    }
}

// SAFETY: All DXGI vtable calls receive a live pointer to the state member of
// a repr(C) Device. The state begins with its own vtable at byte offset zero.
/// # Safety
///
/// `this` must point to the `state` member of a live `Device`.
unsafe fn device(this: *mut c_void) -> *mut Device {
    // SAFETY: `this` points to the `state` member of a live `Device` (`# Safety`), so stepping back by its
    // offset stays inside that device.
    unsafe { this.byte_sub(offset_of!(Device, state)).cast() }
}

// Called by both interfaces. Only the DXGI family gets the secondary pointer.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn query(this: *mut Device, iid: *const GUID, out: Out) -> HRESULT {
    if !out.is_null() && !iid.is_null() {
        // SAFETY: `iid` is the title's GUID, checked non-null above (the proxy contract).
        let id = unsafe { iid.read_unaligned() };
        if [IDXGIDevice1::IID, IDXGIDevice::IID, IDXGIObject::IID].contains(&id) {
            // SAFETY: this is the live controlling device. One owned reference
            // keeps the embedded DXGI interface valid until its Release.
            unsafe {
                proxy::add_ref(this);
                out.write(ptr::addr_of_mut!((*this).state).cast());
            }
            return S_OK;
        }
    }
    // SAFETY: `this` is a live device (the proxy contract), and `iid` and `out` are the title's, null or
    // valid.
    unsafe { proxy::query(this, iid, out) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn dxgi_query(this: *mut c_void, iid: *const GUID, out: Out) -> HRESULT {
    // SAFETY: `this` is a live device (the proxy contract), and `iid` and `out` are the title's, null or
    // valid.
    unsafe { query(device(this), iid, out) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is the `state` member of a live device (the proxy contract), so `device(this)` is that
    // device, as `add_ref` requires.
    unsafe { proxy::add_ref(device(this)) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is the `state` member of a live device the title releases (the proxy contract), as
    // `release_device` requires.
    unsafe { super::release_device(device(this)) }
}

fn adapter(device: &Device) -> Result<&IDXGIAdapter> {
    if let Some(adapter) = device.state.adapter.get() {
        return Ok(adapter);
    }
    // SAFETY: the guest owns a live native device. Its LUID identifies the
    // adapter D3D12 selected when the caller passed a null adapter.
    let native = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        factory.EnumAdapterByLuid(device.native.GetAdapterLuid())?
    };
    Ok(device.state.adapter.get_or_init(|| native))
}

/// Cached native typed-UAV support for packed formats whose fallback casts to
/// a raw integer format (`B5G5R5A1_UNORM` -> `R16_UINT`, `R9G9B9E5_SHAREDEXP` -> `R32_UINT`).
pub(super) fn supports_native_packed_uav(
    device: &Device,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B5G5R5A1_UNORM, DXGI_FORMAT_R9G9B9E5_SHAREDEXP};
    let &(bgra5551, rgb9e5) = device.state.packed_uav_native.get_or_init(|| {
        (
            super::allocation::supports_typed_uav(&device.native, DXGI_FORMAT_B5G5R5A1_UNORM),
            super::allocation::supports_typed_uav(&device.native, DXGI_FORMAT_R9G9B9E5_SHAREDEXP),
        )
    });
    match format {
        DXGI_FORMAT_B5G5R5A1_UNORM => bgra5551,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => rgb9e5,
        _ => true,
    }
}

/// The PCI vendor and device of the adapter behind this device.
pub(super) fn adapter_ids(device: &Device) -> Option<(u32, u32)> {
    // SAFETY: the adapter is a live interface held by the device.
    let description = unsafe { adapter(device).ok()?.GetDesc() }.ok()?;
    Some((description.VendorId, description.DeviceId))
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn get_parent(this: *mut c_void, iid: *const GUID, out: Out) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller supplies a writable interface pointer.
    unsafe { out.write(ptr::null_mut()) };
    if iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is the `state` member of a live device (the proxy contract), so `device(this)` is that
    // device.
    match adapter(unsafe { &*device(this) }) {
        // SAFETY: `iid` and `out` are the title's, null or valid (the proxy contract).
        Ok(parent) => unsafe { parent.query(iid, out) },
        Err(err) => err.code(),
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn get_adapter(this: *mut c_void, out: Out) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a live device and `out` the title's output (the proxy contract), as `get_parent`
    // requires.
    unsafe { get_parent(this, &IDXGIAdapter::IID, out) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn set_private(this: *mut c_void, key: *const GUID, size: u32, data: *const c_void) -> HRESULT {
    // SAFETY: `this` is the `state` member of a live device (the proxy contract), so `device(this)` is that
    // device.
    let obj: &ID3D12Object = unsafe { &(*device(this)).native }.into();
    // SAFETY: the title's arguments pass through unchanged to the device's own method, valid as it documents
    // (the proxy contract).
    unsafe { (obj.vtable().SetPrivateData)(obj.as_raw(), key, size, data) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn set_interface(this: *mut c_void, key: *const GUID, value: *mut c_void) -> HRESULT {
    // SAFETY: `this` is the `state` member of a live device (the proxy contract), so `device(this)` is that
    // device.
    let obj: &ID3D12Object = unsafe { &(*device(this)).native }.into();
    // SAFETY: the title's arguments pass through unchanged to the device's own method, valid as it documents
    // (the proxy contract).
    unsafe { (obj.vtable().SetPrivateDataInterface)(obj.as_raw(), key, value) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn get_private(
    this: *mut c_void,
    key: *const GUID,
    size: *mut u32,
    data: *mut c_void,
) -> HRESULT {
    // SAFETY: `this` is the `state` member of a live device (the proxy contract), so `device(this)` is that
    // device.
    let obj: &ID3D12Object = unsafe { &(*device(this)).native }.into();
    // SAFETY: the title's arguments pass through unchanged to the device's own method, valid as it documents
    // (the proxy contract).
    unsafe { (obj.vtable().GetPrivateData)(obj.as_raw(), key, size, data) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn create_surface(
    _: *mut c_void,
    _: *const DXGI_SURFACE_DESC,
    _: u32,
    _: DXGI_USAGE,
    _: *const DXGI_SHARED_RESOURCE,
    _: Out,
) -> HRESULT {
    E_NOTIMPL
}
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn query_residency(
    _: *mut c_void,
    _: *const *mut c_void,
    _: *mut DXGI_RESIDENCY,
    _: u32,
) -> HRESULT {
    E_NOTIMPL
}
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn set_priority(_: *mut c_void, _: i32) -> HRESULT {
    E_NOTIMPL
}
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn get_priority(_: *mut c_void, _: *mut i32) -> HRESULT {
    E_NOTIMPL
}
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn set_latency(_: *mut c_void, _: u32) -> HRESULT {
    E_NOTIMPL
}
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn get_latency(_: *mut c_void, _: *mut u32) -> HRESULT {
    E_NOTIMPL
}

static TABLE: IDXGIDevice1_Vtbl = IDXGIDevice1_Vtbl {
    base__: IDXGIDevice_Vtbl {
        base__: IDXGIObject_Vtbl {
            base__: IUnknown_Vtbl { QueryInterface: dxgi_query, AddRef: add_ref, Release: release },
            SetPrivateData: set_private,
            SetPrivateDataInterface: set_interface,
            GetPrivateData: get_private,
            GetParent: get_parent,
        },
        GetAdapter: get_adapter,
        CreateSurface: create_surface,
        QueryResourceResidency: query_residency,
        SetGPUThreadPriority: set_priority,
        GetGPUThreadPriority: get_priority,
    },
    SetMaximumFrameLatency: set_latency,
    GetMaximumFrameLatency: get_latency,
};
