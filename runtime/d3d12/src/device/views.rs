//! Standard Xbox resource views and samplers, device slots 17 through 22.
mod addressed;
mod creation;
mod mirrors;
pub(super) use addressed::AddressSrv;
pub(super) use addressed::AddressUav;
pub(crate) use addressed::LinearResource;
use addressed::PlacedView;
pub(super) use addressed::address_srv;
pub(super) use addressed::address_uav;
use addressed::buffer_at;
pub(crate) use addressed::linear_resource;
use addressed::placed_view;
use addressed::rebase_view;
#[cfg(test)]
use addressed::{ROOT_VIEW_REACH, committed_region, committed_run, earlier_page, root_view_import, root_view_window};
use addressed::{buffer_stride, element_stride};
pub(crate) use addressed::{
    command_buffer_address, command_buffer_address_flags, mapped_buffer_address, root_view_address,
};
pub(super) use creation::dsv;
pub(super) use creation::rtv;
pub(super) use creation::sampler;
pub(super) use creation::sampler_x;
pub(super) use creation::srv;
pub(super) use creation::uav;
#[cfg(test)]
use creation::{default_texture_uav_desc, xbox_sampler_desc};
pub(super) use mirrors::cbv;
pub(crate) use mirrors::snapshot_cbv_mirrors;
use mirrors::srv_mirror;

mod byte_offset;
pub(super) use byte_offset::AddressViews;

use super::{Device, identity, resource};
use crate::proxy::fail_call;
use core::ffi::c_void;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

fn check_destination(handle: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if handle.ptr == 0 {
        fail_call(format_args!("null D3D12 descriptor destination"));
    }
}

// A null resource and an explicit description create a typed null descriptor.
// Non-null resources are borrowed from their guest proxies throughout the call.
/// # Safety
///
/// `object` must be null or a live guest COM object owned by `device`, and `desc` null or a readable `D`.
unsafe fn view_resource<'a, D>(
    device: &Device,
    object: *mut c_void,
    desc: *const D,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<&'a ID3D12Resource> {
    check_destination(handle);
    if object.is_null() {
        if desc.is_null() {
            fail_call(format_args!("null D3D12 view needs an explicit description"));
        }
        return None;
    }
    Some(
        // SAFETY: `object` is non-null here and a live guest COM object of this device (`# Safety`), as
        // `resource` requires.
        unsafe { resource(object, identity(device).as_raw()) }
            .unwrap_or_else(|| fail_call(format_args!("invalid D3D12 view resource"))),
    )
}

// Desktop textures have no buffer GPU VA. Reserve address space on demand
// for the Xbox descriptor API, which identifies the original texture by VA.
pub(crate) struct TextureAddress {
    pub(super) base: usize,
    pub(super) buffer_offset: u64,
    native: ID3D12Resource,
    registry: std::sync::Arc<super::placement::Views<Self>>,
    owns_address: bool,
    pub(super) depth: Option<Box<super::depth::Pair>>,
    _render_heap: Option<std::sync::Arc<super::heap::RenderHeap>>,
    _title_memory: Option<super::title_memory::GuestMemory>,
    buffer_heap: Option<std::sync::Arc<super::heap::ImportedHeap>>,
    pub(super) gpu_mapping: Option<std::sync::Arc<crate::commands::page_mapping::BufferMapping>>,
}

impl TextureAddress {
    fn offset(&self, address: u64) -> u64 {
        self.buffer_offset + (address - self.base as u64)
    }

    /// An imported buffer whose pages were since remapped still shows the old
    /// pages. Lookups skip it so the next use imports the current mapping.
    fn is_stale(&self) -> bool {
        self.buffer_heap.as_ref().is_some_and(|heap| !heap.is_live())
    }

    pub(super) fn register(
        device: &Device,
        native: &ID3D12Resource,
        desc: &D3D12_RESOURCE_DESC,
    ) -> std::sync::Arc<Self> {
        use windows::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        let size = super::allocation::allocation_info_for(&device.native, 0, desc).SizeInBytes;
        // SAFETY: reserving fresh address space takes no pointers and touches no existing memory.
        let base =
            unsafe { VirtualAlloc(None, usize::try_from(size).expect("64-bit usize"), MEM_RESERVE, PAGE_NOACCESS) }
                .addr();
        Self::at(device, native, base, true, None)
    }

    pub(super) fn at(
        device: &Device,
        native: &ID3D12Resource,
        base: usize,
        owns_address: bool,
        memory: Option<super::title_memory::GuestMemory>,
    ) -> std::sync::Arc<Self> {
        Self::with_heap(device, native, base, owns_address, memory, None, None, 0, None)
    }

    pub(super) fn with_heap(
        device: &Device,
        native: &ID3D12Resource,
        base: usize,
        owns_address: bool,
        memory: Option<super::title_memory::GuestMemory>,
        heap: Option<std::sync::Arc<super::heap::RenderHeap>>,
        depth: Option<Box<super::depth::Pair>>,
        buffer_offset: u64,
        buffer_heap: Option<std::sync::Arc<super::heap::ImportedHeap>>,
    ) -> std::sync::Arc<Self> {
        Self {
            base,
            buffer_offset,
            native: native.clone(),
            registry: device.state.texture_addresses.clone(),
            owns_address,
            _title_memory: memory,
            _render_heap: heap,
            depth,
            buffer_heap,
            gpu_mapping: None,
        }
        .publish()
    }

    pub(super) fn mapped_buffer(
        device: &Device,
        native: &ID3D12Resource,
        address: u64,
        offset: u64,
        mapping: std::sync::Arc<crate::commands::page_mapping::BufferMapping>,
        publish: bool,
    ) -> std::sync::Arc<Self> {
        let entry = Self {
            base: usize::try_from(address).expect("64-bit usize"),
            buffer_offset: offset,
            native: native.clone(),
            registry: device.state.texture_addresses.clone(),
            owns_address: false,
            _title_memory: None,
            _render_heap: None,
            depth: None,
            buffer_heap: None,
            gpu_mapping: Some(mapping),
        };
        // A command-only buffer lives in its recording allocator. Publishing
        // it would let another allocator borrow just its native resource and
        // lose its page mapping when this recording is reset.
        if publish { entry.publish() } else { std::sync::Arc::new(entry) }
    }

    fn publish(self) -> std::sync::Arc<Self> {
        let entry = std::sync::Arc::new(self);
        if entry.base != 0 {
            entry.registry.set(entry.base, Some(&entry));
        }
        entry
    }
}

impl Drop for TextureAddress {
    fn drop(&mut self) {
        use windows::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        if self.base != 0 {
            self.registry.remove_if(self.base, self);
            if self.owns_address {
                // SAFETY: `owns_address` means `base` is the reservation `register` made, released only here.
                let _ = unsafe { VirtualFree(self.base as _, 0, MEM_RELEASE) };
            }
        }
    }
}

fn desktop_cbv_bytes(guest: u32) -> u32 {
    if guest <= D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT * 16 {
        guest.next_multiple_of(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT)
    } else {
        guest
    }
}

/// Buffers imported for commands that address guest memory directly, such as
/// fence labels and root views. A list keeps only the native buffer, so without
/// this the import's registry entry dies with the command, and the next command
/// at that address imports the pages again: a root view imports megabytes, and
/// where section-backed pages are mirrored each import is a separate copy.
/// Only imports whose pages stay mapped while they live are kept: a host copy,
/// or title pages under an xmem hold. An import of other title memory, such as
/// the title's own VirtualAlloc, would outlive memory the title may release:
/// every later submission on the device, the driver's own included, would name
/// the freed pages, and the kernel refuses those.
pub(crate) struct CommandImports<T = TextureAddress> {
    /// Imports by their last use; the smallest stamp is the least recent.
    by_use: std::collections::BTreeMap<u64, std::sync::Arc<T>>,
    /// The last-use stamp of each kept import, by address.
    stamps: std::collections::HashMap<usize, u64>,
    next: u64,
}

impl<T> Default for CommandImports<T> {
    fn default() -> Self {
        Self { by_use: Default::default(), stamps: Default::default(), next: 0 }
    }
}

/// An import `CommandImports` may keep.
pub(crate) trait HeldPages {
    /// Whether the pages the import reads stay mapped while it lives.
    fn pages_held(&self) -> bool;
}

impl HeldPages for TextureAddress {
    fn pages_held(&self) -> bool {
        self.buffer_heap.as_ref().is_some_and(|heap| heap.pages_held())
    }
}

impl<T: HeldPages> CommandImports<T> {
    /// Imports kept at most; the least recently used is released first, so a
    /// label page that every frame writes and waits on stays.
    const LIMIT: usize = 1024;

    pub(crate) fn keep(&mut self, entry: &std::sync::Arc<T>) {
        if !entry.pages_held() {
            return;
        }
        self.next += 1;
        let key = std::sync::Arc::as_ptr(entry).addr();
        let kept = self
            .stamps
            .insert(key, self.next)
            .and_then(|old| self.by_use.remove(&old))
            .unwrap_or_else(|| entry.clone());
        self.by_use.insert(self.next, kept);
        while self.by_use.len() > Self::LIMIT {
            if let Some((_, old)) = self.by_use.pop_first() {
                self.stamps.remove(&std::sync::Arc::as_ptr(&old).addr());
            }
        }
    }
}

// An address-only descriptor can be the sole owner of its backing resource.
#[derive(Clone)]
pub(crate) enum DescriptorBacking {
    StructuredSrv {
        owner: Option<std::sync::Arc<DescriptorBacking>>,
        stride: u32,
    },
    TextureStore {
        _owner: Option<std::sync::Arc<DescriptorBacking>>,
        component: tuxbox_dxbc::store_view::Component,
    },
    ConstantBuffer {
        _address: Option<std::sync::Arc<TextureAddress>>,
        access: Option<super::shader_buffers::BufferUse>,
    },
    ShaderBuffer {
        owner: std::sync::Arc<DescriptorBacking>,
        access: super::shader_buffers::BufferUse,
        counter: Option<super::shader_buffers::BufferUse>,
    },
    Registered {
        _address: std::sync::Arc<TextureAddress>,
        _counter: Option<std::sync::Arc<TextureAddress>>,
    },
    BufferAlias {
        native: ID3D12Resource,
        original: std::sync::Arc<TextureAddress>,
    },
    Placed {
        _texture: std::sync::Arc<super::placement::Texture>,
    },
    Resource {
        _native: ID3D12Resource,
        _depth: Option<ID3D12Resource>,
        _counter: Option<ID3D12Resource>,
    },
}

impl DescriptorBacking {
    fn srv(
        owner: Option<Self>,
        access: Option<super::shader_buffers::BufferUse>,
        view: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    ) -> Option<Self> {
        let backing = Self::buffer(owner, access, None);
        if let Some(view) = view
            && view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER
            && view.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN
        {
            // SAFETY: the dimension selects the buffer arm.
            let buffer = unsafe { view.Anonymous.Buffer };
            let stride = buffer.StructureByteStride;
            if buffer.Flags == D3D12_BUFFER_SRV_FLAG_NONE && (4..=2048).contains(&stride) && stride.is_multiple_of(4) {
                return Some(Self::StructuredSrv { owner: backing.map(std::sync::Arc::new), stride });
            }
        }
        backing
    }

    fn buffer(
        owner: Option<Self>,
        access: Option<super::shader_buffers::BufferUse>,
        counter: Option<super::shader_buffers::BufferUse>,
    ) -> Option<Self> {
        owner.map(|owner| match access.or(counter) {
            Some(used) => Self::ShaderBuffer { owner: std::sync::Arc::new(owner), access: used, counter },
            None => owner,
        })
    }

    /// The buffer bytes a shader can reach through this view. A descriptor
    /// map keeps them per heap (`placement::DescriptorMap::noting`).
    pub(in crate::device) fn buffer_uses(&self, uses: &mut impl Extend<super::shader_buffers::BufferUse>) {
        match self {
            Self::StructuredSrv { owner, .. } => {
                if let Some(owner) = owner {
                    owner.buffer_uses(uses);
                }
            }
            Self::ShaderBuffer { access, counter, .. } => {
                uses.extend([*access]);
                uses.extend(counter.iter().copied());
            }
            Self::ConstantBuffer { access, .. } => uses.extend(access.iter().copied()),
            Self::TextureStore { .. }
            | Self::Registered { .. }
            | Self::BufferAlias { .. }
            | Self::Placed { .. }
            | Self::Resource { .. } => {}
        }
    }
}

pub(super) fn view_backing(
    proxy: Option<&super::Resource>,
    native: Option<&ID3D12Resource>,
    counter_proxy: Option<&super::Resource>,
    counter_native: Option<&ID3D12Resource>,
) -> Option<DescriptorBacking> {
    if let Some(proxy) = proxy {
        return match &proxy.state.backing {
            super::Backing::Placed(texture) => {
                Some(DescriptorBacking::Placed { _texture: std::sync::Arc::clone(texture) })
            }
            super::Backing::Addressed(address, _) => {
                let counter = counter_proxy.and_then(|c| match &c.state.backing {
                    super::Backing::Addressed(addr, _) => Some(std::sync::Arc::clone(addr)),
                    super::Backing::Native
                    | super::Backing::ConsoleLayout(..)
                    | super::Backing::Placed(_)
                    | super::Backing::Depth(_)
                    | super::Backing::Translated(_) => None,
                });
                Some(DescriptorBacking::Registered { _address: std::sync::Arc::clone(address), _counter: counter })
            }
            super::Backing::Depth(pair) => Some(DescriptorBacking::Resource {
                _native: proxy.native.clone(),
                _depth: Some(pair.image.clone()),
                _counter: counter_native.cloned(),
            }),
            super::Backing::Native | super::Backing::ConsoleLayout(..) | super::Backing::Translated(_) => {
                Some(DescriptorBacking::Resource {
                    _native: proxy.native.clone(),
                    _depth: None,
                    _counter: counter_native.cloned(),
                })
            }
        };
    }
    native.map(|native| DescriptorBacking::Resource {
        _native: native.clone(),
        _depth: None,
        _counter: counter_native.cloned(),
    })
}

/// # Safety
///
/// `device` must point to a live guest `Device`.
pub(crate) unsafe fn clear_buffer_alias(
    device: *mut c_void,
    cpu: usize,
    resource: &super::Resource,
) -> windows::core::Result<Option<ID3D12Resource>> {
    // SAFETY: the caller passes a live guest `Device` (`# Safety`).
    let device = unsafe { &*device.cast::<Device>() };
    let view = device.state.imported_views.lookup(cpu);
    let mut backing = view.as_ref();
    if let Some(DescriptorBacking::ShaderBuffer { owner, .. }) = backing {
        backing = Some(owner);
    }
    let Some(DescriptorBacking::BufferAlias { native, original }) = backing else { return Ok(None) };
    if !matches!(&resource.state.backing, super::Backing::Addressed(a, _) if std::sync::Arc::ptr_eq(a, original)) {
        return Err(windows::Win32::Foundation::E_INVALIDARG.into());
    }
    Ok(Some(native.clone()))
}

/// The guest device owns the descriptor metadata for ordinary heaps and for
/// the staging handles of virtualized heaps. Descriptor copies preserve it.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device.
pub(crate) unsafe fn is_constant_buffer(owner: &windows::core::IUnknown, handle: usize) -> bool {
    // SAFETY: `owner` is a live guest device's controlling unknown (`# Safety`), which begins the `Device`.
    let device = unsafe { &*owner.as_raw().cast::<Device>() };
    matches!(device.state.imported_views.lookup(handle), Some(DescriptorBacking::ConstantBuffer { .. }))
}

const _: () = assert!(std::mem::offset_of!(AddressSrv, address) == 40);

const _: () = assert!(
    std::mem::offset_of!(AddressUav, address) == 40
        && std::mem::offset_of!(AddressUav, counter_address) == 48
        && std::mem::offset_of!(AddressUav, memory_type) == 56
);

#[cfg(test)]
#[path = "../tests/device/views.rs"]
mod tests;
