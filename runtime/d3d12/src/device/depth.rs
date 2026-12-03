//! A Scarlett depth texture can expose its float or normalized depth plane as
//! a writable UAV. On desktop D3D12 the depth/stencil image and writable plane
//! image must be distinct.
use super::{Backing, Device, Out, RESOURCE, wrap_pageable};
use windows::Win32::Foundation::{E_INVALIDARG, E_POINTER};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
use windows::core::{HRESULT, Result};

#[derive(Clone, Copy)]
struct PairSpec {
    host_format: DXGI_FORMAT,
    depth_plane_format: DXGI_FORMAT,
    uav_format: DXGI_FORMAT,
    elem_bytes: u64,
    planes: u32,
}

fn pair_spec(format: DXGI_FORMAT) -> Option<PairSpec> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | super::format::D16_UNORM_S8_UINT => Some(PairSpec {
            host_format: DXGI_FORMAT_R32G8X24_TYPELESS,
            depth_plane_format: DXGI_FORMAT_R32_TYPELESS,
            uav_format: DXGI_FORMAT_R32_FLOAT,
            elem_bytes: 4,
            planes: 2,
        }),
        DXGI_FORMAT_R32_TYPELESS => Some(PairSpec {
            host_format: DXGI_FORMAT_R32_TYPELESS,
            depth_plane_format: DXGI_FORMAT_R32_TYPELESS,
            uav_format: DXGI_FORMAT_R32_FLOAT,
            elem_bytes: 4,
            planes: 1,
        }),
        DXGI_FORMAT_R16_TYPELESS => Some(PairSpec {
            host_format: DXGI_FORMAT_R16_TYPELESS,
            depth_plane_format: DXGI_FORMAT_R16_TYPELESS,
            uav_format: DXGI_FORMAT_R16_UNORM,
            elem_bytes: 2,
            planes: 1,
        }),
        _ => None,
    }
}

/// The depth plane needs a writable companion image for unordered access.
pub(super) fn paired(guest: &D3D12_RESOURCE_DESC) -> bool {
    pair_primary(guest).is_some()
}

pub(super) fn single_plane(guest: &D3D12_RESOURCE_DESC) -> bool {
    paired(guest) && pair_spec(guest.Format).is_some_and(|spec| spec.planes == 1)
}

/// Host description for a guest image the desktop cannot create as described.
pub(super) fn primary(desc: &D3D12_RESOURCE_DESC) -> Option<D3D12_RESOURCE_DESC> {
    pair_primary(desc).or_else(|| super::format::substitute(desc))
}

fn pair_primary(desc: &D3D12_RESOURCE_DESC) -> Option<D3D12_RESOURCE_DESC> {
    let spec = pair_spec(desc.Format)?;
    // Strip Xbox texture metadata/compression bits (including 0x100 on textures)
    // while keeping standard desktop texture flags.
    let host_flags = D3D12_RESOURCE_FLAGS(desc.Flags.0 & 0x7f);
    let required = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let allowed = required | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && (host_flags & required) == required
        && (host_flags.0 & !allowed.0) == 0
        && desc.MipLevels == 1
        && desc.DepthOrArraySize >= 1
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0
        && desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN)
        .then_some(D3D12_RESOURCE_DESC {
            Format: spec.host_format,
            Flags: D3D12_RESOURCE_FLAGS(host_flags.0 & !D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0),
            ..*desc
        })
}

/// While a single-plane paired depth image is logically in UNORDERED_ACCESS,
/// its primary depth surface stays parked in COPY_SOURCE so leaving UAV can
/// copy back cleanly. Two-plane depth/stencil requires distinct per-plane
/// initial states and cannot start in UNORDERED_ACCESS.
pub(super) fn host_initial_state(
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<D3D12_RESOURCE_STATES> {
    if state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && single_plane(desc) {
        Some(D3D12_RESOURCE_STATE_COPY_SOURCE)
    } else if state.contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        None
    } else {
        Some(state)
    }
}

/// `host_initial_state` for an image created with a barrier layout (the
/// placed path): a single-plane paired depth image the title starts in
/// UNORDERED_ACCESS has its depth surface start in COPY_SOURCE, where the
/// enhanced handoff (`commands::depth::enhanced_handoff`) expects it while the
/// image is logically in unordered access. `None` for a two-plane pair.
pub(super) fn host_initial_layout(
    desc: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
) -> Option<D3D12_BARRIER_LAYOUT> {
    if layout != D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS {
        Some(layout)
    } else if single_plane(desc) {
        Some(D3D12_BARRIER_LAYOUT_COPY_SOURCE)
    } else {
        None
    }
}

pub(super) fn host_uav_desc(
    guest_format: DXGI_FORMAT,
    slices: u32,
    view: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
    has_counter: bool,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    if has_counter {
        return None;
    }
    let spec = pair_spec(guest_format)?;
    let format_ok = match guest_format {
        DXGI_FORMAT_R32G8X24_TYPELESS => matches!(
            view.Format,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
                | DXGI_FORMAT_R32_FLOAT
                | DXGI_FORMAT_R32_TYPELESS
                | DXGI_FORMAT_UNKNOWN
        ),
        super::format::D16_UNORM_S8_UINT => matches!(
            view.Format,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS | DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_UNKNOWN
        ),
        DXGI_FORMAT_R32_TYPELESS => {
            matches!(view.Format, DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_UNKNOWN)
        }
        DXGI_FORMAT_R16_TYPELESS => {
            matches!(view.Format, DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_UNKNOWN)
        }
        _ => false,
    };
    if !format_ok {
        return None;
    }
    let dim_ok = match view.ViewDimension {
        // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
        D3D12_UAV_DIMENSION_TEXTURE2D => unsafe {
            slices == 1 && view.Anonymous.Texture2D.MipSlice == 0 && view.Anonymous.Texture2D.PlaneSlice == 0
        },
        // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => unsafe {
            let arr = view.Anonymous.Texture2DArray;
            arr.MipSlice == 0
                && arr.PlaneSlice == 0
                && arr.FirstArraySlice < slices
                && (arr.ArraySize == u32::MAX
                    || (arr.ArraySize > 0
                        && arr.FirstArraySlice.checked_add(arr.ArraySize).is_some_and(|end| end <= slices)))
        },
        _ => false,
    };
    dim_ok.then_some(D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: spec.uav_format, ..*view })
}

pub(crate) struct Pair {
    pub(crate) guest: D3D12_RESOURCE_DESC,
    pub(crate) image: ID3D12Resource,
    pub(crate) transfer: ID3D12Resource,
    pub(crate) depth_plane: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) image_plane: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) slices: u32,
    pub(crate) planes: u32,
}

fn footprint(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    format: DXGI_FORMAT,
    elem_bytes: u64,
) -> Result<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> {
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0, 0, 0);
    // SAFETY: `desc` is a description borrowed for the call, and the outputs are locals.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            0,
            1,
            0,
            Some(&mut layout),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        )
    };
    if bytes == u64::MAX
        || layout.Footprint.Format != format
        || layout.Footprint.Depth != 1
        || u64::from(layout.Footprint.Width) != desc.Width
        || rows != desc.Height
        || layout.Footprint.Height != rows
        || row_bytes != desc.Width * elem_bytes
    {
        return Err(E_INVALIDARG.into());
    }
    Ok(layout)
}

impl Pair {
    pub(super) fn new(
        device: &ID3D12Device,
        heap: &D3D12_HEAP_PROPERTIES,
        guest: &D3D12_RESOURCE_DESC,
        primary: &D3D12_RESOURCE_DESC,
    ) -> Result<Self> {
        let spec = pair_spec(guest.Format).ok_or_else(|| windows::core::Error::from(E_INVALIDARG))?;
        let companion = D3D12_RESOURCE_DESC {
            Format: spec.uav_format,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..*primary
        };
        let mut depth_plane = footprint(device, primary, spec.depth_plane_format, spec.elem_bytes)?;
        let mut image_plane = footprint(device, &companion, spec.uav_format, spec.elem_bytes)?;
        let pitch = depth_plane.Footprint.RowPitch.max(image_plane.Footprint.RowPitch);
        depth_plane.Footprint.RowPitch = pitch;
        image_plane.Footprint.RowPitch = pitch;
        let staging = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(pitch) * u64::from(guest.Height),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let allocate = |desc: &D3D12_RESOURCE_DESC, state| {
            let mut result = None;
            // SAFETY: the heap properties and description are locals, and `result` a local output.
            unsafe { device.CreateCommittedResource(heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut result)? };
            let result: ID3D12Resource = result.ok_or_else(|| windows::core::Error::from(E_POINTER))?;
            crate::device::charges::committed(device, &result, heap, crate::device::charges::Category::DepthStencil);
            Ok::<_, windows::core::Error>(result)
        };
        Ok(Self {
            guest: *guest,
            image: allocate(&companion, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?,
            transfer: allocate(&staging, D3D12_RESOURCE_STATE_COPY_DEST)?,
            depth_plane,
            image_plane,
            slices: u32::from(guest.DepthOrArraySize),
            planes: spec.planes,
        })
    }
}

/// # Safety
///
/// `out` must be null or writable, as for `CreateCommittedResource` (the proxy contract).
pub(super) unsafe fn wrap<const CONSOLE_LAYOUT: bool>(
    device: &Device,
    heap: &D3D12_HEAP_PROPERTIES,
    guest: &D3D12_RESOURCE_DESC,
    primary: Option<&D3D12_RESOURCE_DESC>,
    initial: D3D12_RESOURCE_STATES,
    native: Option<ID3D12Resource>,
    out: Out,
) -> HRESULT {
    let Some(native) = native else {
        return E_POINTER;
    };
    let backing = match primary {
        None if CONSOLE_LAYOUT => Backing::ConsoleLayout(guest.Layout, guest.Flags),
        None => Backing::Native,
        Some(_) if !paired(guest) => Backing::Translated(*guest),
        Some(host_desc) => match Pair::new(&device.native, heap, guest, host_desc) {
            Ok(pair) => Backing::Depth(Box::new(pair)),
            Err(error) => return error.code(),
        },
    };
    let mut state = super::ResourceState::from(backing);
    state.blas_buffer = device.state.blas.register(&native, heap.Type, guest, initial);
    // SAFETY: `out` is null or the title's writable output (`# Safety`), and `RESOURCE` matches the resource
    // proxy, as `wrap_pageable` requires.
    unsafe { wrap_pageable(Ok(native), &RESOURCE, device, state, out) }
}

#[cfg(test)]
#[path = "../tests/device/depth.rs"]
mod tests;
