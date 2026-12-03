//! How a resource description maps to an XG plane.

use super::*;

// XG's linear NV12 surface contains full-height luma followed by half-height
// interleaved chroma. Both use the same 256-byte-aligned row pitch.
pub(in crate::device) fn nv12_pitch(desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_NV12
        && desc.Layout.0 == 0x100
        && desc.Flags.0 == 0x300000
        && desc.Width > 0
        && desc.Width <= 16384
        && desc.Width.is_multiple_of(2)
        && desc.Height > 0
        && desc.Height <= 16384
        && desc.Height.is_multiple_of(2)
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0)
        .then(|| desc.Width.next_multiple_of(256))
}

/// Xbox layouts whose byte size comes from the XG plane calculator.
pub(in crate::device) fn console_layout(layout: i32) -> bool {
    matches!(layout, 0x100..=0x102 | 0x105 | 0x109..=0x10a | 0x111 | 0x112)
}

pub(in crate::device) fn color_plane(desc: &D3D12_RESOURCE_DESC) -> Result<Plane> {
    let flags = if (desc.Layout.0 == 0x105 && desc.Flags.0 & !0x300004 == 0)
        || (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
            && desc.Layout.0 == 0x105
            && desc.Flags.0 & !0x300005 == 0
            && !matches!(desc.Format.0, 70..=84 | 94..=99))
    {
        0
    } else {
        desc.Flags.0.cast_unsigned()
    };
    let layout = Desc {
        dimension: desc.Dimension.0.cast_unsigned(),
        alignment: desc.Alignment,
        width: desc.Width,
        height: desc.Height,
        slices: desc.DepthOrArraySize,
        mips: desc.MipLevels,
        format: desc.Format.0.cast_unsigned(),
        samples: desc.SampleDesc.Count,
        quality: desc.SampleDesc.Quality,
        layout: desc.Layout.0.cast_unsigned(),
        flags,
    };
    if matches!(layout.layout, 257 | 258) {
        return Plane::compute_microtile(&layout).map_err(|status| HRESULT(status).into());
    }
    if matches!(layout.layout, 265 | 266 | 273 | 274) {
        // 64 KiB display swizzle. Layout 266 is the mip-chain form; 265 is one mip.
        return Plane::compute_sparse_64k(&layout).map_err(|status| HRESULT(status).into());
    }
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D
        && desc.Layout.0 == 0x100
        && desc.Height == 1
        && matches!(desc.Alignment, 0 | 256 | 4096 | 65536)
    {
        let linear = Desc { dimension: 3, alignment: 0, ..layout };
        return Plane::compute(&linear).map_err(|status| HRESULT(status).into());
    }
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
        && desc.Layout.0 == 0x100
        && desc.Alignment == 0
        && desc.Flags.0 & !0x300004 == 0
        && !matches!(desc.Format.0, 70..=84 | 94..=99)
        && desc.Width <= 2048
        && desc.Height <= 2048
    {
        // Same selection as XGCreateTextureComputer for a linear volume.
        let volume = Desc { dimension: 3, alignment: 0, flags: 0, ..layout };
        return Plane::compute_linear_volume(&volume).map_err(|status| HRESULT(status).into());
    }
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
        && desc.Layout.0 == 0x105
        && matches!(desc.Alignment, 0 | 4096)
        && desc.Width <= 2048
        && desc.Height <= 2048
    {
        // The XG volume tile calculator takes a 2D base plane and its physical depth.
        let volume = Desc { dimension: 3, alignment: 0, ..layout };
        return Plane::compute_4k_volume(&volume).map_err(|status| HRESULT(status).into());
    }
    Plane::compute(&layout).or_else(|_| Plane::compute_64k_color(&layout)).map_err(|status| HRESULT(status).into())
}
