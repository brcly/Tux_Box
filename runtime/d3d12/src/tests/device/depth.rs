use super::{host_initial_layout, host_initial_state, host_uav_desc, pair_primary};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

fn depth_desc(format: DXGI_FORMAT, width: u64, height: u32, slices: u16, flags: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width,
        Height: height,
        DepthOrArraySize: slices,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAGS(flags as i32),
        ..Default::default()
    }
}

#[test]
fn pair_primary_accepts_r16_r32_r32g8x24_and_d16s8_arrays() {
    let r16_array = depth_desc(DXGI_FORMAT_R16_TYPELESS, 768, 768, 6, 0x8030_0006);
    let host = pair_primary(&r16_array).expect("R16_TYPELESS 768x768x6 should pair");
    assert_eq!(host.Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    assert_eq!(host.DepthOrArraySize, 6);

    let r32_single = depth_desc(DXGI_FORMAT_R32_TYPELESS, 512, 512, 1, 0x0000_000e);
    let host = pair_primary(&r32_single).expect("R32_TYPELESS with DENY_SHADER_RESOURCE should pair");
    assert_eq!(host.Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);

    let r32g8x24 = depth_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 1920, 1080, 1, 0x0100_0006);
    let host = pair_primary(&r32g8x24).expect("R32G8X24_TYPELESS should pair");
    assert_eq!(host.Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);

    let d16s8 = depth_desc(DXGI_FORMAT(118), 256, 256, 1, 0x0000_0006);
    let host = pair_primary(&d16s8).expect("D16_UNORM_S8_UINT should pair via R32G8X24_TYPELESS");
    assert_eq!(host.Format, DXGI_FORMAT_R32G8X24_TYPELESS);

    let mut with_mips = r16_array;
    with_mips.MipLevels = 2;
    assert!(pair_primary(&with_mips).is_none());

    let mut with_msaa = r16_array;
    with_msaa.SampleDesc.Count = 4;
    assert!(pair_primary(&with_msaa).is_none());

    let r24g8 = depth_desc(DXGI_FORMAT_R24G8_TYPELESS, 256, 256, 1, 0x0000_0006);
    assert!(pair_primary(&r24g8).is_none());
}

#[test]
fn host_uav_desc_validates_formats_dimensions_and_array_bounds() {
    let array_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16_UNORM,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: 6, PlaneSlice: 0 },
        },
    };
    let host = host_uav_desc(DXGI_FORMAT_R16_TYPELESS, 6, &array_view, false)
        .expect("R16_UNORM Texture2DArray UAV on 768x768x6 should be backed");
    assert_eq!(host.Format, DXGI_FORMAT_R16_UNORM);

    let mut out_of_bounds = array_view;
    out_of_bounds.Anonymous.Texture2DArray.ArraySize = 7;
    assert!(host_uav_desc(DXGI_FORMAT_R16_TYPELESS, 6, &out_of_bounds, false).is_none());

    let mut all_remaining = array_view;
    all_remaining.Anonymous.Texture2DArray.FirstArraySlice = 2;
    all_remaining.Anonymous.Texture2DArray.ArraySize = u32::MAX;
    assert!(host_uav_desc(DXGI_FORMAT_R16_TYPELESS, 6, &all_remaining, false).is_some());

    let mut wrong_plane = array_view;
    wrong_plane.Anonymous.Texture2DArray.PlaneSlice = 1;
    assert!(host_uav_desc(DXGI_FORMAT_R16_TYPELESS, 6, &wrong_plane, false).is_none());
    assert!(host_uav_desc(DXGI_FORMAT_R16_TYPELESS, 6, &array_view, true).is_none());
    assert!(host_uav_desc(DXGI_FORMAT_R32_TYPELESS, 6, &array_view, false).is_none());

    let tex2d_r32 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let host_r32 = host_uav_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 1, &tex2d_r32, false)
        .expect("R32G8X24_TYPELESS accepts R32_FLOAT_X8X24_TYPELESS");
    assert_eq!(host_r32.Format, DXGI_FORMAT_R32_FLOAT);
    assert!(host_uav_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 2, &tex2d_r32, false).is_none());

    let tex2d_d16s8 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16_UNORM,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let host_d16s8 = host_uav_desc(DXGI_FORMAT(118), 1, &tex2d_d16s8, false)
        .expect("D16_UNORM_S8_UINT accepts R16_UNORM depth plane UAV");
    assert_eq!(host_d16s8.Format, DXGI_FORMAT_R32_FLOAT);
}

#[test]
fn initial_uav_maps_to_copy_source_only_for_single_plane_pairs() {
    let r16 = depth_desc(DXGI_FORMAT_R16_TYPELESS, 768, 768, 6, 0x8030_0006);
    assert_eq!(host_initial_state(&r16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), Some(D3D12_RESOURCE_STATE_COPY_SOURCE));

    let r32g8x24 = depth_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 512, 512, 1, 0x0100_0006);
    assert_eq!(host_initial_state(&r32g8x24, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), None);
    assert_eq!(host_initial_state(&r32g8x24, D3D12_RESOURCE_STATE_DEPTH_WRITE), Some(D3D12_RESOURCE_STATE_DEPTH_WRITE));
}

#[test]
fn a_placed_single_plane_pair_starts_its_depth_surface_in_copy_source() {
    // ProjectScarlett places this cube depth array in UNORDERED_ACCESS
    // (slot 133); refusing it made the title assert and stop.
    let r16 = depth_desc(DXGI_FORMAT_R16_TYPELESS, 768, 768, 6, 0x8030_0006);
    assert_eq!(
        host_initial_layout(&r16, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS),
        Some(D3D12_BARRIER_LAYOUT_COPY_SOURCE)
    );
    assert_eq!(
        host_initial_layout(&r16, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE),
        Some(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE)
    );

    let r32g8x24 = depth_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 512, 512, 1, 0x0100_0006);
    assert_eq!(host_initial_layout(&r32g8x24, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS), None);
}
