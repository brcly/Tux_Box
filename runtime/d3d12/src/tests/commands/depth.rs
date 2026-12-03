use super::{legacy_range, selected_range};
use windows::Win32::Graphics::Direct3D12::{D3D12_BARRIER_SUBRESOURCE_RANGE, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES};

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn selected_range_handles_single_and_multi_slice_depth_pairs() {
    let all = D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() };
    assert_eq!(selected_range(6, 1, &all).unwrap(), (0..6, true, false));
    assert_eq!(selected_range(1, 2, &all).unwrap(), (0..1, true, true));

    let slice4 = D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: 4, ..Default::default() };
    assert_eq!(selected_range(6, 1, &slice4).unwrap(), (4..5, true, false));

    let stencil_slice = D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: 1, ..Default::default() };
    assert_eq!(selected_range(1, 2, &stencil_slice).unwrap(), (0..1, false, true));

    let explicit = D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: 0,
        NumMipLevels: 1,
        FirstArraySlice: 2,
        NumArraySlices: 3,
        FirstPlane: 0,
        NumPlanes: 1,
    };
    assert_eq!(selected_range(6, 1, &explicit).unwrap(), (2..5, true, false));

    let out_of_bounds = D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: 0,
        NumMipLevels: 1,
        FirstArraySlice: 4,
        NumArraySlices: 3,
        FirstPlane: 0,
        NumPlanes: 1,
    };
    assert!(selected_range(6, 1, &out_of_bounds).is_err());
    assert!(
        selected_range(6, 1, &D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: 6, ..Default::default() })
            .is_err()
    );

    assert_eq!(legacy_range(6, 1, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES), Some((0..6, true, false)));
    assert_eq!(legacy_range(6, 1, 4), Some((4..5, true, false)));
    assert_eq!(legacy_range(6, 1, 6), None);
    assert_eq!(legacy_range(1, 2, 1), Some((0..1, false, true)));
}
