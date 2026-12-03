use super::*;

#[test]
fn every_ignored_mask_is_logged_with_its_count() {
    let mut masks = std::collections::BTreeMap::new();
    let a = 0xffff_ffff_0000_ffff;
    let b = 0x0000_ffff_ffff_ffff;
    assert!(ignored_mask(&mut masks, a).is_some_and(|line| line.contains("0xffffffff0000ffff ignored (1 times)")));
    // A second mask is logged too, not only the first the process saw.
    assert!(ignored_mask(&mut masks, b).is_some_and(|line| line.contains("0x0000ffffffffffff ignored (1 times)")));
    assert!(ignored_mask(&mut masks, a).is_some_and(|line| line.contains("(2 times)")));
    assert_eq!(ignored_mask(&mut masks, a), None);
    assert!(ignored_mask(&mut masks, a).is_some_and(|line| line.contains("(4 times)")));
}

#[test]
fn masks_past_the_counted_ones_share_a_count() {
    let mut masks = std::collections::BTreeMap::new();
    for mask in 0..COUNTED_MASKS as u64 {
        ignored_mask(&mut masks, mask);
    }
    assert!(ignored_mask(&mut masks, 1 << 40).is_some_and(|line| line.contains("1 other quad masks")));
    assert!(ignored_mask(&mut masks, 1 << 41).is_some_and(|line| line.contains("2 other quad masks")));
    assert_eq!(masks.len(), COUNTED_MASKS + 1);
}

#[test]
fn only_a_single_assembled_primitive_orders_all_its_inputs_before_color() {
    use windows::Win32::Graphics::Direct3D::*;
    assert!(single_primitive(Some(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST), 3, 1));
    assert!(single_primitive(Some(D3D_PRIMITIVE_TOPOLOGY_POINTLIST), 1, 1));
    assert!(single_primitive(Some(D3D_PRIMITIVE_TOPOLOGY_LINESTRIP), 2, 1));
    assert!(!single_primitive(Some(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP), 4, 1));
    assert!(!single_primitive(Some(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST), 3, 2));
    assert!(!single_primitive(Some(D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST), 3, 1));
    assert!(!single_primitive(None, 1, 1));
}
