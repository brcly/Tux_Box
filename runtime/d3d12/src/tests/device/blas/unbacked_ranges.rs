use super::subtract;

#[test]
fn neighbouring_pools_merge() {
    assert_eq!(subtract(vec![(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x3000)], &[]), vec![(0x1000, 0x4000)]);
}

#[test]
fn a_registered_structure_inside_a_pool_is_left_out() {
    assert_eq!(
        subtract(vec![(0x1000, 0x5000)], &[(0x2000, 0x3000), (0x4800, 0x6000)]),
        vec![(0x1000, 0x2000), (0x3000, 0x4800)]
    );
}

#[test]
fn a_pool_a_registered_structure_covers_is_left_out() {
    assert!(subtract(vec![(0x2000, 0x3000)], &[(0x1000, 0x4000)]).is_empty());
}
