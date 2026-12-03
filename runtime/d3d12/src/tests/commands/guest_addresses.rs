use super::*;

#[test]
fn indices_name_one_more_vertex_than_the_largest() {
    let short: Vec<u8> = [0u16, 3747, 1].iter().flat_map(|i| i.to_le_bytes()).collect();
    assert_eq!(vertices_named(&short, 2), Some(3748));
    let long: Vec<u8> = [70_000u32, 0, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
    assert_eq!(vertices_named(&long, 4), Some(70_001));
    assert_eq!(vertices_named(&[], 2), Some(0));
}

#[test]
fn a_count_that_does_not_fit_or_an_unknown_width_is_refused() {
    assert_eq!(vertices_named(&u32::MAX.to_le_bytes(), 4), None);
    assert_eq!(vertices_named(&[1, 2, 3], 1), None);
}
