use super::*;

#[test]
fn only_a_static_uav_range_maps_a_table_offset_to_a_shader_binding() {
    // Two ranges in a 1.1 table. The UAV range follows two SRVs at offset 4.
    let mut words = vec![2, 1, 24, 0, 0, 0, 0, 0, 36, 2, 44, 0, 2, 0, 0, 0, 4, 1, 4, 7, 3, 0, u32::MAX];
    let bytes = |w: &[u32]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    assert_eq!(static_descriptor(&bytes(&words), 0, 8, 1), Some((9, 3)));
    assert_eq!(static_descriptor(&bytes(&words), 0, 5, 1), None);
    assert_eq!(static_descriptor(&bytes(&words), 0, 5, 0), Some((1, 0)));
    words[15] = 1;
    assert_eq!(static_descriptor(&bytes(&words), 0, 5, 0), None);
    words[21] = 1;
    assert_eq!(static_descriptor(&bytes(&words), 0, 8, 1), None);
    words[21] = 0;
    words[22] = 4;
    assert_eq!(static_descriptor(&bytes(&words), 0, 5, 1), None);
}

#[test]
fn request_preserves_the_program_and_keys_each_numeric_class() {
    let original = crate::container::tests::container_with(&[(b"RTS0", b"root"), (b"DXIL", b"odd size!")]);
    let binding = Binding { table: 0, offset: 3, register: 7, space: 2 };
    assert_eq!(requested(&original), Ok(None));
    let mut variants = std::collections::BTreeSet::new();
    for component in [Component::Uint, Component::Sint, Component::Float] {
        let bytes = request(&original, binding, component).unwrap();
        assert_eq!(requested(&bytes), Ok(Some((7, 2, component))));
        let c = Dxbc::parse(&bytes).unwrap();
        for (tag, expected) in [(b"RTS0", b"root".as_slice()), (b"DXIL", b"odd size!")] {
            let part = c.chunk(tag).unwrap();
            assert_eq!(&bytes[part.offset..part.offset + part.size], expected);
        }
        assert_eq!(request(&bytes, binding, component), None);
        assert!(variants.insert(bytes));
    }
}

#[test]
fn invalid_or_duplicate_view_parts_are_refused() {
    use crate::container::tests::container_with;
    for bytes in [
        container_with(&[(TAG, &[0; 4])]),
        container_with(&[(TAG, &[0; 12])]),
        container_with(&[(TAG, &[0; 12]), (TAG, &[0; 12])]),
    ] {
        assert!(requested(&bytes).is_err());
    }
}
