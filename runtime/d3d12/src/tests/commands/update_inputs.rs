use super::*;

fn triangles(vertices: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { VertexCount: vertices, ..Default::default() },
        },
        ..Default::default()
    }
}

fn boxes(count: u64) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC { AABBCount: count, ..Default::default() },
        },
        ..Default::default()
    }
}

#[test]
fn a_geometry_counts_its_vertices_or_its_boxes() {
    assert_eq!(counts(&[triangles(2048), boxes(12), triangles(0)]), vec![2048, 12, 0]);
}

#[test]
fn an_update_given_its_build_counts_stays_an_update() {
    // Indices that name fewer vertices than the build had were raised to
    // the build's counts.
    assert!(keeps(Some(&[2048, 4096, 128]), &counts(&[triangles(2048), triangles(4096), triangles(128)])));
}

#[test]
fn an_update_whose_indices_need_more_vertices_is_built_in_full() {
    // Built with 2,048 vertices, the update's indices name 3,278.
    assert!(!keeps(Some(&[2048, 4096, 128]), &[3278, 4096, 128]));
}

#[test]
fn an_update_given_fewer_vertices_than_its_build_is_built_in_full() {
    // The build's counts could not be given (their vertices were not
    // importable), so the update has only what its indices name.
    assert!(!keeps(Some(&[2048, 4096, 128]), &[1900, 4096, 128]));
}

#[test]
fn an_update_of_unknown_or_different_geometry_is_built_in_full() {
    assert!(!keeps(None, &[2048]));
    assert!(!keeps(Some(&[2048, 4096]), &[2048]));
}

#[test]
fn a_build_is_found_under_its_address_and_a_copy_carries_its_counts() {
    record(0x1_7000_0100, vec![105, 412, 382]);
    assert_eq!(built(0x1_7000_0100), Some(vec![105, 412, 382]));
    copied(0x1_7000_0100, 0x1_7000_8100);
    assert_eq!(built(0x1_7000_8100), Some(vec![105, 412, 382]));
    // A copy of a structure whose counts are unknown makes them unknown.
    copied(0x1_7000_9100, 0x1_7000_8100);
    assert_eq!(built(0x1_7000_8100), None);
}

#[test]
fn a_deserialized_structure_has_unknown_counts() {
    record(0x1_7100_0100, vec![64]);
    forget(0x1_7100_0100);
    assert_eq!(built(0x1_7100_0100), None);
}
