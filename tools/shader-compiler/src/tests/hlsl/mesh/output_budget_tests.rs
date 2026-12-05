use super::mesh_vertex_budget;
use crate::{
    hlsl::{
        group_loops::tests::{LOOP_67, mesh},
        translate,
    },
    meta::SigElement,
};

#[test]
fn budget_matches_the_measured_dxc_limit() {
    // Twenty four-component elements passed DXC at 96 vertices and failed at 97.
    assert_eq!(mesh_vertex_budget(80, 0, 128), 96);
    assert_eq!(mesh_vertex_budget(80, 0, 256), 96);
    assert_eq!(mesh_vertex_budget(104, 0, 128), 64);
}

#[test]
fn budget_counts_components_and_not_elements() {
    // A position and eighteen three-component elements: 19 elements, 58 components.
    assert_eq!(mesh_vertex_budget(58, 0, 128), 128);
    // The largest vertex that keeps 128 vertices, with and without a cull flag.
    assert_eq!(mesh_vertex_budget(64, 0, 128), 128);
    assert_eq!(mesh_vertex_budget(63, 1, 128), 128);
    assert_eq!(mesh_vertex_budget(64, 1, 128), 96);
    assert_eq!(mesh_vertex_budget(65, 0, 128), 96);
}

#[test]
fn small_vertices_keep_the_launch_count() {
    assert_eq!(mesh_vertex_budget(32, 0, 128), 128);
    assert_eq!(mesh_vertex_budget(32, 0, 256), 256);
    assert_eq!(mesh_vertex_budget(33, 0, 256), 224);
}

#[test]
fn primitive_attributes_reduce_the_vertex_budget() {
    assert_eq!(mesh_vertex_budget(32, 8, 256), 224);
}

#[test]
fn nothing_fits_when_primitives_use_the_budget() {
    assert_eq!(mesh_vertex_budget(32, 60, 128), 0);
    assert_eq!(mesh_vertex_budget(32, 64, 128), 0);
    assert_eq!(mesh_vertex_budget(32, 65, 128), 0);
}

/// A meshlet of 128 vertices is drawn whole: eighteen narrow elements beside the
/// position are 58 components, which DXC accepts for 128 vertices.
#[test]
fn a_wide_vertex_of_narrow_elements_keeps_every_launch_vertex() {
    let mut ex = mesh(&LOOP_67);
    ex.output_sig.extend((0..18).map(|n| SigElement {
        interpolation: None,
        name: "TEXCOORD".into(),
        index: n,
        sysval: 0,
        comp_type: 3,
        register: n + 1,
        mask: 7,
        rw_mask: 0,
    }));
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("out vertices Vertex vertices[128]"), "{hlsl}");
    assert!(hlsl.contains("if (any(sizes == 0) || any(sizes > uint2(128,128))) sizes = 0;"), "{hlsl}");
    assert!(!hlsl.contains("it is dropped"), "{hlsl}");
    // Seventy-six components do not fit; the guard matches the declared array.
    ex.output_sig.iter_mut().for_each(|e| e.mask = 15);
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("out vertices Vertex vertices[96]"), "{hlsl}");
    assert!(hlsl.contains("any(sizes > uint2(96,128))"), "{hlsl}");
    assert!(hlsl.contains("// Over 96 vertices, a group's output is over 32 KiB: it is dropped."), "{hlsl}");
}
