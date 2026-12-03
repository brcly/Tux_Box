use super::*;

fn scene(space: u32, register: u32) -> Binding {
    Binding { class: 4, space, lower: register, upper: register, kind: 16 }
}

fn raw(space: u32, register: u32) -> Binding {
    Binding { class: 4, space, lower: register, upper: register, kind: 11 }
}

fn texture(space: u32, register: u32) -> Binding {
    Binding { class: 3, space, lower: register, upper: register, kind: 2 }
}

#[test]
fn space_one_layout_keeps_its_single_scene_and_geometry() {
    let guest = [texture(0, 0), scene(0, 5)];
    let layout = inline_layout(&guest, &[scene(1, 0), texture(0, 0)]).unwrap();
    assert_eq!(layout.space, 1);
    assert_eq!(layout.scenes, [(0, (0, 5))]);
    assert_eq!(layout.private_registers(), [0]);
    let geometry = inline_layout(&guest, &[scene(1, 0), raw(1, 1), raw(1, 2)]).unwrap();
    assert!(geometry.triangle_geometry);
    assert_eq!(geometry.private_registers(), [0, 1, 2]);
    // Half the geometry tables, or a title binding in space 1, is not this ABI.
    assert_eq!(inline_layout(&guest, &[scene(1, 0), raw(1, 1)]), None);
    assert_eq!(inline_layout(&[scene(0, 5), texture(1, 3)], &[scene(1, 0)]), None);
    assert_eq!(inline_layout(&[scene(0, 5), scene(0, 6)], &[scene(1, 0)]), None);
}

#[test]
fn private_space_maps_each_register_to_the_titles_ordered_scenes() {
    // A title using space 1 for everything, with near and far scenes.
    let guest = [texture(1, 373), scene(1, 356), scene(1, 355), raw(1, 10)];
    let both = inline_layout(&guest, &[scene(SCENE_SPACE, 1), scene(SCENE_SPACE, 0), texture(1, 373)]).unwrap();
    assert_eq!(both.space, SCENE_SPACE);
    assert_eq!(both.scenes, [(0, (1, 355)), (1, (1, 356))]);
    assert_eq!(both.private_registers(), [0, 1]);
    // DXC drops an unread scene, so a translation may declare only the far one.
    let far = inline_layout(&guest, &[scene(SCENE_SPACE, 1)]).unwrap();
    assert_eq!(far.scenes, [(1, (1, 356))]);
    assert_eq!(far.private_registers(), [1]);
}

#[test]
fn private_space_refuses_what_it_cannot_map() {
    let guest = [scene(1, 355)];
    // No title scene for register 1, a non-scene private SRV, an array, or a
    // title that already uses the private space.
    assert_eq!(inline_layout(&guest, &[scene(SCENE_SPACE, 1)]), None);
    assert_eq!(inline_layout(&guest, &[raw(SCENE_SPACE, 0)]), None);
    let array = Binding { upper: 1, ..scene(SCENE_SPACE, 0) };
    assert_eq!(inline_layout(&guest, &[array]), None);
    assert_eq!(inline_layout(&[scene(1, 355), texture(SCENE_SPACE, 0)], &[scene(SCENE_SPACE, 0)]), None);
    let title_array = Binding { upper: 356, ..scene(1, 355) };
    assert_eq!(inline_layout(&[title_array], &[scene(SCENE_SPACE, 0)]), None);
}

fn cbuffer(space: u32, register: u32) -> Binding {
    Binding { class: 2, space, lower: register, upper: register, kind: 13 }
}

#[test]
fn console_walks_bind_their_nodes_and_scene_offsets_in_their_own_space() {
    let guest = [texture(0, 3), scene(1, 4)];
    // A program without the console BVH declares nothing in its space.
    assert_eq!(bvh_bindings(&guest, &[texture(0, 3)]), Some(BvhPlan::None));
    // A walk declares raw t0 for the nodes and b0 for the scene offsets.
    let walk = [texture(0, 3), raw(BVH_SPACE, 0), cbuffer(BVH_SPACE, 0)];
    assert_eq!(bvh_bindings(&guest, &walk), Some(BvhPlan::NodesAndOffsets));
    // DXC drops b0 when the walk reaches its nodes without reading the
    // offsets, leaving only the nodes bound.
    let nodes = [texture(0, 3), raw(BVH_SPACE, 0)];
    assert_eq!(bvh_bindings(&guest, &nodes), Some(BvhPlan::Nodes));
    // Neither needs a host scene, so the scene layout is empty either way.
    assert_eq!(inline_layout(&guest, &walk), None);
    assert_eq!(inline_layout(&guest, &nodes), None);
    // Anything else in that space, including offsets without the nodes, or a
    // title using it, is not this ABI.
    assert_eq!(bvh_bindings(&guest, &[cbuffer(BVH_SPACE, 0)]), None);
    assert_eq!(bvh_bindings(&guest, &[raw(BVH_SPACE, 0), cbuffer(BVH_SPACE, 0), raw(BVH_SPACE, 1)]), None);
    assert_eq!(bvh_bindings(&guest, &[scene(BVH_SPACE, 0), cbuffer(BVH_SPACE, 0)]), None);
    assert_eq!(bvh_bindings(&[texture(BVH_SPACE, 0)], &walk), None);
}

/// A version 1.0 root signature of these parameters.
fn root(parameters: &[tuxbox_dxbc::rootsig::RootParamKind]) -> Vec<u8> {
    use tuxbox_dxbc::rootsig::RootParamKind;
    let mut headers = Vec::new();
    let mut bodies = Vec::new();
    let bodies_at = 24 + 12 * parameters.len();
    for parameter in parameters {
        let at = (bodies_at + bodies.len()) as u32;
        let (tag, body): (u32, Vec<u32>) = match parameter {
            RootParamKind::Table(ranges) => {
                let mut body = vec![ranges.len() as u32, at + 8];
                for range in ranges {
                    body.extend([range.range_type, range.num, range.base_register, range.space, range.offset_in_table]);
                }
                (0, body)
            }
            RootParamKind::Constants { register, space, num32 } => (1, vec![*register, *space, *num32]),
            RootParamKind::Descriptor { kind, register, space } => (*kind, vec![*register, *space]),
        };
        headers.extend([tag, 0, at]);
        bodies.extend(body.iter().flat_map(|word| word.to_le_bytes()));
    }
    let mut bytes: Vec<u8> = [1u32, parameters.len() as u32, 24, 0, 0, 0]
        .iter()
        .chain(&headers)
        .flat_map(|word| word.to_le_bytes())
        .collect();
    bytes.extend(bodies);
    bytes
}

#[test]
fn the_title_root_says_where_each_scene_of_a_console_walk_is_bound() {
    use tuxbox_dxbc::rootsig::{RootParamKind, RootRange};
    let range = |range_type, base_register, num, space, offset_in_table| RootRange {
        range_type,
        num,
        base_register,
        space,
        offset_in_table,
    };
    let title = root(&[
        RootParamKind::Constants { register: 0, space: 0, num32: 4 },
        // Two constant buffers, then views t350 to t359 of space 1 appended after them.
        RootParamKind::Table(vec![range(2, 0, 2, 0, 0), range(0, 350, 10, 1, u32::MAX)]),
        RootParamKind::Descriptor { kind: 3, register: 7, space: 2 },
        // A buffer written through the same register is not a view to read.
        RootParamKind::Descriptor { kind: 4, register: 9, space: 2 },
    ]);
    // A walk numbers the title's raw single-register views by (space,
    // register), whatever else the program reads.
    let guest = [scene(2, 7), texture(0, 3), scene(1, 353), scene(1, 400), raw(2, 9), cbuffer(0, 0)];
    // A program with no record of its own bindings is looked up in the root.
    let sources = console_sources(&[], &title, &guest);
    assert_eq!(sources.len(), 4);
    assert!(matches!(sources[0], Some(SceneSource::Table { slot: 1, offset: 5 })), "{sources:?}");
    // Not in the root at all.
    assert!(sources[1].is_none(), "{sources:?}");
    assert!(matches!(sources[2], Some(SceneSource::RootSrv(2))), "{sources:?}");
    assert!(sources[3].is_none(), "{sources:?}");

    // At most as many as a walk has offsets for, and none from a root that cannot be read.
    let many: Vec<Binding> = (0..12).map(|register| scene(1, 350 + register)).collect();
    assert_eq!(console_sources(&[], &title, &many).len(), 8);
    assert!(console_sources(&[], &[1, 2, 3], &guest).iter().all(Option::is_none));
}
