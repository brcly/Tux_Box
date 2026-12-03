use super::*;

#[path = "console_walk.rs"]
mod walker;
use walker::*;

type Triangle = [[f32; 3]; 3];

/// A geometry whose every three positions are a triangle.
fn soup(triangles: &[Triangle]) -> Geometry {
    Geometry { positions: triangles.iter().flatten().copied().collect(), indices: None, transform: None }
}

fn words(bytes: &[u8], at: usize, count: usize) -> Vec<u32> {
    (0..count).map(|index| word(bytes, at + 4 * index)).collect()
}

/// What each leaf names: its geometry and flags word, and its primitive.
fn named(bytes: &[u8]) -> Vec<(u32, u32)> {
    let leaves_at = word(bytes, 52) as usize;
    (0..word(bytes, 12) as usize)
        .map(|slot| (word(bytes, leaves_at + UNIT * slot + 48), word(bytes, leaves_at + UNIT * slot + 52)))
        .collect()
}

const FLAT: Triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

#[test]
fn one_triangle_is_a_header_a_parent_table_a_leaf_and_a_root_box() {
    let triangle = [[1.0, 2.0, 3.0], [4.0, 2.0, 3.0], [1.0, 6.0, 5.0]];
    let bytes = build(&[(&soup(&[triangle]), 1)]).unwrap();
    assert_eq!(bytes.len(), 64 + 64 + 64 + 128);
    let header = words(&bytes, 0, 16);
    assert_eq!(header[..4], [0x8000_0006, 4, 0, 1]);
    assert_eq!(header[4..10], [1.0f32, 2.0, 3.0, 4.0, 6.0, 5.0].map(f32::to_bits));
    assert_eq!(header[10..], [192, 0, (192 / 8) | 5, 128, 64, 0x007f_7f7f]);

    let leaf = words(&bytes, 128, 16);
    assert_eq!(leaf[..9], [1.0f32, 2.0, 3.0, 4.0, 2.0, 3.0, 1.0, 6.0, 5.0].map(f32::to_bits));
    assert!(leaf[9..12].iter().all(|bits| f32::from_bits(*bits).is_nan()));
    assert_eq!(leaf[12..], [1, 0, NO_NODE, 9]);

    assert_eq!(words(&bytes, 192, 4), [128 / 8, NO_NODE, NO_NODE, NO_NODE]);
    assert_eq!(words(&bytes, 192 + 16, 6), header[4..10]);
    // An empty slot holds no point.
    assert_eq!(
        words(&bytes, 192 + 16 + 24, 6),
        [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN].map(f32::to_bits)
    );
    // The leaf's unit names the node; the node, being the root, names none.
    assert_eq!(words(&bytes, 64, 3), [(192 / 8) | 5, NO_NODE, NO_NODE]);
}

#[test]
fn a_leaf_names_its_geometry_its_flags_and_its_place_in_the_geometry() {
    let first = soup(&[FLAT, FLAT.map(|corner| corner.map(|value| value + 10.0))]);
    let second = Geometry {
        positions: vec![[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 1.0, 5.0], [1.0, 1.0, 5.0]],
        indices: Some(vec![0, 1, 2, 2, 1, 3]),
        transform: None,
    };
    // Only the two flags a walk reads are kept.
    let bytes = build(&[(&first, 0), (&second, 0xff)]).unwrap();
    assert_eq!(named(&bytes), [(0, 0), (0, 1), (0x103, 0), (0x103, 1)]);
}

#[test]
fn a_geometry_transform_moves_the_corners_a_leaf_keeps() {
    let mut moved = soup(&[FLAT]);
    moved.transform = Some([1.0, 0.0, 0.0, 7.0, 0.0, 1.0, 0.0, 8.0, 0.0, 0.0, 1.0, 9.0]);
    let bytes = build(&[(&moved, 1)]).unwrap();
    assert_eq!(words(&bytes, 128, 9), [7.0f32, 8.0, 9.0, 8.0, 8.0, 9.0, 7.0, 9.0, 9.0].map(f32::to_bits));
}

#[test]
fn a_triangle_no_ray_could_hit_gets_no_leaf() {
    let unreal = [[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let endless = [[f32::INFINITY, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    // Its second triangle names a vertex the geometry lacks.
    let lacking = Geometry { positions: FLAT.to_vec(), indices: Some(vec![0, 1, 2, 0, 1, 3]), transform: None };
    let bytes = build(&[(&soup(&[unreal, FLAT, endless]), 1), (&lacking, 1)]).unwrap();
    assert_eq!(named(&bytes), [(1, 1), (0x101, 0)]);

    let empty = build(&[(&soup(&[unreal]), 1)]).unwrap();
    assert_eq!(empty.len(), 64);
    assert_eq!([word(&empty, 0), word(&empty, 4), word(&empty, 12), word(&empty, 48)], [0x8000_0006, 0, 0, NO_NODE]);
    assert_eq!(build(&[]).unwrap(), empty);
}

#[test]
fn a_corner_out_of_reach_refuses_the_whole_structure() {
    // What a build gave in a run: bytes that are not positions, read as floats.
    let fine = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for wrong in [2.384_498_4e38, -6.074_149_6e29, -7.238_293e15, REACH * 1.01] {
        for (corner, axis) in [(0, 0), (1, 2), (2, 1)] {
            let mut far = fine;
            far[corner][axis] = wrong;
            assert!(build(&[(&soup(&[fine, far]), 1)]).is_err(), "{wrong} at corner {corner}, axis {axis}");
        }
    }
    // A geometry's transform is applied first: it can bring a corner out of reach.
    let mut moved = soup(&[fine]);
    moved.transform = Some([1.0, 0.0, 0.0, REACH, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    assert!(build(&[(&moved, 1)]).is_err());
    // The reach itself is still geometry.
    let edge = [[REACH, 0.0, 0.0], [REACH - 1.0, 0.0, 0.0], [REACH - 1.0, -REACH, 0.0]];
    assert_eq!(build(&[(&soup(&[fine, edge]), 1)]).map(|bytes| words(&bytes, 0, 4)[3]), Ok(2));
}

fn scattered(count: usize, random: &mut Random) -> Vec<Triangle> {
    (0..count)
        .map(|_| {
            let corner = random.point(20.0);
            [
                corner,
                core::array::from_fn(|axis| corner[axis] + random.between(-2.0, 2.0)),
                core::array::from_fn(|axis| corner[axis] + random.between(-2.0, 2.0)),
            ]
        })
        .collect()
}

#[test]
fn a_walk_of_the_structure_finds_what_every_triangle_gives() {
    // Miri runs these loops hundreds of times slower: it gets the small
    // structures and fewer rays.
    let sizes: &[(usize, u64)] = if cfg!(miri) {
        &[(1, 3), (2, 4), (4, 5), (5, 6), (17, 7)]
    } else {
        &[(1, 3), (2, 4), (4, 5), (5, 6), (100, 7), (3000, 8)]
    };
    let rays: usize = if cfg!(miri) { 40 } else { 1000 };
    for &(count, seed) in sizes {
        let mut random = Random(seed);
        let triangles = scattered(count, &mut random);
        let bytes = build(&[(&soup(&triangles), 1)]).unwrap();
        let root = word(&bytes, 48);
        assert!(root as i32 > 0);
        let mut hits = 0;
        for ray in 0..rays {
            let origin = random.point(30.0);
            // Half of the rays aim inside a triangle, so that hits are common.
            let direction: [f32; 3] = if ray % 2 == 0 {
                let triangle = &triangles[ray / 2 % count];
                let (u, v) = (random.between(0.1, 0.4), random.between(0.1, 0.4));
                core::array::from_fn(|axis| {
                    triangle[0][axis]
                        + u * (triangle[1][axis] - triangle[0][axis])
                        + v * (triangle[2][axis] - triangle[0][axis])
                        - origin[axis]
                })
            } else {
                random.point(1.0)
            };
            let (origin, direction) = (origin.map(f64::from), direction.map(f64::from));
            let mut expected = None::<(f64, u32)>;
            for (primitive, triangle) in triangles.iter().enumerate() {
                let corners = triangle.map(|corner| corner.map(f64::from));
                if let Some((distance, _)) = meets(&corners, origin, direction)
                    && expected.is_none_or(|(nearest, _)| distance < nearest)
                {
                    expected = Some((distance, primitive as u32));
                }
            }
            // The same corners through the same arithmetic: the same answer.
            let found = walk_structure(&bytes, 0, root, origin, direction, f64::MAX).map(
                |(distance, geometry, primitive, _)| {
                    assert_eq!(geometry, 0);
                    (distance, primitive)
                },
            );
            assert_eq!(found, expected, "ray {ray} of {count} triangles");
            hits += usize::from(found.is_some());
        }
        assert!(hits >= rays * 9 / 20, "{count} triangles: {hits} hits");
    }
}

#[test]
fn every_leaf_is_under_the_root_once_and_every_parent_is_named() {
    for count in [1usize, 2, 4, 5, 6, 16, 17, 64, 65, if cfg!(miri) { 66 } else { 1000 }] {
        let bytes = build(&[(&soup(&scattered(count, &mut Random(77))), 1)]).unwrap();
        let (leaves_at, parents_at, nodes_at, root) =
            (word(&bytes, 52) as usize, word(&bytes, 56) as usize, word(&bytes, 40) as usize, word(&bytes, 48));
        let parent = |pointer: u32| word(&bytes, parents_at + 4 * ((target(pointer) - leaves_at) / UNIT));
        assert_eq!(parent(root), NO_NODE);
        assert_eq!(target(root), nodes_at);
        let mut seen = vec![0u32; count];
        let mut nodes = 0;
        let mut stack = vec![root];
        while let Some(pointer) = stack.pop() {
            assert_eq!(pointer & 7, BOX32);
            nodes += 1;
            for child in words(&bytes, target(pointer), 4) {
                if child == NO_NODE {
                    continue;
                }
                assert_eq!(parent(child), pointer, "{count} triangles");
                match child & 7 {
                    BOX32 => stack.push(child),
                    TRIANGLE => seen[(target(child) - leaves_at) / UNIT] += 1,
                    kind => panic!("a child of kind {kind}"),
                }
            }
        }
        assert!(seen.iter().all(|times| *times == 1), "{count} triangles: {seen:?}");
        assert_eq!(bytes.len(), nodes_at + nodes * WIDE);
        assert_eq!(nodes_at, leaves_at + count * UNIT);
        assert_eq!(word(&bytes, 4) as usize, bytes.len() / UNIT - 1);
        assert!(leaves_at - parents_at >= 4 * (count + 2 * nodes));
    }
}
