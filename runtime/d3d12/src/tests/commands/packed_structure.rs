use super::*;

/// A leaf as it is packed.
#[derive(Clone, Copy)]
struct Entry {
    geometry: u32,
    flags: u8,
    first: u32,
    second: u32,
    order: u8,
}

/// The order byte of a triangle whose corners keep their places.
const KEPT: u8 = 0b1001;

fn lone(primitive: u32) -> Entry {
    Entry { geometry: 0, flags: 1, first: primitive, second: NO_PRIMITIVE, order: KEPT }
}

/// A box node as it is packed: its children, then each stored bound as its
/// mask bit and the bits of its value, lowest bit first.
#[derive(Clone, Default)]
struct Node {
    children: Vec<u32>,
    stored: Vec<(u32, u32)>,
}

fn node(children: &[u32]) -> Node {
    Node { children: children.to_vec(), stored: Vec::new() }
}

/// Where a structure keeps its parts, by the rules the title's structures
/// follow: the parent table's start and extent, 128-byte alignment of the
/// leaves and of the box nodes, and the level table in the last units.
struct Shape {
    leaves_at: usize,
    boxes_at: usize,
    parents_at: u32,
    /// Per level: where its 128-byte nodes start, where its 64-byte nodes
    /// start, and where it ends.
    levels: Vec<[usize; 3]>,
    bytes: usize,
}

fn arrange(leaves: usize, levels: &[(usize, usize)]) -> Shape {
    let span = (leaves * UNIT).next_multiple_of(128);
    let units: usize = levels.iter().map(|(wide, narrow)| 2 * wide + narrow).sum();
    let parents_at = 0x40 - ((span / 16) & !127) as i64;
    let leaves_at = ((parents_at + (span / 16) as i64) as usize + 4 * units).next_multiple_of(128);
    let boxes_at = leaves_at + span;
    let mut at = boxes_at;
    let levels: Vec<[usize; 3]> = levels
        .iter()
        .map(|&(wide, narrow)| {
            let start = at;
            at += WIDE * wide + UNIT * narrow;
            [start, start + WIDE * wide, at]
        })
        .collect();
    let table = if levels.is_empty() { 0 } else { (4 + 8 * levels.len()).next_multiple_of(UNIT) };
    Shape { leaves_at, boxes_at, parents_at: parents_at as u32, levels, bytes: at + table }
}

impl Shape {
    fn leaf_at(&self, index: usize) -> usize {
        self.leaves_at + UNIT * index
    }

    fn leaf(&self, index: usize) -> u32 {
        pointer(self.leaves_at + UNIT * index, TRIANGLE)
    }

    fn wide(&self, level: usize, index: usize) -> u32 {
        pointer(self.levels[level][0] + WIDE * index, BOX32)
    }

    fn narrow(&self, level: usize, index: usize) -> u32 {
        pointer(self.levels[level][1] + UNIT * index, BOX16)
    }
}

fn set(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn pack(
    shape: &Shape,
    entries: &[Entry],
    levels: &[(Vec<Node>, Vec<Node>)],
    root: u32,
    frame: u32,
    bounds: [f32; 6],
) -> Vec<u8> {
    let mut bytes = vec![0u8; shape.bytes];
    set(&mut bytes, 0, 0x8102_0006);
    set(&mut bytes, 4, (shape.bytes / UNIT - 1) as u32);
    set(&mut bytes, 8, 0x1234_5678);
    set(&mut bytes, 12, entries.len() as u32);
    for (index, bound) in bounds.iter().enumerate() {
        set(&mut bytes, 16 + 4 * index, bound.to_bits());
    }
    set(&mut bytes, 40, shape.boxes_at as u32);
    set(&mut bytes, 48, root);
    set(&mut bytes, 52, shape.leaves_at as u32);
    set(&mut bytes, 56, shape.parents_at);
    set(&mut bytes, 60, frame);
    // The sizes of a run are written out here, not taken from the code they check.
    for (run, entries) in entries.chunks(2048).enumerate() {
        let (base, count) = (shape.leaves_at + run * 2048 * 64, entries.len());
        for (index, entry) in entries.iter().enumerate() {
            bytes[base + 3 * index..][..3].copy_from_slice(&entry.geometry.to_le_bytes()[..3]);
            bytes[base + 3 * count + index] = entry.flags;
            bytes[base + 4 * count + 3 * index..][..3].copy_from_slice(&entry.first.to_le_bytes()[..3]);
            bytes[base + 7 * count + 3 * index..][..3].copy_from_slice(&entry.second.to_le_bytes()[..3]);
            bytes[base + 10 * count + index] = entry.order;
        }
    }
    for (level, (wide, narrow)) in levels.iter().enumerate() {
        for (start, nodes, size, width) in
            [(shape.levels[level][0], wide, WIDE, 4), (shape.levels[level][1], narrow, UNIT, 2)]
        {
            for (run, nodes) in nodes.chunks(64).enumerate() {
                let mut at = start + run * 64 * size;
                for node in nodes {
                    let mask = node.stored.iter().fold(0, |mask, (bit, _)| mask | 1 << bit);
                    set(&mut bytes, at, (node.children.len() as u32) << 24 | mask);
                    at += 4;
                }
                for child in nodes.iter().flat_map(|node| &node.children) {
                    set(&mut bytes, at, *child);
                    at += 4;
                }
                for (_, value) in nodes.iter().flat_map(|node| &node.stored) {
                    bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
                    at += width;
                }
            }
        }
    }
    if !levels.is_empty() {
        let table = shape.bytes - 4 - 8 * levels.len();
        for (level, ends) in shape.levels.iter().enumerate() {
            set(&mut bytes, table + 8 * level, (ends[1] - shape.boxes_at) as u32);
            set(&mut bytes, table + 8 * level + 4, (ends[2] - shape.boxes_at) as u32);
        }
        set(&mut bytes, shape.bytes - 4, levels.len() as u32);
    }
    bytes
}

fn at(bytes: &[u8], offset: usize) -> u32 {
    word(bytes, offset).unwrap()
}

fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(at(bytes, offset))
}

fn corner(bytes: &[u8], leaf: usize, slot: usize) -> [f32; 3] {
    core::array::from_fn(|axis| float(bytes, leaf + 12 * slot + 4 * axis))
}

/// A slot of a 64-byte box node: min x, y, z, then max.
fn halves(bytes: &[u8], node: usize, slot: usize) -> [u16; 6] {
    core::array::from_fn(|index| {
        let at = node + 16 + 12 * slot + 2 * index;
        u16::from_le_bytes([bytes[at], bytes[at + 1]])
    })
}

#[test]
fn a_geometry_transform_is_joined_to_the_frame_before_a_position_goes_through() {
    let shape = arrange(1, &[]);
    let through = |frame: u32, bounds: [f32; 6], transform: Transform, triangle: Triangle| {
        let out =
            unpack(&pack(&shape, &[lone(0)], &[], shape.leaf(0), frame, bounds), &|_, _| Some(triangle), &|geometry| {
                (geometry == 0).then_some(transform)
            })
            .unwrap();
        [corner(&out, 0x80, 0), corner(&out, 0x80, 1), corner(&out, 0x80, 2)]
    };
    let triangle = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-1.0, 0.5, 4.0]];
    // x and y exchanged and doubled, z moved by ten.
    let turned = [0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10.0];
    assert_eq!(
        through(0x007f_7f7f, [0.0; 6], turned, triangle),
        [[4.0, 2.0, 13.0], [0.0, 0.0, 10.0], [1.0, -2.0, 14.0]]
    );
    // Then scales of 2, 4 and a half, about the middle of bounds that do not
    // straddle zero on z: 12.
    let bounds = [-2.0, -2.0, 10.0, 4.0, 2.0, 14.0];
    assert_eq!(through(0xc07e_8180, bounds, turned, triangle), [[8.0, 8.0, 0.5], [0.0, 0.0, -1.0], [2.0, -8.0, 1.0]]);

    // The two are joined first: the move of the transform and the move of the
    // frame are added before a position is. Here they all but cancel, and a
    // position of 1 keeps what one after the other would round away.
    let small = f32::EPSILON / 2.0;
    let moved = [1.0, 0.0, 0.0, small, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let about_one = [1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    let placed = through(0x407f_7f7f, about_one, moved, [[1.0, 0.0, 0.0]; 3]);
    assert_eq!(placed[0], [small, 0.0, 0.0]);
    assert_ne!((1.0 + small) - 1.0, small);

    // Each row adds its first two products, then the third and its last
    // column, then the two sums: a small third product meets the last column
    // before the large first one, which would otherwise round it away.
    let large = 16_777_216.0;
    let paired = [1.0, 0.0, 0.0, 0.0, large, 0.0, 1.0, -large, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(through(0x007f_7f7f, [0.0; 6], paired, [[1.0, 1.0, 1.0]; 3])[0], [1.0, 1.0, 1.0]);
    assert_ne!((large + 1.0) - large, 1.0);
}

/// A slot of a 128-byte box node.
fn floats(bytes: &[u8], node: usize, slot: usize) -> [f32; 6] {
    core::array::from_fn(|index| float(bytes, node + 16 + 24 * slot + 4 * index))
}

/// The expansion of a structure whose geometries name no transform.
fn expand(packed: &[u8], triangle: &dyn Fn(u32, u32) -> Option<Triangle>) -> Result<Vec<u8>, &'static str> {
    unpack(packed, triangle, &|_| None)
}

/// Primitive `p` of the only geometry: a triangle between x = p and p + 1.
fn strip(geometry: u32, primitive: u32) -> Option<Triangle> {
    let x = primitive as f32;
    (geometry == 0).then_some([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.5]])
}

#[test]
fn a_lone_leaf_becomes_one_triangle_with_no_fourth_corner() {
    let shape = arrange(1, &[]);
    // What the title's one-leaf structures hold.
    assert_eq!((shape.leaves_at, shape.boxes_at, shape.parents_at, shape.bytes), (0x80, 0x100, 0x40, 0x100));
    let entry = Entry { geometry: 2, flags: 1, first: 5, second: NO_PRIMITIVE, order: KEPT };
    let packed = pack(&shape, &[entry], &[], shape.leaf(0), 0, [0.0; 6]);
    let triangle = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    let out = expand(&packed, &|geometry, primitive| (geometry == 2 && primitive == 5).then_some(triangle)).unwrap();

    assert_eq!(out.len(), 0x100);
    assert_eq!(at(&out, 0), 0x8002_0006, "the packed flag is gone");
    assert_eq!(out[4..64], packed[4..64], "the rest of the header stays");
    assert_eq!([corner(&out, 0x80, 0), corner(&out, 0x80, 1), corner(&out, 0x80, 2)], triangle);
    assert_eq!([at(&out, 0x80 + 36), at(&out, 0x80 + 40), at(&out, 0x80 + 44)], [0x7fc0_0000; 3]);
    assert_eq!(
        [at(&out, 0x80 + 48), at(&out, 0x80 + 52), at(&out, 0x80 + 56), at(&out, 0x80 + 60)],
        [2 << 8 | 1, 5, NO_NODE, 0b1001]
    );
    assert_eq!(out[0x40..0x80], [0; 0x40], "a leaf at the root has no entry in the parent table");
}

#[test]
fn the_order_byte_places_the_corners_of_a_pair() {
    let (v, w) =
        ([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]], [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]]);
    // The x of each slot and the leaf's last word, for a leaf at the root.
    let leaf = |second: u32, order: u8| -> Result<([f32; 4], u32), &'static str> {
        let shape = arrange(1, &[]);
        let entry =
            Entry { geometry: 0, flags: if second == NO_PRIMITIVE { 1 } else { 0x81 }, first: 0, second, order };
        let out = expand(&pack(&shape, &[entry], &[], shape.leaf(0), 0, [0.0; 6]), &|_, primitive| {
            Some(if primitive == 0 { v } else { w })
        })?;
        Ok((core::array::from_fn(|slot| corner(&out, 0x80, slot)[0]), at(&out, 0x80 + 60)))
    };
    // The low nibble, fields 1:0 and 3:2: the first corner goes to the slot
    // after the first field, the second corner after the second field.
    for (low, placed) in [
        (0b1001, [1.0, 2.0, 3.0]),
        (0b0010, [3.0, 1.0, 2.0]),
        (0b0100, [2.0, 3.0, 1.0]),
        (0b0110, [2.0, 1.0, 3.0]),
        (0b0001, [1.0, 3.0, 2.0]),
        (0b1000, [3.0, 2.0, 1.0]),
    ] {
        let (slots, word) = leaf(1, 0x90 | low).unwrap();
        assert_eq!(slots[..3], placed, "low nibble {low:#06b}");
        assert_eq!(word, 0x0900 | u32::from(low));
    }
    // The high nibble names the corner the second triangle adds, in slot 3:
    // its first when the first field is 2, its second when the second is.
    for (high, added) in [(0b1001, 5.0), (0b0010, 4.0), (0b0100, 6.0), (0b0110, 4.0), (0b0001, 6.0), (0b1000, 5.0)] {
        let (slots, word) = leaf(1, high << 4 | 0b1001).unwrap();
        assert_eq!(slots, [1.0, 2.0, 3.0, added], "high nibble {high:#06b}");
        assert_eq!(word, u32::from(high) << 8 | 0b1001);
    }
    // A triangle alone keeps its corners in order whatever the byte says.
    for order in [0x00, 0x02, 0x24, 0xff] {
        let (slots, word) = leaf(NO_PRIMITIVE, order).unwrap();
        assert_eq!(slots[..3], [1.0, 2.0, 3.0]);
        assert!(slots[3].is_nan());
        assert_eq!(word, u32::from(order & 0xf) | u32::from(order >> 4) << 8);
    }
    for order in [0x95, 0x93, 0x9c, 0x9a, 0x59, 0x39] {
        assert_eq!(leaf(1, order).map(|_| ()), Err("a leaf's vertex order is not an order"), "{order:#04x}");
    }
}

#[test]
fn a_box_node_bounds_what_its_children_hold_rounded_outwards() {
    let shape = arrange(3, &[(0, 1)]);
    assert_eq!((shape.leaves_at, shape.boxes_at, shape.bytes), (0x80, 0x180, 0x200));
    let root = shape.narrow(0, 0);
    let mut entries = [lone(0), lone(1), lone(2)];
    // The second leaf holds two triangles: its node reads all four corners.
    entries[1] = Entry { geometry: 0, flags: 0x81, first: 1, second: 3, order: 0x99 };
    let packed = pack(
        &shape,
        &entries,
        &[(vec![], vec![node(&[shape.leaf(0), shape.leaf(1), shape.leaf(2)])])],
        root,
        0,
        [0.0; 6],
    );
    let triangles = [
        [[0.1, 0.0, -0.3], [1.0, 2.0, 3.0], [0.5, 0.25, -1.5]],
        [[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0]],
        [[-0.1, 1.0e-6, -1.0e-6], [-0.2, 2.0e-6, -2.0e-6], [-0.3, 3.0e-6, -3.0e-6]],
        [[0.0, 0.0, 0.0], [10.5, 10.5, 12.0], [0.0, 0.0, 0.0]],
    ];
    let out = expand(&packed, &|_, primitive| triangles.get(primitive as usize).copied()).unwrap();

    let node = 0x180;
    assert_eq!(
        [at(&out, node), at(&out, node + 4), at(&out, node + 8), at(&out, node + 12)],
        [shape.leaf(0), shape.leaf(1), shape.leaf(2), NO_NODE]
    );
    // 0.1 lies between the halves 0x2e66 and 0x2e67.
    assert_eq!(halves(&out, node, 0), [0x2e66, 0x0000, 0xbe00, 0x3c00, 0x4000, 0x4200]);
    // The fourth corner, 10.5, 10.5, 12, is inside.
    assert_eq!(halves(&out, node, 1).map(single), [10.0, 10.0, 10.0, 11.0, 11.0, 12.0]);
    // Below the smallest normal half, 2^-14, halves count in steps of 2^-24.
    assert_eq!(halves(&out, node, 2), [0xb4cd, 0x0010, 0x8033, 0xae66, 0x0033, 0x8010]);
    assert_eq!(halves(&out, node, 3), [0x7c00, 0x7c00, 0x7c00, 0xfc00, 0xfc00, 0xfc00], "an empty slot");
    assert_eq!(at(&out, 0x50), NO_NODE, "the root has no parent");
    assert_eq!(out[0x40..0x50], [0; 16], "leaves have no entry in the parent table");
    assert_eq!(out[0x1c0..], [0; 0x40], "the level table is not kept");
}

#[test]
fn halves_round_down_or_up_as_ieee_754_does() {
    assert_eq!(
        [half(0.1, false), half(0.1, true), half(-0.1, false), half(-0.1, true)],
        [0x2e66, 0x2e67, 0xae67, 0xae66]
    );
    assert_eq!(
        [half(1.0, false), half(1.0, true), half(-2.0, false), half(-2.0, true)],
        [0x3c00, 0x3c00, 0xc000, 0xc000]
    );
    // Subnormal halves: 1e-6 is 16.8 steps of 2^-24, and 6.1e-5 just under 2^-14.
    assert_eq!(
        [half(1.0e-6, false), half(1.0e-6, true), half(-1.0e-6, false), half(-1.0e-6, true)],
        [0x0010, 0x0011, 0x8011, 0x8010]
    );
    assert_eq!(
        [half(6.1e-5, false), half(6.1e-5, true), half(-6.1e-5, false), half(-6.1e-5, true)],
        [0x03ff, 0x0400, 0x8400, 0x83ff]
    );
    assert_eq!(
        [half(1.0e-30, false), half(1.0e-30, true), half(-1.0e-30, false), half(-1.0e-30, true)],
        [0x0000, 0x0001, 0x8001, 0x8000]
    );
    assert_eq!(
        [half(f32::from_bits(1), true), half(1.0 / 16_777_216.0, false), half(1.0 / 16_777_216.0, true)],
        [0x0001, 0x0001, 0x0001]
    );
    assert_eq!([half(0.0, false), half(0.0, true), half(-0.0, false), half(-0.0, true)], [0, 0, 0x8000, 0x8000]);
    // Past the largest half: infinite outwards, 65504 inwards.
    assert_eq!(
        [half(65504.0, true), half(65505.0, true), half(65505.0, false), half(65520.0, true)],
        [0x7bff, 0x7c00, 0x7bff, 0x7c00]
    );
    assert_eq!(
        [half(-70000.0, false), half(-70000.0, true), half(f32::MAX, false), half(f32::MAX, true)],
        [0xfc00, 0xfbff, 0x7bff, 0x7c00]
    );
    assert_eq!(
        [half(f32::INFINITY, false), half(f32::INFINITY, true), half(f32::NEG_INFINITY, true), half(f32::NAN, true)],
        [0x7c00, 0x7c00, 0xfc00, 0x7e00]
    );

    assert_eq!([single(0x3c00), single(0xc000), single(0x7bff), single(0x0400)], [1.0, -2.0, 65504.0, 1.0 / 16384.0]);
    assert_eq!([single(0x0001), single(0x03ff)], [1.0 / 16_777_216.0, 1023.0 / 16_777_216.0]);
    assert_eq!([single(0x7c00), single(0xfc00)], [f32::INFINITY, f32::NEG_INFINITY]);
    assert_eq!(single(0x8000).to_bits(), 0x8000_0000);
    assert!(single(0x7e00).is_nan());
}

#[test]
fn a_stored_bound_replaces_the_one_the_child_gives() {
    let shape = arrange(2, &[(0, 1), (1, 0)]);
    let low = Node { children: vec![shape.leaf(0), shape.leaf(1)], stored: vec![(0, 0x1234), (9, 0x4321)] };
    let top = Node { children: vec![shape.narrow(0, 0)], stored: vec![(4, 9.5f32.to_bits())] };
    let packed =
        pack(&shape, &[lone(0), lone(1)], &[(vec![], vec![low]), (vec![top], vec![])], shape.wide(1, 0), 0, [0.0; 6]);
    let out = expand(&packed, &strip).unwrap();

    let (low, top) = (shape.levels[0][1], shape.levels[1][0]);
    // Bit 0 is the first slot's min x; bit 9 the second slot's max x.
    assert_eq!(halves(&out, low, 0), [0x1234, 0x0000, 0x0000, 0x3c00, 0x3c00, 0x3800]);
    assert_eq!(halves(&out, low, 1), [0x3c00, 0x0000, 0x0000, 0x4321, 0x3c00, 0x3800]);
    // The parent reads the stored bounds of the child: 0x1234 and 0x4321.
    assert_eq!(floats(&out, top, 0), [single(0x1234), 0.0, 0.0, single(0x4321), 9.5, 0.5]);

    let more = Node { children: vec![shape.leaf(0)], stored: vec![(6, 0)] };
    let packed = pack(
        &shape,
        &[lone(0), lone(1)],
        &[(vec![], vec![more]), (vec![node(&[shape.narrow(0, 0)])], vec![])],
        shape.wide(1, 0),
        0,
        [0.0; 6],
    );
    assert_eq!(expand(&packed, &strip), Err("a box node without children, or with a bound stored for none"));
}

#[test]
fn a_level_reads_the_one_below_and_names_itself_its_parent() {
    let shape = arrange(4, &[(0, 2), (1, 0)]);
    assert_eq!((shape.leaves_at, shape.boxes_at, shape.bytes), (0x80, 0x180, 0x2c0));
    let root = shape.wide(1, 0);
    let low = vec![node(&[shape.leaf(0), shape.leaf(1)]), node(&[shape.leaf(2), shape.leaf(3)])];
    let top = vec![node(&[shape.narrow(0, 0), shape.narrow(0, 1)])];
    let packed =
        pack(&shape, &[lone(0), lone(1), lone(2), lone(3)], &[(vec![], low), (top, vec![])], root, 0, [0.0; 6]);
    let out = expand(&packed, &strip).unwrap();

    assert_eq!(halves(&out, 0x180, 1).map(single), [1.0, 0.0, 0.0, 2.0, 1.0, 0.5]);
    assert_eq!(
        [at(&out, 0x200), at(&out, 0x204), at(&out, 0x208), at(&out, 0x20c)],
        [shape.narrow(0, 0), shape.narrow(0, 1), NO_NODE, NO_NODE]
    );
    assert_eq!(floats(&out, 0x200, 0), [0.0, 0.0, 0.0, 2.0, 1.0, 0.5]);
    assert_eq!(floats(&out, 0x200, 1), [2.0, 0.0, 0.0, 4.0, 1.0, 0.5]);
    assert_eq!(floats(&out, 0x200, 2), [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN], "an empty slot");
    assert_eq!(out[0x270..0x280], [0; 16], "the last words of a 128-byte node are unused");
    // One entry per 64 bytes from the first leaf on: four leaves, then the nodes.
    assert_eq!([at(&out, 0x50), at(&out, 0x54), at(&out, 0x58), at(&out, 0x5c)], [root, root, NO_NODE, 0]);

    // A node cannot point to one of its own level.
    let low = vec![node(&[shape.leaf(0), shape.narrow(0, 1)]), node(&[shape.leaf(2)])];
    let top = vec![node(&[shape.narrow(0, 0)])];
    let packed = pack(&shape, &[lone(0); 4], &[(vec![], low), (top, vec![])], root, 0, [0.0; 6]);
    assert_eq!(expand(&packed, &strip), Err("a child that is not a box node of a lower level"));
}

#[test]
fn a_pointer_names_a_box_node_of_its_own_size_where_it_begins() {
    // The lower level holds a 128-byte node and then two 64-byte nodes.
    let shape = arrange(4, &[(1, 2), (1, 0)]);
    assert_eq!(shape.levels, [[0x180, 0x200, 0x280], [0x280, 0x300, 0x300]]);
    let low = (vec![node(&[shape.leaf(0)])], vec![node(&[shape.leaf(1), shape.leaf(2)]), node(&[shape.leaf(3)])]);
    let top = vec![node(&[shape.wide(0, 0), shape.narrow(0, 0), shape.narrow(0, 1)])];
    let good =
        pack(&shape, &[lone(0), lone(1), lone(2), lone(3)], &[low, (top, vec![])], shape.wide(1, 0), 0, [0.0; 6]);
    let out = expand(&good, &strip).unwrap();
    // Each child is read in its own size: floats in the first, halves in the others.
    assert_eq!(floats(&out, 0x280, 0), [0.0, 0.0, 0.0, 1.0, 1.0, 0.5]);
    assert_eq!(floats(&out, 0x280, 1), [1.0, 0.0, 0.0, 3.0, 1.0, 0.5]);
    assert_eq!(floats(&out, 0x280, 2), [3.0, 0.0, 0.0, 4.0, 1.0, 0.5]);

    let changed = |at: usize, value: u32| {
        let mut bytes = good.clone();
        set(&mut bytes, at, value);
        expand(&bytes, &strip).map(|_| ())
    };
    // The root's first child. Packed, a run holds a word for each node, then the children.
    let child = 0x284;
    let not_lower = Err("a child that is not a box node of a lower level");
    // A 128-byte pointer to the two 64-byte nodes: their halves would be read as floats.
    assert_eq!(changed(child, pointer(0x200, BOX32)), not_lower);
    // A 64-byte pointer to the 128-byte node, then to its second half.
    assert_eq!(changed(child, pointer(0x180, BOX16)), not_lower);
    assert_eq!(changed(child, pointer(0x1c0, BOX16)), not_lower);
    // A 128-byte pointer from the middle of the 128-byte node.
    assert_eq!(changed(child, pointer(0x1c0, BOX32)), not_lower);
    // The last 64-byte node is still one, and the node after it is the root's own level.
    assert_eq!(changed(child, pointer(0x240, BOX16)), Ok(()));
    assert_eq!(changed(child, pointer(0x280, BOX32)), not_lower);

    // The root is held to the same.
    let not_a_node = Err("a root that is not one of the box nodes");
    assert_eq!(changed(48, pointer(0x280, BOX16)), not_a_node);
    assert_eq!(changed(48, pointer(0x2c0, BOX16)), not_a_node);
    assert_eq!(changed(48, pointer(0x200, BOX32)), not_a_node);
    assert_eq!(changed(48, pointer(0x1c0, BOX32)), not_a_node);
    assert_eq!(changed(48, pointer(0x300, BOX32)), not_a_node);
    assert_eq!(changed(48, pointer(0x140, BOX16)), not_a_node);

    // Box nodes placed where a pointer's 64-byte steps do not fall.
    assert_eq!(changed(40, 0x188), Err("box nodes that no pointer can name"));
}

#[test]
fn a_box_node_bounds_every_slot_of_a_box_node_below() {
    let shape = arrange(5, &[(0, 2), (1, 0)]);
    let root = shape.wide(1, 0);
    // The fourth child of the first node reaches furthest.
    let low = vec![node(&[shape.leaf(0), shape.leaf(1), shape.leaf(2), shape.leaf(4)]), node(&[shape.leaf(3)])];
    let top = vec![node(&[shape.narrow(0, 0), shape.narrow(0, 1)])];
    let entries: Vec<Entry> = (0..5).map(lone).collect();
    let packed = pack(&shape, &entries, &[(vec![], low), (top, vec![])], root, 0, [0.0; 6]);
    let out = expand(&packed, &strip).unwrap();

    let top = shape.levels[1][0];
    assert_eq!(floats(&out, top, 0), [0.0, 0.0, 0.0, 5.0, 1.0, 0.5]);
    assert_eq!(floats(&out, top, 1), [3.0, 0.0, 0.0, 4.0, 1.0, 0.5]);
}

#[test]
fn leaf_positions_go_through_the_header_frame() {
    let shape = arrange(1, &[]);
    let unpacked = |frame: u32, bounds: [f32; 6], triangle: Triangle| {
        let out = expand(&pack(&shape, &[lone(0)], &[], shape.leaf(0), frame, bounds), &|_, _| Some(triangle))?;
        Ok::<_, &'static str>([corner(&out, 0x80, 0), corner(&out, 0x80, 1), corner(&out, 0x80, 2)])
    };
    let triangle = [[1.5, 0.25, 5.0], [1.0, -1.0, 2.0], [3.0, 1.0, 6.0]];
    let bounds = [1.0, -1.0, 2.0, 3.0, 1.0, 6.0];
    // Scales of 2, 4 and a half.
    assert_eq!(unpacked(0x807e_8180, bounds, triangle), Ok([[3.0, 1.0, 2.5], [2.0, -4.0, 1.0], [6.0, 4.0, 3.0]]));
    // And the middle of the bounds moved to zero on x and z, which do not straddle it.
    assert_eq!(unpacked(0xc07e_8180, bounds, triangle), Ok([[-1.0, 1.0, 0.5], [-2.0, -4.0, -1.0], [2.0, 4.0, 1.0]]));
    // The exponents count only with bit 31.
    assert_eq!(unpacked(0x0012_3456, bounds, triangle), Ok(triangle));

    // One word leaves the bits alone. Any other brings a negative zero out positive.
    let zeros = [[-0.0, -5.0, -3.0], [4.0, -0.0, 0.0], [0.0; 3]];
    let signs = |frame: u32, bounds: [f32; 6]| {
        unpacked(frame, bounds, zeros).unwrap().map(|corner| corner.map(|v| v.is_sign_negative()))
    };
    assert_eq!(signs(0x007f_7f7f, bounds), [[true, true, true], [false, true, false], [false; 3]]);
    for (frame, bounds) in [(0, bounds), (0x807f_7f7f, bounds), (0x407f_7f7f, [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])] {
        assert_eq!(signs(frame, bounds), [[false, true, true], [false; 3], [false; 3]], "frame {frame:#x}");
    }

    // No structure seen so far turns its leaves: the six bits that would are refused.
    for frame in [0x0100_0000, 0x2000_0000, 0xbf7f_7f7f] {
        assert_eq!(unpacked(frame, bounds, triangle), Err("a turned leaf frame, not seen so far"));
    }
}

#[test]
fn leaves_and_box_nodes_past_one_run_start_another() {
    // 2,049 leaves: the last one is alone in a second run of packed arrays.
    let shape = arrange(2049, &[(0, 1)]);
    assert_eq!((shape.parents_at, shape.leaves_at), (0xffff_e040, 0x80));
    let entries: Vec<Entry> = (0..2049).map(lone).collect();
    let root = node(&[shape.leaf(0), shape.leaf(2047), shape.leaf(2048)]);
    let out =
        expand(&pack(&shape, &entries, &[(vec![], vec![root])], shape.narrow(0, 0), 0, [0.0; 6]), &strip).unwrap();
    for leaf in [0, 1, 2047, 2048] {
        assert_eq!(at(&out, shape.leaf_at(leaf) + 52), leaf as u32);
        assert_eq!(corner(&out, shape.leaf_at(leaf), 1), [leaf as f32 + 1.0, 0.0, 0.0]);
    }
    assert_eq!(halves(&out, shape.levels[0][1], 2).map(single), [2048.0, 0.0, 0.0, 2050.0, 1.0, 0.5]);
    assert_eq!(at(&out, 0x48), NO_NODE, "the root's entry, although the table starts before the header");

    // 65 box nodes on one level: the last one is alone in a second run.
    let shape = arrange(65, &[(0, 65), (0, 1)]);
    let entries: Vec<Entry> = (0..65).map(lone).collect();
    let low: Vec<Node> = (0..65).map(|leaf| node(&[shape.leaf(leaf)])).collect();
    let root = node(&[shape.narrow(0, 0), shape.narrow(0, 63), shape.narrow(0, 64)]);
    let packed = pack(&shape, &entries, &[(vec![], low), (vec![], vec![root])], shape.narrow(1, 0), 0, [0.0; 6]);
    let out = expand(&packed, &strip).unwrap();
    let (low, top) = (shape.levels[0][1], shape.levels[1][1]);
    for index in [0, 1, 63, 64] {
        assert_eq!(at(&out, low + UNIT * index), shape.leaf(index));
        assert_eq!(
            halves(&out, low + UNIT * index, 0).map(single),
            [index as f32, 0.0, 0.0, index as f32 + 1.0, 1.0, 0.5]
        );
    }
    assert_eq!(halves(&out, top, 2).map(single), [64.0, 0.0, 0.0, 65.0, 1.0, 0.5]);
    let entry = |index: usize| at(&out, 72 + 4 * index);
    assert_eq!(
        [entry(0), entry(1), entry(63), entry(64), entry(65)],
        [shape.narrow(1, 0), 0, shape.narrow(1, 0), shape.narrow(1, 0), NO_NODE]
    );
}

#[test]
fn what_does_not_fit_the_packing_is_refused() {
    let shape = arrange(2, &[(0, 1)]);
    let good = pack(
        &shape,
        &[lone(0), lone(1)],
        &[(vec![], vec![node(&[shape.leaf(0), shape.leaf(1)])])],
        shape.narrow(0, 0),
        0,
        [0.0; 6],
    );
    assert!(expand(&good, &strip).is_ok());
    let changed = |at: usize, value: u32| {
        let mut bytes = good.clone();
        set(&mut bytes, at, value);
        expand(&bytes, &strip)
    };

    assert_eq!(changed(0, 0x8002_0006), Err("not packed"));
    assert_eq!(changed(0, 0x0102_0006), Err("not a bottom-level structure of the known version"));
    assert_eq!(changed(0, 0x8102_0005), Err("not a bottom-level structure of the known version"));
    for unseen in [0x0001_0000, 0x0004_0000, 0x0010_0000] {
        assert_eq!(changed(0, 0x8102_0006 | unseen), Err("a form no archive holds"));
    }
    assert_eq!(changed(44, 4), Err("a form no archive holds"));
    assert_eq!(expand(&good[..good.len() - 1], &strip), Err("larger than the bytes given"));
    assert_eq!(expand(&good[..40], &strip), Err("shorter than a header"));
    assert_eq!(changed(12, 0), Err("leaves outside the structure"));
    assert_eq!(changed(12, 1000), Err("leaves outside the structure"));
    assert_eq!(expand(&good, &|_, _| None), Err("a leaf names a triangle the geometry does not have"));
    assert_eq!(changed(48, shape.leaf(0)), Err("a leaf for a root over several leaves"));
    assert_eq!(changed(48, pointer(shape.boxes_at, 6)), Err("a root of a kind no archive holds"));
    assert_eq!(changed(48, pointer(shape.boxes_at + UNIT, BOX16)), Err("a root that is not one of the box nodes"));
    assert_eq!(changed(good.len() - 4, 1000), Err("a level table that does not fit the structure"));
    assert_eq!(changed(good.len() - 8, 0x1000), Err("a level table that does not fit the structure"));
    // The node's first child, turned into a leaf past the last one, then into another kind of node.
    let child = shape.boxes_at + 4;
    assert_eq!(changed(child, shape.leaf(2)), Err("a child that is not one of the leaves"));
    assert_eq!(changed(child, pointer(shape.leaves_at, 6)), Err("a child of a kind no archive holds"));
    assert_eq!(changed(shape.boxes_at, 5 << 24), Err("a box node without children, or with a bound stored for none"));
}
