//! A top-level scene: header, parent table, box nodes, instance records.
use crate::{BLOCK, BOX32, Bounds, Frame, INSTANCE, NONE, Structure, header, record};

/// `D3D12_RAYTRACING_INSTANCE_DESC`, with the structure as the title names it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    /// Object to world, three rows of four.
    pub to_world: [[f32; 4]; 3],
    /// Instance ID in bits 23:0, inclusion mask in bits 31:24.
    pub id_and_mask: u32,
    /// Hit group contribution in bits 23:0, instance flags in bits 31:24.
    pub contribution_and_flags: u32,
    /// The title's address of the bottom-level structure.
    pub structure: u64,
}

impl Instance {
    /// Bytes of one instance in the title's array.
    pub const BYTES: usize = 64;

    /// Read one instance of the title's array.
    #[must_use]
    pub fn read(bytes: &[u8; Self::BYTES]) -> Self {
        let word = |i: usize| u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
        Self {
            to_world: core::array::from_fn(|row| core::array::from_fn(|col| f32::from_bits(word(4 * row + col)))),
            id_and_mask: word(12),
            contribution_and_flags: word(13),
            structure: u64::from(word(14)) | u64::from(word(15)) << 32,
        }
    }
}

/// A written scene, and why instances of it are missing.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// The same at any position in the node buffer.
    pub words: Vec<u32>,
    /// Instances with a record in the scene.
    pub active: usize,
    /// Masked out, without a structure, or with a NaN in the first transform
    /// element: inactive by D3D12's own rules.
    pub inactive: usize,
    /// The structure is not in the node buffer. Rays miss these.
    pub missing: usize,
    /// The structure's metadata or the transform cannot be expressed. Rays
    /// miss these too.
    pub refused: usize,
}

const BOX_BYTES: usize = 128;
const RECORD_BYTES: usize = 4 * record::WORDS;
const _: () = assert!(RECORD_BYTES == 2 * BLOCK && BOX_BYTES == 2 * BLOCK);

/// Bytes of the layout for `boxes` box nodes and `records` instance records.
fn bytes(boxes: usize, records: usize) -> usize {
    BLOCK + (8 * boxes).next_multiple_of(BLOCK) + boxes * BOX_BYTES + records * RECORD_BYTES
}

/// The most a scene of this many instances can take.
#[must_use]
pub fn max_bytes(instances: usize) -> usize {
    // Every box but a lone instance's has at least two children.
    bytes(if instances == 0 { 0 } else { instances.saturating_sub(1).max(1) }, instances)
}

struct Leaf {
    words: [u32; record::WORDS],
    bounds: Bounds,
    centre: [f32; 3],
}

/// `x` as a bound: the nearest float not above (`lower`) or not below it.
#[allow(clippy::cast_possible_truncation, reason = "f64 to f32 `as` rounds to the nearest, which is the intent")]
fn outward(x: f64, lower: bool) -> f32 {
    let rounded = x as f32;
    if lower && f64::from(rounded) > x {
        rounded.next_down()
    } else if !lower && f64::from(rounded) < x {
        rounded.next_up()
    } else {
        rounded
    }
}

fn world_bounds(to_world: &[[f64; 4]; 3], local: &Bounds) -> Bounds {
    let (mut min, mut max) = ([0f32; 3], [0f32; 3]);
    for axis in 0..3 {
        let [x, y, z, w] = to_world[axis];
        let (mut lo, mut hi) = (w, w);
        for (col, scale) in [x, y, z].into_iter().enumerate() {
            let (a, b) = (scale * f64::from(local.min[col]), scale * f64::from(local.max[col]));
            // The products are exact; the sums may round.
            lo = (lo + a.min(b)).next_down();
            hi = (hi + a.max(b)).next_up();
        }
        (min[axis], max[axis]) = (outward(lo, true), outward(hi, false));
    }
    Bounds { min, max }
}

/// World to the leaves' frame as the record holds it: translation, then three
/// rows.
#[allow(clippy::cast_possible_truncation, reason = "f64 to f32 `as` rounds to the nearest, which is the intent")]
fn to_leaves(m: &[[f64; 4]; 3], frame: &Frame) -> Option<[f32; 12]> {
    let minor = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let determinant: f64 = (0..3).map(|c| m[0][c] * minor(0, c)).sum();
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    let mut out = [0f32; 12];
    for row in 0..3 {
        let linear: [f64; 3] = core::array::from_fn(|col| minor(col, row) / determinant);
        let moved = -(0..3).map(|col| linear[col] * m[col][3]).sum::<f64>();
        out[row] = ((moved - frame.translation[row]) * frame.scale[row]) as f32;
        for col in 0..3 {
            out[3 + 3 * row + col] = (linear[col] * frame.scale[row]) as f32;
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// The record without its parent, or `None` if it cannot be expressed.
fn leaf(instance: &Instance, structure: &Structure, index: u32) -> Option<Leaf> {
    if !structure.reachable() || instance.to_world.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let m = instance.to_world.map(|row| row.map(f64::from));
    let frame = Frame::new(structure.compression, &structure.bounds)?;
    let to_object = to_leaves(&m, &frame)?;
    let bounds = world_bounds(&m, &structure.bounds);
    if !bounds.valid() {
        return None;
    }
    let mut words = [0u32; record::WORDS];
    for (word, value) in words[record::TO_WORLD..].iter_mut().zip(instance.to_world.iter().flatten()) {
        *word = value.to_bits();
    }
    let identity = to_object[3..] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    words[record::ID_MASK] = instance.id_and_mask;
    words[record::CONTRIBUTION_FLAGS] = instance.contribution_and_flags;
    words[record::ROOT] = structure.root | u32::from(identity) << 31 | u32::from(frame.scaled()) << 30;
    words[record::PAGE] = u32::try_from(structure.offset >> 8).expect("a reachable offset has 32 bits");
    for (word, value) in words[record::TO_OBJECT..].iter_mut().zip(to_object) {
        *word = value.to_bits();
    }
    words[record::INDEX] = index;
    words[record::COMPRESSION] = structure.compression;
    // Halved first: the sum of two large bounds can overflow.
    let centre = core::array::from_fn(|i| bounds.min[i] * 0.5 + bounds.max[i] * 0.5);
    Some(Leaf { words, bounds, centre })
}

#[derive(Clone, Copy)]
enum Child {
    None,
    Box(usize),
    Instance(usize),
}

struct Node {
    children: [Child; 4],
    parent: Option<usize>,
}

/// Split at the median of the widest axis of the centres.
fn split(leaves: &[Leaf], order: &mut [u32]) -> usize {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &i in order.iter() {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(leaves[i as usize].centre[axis]);
            hi[axis] = hi[axis].max(leaves[i as usize].centre[axis]);
        }
    }
    let extent: [f32; 3] = core::array::from_fn(|i| hi[i] - lo[i]);
    let axis = (0..3).max_by(|&a, &b| extent[a].total_cmp(&extent[b])).unwrap_or(0);
    let middle = order.len() / 2;
    order.select_nth_unstable_by(middle, |&a, &b| {
        let key = |i: u32| leaves[i as usize].centre[axis];
        // Equal centres keep one order, so equal inputs give equal scenes.
        key(a).total_cmp(&key(b)).then(a.cmp(&b))
    });
    middle
}

/// Four-way nodes over the leaves, the root first and parents before children.
fn tree(leaves: &[Leaf]) -> Vec<Node> {
    let mut order: Vec<u32> = (0..u32::try_from(leaves.len()).expect("instances are counted in 32 bits")).collect();
    let mut nodes = Vec::new();
    // (range, the parent and the child of it that this range becomes)
    let mut pending = vec![(0..order.len(), None::<(usize, usize)>)];
    while let Some((range, parent)) = pending.pop() {
        let id = nodes.len();
        if let Some((node, slot)) = parent {
            let node: &mut Node = &mut nodes[node];
            node.children[slot] = Child::Box(id);
        }
        let mut groups = vec![range];
        while groups.len() < 4 {
            let Some(largest) = (0..groups.len()).filter(|&g| groups[g].len() > 1).max_by_key(|&g| groups[g].len())
            else {
                break;
            };
            let group = groups[largest].clone();
            let middle = group.start + split(leaves, &mut order[group.clone()]);
            groups[largest] = group.start..middle;
            groups.push(middle..group.end);
        }
        let mut children = [Child::None; 4];
        for (slot, group) in groups.into_iter().enumerate() {
            if group.len() == 1 {
                children[slot] = Child::Instance(order[group.start] as usize);
            } else {
                pending.push((group, Some((id, slot))));
            }
        }
        nodes.push(Node { children, parent: parent.map(|(node, _)| node) });
    }
    nodes
}

/// Write a scene of `instances`. `structure` finds a title's structure in the
/// node buffer. Instances it does not know are left out and counted.
///
/// # Panics
///
/// If an offset in the scene does not fit its 32-bit field, which takes over half
/// a billion instances.
pub fn write_scene(instances: &[Instance], mut structure: impl FnMut(u64) -> Option<Structure>) -> Scene {
    let mut scene = Scene::default();
    let mut leaves = Vec::with_capacity(instances.len());
    for (index, instance) in instances.iter().enumerate() {
        if instance.id_and_mask >> 24 == 0 || instance.structure == 0 || instance.to_world[0][0].is_nan() {
            scene.inactive += 1;
            continue;
        }
        let Some(found) = structure(instance.structure) else {
            scene.missing += 1;
            continue;
        };
        match leaf(instance, &found, u32::try_from(index).expect("instances are counted in 32 bits")) {
            Some(leaf) => leaves.push(leaf),
            None => scene.refused += 1,
        }
    }
    scene.active = leaves.len();
    let nodes = if leaves.is_empty() { Vec::new() } else { tree(&leaves) };

    let parents = BLOCK;
    let boxes = parents + (8 * nodes.len()).next_multiple_of(BLOCK);
    let records = boxes + nodes.len() * BOX_BYTES;
    let total = bytes(nodes.len(), leaves.len());
    let word = |n: usize| u32::try_from(n).expect("offsets in the node buffer fit in 32 bits");
    let pointer = |offset: usize, kind: u32| word(offset / BLOCK) << 3 | kind;
    let box_pointer = |i: usize| pointer(boxes + i * BOX_BYTES, BOX32);
    let record_pointer = |i: usize| pointer(records + i * RECORD_BYTES, INSTANCE);

    // A box's bounds, from its children: they follow their parents.
    let mut bounds = vec![Bounds::EMPTY; nodes.len()];
    let child_bounds = |child: Child, bounds: &[Bounds]| match child {
        Child::None => Bounds::EMPTY,
        Child::Box(i) => bounds[i],
        Child::Instance(i) => leaves[i].bounds,
    };
    for (i, node) in nodes.iter().enumerate().rev() {
        bounds[i] = node.children.iter().fold(Bounds::EMPTY, |all, &child| all.join(child_bounds(child, &bounds)));
    }

    scene.words = vec![0u32; total / 4];
    let words = &mut scene.words;
    words[header::BLOCKS] = word(total / BLOCK - 1);
    words[header::ELEMENTS] = word(leaves.len());
    words[header::NODES] = word(boxes);
    words[header::PARENTS] = word(parents);
    words[parents / 4..boxes / 4].fill(NONE);
    if !nodes.is_empty() {
        words[header::ROOT] = box_pointer(0);
        for axis in 0..3 {
            words[header::BOUNDS + axis] = bounds[0].min[axis].to_bits();
            words[header::BOUNDS + 3 + axis] = bounds[0].max[axis].to_bits();
        }
    }
    for (i, leaf) in leaves.iter().enumerate() {
        let at = (records + i * RECORD_BYTES) / 4;
        words[at..at + record::WORDS].copy_from_slice(&leaf.words);
    }
    for (i, node) in nodes.iter().enumerate() {
        if let Some(parent) = node.parent {
            words[parents / 4 + 2 * i] = box_pointer(parent);
        }
        let at = (boxes + i * BOX_BYTES) / 4;
        for (slot, &child) in node.children.iter().enumerate() {
            words[at + slot] = match child {
                Child::None => NONE,
                Child::Box(b) => box_pointer(b),
                Child::Instance(r) => {
                    words[(records + r * RECORD_BYTES) / 4 + record::PARENT] = box_pointer(i);
                    record_pointer(r)
                }
            };
            // An absent child keeps zero bounds; its pointer rules it out.
            if !matches!(child, Child::None) {
                let b = child_bounds(child, &bounds);
                for axis in 0..3 {
                    words[at + 4 + 6 * slot + axis] = b.min[axis].to_bits();
                    words[at + 7 + 6 * slot + axis] = b.max[axis].to_bits();
                }
            }
        }
    }
    scene
}

#[cfg(test)]
#[path = "tests/scene.rs"]
mod tests;
