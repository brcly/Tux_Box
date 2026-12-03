//! Bottom-level structures written in the console's form from triangles.
//!
//! A title builds most of its bottom-level structures while it runs, from
//! geometry it names by address. On the console the builder library answers
//! with a structure in the console's own form, which the title's ray-walk
//! shaders then read through the scenes that name it. `build` writes that
//! form. Its parts are those of the public traversal source
//! (`XboxBvh4Header`, `XboxBvh4Leaf` and `XboxBvh4Node32` in
//! `XDXRStandaloneTraverseShortStackCPU.hlsli`), laid out as the title's own
//! packed structures are once expanded (`packed_structure`):
//!
//! - the 64-byte header, with the bottom-level flag and a leaf frame that
//!   leaves positions as they are;
//! - the parent table, one word per 64 bytes from the first leaf;
//! - one 64-byte leaf per triangle: its corners, its geometry's index and
//!   flags, its place among the geometry's triangles, no second triangle,
//!   and the vertex order of a triangle whose corners keep their places;
//! - box nodes of 128 bytes, the root among them even over a single leaf.
//!
//! The console's builder pairs triangles in a leaf and picks its tree by
//! other rules. A walk only needs boxes that hold what is below them, so the
//! tree is `box_tree`'s and a leaf holds one triangle.

use super::box_tree::{Bounds, Child, tree};
use super::title_geometry::Geometry;

const UNIT: usize = 64;
const WIDE: usize = 128;
const VERSION: u32 = 6;
const BOTTOM_LEVEL: u32 = 0x8000_0000;
const TRIANGLE: u32 = 0;
const BOX32: u32 = 5;
const NO_NODE: u32 = u32::MAX;
const PLAIN_FRAME: u32 = 0x007f_7f7f;
/// The vertex order of a triangle whose corners keep their places.
const KEPT: u32 = 0x9;
/// The geometry flags a leaf carries: opaque, and no second any-hit call.
const LEAF_FLAGS: u32 = 3;
/// A structure of more triangles is refused rather than built.
pub(super) const LIMIT: usize = 4 << 20;
/// No geometry reaches this far from its origin on an axis. Bytes that say
/// so are not positions: a vertex buffer the GPU fills, a skinned mesh for
/// one, does not hold its positions in title memory when the build is called.
/// A structure written from them has corners up to the largest float, and
/// every ray of a walk then meets it.
pub(super) const REACH: f32 = 1.0e5;

/// A count or a byte offset within one structure, as the word that holds it.
fn to_word(value: usize) -> u32 {
    u32::try_from(value).expect("LIMIT triangles keep a structure under 4 GiB")
}

fn pointer(at: usize, kind: u32) -> u32 {
    to_word(at / 8) | kind
}

fn put(out: &mut [u8], at: usize, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        out[at + 4 * index..at + 4 * index + 4].copy_from_slice(&word.to_le_bytes());
    }
}

/// The structure over the triangles of `parts`: each geometry of the build,
/// in the build's order, with its flags. A triangle that names a vertex its
/// geometry lacks, or has a corner that is not a finite number, gets no leaf:
/// no ray could hit it. With no leaf the structure is a header alone, whose
/// root pointer is no node.
pub(super) fn build(parts: &[(&Geometry, u32)]) -> Result<Vec<u8>, &'static str> {
    if parts.len() > 1 << 24 {
        return Err("more geometries than a leaf can name");
    }
    if parts
        .iter()
        .try_fold(0usize, |sum, (geometry, _)| sum.checked_add(geometry.triangles()))
        .is_none_or(|sum| sum > LIMIT)
    {
        return Err("more triangles than a structure is built for");
    }
    let mut leaves = Vec::new();
    let mut boxes = Vec::new();
    for (index, (geometry, flags)) in parts.iter().enumerate() {
        for primitive in 0..to_word(geometry.triangles()) {
            let Some(corners) = geometry.triangle(primitive) else { continue };
            if !corners.iter().flatten().all(|value| value.is_finite()) {
                continue;
            }
            if corners.iter().flatten().any(|value| value.abs() > REACH) {
                return Err("a corner lies farther than any geometry reaches: the bytes read are not positions");
            }
            leaves.push((to_word(index) << 8 | flags & LEAF_FLAGS, primitive, corners));
            boxes.push(Bounds::of(&corners));
        }
    }
    let built = tree(&boxes);
    let mut header = vec![BOTTOM_LEVEL | VERSION, 0, 0, to_word(leaves.len())];
    if leaves.is_empty() {
        header.extend([0; 6]);
        header.extend([to_word(UNIT), 0, NO_NODE, to_word(UNIT), to_word(UNIT), PLAIN_FRAME]);
        let mut bytes = vec![0u8; UNIT];
        put(&mut bytes, 0, &header);
        return Ok(bytes);
    }

    let units = leaves.len() + built.nodes.len() * WIDE / UNIT;
    let parents_at = UNIT;
    let leaves_at = parents_at + (4 * units).next_multiple_of(UNIT);
    let nodes_at = leaves_at + leaves.len() * UNIT;
    let mut bytes = vec![0u8; nodes_at + built.nodes.len() * WIDE];
    let parent_entry = |at: usize| parents_at + 4 * ((at - leaves_at) / UNIT);
    for unit in 0..units {
        put(&mut bytes, parents_at + 4 * unit, &[NO_NODE]);
    }
    for (slot, (geometry, primitive, corners)) in leaves.iter().enumerate() {
        let at = leaves_at + slot * UNIT;
        let mut words: Vec<u32> = corners.iter().flatten().map(|value| value.to_bits()).collect();
        // The corner a second triangle would add.
        words.extend([f32::NAN.to_bits(); 3]);
        words.extend([*geometry, *primitive, NO_NODE, KEPT]);
        put(&mut bytes, at, &words);
    }
    for (index, children) in built.nodes.iter().enumerate() {
        let at = nodes_at + index * WIDE;
        let me = pointer(at, BOX32);
        for slot in 0..4 {
            let (child, bounds) = match children.get(slot) {
                Some(&Child::Leaf(leaf)) => (pointer(leaves_at + leaf * UNIT, TRIANGLE), boxes[leaf]),
                Some(&Child::Node(below)) => (pointer(nodes_at + below * WIDE, BOX32), built.bounds[below]),
                None => (NO_NODE, Bounds::NONE),
            };
            if child != NO_NODE {
                put(&mut bytes, parent_entry((child >> 3) as usize * UNIT), &[me]);
            }
            put(&mut bytes, at + 4 * slot, &[child]);
            put(&mut bytes, at + 16 + 24 * slot, &bounds.words());
        }
    }
    header[1] = to_word(bytes.len() / UNIT - 1);
    header.extend(built.bounds[0].words());
    header.extend([
        to_word(nodes_at),
        0,
        pointer(nodes_at, BOX32),
        to_word(leaves_at),
        to_word(parents_at),
        PLAIN_FRAME,
    ]);
    put(&mut bytes, 0, &header);
    Ok(bytes)
}

#[cfg(test)]
#[path = "../../tests/commands/console_structure.rs"]
mod tests;
