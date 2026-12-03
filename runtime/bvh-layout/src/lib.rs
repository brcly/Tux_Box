//! Console-format acceleration structures, as the title's own ray walks read
//! them from the node buffer (`t0, space901` of a translated walk).
//!
//! What is known of the format, and how:
//!
//! - Instance records, the triangle and box nodes and the structure header's
//!   bounds, root and leaf offset: `tools/reference/blas`, checked against
//!   serialized structures of the Matrix sample.
//! - The frame of a structure's leaves: Leonida's `docs/bvh.md`, which
//!   measured it on the title's structures. Only its description is used.
//! - Which of those fields ProjectScarlett's walks read, and how they use
//!   them: the 64 programs that contain `image_bvh_intersect_ray`. A field no
//!   walk reads is marked so; its value here is a guess or zero.
//!
//! Every structure starts at a 256-byte boundary of the buffer. The buffer's
//! first 256 bytes hold none, since walks test addresses against zero.
//! Node pointers are relative to the structure that holds them, in units of 64
//! bytes above a 3-bit type. An instance record's structure address is an
//! offset in the buffer, not in the scene: a walk reads the scene's own offset
//! from the runtime and continues at the record's without adding the two.
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
#![cfg_attr(
    not(test),
    deny(
        clippy::undocumented_unsafe_blocks,
        clippy::unwrap_used,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_lossless
    )
)]

mod scene;

pub use scene::{Instance, Scene, max_bytes, write_scene};

/// Structures, and the pages instance records name them by.
pub const ALIGNMENT: u64 = 256;
/// Nodes, and the unit of node pointers.
pub const BLOCK: usize = 64;
/// A node pointer's low bits: a four-way node with 32-bit boxes, 128 bytes.
pub const BOX32: u32 = 5;
/// A node pointer's low bits: a 128-byte instance record.
pub const INSTANCE: u32 = 6;
/// No child.
pub const NONE: u32 = u32::MAX;

/// Header words, counted in dwords from the start of a structure.
pub mod header {
    /// Blocks after the header. Not read by the walks.
    pub const BLOCKS: usize = 1;
    /// Leaves or instances. Not read by the walks.
    pub const ELEMENTS: usize = 3;
    /// Minimum then maximum corner. Not read by the walks.
    pub const BOUNDS: usize = 4;
    /// The root's node pointer. Walks take a value that is not positive as an
    /// empty structure.
    pub const ROOT: usize = 12;
    /// Byte offset of the first node the parent table covers.
    pub const NODES: usize = 13;
    /// Byte offset of the parent table: one node pointer for each block from
    /// `NODES` on, not positive for the root. A walk whose short stack
    /// overflowed climbs back through it.
    pub const PARENTS: usize = 14;
    /// Triangle compression. Not read by the walks.
    pub const COMPRESSION: usize = 15;
}

/// Instance record words.
pub mod record {
    /// Object to world, three rows of four.
    pub const TO_WORLD: usize = 0;
    /// Instance ID in bits 23:0, inclusion mask in bits 31:24.
    pub const ID_MASK: usize = 12;
    /// Hit group contribution in bits 23:0, D3D12 instance flags in 31:24.
    pub const CONTRIBUTION_FLAGS: usize = 13;
    /// The structure's root node pointer; bit 31 marks 3x3 rows that are
    /// the identity, for which walks apply only the translation.
    /// Bit 30 marks a scaled frame; walks mask it out.
    pub const ROOT: usize = 14;
    /// The structure's offset in the node buffer, over 256.
    pub const PAGE: usize = 15;
    /// World to the frame of the structure's leaves: the translation, then the
    /// rows of the 3x3 part.
    pub const TO_OBJECT: usize = 16;
    /// Position of the instance in the title's array.
    pub const INDEX: usize = 28;
    /// The record's own parent: instance records have no parent table entry.
    pub const PARENT: usize = 29;
    /// The structure's compression word. Not read by the walks.
    pub const COMPRESSION: usize = 30;
    /// Words of a record.
    pub const WORDS: usize = 32;
}

/// An axis-aligned box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// Minimum corner.
    pub min: [f32; 3],
    /// Maximum corner.
    pub max: [f32; 3],
}

impl Bounds {
    /// Holds nothing; joining it with a box gives that box.
    pub const EMPTY: Self = Self { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    /// The smallest box that holds both.
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        Self {
            min: core::array::from_fn(|i| self.min[i].min(other.min[i])),
            max: core::array::from_fn(|i| self.max[i].max(other.max[i])),
        }
    }

    fn valid(&self) -> bool {
        (0..3).all(|i| self.min[i].is_finite() && self.max[i].is_finite() && self.min[i] <= self.max[i])
    }
}

/// A structure keeps its leaves and boxes at `(v - translation) * scale` of
/// the object space its geometry and its header's bounds are in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    /// Scale of each axis, applied after the translation.
    pub scale: [f64; 3],
    /// Taken from object space positions.
    pub translation: [f64; 3],
}

impl Frame {
    /// The frame of a compression word and the header's bounds, or `None` for
    /// one that is not understood. Bit 31 enables a scale of 2^(e - 127) per
    /// axis, with e in bytes 0 to 2. Bit 30 enables a translation by the
    /// centre of the bounds, on each axis where they do not straddle zero.
    /// Bits 29:24 select a rotation, of which only none is understood.
    #[must_use]
    pub fn new(compression: u32, bounds: &Bounds) -> Option<Self> {
        if compression >> 24 & 0x3f != 0 || !bounds.valid() {
            return None;
        }
        let mut frame = Self { scale: [1.0; 3], translation: [0.0; 3] };
        for axis in 0..3 {
            let (lo, hi) = (bounds.min[axis], bounds.max[axis]);
            if compression >> 31 != 0 {
                let exponent = compression >> (8 * axis) & 0xff;
                if exponent == 0 || exponent == 255 {
                    return None;
                }
                frame.scale[axis] = f64::from(f32::from_bits(exponent << 23));
            }
            if compression >> 30 & 1 != 0 && (lo > 0.0 || hi < 0.0) {
                // In floats, as the leaves were moved by it.
                frame.translation[axis] = f64::from((lo + hi) * 0.5);
            }
        }
        Some(frame)
    }

    fn scaled(&self) -> bool {
        self.scale != [1.0; 3]
    }
}

/// What a scene needs to know of a bottom-level structure in the node buffer.
/// Whatever writes the structure supplies this; the scene reads none of its
/// nodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Structure {
    /// Byte offset in the node buffer.
    pub offset: u64,
    /// The header's root node pointer.
    pub root: u32,
    /// The header's compression word, which gives the frame of the leaves.
    pub compression: u32,
    /// The header's object-space bounds. They hold every triangle as it is
    /// now, and the frame of the leaves depends on them.
    pub bounds: Bounds,
}

impl Structure {
    /// Whether a walk can reach this structure through an instance record:
    /// raw buffer loads take a 32-bit offset, and the record keeps the root
    /// pointer's type and 26 bits of its block.
    fn reachable(&self) -> bool {
        self.offset != 0
            && self.offset.is_multiple_of(ALIGNMENT)
            && self.offset <= u64::from(u32::MAX)
            && matches!(self.root & 7, 0 | 4 | 5)
            && self.root >> 3 != 0
            && self.root < 1 << 29
            && self.bounds.valid()
    }
}
