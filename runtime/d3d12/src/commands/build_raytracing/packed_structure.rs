//! Console bottom-level structures in the packed form a title ships.
//!
//! A title streams its static bottom-level structures packed and has the
//! console's builder library expand each one in place before a ray walks it.
//! The packed form keeps the tree and leaves out what the geometry gives
//! back: a leaf is 11 bytes naming its triangles, and a box node is its child
//! pointers and the few bounds that cannot be recomputed. `unpack` writes the
//! form the title's own ray-walk shaders read.
//!
//! The expanded records are those of the public traversal source
//! (`XboxBvh4Header`, `Node16`, `Node32` and `Leaf` in
//! `XDXRStandaloneTraverseShortStackCPU.hlsli`, as Dagor Engine publishes it
//! at revision 9639942). The packing is the one
//! Leonida's `docs/bvh.md` measured on the title's archives (sections 3.1 and
//! 4a), where a model of it wrote the library's own bytes:
//!
//! - The 64-byte header stays, without its packed flag. A structure spans
//!   `64 * (nodes + 1)` bytes: the header's node count leaves the header out.
//! - Leaves start at the header's element offset and are 64 bytes each once
//!   expanded. Packed, every run of 2,048 leaves begins with five arrays of
//!   one entry per leaf: geometry index (3 bytes), flags (1), first primitive
//!   (3), second primitive (3, `0xffffff` for none) and vertex order (1).
//! - Box nodes start at the header's node offset, level by level from the
//!   leaves up. The structure ends with a count of levels, preceded by one
//!   pair per level: where its 128-byte nodes end and where its 64-byte nodes
//!   end. Packed, every run of 64 nodes begins with one word per node (child
//!   count in the top byte, then a 24-bit mask), then every child pointer,
//!   then one stored bound per mask bit.
//! - The parent table lies between the header and the leaves, one word per
//!   64 bytes counted from the first leaf. It is empty when packed.
//!
//! A node pointer is its offset from the header in 8-byte steps, with the
//! node's kind in the three low bits.
//!
//! Where those descriptions are silent, what the library does was measured
//! off the game, by giving the title's own builder library and `unpack` the
//! same packed bytes and the same geometry and comparing every byte:
//!
//! - a leaf of one triangle keeps its corners in order, whatever its vertex
//!   order says;
//! - a 64-byte box node rounds its bounds outwards to halves as IEEE 754
//!   directs, subnormal halves included;
//! - a leaf at the root gets no entry in the parent table;
//! - a geometry's own transform is joined to the leaf frame before a
//!   position goes through, and a row adds its products in pairs.
const UNIT: usize = 64;
const WIDE: usize = 128;
const LEAVES_IN_RUN: usize = 2048;
const NODES_IN_RUN: usize = 64;
/// Larger structures are refused rather than expanded.
const LIMIT: usize = 256 << 20;

const VERSION: u32 = 6;
const BOTTOM_LEVEL: u32 = 0x8000_0000;
const PACKED: u32 = 0x0100_0000;
/// Forms no archive of the title holds: compressed, updatable, or with
/// bounds of more than three axes.
const UNSEEN: u32 = 0x00f5_0000;
/// The leaf flag for a second triangle.
const PAIR: u32 = 0x80;

const TRIANGLE: u32 = 0;
const BOX16: u32 = 4;
const BOX32: u32 = 5;
const NO_NODE: u32 = u32::MAX;
const NO_PRIMITIVE: u32 = 0x00ff_ffff;

/// A triangle's corners in the order its index buffer names them, as its
/// geometry's buffers hold them: before the geometry's own transform.
pub(super) type Triangle = [[f32; 3]; 3];
/// A geometry's transform: three rows of four.
pub(super) type Transform = [f32; 12];

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

/// A three-byte entry of a packed leaf array.
fn triple(bytes: &[u8], at: usize) -> Option<u32> {
    let entry = bytes.get(at..at.checked_add(3)?)?;
    Some(u32::from(entry[0]) | u32::from(entry[1]) << 8 | u32::from(entry[2]) << 16)
}

fn put(out: &mut [u8], at: usize, bytes: &[u8]) -> Option<()> {
    out.get_mut(at..at.checked_add(bytes.len())?)?.copy_from_slice(bytes);
    Some(())
}

/// The low 32 bits of an offset. Offsets inside a structure fit, and the
/// library counts in 32-bit words where one does not.
fn low(offset: usize) -> u32 {
    u32::try_from(offset & 0xffff_ffff).expect("masked to 32 bits")
}

fn pointer(at: usize, kind: u32) -> u32 {
    low(at / 8) | kind
}

fn target(pointer: u32) -> usize {
    (pointer >> 3) as usize * UNIT
}

struct Header {
    flags: u32,
    /// The whole structure, header included.
    bytes: usize,
    leaves: usize,
    bounds: [f32; 6],
    boxes_at: usize,
    root: u32,
    leaves_at: usize,
    parents_at: u32,
    frame: u32,
}

impl Header {
    fn read(packed: &[u8]) -> Result<Self, &'static str> {
        let field = |at| word(packed, at).ok_or("shorter than a header");
        let flags = field(0)?;
        if flags & 0xffff != VERSION || flags & BOTTOM_LEVEL == 0 {
            return Err("not a bottom-level structure of the known version");
        }
        if flags & PACKED == 0 {
            return Err("not packed");
        }
        // The word at 44 would lead to a table that renumbers the primitives.
        if flags & UNSEEN != 0 || field(44)? != 0 {
            return Err("a form no archive holds");
        }
        let bytes = (field(4)? as usize + 1)
            .checked_mul(UNIT)
            .filter(|&bytes| bytes <= packed.len().min(LIMIT))
            .ok_or("larger than the bytes given")?;
        let header = Self {
            flags,
            bytes,
            leaves: field(12)? as usize,
            bounds: core::array::from_fn(|index| f32::from_bits(word(packed, 16 + 4 * index).unwrap_or(0))),
            boxes_at: field(40)? as usize,
            root: field(48)?,
            leaves_at: field(52)? as usize,
            parents_at: field(56)?,
            frame: field(60)?,
        };
        let leaves_end = header.leaves.checked_mul(UNIT).and_then(|span| span.checked_add(header.leaves_at));
        if header.leaves == 0
            || header.leaves_at < UNIT
            || !header.leaves_at.is_multiple_of(UNIT)
            || leaves_end.is_none_or(|end| end > bytes)
        {
            return Err("leaves outside the structure");
        }
        Ok(header)
    }

    /// Where the parent table holds the entry of the node at `at`, when it
    /// holds one: the table ends where the leaves begin.
    fn parent_entry(&self, at: usize) -> Option<usize> {
        let unit = low(at).wrapping_sub(low(self.leaves_at)) >> 6;
        let entry = self.parents_at.wrapping_add(unit.wrapping_mul(4)) as usize;
        (entry >= UNIT && entry + 4 <= self.leaves_at).then_some(entry)
    }
}

/// The space the leaves' corners are stored in, from the header's last word:
/// `(v - middle) * scale`. Bit 31 scales each axis by a power of two, whose
/// exponents are the three low bytes. Bit 30 moves the middle of the header's
/// bounds to zero on each axis they do not straddle. Bits 24 to 29 would turn
/// the positions. No structure seen so far sets them, and how the library
/// rounds a turn is not established, so such a structure is refused.
///
/// The word `0x007f7f7f` alone leaves positions as they are. Any other goes
/// through the arithmetic, which the library writes so that a negative zero
/// comes out positive.
struct Frame {
    /// What is added to a position: minus the middle, or zero.
    moved: [f32; 3],
    scale: [f32; 3],
    plain: bool,
}

impl Frame {
    const PLAIN: u32 = 0x007f_7f7f;

    fn new(word: u32, bounds: &[f32; 6]) -> Result<Self, &'static str> {
        let (scaled, shifted, turned) = (word >> 31 != 0, word >> 30 & 1 != 0, word >> 24 & 0x3f != 0);
        if turned {
            return Err("a turned leaf frame, not seen so far");
        }
        Ok(Self {
            moved: core::array::from_fn(|axis| {
                let (low, high) = (bounds[axis], bounds[3 + axis]);
                if shifted && (low > 0.0 || high < 0.0) { -((low + high) * 0.5) } else { 0.0 }
            }),
            scale: core::array::from_fn(
                |axis| if scaled { f32::from_bits((word >> (8 * axis) & 0xff) << 23) } else { 1.0 },
            ),
            plain: word == Self::PLAIN,
        })
    }

    fn place(&self, v: [f32; 3]) -> [f32; 3] {
        if self.plain {
            return v;
        }
        core::array::from_fn(|axis| (v[axis] + self.moved[axis]) * self.scale[axis])
    }

    /// The rows that take a position through a geometry's transform and then
    /// into this frame. The library joins the two before it touches a
    /// position, which rounds differently from one after the other.
    fn after(&self, transform: &Transform) -> Transform {
        core::array::from_fn(|at| {
            let (axis, column) = (at / 4, at % 4);
            if column == 3 {
                (transform[at] + self.moved[axis]) * self.scale[axis]
            } else {
                transform[at] * self.scale[axis]
            }
        })
    }
}

/// A position through rows: the first two products, then the third and the
/// last column, then the two sums together, as the library adds them.
fn through(rows: &Transform, [x, y, z]: [f32; 3]) -> [f32; 3] {
    core::array::from_fn(|axis| {
        let row = &rows[4 * axis..4 * axis + 4];
        (row[0] * x + row[1] * y) + (row[2] * z + row[3])
    })
}

/// The smaller of two bounds; one that is not a number gives way.
fn lower(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a <= b {
        a
    } else {
        b
    }
}

fn upper(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a >= b {
        a
    } else {
        b
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds {
    const NONE: Self = Self { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    fn add(&mut self, min: [f32; 3], max: [f32; 3]) {
        for axis in 0..3 {
            self.min[axis] = lower(self.min[axis], min[axis]);
            self.max[axis] = upper(self.max[axis], max[axis]);
        }
    }
}

/// The half-precision value at or below `x`, or at or above it when `up`: a
/// 64-byte box node keeps its bounds as halves, each rounded outwards.
///
/// This is the directed rounding of IEEE 754, subnormal halves included. Past
/// the largest half, 65504, the outward side is infinite and the inward side
/// stays at 65504. A value that rounds to zero keeps its sign.
fn half(x: f32, up: bool) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return sign | 0x7e00;
    }
    // Away from zero when the bound moves outwards on this side of zero.
    let away = up == (sign == 0);
    let exponent = (magnitude >> 23).cast_signed() - 127;
    if exponent >= 16 {
        return sign | if away || magnitude == 0x7f80_0000 { 0x7c00 } else { 0x7bff };
    }
    let (kept, inexact) = if exponent >= -14 {
        // A half keeps 10 of the 23 fraction bits.
        ((exponent + 15).cast_unsigned() << 10 | (magnitude >> 13 & 0x3ff), magnitude & 0x1fff != 0)
    } else {
        // Below the smallest normal half, 2^-14, halves count in steps of 2^-24.
        let (significand, exponent) =
            if exponent == -127 { (magnitude, -126) } else { (magnitude & 0x007f_ffff | 0x0080_0000, exponent) };
        let drop = (-1 - exponent).cast_unsigned();
        if drop >= 32 { (0, significand != 0) } else { (significand >> drop, significand & ((1 << drop) - 1) != 0) }
    };
    // A carry runs into the exponent, and from the largest half into infinity.
    sign | ((kept + u32::from(away && inexact)) & 0xffff) as u16
}

fn single(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let (exponent, fraction) = (u32::from(half >> 10 & 0x1f), u32::from(half & 0x3ff));
    f32::from_bits(
        sign | match (exponent, fraction) {
            (0, 0) => 0,
            (0, _) => {
                let shift = fraction.leading_zeros() - 21;
                (113 - shift) << 23 | (fraction << shift & 0x3ff) << 13
            }
            (31, 0) => 0x7f80_0000,
            (31, _) => 0x7fc0_0000 | fraction << 13,
            _ => (exponent + 112) << 23 | fraction << 13,
        },
    )
}

/// Leaf `index` of a run of `count` packed leaves at `base`: its geometry,
/// flags, first and second primitive and vertex order.
fn packed_leaf(packed: &[u8], base: usize, count: usize, index: usize) -> Option<(u32, u8, u32, u32, u8)> {
    Some((
        triple(packed, base + 3 * index)?,
        *packed.get(base + 3 * count + index)?,
        triple(packed, base + 4 * count + 3 * index)?,
        triple(packed, base + 7 * count + 3 * index)?,
        *packed.get(base + 10 * count + index)?,
    ))
}

/// Writes the leaves: for each, the corners of its first triangle, and the
/// corner a second triangle adds.
///
/// A triangle node reads slots 0, 1 and 2, and the node of a second triangle
/// slots 1, 3 and 2. The order byte holds two fields of two bits for each
/// triangle, and becomes the first two bytes of the leaf's last word, a
/// nibble each. For a pair, the first triangle's corners go to the slots
/// after the ones its fields name, counting round: the first corner after the
/// first field, the second corner after the second field, the third corner in
/// the slot left. The second triangle gives its first corner when its first
/// field is 2, its second corner when its second field is 2, and its third
/// corner otherwise. A triangle alone keeps its corners in order whatever its
/// fields say.
///
/// The rule for a pair is the one the rehydrator of the port-of-the-americas
/// project has (AGPL-3.0, revision 0f3be36; no code is taken from it). Every
/// order byte was then given to the title's own library, alone and in a pair,
/// and all 36 orders come out as here.
fn leaves(
    header: &Header,
    packed: &[u8],
    out: &mut [u8],
    triangle: &dyn Fn(u32, u32) -> Option<Triangle>,
    transform: &dyn Fn(u32) -> Option<Transform>,
) -> Result<(), &'static str> {
    let frame = Frame::new(header.frame, &header.bounds)?;
    // The rows of the geometry last placed: leaves of one geometry come together.
    let mut joined = None::<(u32, Option<Transform>)>;
    let mut place = |geometry: u32, corner: [f32; 3]| {
        if joined.is_none_or(|(of, _)| of != geometry) {
            joined = Some((geometry, transform(geometry).map(|rows| frame.after(&rows))));
        }
        match &joined {
            Some((_, Some(rows))) => through(rows, corner),
            _ => frame.place(corner),
        }
    };
    for first in (0..header.leaves).step_by(LEAVES_IN_RUN) {
        let count = (header.leaves - first).min(LEAVES_IN_RUN);
        let base = header.leaves_at + first * UNIT;
        for index in 0..count {
            let (geometry, flags, first_primitive, second_primitive, order) =
                packed_leaf(packed, base, count, index).ok_or("leaf arrays outside the structure")?;
            let corners =
                triangle(geometry, first_primitive).ok_or("a leaf names a triangle the geometry does not have")?;
            let mut slots = [[f32::NAN; 3]; 4];
            if second_primitive == NO_PRIMITIVE {
                for (slot, corner) in corners.iter().enumerate() {
                    slots[slot] = place(geometry, *corner);
                }
            } else {
                let fields: [usize; 4] = core::array::from_fn(|field| usize::from(order >> (2 * field) & 3));
                if fields.iter().any(|&field| field > 2) || fields[0] == fields[1] || fields[2] == fields[3] {
                    return Err("a leaf's vertex order is not an order");
                }
                slots[(fields[0] + 2) % 3] = place(geometry, corners[0]);
                slots[(fields[1] + 2) % 3] = place(geometry, corners[1]);
                slots[(5 - fields[0] - fields[1]) % 3] = place(geometry, corners[2]);
                let corners =
                    triangle(geometry, second_primitive).ok_or("a leaf names a triangle the geometry does not have")?;
                let added = match (fields[2], fields[3]) {
                    (2, _) => 0,
                    (_, 2) => 1,
                    _ => 2,
                };
                slots[3] = place(geometry, corners[added]);
            }
            let mut leaf = [0u8; UNIT];
            for (slot, corner) in slots.iter().enumerate() {
                for (axis, value) in corner.iter().enumerate() {
                    leaf[12 * slot + 4 * axis..][..4].copy_from_slice(&value.to_bits().to_le_bytes());
                }
            }
            let second_primitive = if second_primitive == NO_PRIMITIVE { NO_NODE } else { second_primitive };
            let words = [
                geometry << 8 | u32::from(flags),
                first_primitive,
                second_primitive,
                u32::from(order & 0xf) | u32::from(order >> 4) << 8,
            ];
            for (index, word) in words.iter().enumerate() {
                leaf[48 + 4 * index..][..4].copy_from_slice(&word.to_le_bytes());
            }
            put(out, base + index * UNIT, &leaf).ok_or("leaves outside the structure")?;
        }
    }
    Ok(())
}

/// Where a level ends its 128-byte nodes and where it ends its 64-byte
/// nodes, counted from the first box node: one pair of the level table.
fn ends(pair: &[u8; 8]) -> (usize, usize) {
    let end = |at: usize| u32::from_le_bytes([pair[at], pair[at + 1], pair[at + 2], pair[at + 3]]) as usize;
    (end(0), end(4))
}

/// The levels of box nodes a pointer may name: their pairs of the level
/// table, which `boxes` has checked to follow one another.
struct Levels<'a> {
    boxes_at: usize,
    pairs: &'a [[u8; 8]],
}

impl Levels<'_> {
    /// Whether a box node of `kind` begins at `at` in one of these levels. A
    /// pointer of the other kind, or one into the middle of a 128-byte node,
    /// would have another record read as that node.
    fn begins(&self, at: usize, kind: u32) -> bool {
        let Some(offset) = at.checked_sub(self.boxes_at) else { return false };
        // The first level to end past the offset is the one that holds it.
        let level = self.pairs.partition_point(|pair| ends(pair).1 <= offset);
        let Some(pair) = self.pairs.get(level) else { return false };
        let from = level.checked_sub(1).map_or(0, |before| ends(&self.pairs[before]).1);
        let (wide_end, narrow_end) = ends(pair);
        let (nodes, size) = if kind == BOX32 { (from..wide_end, WIDE) } else { (wide_end..narrow_end, UNIT) };
        nodes.contains(&offset) && (offset - nodes.start).is_multiple_of(size)
    }
}

/// The box a parent holds for the child at `child`: the corners a leaf's
/// node reads, or everything a box node's own slots hold. Only the box nodes
/// of `lower` are expanded yet.
fn seen(header: &Header, out: &[u8], child: u32, lower: &Levels<'_>) -> Result<Bounds, &'static str> {
    let at = target(child);
    let read = |at| word(out, at).ok_or("a child outside the structure");
    let mut bounds = Bounds::NONE;
    match child & 7 {
        TRIANGLE => {
            if at < header.leaves_at || (at - header.leaves_at) / UNIT >= header.leaves {
                return Err("a child that is not one of the leaves");
            }
            let corners = if read(at + 48)? & PAIR != 0 { 4 } else { 3 };
            for slot in 0..corners {
                let corner =
                    [read(at + 12 * slot)?, read(at + 12 * slot + 4)?, read(at + 12 * slot + 8)?].map(f32::from_bits);
                bounds.add(corner, corner);
            }
        }
        kind @ (BOX16 | BOX32) => {
            if !lower.begins(at, kind) {
                return Err("a child that is not a box node of a lower level");
            }
            for slot in 0..4 {
                let mut slot_bounds = [0.0; 6];
                for (index, value) in slot_bounds.iter_mut().enumerate() {
                    *value = if kind == BOX32 {
                        f32::from_bits(read(at + 16 + 24 * slot + 4 * index)?)
                    } else {
                        let pair = read(at + 16 + 12 * slot + 4 * (index / 2))?;
                        single((pair >> (16 * (index % 2)) & 0xffff) as u16)
                    };
                }
                let [x, y, z, max_x, max_y, max_z] = slot_bounds;
                bounds.add([x, y, z], [max_x, max_y, max_z]);
            }
        }
        _ => return Err("a child of a kind no archive holds"),
    }
    Ok(bounds)
}

/// Expands `count` box nodes of one size that start at `start`, and names
/// each as the parent of the box nodes it points to.
fn level(
    header: &Header,
    packed: &[u8],
    out: &mut [u8],
    lower: &Levels<'_>,
    start: usize,
    count: usize,
    wide: bool,
) -> Result<(), &'static str> {
    const NODES: &str = "box nodes outside the structure";
    let size = if wide { WIDE } else { UNIT };
    for first in (0..count).step_by(NODES_IN_RUN) {
        let nodes = (count - first).min(NODES_IN_RUN);
        let base = start + first * size;
        let mut children = base + 4 * nodes;
        let mut stored = children;
        for node in 0..nodes {
            stored += 4 * (word(packed, base + 4 * node).ok_or(NODES)? >> 24) as usize;
        }
        for node in 0..nodes {
            let head = word(packed, base + 4 * node).ok_or(NODES)?;
            let (kids, mask) = ((head >> 24) as usize, head & 0x00ff_ffff);
            if !(1..=4).contains(&kids) || mask >> (6 * kids) != 0 {
                return Err("a box node without children, or with a bound stored for none");
            }
            let at = base + node * size;
            let me = pointer(at, if wide { BOX32 } else { BOX16 });
            let mut record = [0u8; WIDE];
            for slot in 0..4 {
                let (child, bounds) = if slot < kids {
                    let child = word(packed, children + 4 * slot).ok_or(NODES)?;
                    (child, seen(header, out, child, lower)?)
                } else {
                    // An empty slot: no ray is inside it.
                    (NO_NODE, Bounds { min: [f32::MAX; 3], max: [f32::MIN; 3] })
                };
                record[4 * slot..][..4].copy_from_slice(&child.to_le_bytes());
                for (index, value) in bounds.min.iter().chain(&bounds.max).enumerate() {
                    if wide {
                        record[16 + 24 * slot + 4 * index..][..4].copy_from_slice(&value.to_bits().to_le_bytes());
                    } else {
                        let rounded = match (slot < kids, index < 3) {
                            (true, low) => half(*value, !low),
                            (false, true) => 0x7c00,
                            (false, false) => 0xfc00,
                        };
                        record[16 + 12 * slot + 2 * index..][..2].copy_from_slice(&rounded.to_le_bytes());
                    }
                }
                if slot < kids
                    && matches!(child & 7, BOX16 | BOX32)
                    && let Some(entry) = header.parent_entry(target(child))
                {
                    put(out, entry, &me.to_le_bytes()).ok_or(NODES)?;
                }
            }
            children += 4 * kids;
            // The bounds the children do not give back.
            let width = if wide { 4 } else { 2 };
            for bit in (0..24usize).filter(|bit| mask >> bit & 1 != 0) {
                let value = packed.get(stored..stored + width).ok_or(NODES)?;
                record[16 + width * bit..][..width].copy_from_slice(value);
                stored += width;
            }
            put(out, at, &record[..size]).ok_or(NODES)?;
        }
    }
    Ok(())
}

/// Expands the box nodes, lowest level first, so that each level reads the
/// bounds of the one below.
fn boxes(header: &Header, packed: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    const TABLE: &str = "a level table that does not fit the structure";
    let root = target(header.root);
    if header.root & 7 == TRIANGLE {
        return if header.leaves == 1 && root == header.leaves_at {
            Ok(())
        } else {
            Err("a leaf for a root over several leaves")
        };
    }
    if !matches!(header.root & 7, BOX16 | BOX32) {
        return Err("a root of a kind no archive holds");
    }
    // A pointer counts from the header in steps of 64 bytes.
    if !header.boxes_at.is_multiple_of(UNIT) {
        return Err("box nodes that no pointer can name");
    }
    let levels = word(packed, header.bytes - 4).ok_or(TABLE)? as usize;
    let table = levels
        .checked_mul(8)
        .and_then(|pairs| header.bytes.checked_sub(4 + pairs))
        .filter(|&table| table >= header.boxes_at)
        .ok_or(TABLE)?;
    let (pairs, _) = packed.get(table..header.bytes - 4).ok_or(TABLE)?.as_chunks::<8>();
    let mut from = 0;
    for (index, pair) in pairs.iter().enumerate() {
        let (wide_end, narrow_end) = ends(pair);
        let ordered = from <= wide_end && wide_end <= narrow_end && header.boxes_at + narrow_end <= table;
        if !ordered || !(wide_end - from).is_multiple_of(WIDE) || !(narrow_end - wide_end).is_multiple_of(UNIT) {
            return Err(TABLE);
        }
        // A node points to the levels before its own.
        let lower = Levels { boxes_at: header.boxes_at, pairs: &pairs[..index] };
        level(header, packed, out, &lower, header.boxes_at + from, (wide_end - from) / WIDE, true)?;
        level(header, packed, out, &lower, header.boxes_at + wide_end, (narrow_end - wide_end) / UNIT, false)?;
        from = narrow_end;
    }
    if !(Levels { boxes_at: header.boxes_at, pairs }).begins(root, header.root & 7) {
        return Err("a root that is not one of the box nodes");
    }
    Ok(())
}

/// Expands the packed structure that begins `packed`. `triangle` gives the
/// corners of one primitive of one geometry of the build as the geometry's
/// buffers hold them, and `transform` that geometry's own transform when it
/// names one.
pub(super) fn unpack(
    packed: &[u8],
    triangle: &dyn Fn(u32, u32) -> Option<Triangle>,
    transform: &dyn Fn(u32) -> Option<Transform>,
) -> Result<Vec<u8>, &'static str> {
    let header = Header::read(packed)?;
    let mut out = Vec::new();
    if out.try_reserve_exact(header.bytes).is_err() {
        return Err("no memory for the structure");
    }
    out.resize(header.bytes, 0);
    out[..UNIT].copy_from_slice(&packed[..UNIT]);
    out[..4].copy_from_slice(&(header.flags & !PACKED).to_le_bytes());
    leaves(&header, packed, &mut out, triangle, transform)?;
    boxes(&header, packed, &mut out)?;
    // A box node at the root has no parent. A leaf there has no entry at all.
    if header.root & 7 != TRIANGLE
        && let Some(entry) = header.parent_entry(target(header.root))
    {
        put(&mut out, entry, &NO_NODE.to_le_bytes()).ok_or("a parent table outside the structure")?;
    }
    Ok(out)
}

#[cfg(test)]
#[path = "../../tests/commands/packed_structure.rs"]
mod tests;
