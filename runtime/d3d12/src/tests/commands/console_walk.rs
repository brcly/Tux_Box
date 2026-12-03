#![allow(dead_code)]
//! A walk of console structures on the CPU, for checking what the provider
//! writes against every triangle tried in turn. It reads what the public
//! traversal source reads: node pointers from the structure's start, the
//! root in the header, an instance's record as a walk enters it.

const UNIT: usize = 64;
const NO_NODE: u32 = u32::MAX;
const IDENTITY_ROWS: u32 = 0x8000_0000;
const ROOT: u32 = 0x3fff_ffff;

pub(super) fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

pub(super) fn vector(bytes: &[u8], at: usize) -> [f64; 3] {
    core::array::from_fn(|axis| f64::from(f32::from_bits(word(bytes, at + 4 * axis))))
}

pub(super) fn target(pointer: u32) -> usize {
    (pointer >> 3) as usize * UNIT
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// How far along the ray it meets the triangle, and how close to an edge.
pub(super) fn meets(corners: &[[f64; 3]; 3], origin: [f64; 3], direction: [f64; 3]) -> Option<(f64, f64)> {
    let (first, second) = (sub(corners[1], corners[0]), sub(corners[2], corners[0]));
    let p = cross(direction, second);
    let determinant = dot(first, p);
    if determinant.abs() < 1e-18 {
        return None;
    }
    let from = sub(origin, corners[0]);
    let u = dot(from, p) / determinant;
    let q = cross(from, first);
    let v = dot(direction, q) / determinant;
    let distance = dot(second, q) / determinant;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && distance > 0.0).then_some((distance, u.min(v).min(1.0 - u - v)))
}

/// A half-precision float.
fn half(bits: u32) -> f64 {
    let (sign, exponent, fraction) = (bits >> 15 & 1, (bits >> 10 & 0x1f) as i32, f64::from(bits & 0x3ff));
    let magnitude = match exponent {
        0 => fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    };
    if sign == 0 { magnitude } else { -magnitude }
}

/// The box of slot `slot` of the 64-byte box node at `at`: six halves.
fn narrow_box(bytes: &[u8], at: usize, slot: usize) -> ([f64; 3], [f64; 3]) {
    let value = |index: usize| half(word(bytes, at + 16 + 12 * slot + 4 * (index / 2)) >> (16 * (index % 2)) & 0xffff);
    ([value(0), value(1), value(2)], [value(3), value(4), value(5)])
}

/// Whether the ray passes through the box at `at` before `limit`, with a
/// little room: a walk may test boxes more generously than exactly.
fn enters(bytes: &[u8], at: usize, origin: [f64; 3], direction: [f64; 3], limit: f64) -> bool {
    passes((vector(bytes, at), vector(bytes, at + 12)), origin, direction, limit)
}

fn passes((low, high): ([f64; 3], [f64; 3]), origin: [f64; 3], direction: [f64; 3], limit: f64) -> bool {
    let (mut near, mut far) = (0.0f64, limit);
    for axis in 0..3 {
        let (a, b) = ((low[axis] - origin[axis]) / direction[axis], (high[axis] - origin[axis]) / direction[axis]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    near <= far + 1e-6 * far.abs().max(1.0)
}

/// The nearest triangle of the bottom-level structure at `base`: its
/// distance, geometry index, primitive and closeness to an edge. A leaf is
/// read through a pointer of kind 0: its first triangle in slots 0, 1 and 2
/// and, when its flags say it holds two, the second in slots 1, 3 and 2. Box
/// nodes are of kind 4 (64 bytes, halves) or 5 (128 bytes, floats).
pub(super) fn walk_structure(
    heap: &[u8],
    base: usize,
    root: u32,
    origin: [f64; 3],
    direction: [f64; 3],
    limit: f64,
) -> Option<(f64, u32, u32, f64)> {
    let mut nearest = None;
    let mut reach = limit;
    let mut stack = vec![root];
    while let Some(pointer) = stack.pop() {
        let at = base + target(pointer);
        match pointer & 7 {
            0 => {
                let named = word(heap, at + 48);
                let slot = |slot: usize| vector(heap, at + 12 * slot);
                let mut triangles = vec![([slot(0), slot(1), slot(2)], word(heap, at + 52))];
                if named & 0x80 != 0 {
                    triangles.push(([slot(1), slot(3), slot(2)], word(heap, at + 56)));
                }
                for (corners, primitive) in triangles {
                    if let Some((distance, edge)) = meets(&corners, origin, direction)
                        && distance < reach
                    {
                        reach = distance;
                        nearest = Some((distance, named >> 8, primitive, edge));
                    }
                }
            }
            4 => {
                for slot in 0..4 {
                    let child = word(heap, at + 4 * slot);
                    if child != NO_NODE && passes(narrow_box(heap, at, slot), origin, direction, reach) {
                        stack.push(child);
                    }
                }
            }
            5 => {
                for slot in 0..4 {
                    let child = word(heap, at + 4 * slot);
                    if child != NO_NODE && enters(heap, at + 16 + 24 * slot, origin, direction, reach) {
                        stack.push(child);
                    }
                }
            }
            kind => panic!("a bottom-level node of kind {kind}"),
        }
    }
    nearest
}

/// The nearest hit of the scene at `scene` in `heap`, entering instances as
/// the traversal source does: distance, the instance's place in the title's
/// array, geometry index, primitive and closeness to an edge.
pub(super) fn walk(
    heap: &[u8],
    scene: usize,
    origin: [f32; 3],
    direction: [f32; 3],
) -> Option<(f64, u32, u32, u32, f64)> {
    let root = word(heap, scene + 48);
    if root as i32 <= 0 {
        return None;
    }
    let (origin, direction) = (origin.map(f64::from), direction.map(f64::from));
    let mut nearest = None;
    let mut reach = f64::MAX;
    let mut stack = vec![root];
    while let Some(pointer) = stack.pop() {
        let at = scene + target(pointer);
        match pointer & 7 {
            5 => {
                for slot in 0..4 {
                    let child = word(heap, at + 4 * slot);
                    if child != NO_NODE && enters(heap, at + 16 + 24 * slot, origin, direction, reach) {
                        stack.push(child);
                    }
                }
            }
            6 => {
                let (rooted, page) = (word(heap, at + 56), word(heap, at + 60));
                let moved = vector(heap, at + 64);
                let rows = [vector(heap, at + 76), vector(heap, at + 88), vector(heap, at + 100)];
                let (mut from, mut along) = (origin, direction);
                if rooted & IDENTITY_ROWS == 0 {
                    from = rows.map(|row| dot(row, origin));
                    along = rows.map(|row| dot(row, direction));
                }
                for axis in 0..3 {
                    from[axis] += moved[axis];
                }
                let root = rooted & ROOT;
                assert_ne!(root, ROOT);
                if let Some((distance, geometry, primitive, edge)) =
                    walk_structure(heap, (page as usize) << 8, root, from, along, reach)
                {
                    reach = distance;
                    nearest = Some((distance, word(heap, at + 112), geometry, primitive, edge));
                }
            }
            kind => panic!("a scene node of kind {kind}"),
        }
    }
    nearest
}

/// A generator of the same numbers every run.
use core::f32::consts::TAU;

pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    pub(super) fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }

    pub(super) fn point(&mut self, reach: f32) -> [f32; 3] {
        core::array::from_fn(|_| self.between(-reach, reach))
    }

    /// A turn, an uneven scale and a move.
    pub(super) fn transform(&mut self) -> [f32; 12] {
        let (a, b, c) = (self.between(0.0, TAU), self.between(0.0, TAU), self.between(0.0, TAU));
        let (sa, ca, sb, cb, sc, cc) = (a.sin(), a.cos(), b.sin(), b.cos(), c.sin(), c.cos());
        let turn = [
            [cb * cc, sa * sb * cc - ca * sc, ca * sb * cc + sa * sc],
            [cb * sc, sa * sb * sc + ca * cc, ca * sb * sc - sa * cc],
            [-sb, sa * cb, ca * cb],
        ];
        let scale = [self.between(0.5, 2.0), self.between(0.5, 2.0), self.between(0.5, 2.0)];
        let moved = self.point(40.0);
        core::array::from_fn(|at| if at % 4 == 3 { moved[at / 4] } else { turn[at / 4][at % 4] * scale[at % 4] })
    }
}
