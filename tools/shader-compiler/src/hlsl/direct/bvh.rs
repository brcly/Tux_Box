//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` over the
//! console-format nodes (`bvh_node::emit`): one node test, as the HLSL's
//! `tb_bvh_intersect` and `tools/reference/bvh-node/node.hlsl` compute it,
//! with the operations DXC gives that HLSL under fast math (`max` and `min`
//! nested as written, `dot` as `dot3`/`dot2`, `x == x` folded to true). The
//! helper has no side effects, so its branches become selects.
use super::Lowering;
use crate::hlsl::Res;
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Predicate, Value};

/// A float3 as its components.
type V3 = [Value; 3];

impl Lowering<'_, '_> {
    fn fadd(&mut self, b: usize, x: Value, y: Value) -> Value {
        self.fast(b, BinOp::Add, x, y)
    }
    fn fsub(&mut self, b: usize, x: Value, y: Value) -> Value {
        self.fast(b, BinOp::Sub, x, y)
    }
    fn fmul(&mut self, b: usize, x: Value, y: Value) -> Value {
        self.fast(b, BinOp::Mul, x, y)
    }
    fn fdiv(&mut self, b: usize, x: Value, y: Value) -> Value {
        self.fast(b, BinOp::SDiv, x, y)
    }
    fn fmax(&mut self, b: usize, x: Value, y: Value) -> Value {
        self.binary(b, 35, x, y)
    }
    fn fmin(&mut self, b: usize, x: Value, y: Value) -> Value {
        self.binary(b, 36, x, y)
    }
    fn fcmp(&mut self, b: usize, p: Predicate, x: Value, y: Value) -> Value {
        self.fcompare(b, p, x, y)
    }
    fn fk(&mut self, value: f32) -> Value {
        self.fconst(value.to_bits())
    }
    fn not(&mut self, b: usize, x: Value) -> Value {
        let yes = self.dx.int(self.dx.t.i1, 1);
        self.logic_xor(b, x, yes)
    }

    /// `isinf` (`IsInf`).
    fn is_inf(&mut self, b: usize, x: Value) -> Value {
        let (i1, f32) = (self.dx.t.i1, self.dx.t.f32);
        let f = self.dx.op("dx.op.isSpecialFloat.f32", i1, &[f32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 9, &[x]);
        self.body.push(b, call, Some(i1))
    }

    /// `dot` of two float3 (`Dot3`) or float2 (`Dot2`).
    fn dot(&mut self, b: usize, x: &[Value], y: &[Value]) -> Value {
        let f32 = self.dx.t.f32;
        let (name, opcode) = if x.len() == 3 { ("dx.op.dot3.f32", 55) } else { ("dx.op.dot2.f32", 54) };
        let params = vec![f32; 2 * x.len()];
        let f = self.dx.op(name, f32, &params, &[Attr::NoUnwind, Attr::ReadNone]);
        let args: Vec<Value> = x.iter().chain(y).copied().collect();
        let call = self.dx.call(f, opcode, &args);
        self.body.push(b, call, Some(f32))
    }

    /// `cross(a, b)`, in DXC's order of products.
    fn cross(&mut self, b: usize, a: V3, c: V3) -> V3 {
        let x1 = self.fmul(b, c[2], a[1]);
        let x2 = self.fmul(b, c[1], a[2]);
        let x = self.fsub(b, x1, x2);
        let y1 = self.fmul(b, c[0], a[2]);
        let y2 = self.fmul(b, c[2], a[0]);
        let y = self.fsub(b, y1, y2);
        let z1 = self.fmul(b, c[1], a[0]);
        let z2 = self.fmul(b, c[0], a[1]);
        let z = self.fsub(b, z1, z2);
        [x, y, z]
    }

    /// `tb_bvh_component(v, i)`: x for 0, y for 1, else z.
    fn component(&mut self, b: usize, v: V3, i: Value) -> Value {
        let (zero, one) = (self.dx.i32(0), self.dx.i32(1));
        let is_y = self.compare(b, Predicate::Eq, i, one);
        let yz = self.select_float(b, is_y, v[1], v[2]);
        let is_x = self.compare(b, Predicate::Eq, i, zero);
        self.select_float(b, is_x, v[0], yz)
    }

    fn floats(&mut self, b: usize, words: [Value; 3]) -> V3 {
        words.map(|w| self.as_float(b, w))
    }

    /// One node test (`tb_bvh_intersect`): the four words of its result.
    #[allow(clippy::too_many_arguments)]
    fn bvh_intersect(
        &mut self,
        b: usize,
        base: Value,
        flags: Value,
        mode: Value,
        pointer: Value,
        high: Value,
        extent: Value,
        origin: V3,
        direction: V3,
        inverse: V3,
    ) -> [Value; 4] {
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (seven, three, eight, six, twenty_nine) = (k(self, 7), k(self, 3), k(self, 8), k(self, 6), k(self, 29));
        let kind = self.bin(b, BinOp::And, pointer, seven);
        // address = (base << 8) + (((pointer >> 3) | (high << 29)) << 6)
        let shifted = self.bin(b, BinOp::LShr, pointer, three);
        let upper = self.bin(b, BinOp::Shl, high, twenty_nine);
        let index = self.bin(b, BinOp::Or, shifted, upper);
        let index = self.bin(b, BinOp::Shl, index, six);
        let start = self.bin(b, BinOp::Shl, base, eight);
        let address = self.bin(b, BinOp::Add, start, index);
        let heap = self.scene_buffer();
        let (four, five) = (k(self, 4), k(self, 5));
        let wide = self.compare(b, Predicate::Eq, kind, five);
        let zero = k(self, 0);
        let mut node = [zero; 32];
        for i in 0..16u32 {
            let at = k(self, 4 * i);
            let a = self.bin(b, BinOp::Add, address, at);
            node[i as usize] = self.raw_word(b, heap, a);
            let at = k(self, 64 + 4 * i);
            let a = self.bin(b, BinOp::Add, address, at);
            let w = self.raw_word(b, heap, a);
            node[16 + i as usize] = self.select(b, wide, w, zero);
        }
        let is_box16 = self.compare(b, Predicate::Eq, kind, four);
        let boxes = self.bvh_boxes(b, &node, is_box16, origin, inverse, extent, flags);
        let side = kind;
        let hit = self.paired_triangle(b, &node, side, origin, direction);
        // Return mode 1: the four raw values.
        let twenty_seven = k(self, 27);
        let m = self.bin(b, BinOp::LShr, mode, twenty_seven);
        let one = k(self, 1);
        let m = self.bin(b, BinOp::And, m, one);
        let raw = self.compare(b, Predicate::Ne, m, zero);
        // Return mode 0: the triangle ID and whether the ray hit within its extent.
        let t = self.fdiv(b, hit[0], hit[1]);
        let infinite = self.is_inf(b, hit[0]);
        let finite = self.not(b, infinite);
        let within = self.fcmp(b, Predicate::FOle, t, extent);
        let inside = self.both(b, finite, within);
        let inside = self.zext(b, inside);
        let id = self.bin(b, BinOp::Add, node[15], kind);
        let hit_bits = hit.map(|v| self.as_bits(b, v));
        let triangle = [hit_bits[0], hit_bits[1], id, inside];
        let none = k(self, u32::MAX);
        let one_k = k(self, 1);
        let is_triangle = self.compare(b, Predicate::Ule, kind, one_k);
        let is_box = self.either(b, is_box16, wide);
        // A box node gives its sorted children, a triangle node its hit, any
        // other type all ones.
        [0, 1, 2, 3].map(|c| {
            let tri = self.select(b, raw, hit_bits[c], triangle[c]);
            let tri = self.select(b, is_triangle, tri, none);
            self.select(b, is_box, boxes[c], tri)
        })
    }

    /// `tb_bvh_bound`.
    fn bound(&mut self, b: usize, node: &[Value; 32], child: u32, component: u32, box16: Value) -> Value {
        let wide = self.as_float(b, node[(4 + child * 6 + component) as usize]);
        let half = child * 6 + component;
        let pair = node[(4 + half / 2) as usize];
        let shift = self.dx.i32((half & 1) * 16);
        let bits = self.bin(b, BinOp::LShr, pair, shift);
        let narrow = self.half_to_f32(b, bits);
        self.select_float(b, box16, narrow, wide)
    }

    /// `tb_bvh_boxes`.
    #[allow(clippy::too_many_arguments)]
    fn bvh_boxes(
        &mut self,
        b: usize,
        node: &[Value; 32],
        box16: Value,
        origin: V3,
        inverse: V3,
        extent: Value,
        flags: Value,
    ) -> [Value; 4] {
        let none = self.dx.i32(u32::MAX);
        let (inf, minus_inf) = (self.fconst(0x7f80_0000), self.fconst(0xff80_0000));
        let mut child = [none; 4];
        let mut distance = [extent; 4];
        for i in 0..4u32 {
            let lower = [0, 1, 2].map(|c| self.bound(b, node, i, c, box16));
            let upper = [3, 4, 5].map(|c| self.bound(b, node, i, c, box16));
            let mut near = [extent; 3];
            let mut far = [extent; 3];
            for axis in 0..3 {
                let la = self.fsub(b, lower[axis], origin[axis]);
                let a = self.fmul(b, la, inverse[axis]);
                let ub = self.fsub(b, upper[axis], origin[axis]);
                let bb = self.fmul(b, ub, inverse[axis]);
                near[axis] = self.fmin(b, a, bb);
                far[axis] = self.fmax(b, a, bb);
            }
            // A parallel ray: the slab is everything or nothing.
            for axis in 0..3 {
                let parallel = self.is_inf(b, inverse[axis]);
                let above = self.fcmp(b, Predicate::FOge, origin[axis], lower[axis]);
                let below = self.fcmp(b, Predicate::FOle, origin[axis], upper[axis]);
                let inside = self.both(b, above, below);
                let n = self.select_float(b, inside, minus_inf, inf);
                let f = self.select_float(b, inside, inf, minus_inf);
                near[axis] = self.select_float(b, parallel, n, near[axis]);
                far[axis] = self.select_float(b, parallel, f, far[axis]);
            }
            let zero = self.fk(0.0);
            let n = self.fmax(b, near[1], near[2]);
            let n = self.fmax(b, near[0], n);
            let near_t = self.fmax(b, zero, n);
            let f = self.fmin(b, far[1], far[2]);
            let f = self.fmin(b, far[0], f);
            let far_t = self.fmin(b, extent, f);
            let hit = self.fcmp(b, Predicate::FOle, near_t, far_t);
            child[i as usize] = self.select(b, hit, node[i as usize], none);
            distance[i as usize] = near_t;
        }
        // The four-way network, when bit 31 of the flags asks for sorting.
        let thirty_one = self.dx.i32(31);
        let sort = self.bin(b, BinOp::LShr, flags, thirty_one);
        let zero = self.dx.i32(0);
        let sort = self.compare(b, Predicate::Ne, sort, zero);
        let (mut sorted, mut keys) = (child, distance);
        for (a, c) in [(0usize, 2usize), (1, 3), (0, 1), (2, 3), (1, 2)] {
            let empty = self.compare(b, Predicate::Eq, sorted[a], none);
            let present = self.compare(b, Predicate::Ne, sorted[c], none);
            let closer = self.fcmp(b, Predicate::FOlt, keys[c], keys[a]);
            let earlier = self.both(b, present, closer);
            let swap = self.either(b, empty, earlier);
            let (ca, cc) = (sorted[a], sorted[c]);
            sorted[a] = self.select(b, swap, cc, ca);
            sorted[c] = self.select(b, swap, ca, cc);
            let (ka, kc) = (keys[a], keys[c]);
            keys[a] = self.select_float(b, swap, kc, ka);
            keys[c] = self.select_float(b, swap, ka, kc);
        }
        [0, 1, 2, 3].map(|i| self.select(b, sort, sorted[i], child[i]))
    }

    /// `tb_bvh_edge_owned`.
    fn edge_owned(&mut self, b: usize, a: V3, c: V3, inside: V3, direction: V3, axis: Value) -> Value {
        let (one, two, three) = (self.dx.i32(1), self.dx.i32(2), self.dx.i32(3));
        let x = self.bin(b, BinOp::Add, axis, one);
        let x = self.urem(b, x, three);
        let y = self.bin(b, BinOp::Add, axis, two);
        let y = self.urem(b, y, three);
        let along = self.component(b, direction, axis);
        let dx = self.component(b, direction, x);
        let dy = self.component(b, direction, y);
        let slope = [self.fdiv(b, dx, along), self.fdiv(b, dy, along)];
        let project = |l: &mut Self, p: V3| {
            let s = l.component(b, p, axis);
            let px = l.component(b, p, x);
            let py = l.component(b, p, y);
            let tx = l.fmul(b, slope[0], s);
            let ty = l.fmul(b, slope[1], s);
            [l.fsub(b, px, tx), l.fsub(b, py, ty)]
        };
        let pa = project(self, a);
        let pb = project(self, c);
        let pc = project(self, inside);
        let edge = [self.fsub(b, pb[0], pa[0]), self.fsub(b, pb[1], pa[1])];
        let minus = self.negate(b, edge[1]);
        let inward = [minus, edge[0]];
        let to = [self.fsub(b, pc[0], pa[0]), self.fsub(b, pc[1], pa[1])];
        let d = self.dot(b, &inward, &to);
        let zero = self.fk(0.0);
        let flip = self.fcmp(b, Predicate::FOlt, d, zero);
        let nx = self.negate(b, inward[0]);
        let ny = self.negate(b, inward[1]);
        let ix = self.select_float(b, flip, nx, inward[0]);
        let iy = self.select_float(b, flip, ny, inward[1]);
        let positive = self.fcmp(b, Predicate::FOgt, ix, zero);
        let level = self.fcmp(b, Predicate::FOeq, ix, zero);
        let product = self.fmul(b, iy, along);
        let back = self.fcmp(b, Predicate::FOlt, product, zero);
        let tie = self.both(b, level, back);
        self.either(b, positive, tie)
    }

    /// `tb_bvh_triangle`: t numerator, determinant, and the two barycentric numerators.
    fn triangle(&mut self, b: usize, origin: V3, direction: V3, a: V3, bv: V3, c: V3) -> [Value; 4] {
        let edge1 = [0, 1, 2].map(|i| self.fsub(b, bv[i], a[i]));
        let edge2 = [0, 1, 2].map(|i| self.fsub(b, c[i], a[i]));
        let from = [0, 1, 2].map(|i| self.fsub(b, origin[i], a[i]));
        let p = self.cross(b, direction, edge2);
        let q = self.cross(b, from, edge1);
        let determinant = self.dot(b, &edge1, &p);
        let t_numerator = self.dot(b, &edge2, &q);
        let i_numerator = self.dot(b, &from, &p);
        let j_numerator = self.dot(b, &direction, &q);
        let zero = self.fk(0.0);
        let flat = self.fcmp(b, Predicate::FOeq, determinant, zero);
        let t = self.fdiv(b, t_numerator, determinant);
        let i = self.fdiv(b, i_numerator, determinant);
        let j = self.fdiv(b, j_numerator, determinant);
        let one = self.fk(1.0);
        let behind = self.fcmp(b, Predicate::FOlt, t, zero);
        let i_out = self.fcmp(b, Predicate::FOlt, i, zero);
        let j_out = self.fcmp(b, Predicate::FOlt, j, zero);
        let ij = self.fadd(b, i, j);
        let over = self.fcmp(b, Predicate::FOgt, ij, one);
        let mut missed = self.either(b, behind, i_out);
        missed = self.either(b, missed, j_out);
        missed = self.either(b, missed, over);
        let magnitude = direction.map(|d| self.unary(b, 6, d));
        // axis = x >= y && x >= z ? 0 : y >= z ? 1 : 2
        let xy = self.fcmp(b, Predicate::FOge, magnitude[0], magnitude[1]);
        let xz = self.fcmp(b, Predicate::FOge, magnitude[0], magnitude[2]);
        let x_axis = self.both(b, xy, xz);
        let yz = self.fcmp(b, Predicate::FOge, magnitude[1], magnitude[2]);
        let (k0, k1, k2) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(2));
        let rest = self.select(b, yz, k1, k2);
        let axis = self.select(b, x_axis, k0, rest);
        let longest = self.component(b, magnitude, axis);
        let moving = self.fcmp(b, Predicate::FOgt, longest, zero);
        let on_i = self.fcmp(b, Predicate::FOeq, i, zero);
        let owned_i = self.edge_owned(b, a, c, bv, direction, axis);
        let not_i = self.not(b, owned_i);
        let lose_i = self.both(b, on_i, not_i);
        let on_j = self.fcmp(b, Predicate::FOeq, j, zero);
        let owned_j = self.edge_owned(b, a, bv, c, direction, axis);
        let not_j = self.not(b, owned_j);
        let lose_j = self.both(b, on_j, not_j);
        let on_k = self.fcmp(b, Predicate::FOeq, ij, one);
        let owned_k = self.edge_owned(b, bv, c, a, direction, axis);
        let not_k = self.not(b, owned_k);
        let lose_k = self.both(b, on_k, not_k);
        let mut edges = self.either(b, lose_i, lose_j);
        edges = self.either(b, edges, lose_k);
        let edges = self.both(b, moving, edges);
        let missed = self.either(b, missed, edges);
        let det_bits = self.as_bits(b, determinant);
        let sign = self.dx.i32(0x8000_0000);
        let sign = self.bin(b, BinOp::And, det_bits, sign);
        let inf = self.dx.i32(0x7f80_0000);
        let signed_inf = self.bin(b, BinOp::Or, inf, sign);
        let signed_inf = self.as_float(b, signed_inf);
        let first = self.select_float(b, missed, signed_inf, t_numerator);
        let infinity = self.fconst(0x7f80_0000);
        let first = self.select_float(b, flat, infinity, first);
        let second = self.select_float(b, flat, zero, determinant);
        [first, second, i_numerator, j_numerator]
    }

    /// `tb_bvh_paired_triangle`: TRI0 or TRI1 of a paired leaf.
    fn paired_triangle(&mut self, b: usize, node: &[Value; 32], side: Value, origin: V3, direction: V3) -> [Value; 4] {
        let zero = self.dx.i32(0);
        let first = self.compare(b, Predicate::Eq, side, zero);
        let v0 = self.floats(b, [node[0], node[1], node[2]]);
        let v1 = self.floats(b, [node[3], node[4], node[5]]);
        let v3 = self.floats(b, [node[9], node[10], node[11]]);
        let a = [0, 1, 2].map(|i| self.select_float(b, first, v0[i], v1[i]));
        let bv = [0, 1, 2].map(|i| self.select_float(b, first, v1[i], v3[i]));
        let c = self.floats(b, [node[6], node[7], node[8]]);
        let mut result = self.triangle(b, origin, direction, a, bv, c);
        let eight = self.dx.i32(8);
        let shift = self.bin(b, BinOp::Mul, side, eight);
        let selector = self.masked_shift(b, BinOp::LShr, node[15], shift);
        let (ff, three, two) = (self.dx.i32(0xff), self.dx.i32(3), self.dx.i32(2));
        let selector = self.bin(b, BinOp::And, selector, ff);
        let yz = self.fsub(b, result[1], result[2]);
        let w = self.fsub(b, yz, result[3]);
        let bary = [w, result[2], result[3]];
        let lo = self.bin(b, BinOp::And, selector, three);
        let hi = self.bin(b, BinOp::LShr, selector, two);
        let hi = self.bin(b, BinOp::And, hi, three);
        result[2] = self.component(b, bary, lo);
        result[3] = self.component(b, bary, hi);
        result
    }

    /// The instruction (`bvh_node::emit`): the test in lanes in EXEC, then
    /// its four words into the destination.
    pub(super) fn bvh_node_test(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins: &Insn = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let w1 = ins.raw.get(1).copied().unwrap_or(0);
        if (w1 >> 30) & 1 != 0 {
            return Err(format!("direct: {m} with 16-bit ray operands not ported"));
        }
        let wide = m == "image_bvh64_intersect_ray";
        let n = ins.src.len();
        let vaddr = &ins.src[..n - 1];
        if vaddr.len() != if wide { 12 } else { 11 } || !vaddr.iter().all(|o| matches!(o, Opnd::Vgpr(_))) {
            return Err(format!("direct: {m} with unexpected operands"));
        }
        let Some(&Opnd::Sgpr(rsrc)) = ins.src.last() else { return Err("direct: bad BVH resource".into()) };
        if !matches!(self.res_of(i).as_ref().and_then(|r| r.first()), Some(Res::Raw(_, false))) {
            return Err(format!("direct: {m} on this resource not ported"));
        }
        let words: Vec<Value> = (0..4u8).map(|k| self.read(block, &Opnd::Sgpr(rsrc + k))).collect::<Result<_, _>>()?;
        let v: Vec<Value> = vaddr.iter().map(|o| self.read(block, o)).collect::<Result<_, _>>()?;
        let zero = self.dx.i32(0);
        let (pointer, high, rest) = if wide { (v[0], v[1], &v[2..]) } else { (v[0], zero, &v[1..]) };
        let Some(&Opnd::Vgpr(dst)) = ins.dst.first() else { return Err("direct: bad BVH destination".into()) };
        let outs: Vec<Opnd> = (0..4).map(|_| self.temporary()).collect();
        for o in &outs {
            self.write_scalar(block, o, zero)?;
        }
        let active = self.active(block);
        let block = self.when(block, active, |l, b| {
            let extent = l.as_float(b, rest[0]);
            let origin = l.floats(b, [rest[1], rest[2], rest[3]]);
            let direction = l.floats(b, [rest[4], rest[5], rest[6]]);
            let inverse = l.floats(b, [rest[7], rest[8], rest[9]]);
            let result =
                l.bvh_intersect(b, words[0], words[1], words[3], pointer, high, extent, origin, direction, inverse);
            for (o, r) in outs.iter().zip(result) {
                l.write_scalar(b, o, r)?;
            }
            Ok(b)
        })?;
        for (k, o) in (0u8..).zip(&outs) {
            let value = self.read(block, o)?;
            self.write_vector(block, &Opnd::Vgpr(dst.checked_add(k).ok_or("direct: data past v255")?), value)?;
        }
        Ok(block)
    }
}
