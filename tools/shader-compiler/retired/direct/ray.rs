//! A title BVH walk the analysis recognised as one inline ray query
//! (`ray_query::emit`): `TraceRayInline` on the scene's acceleration
//! structure, `Proceed` until done (aborting a runaway walk), and the
//! committed triangle hit's distance, barycentrics, facing and indices in the
//! registers the walk would have left them in.
use super::Lowering;
use super::dx::{Kind, Resource};
use super::ir::Reg;
use crate::hlsl::ray_query::{AttrKind, CullMode, QueryKind};
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Value};

/// D3D ray flags.
const FORCE_OPAQUE: u32 = 0x1;
const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
const CULL_NON_OPAQUE: u32 = 0x80;
const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
/// `COMMITTED_TRIANGLE_HIT`.
const TRIANGLE_HIT: u32 = 1;
/// Proceed rounds before a walk is aborted.
const ROUNDS: u32 = 65536;

/// The `rayQuery_StateScalar` opcode that reads a committed attribute.
fn attribute_opcode(kind: AttrKind) -> u32 {
    match kind {
        AttrKind::InstanceIndex => 207,
        AttrKind::InstanceID => 208,
        AttrKind::GeometryIndexShl8 => 209,
        AttrKind::PrimitiveIndex => 210,
        AttrKind::InstanceContribution => 215,
    }
}

impl Lowering<'_, '_> {
    /// The register an attribute of query `query` is kept in (`attr_var`).
    fn ray_attribute(&mut self, query: usize, kind: AttrKind) -> Opnd {
        if let Some(&reg) = self.ray_attributes.get(&(query, kind)) {
            return reg;
        }
        let reg = self.temporary();
        self.ray_attributes.insert((query, kind), reg);
        reg
    }

    /// `tb_bvh64_ray_attr`: a committed attribute the code after the walk reads.
    pub(super) fn ray_attribute_read(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let attr = *self.em.ray_query_attrs.get(&ins.offset).ok_or("direct: ray query attribute without its query")?;
        let reg = self.ray_attribute(attr.query_offset, attr.kind);
        let mut value = self.read(block, &reg)?;
        if attr.kind == AttrKind::GeometryIndexShl8 {
            let eight = self.dx.i32(8);
            value = self.bin(block, BinOp::Shl, value, eight);
        }
        self.write_vector(block, &Opnd::Vgpr(attr.dst), value)?;
        Ok(block)
    }

    /// A float source of the query (`operand_expr`).
    fn ray_operand(&mut self, block: usize, o: Opnd) -> Result<Value, String> {
        Ok(match o {
            Opnd::ConstInt(0) => self.fconst(0),
            Opnd::ConstF32(f) => self.fconst(f.to_bits()),
            Opnd::Literal(bits) => self.fconst(bits),
            Opnd::Vgpr(_) | Opnd::Sgpr(_) => {
                let bits = self.read(block, &o)?;
                self.as_float(block, bits)
            }
            other @ (Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_)) => return Err(format!("direct: ray query TMin operand {other:?}")),
        })
    }

    /// `tb_scarlett_ray_query` (`scarlett_rays::emit`): the title's shadow
    /// walk as one query, `tbScarlettNearest` when it keeps the distance,
    /// else `tbScarlettOccluded`; neither tests a mask or culls.
    pub(super) fn scarlett_query(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let em = self.em;
        let (Some(&Opnd::Vgpr(hit)), Some(&Opnd::Sgpr(table)), Some(&Opnd::Literal(offset))) =
            (ins.dst.first(), ins.src.get(8), ins.src.get(9))
        else {
            return Err("direct: scarlett ray query operands".into());
        };
        let vgpr = |n: usize| match ins.src.get(n) {
            Some(&Opnd::Vgpr(r)) => Ok(r),
            _ => Err("direct: scarlett ray query operand".to_string()),
        };
        let regs: Vec<u8> = (0..7).map(vgpr).collect::<Result<_, _>>()?;
        let (kind, register, space) = em.table_binding_space(table, offset, 32)?;
        let scene = (kind == Some(0))
            .then(|| crate::hlsl::scarlett_rays::scene_index(em.ex, space, register))
            .flatten()
            .ok_or("direct: scarlett ray query without its acceleration structure")?;
        let distance = match ins.dst.get(1) {
            Some(&Opnd::Vgpr(d)) => Some(d),
            _ => None,
        };
        let mut flags = FORCE_OPAQUE | SKIP_PROCEDURAL_PRIMITIVES;
        if distance.is_none() {
            flags |= ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
        let register = u32::try_from(scene).map_err(|_| "direct: scene index")?;
        let structure = self.handle(Resource { kind: Kind::Scene, register, space: 900 });
        self.dx.uses_ray_queries();
        let min = match ins.src.get(7) {
            Some(&Opnd::Vgpr(r)) => Some(r),
            _ => None,
        };
        let active = self.active(block);
        self.when(block, active, |l, b| {
            let float = |l: &mut Self, r: u8| -> Result<Value, String> {
                let bits = l.read(b, &Opnd::Vgpr(r))?;
                Ok(l.as_float(b, bits))
            };
            let mut v = Vec::new();
            for &r in &regs {
                v.push(float(l, r)?);
            }
            let near = match min {
                Some(r) => float(l, r)?,
                None => l.fconst(0),
            };
            let far = v[6];
            // if (!(farT > nearT) || !(nearT >= 0.0)) the walk finds nothing.
            let ahead = l.fcompare(b, Predicate::FOgt, far, near);
            let zero = l.fconst(0);
            let forward = l.fcompare(b, Predicate::FOge, near, zero);
            let valid = l.both(b, ahead, forward);
            if distance.is_none() {
                let none = l.dx.i32(0);
                l.write_vector(b, &Opnd::Vgpr(hit), none)?;
            }
            l.when(b, valid, |l, b| {
                let (i1, i32, f32, void, handle) = (l.dx.t.i1, l.dx.t.i32, l.dx.t.f32, l.dx.t.void, l.dx.t.handle);
                let allocate = l.dx.op("dx.op.allocateRayQuery", i32, &[i32], &[Attr::NoUnwind]);
                let constant_flags = l.dx.i32(flags);
                let call = l.dx.call(allocate, 178, &[constant_flags]);
                let rq = l.body.push(b, call, Some(i32));
                let trace = l.dx.op(
                    "dx.op.rayQuery_TraceRayInline",
                    void,
                    &[i32, handle, i32, i32, f32, f32, f32, f32, f32, f32, f32, f32],
                    &[Attr::NoUnwind],
                );
                let (none, mask) = (l.dx.i32(0), l.dx.i32(0xff));
                let call =
                    l.dx.call(trace, 179, &[rq, structure, none, mask, v[0], v[1], v[2], near, v[3], v[4], v[5], far]);
                l.body.push(b, call, Some(void));
                let proceed = l.dx.op("dx.op.rayQuery_Proceed.i1", i1, &[i32], &[Attr::NoUnwind]);
                let call = l.dx.call(proceed, 180, &[rq]);
                l.body.push(b, call, Some(i1));
                let scalar_i32 =
                    l.dx.op("dx.op.rayQuery_StateScalar.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadOnly]);
                let call = l.dx.call(scalar_i32, 184, &[rq]);
                let status = l.body.push(b, call, Some(i32));
                let triangle = l.dx.i32(TRIANGLE_HIT);
                let found = l.compare(b, Predicate::Eq, status, triangle);
                let Some(d) = distance else {
                    let one = l.dx.i32(1);
                    let flag = l.select(b, found, one, none);
                    l.write_vector(b, &Opnd::Vgpr(hit), flag)?;
                    return Ok(b);
                };
                l.when(b, found, |l, b| {
                    let scalar_f32 =
                        l.dx.op("dx.op.rayQuery_StateScalar.f32", f32, &[i32], &[Attr::NoUnwind, Attr::ReadOnly]);
                    let call = l.dx.call(scalar_f32, 200, &[rq]);
                    let t = l.body.push(b, call, Some(f32));
                    let t = l.as_bits(b, t);
                    let one = l.dx.i32(1);
                    l.write_vector(b, &Opnd::Vgpr(hit), one)?;
                    l.write_vector(b, &Opnd::Vgpr(d), t)?;
                    Ok(b)
                })
            })
        })
    }

    /// `tb_bvh64_ray_query`.
    pub(super) fn ray_query(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let em = self.em;
        let q = em.ray_queries.get(&ins.offset).ok_or("direct: ray query without its walk")?;
        let scene = *em.ray_query_scenes.get(&ins.offset).ok_or("direct: ray query with an unresolved scene")?;
        for &kind in &q.attrs {
            self.ray_attribute(q.entry_offset, kind);
        }
        let mut flags = SKIP_PROCEDURAL_PRIMITIVES | if q.cull_non_opaque { CULL_NON_OPAQUE } else { FORCE_OPAQUE };
        if matches!(q.kind, QueryKind::FirstHit { .. }) {
            flags |= ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
        flags |= match q.cull {
            CullMode::None => 0,
            CullMode::Back => CULL_BACK_FACING_TRIANGLES,
            CullMode::Front => CULL_FRONT_FACING_TRIANGLES,
        };
        let register = u32::try_from(scene).map_err(|_| "direct: scene index")?;
        let structure = self.handle(Resource { kind: Kind::Scene, register, space: 900 });
        self.dx.uses_ray_queries();
        let active = self.active(block);
        self.when(block, active, |l, b| {
            if let Some(incomplete) = q.incomplete {
                let zero = l.dx.i32(0);
                l.body.write(l.vreg(incomplete), b, zero);
            }
            let tmin = l.ray_operand(b, q.tmin)?;
            let zero = l.fconst(0);
            let tmin = l.binary(b, 35, zero, tmin);
            let tmax_bits = l.body.read(l.vreg(q.tmax), b);
            let tmax = l.as_float(b, tmax_bits);
            let ahead = l.compare(b, Predicate::FOgt, tmax, tmin);
            l.when(b, ahead, |l, b| l.trace(b, q, structure, flags, tmin, tmax))
        })
    }

    /// The query itself, where tMax is past tMin.
    fn trace(
        &mut self,
        block: usize,
        q: &crate::hlsl::ray_query::InlineQuery,
        structure: Value,
        flags: u32,
        tmin: Value,
        tmax: Value,
    ) -> Result<usize, String> {
        let (i1, i8, i32, f32, void, handle) =
            (self.dx.t.i1, self.dx.t.i8, self.dx.t.i32, self.dx.t.f32, self.dx.t.void, self.dx.t.handle);
        let allocate = self.dx.op("dx.op.allocateRayQuery", i32, &[i32], &[Attr::NoUnwind]);
        let constant_flags = self.dx.i32(flags);
        let call = self.dx.call(allocate, 178, &[constant_flags]);
        let rq = self.body.push(block, call, Some(i32));
        let mut origin = Vec::new();
        for reg in q.origin {
            let bits = self.body.read(self.vreg(reg), block);
            origin.push(self.as_float(block, bits));
        }
        let mut direction = Vec::new();
        for reg in q.direction {
            let bits = self.body.read(self.vreg(reg), block);
            direction.push(self.as_float(block, bits));
        }
        let mask = match q.instance_mask {
            Opnd::Literal(m) => self.dx.i32(m),
            Opnd::Sgpr(s) => {
                let v = self.body.read(Reg::S(s), block);
                let ff = self.dx.i32(0xff);
                self.bin(block, BinOp::And, v, ff)
            }
            other @ (Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_)) => return Err(format!("direct: ray query instance mask operand {other:?}")),
        };
        let trace = self.dx.op(
            "dx.op.rayQuery_TraceRayInline",
            void,
            &[i32, handle, i32, i32, f32, f32, f32, f32, f32, f32, f32, f32],
            &[Attr::NoUnwind],
        );
        let none = self.dx.i32(0);
        let call = self.dx.call(
            trace,
            179,
            &[
                rq,
                structure,
                none,
                mask,
                origin[0],
                origin[1],
                origin[2],
                tmin,
                direction[0],
                direction[1],
                direction[2],
                tmax,
            ],
        );
        self.body.push(block, call, Some(void));
        // while (Proceed()) { if (++rounds >= 65536) Abort(); }
        let rounds = self.temporary();
        let zero = self.dx.i32(0);
        self.write_scalar(block, &rounds, zero)?;
        let (head, step, after) = (self.body.add_block(), self.body.add_block(), self.body.add_block());
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        self.body.push(block, Instruction::Branch(to(head)), None);
        self.body.add_edge(block, head);
        let proceed = self.dx.op("dx.op.rayQuery_Proceed.i1", i1, &[i32], &[Attr::NoUnwind]);
        let call = self.dx.call(proceed, 180, &[rq]);
        let more = self.body.push(head, call, Some(i1));
        self.body.push(head, Instruction::CondBranch(more, to(step), to(after)), None);
        self.body.add_edge(head, step);
        self.body.add_edge(head, after);
        self.body.seal(step);
        let count = self.read(step, &rounds)?;
        let one = self.dx.i32(1);
        let count = self.bin(step, BinOp::Add, count, one);
        self.write_scalar(step, &rounds, count)?;
        let limit = self.dx.i32(ROUNDS);
        let spent = self.compare(step, Predicate::Uge, count, limit);
        let end = self.when(step, spent, |l, b| {
            let abort = l.dx.op("dx.op.rayQuery_Abort", void, &[i32], &[Attr::NoUnwind]);
            let call = l.dx.call(abort, 181, &[rq]);
            l.body.push(b, call, Some(void));
            Ok(b)
        })?;
        self.body.push(end, Instruction::Branch(to(head)), None);
        self.body.add_edge(end, head);
        self.body.seal(head);
        self.body.seal(after);
        let block = after;
        let scalar_i32 = self.dx.op("dx.op.rayQuery_StateScalar.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(scalar_i32, 184, &[rq]);
        let status = self.body.push(block, call, Some(i32));
        let hit = self.dx.i32(TRIANGLE_HIT);
        let hit = self.compare(block, Predicate::Eq, status, hit);
        self.when(block, hit, |l, b| {
            let scalar_f32 = l.dx.op("dx.op.rayQuery_StateScalar.f32", f32, &[i32], &[Attr::NoUnwind, Attr::ReadOnly]);
            let call = l.dx.call(scalar_f32, 200, &[rq]);
            let t = l.body.push(b, call, Some(f32));
            let t = l.as_bits(b, t);
            l.body.write(l.vreg(q.tmax), b, t);
            let nodes = match &q.kind {
                QueryKind::FirstHit { committed_nodes } => committed_nodes,
                QueryKind::ClosestHit { bary_x, bary_y, front_face, committed_nodes } => {
                    for (k, reg) in [(0, bary_x), (1, bary_y)] {
                        if let Some(reg) = reg {
                            let vector = l.dx.op(
                                "dx.op.rayQuery_StateVector.f32",
                                f32,
                                &[i32, i8],
                                &[Attr::NoUnwind, Attr::ReadOnly],
                            );
                            let component = l.dx.int(i8, k);
                            let call = l.dx.call(vector, 194, &[rq, component]);
                            let v = l.body.push(b, call, Some(f32));
                            let v = l.as_bits(b, v);
                            l.body.write(l.vreg(*reg), b, v);
                        }
                    }
                    if let Some(reg) = front_face {
                        let scalar_i1 =
                            l.dx.op("dx.op.rayQuery_StateScalar.i1", i1, &[i32], &[Attr::NoUnwind, Attr::ReadOnly]);
                        let call = l.dx.call(scalar_i1, 192, &[rq]);
                        let front = l.body.push(b, call, Some(i1));
                        let (yes, no) = (l.dx.i32(254), l.dx.i32(255));
                        let v = l.select(b, front, yes, no);
                        l.body.write(l.vreg(*reg), b, v);
                    }
                    committed_nodes
                }
            };
            for &n in nodes {
                let one = l.dx.i32(1);
                l.body.write(l.vreg(n), b, one);
            }
            for &kind in &q.attrs {
                let call = l.dx.call(scalar_i32, attribute_opcode(kind), &[rq]);
                let v = l.body.push(b, call, Some(i32));
                let reg = l.ray_attribute(q.entry_offset, kind);
                l.write_scalar(b, &reg, v)?;
            }
            Ok(b)
        })
    }
}
