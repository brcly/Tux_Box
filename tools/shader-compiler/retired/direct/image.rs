//! Texel loads and stores on bound textures (`emit_mimg`): `image_load`,
//! `image_load_mip` and `image_store`, with the views the HLSL declares
//! (`tex{slot}`, `uav{slot}`).
use super::Lowering;
use super::dx::{Kind, Resource};
use super::ir::Reg;
use crate::hlsl::Res;
use crate::rdna2::Opnd;
use tuxbox_dxil::module::{Attr, BinOp, Cast, Instruction, Predicate, Value};

impl Lowering<'_, '_> {
    /// A raster offset literal must reach the sample in every lane that uses it.
    /// The nearest write in byte order can be bypassed by a branch, or can
    /// cover a different set of lanes from the later sample.
    fn texel_offset(&self, i: usize, reg: u8) -> Option<u32> {
        let em = self.em;
        let value = em.const_vgpr(i, reg)?;
        if em.ex.stage == crate::Stage::Compute {
            return Some(value);
        }
        let writer = em.insns[..i].iter().rposition(|op| {
            op.dst.iter().any(|d| {
                let Opnd::Vgpr(n) = *d else { return false };
                reg.checked_sub(n).is_some_and(|k| u16::from(k) < crate::hlsl::heap_offsets::result_words(op))
            })
        })?;
        let mov = &em.insns[writer];
        if mov.mnemonic != "v_mov_b32"
            || mov.enc != crate::rdna2::Enc::Vop1
            || mov.op != 1
            || mov.dst != [Opnd::Vgpr(reg)]
            || mov.aux.sdwa.is_some()
            || em.insns[writer + 1..i].iter().any(|op| {
                // An intersection with the current EXEC only removes lanes.
                op.dst.contains(&Opnd::ExecLo)
                    && !(matches!(op.mnemonic.as_str(), "s_and_b32" | "s_and_b64") && op.src.contains(&Opnd::ExecLo))
            })
        {
            return None;
        }
        let bypass = em.insns[..writer].iter().any(|op| {
            if !op.mnemonic.starts_with("s_cbranch_") && op.mnemonic != "s_branch" {
                return false;
            }
            let target = op.pc() + 4 + 4 * op.aux.imm;
            mov.pc() < target && target <= em.insns[i].pc()
        });
        (!bypass).then_some(value)
    }

    /// The handle of image `slot` as the HLSL declares it, and its DXIL
    /// component type.
    pub(super) fn image_handle(&mut self, slot: u32, uav: bool, dim: u32) -> Result<(Value, u8), String> {
        let shape = match dim {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 5,
            4 => 6,
            5 => 7,
            6 => 3,
            _ => return Err(format!("direct: image dim {dim} not ported")),
        };
        let (component, count) = if let Some((_, component)) = self.em.bound_store.filter(|(s, _)| uav && *s == slot) {
            (
                match component {
                    tuxbox_dxbc::store_view::Component::Uint => 5,
                    tuxbox_dxbc::store_view::Component::Sint => 4,
                    tuxbox_dxbc::store_view::Component::Float => 9,
                },
                1,
            )
        } else if uav && self.em.uav_uint.contains(&slot) {
            (5, 1)
        } else {
            match self.em.img_ty.get(&(uav, slot)) {
                Some(2) => (4, 4),
                Some(_) => (5, 4),
                None => (9, 4),
            }
        };
        let kind = u32::from(uav);
        let register = self.em.register_of(kind, slot);
        let space = self.em.binding_spaces.get(&(kind, slot)).copied().unwrap_or(0);
        Ok((self.handle(Resource { kind: Kind::Typed { uav, shape, component, count }, register, space }), component))
    }

    /// A two-word texel of a visibility image that 64-bit atomics address
    /// (`emit_wide_image`): `image_load` reads both words, `image_atomic_umax`
    /// with DMASK 3 is one 64-bit maximum. The UAV holds 32-bit words.
    fn wide_image(&mut self, ins: &crate::rdna2::Insn, block: usize, slot: u32, dim: u32) -> Result<usize, String> {
        let load = ins.mnemonic == "image_load";
        let [a, a1] = if load {
            let Some(Opnd::Vgpr(a)) = ins.src.first().copied() else {
                return Err("direct: invalid image coordinates".into());
            };
            if !crate::hlsl::wide_texel_load(ins) {
                return Err("direct: unsupported 64-bit image access flags".into());
            }
            [a, a.checked_add(1).ok_or("direct: coordinate past v255")?]
        } else {
            crate::hlsl::wide_atomic_coordinates(ins).map_err(|e| format!("direct: {e}"))?
        };
        let (Some(Opnd::Vgpr(d)), 1) = (ins.dst.first().copied(), dim) else {
            return Err("direct: wide visibility image access not ported".into());
        };
        let d1 = d.checked_add(1).ok_or("direct: data past v255")?;
        let register = self.em.register_of(1, slot);
        let space = self.em.binding_spaces.get(&(1, slot)).copied().unwrap_or(0);
        let resource = Resource { kind: Kind::Typed { uav: true, shape: 2, component: 5, count: 1 }, register, space };
        let handle = self.handle(resource);
        self.dx.uses_typed_int64_atomics(register, space);
        let active = self.active(block);
        self.when(block, active, |l, b| {
            let (x, y) = (l.read(b, &Opnd::Vgpr(a))?, l.read(b, &Opnd::Vgpr(a1))?);
            let (i32, i64, handle_ty) = (l.dx.t.i32, l.dx.t.i64, l.dx.t.handle);
            let undef = l.dx.undef(i32);
            if load {
                let ret = l.dx.t.ret_i32;
                let f = l.dx.op(
                    "dx.op.textureLoad.i32",
                    ret,
                    &[handle_ty, i32, i32, i32, i32, i32, i32, i32],
                    &[Attr::NoUnwind, Attr::ReadOnly],
                );
                let call = l.dx.call(f, 66, &[handle, undef, x, y, undef, undef, undef, undef]);
                let loaded = l.body.push(b, call, Some(ret));
                for (k, reg) in [(0, d), (1, d1)] {
                    let word = l.body.push(b, Instruction::ExtractValue(loaded, vec![k]), Some(i32));
                    l.write_vector(b, &Opnd::Vgpr(reg), word)?;
                }
            } else {
                let (low, high) = (l.read(b, &Opnd::Vgpr(d))?, l.read(b, &Opnd::Vgpr(d1))?);
                let value = l.wide(b, low, high);
                let f = l.dx.op("dx.op.atomicBinOp.i64", i64, &[handle_ty, i32, i32, i32, i32, i64], &[Attr::NoUnwind]);
                let umax = l.dx.i32(7);
                let call = l.dx.call(f, 78, &[handle, umax, x, y, undef, value]);
                l.body.push(b, call, Some(i64));
            }
            Ok(b)
        })
    }

    /// An MIMG texel load or store.
    pub(super) fn image(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        if m.starts_with("image_sample")
            || m.starts_with("image_gather")
            || m == "image_get_lod" && em.ex.stage == crate::Stage::Pixel
        {
            return self.sample(i, block);
        }
        if m == "image_get_resinfo" {
            return self.resource_info(i, block);
        }
        if matches!(ins.op, 230 | 231) {
            return self.bvh_node_test(i, block);
        }
        if let (Some(&Res::HeapTexture(src, dim)), "image_load" | "image_load_mip") =
            (self.res_of(i).as_ref().and_then(|v| v.first()), m)
        {
            return self.heap_texel_load(i, block, src, dim);
        }
        if let (Some(&Res::HeapTexture(src, dim)), "image_store") = (self.res_of(i).as_ref().and_then(|v| v.first()), m)
        {
            return self.heap_texel_store(i, block, src, dim);
        }
        let (slot, dim, uav) = match self.res_of(i).as_ref().and_then(|v| v.first()) {
            Some(Res::Tex(t, d)) => (*t, *d, false),
            Some(Res::Uav(t, d)) => (*t, *d, true),
            _ => return Err(format!("direct: {m} on this resource not ported")),
        };
        let atomic = m.starts_with("image_atomic_");
        if !atomic && !matches!(m, "image_load" | "image_load_mip" | "image_store") {
            return Err(format!("direct: {m} not ported"));
        }
        let w0 = ins.raw.first().copied().unwrap_or(0);
        let w1 = ins.raw.get(1).copied().unwrap_or(0);
        let (a16, d16) = ((w1 >> 30) & 1 != 0, (w1 >> 31) & 1 != 0);
        // D16 is ported for loads of float and integer-typed images (`write_d16`,
        // `write_integer_d16`).
        if (w0 >> 16) & 3 != 0
            || (d16 && (!matches!(m, "image_load" | "image_load_mip") || (uav && em.uav_uint.contains(&slot))))
        {
            return Err(format!("direct: {m} with TFE, LWE or D16 not ported"));
        }
        if uav && em.wide_visibility_uavs.contains(&slot) {
            return self.wide_image(ins, block, slot, dim);
        }
        let ncoord: usize = match dim {
            0 => 1,
            1 | 4 | 6 => 2,
            2 | 5 => 3,
            _ => return Err(format!("direct: image dim {dim} not ported for load/store")),
        };
        let nsa = usize::try_from(ins.aux.imm2).map_err(|_| "direct: bad NSA count")?;
        let Opnd::Vgpr(vaddr) = ins.src[0] else { return Err("direct: bad vaddr".into()) };
        // Integer address `k`: a dword, or with A16 a 16-bit uint, two per VGPR.
        let addr = |l: &mut Self, k: usize| -> Result<Value, String> {
            let at = if a16 { k / 2 } else { k };
            let o = if nsa > 0 {
                *ins.src.get(at).ok_or("direct: missing image address")?
            } else {
                Opnd::Vgpr(
                    vaddr
                        .checked_add(u8::try_from(at).map_err(|_| "direct: address count")?)
                        .ok_or("direct: address past v255")?,
                )
            };
            let v = l.read(block, &o)?;
            if !a16 {
                return Ok(v);
            }
            let (shift, mask) = (l.dx.i32(16 * u32::try_from(k % 2).expect("0 or 1")), l.dx.i32(0xffff));
            let v = l.bin(block, BinOp::LShr, v, shift);
            Ok(l.bin(block, BinOp::And, v, mask))
        };
        let mut coords = Vec::new();
        for k in 0..ncoord {
            coords.push(addr(self, k)?);
        }
        let i32 = self.dx.t.i32;
        let undef = self.dx.undef(i32);
        coords.resize(3, undef);
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: bad vdata".into()) };
        let as_uint = uav && em.uav_uint.contains(&slot);
        let ity = em.img_ty.get(&(uav, slot)).copied();
        let mask = ins.aux.mask;
        if atomic {
            // `emit_uint_image_atomic` on a one-word uint UAV texel.
            let cmpswap = m == "image_atomic_cmpswap";
            if !uav || !as_uint || dim == 6 || mask != if cmpswap { 3 } else { 1 } {
                return Err(format!("direct: {m} in this form not ported"));
            }
            // DXIL `AtomicBinOpCode`; a signed extremum is the HLSL's
            // compare-exchange loop's result too.
            let op = match m {
                "image_atomic_add" | "image_atomic_sub" => Some(0),
                "image_atomic_and" => Some(1),
                "image_atomic_or" => Some(2),
                "image_atomic_xor" => Some(3),
                "image_atomic_smin" => Some(4),
                "image_atomic_smax" => Some(5),
                "image_atomic_umin" => Some(6),
                "image_atomic_umax" => Some(7),
                "image_atomic_swap" => Some(8),
                "image_atomic_cmpswap" => None,
                _ => return Err(format!("direct: {m} not ported")),
            };
            let handle = self.image_handle(slot, true, dim)?.0;
            let mut value = self.read(block, &Opnd::Vgpr(vd))?;
            if m == "image_atomic_sub" {
                let zero = self.dx.i32(0);
                value = self.bin(block, BinOp::Sub, zero, value);
            }
            let compare = if cmpswap {
                Some(self.read(block, &Opnd::Vgpr(vd.checked_add(1).ok_or("direct: data past v255")?))?)
            } else {
                None
            };
            let old = self.temporary();
            let zero = self.dx.i32(0);
            self.write_scalar(block, &old, zero)?;
            let handle_ty = self.dx.t.handle;
            let block = self.in_exec_then(block, |l, b| {
                let call = match (op, compare) {
                    (Some(code), _) => {
                        let f = l.dx.op(
                            "dx.op.atomicBinOp.i32",
                            i32,
                            &[handle_ty, i32, i32, i32, i32, i32],
                            &[Attr::NoUnwind],
                        );
                        let code = l.dx.i32(code);
                        l.dx.call(f, 78, &[handle, code, coords[0], coords[1], coords[2], value])
                    }
                    (None, Some(cmp)) => {
                        let f = l.dx.op(
                            "dx.op.atomicCompareExchange.i32",
                            i32,
                            &[handle_ty, i32, i32, i32, i32, i32],
                            &[Attr::NoUnwind],
                        );
                        l.dx.call(f, 79, &[handle, coords[0], coords[1], coords[2], cmp, value])
                    }
                    (None, None) => unreachable!("compare-exchange has its compare value"),
                };
                let result = l.body.push(b, call, Some(i32));
                l.write_scalar(b, &old, result)?;
                Ok(b)
            })?;
            if ins.raw[0] & (1 << 13) != 0 {
                let previous = self.read(block, &old)?;
                self.write_vector(block, &Opnd::Vgpr(vd), previous)?;
            }
            return Ok(block);
        }
        let (handle, component) = self.image_handle(slot, uav, dim)?;
        let float = component == 9;
        let store = m == "image_store";
        if store {
            if !uav {
                return Err("direct: image_store to a read-only image".into());
            }
            let zero = if float { self.fconst(0) } else { self.dx.i32(0) };
            let mut values = [zero; 4];
            if em.bound_store.is_some_and(|(s, _)| s == slot) {
                if mask & 1 == 0 || dim != 2 || d16 {
                    return Err("direct: bound store view requires a scalar 3D store".into());
                }
                let bits = self.body.read(self.vreg(vd), block);
                values = [if float { self.as_float(block, bits) } else { bits }; 4];
            } else if as_uint {
                values = [self.body.read(self.vreg(vd), block); 4];
            } else {
                let mut n = 0u8;
                for ch in 0..4 {
                    if (mask >> ch) & 1 != 0 {
                        let bits = self.body.read(self.vreg(vd.checked_add(n).ok_or("direct: data past v255")?), block);
                        values[ch] = if float { self.as_float(block, bits) } else { bits };
                        n += 1;
                    }
                }
            }
            let (void, handle_ty, i8) = (self.dx.t.void, self.dx.t.handle, self.dx.t.i8);
            let ty = if float { self.dx.t.f32 } else { i32 };
            let name = if float { "dx.op.textureStore.f32" } else { "dx.op.textureStore.i32" };
            let f = self.dx.op(name, void, &[handle_ty, i32, i32, i32, ty, ty, ty, ty, i8], &[Attr::NoUnwind]);
            let write_mask = self.dx.int(i8, 15);
            let call = self.dx.call(
                f,
                67,
                &[handle, coords[0], coords[1], coords[2], values[0], values[1], values[2], values[3], write_mask],
            );
            return self.in_exec(block, |l, inside| {
                l.body.push(inside, call, Some(void));
                Ok(())
            });
        }
        // The mip level or sample index, after the coordinates.
        let first = if dim == 6 {
            if uav {
                return Err("direct: multisampled UAV load not ported".into());
            }
            addr(self, ncoord)?
        } else if uav {
            if m == "image_load_mip" {
                return Err("direct: image_load_mip on a UAV not ported".into());
            }
            undef
        } else if m == "image_load_mip" {
            addr(self, ncoord)?
        } else {
            self.dx.i32(0)
        };
        // A lane outside EXEC reads nothing; the atomic view's read is not
        // guarded in the HLSL, and reads in every lane.
        let (first, coords) = if as_uint {
            (first, coords)
        } else {
            let active = self.active(block);
            let zero = self.dx.i32(0);
            let guard = |l: &mut Self, v: Value| if v == undef { v } else { l.select(block, active, v, zero) };
            let c: Vec<Value> = coords.iter().map(|&v| guard(self, v)).collect();
            (guard(self, first), c)
        };
        let (ret, handle_ty) = (if float { self.dx.t.ret_f32 } else { self.dx.t.ret_i32 }, self.dx.t.handle);
        let name = if float { "dx.op.textureLoad.f32" } else { "dx.op.textureLoad.i32" };
        let f =
            self.dx.op(name, ret, &[handle_ty, i32, i32, i32, i32, i32, i32, i32], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(f, 66, &[handle, first, coords[0], coords[1], coords[2], undef, undef, undef]);
        let loaded = self.body.push(block, call, Some(ret));
        if uav && !as_uint {
            self.dx.loads_typed_uav();
        }
        let ty = if float { self.dx.t.f32 } else { i32 };
        if d16 {
            let chans: Vec<Value> = (0..4u32)
                .filter(|ch| (mask >> ch) & 1 != 0)
                .map(|ch| self.body.push(block, Instruction::ExtractValue(loaded, vec![ch]), Some(ty)))
                .collect();
            return match ity {
                Some(t) if !float => self.write_integer_d16(block, vd, &chans, t == 2),
                _ => self.write_d16(block, vd, &chans),
            };
        }
        let mut n = 0u8;
        for ch in 0..4u32 {
            if (mask >> ch) & 1 == 0 {
                continue;
            }
            let value = if as_uint && ch > 0 {
                self.dx.i32(0)
            } else {
                let v = self.body.push(block, Instruction::ExtractValue(loaded, vec![ch]), Some(ty));
                if float { self.as_bits(block, v) } else { v }
            };
            self.write_vector(block, &Opnd::Vgpr(vd.checked_add(n).ok_or("direct: data past v255")?), value)?;
            n += 1;
        }
        Ok(block)
    }

    /// The handle of sampler `slot` as the HLSL declares it (`samp`, `scmp`).
    fn sampler_handle(&mut self, slot: u32, comparison: bool) -> Value {
        let register = self.em.register_of(3, slot);
        let space = self.em.binding_spaces.get(&(3, slot)).copied().unwrap_or(0);
        self.handle(Resource { kind: Kind::Sampler { comparison }, register, space })
    }

    /// `image_sample_lz`, `image_sample_l` and their compare forms, and
    /// `image_gather4` / `image_gather4_lz` with or without compare, on a bound
    /// texture and sampler: `SampleLevel`, `SampleCmpLevelZero`, `Gather*`.
    fn sample(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let refuse = || Err(format!("direct: {m} not ported"));
        let held = self.res_of(i).unwrap_or_default();
        let res = held.as_slice();
        // The texture: bound, or a heap descriptor (`bind_heap` by dimension).
        let (texture_res, dim) = match res.first() {
            Some(&Res::Tex(slot, dim)) => (Ok(slot), dim),
            Some(&Res::HeapTexture(src, dim)) => (Err(src), dim),
            _ => return refuse(),
        };
        let Some(&sampler_res @ (Res::Samp(_) | Res::HeapSampler(_) | Res::HeapSamplerDyn(_))) = res.get(1) else {
            return refuse();
        };
        let w0 = ins.raw.first().copied().unwrap_or(0);
        let w1 = ins.raw.get(1).copied().unwrap_or(0);
        let (unorm, a16, d16) = ((w0 >> 12) & 1 != 0, (w1 >> 30) & 1 != 0, (w1 >> 31) & 1 != 0);
        if (w0 >> 16) & 3 != 0 || unorm {
            return refuse();
        }
        let op = ins.op;
        let gather = (0x40..0x60).contains(&op);
        let query = op == 0x60;
        if query && (dim != 1 || d16 || ins.aux.mask == 0 || ins.aux.mask & !3 != 0)
            || !query && !gather && !(0x20..0x40).contains(&op)
        {
            return refuse();
        }
        let (modi, cmp, has_off) = (op & 7, op & 8 != 0, op & 0x10 != 0);
        // Sample modifiers: 0 none, 1 clamp, 2 gradients, 3 gradients and clamp,
        // 4 LOD, 5 bias, 6 bias and clamp, 7 LOD zero.
        let supported = if gather {
            (matches!(modi, 0 | 7) || (modi == 4 && !cmp)) && matches!(dim, 1 | 5)
        } else {
            !cmp || matches!(modi, 0 | 7)
        };
        if !supported {
            return refuse();
        }
        let (ncoord, noff): (usize, usize) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (3, 3),
            3 if !has_off => (3, 0),
            4 => (2, 1),
            5 => (3, 2),
            _ => return refuse(),
        };
        let nsa = usize::try_from(ins.aux.imm2).map_err(|_| "direct: bad NSA count")?;
        let Opnd::Vgpr(vaddr) = ins.src[0] else { return Err("direct: bad vaddr".into()) };
        let addr_reg = |k: usize| -> Result<Opnd, String> {
            if nsa > 0 {
                ins.src.get(k).copied().ok_or_else(|| "direct: missing image address".into())
            } else {
                Ok(Opnd::Vgpr(
                    vaddr
                        .checked_add(u8::try_from(k).map_err(|_| "direct: address count")?)
                        .ok_or("direct: address past v255")?,
                ))
            }
        };
        let mut next = 0usize;
        let i32 = self.dx.t.i32;
        let undef_i = self.dx.undef(i32);
        let mut offsets = [undef_i; 3];
        if has_off {
            let o = addr_reg(next)?;
            next += 1;
            let Opnd::Vgpr(reg) = o else { return Err("direct: bad offset operand".into()) };
            match self.texel_offset(i, reg) {
                Some(v) => {
                    for (k, slot) in offsets.iter_mut().enumerate().take(noff) {
                        let field = ((v >> (8 * k)) & 0x3f).cast_signed() << 26 >> 26;
                        *slot = self.dx.i32(field.cast_unsigned());
                    }
                }
                None if gather => {
                    let x = self.read(block, &o)?;
                    let twenty_six = self.dx.i32(26);
                    for (k, slot) in offsets.iter_mut().enumerate().take(noff) {
                        let up = self.dx.i32(26 - 8 * u32::try_from(k).expect("k < 3"));
                        let v = self.bin(block, BinOp::Shl, x, up);
                        *slot = self.bin(block, BinOp::AShr, v, twenty_six);
                    }
                }
                None => return Err("direct: non-constant texel offset on a sample".into()),
            }
        } else {
            let zero = self.dx.i32(0);
            for slot in offsets.iter_mut().take(noff) {
                *slot = zero;
            }
        }
        let float_at = |l: &mut Self, k: usize| -> Result<Value, String> {
            let o = addr_reg(k)?;
            let bits = l.read(block, &o)?;
            Ok(l.as_float(block, bits))
        };
        // Address order: [offset] [bias] [zref] [gradients] coordinates [lod] [clamp].
        // With A16 the bias is an f16 in its own dword, and the coordinates, LOD
        // and clamp f16s two to a register (`emit_image_sample`).
        let bias = if matches!(modi, 5 | 6) {
            let b = if a16 {
                let bits = self.read(block, &addr_reg(next)?)?;
                self.half_to_f32(block, bits)
            } else {
                float_at(self, next)?
            };
            next += 1;
            Some(b)
        } else {
            None
        };
        let zref = if cmp {
            let z = float_at(self, next)?;
            next += 1;
            Some(z)
        } else {
            None
        };
        let f32 = self.dx.t.f32;
        let undef_f = self.dx.undef(f32);
        let mut gradients = if matches!(modi, 2 | 3) {
            let nder = match dim {
                0 | 4 => 1,
                1 | 3 | 5 => 2,
                _ => 3,
            };
            let mut dx = [undef_f; 3];
            let mut dy = [undef_f; 3];
            for slot in dx.iter_mut().take(nder) {
                *slot = float_at(self, next)?;
                next += 1;
            }
            for slot in dy.iter_mut().take(nder) {
                *slot = float_at(self, next)?;
                next += 1;
            }
            Some((dx, dy))
        } else {
            None
        };
        let address = |l: &mut Self, k: usize| -> Result<Value, String> {
            if !a16 {
                return float_at(l, next + k);
            }
            let mut bits = l.read(block, &addr_reg(next + k / 2)?)?;
            if k % 2 == 1 {
                let sixteen = l.dx.i32(16);
                bits = l.bin(block, BinOp::LShr, bits, sixteen);
            }
            Ok(l.half_to_f32(block, bits))
        };
        let mut coords = vec![undef_f; 4];
        for (k, slot) in coords.iter_mut().enumerate().take(ncoord) {
            *slot = address(self, k)?;
        }
        let lod = if modi == 4 { address(self, ncoord)? } else { self.fconst(0) };
        let clamp = if matches!(modi, 1 | 3 | 6) { Some(address(self, ncoord)?) } else { None };
        // Pixel lowering preserves implicit derivatives through its proven quad
        // control flow, including descriptor loops eliminated before emission.
        // Other stages retain the existing loop sampling policy.
        let implicit = super::flow::implicit_sample(ins);
        let in_loop = em.ex.stage != crate::Stage::Pixel
            && if implicit { *self.sample_loops.get(&i).ok_or("direct: missing sample loop analysis")? } else { false };
        if dim == 3 {
            // A cube is addressed by the hardware's (s, t, face) (`tb_cube_dir`).
            let rounded = self.round_ne(block, coords[2]);
            let face = self.emit_fp_to_si(block, rounded);
            let center = self.fconst(1.5f32.to_bits());
            let s = self.fast_sub(block, coords[0], center);
            let t = self.fast_sub(block, coords[1], center);
            let one = self.fconst(1.0f32.to_bits());
            coords[..3].copy_from_slice(&self.cube_vector(block, s, t, face, one));
            if let Some((dx, dy)) = &mut gradients {
                // The face is fixed for each gradient: the major axis has
                // derivative zero, and ds/dt have no center bias.
                let zero = self.fconst(0);
                for grad in [dx, dy] {
                    *grad = self.cube_vector(block, grad[0], grad[1], face, zero);
                }
            }
        }
        let (block, texture) = match texture_res {
            Ok(slot) => (block, self.image_handle(slot, false, dim)?.0),
            Err(src) => {
                use crate::hlsl::HeapView as V;
                let view = match dim {
                    0 => V::Tex1D,
                    1 => V::Tex2D,
                    2 => V::Tex3D,
                    3 => V::TexCube,
                    4 => V::Tex1DArray,
                    _ => V::Tex2DArray,
                };
                self.heap_image_handle(block, view, src)?
            }
        };
        let sampler = match sampler_res {
            Res::Samp(slot) if em.heap_sampler_slots.contains(&slot) => {
                // A sampler the root takes from the sampler heap at its slot.
                let index = self.dx.i32(slot);
                self.heap_sampler(block, index, cmp, false)
            }
            Res::Samp(slot) => self.sampler_handle(slot, cmp),
            Res::HeapSampler(key) => {
                // `SamplerDescriptorHeap[tb_index<register>_<space>.<component>]`.
                let index = self.root_constant(block, key.register, key.space, key.component)?;
                self.heap_sampler(block, index, cmp, false)
            }
            Res::HeapSamplerDyn(reg) => {
                let reg = u8::try_from(reg).map_err(|_| "direct: sampler index register")?;
                let index = self.body.read(super::ir::Reg::S(reg), block);
                self.heap_sampler(block, index, cmp, true)
            }
            Res::HeapLoad(_)
            | Res::HeapBuffer(_)
            | Res::HeapRaw(_)
            | Res::HeapTexture(..)
            | Res::Cb(_)
            | Res::Tex(..)
            | Res::HeapSamplerLoad(_)
            | Res::Uav(..)
            | Res::Buf(..)
            | Res::Raw(..)
            | Res::TBuf(..)
            | Res::CbDyn(_)
            | Res::CodeTbl => return refuse(),
        };
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: bad vdata".into()) };
        if query {
            let f = self.dx.op(
                "dx.op.calculateLOD.f32",
                f32,
                &[self.dx.t.handle, self.dx.t.handle, f32, f32, f32, self.dx.t.i1],
                &[Attr::NoUnwind, Attr::ReadOnly],
            );
            let mut dst = u16::from(vd);
            for component in 0..2 {
                if ins.aux.mask & (1 << component) == 0 {
                    continue;
                }
                let clamped = self.dx.int(self.dx.t.i1, i64::from(component == 0));
                let call = self.dx.call(f, 81, &[texture, sampler, coords[0], coords[1], undef_f, clamped]);
                let value = self.body.push(block, call, Some(f32));
                let value = self.as_bits(block, value);
                self.write_vector(
                    block,
                    &Opnd::Vgpr(u8::try_from(dst).map_err(|_| "direct: LOD result past v255")?),
                    value,
                )?;
                dst += 1;
            }
            return Ok(block);
        }
        if gather && modi == 4 {
            let channel = match ins.aux.mask {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                _ => return refuse(),
            };
            let offset = has_off.then(|| [offsets[0], offsets[1]]);
            let taps = self.gather_level(block, texture, sampler, &coords, lod, offset, dim == 5, channel);
            if d16 {
                return self.write_d16(block, vd, &taps);
            }
            for (k, v) in (0u8..).zip(taps) {
                let bits = self.as_bits(block, v);
                self.write_vector(block, &Opnd::Vgpr(vd.checked_add(k).ok_or("direct: data past v255")?), bits)?;
            }
            return Ok(block);
        }
        let (ret, handle) = (self.dx.t.ret_f32, self.dx.t.handle);
        let mut args = vec![texture, sampler, coords[0], coords[1], coords[2], coords[3]];
        let result = if gather {
            let channel = match ins.aux.mask {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                _ => return refuse(),
            };
            args.extend([offsets[0], offsets[1], self.dx.i32(channel)]);
            let (name, opcode) = match zref {
                Some(z) => {
                    args.push(z);
                    ("dx.op.textureGatherCmp.f32", 74)
                }
                None => ("dx.op.textureGather.f32", 73),
            };
            let mut params = vec![handle, handle, f32, f32, f32, f32, i32, i32, i32];
            if zref.is_some() {
                params.push(f32);
            }
            let f = self.dx.op(name, ret, &params, &[Attr::NoUnwind, Attr::ReadOnly]);
            let call = self.dx.call(f, opcode, &args);
            self.body.push(block, call, Some(ret))
        } else {
            args.extend([offsets[0], offsets[1], offsets[2]]);
            // The trailing operands and the operation, as the HLSL's call chooses it.
            let level = !implicit || in_loop;
            let mut params = vec![handle, handle, f32, f32, f32, f32, i32, i32, i32];
            let (name, opcode) = match (zref, &gradients) {
                (Some(z), _) if level => {
                    args.push(z);
                    ("dx.op.sampleCmpLevelZero.f32", 65)
                }
                (Some(z), _) => {
                    args.extend([z, undef_f]);
                    params.push(f32);
                    ("dx.op.sampleCmp.f32", 64)
                }
                (None, Some((dx, dy))) => {
                    args.extend(dx.iter().chain(dy.iter()).copied());
                    params.extend([f32; 6]);
                    args.push(clamp.unwrap_or(undef_f));
                    ("dx.op.sampleGrad.f32", 63)
                }
                (None, None) if level => {
                    // In a loop the bias stands in for the LOD; a clamp is dropped.
                    args.push(if in_loop { bias.unwrap_or_else(|| self.fconst(0)) } else { lod });
                    ("dx.op.sampleLevel.f32", 62)
                }
                (None, None) => match bias {
                    Some(b) => {
                        args.extend([b, clamp.unwrap_or(undef_f)]);
                        params.push(f32);
                        ("dx.op.sampleBias.f32", 61)
                    }
                    None => {
                        args.push(clamp.unwrap_or(undef_f));
                        ("dx.op.sample.f32", 60)
                    }
                },
            };
            params.push(f32);
            if clamp.is_some() && !(level && gradients.is_none()) {
                self.dx.uses_min_lod_clamp();
            }
            let f = self.dx.op(name, ret, &params, &[Attr::NoUnwind, Attr::ReadOnly]);
            let call = self.dx.call(f, opcode, &args);
            self.body.push(block, call, Some(ret))
        };
        let channel = |l: &mut Self, k: u32| {
            let v = l.body.push(block, Instruction::ExtractValue(result, vec![k]), Some(f32));
            l.as_bits(block, v)
        };
        if d16 {
            // Two channels to a register, each as binary16 (`write_d16`).
            let chans: Vec<Value> = if gather {
                (0..4).map(|k| self.body.push(block, Instruction::ExtractValue(result, vec![k]), Some(f32))).collect()
            } else if cmp {
                let v = self.body.push(block, Instruction::ExtractValue(result, vec![0]), Some(f32));
                vec![v; ins.aux.mask.count_ones() as usize]
            } else {
                (0..4u32)
                    .filter(|ch| (ins.aux.mask >> ch) & 1 != 0)
                    .map(|ch| self.body.push(block, Instruction::ExtractValue(result, vec![ch]), Some(f32)))
                    .collect()
            };
            return self.write_d16(block, vd, &chans);
        }
        if gather {
            for k in 0..4u8 {
                let v = channel(self, u32::from(k));
                self.write_vector(block, &Opnd::Vgpr(vd.checked_add(k).ok_or("direct: data past v255")?), v)?;
            }
            return Ok(block);
        }
        let mut n = 0u8;
        for ch in 0..4u32 {
            if (ins.aux.mask >> ch) & 1 == 0 {
                continue;
            }
            // A compare result is replicated to every requested channel.
            let v = channel(self, if cmp { 0 } else { ch });
            self.write_vector(block, &Opnd::Vgpr(vd.checked_add(n).ok_or("direct: data past v255")?), v)?;
            n += 1;
        }
        Ok(block)
    }

    /// `image_store` through a heap descriptor: a writable view whose element
    /// type the program's stores decide (`heap_store_ty`: 0 float, 2 int, else uint).
    fn heap_texel_store(&mut self, i: usize, block: usize, src: u16, dim: u32) -> Result<usize, String> {
        use crate::hlsl::HeapView as V;
        let em = self.em;
        let ins = &em.insns[i];
        let w1 = ins.raw.get(1).copied().unwrap_or(0);
        let (a16, d16) = ((w1 >> 30) & 1 != 0, (w1 >> 31) & 1 != 0);
        if ins.raw[0] >> 16 & 3 != 0 || d16 {
            return Err("direct: heap image_store with TFE, LWE or D16 not ported".into());
        }
        let store_ty = em.heap_store_ty.get(&i).copied().unwrap_or(1);
        let (ncoord, view) = match (dim, store_ty) {
            (0, 0) => (1, V::Tex1DRw),
            (0, 2) => (1, V::Tex1DRwInt),
            (0, _) => (1, V::Tex1DRwUint),
            (1, 0) => (2, V::Tex2DRw),
            (1, 2) => (2, V::Tex2DRwInt),
            (1, _) => (2, V::Tex2DRwUint),
            (2, 0) => (3, V::Tex3DRw),
            (2, 2) => (3, V::Tex3DRwInt),
            (2, _) => (3, V::Tex3DRwUint),
            (4, 0) => (2, V::Tex1DArrayRw),
            (4, 2) => (2, V::Tex1DArrayRwInt),
            (4, _) => (2, V::Tex1DArrayRwUint),
            (5, 0) => (3, V::Tex2DArrayRw),
            (5, 2) => (3, V::Tex2DArrayRwInt),
            (5, _) => (3, V::Tex2DArrayRwUint),
            _ => return Err(format!("direct: heap image store dim {dim} not ported")),
        };
        let nsa = usize::try_from(ins.aux.imm2).map_err(|_| "direct: bad NSA count")?;
        let Opnd::Vgpr(vaddr) = ins.src[0] else { return Err("direct: bad vaddr".into()) };
        let i32 = self.dx.t.i32;
        let undef = self.dx.undef(i32);
        let mut coords = [undef; 3];
        for (k, slot) in coords.iter_mut().enumerate().take(ncoord) {
            let at = if a16 { k / 2 } else { k };
            let o = if nsa > 0 {
                *ins.src.get(at).ok_or("direct: missing image address")?
            } else {
                Opnd::Vgpr(
                    vaddr
                        .checked_add(u8::try_from(at).map_err(|_| "direct: address count")?)
                        .ok_or("direct: address past v255")?,
                )
            };
            let mut v = self.read(block, &o)?;
            if a16 {
                let (shift, mask) = (self.dx.i32(16 * u32::try_from(k % 2).expect("0 or 1")), self.dx.i32(0xffff));
                v = self.bin(block, BinOp::LShr, v, shift);
                v = self.bin(block, BinOp::And, v, mask);
            }
            *slot = v;
        }
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: bad vdata".into()) };
        let float = store_ty == 0;
        let zero = if float { self.fconst(0) } else { self.dx.i32(0) };
        let mut values = [zero; 4];
        let mut n = 0u8;
        for (ch, value) in values.iter_mut().enumerate() {
            if (ins.aux.mask >> ch) & 1 != 0 {
                let bits = self.body.read(self.vreg(vd.checked_add(n).ok_or("direct: data past v255")?), block);
                *value = if float { self.as_float(block, bits) } else { bits };
                n += 1;
            }
        }
        let (block, handle) = self.heap_image_handle(block, view, src)?;
        let (void, handle_ty, i8) = (self.dx.t.void, self.dx.t.handle, self.dx.t.i8);
        let ty = if float { self.dx.t.f32 } else { i32 };
        let name = if float { "dx.op.textureStore.f32" } else { "dx.op.textureStore.i32" };
        let f = self.dx.op(name, void, &[handle_ty, i32, i32, i32, ty, ty, ty, ty, i8], &[Attr::NoUnwind]);
        let write_mask = self.dx.int(i8, 15);
        let call = self.dx.call(
            f,
            67,
            &[handle, coords[0], coords[1], coords[2], values[0], values[1], values[2], values[3], write_mask],
        );
        self.in_exec_then(block, |l, inside| {
            l.body.push(inside, call, Some(void));
            if em.heap_writes {
                let reg = u8::try_from(src).map_err(|_| "direct: heap index register")?;
                let bit = l.body.read(Reg::HeapWriteBit(reg), inside);
                return l.note_heap_bit(inside, bit, 0);
            }
            Ok(inside)
        })
    }

    /// `write_d16`: float channels two to a register, each rounded to binary16.
    fn write_d16(&mut self, block: usize, vd: u8, chans: &[Value]) -> Result<usize, String> {
        for (k, pair) in (0u8..).zip(chans.chunks(2)) {
            let lo = self.as_bits(block, pair[0]);
            let mut packed = self.f16_bits(block, lo, false);
            if let Some(&hi) = pair.get(1) {
                let hi = self.as_bits(block, hi);
                let hi = self.f16_bits(block, hi, false);
                let sixteen = self.dx.i32(16);
                let hi = self.bin(block, BinOp::Shl, hi, sixteen);
                packed = self.bin(block, BinOp::Or, packed, hi);
            }
            self.write_vector(block, &Opnd::Vgpr(vd.checked_add(k).ok_or("direct: data past v255")?), packed)?;
        }
        Ok(block)
    }

    /// `write_integer_d16`: integer channels two to a register, saturated to
    /// 16 bits; a lone last channel keeps the register's upper half.
    fn write_integer_d16(&mut self, block: usize, vd: u8, chans: &[Value], signed: bool) -> Result<usize, String> {
        let narrow = |l: &mut Self, v: Value| {
            if signed {
                let (lo, hi, mask) = (l.dx.i32((-32768i32).cast_unsigned()), l.dx.i32(32767), l.dx.i32(0xffff));
                let raised = l.pick(block, Predicate::Sgt, v, lo);
                let limited = l.pick(block, Predicate::Slt, raised, hi);
                l.bin(block, BinOp::And, limited, mask)
            } else {
                let most = l.dx.i32(65535);
                l.pick(block, Predicate::Ult, v, most)
            }
        };
        for (k, pair) in (0u8..).zip(chans.chunks(2)) {
            let reg = Opnd::Vgpr(vd.checked_add(k).ok_or("direct: data past v255")?);
            let lo = narrow(self, pair[0]);
            let value = match pair.get(1) {
                Some(&hi) => {
                    let hi = narrow(self, hi);
                    let sixteen = self.dx.i32(16);
                    let hi = self.bin(block, BinOp::Shl, hi, sixteen);
                    self.bin(block, BinOp::Or, lo, hi)
                }
                None => {
                    let old = self.read(block, &reg)?;
                    let upper = self.dx.i32(0xffff_0000);
                    let kept = self.bin(block, BinOp::And, old, upper);
                    self.bin(block, BinOp::Or, lo, kept)
                }
            };
            self.write_vector(block, &reg, value)?;
        }
        Ok(block)
    }

    /// `image_get_resinfo` on a texture: its size fields and mip count at the
    /// mip the address names (`GetDimensions`), the fields DMASK asks for.
    fn resource_info(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let (texture, dim) = match self.res_of(i).as_ref().and_then(|v| v.first()) {
            Some(&Res::Tex(slot, dim)) => (Ok(slot), dim),
            Some(&Res::HeapTexture(src, dim)) => (Err(src), dim),
            _ => return Err("direct: image_get_resinfo on this resource not ported".into()),
        };
        // Fields of the view by DMASK bit: 1 width, 2 height or elements, 4 depth or elements, 8 mips.
        let (fields, allowed): (u32, u32) = match dim {
            0 => (1, 0b1001),
            1 | 3 | 4 => (2, 0b1011),
            2 | 5 => (3, 0b1111),
            _ => (0, 0),
        };
        let w1 = ins.raw.get(1).copied().unwrap_or(0);
        if fields == 0 || (w1 >> 30) & 3 != 0 || u32::from(ins.aux.mask) & !allowed != 0 {
            return Err("direct: image_get_resinfo form not ported".into());
        }
        let (block, handle) = match texture {
            Ok(slot) => (block, self.image_handle(slot, false, dim)?.0),
            Err(src) => {
                use crate::hlsl::HeapView as V;
                let view = match dim {
                    0 => V::Tex1D,
                    1 => V::Tex2D,
                    2 => V::Tex3D,
                    3 => V::TexCube,
                    4 => V::Tex1DArray,
                    _ => V::Tex2DArray,
                };
                self.heap_image_handle(block, view, src)?
            }
        };
        let mip = self.read(block, &ins.src[0])?;
        let size = self.dimensions(block, handle, mip);
        let Opnd::Vgpr(mut vd) = ins.dst[0] else { return Err("direct: bad resinfo destination".into()) };
        let i32 = self.dx.t.i32;
        for (bit, k) in (0..fields).map(|k| (1u32 << k, k)).chain([(8, 3)]) {
            if u32::from(ins.aux.mask) & bit != 0 {
                let v = self.body.push(block, Instruction::ExtractValue(size, vec![k]), Some(i32));
                self.write_vector(block, &Opnd::Vgpr(vd), v)?;
                vd = vd.wrapping_add(1);
            }
        }
        Ok(block)
    }

    /// `image_gather4_l`: SM 6 Gather takes no LOD, so the HLSL samples the
    /// four texel centres of the footprint at the requested mip, rounded to
    /// the nearest level, in D3D gather order.
    #[allow(clippy::too_many_arguments)]
    fn gather_level(
        &mut self,
        block: usize,
        texture: Value,
        sampler: Value,
        coords: &[Value],
        lod: Value,
        offset: Option<[Value; 2]>,
        array: bool,
        channel: u32,
    ) -> [Value; 4] {
        let (f32, i32) = (self.dx.t.f32, self.dx.t.i32);
        let zero = self.dx.i32(0);
        let size = |l: &mut Self, mip: Value| {
            let dims = l.dimensions(block, texture, mip);
            [0, 1, 3].map(|k| l.body.push(block, Instruction::ExtractValue(dims, vec![k]), Some(i32)))
        };
        let [_, _, mips] = size(self, zero);
        let one = self.dx.i32(1);
        let none = self.compare(block, Predicate::Ult, mips, one);
        let count = self.select(block, none, one, mips);
        let top = self.bin(block, BinOp::Sub, count, one);
        let top = self.body.push(block, Instruction::Cast(Cast::UiToFp, top, f32), Some(f32));
        let rounded = self.round_ne(block, lod);
        let low = self.fconst(0);
        let raised = self.binary(block, 35, rounded, low);
        let level = self.binary(block, 36, raised, top);
        let level = self.body.push(block, Instruction::Cast(Cast::FpToUi, level, i32), Some(i32));
        let [w, h, _] = size(self, level);
        let unit = self.fconst(1f32.to_bits());
        let extent = [w, h].map(|v| {
            let v = self.body.push(block, Instruction::Cast(Cast::UiToFp, v, f32), Some(f32));
            self.binary(block, 35, v, unit)
        });
        let half = self.fconst(0.5f32.to_bits());
        let less_half = self.fconst((-0.5f32).to_bits());
        let mut base = [zero; 2];
        for k in 0..2 {
            let scaled = self.fast_mul(block, coords[k], extent[k]);
            let shifted = self.fast(block, BinOp::Add, scaled, less_half);
            let floored = self.unary(block, 27, shifted);
            base[k] = self.fast(block, BinOp::Add, floored, half);
            if let Some(o) = offset {
                let o = self.body.push(block, Instruction::Cast(Cast::SiToFp, o[k], f32), Some(f32));
                base[k] = self.fast(block, BinOp::Add, base[k], o);
            }
        }
        let level = self.body.push(block, Instruction::Cast(Cast::UiToFp, level, f32), Some(f32));
        let (ret, handle) = (self.dx.t.ret_f32, self.dx.t.handle);
        let f = self.dx.op(
            "dx.op.sampleLevel.f32",
            ret,
            &[handle, handle, f32, f32, f32, f32, i32, i32, i32, f32],
            &[Attr::NoUnwind, Attr::ReadOnly],
        );
        let (undef_f, undef_i) = (self.dx.undef(f32), self.dx.undef(i32));
        [(0u32, 1u32), (1, 1), (1, 0), (0, 0)].map(|(x, y)| {
            let p = [x, y]
                .map(|d| d as f32)
                .iter()
                .zip(0..2)
                .map(|(&d, k)| {
                    let step = self.fconst(d.to_bits());
                    let at = self.fast(block, BinOp::Add, base[k], step);
                    self.fast(block, BinOp::SDiv, at, extent[k])
                })
                .collect::<Vec<_>>();
            let slice = if array { coords[2] } else { undef_f };
            let call = self.dx.call(f, 62, &[texture, sampler, p[0], p[1], slice, undef_f, zero, zero, undef_i, level]);
            let sampled = self.body.push(block, call, Some(ret));
            self.body.push(block, Instruction::ExtractValue(sampled, vec![channel]), Some(f32))
        })
    }

    /// `image_load` / `image_load_mip` through a heap descriptor: a float
    /// view unless every use of the texel takes an integer (`heap_load_ty`).
    fn heap_texel_load(&mut self, i: usize, block: usize, src: u16, dim: u32) -> Result<usize, String> {
        use crate::hlsl::HeapView as V;
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let w0 = ins.raw.first().copied().unwrap_or(0);
        let w1 = ins.raw.get(1).copied().unwrap_or(0);
        let (a16, d16) = ((w1 >> 30) & 1 != 0, (w1 >> 31) & 1 != 0);
        if (w0 >> 16) & 3 != 0 || a16 {
            return Err(format!("direct: heap {m} with TFE, LWE or A16 not ported"));
        }
        let seen = em.heap_load_ty.get(&i).copied();
        if em.pixel_heap && !em.pixel_float_texel_loads.contains(&i) {
            return Err("direct: pixel heap texel load needs a known float view".into());
        }
        let uint = em.compute_heap && seen == Some([false, true, false]);
        let int = em.compute_heap && seen == Some([false, false, true]);
        let (view, ncoord) = match (dim, uint, int) {
            (0, true, _) => (V::Tex1DUint, 1),
            (0, _, true) => (V::Tex1DInt, 1),
            (1, true, _) => (V::Tex2DUint, 2),
            (1, _, true) => (V::Tex2DInt, 2),
            (2, true, _) => (V::Tex3DUint, 3),
            (2, _, true) => (V::Tex3DInt, 3),
            (4, true, _) => (V::Tex1DArrayUint, 2),
            (4, _, true) => (V::Tex1DArrayInt, 2),
            (5, true, _) => (V::Tex2DArrayUint, 3),
            (5, _, true) => (V::Tex2DArrayInt, 3),
            (0, ..) => (V::Tex1D, 1),
            (1, ..) => (V::Tex2D, 2),
            (2, ..) => (V::Tex3D, 3),
            (4, ..) => (V::Tex1DArray, 2),
            (5, ..) => (V::Tex2DArray, 3),
            _ => return Err(format!("direct: heap texture load dim {dim} not ported")),
        };
        let nsa = usize::try_from(ins.aux.imm2).map_err(|_| "direct: bad NSA count")?;
        let Opnd::Vgpr(vaddr) = ins.src[0] else { return Err("direct: bad vaddr".into()) };
        let mut addresses = Vec::new();
        for k in 0..ncoord + usize::from(m == "image_load_mip") {
            let o = if nsa > 0 {
                *ins.src.get(k).ok_or("direct: missing image address")?
            } else {
                Opnd::Vgpr(
                    vaddr
                        .checked_add(u8::try_from(k).map_err(|_| "direct: address count")?)
                        .ok_or("direct: address past v255")?,
                )
            };
            addresses.push(self.read(block, &o)?);
        }
        let i32 = self.dx.t.i32;
        let undef = self.dx.undef(i32);
        let mip = if m == "image_load" { self.dx.i32(0) } else { addresses[ncoord] };
        let mut coords = addresses[..ncoord].to_vec();
        coords.resize(3, undef);
        // A lane outside EXEC reads nothing: its coordinates can hold any value.
        let active = self.active(block);
        let zero = self.dx.i32(0);
        let guard = |l: &mut Self, v: Value| if v == undef { v } else { l.select(block, active, v, zero) };
        let coords: Vec<Value> = coords.iter().map(|&v| guard(self, v)).collect();
        let mip = guard(self, mip);
        let (block, handle) = self.heap_image_handle(block, view, src)?;
        let float = !(uint || int);
        let (ret, handle_ty) = (if float { self.dx.t.ret_f32 } else { self.dx.t.ret_i32 }, self.dx.t.handle);
        let name = if float { "dx.op.textureLoad.f32" } else { "dx.op.textureLoad.i32" };
        let f =
            self.dx.op(name, ret, &[handle_ty, i32, i32, i32, i32, i32, i32, i32], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(f, 66, &[handle, mip, coords[0], coords[1], coords[2], undef, undef, undef]);
        let loaded = self.body.push(block, call, Some(ret));
        let ty = if float { self.dx.t.f32 } else { i32 };
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: bad vdata".into()) };
        let chans: Vec<Value> = (0..4u32)
            .filter(|ch| (ins.aux.mask >> *ch) & 1 != 0)
            .map(|ch| self.body.push(block, Instruction::ExtractValue(loaded, vec![ch]), Some(ty)))
            .collect();
        if d16 {
            return if uint || int {
                self.write_integer_d16(block, vd, &chans, int)
            } else {
                self.write_d16(block, vd, &chans)
            };
        }
        for (n, v) in chans.into_iter().enumerate() {
            let v = if float { self.as_bits(block, v) } else { v };
            let v = self.select(block, active, v, zero);
            let n = u8::try_from(n).map_err(|_| "direct: data past v255")?;
            self.write_vector(block, &Opnd::Vgpr(vd.checked_add(n).ok_or("direct: data past v255")?), v)?;
        }
        Ok(block)
    }

    /// Orient a centered face coordinate or its derivative along the cube axes.
    fn cube_vector(&mut self, block: usize, s: Value, t: Value, f: Value, major: Value) -> [Value; 3] {
        let two = self.fconst(2.0f32.to_bits());
        let u = self.fast_mul(block, s, two);
        let v = self.fast_mul(block, t, two);
        let (nu, nv) = (self.negate_float(block, u), self.negate_float(block, v));
        let negative_major = self.negate_float(block, major);
        let mut r = [nu, nv, negative_major];
        let cases: [(u32, [Value; 3]); 5] = [
            (4, [u, nv, major]),
            (3, [u, negative_major, nv]),
            (2, [u, major, v]),
            (1, [negative_major, nv, u]),
            (0, [major, nv, nu]),
        ];
        for (n, value) in cases {
            let at = self.dx.i32(n);
            let here = self.compare(block, Predicate::Eq, f, at);
            for k in 0..3 {
                r[k] = self.select_float(block, here, value[k], r[k]);
            }
        }
        r
    }
}
