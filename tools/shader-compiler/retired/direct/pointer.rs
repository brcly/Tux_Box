//! Memory a program reaches through a buffer's own address (`pointer_loads`):
//! the analysis proved which view the address lies in (`pointer_words`,
//! `emit_proven_flat`). A read-only raw view is a title scene, an offset in
//! the runtime's console-format buffer (`bvh_node::HEAP`).
use super::Lowering;
use super::dx::{Kind, Resource};
use super::ir::Reg;
use crate::hlsl::Res;
use crate::rdna2::Opnd;
use tuxbox_dxil::module::{BinOp, Value};

/// Where the runtime binds the console-format scenes and their offsets.
const SCENE_SPACE: u32 = 901;

impl Lowering<'_, '_> {
    /// The console-format buffer of the title's scenes (`tb_bvh_heap`).
    pub(super) fn scene_buffer(&mut self) -> Value {
        self.handle(Resource { kind: Kind::Raw, register: 0, space: SCENE_SPACE })
    }

    /// The offset of scene `index` in that buffer (`bvh_node::scene_base`).
    pub(super) fn scene_base(&mut self, block: usize, index: u32) -> Value {
        let bytes = crate::hlsl::bvh_node::SCENES * 4;
        let handle = self.handle(Resource { kind: Kind::Constants(bytes), register: 0, space: SCENE_SPACE });
        let row = self.dx.i32(index / 4);
        let loaded = self.constant_row(block, handle, row);
        self.row_word(block, loaded, index % 4)
    }

    /// `n` words at byte `address` of the view instruction `i` reaches; a
    /// vector access reads at 0 in a lane outside EXEC (`pointer_words`).
    fn pointer_words(
        &mut self,
        i: usize,
        block: usize,
        address: Value,
        n: u32,
        scalar: bool,
    ) -> Result<Vec<Value>, String> {
        let em = self.em;
        let align = self.dx.i32(!3);
        let mut t = self.bin(block, BinOp::And, address, align);
        if !scalar {
            let active = self.active(block);
            let zero = self.dx.i32(0);
            t = self.select(block, active, t, zero);
        }
        let at = |l: &mut Self, k: u32| {
            let step = l.dx.i32(4 * k);
            l.bin(block, BinOp::Add, t, step)
        };
        let mut words = Vec::new();
        match self.res_of(i).as_ref().and_then(|v| v.first()).copied() {
            Some(Res::Raw(_, false)) => {
                let handle = self.scene_buffer();
                for k in 0..n {
                    let a = at(self, k);
                    words.push(self.raw_word(block, handle, a));
                }
            }
            Some(Res::Raw(slot, true)) => {
                let handle = self.raw_handle(slot, true);
                for k in 0..n {
                    let a = at(self, k);
                    words.push(self.raw_word(block, handle, a));
                }
            }
            Some(Res::Buf(slot, uav)) => {
                let count = em.sbuf_words((uav, slot)).max(1);
                let handle = self.structured_handle(slot, uav, count);
                for k in 0..n {
                    let a = at(self, k);
                    let (element, byte) = self.structured_place(block, a, count);
                    words.push(self.structured_word(block, handle, element, byte));
                }
            }
            Some(Res::Cb(slot)) => {
                let handle = self.constant_handle(slot)?;
                let (two, three, rows) = (self.dx.i32(2), self.dx.i32(3), self.dx.i32(4095));
                let base = self.bin(block, BinOp::LShr, t, two);
                for k in 0..n {
                    let k = self.dx.i32(k);
                    let w = self.bin(block, BinOp::Add, base, k);
                    let row = self.bin(block, BinOp::LShr, w, two);
                    let row = self.bin(block, BinOp::And, row, rows);
                    let component = self.bin(block, BinOp::And, w, three);
                    let loaded = self.constant_row(block, handle, row);
                    words.push(self.row_word_at(block, loaded, component));
                }
            }
            other => return Err(format!("direct: load through a buffer address resolved to {other:?}")),
        }
        Ok(words)
    }

    /// The element and byte in it of byte `offset` of a structured buffer
    /// with `count`-word elements (`tb_sbw_*`).
    fn structured_place(&mut self, block: usize, offset: Value, count: u32) -> (Value, Value) {
        let (two, four) = (self.dx.i32(2), self.dx.i32(4));
        if count == 1 {
            let element = self.bin(block, BinOp::LShr, offset, two);
            return (element, self.dx.i32(0));
        }
        let stride = count * 4;
        let word = if count.is_power_of_two() {
            let shift = self.dx.i32(stride.trailing_zeros());
            let element = self.bin(block, BinOp::LShr, offset, shift);
            let w = self.bin(block, BinOp::LShr, offset, two);
            let mask = self.dx.i32(count - 1);
            (element, self.bin(block, BinOp::And, w, mask))
        } else {
            let s = self.dx.i32(stride);
            let element = self.udiv(block, offset, s);
            let start = self.bin(block, BinOp::Mul, element, s);
            let within = self.bin(block, BinOp::Sub, offset, start);
            (element, self.bin(block, BinOp::LShr, within, two))
        };
        let byte = self.bin(block, BinOp::Mul, word.1, four);
        (word.0, byte)
    }

    /// `s_load_dword*` through a buffer address.
    pub(super) fn pointer_scalar_load(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let ins = &self.em.insns[i];
        let Some(Opnd::Sgpr(base)) = ins.dst.first().copied() else {
            return Err("direct: pointer load into a special register".into());
        };
        let soffset = ins.raw.get(1).copied().unwrap_or(0) >> 25;
        let mut address = self.read(block, &ins.src[0])?;
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        address = self.bin(block, BinOp::Add, address, imm);
        if soffset != 0x7d {
            let reg = match soffset {
                n @ 0..=105 => Reg::S(u8::try_from(n).expect("an SGPR")),
                106 => Reg::VccLo,
                124 => Reg::M0,
                _ => return Err("direct: pointer load offset register".into()),
            };
            let offset = self.body.read(reg, block);
            address = self.bin(block, BinOp::Add, address, offset);
        }
        let n = 1u32 << ins.op;
        let words = self.pointer_words(i, block, address, n, true)?;
        for (k, word) in (0u8..).zip(words) {
            let reg = base.checked_add(k).ok_or("direct: pointer load past s255")?;
            self.body.write(Reg::S(reg), block, word);
        }
        Ok(block)
    }

    /// A flat or global access with a proven buffer address (`emit_proven_flat`).
    pub(super) fn pointer_flat(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        if ins.raw[0] & (1 << 13) != 0 || ins.aux.mask == 1 {
            return Err(format!("direct: {m} to LDS or scratch not ported"));
        }
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        let addtid = m.ends_with("_addtid");
        let first = if addtid {
            let lane = self.lane_index(block);
            let four = self.dx.i32(4);
            Some(self.bin(block, BinOp::Mul, lane, four))
        } else {
            None
        };
        let base = match (ins.src.get(2), first) {
            (Some(&Opnd::Sgpr(_)), Some(lanes)) => {
                let s = self.read(block, &ins.src[2])?;
                self.bin(block, BinOp::Add, s, lanes)
            }
            (Some(&Opnd::Sgpr(_)), None) => {
                let s = self.read(block, &ins.src[2])?;
                let v = self.read(block, &ins.src[0])?;
                self.bin(block, BinOp::Add, s, v)
            }
            (_, Some(lanes)) => {
                let v = self.read(block, &ins.src[0])?;
                self.bin(block, BinOp::Add, v, lanes)
            }
            (_, None) => self.read(block, &ins.src[0])?,
        };
        let address = self.bin(block, BinOp::Add, base, imm);
        let res = self.res_of(i).as_ref().and_then(|v| v.first()).copied();
        if m.contains("_atomic_") {
            return self.pointer_atomic(i, block, address, res);
        }
        if m.contains("_store_") {
            return self.pointer_store(i, block, address, res);
        }
        let n: u32 = match m {
            "flat_load_dword" | "global_load_dword_addtid" => 1,
            "flat_load_dwordx2" => 2,
            "flat_load_dwordx3" => 3,
            "flat_load_dwordx4" => 4,
            _ => return Err(format!("direct: {m} through a buffer address not ported")),
        };
        let Some(Opnd::Vgpr(vd)) = ins.dst.first().copied() else { return Err("direct: bad vdst".into()) };
        let words = self.pointer_words(i, block, address, n, false)?;
        for (k, word) in (0u8..).zip(words) {
            self.write_vector(block, &Opnd::Vgpr(vd.checked_add(k).ok_or("direct: data past v255")?), word)?;
        }
        Ok(block)
    }

    /// Dword stores through a proven address into a raw or structured UAV.
    fn pointer_store(&mut self, i: usize, block: usize, address: Value, res: Option<Res>) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let n: u8 = match m {
            "flat_store_dword" | "global_store_dword_addtid" => 1,
            "flat_store_dwordx2" => 2,
            "flat_store_dwordx3" => 3,
            "flat_store_dwordx4" => 4,
            _ => return Err(format!("direct: {m} through a buffer address not ported")),
        };
        let Opnd::Vgpr(vd) = ins.src[1] else { return Err("direct: bad flat store data".into()) };
        let words: Vec<Value> = (0..n)
            .map(|k| vd.checked_add(k).map(|r| self.body.read(self.vreg(r), block)))
            .collect::<Option<_>>()
            .ok_or("direct: data past v255")?;
        match res {
            Some(Res::Raw(slot, true)) => {
                let handle = self.raw_handle(slot, true);
                let align = self.dx.i32(!3);
                let t = self.bin(block, BinOp::And, address, align);
                self.in_exec(block, |l, inside| {
                    for (k, word) in (0u32..).zip(words) {
                        let step = l.dx.i32(4 * k);
                        let a = l.bin(inside, BinOp::Add, t, step);
                        l.raw_store_word(inside, handle, a, word);
                    }
                    Ok(())
                })
            }
            Some(Res::Buf(slot, true)) => {
                let count = em.sbuf_words((true, slot)).max(1);
                let handle = self.structured_handle(slot, true, count);
                let two = self.dx.i32(2);
                let w = self.bin(block, BinOp::LShr, address, two);
                let (c, four) = (self.dx.i32(count), self.dx.i32(4));
                self.in_exec(block, |l, inside| {
                    for (k, word) in (0u32..).zip(words) {
                        let step = l.dx.i32(k);
                        let at = l.bin(inside, BinOp::Add, w, step);
                        let element = l.udiv(inside, at, c);
                        let within = l.urem(inside, at, c);
                        let byte = l.bin(inside, BinOp::Mul, within, four);
                        l.structured_store_word(inside, handle, element, byte, word);
                    }
                    Ok(())
                })
            }
            _ => Err("direct: flat store without a proven UAV buffer".into()),
        }
    }

    /// A 32-bit atomic through a proven address (`emit_atomic32_target`).
    fn pointer_atomic(&mut self, i: usize, block: usize, address: Value, res: Option<Res>) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let op = m.trim_start_matches("flat_atomic_").trim_start_matches("global_atomic_");
        let code: Option<u32> = match op {
            "add" | "sub" => Some(0),
            "and" => Some(1),
            "or" => Some(2),
            "xor" => Some(3),
            // The HLSL's compare-exchange loop leaves the signed extremum too.
            "smin" => Some(4),
            "smax" => Some(5),
            "umin" => Some(6),
            "umax" => Some(7),
            "swap" => Some(8),
            "cmpswap" => None,
            _ => return Err(format!("direct: {m} not ported")),
        };
        let (handle, coord, within) = match res {
            Some(Res::Raw(slot, true)) => {
                let align = self.dx.i32(!3);
                let t = self.bin(block, BinOp::And, address, align);
                let undef = self.dx.undef(self.dx.t.i32);
                (self.raw_handle(slot, true), t, undef)
            }
            Some(Res::Buf(slot, true)) => {
                let count = em.sbuf_words((true, slot));
                let handle = self.structured_handle(slot, true, count.max(1));
                let two = self.dx.i32(2);
                let w = self.bin(block, BinOp::LShr, address, two);
                let c = self.dx.i32(count);
                let element = self.udiv(block, w, c);
                let word = self.urem(block, w, c);
                let four = self.dx.i32(4);
                (handle, element, self.bin(block, BinOp::Mul, word, four))
            }
            _ => return Err("direct: flat atomic without a proven UAV buffer".into()),
        };
        let vdata = ins.src[1];
        let mut value = self.read(block, &vdata)?;
        if op == "sub" {
            let zero = self.dx.i32(0);
            value = self.bin(block, BinOp::Sub, zero, value);
        }
        let compare = if code.is_none() {
            let Opnd::Vgpr(v) = vdata else { return Err("direct: atomic data is not a VGPR".into()) };
            Some(self.read(block, &Opnd::Vgpr(v.checked_add(1).ok_or("direct: atomic data past v255")?))?)
        } else {
            None
        };
        let glc = ins.raw[0] & (1 << 16) != 0;
        let target = if glc { Some(ins.dst.first().copied().unwrap_or(vdata)) } else { None };
        self.atomic_call(block, handle, code, [coord, within], value, compare, target)
    }
}
