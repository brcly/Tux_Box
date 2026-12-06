//! Constant buffers: `s_buffer_load_*` through a table CBV or a raw buffer
//! (`emitter/scalar_memory.rs`), and the root constants the prologue puts in
//! SGPRs (`sampler_heap::init_constants`).
use super::Lowering;
use super::dx::{Kind, Resource};
use super::ir::Reg;
use crate::hlsl::Res;
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Value};

/// The SGPR-like register an SMEM SOFFSET code names; `None` for no offset.
pub(super) fn soffset(code: u32) -> Result<Option<Opnd>, String> {
    Ok(Some(match code {
        0..=105 => Opnd::Sgpr(u8::try_from(code).expect("0..=105")),
        106 => Opnd::VccLo,
        107 => Opnd::VccHi,
        124 => Opnd::M0,
        125 => return Ok(None),
        126 => Opnd::ExecLo,
        127 => Opnd::ExecHi,
        _ => return Err(format!("direct: SOFFSET code {code} not ported")),
    }))
}

impl Lowering<'_, '_> {
    /// Row `row` of a constant buffer, as `cbufferLoadLegacy` returns it.
    pub(super) fn constant_row(&mut self, block: usize, handle: Value, row: Value) -> Value {
        let (ret, handle_ty, i32) = (self.dx.t.cbuf_ret, self.dx.t.handle, self.dx.t.i32);
        let f = self.dx.op("dx.op.cbufferLoadLegacy.i32", ret, &[handle_ty, i32], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(f, 59, &[handle, row]);
        self.body.push(block, call, Some(ret))
    }

    /// Word `component` of a row.
    pub(super) fn row_word(&mut self, block: usize, row: Value, component: u32) -> Value {
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::ExtractValue(row, vec![component]), Some(i32))
    }

    /// Word `component & 3` of a row, the component known only at run time.
    pub(super) fn row_word_at(&mut self, block: usize, row: Value, component: Value) -> Value {
        if let Some(k) = self.known(component) {
            return self.row_word(block, row, k & 3);
        }
        let mut value = self.row_word(block, row, 0);
        for k in 1..4 {
            let word = self.row_word(block, row, k);
            let at = self.dx.i32(k);
            let here = self.compare(block, Predicate::Eq, component, at);
            value = self.select(block, here, word, value);
        }
        value
    }

    /// The handle of a table constant buffer, `cb{slot}` in the HLSL.
    pub(super) fn constant_handle(&mut self, slot: u32) -> Result<Value, String> {
        let dwords = *self.em.cb_size.get(&slot).ok_or("direct: constant buffer without a size")?;
        let resource = Resource {
            kind: Kind::Constants(dwords.div_ceil(4).max(1) * 16),
            register: self.em.register_of(2, slot),
            space: self.em.binding_spaces.get(&(2, slot)).copied().unwrap_or(0),
        };
        Ok(self.handle(resource))
    }

    /// The handle of structured buffer `slot` of `words`-word elements.
    pub(super) fn structured_handle(&mut self, slot: u32, uav: bool, words: u32) -> Value {
        let kind = u32::from(uav);
        let register = self.em.register_of(kind, slot);
        let space = self.em.binding_spaces.get(&(kind, slot)).copied().unwrap_or(0);
        self.handle(Resource { kind: Kind::Structured { uav, stride: words * 4 }, register, space })
    }

    /// The word at byte `offset` of element `element` of a structured buffer.
    pub(super) fn structured_word(&mut self, block: usize, handle: Value, element: Value, offset: Value) -> Value {
        let (ret, handle_ty, i8, i32) = (self.dx.t.ret_i32, self.dx.t.handle, self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op(
            "dx.op.rawBufferLoad.i32",
            ret,
            &[handle_ty, i32, i32, i8, i32],
            &[Attr::NoUnwind, Attr::ReadOnly],
        );
        let mask = self.dx.int(i8, 1);
        let align = self.dx.i32(4);
        let call = self.dx.call(f, 139, &[handle, element, offset, mask, align]);
        let loaded = self.body.push(block, call, Some(ret));
        self.body.push(block, Instruction::ExtractValue(loaded, vec![0]), Some(i32))
    }

    /// Root constant `component` of the root constants at `register`,
    /// `space`, as the HLSL's `tb_index<register>_<space>` cbuffer holds them.
    pub(super) fn root_constant(
        &mut self,
        block: usize,
        register: u32,
        space: u32,
        component: u32,
    ) -> Result<Value, String> {
        let Some((_, key)) = crate::hlsl::sampler_heap::resolved_constants(self.em.ex, false) else {
            return Err("direct: sampler index from unresolved root constants".into());
        };
        if (key.register, key.space) != (register, space) || component >= key.count {
            return Err("direct: sampler index from other root constants not ported".into());
        }
        let resource = Resource { kind: Kind::Constants(key.count * 4), register, space };
        let handle = self.handle(resource);
        let row = self.dx.i32(component / 4);
        let loaded = self.constant_row(block, handle, row);
        Ok(self.row_word(block, loaded, component % 4))
    }

    /// The root constants, into the SGPRs they arrive in (`init_constants`).
    pub(super) fn root_constants(&mut self) -> Result<(), String> {
        let Some((start, key)) = crate::hlsl::sampler_heap::resolved_constants(self.em.ex, false) else {
            return Ok(());
        };
        if self.em.cb_size.contains_key(&key.register)
            && self.em.binding_spaces.get(&(2, key.register)).copied().unwrap_or(0) == key.space
        {
            return Err("direct: root constants overlap a table CBV".into());
        }
        let resource = Resource { kind: Kind::Constants(key.count * 4), register: key.register, space: key.space };
        let handle = self.handle(resource);
        let mut rows = Vec::new();
        for component in 0..key.count {
            let reg = u32::from(start) + component;
            let Ok(reg) = u8::try_from(reg) else { continue };
            if rows.len() <= (component / 4) as usize {
                let index = self.dx.i32(component / 4);
                let row = self.constant_row(0, handle, index);
                rows.push(row);
            }
            let row = rows[(component / 4) as usize];
            let word = self.row_word(0, row, component % 4);
            self.body.set_initial(Reg::S(reg), word);
        }
        Ok(())
    }

    /// `s_buffer_load_dword*` from a table CBV or a raw buffer.
    pub(super) fn buffer_constants(&mut self, ins: &Insn, block: usize, res: Option<Res>) -> Result<usize, String> {
        let n = 1u32 << (ins.op - 8);
        // SGPRs, or VCC's words or M0 as the HLSL assigns them.
        let targets: Vec<Opnd> = match ins.dst.first().copied() {
            Some(Opnd::Sgpr(base)) => {
                u8::try_from(u32::from(base) + n - 1).map_err(|_| "direct: s_buffer_load past s255")?;
                (0..n).map(|k| Opnd::Sgpr(base + u8::try_from(k).expect("at most 16 words"))).collect()
            }
            Some(Opnd::VccLo) if n <= 2 => [Opnd::VccLo, Opnd::VccHi][..n as usize].to_vec(),
            Some(Opnd::M0) if n == 1 => vec![Opnd::M0],
            _ => return Err("direct: s_buffer_load into a special register".into()),
        };
        let offset = soffset(ins.raw.get(1).copied().unwrap_or(0) >> 25)?;
        let imm = crate::rdna2::low_word(ins.aux.imm);
        let mut out = Vec::new();
        match res {
            Some(Res::Cb(slot)) => {
                let handle = self.constant_handle(slot)?;
                match offset {
                    None => {
                        let mut rows = std::collections::BTreeMap::new();
                        for k in 0..n {
                            let w = imm / 4 + k;
                            let row = match rows.get(&(w / 4)) {
                                Some(&row) => row,
                                None => {
                                    let index = self.dx.i32(w / 4);
                                    let row = self.constant_row(block, handle, index);
                                    rows.insert(w / 4, row);
                                    row
                                }
                            };
                            out.push(self.row_word(block, row, w % 4));
                        }
                    }
                    Some(o) => {
                        let dynamic = self.read(block, &o)?;
                        let imm = self.dx.i32(imm);
                        let sum = self.bin(block, BinOp::Add, imm, dynamic);
                        let two = self.dx.i32(2);
                        let t = self.bin(block, BinOp::LShr, sum, two);
                        let (three, limit) = (self.dx.i32(3), self.dx.i32(4095));
                        for k in 0..n {
                            let k = self.dx.i32(k);
                            let w = self.bin(block, BinOp::Add, t, k);
                            let row = self.bin(block, BinOp::LShr, w, two);
                            let row = self.bin(block, BinOp::And, row, limit);
                            let component = self.bin(block, BinOp::And, w, three);
                            let loaded = self.constant_row(block, handle, row);
                            out.push(self.row_word_at(block, loaded, component));
                        }
                    }
                }
            }
            Some(Res::Raw(slot, uav)) => {
                let handle = self.raw_handle(slot, uav);
                let mut at = self.dx.i32(imm);
                if let Some(o) = offset {
                    let dynamic = self.read(block, &o)?;
                    at = self.bin(block, BinOp::Add, at, dynamic);
                }
                for k in 0..n {
                    let step = self.dx.i32(4 * k);
                    let address = self.bin(block, BinOp::Add, at, step);
                    out.push(self.raw_word(block, handle, address));
                }
            }
            Some(Res::Buf(slot, uav)) => {
                let words = self.em.sbuf_words((uav, slot)).max(1);
                let handle = self.structured_handle(slot, uav, words);
                let stride = words * 4;
                match offset {
                    None => {
                        for k in 0..n {
                            let off = imm.wrapping_add(4 * k);
                            let (e, w) = (self.dx.i32(off / stride), self.dx.i32(((off % stride) >> 2) * 4));
                            out.push(self.structured_word(block, handle, e, w));
                        }
                    }
                    Some(o) => {
                        // The HLSL's three forms (power-of-two stride, several
                        // words, one word) each find the element and word as it does.
                        let dynamic = self.read(block, &o)?;
                        let imm = self.dx.i32(imm);
                        let sum = self.bin(block, BinOp::Add, imm, dynamic);
                        let (two, w_count, stride_v) = (self.dx.i32(2), self.dx.i32(words), self.dx.i32(stride));
                        let four = self.dx.i32(4);
                        if words.is_power_of_two() {
                            let t = self.bin(block, BinOp::LShr, sum, two);
                            let (sh, mask) = (self.dx.i32(words.trailing_zeros()), self.dx.i32(words - 1));
                            for k in 0..n {
                                let k = self.dx.i32(k);
                                let q = self.bin(block, BinOp::Add, t, k);
                                let e = self.bin(block, BinOp::LShr, q, sh);
                                let w = self.bin(block, BinOp::And, q, mask);
                                let w = self.bin(block, BinOp::Mul, w, four);
                                out.push(self.structured_word(block, handle, e, w));
                            }
                        } else {
                            for k in 0..n {
                                let (e, w) = if k < words {
                                    let e = self.bin(block, BinOp::UDiv, sum, stride_v);
                                    let whole = self.bin(block, BinOp::Mul, e, stride_v);
                                    let rest = self.bin(block, BinOp::Sub, sum, whole);
                                    let w = self.bin(block, BinOp::LShr, rest, two);
                                    let kk = self.dx.i32(k);
                                    let wk = self.bin(block, BinOp::Add, w, kk);
                                    let past = self.compare(block, Predicate::Uge, wk, w_count);
                                    let one = self.dx.i32(1);
                                    let next = self.bin(block, BinOp::Add, e, one);
                                    let e = self.select(block, past, next, e);
                                    let back = self.bin(block, BinOp::Sub, wk, w_count);
                                    let w = self.select(block, past, back, wk);
                                    (e, w)
                                } else {
                                    let step = self.dx.i32(4 * k);
                                    let at = self.bin(block, BinOp::Add, sum, step);
                                    let e = self.bin(block, BinOp::UDiv, at, stride_v);
                                    let whole = self.bin(block, BinOp::Mul, e, stride_v);
                                    let rest = self.bin(block, BinOp::Sub, at, whole);
                                    (e, self.bin(block, BinOp::LShr, rest, two))
                                };
                                let w = self.bin(block, BinOp::Mul, w, four);
                                out.push(self.structured_word(block, handle, e, w));
                            }
                        }
                    }
                }
            }
            Some(Res::HeapBuffer(src)) => {
                let dynamic = match offset {
                    Some(o) => Some(self.read(block, &o)?),
                    None => None,
                };
                out = self.heap_buffer_constants(ins, block, src, dynamic)?;
            }
            other => return Err(format!("direct: {} on {other:?} not ported", ins.mnemonic)),
        }
        // Every word is read before any destination, which may hold the offset, is written.
        for (target, word) in targets.iter().zip(out) {
            self.write_scalar(block, target, word)?;
        }
        Ok(block)
    }
}
