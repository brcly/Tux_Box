//! MUBUF loads and stores (`emitter/buffer.rs`): raw buffers a word at a
//! time, typed buffers an element at a time, each kept to lanes in EXEC.
use super::Lowering;
use super::dx::{Kind, Resource};
use crate::hlsl::Res;
use crate::rdna2::Opnd;
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Value};

/// Channels of a `_format_<xyzw>` or the dwords of a `_dword<xN>` access.
fn channels(mnemonic: &str) -> Option<u8> {
    match mnemonic.rsplit('_').next()? {
        "x" | "dword" => Some(1),
        "xy" | "dwordx2" => Some(2),
        "xyz" | "dwordx3" => Some(3),
        "xyzw" | "dwordx4" => Some(4),
        _ => None,
    }
}

impl Lowering<'_, '_> {
    /// A MUBUF instruction.
    pub(super) fn buffer(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        // LDS (data to LDS) and TFE (a status dword after the data).
        if (ins.raw.first().copied().unwrap_or(0) >> 16) & 1 != 0
            || (ins.raw.get(1).copied().unwrap_or(0) >> 23) & 1 != 0
        {
            return Err(format!("direct: {m} with LDS or TFE not ported"));
        }
        if m.contains("_atomic_") {
            return self.buffer_atomic(i, block);
        }
        let typed = matches!(self.res_of(i).as_deref(), Some([Res::TBuf(..)]));
        if m.contains("_d16")
            && !(typed && (m.starts_with("buffer_load_format_d16_") || m.starts_with("buffer_store_format_d16_")))
        {
            return Err(format!("direct: {m} not ported"));
        }
        match self.res_of(i).as_deref() {
            Some([Res::Raw(slot, uav)]) if slot & crate::hlsl::bvh_node::SCENE == 0 => {
                let handle = self.raw_handle(*slot, *uav);
                self.raw_transfer(i, block, handle, *uav)
            }
            Some([Res::HeapRaw(src)])
                if ins.aux.mask & 2 != 0
                    && (m.starts_with("buffer_load_format_") || m.starts_with("buffer_store_format_")) =>
            {
                self.heap_typed_transfer(i, block, *src)
            }
            Some([Res::HeapRaw(src)])
                if !(m.starts_with("buffer_load_format_") || m.starts_with("buffer_store_format_"))
                    || ins.aux.mask & 2 == 0 =>
            {
                // `heap_raw_transfer`: a store writes through the writable view.
                let store = m.starts_with("buffer_store_");
                let view = if store { crate::hlsl::HeapView::RawRw } else { crate::hlsl::HeapView::Raw };
                let handle = self.heap_handle(block, view, *src)?;
                self.raw_transfer(i, block, handle, store)
            }
            Some([Res::TBuf(slot, uav)]) => self.typed_transfer(i, block, *slot, *uav),
            Some([Res::CbDyn(slot)]) => self.dynamic_constants(i, block, *slot),
            Some([Res::Buf(slot, uav)]) => self.structured_transfer(i, block, *slot, *uav),
            other => {
                let kind = other.map(|v| {
                    v.iter().map(|r| format!("{r:?}").split('(').next().unwrap_or("").to_string()).collect::<Vec<_>>()
                });
                Err(format!("direct: {m} on {kind:?} not ported"))
            }
        }
    }

    /// `raw_transfer`: a word per load or store at `vector + soffset + imm`.
    fn raw_transfer(&mut self, i: usize, block: usize, handle: Value, uav: bool) -> Result<usize, String> {
        let ins = &self.em.insns[i];
        let m = ins.mnemonic.as_str();
        let load = m.starts_with("buffer_load_");
        if !load && (!uav || !m.starts_with("buffer_store_")) {
            return Err(format!("direct: {m} to a read-only raw buffer"));
        }
        let Opnd::Vgpr(data) = ins.dst[0] else { return Err("direct: buffer data is not a VGPR".into()) };
        // As `raw_transfer_on`: dwords, or one channel as a dword.
        let width = channels(m)
            .filter(|&w| m.contains("_dword") || (m.ends_with("_format_x") && w == 1))
            .ok_or_else(|| format!("direct: {m} not ported"))?;
        data.checked_add(width - 1).ok_or("direct: buffer data past v255")?;
        let vector = self.raw_vector_offset(i, block)?;
        let soffset = self.read(block, &ins.src[2])?;
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        let sum = self.bin(block, BinOp::Add, vector, soffset);
        let address = self.bin(block, BinOp::Add, sum, imm);
        if load {
            // A lane outside EXEC must not read: a root descriptor has no bounds.
            // It reads the buffer's first words instead, and discards them.
            let active = self.active(block);
            let zero = self.dx.i32(0);
            let at = self.select(block, active, address, zero);
            for k in 0..width {
                let step = self.dx.i32(4 * u32::from(k));
                let a = self.bin(block, BinOp::Add, at, step);
                let word = self.raw_word(block, handle, a);
                self.write_vector(block, &Opnd::Vgpr(data + k), word)?;
            }
            return Ok(block);
        }
        let words: Vec<Value> = (0..width).map(|k| self.body.read(self.vreg(data + k), block)).collect();
        self.in_exec(block, |l, inside| {
            for (k, word) in (0u32..).zip(words) {
                let step = l.dx.i32(4 * k);
                let a = l.bin(inside, BinOp::Add, address, step);
                l.raw_store_word(inside, handle, a, word);
            }
            Ok(())
        })
    }

    /// The vector part of a raw buffer address (`raw_address`): with IDXEN the
    /// index times the stride a sibling load shows, or a byte index, plus
    /// the offset register after it with OFFEN.
    fn raw_vector_offset(&mut self, i: usize, block: usize) -> Result<Value, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let (indexed, offset) = (ins.aux.mask & 2 != 0, ins.aux.mask & 1 != 0);
        if !indexed {
            return if offset { self.read(block, &ins.src[0]) } else { Ok(self.dx.i32(0)) };
        }
        let heap = match self.res_of(i).as_deref() {
            Some(&[Res::HeapRaw(base)]) => Some(base),
            _ => None,
        };
        let dword = m.starts_with("buffer_load_dword")
            || m.starts_with("buffer_store_dword")
            || m.starts_with("buffer_atomic_");
        let stride = if let Some(base) = heap.filter(|_| em.heap_strides) {
            if !m.starts_with("buffer_load_dword") {
                return Err(format!("direct: {m} with IDXEN through the stride table not ported"));
            }
            // Resource analysis proved that the four words still form this
            // descriptor. Word 1 carries the guest slot's stride from heap_load.
            let reg = u8::try_from(base + 1).map_err(|_| "direct: heap stride register")?;
            let word = self.body.read(super::ir::Reg::S(reg), block);
            let shift = self.dx.i32(16);
            let stride = self.bin(block, BinOp::LShr, word, shift);
            let mask = self.dx.i32(0x3fff);
            Some(self.bin(block, BinOp::And, stride, mask))
        } else {
            heap.and_then(|_| em.sibling_stride(ins)).map(|bytes| self.dx.i32(bytes))
        };
        if (stride.is_none() && !em.raw_byte_index.contains(&ins.offset)) || !dword {
            return Err(format!("direct: {m} with IDXEN and no known stride"));
        }
        let mut index = self.read(block, &ins.src[0])?;
        if let Some(stride) = stride {
            index = self.bin(block, BinOp::Mul, index, stride);
        }
        if !offset {
            return Ok(index);
        }
        let Opnd::Vgpr(v) = ins.src[0] else { return Err("direct: indexed raw address not in a VGPR".into()) };
        let byte = self.read(block, &Opnd::Vgpr(v.checked_add(1).ok_or("direct: raw address past v255")?))?;
        Ok(self.bin(block, BinOp::Add, index, byte))
    }

    /// A raw buffer's byte address (`raw_address`): the vector part, SOFFSET
    /// and the immediate.
    fn raw_address(&mut self, i: usize, block: usize) -> Result<Value, String> {
        let ins = &self.em.insns[i];
        let vector = self.raw_vector_offset(i, block)?;
        let soffset = self.read(block, &ins.src[2])?;
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        let sum = self.bin(block, BinOp::Add, vector, soffset);
        Ok(self.bin(block, BinOp::Add, sum, imm))
    }

    /// `buffer_load_dword*` from a constant buffer indexed per lane
    /// (`Res::CbDyn`): its rows, 16 bytes per IDXEN element.
    fn dynamic_constants(&mut self, i: usize, block: usize, slot: u32) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let (offen, idxen) = (ins.aux.mask & 1 != 0, ins.aux.mask & 2 != 0);
        if (idxen && offen) || !em.zero_buffer_offset(ins) || !m.starts_with("buffer_load_dword") {
            return Err(format!("direct: {m} on a constant buffer in this form"));
        }
        let n = crate::hlsl::Emitter::mubuf_dwords(m).ok_or_else(|| format!("direct: {m} not ported"))?;
        let Opnd::Vgpr(data) = ins.dst[0] else { return Err("direct: buffer data is not a VGPR".into()) };
        data.checked_add(u8::try_from(n - 1).map_err(|_| "direct: too many dwords")?)
            .ok_or("direct: buffer data past v255")?;
        let raster = matches!(em.ex.stage, crate::Stage::Pixel | crate::Stage::Vertex);
        let mut base = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        if offen || idxen {
            let mut v = self.read(block, &ins.src[0])?;
            if raster {
                // Preserve an out-of-range address through the multiply and addition.
                let end = self.dx.i32(if idxen { 4096 } else { 65536 });
                v = self.pick(block, Predicate::Ult, v, end);
            }
            if idxen {
                let sixteen = self.dx.i32(16);
                v = self.bin(block, BinOp::Mul, v, sixteen);
            }
            base = self.bin(block, BinOp::Add, base, v);
        }
        let two = self.dx.i32(2);
        let t = self.bin(block, BinOp::LShr, base, two);
        let handle = self.constant_handle(slot)?;
        let (three, rows) = (self.dx.i32(3), self.dx.i32(4095));
        let mut words = Vec::new();
        for k in 0..n {
            let k = self.dx.i32(k);
            let w = self.bin(block, BinOp::Add, t, k);
            let valid = if raster {
                let end = self.dx.i32(16384);
                Some(self.compare(block, Predicate::Ult, w, end))
            } else {
                None
            };
            let address = if let Some(valid) = valid {
                let zero = self.dx.i32(0);
                self.select(block, valid, w, zero)
            } else {
                w
            };
            let row = self.bin(block, BinOp::LShr, address, two);
            let row = self.bin(block, BinOp::And, row, rows);
            let component = self.bin(block, BinOp::And, address, three);
            let loaded = self.constant_row(block, handle, row);
            let word = self.row_word_at(block, loaded, component);
            words.push(if let Some(valid) = valid {
                let zero = self.dx.i32(0);
                self.select(block, valid, word, zero)
            } else {
                word
            });
        }
        for (k, word) in (0u8..).zip(words) {
            self.write_vector(block, &Opnd::Vgpr(data + k), word)?;
        }
        Ok(block)
    }

    /// `ByteAddressBuffer.Store` of one word.
    pub(super) fn raw_store_word(&mut self, block: usize, handle: Value, address: Value, word: Value) {
        let (void, handle_ty, i8, i32) = (self.dx.t.void, self.dx.t.handle, self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op(
            "dx.op.rawBufferStore.i32",
            void,
            &[handle_ty, i32, i32, i32, i32, i32, i32, i8, i32],
            &[Attr::NoUnwind],
        );
        let undef = self.dx.undef(i32);
        let mask = self.dx.int(i8, 1);
        let align = self.dx.i32(4);
        let call = self.dx.call(f, 140, &[handle, address, undef, word, undef, undef, undef, mask, align]);
        self.body.push(block, call, Some(void));
    }

    /// The typed view the HLSL declares for slot `slot`: `RWBuffer<uint>`
    /// for an atomic view, else four channels of `tbuf_ty`'s type or float.
    pub(super) fn typed_handle(&mut self, slot: u32, uav: bool) -> (Value, u8) {
        let kind = u32::from(uav);
        let register = self.em.register_of(kind, slot);
        let space = self.em.binding_spaces.get(&(kind, slot)).copied().unwrap_or(0);
        let (component, count) = if uav && self.em.tbuf_uint.contains(&slot) {
            (5, 1)
        } else {
            match self.em.tbuf_ty.get(&(uav, slot)) {
                Some(2) => (4, 4),
                Some(_) => (5, 4),
                None => (9, 4),
            }
        };
        (self.handle(Resource { kind: Kind::Typed { uav, shape: 10, component, count }, register, space }), component)
    }

    /// A typed buffer's element at `index`: its four words.
    fn typed_load(&mut self, block: usize, handle: Value, component: u8, index: Value) -> [Value; 4] {
        let float = component == 9;
        let (ret, handle_ty, i32) =
            (if float { self.dx.t.ret_f32 } else { self.dx.t.ret_i32 }, self.dx.t.handle, self.dx.t.i32);
        let name = if float { "dx.op.bufferLoad.f32" } else { "dx.op.bufferLoad.i32" };
        let f = self.dx.op(name, ret, &[handle_ty, i32, i32], &[Attr::NoUnwind, Attr::ReadOnly]);
        let undef = self.dx.undef(i32);
        let call = self.dx.call(f, 68, &[handle, index, undef]);
        let loaded = self.body.push(block, call, Some(ret));
        let ty = if float { self.dx.t.f32 } else { i32 };
        [0, 1, 2, 3].map(|k| {
            let v = self.body.push(block, Instruction::ExtractValue(loaded, vec![k]), Some(ty));
            if float { self.as_bits(block, v) } else { v }
        })
    }

    /// A typed buffer store of four values of the view's type.
    fn typed_store(&mut self, block: usize, handle: Value, component: u8, index: Value, values: [Value; 4]) {
        let float = component == 9;
        let (void, handle_ty, i8, i32) = (self.dx.t.void, self.dx.t.handle, self.dx.t.i8, self.dx.t.i32);
        let ty = if float { self.dx.t.f32 } else { i32 };
        let name = if float { "dx.op.bufferStore.f32" } else { "dx.op.bufferStore.i32" };
        let f = self.dx.op(name, void, &[handle_ty, i32, i32, ty, ty, ty, ty, i8], &[Attr::NoUnwind]);
        let undef = self.dx.undef(i32);
        let mask = self.dx.int(i8, 15);
        let call = self.dx.call(f, 69, &[handle, index, undef, values[0], values[1], values[2], values[3], mask]);
        self.body.push(block, call, Some(void));
    }

    /// `buffer_load_format_*` and `buffer_store_format_*` on a typed buffer.
    fn typed_transfer(&mut self, i: usize, block: usize, slot: u32, uav: bool) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let (offen, idxen) = (ins.aux.mask & 1 != 0, ins.aux.mask & 2 != 0);
        let n =
            channels(m).filter(|_| m.contains("_format_")).ok_or_else(|| format!("direct: typed {m} not ported"))?;
        let d16 = m.contains("_d16");
        if d16 && uav && em.tbuf_uint.contains(&slot) {
            return Err(format!("direct: {m} on an atomic view not ported"));
        }
        let atomic_view = uav && em.tbuf_uint.contains(&slot);
        if offen || ins.aux.imm != 0 || (!atomic_view && !em.zero_buffer_offset(ins)) {
            return Err(format!("direct: typed {m} with an offset not ported"));
        }
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: buffer data is not a VGPR".into()) };
        vd.checked_add(n - 1).ok_or("direct: buffer data past v255")?;
        // Without IDXEN the access addresses element 0.
        let index = if idxen { self.read(block, &ins.src[0])? } else { self.dx.i32(0) };
        let (handle, component) = self.typed_handle(slot, uav);
        if m.starts_with("buffer_store") {
            if !uav {
                return Err(format!("direct: {m} to a read-only typed buffer"));
            }
            let zero = if component == 9 { self.fconst(0) } else { self.dx.i32(0) };
            let mut values = [zero; 4];
            if d16 {
                // Two channels per register, each a binary16 or a 16-bit integer.
                let (mask, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
                let lo = self.body.read(self.vreg(vd), block);
                let mut fields = Vec::new();
                if m == "buffer_store_format_d16_hi_x" {
                    fields.push(self.bin(block, BinOp::LShr, lo, sixteen));
                } else {
                    let hi = if n > 2 { Some(self.body.read(self.vreg(vd + 1), block)) } else { None };
                    for k in 0..n {
                        let word = if k < 2 { lo } else { hi.ok_or("direct: missing d16 register")? };
                        fields.push(if k % 2 == 0 {
                            self.bin(block, BinOp::And, word, mask)
                        } else {
                            self.bin(block, BinOp::LShr, word, sixteen)
                        });
                    }
                }
                for (k, field) in fields.into_iter().enumerate() {
                    values[k] = match (component, em.tbuf_ty.get(&(true, slot))) {
                        (9, _) => self.half_to_f32(block, field),
                        (_, Some(2)) => {
                            let up = self.bin(block, BinOp::Shl, field, sixteen);
                            self.bin(block, BinOp::AShr, up, sixteen)
                        }
                        _ => field,
                    };
                }
                return self.in_exec(block, |l, inside| {
                    l.typed_store(inside, handle, component, index, values);
                    Ok(())
                });
            }
            for k in 0..4u8 {
                if atomic_view {
                    // One channel, written in all four places as DXC writes it.
                    values[usize::from(k)] = self.body.read(self.vreg(vd), block);
                } else if k < n {
                    let bits = self.body.read(self.vreg(vd + k), block);
                    values[usize::from(k)] = if component == 9 { self.as_float(block, bits) } else { bits };
                }
            }
            return self.in_exec(block, |l, inside| {
                l.typed_store(inside, handle, component, index, values);
                Ok(())
            });
        }
        let active = self.active(block);
        let zero = self.dx.i32(0);
        let at = self.select(block, active, index, zero);
        let words = self.typed_load(block, handle, component, at);
        if uav && !atomic_view {
            self.dx.loads_typed_uav();
        }
        if d16 {
            // Each channel's 16 bits, two to a register: a float channel as
            // binary16 (`write_d16`), an integer channel's low half.
            let half = |l: &mut Self, w: Value| {
                if component == 9 {
                    l.f16_bits(block, w, false)
                } else {
                    let mask = l.dx.i32(0xffff);
                    l.bin(block, BinOp::And, w, mask)
                }
            };
            if m == "buffer_load_format_d16_hi_x" {
                let h = half(self, words[0]);
                let cur = self.body.read(self.vreg(vd), block);
                let (mask, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
                let low = self.bin(block, BinOp::And, cur, mask);
                let high = self.bin(block, BinOp::Shl, h, sixteen);
                let v = self.bin(block, BinOp::Or, low, high);
                self.write_vector(block, &Opnd::Vgpr(vd), v)?;
                return Ok(block);
            }
            let halves: Vec<Value> = (0..usize::from(n)).map(|k| half(self, words[k])).collect();
            for (k, pair) in (0u8..).zip(halves.chunks(2)) {
                let v = match pair.get(1) {
                    Some(&hi) => {
                        let sixteen = self.dx.i32(16);
                        let up = self.bin(block, BinOp::Shl, hi, sixteen);
                        self.bin(block, BinOp::Or, pair[0], up)
                    }
                    None => pair[0],
                };
                self.write_vector(block, &Opnd::Vgpr(vd + k), v)?;
            }
            return Ok(block);
        }
        for k in 0..n {
            let value = if atomic_view && k > 0 {
                // The atomic view has one channel; the rest read (0, 0, 1).
                self.dx.i32(u32::from(k == 3))
            } else {
                words[usize::from(k)]
            };
            self.write_vector(block, &Opnd::Vgpr(vd + k), value)?;
        }
        Ok(block)
    }

    /// A structured buffer's word at element `element`, word `word` of its
    /// `words`-word elements (`emit_mubuf` on `Res::Buf`): element
    /// `index + (t + k) / words`, word `(t + k) % words` for the access's
    /// k-th dword, `t` the access's first word past the element's start.
    fn structured_transfer(&mut self, i: usize, block: usize, slot: u32, uav: bool) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let n: u32 = match m.rsplit('_').next() {
            Some("dword") => 1,
            Some("dwordx2") => 2,
            Some("dwordx3") => 3,
            Some("dwordx4") => 4,
            _ => return Err(format!("direct: structured {m} not ported")),
        };
        let load = m.starts_with("buffer_load_");
        if !load && !uav {
            return Err(format!("direct: {m} to a read-only structured buffer"));
        }
        let (offen, idxen) = (ins.aux.mask & 1 != 0, ins.aux.mask & 2 != 0);
        let soffset = if em.zero_buffer_offset(ins) {
            None
        } else {
            let o = ins.src.get(2).copied().ok_or("direct: missing MUBUF SOFFSET")?;
            if !matches!(o, Opnd::Sgpr(_) | Opnd::ConstInt(_)) {
                return Err("direct: MUBUF with a dynamic SOFFSET not ported".into());
            }
            Some(self.read(block, &o)?)
        };
        let a0 = ins.src[0];
        let index = if idxen { self.read(block, &a0)? } else { self.dx.i32(0) };
        let voffset = match (idxen, offen) {
            (_, false) => None,
            (false, true) => Some(self.read(block, &a0)?),
            (true, true) => {
                let Opnd::Vgpr(v) = a0 else { return Err("direct: indexed offset without a VGPR".into()) };
                let next = v.checked_add(1).ok_or("direct: buffer address past v255")?;
                Some(self.read(block, &Opnd::Vgpr(next))?)
            }
        };
        let offset = match (voffset, soffset) {
            (Some(v), Some(s)) => Some(self.bin(block, BinOp::Add, v, s)),
            (v, None) => v,
            (None, s) => s,
        };
        let imm = crate::rdna2::low_word(ins.aux.imm);
        let first = match offset {
            None => self.dx.i32(imm / 4),
            Some(o) => {
                let imm = self.dx.i32(imm);
                let sum = self.bin(block, BinOp::Add, o, imm);
                let two = self.dx.i32(2);
                self.bin(block, BinOp::LShr, sum, two)
            }
        };
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: buffer data is not a VGPR".into()) };
        vd.checked_add(u8::try_from(n - 1).expect("n <= 4")).ok_or("direct: buffer data past v255")?;
        let words = em.sbuf_words((uav, slot)).max(1);
        let handle = self.structured_handle(slot, uav, words);
        let (count, four) = (self.dx.i32(words), self.dx.i32(4));
        let mut places = Vec::new();
        for k in 0..n {
            let k = self.dx.i32(k);
            let q = self.bin(block, BinOp::Add, first, k);
            let (step, word) =
                if words == 1 { (q, self.dx.i32(0)) } else { (self.udiv(block, q, count), self.urem(block, q, count)) };
            let element = self.bin(block, BinOp::Add, index, step);
            let byte = self.bin(block, BinOp::Mul, word, four);
            places.push((element, byte));
        }
        if load {
            // A lane outside EXEC reads nothing; it reads element 0 and discards it.
            let active = self.active(block);
            let zero = self.dx.i32(0);
            for (k, (element, byte)) in (0u8..).zip(places) {
                let e = self.select(block, active, element, zero);
                let b = self.select(block, active, byte, zero);
                let word = self.structured_word(block, handle, e, b);
                self.write_vector(block, &Opnd::Vgpr(vd + k), word)?;
            }
            return Ok(block);
        }
        let values: Vec<Value> =
            (0..u8::try_from(n).expect("n <= 4")).map(|k| self.body.read(self.vreg(vd + k), block)).collect();
        self.in_exec(block, |l, inside| {
            for ((element, byte), value) in places.into_iter().zip(values) {
                l.structured_store_word(inside, handle, element, byte, value);
            }
            Ok(())
        })
    }

    pub(super) fn udiv(&mut self, block: usize, a: Value, b: Value) -> Value {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b))
            && let Some(result) = x.checked_div(y)
        {
            return self.dx.i32(result);
        }
        if let Some(y) = self.known(b).filter(|y| y.is_power_of_two()) {
            let shift = self.dx.i32(y.trailing_zeros());
            return self.bin(block, BinOp::LShr, a, shift);
        }
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::Binary(BinOp::UDiv, a, b), Some(i32))
    }

    pub(super) fn urem(&mut self, block: usize, a: Value, b: Value) -> Value {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b))
            && let Some(result) = x.checked_rem(y)
        {
            return self.dx.i32(result);
        }
        if let Some(y) = self.known(b).filter(|y| y.is_power_of_two()) {
            let mask = self.dx.i32(y - 1);
            return self.bin(block, BinOp::And, a, mask);
        }
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::Binary(BinOp::URem, a, b), Some(i32))
    }

    /// A structured buffer store of one word at element `element`, byte `byte`.
    pub(super) fn structured_store_word(
        &mut self,
        block: usize,
        handle: Value,
        element: Value,
        byte: Value,
        word: Value,
    ) {
        let (void, handle_ty, i8, i32) = (self.dx.t.void, self.dx.t.handle, self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op(
            "dx.op.rawBufferStore.i32",
            void,
            &[handle_ty, i32, i32, i32, i32, i32, i32, i8, i32],
            &[Attr::NoUnwind],
        );
        let undef = self.dx.undef(i32);
        let mask = self.dx.int(i8, 1);
        let align = self.dx.i32(4);
        let call = self.dx.call(f, 140, &[handle, element, byte, word, undef, undef, undef, mask, align]);
        self.body.push(block, call, Some(void));
    }

    /// A buffer atomic the HLSL writes as one `Interlocked*` call, on a raw
    /// UAV or a uint typed UAV, in lanes in EXEC; GLC returns the old value.
    fn buffer_atomic(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        // DXIL `AtomicBinOpCode`; `None` for compare-exchange.
        let op: Option<u32> = match m {
            "buffer_atomic_add" | "buffer_atomic_sub" => Some(0),
            "buffer_atomic_and" => Some(1),
            "buffer_atomic_or" => Some(2),
            "buffer_atomic_xor" => Some(3),
            // The HLSL's compare-exchange loop leaves the signed extremum too.
            "buffer_atomic_smin" => Some(4),
            "buffer_atomic_smax" => Some(5),
            "buffer_atomic_umin" => Some(6),
            "buffer_atomic_umax" => Some(7),
            "buffer_atomic_swap" => Some(8),
            "buffer_atomic_cmpswap" => None,
            _ => return Err(format!("direct: {m} not ported")),
        };
        let (offen, idxen, glc) = (ins.aux.mask & 1 != 0, ins.aux.mask & 2 != 0, ins.aux.mask & 4 != 0);
        let i32 = self.dx.t.i32;
        let undef = self.dx.undef(i32);
        if offen && idxen {
            return Err(format!("direct: {m} with OFFEN and IDXEN not ported"));
        }
        let imm = crate::rdna2::low_word(ins.aux.imm);
        let held = self.res_of(i);
        let res = held.as_deref();
        let scalar_only =
            !offen && !idxen && matches!(res, Some([Res::Buf(_, true)])) && matches!(ins.src[2], Opnd::Sgpr(_));
        let raw = matches!(res, Some([Res::Raw(_, true) | Res::HeapRaw(_)]));
        if !(raw || scalar_only || em.zero_buffer_offset(ins)) {
            return Err(format!("direct: {m} addressing not ported"));
        }
        // A raw buffer takes the address in the first coordinate; a structured
        // one the element, then the byte offset in it.
        let (handle, coord, within) = match res {
            Some([Res::Raw(slot, true)]) if slot & crate::hlsl::bvh_node::SCENE == 0 => {
                let address = self.raw_address(i, block)?;
                (self.raw_handle(*slot, true), address, undef)
            }
            Some([Res::HeapRaw(src)]) => {
                let address = self.raw_address(i, block)?;
                (self.heap_handle(block, crate::hlsl::HeapView::RawRw, *src)?, address, undef)
            }
            Some([Res::TBuf(slot, true)]) if em.tbuf_uint.contains(slot) && (offen || imm == 0) => {
                let index = if offen {
                    let v = self.read(block, &ins.src[0])?;
                    let k = self.dx.i32(imm);
                    let sum = self.bin(block, BinOp::Add, v, k);
                    let two = self.dx.i32(2);
                    self.bin(block, BinOp::LShr, sum, two)
                } else if idxen {
                    self.read(block, &ins.src[0])?
                } else {
                    self.dx.i32(0)
                };
                (self.typed_handle(*slot, true).0, index, undef)
            }
            Some([Res::Buf(slot, true)]) => {
                let words = em.sbuf_words((true, *slot)).max(1);
                let handle = self.structured_handle(*slot, true, words);
                let (count, four) = (self.dx.i32(words), self.dx.i32(4));
                let (element, word) = if offen || scalar_only {
                    let base = if offen { self.read(block, &ins.src[0])? } else { self.read(block, &ins.src[2])? };
                    let k = self.dx.i32(imm);
                    let sum = self.bin(block, BinOp::Add, base, k);
                    let two = self.dx.i32(2);
                    let w = self.bin(block, BinOp::LShr, sum, two);
                    (self.udiv(block, w, count), self.urem(block, w, count))
                } else {
                    let index = if idxen { self.read(block, &ins.src[0])? } else { self.dx.i32(0) };
                    let (step, at) = (self.dx.i32(imm / 4 / words), self.dx.i32(imm / 4 % words));
                    (self.bin(block, BinOp::Add, index, step), at)
                };
                let byte = self.bin(block, BinOp::Mul, word, four);
                (handle, element, byte)
            }
            _ => return Err(format!("direct: {m} on this resource not ported")),
        };
        let vdata = ins.dst[0];
        let mut value = self.read(block, &vdata)?;
        if m == "buffer_atomic_sub" {
            let zero = self.dx.i32(0);
            value = self.bin(block, BinOp::Sub, zero, value);
        }
        let compare = if op.is_none() {
            let Opnd::Vgpr(v) = vdata else { return Err("direct: atomic data is not a VGPR".into()) };
            Some(self.read(block, &Opnd::Vgpr(v.checked_add(1).ok_or("direct: atomic data past v255")?))?)
        } else {
            None
        };
        self.atomic_call(block, handle, op, [coord, within], value, compare, glc.then_some(vdata))
    }

    /// A 32-bit atomic in lanes in EXEC (`atomicBinOp` with DXIL operation
    /// `code`, or compare-exchange); with `returned`, the old value goes there.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn atomic_call(
        &mut self,
        block: usize,
        handle: Value,
        code: Option<u32>,
        [coord, within]: [Value; 2],
        value: Value,
        compare: Option<Value>,
        returned: Option<Opnd>,
    ) -> Result<usize, String> {
        let i32 = self.dx.t.i32;
        let undef = self.dx.undef(i32);
        let old = self.temporary();
        let zero = self.dx.i32(0);
        self.write_scalar(block, &old, zero)?;
        let handle_ty = self.dx.t.handle;
        let block = self.in_exec_then(block, |l, b| {
            let call = match (code, compare) {
                (Some(code), _) => {
                    let f =
                        l.dx.op("dx.op.atomicBinOp.i32", i32, &[handle_ty, i32, i32, i32, i32, i32], &[Attr::NoUnwind]);
                    let code = l.dx.i32(code);
                    l.dx.call(f, 78, &[handle, code, coord, within, undef, value])
                }
                (None, Some(cmp)) => {
                    let f = l.dx.op(
                        "dx.op.atomicCompareExchange.i32",
                        i32,
                        &[handle_ty, i32, i32, i32, i32, i32],
                        &[Attr::NoUnwind],
                    );
                    l.dx.call(f, 79, &[handle, coord, within, undef, cmp, value])
                }
                (None, None) => unreachable!("compare-exchange has its compare value"),
            };
            let result = l.body.push(b, call, Some(i32));
            l.write_scalar(b, &old, result)?;
            Ok(b)
        })?;
        if let Some(to) = returned {
            let value = self.read(block, &old)?;
            self.write_vector(block, &to, value)?;
        }
        Ok(block)
    }

    /// `buffer_load_format_*` / `buffer_store_format_*` with IDXEN through a heap
    /// descriptor (`heap_typed_load`, `heap_typed_store`): a typed view whose
    /// element type the program's uses decide; a store fills a missing alpha with 1.
    fn heap_typed_transfer(&mut self, i: usize, block: usize, src: u16) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        if ins.aux.mask & 1 != 0 || ins.aux.imm != 0 || !em.zero_buffer_offset(ins) {
            return Err(format!("direct: typed heap {m} with a byte offset not ported"));
        }
        if m.contains("_d16") {
            return Err(format!("direct: {m} not ported"));
        }
        let n: u8 = match m.rsplit('_').next() {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return Err(format!("direct: typed heap {m} not ported")),
        };
        let Opnd::Vgpr(vd) = ins.dst[0] else { return Err("direct: bad vdata".into()) };
        vd.checked_add(n - 1).ok_or("direct: data past v255")?;
        let index = self.read(block, &ins.src[0])?;
        if m.starts_with("buffer_store_") {
            let handle = self.heap_handle(block, crate::hlsl::HeapView::TypedRw, src)?;
            let mut values = Vec::new();
            for k in 0..4u8 {
                values.push(if k < n {
                    let bits = self.body.read(self.vreg(vd + k), block);
                    self.as_float(block, bits)
                } else {
                    self.fconst(if k == 3 { 0x3f80_0000 } else { 0 })
                });
            }
            let values = [values[0], values[1], values[2], values[3]];
            return self.in_exec_then(block, |l, b| {
                l.typed_store(b, handle, 9, index, values);
                Ok(b)
            });
        }
        let seen = em.heap_load_ty.get(&i).copied();
        let (view, component) = if seen == Some([false, true, false]) {
            (crate::hlsl::HeapView::TypedUint, 5)
        } else if seen.is_some_and(|seen| seen[1] || seen[2]) {
            return Err(format!("direct: typed heap load at {:#x}: element type is ambiguous", ins.offset));
        } else {
            (crate::hlsl::HeapView::Typed, 9)
        };
        let handle = self.heap_handle(block, view, src)?;
        let active = self.active(block);
        let zero = self.dx.i32(0);
        let at = self.select(block, active, index, zero);
        let words = self.typed_load(block, handle, component, at);
        for k in 0..n {
            self.write_vector(block, &Opnd::Vgpr(vd + k), words[usize::from(k)])?;
        }
        Ok(block)
    }

    /// Encode x / (2^width - 1) in binary32. Scaling the exact integer
    /// conversion by 2^-width keeps its significand. The remaining correction
    /// is the significand divided by the odd denominator, rounded to nearest.
    fn normalized_bits(&mut self, block: usize, x: Value, width: u32) -> Value {
        let max = (1 << width) - 1;
        let f = self.cast_to_float(block, x, true);
        let bits = self.as_bits(block, f);
        let mask = self.dx.i32(0x007f_ffff);
        let fraction = self.bin(block, BinOp::And, bits, mask);
        let leading = self.dx.i32(0x0080_0000);
        let significand = self.bin(block, BinOp::Or, fraction, leading);
        let half = self.dx.i32(max / 2);
        let rounded = self.bin(block, BinOp::Add, significand, half);
        let denominator = self.dx.i32(max);
        let correction = self.bin(block, BinOp::UDiv, rounded, denominator);
        let scale = self.dx.i32(width << 23);
        let scaled = self.bin(block, BinOp::Sub, bits, scale);
        let value = self.bin(block, BinOp::Add, scaled, correction);
        let zero = self.dx.i32(0);
        let empty = self.compare(block, Predicate::Eq, x, zero);
        self.select(block, empty, zero, value)
    }

    /// `tbuffer_load_format_*` (MTBUF loads): one or two packed words at a raw
    /// address, unpacked by the format the instruction names (`emit_mtbuf`).
    pub(super) fn typed_raw_load(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        if ins.op >= 4 {
            return Err(format!("direct: {m} not ported"));
        }
        let handle = match self.res_of(i).as_ref().and_then(|r| r.first()).copied() {
            Some(Res::Raw(slot, false)) if slot & crate::hlsl::bvh_node::SCENE == 0 => self.raw_handle(slot, false),
            Some(Res::HeapRaw(src)) => self.heap_handle(block, crate::hlsl::HeapView::Raw, src)?,
            _ => return Err(format!("direct: {m} on this resource not ported")),
        };
        let [first, second] = ins.raw[..] else { return Err("direct: invalid MTBUF encoding".into()) };
        if ins.aux.mask != 1 || first & 0xc000 != 0 || second & 0x01e0_0000 != 0 || !em.zero_buffer_offset(ins) {
            return Err(format!("direct: {m} addressing or modifiers not ported"));
        }
        let [Opnd::Vgpr(base)] = ins.dst[..] else { return Err("direct: invalid MTBUF destination".into()) };
        base.checked_add(u8::try_from(ins.op).expect("op < 4")).ok_or("direct: data past v255")?;
        let format = ins.aux.imm2;
        if !matches!(format, 13 | 20 | 22 | 23 | 24 | 27 | 29 | 50 | 56 | 60 | 69) {
            return Err(format!("direct: typed buffer format {format} not ported"));
        }
        // `raw_address` with OFFEN alone: VGPR + SOFFSET + offset.
        let vector = self.read(block, &ins.src[0])?;
        let soffset = self.read(block, &ins.src[2])?;
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        let sum = self.bin(block, BinOp::Add, vector, soffset);
        let address = self.bin(block, BinOp::Add, sum, imm);
        // A lane outside EXEC reads nothing: it reads the first words and keeps 0.
        let active = self.active(block);
        let zero = self.dx.i32(0);
        let at = self.select(block, active, address, zero);
        let word = self.raw_word(block, handle, at);
        let packed = self.select(block, active, word, zero);
        let packed1 = if format == 69 {
            let four = self.dx.i32(4);
            let next = self.bin(block, BinOp::Add, at, four);
            let word = self.raw_word(block, handle, next);
            self.select(block, active, word, zero)
        } else {
            zero
        };
        let one_f = self.dx.i32(0x3f80_0000);
        for channel in 0..=ins.op {
            let field = |l: &mut Self, word: Value, shift: u32, mask: u32| {
                let s = l.dx.i32(shift);
                let w = l.bin(block, BinOp::LShr, word, s);
                let m = l.dx.i32(mask);
                l.bin(block, BinOp::And, w, m)
            };
            let value = match format {
                24 if channel < 2 => {
                    let up = self.dx.i32(16 - channel * 16);
                    let sixteen = self.dx.i32(16);
                    let x = self.bin(block, BinOp::Shl, packed, up);
                    let x = self.bin(block, BinOp::AShr, x, sixteen);
                    let minimum = self.dx.i32((-32767i32).cast_unsigned());
                    let clamped = self.pick(block, Predicate::Sgt, x, minimum);
                    self.normalized_bits(block, clamped, 15)
                }
                24 => zero,
                50 => {
                    let max = if channel == 3 { 3 } else { 1023 };
                    let x = field(self, packed, channel * 10, max);
                    self.normalized_bits(block, x, if channel == 3 { 2 } else { 10 })
                }
                56 => {
                    let x = field(self, packed, channel * 8, 255);
                    self.normalized_bits(block, x, 8)
                }
                60 => field(self, packed, channel * 8, 255),
                20 | 22 if channel == 0 => packed,
                20 => self.dx.i32(u32::from(channel == 3)),
                22 => {
                    if channel == 3 {
                        one_f
                    } else {
                        zero
                    }
                }
                13 if channel == 0 => self.half_to_float_bits(block, packed),
                13 => {
                    if channel == 3 {
                        one_f
                    } else {
                        zero
                    }
                }
                69 => {
                    let word = if channel >= 2 { packed1 } else { packed };
                    field(self, word, (channel % 2) * 16, 0xffff)
                }
                23 | 27 | 29 if channel >= 2 => {
                    if channel == 3 {
                        if format == 27 { self.dx.i32(1) } else { one_f }
                    } else {
                        zero
                    }
                }
                23 => {
                    let x = field(self, packed, channel * 16, 0xffff);
                    self.normalized_bits(block, x, 16)
                }
                27 => field(self, packed, channel * 16, 0xffff),
                _ => {
                    let s = self.dx.i32(channel * 16);
                    let x = self.bin(block, BinOp::LShr, packed, s);
                    self.half_to_float_bits(block, x)
                }
            };
            let dst = base + u8::try_from(channel).expect("channel < 4");
            self.write_vector(block, &Opnd::Vgpr(dst), value)?;
        }
        Ok(block)
    }
}
