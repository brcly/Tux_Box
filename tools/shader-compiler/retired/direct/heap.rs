//! The descriptor heap (`ResourceDescriptorHeap`): a guest descriptor load
//! gives a heap index (`tb_heap_index`), and resources are then taken from the
//! heap at that index with the view the HLSL declares (`HeapView`).
use super::Lowering;
use super::dx::{Kind, Resource};
use super::ir::Reg;
use crate::hlsl::{HEAP_TEST_BASE, HEAP_TEST_SLOTS, HeapView, SAMPLER_TEST_BASE, heap_test};
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Predicate, Value};

/// The resource kind of a heap view, from the type the HLSL declares it as.
fn view_kind(view: HeapView) -> Result<Kind, String> {
    let ty = view.hlsl();
    let (uav, rest) = match ty.strip_prefix("RW") {
        Some(rest) => (true, rest),
        None => (false, ty),
    };
    let (class, element) = match rest.split_once('<') {
        Some((class, element)) => (class, element.trim_end_matches('>')),
        None => (rest, ""),
    };
    if class == "ByteAddressBuffer" {
        return Ok(if uav { Kind::RawUav } else { Kind::Raw });
    }
    if class == "ConstantBuffer" {
        return Ok(Kind::Constants(65536));
    }
    let shape = match class {
        "Buffer" => 10,
        "Texture1D" => 1,
        "Texture2D" => 2,
        "Texture3D" => 4,
        "TextureCube" => 5,
        "Texture1DArray" => 6,
        "Texture2DArray" => 7,
        _ => return Err(format!("direct: heap view {ty} not ported")),
    };
    let (component, count) = match element {
        "float4" => (9, 4),
        "uint4" => (5, 4),
        "int4" => (4, 4),
        "uint" => (5, 1),
        _ => return Err(format!("direct: heap view {ty} not ported")),
    };
    Ok(Kind::Typed { uav, shape, component, count })
}

impl Lowering<'_, '_> {
    /// The heap index of guest heap slot `slot` (`tb_heap_index`): through
    /// the runtime's map when the program has one, else the slot itself.
    /// Also return the guest slot used to fetch a buffer stride. The index
    /// map's zero count denotes identity mapping, including for that fetch.
    fn heap_index(&mut self, block: usize, slot: Value, needs_stride: bool) -> Result<(Value, Value), String> {
        let em = self.em;
        if em.resource_heap_base.is_some() && (em.heap_map || !em.compute_heap) {
            let map = self.handle(Resource { kind: Kind::Raw, register: 0, space: 32766 });
            let zero = self.dx.i32(0);
            let count = self.raw_word(block, map, zero);
            let (four, one) = (self.dx.i32(4), self.dx.i32(1));
            let entry = self.bin(block, BinOp::Add, slot, one);
            let at = self.bin(block, BinOp::Mul, entry, four);
            let inside = self.compare(block, Predicate::Ult, slot, count);
            // A slot past the count reads slot 0; never read past the map.
            let safe = self.select(block, inside, at, zero);
            let mapped = self.raw_word(block, map, safe);
            let mapped = self.select(block, inside, mapped, zero);
            let identity = self.compare(block, Predicate::Eq, count, zero);
            let index = self.select(block, identity, slot, mapped);
            let guest = if needs_stride {
                let bounded = self.select(block, inside, slot, zero);
                self.select(block, identity, slot, bounded)
            } else {
                slot
            };
            return Ok((index, guest));
        }
        if em.compute_heap {
            return Ok((slot, slot));
        }
        Err("direct: heap index without a heap".into())
    }

    /// A guest load of a heap descriptor (`Res::HeapLoad`): the destination
    /// gets the heap index of the slot the byte offset names.
    pub(super) fn heap_load(&mut self, i: usize, block: usize, offset: u16) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let Some(Opnd::Sgpr(base)) = ins.dst.first().copied() else {
            return Err("direct: heap descriptor into a special register".into());
        };
        if em.nonuniform_heap_loads.contains(&i) {
            self.nonuniform.insert(base);
        } else {
            self.nonuniform.remove(&base);
        }
        let source = u8::try_from(offset).map_err(|_| "direct: heap offset register")?;
        let mut byte = self.body.read(Reg::S(source), block);
        let imm = crate::rdna2::low_word(ins.aux.imm);
        if imm != 0 {
            let k = self.dx.i32(imm);
            byte = self.bin(block, BinOp::Add, byte, k);
        }
        let five = self.dx.i32(5);
        let slot = self.bin(block, BinOp::LShr, byte, five);
        if em.heap_scene_loads.contains(&i) {
            let table = self.handle(Resource { kind: Kind::Raw, register: 1, space: 901 });
            let (zero, one, four) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(4));
            let count = self.raw_word(block, table, zero);
            let valid = self.compare(block, Predicate::Ult, slot, count);
            let entry = self.bin(block, BinOp::Add, slot, one);
            let offset = self.bin(block, BinOp::Mul, entry, four);
            let safe = self.select(block, valid, offset, zero);
            let value = self.raw_word(block, table, safe);
            let empty = self.dx.i32(256);
            let scene = self.select(block, valid, value, empty);
            self.write_scalar(block, &Opnd::Sgpr(base), scene)?;
            self.write_scalar(block, &Opnd::Sgpr(base + 1), zero)?;
            return Ok(block);
        }
        let needs_stride = em.heap_strides && ins.op == 2;
        let (index, guest) = self.heap_index(block, slot, needs_stride)?;
        if needs_stride {
            if base > 104 {
                return Err("direct: heap stride word outside the scalar registers".into());
            }
            let table = self.handle(Resource { kind: Kind::Raw, register: 1, space: 32766 });
            let four = self.dx.i32(4);
            let address = self.bin(block, BinOp::Mul, guest, four);
            let stride = self.raw_word(block, table, address);
            let mask = self.dx.i32(0x3fff);
            let stride = self.bin(block, BinOp::And, stride, mask);
            let shift = self.dx.i32(16);
            let word = self.bin(block, BinOp::Shl, stride, shift);
            self.write_scalar(block, &Opnd::Sgpr(base + 1), word)?;
        }
        self.write_scalar(block, &Opnd::Sgpr(base), index)?;
        if self.body.track_heap_writes && ins.op == 3 {
            let bit = self.heap_bit(block, slot);
            self.body.write(Reg::HeapWriteBit(base), block, bit);
        }
        Ok(block)
    }

    /// The handle of view `view` of the heap descriptor whose index `sN`
    /// holds (`bind_heap`). In heap test mode the index moves into the view's
    /// region, as the HLSL's does.
    pub(super) fn heap_handle(&mut self, block: usize, view: HeapView, sgpr: u16) -> Result<Value, String> {
        let reg = u8::try_from(sgpr).map_err(|_| "direct: heap index register")?;
        let mut index = self.body.read(Reg::S(reg), block);
        if heap_test() {
            let slots = self.dx.i32(HEAP_TEST_SLOTS);
            let within = self.urem(block, index, slots);
            let start = self.dx.i32(HEAP_TEST_BASE + view as u32 * HEAP_TEST_SLOTS);
            index = self.bin(block, BinOp::Add, start, within);
        }
        // A host wave may contain indices computed by different 64-lane guest mesh waves.
        let nonuniform = self.em.pixel_heap || self.em.ex.stage == crate::Stage::Mesh || self.nonuniform.contains(&reg);
        let kind = view_kind(view)?;
        Ok(self.heap_handle_at(block, index, false, nonuniform, kind))
    }

    /// Binding an image view records its mapped index, including for a writable view.
    pub(super) fn heap_image_handle(
        &mut self,
        block: usize,
        view: HeapView,
        src: u16,
    ) -> Result<(usize, Value), String> {
        let handle = self.heap_handle(block, view, src)?;
        if !self.em.heap_writes {
            return Ok((block, handle));
        }
        let reg = u8::try_from(src).map_err(|_| "direct: heap index register")?;
        let index = self.body.read(Reg::S(reg), block);
        let bit = self.heap_bit(block, index);
        let block = self.note_heap_bit(block, bit, tuxbox_dxbc::heap_writes::READS)?;
        Ok((block, handle))
    }

    fn heap_bit(&mut self, block: usize, slot: Value) -> Value {
        let limit = self.dx.i32(tuxbox_dxbc::heap_writes::SLOTS);
        let known = self.compare(block, Predicate::Ult, slot, limit);
        let (one, zero) = (self.dx.i32(1), self.dx.i32(0));
        let bit = self.bin(block, BinOp::Add, slot, one);
        self.select(block, known, bit, zero)
    }

    /// Atomically set one bit, preserving other lanes' marks in the same word.
    pub(super) fn note_heap_bit(&mut self, block: usize, bit: Value, base: u64) -> Result<usize, String> {
        use tuxbox_dxbc::heap_writes::{REGISTER, SPACE};
        let bitmap = self.handle(Resource { kind: Kind::RawUav, register: REGISTER, space: SPACE });
        let (five, four) = (self.dx.i32(5), self.dx.i32(4));
        let word = self.bin(block, BinOp::LShr, bit, five);
        let offset = self.bin(block, BinOp::Mul, word, four);
        let base = self.dx.i32(u32::try_from(base).expect("bitmap fits in 32 bits"));
        let address = self.bin(block, BinOp::Add, base, offset);
        let (low, one) = (self.dx.i32(31), self.dx.i32(1));
        let shift = self.bin(block, BinOp::And, bit, low);
        let mask = self.bin(block, BinOp::Shl, one, shift);
        // Most invocations revisit an already recorded slot. Only the first
        // observers need an atomic; concurrent setters still preserve all bits.
        let word = self.raw_word(block, bitmap, address);
        let marked = self.bin(block, BinOp::And, word, mask);
        let zero = self.dx.i32(0);
        let missing = self.compare(block, Predicate::Eq, marked, zero);
        self.when(block, missing, |l, inside| {
            let (i32, handle) = (l.dx.t.i32, l.dx.t.handle);
            let f = l.dx.op("dx.op.atomicBinOp.i32", i32, &[handle, i32, i32, i32, i32, i32], &[Attr::NoUnwind]);
            let (or, undef) = (l.dx.i32(2), l.dx.undef(i32));
            let call = l.dx.call(f, 78, &[bitmap, or, address, undef, undef, mask]);
            l.body.push(inside, call, Some(i32));
            Ok(inside)
        })
    }

    /// `createHandleFromHeap` and `annotateHandle`.
    pub(super) fn heap_handle_at(
        &mut self,
        block: usize,
        index: Value,
        sampler: bool,
        nonuniform: bool,
        kind: Kind,
    ) -> Value {
        let (handle, i32, i1) = (self.dx.t.handle, self.dx.t.i32, self.dx.t.i1);
        let f = self.dx.op("dx.op.createHandleFromHeap", handle, &[i32, i1, i1], &[Attr::NoUnwind, Attr::ReadNone]);
        let (s, n) = (self.dx.int(i1, i64::from(sampler)), self.dx.int(i1, i64::from(nonuniform)));
        let call = self.dx.call(f, 218, &[index, s, n]);
        let created = self.body.push(block, call, Some(handle));
        let annotate = self.dx.annotate_call(created, kind);
        self.body.push(block, annotate, Some(handle))
    }

    /// A sampler from the sampler heap at `index` (in test mode, its region).
    pub(super) fn heap_sampler(&mut self, block: usize, index: Value, comparison: bool, nonuniform: bool) -> Value {
        let mut index = index;
        if heap_test() {
            let slots = self.dx.i32(HEAP_TEST_SLOTS);
            let within = self.urem(block, index, slots);
            let start = self.dx.i32(SAMPLER_TEST_BASE + u32::from(comparison) * HEAP_TEST_SLOTS);
            index = self.bin(block, BinOp::Add, start, within);
        }
        self.heap_handle_at(block, index, true, nonuniform, Kind::Sampler { comparison })
    }

    /// `s_buffer_load_*` through a heap buffer (`Res::HeapBuffer`): a raw
    /// view in a compute heap (`(imm + soffset) & ~3`), else a constant view.
    pub(super) fn heap_buffer_constants(
        &mut self,
        ins: &Insn,
        block: usize,
        src: u16,
        offset: Option<Value>,
    ) -> Result<Vec<Value>, String> {
        let em = self.em;
        if em.pixel_heap {
            return Err("direct: pixel heap constant loads not ported".into());
        }
        let n = 1u32 << (ins.op - 8);
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        let sum = match offset {
            Some(o) => self.bin(block, BinOp::Add, imm, o),
            None => imm,
        };
        let mut words = Vec::new();
        if em.compute_heap {
            let handle = self.heap_handle(block, HeapView::Raw, src)?;
            let mask = self.dx.i32(!3);
            let base = self.bin(block, BinOp::And, sum, mask);
            for k in 0..n {
                let step = self.dx.i32(4 * k);
                let at = self.bin(block, BinOp::Add, base, step);
                words.push(self.raw_word(block, handle, at));
            }
            return Ok(words);
        }
        let handle = self.heap_handle(block, HeapView::Constants, src)?;
        let two = self.dx.i32(2);
        let t = self.bin(block, BinOp::LShr, sum, two);
        let three = self.dx.i32(3);
        for k in 0..n {
            let k = self.dx.i32(k);
            let w = self.bin(block, BinOp::Add, t, k);
            let row = self.bin(block, BinOp::LShr, w, two);
            let component = self.bin(block, BinOp::And, w, three);
            let loaded = self.constant_row(block, handle, row);
            words.push(self.row_word_at(block, loaded, component));
        }
        Ok(words)
    }
}
