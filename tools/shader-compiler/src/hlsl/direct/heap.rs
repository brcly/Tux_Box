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
    fn heap_index(&mut self, block: usize, slot: Value) -> Result<Value, String> {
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
            return Ok(self.select(block, identity, slot, mapped));
        }
        if em.compute_heap {
            return Ok(slot);
        }
        Err("direct: heap index without a heap".into())
    }

    /// A guest load of a heap descriptor (`Res::HeapLoad`): the destination
    /// gets the heap index of the slot the byte offset names.
    pub(super) fn heap_load(&mut self, i: usize, block: usize, offset: u16) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        if em.heap_writes || em.heap_strides {
            return Err("direct: heap write notes or stride table not ported".into());
        }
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
        let index = self.heap_index(block, slot)?;
        self.write_scalar(block, &Opnd::Sgpr(base), index)?;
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
        let nonuniform = self.em.pixel_heap || self.nonuniform.contains(&reg);
        let kind = view_kind(view)?;
        Ok(self.heap_handle_at(block, index, false, nonuniform, kind))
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
        // A raw view from the heap doesn't count as a bound raw buffer (flag bit 4).
        self.dx.uses_heap(sampler);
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
