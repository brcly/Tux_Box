//! Descriptor words a program reads as numbers (`FieldRead`): the HLSL fills
//! them from the bound resource as it loads the descriptor (`emit_texture_size`,
//! `emit_buffer_count`, the zero base of a buffer read through its address),
//! and the lowering fills the same words with `getDimensions`.
use super::Lowering;
use crate::hlsl::FieldRead;
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Type, Value};

impl Lowering<'_, '_> {
    /// The words the HLSL wrote for descriptor load `i`, as it recorded them.
    pub(super) fn field_reads(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let reads = em.field_reads.get(&i).map_or(&[][..], Vec::as_slice);
        // A buffer read through its address whose descriptor got no zero base
        // is a scene (`bvh_node`).
        let pointed = em.dsel_loads.get(&i).is_some_and(|&(_, id)| em.pointer_loads.values().any(|d| *d == id));
        if pointed && !reads.iter().any(|r| matches!(r, FieldRead::ZeroBase { .. })) {
            // A title scene: its offset in the console-format buffer, then 0.
            let Some(&(first, id)) = em.dsel_loads.get(&i) else {
                return Err("direct: scene base without its load".into());
            };
            let Some(crate::hlsl::Res::Raw(slot, false)) = em.pointer_views.get(&id).copied() else {
                return Err("direct: a pointer view without its base words".into());
            };
            let first = u8::try_from(first).map_err(|_| "direct: scene base register")?;
            let base = self.scene_base(block, slot & !crate::hlsl::bvh_node::SCENE);
            let zero = self.dx.i32(0);
            self.scalar_word(block, first, 0, base)?;
            self.scalar_word(block, first, 1, zero)?;
        }
        for &read in reads {
            match read {
                FieldRead::ZeroBase { first } => {
                    let zero = self.dx.i32(0);
                    self.scalar_word(block, first, 0, zero)?;
                    self.scalar_word(block, first, 1, zero)?;
                }
                FieldRead::TextureSize { first, uav, slot, dim } => {
                    let (handle, _) = self.image_handle(slot, uav, dim)?;
                    let zero = self.dx.i32(0);
                    let size = self.dimensions(block, handle, zero);
                    let [w, h] = [0, 1]
                        .map(|k| self.body.push(block, Instruction::ExtractValue(size, vec![k]), Some(self.dx.t.i32)));
                    // A null view reports no texels; the console's empty
                    // descriptor reads as one texel each way.
                    let [w, h] = [w, h].map(|v| self.less_one(block, v));
                    let (two, three, fourteen, thirty) =
                        (self.dx.i32(2), self.dx.i32(3), self.dx.i32(14), self.dx.i32(30));
                    let low = self.bin(block, BinOp::And, w, three);
                    let word1 = self.bin(block, BinOp::Shl, low, thirty);
                    let high = self.bin(block, BinOp::LShr, w, two);
                    let height = self.bin(block, BinOp::Shl, h, fourteen);
                    let word2 = self.bin(block, BinOp::Or, high, height);
                    self.scalar_word(block, first, 1, word1)?;
                    self.scalar_word(block, first, 2, word2)?;
                    self.scalar_word(block, first, 3, zero)?;
                }
                FieldRead::BufferCount { first, uav, slot, kind } => {
                    let handle = match kind {
                        0 => self.typed_handle(slot, uav).0,
                        1 => self.raw_handle(slot, uav),
                        _ => {
                            let words = em.sbuf_words((uav, slot)).max(1);
                            self.structured_handle(slot, uav, words)
                        }
                    };
                    let undef = self.dx.undef(self.dx.t.i32);
                    let size = self.dimensions(block, handle, undef);
                    let count = self.body.push(block, Instruction::ExtractValue(size, vec![0]), Some(self.dx.t.i32));
                    self.scalar_word(block, first, 2, count)?;
                }
            }
        }
        Ok(block)
    }

    /// `max(v, 1) - 1`.
    fn less_one(&mut self, block: usize, v: Value) -> Value {
        let (zero, one) = (self.dx.i32(0), self.dx.i32(1));
        let empty = self.compare(block, Predicate::Eq, v, zero);
        let less = self.bin(block, BinOp::Sub, v, one);
        self.select(block, empty, zero, less)
    }

    /// `dx.op.getDimensions` of `handle` at mip `mip`.
    pub(super) fn dimensions(&mut self, block: usize, handle: Value, mip: Value) -> Value {
        let i32 = self.dx.t.i32;
        let ty = self.dx.m.ty(Type::Struct(Some("dx.types.Dimensions".into()), vec![i32; 4]));
        let handle_ty = self.dx.t.handle;
        let f = self.dx.op("dx.op.getDimensions", ty, &[handle_ty, i32], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(f, 72, &[handle, mip]);
        self.body.push(block, call, Some(ty))
    }

    /// Scalar register `first + k`.
    fn scalar_word(&mut self, block: usize, first: u8, k: u8, value: Value) -> Result<(), String> {
        let reg = first.checked_add(k).ok_or("direct: descriptor words past s255")?;
        self.body.write(super::ir::Reg::S(reg), block, value);
        Ok(())
    }
}
