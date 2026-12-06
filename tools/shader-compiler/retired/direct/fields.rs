//! Descriptor words a program reads as numbers (`FieldRead`): the HLSL fills
//! them from the bound resource as it loads the descriptor (`emit_texture_size`,
//! `emit_buffer_count`, the zero base of a buffer read through its address),
//! and the lowering fills the same words with `getDimensions`.
use super::Lowering;
use crate::hlsl::FieldRead;
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Type, Value};

impl Lowering<'_, '_> {
    /// Write the pointer base and the resource fields resolved for this load.
    pub(super) fn field_reads(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        if let Some((first, scene)) = em.pointer_base(i) {
            let first = u8::try_from(first).map_err(|_| "direct: pointer base register")?;
            let zero = self.dx.i32(0);
            let base = scene.map_or(zero, |slot| self.scene_base(block, slot));
            self.scalar_word(block, first, 0, base)?;
            self.scalar_word(block, first, 1, zero)?;
        }
        let Some(reads) = em.field_reads.get(&i) else { return Ok(block) };
        for read in reads.clone()?.into_iter().flatten() {
            match read {
                FieldRead::TextureSize { first, uav, slot, dim } => {
                    let (handle, _) = self.image_handle(slot, uav, dim)?;
                    self.write_texture_size(block, first, handle, dim)?;
                }
                FieldRead::HeapTextureSize { first, dim } => {
                    use crate::hlsl::HeapView as V;
                    let view = match dim {
                        0 => V::Tex1D,
                        1 => V::Tex2D,
                        2 => V::Tex3D,
                        3 => V::TexCube,
                        4 => V::Tex1DArray,
                        _ => V::Tex2DArray,
                    };
                    let (_, handle) = self.heap_image_handle(block, view, u16::from(first))?;
                    self.write_texture_size(block, first, handle, dim)?;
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

    /// Pack `GetDimensions` into console descriptor words 1 to 3.
    fn write_texture_size(&mut self, block: usize, first: u8, handle: Value, dim: u32) -> Result<(), String> {
        let zero = self.dx.i32(0);
        let size = self.dimensions(block, handle, zero);
        let width = self.body.push(block, Instruction::ExtractValue(size, vec![0]), Some(self.dx.t.i32));
        // A 1D view has no Y; DXV rejects extracting that undef channel.
        let height = if dim == 0 {
            zero
        } else {
            self.body.push(block, Instruction::ExtractValue(size, vec![1]), Some(self.dx.t.i32))
        };
        // A null view reports no texels; the console's empty
        // descriptor reads as one texel each way.
        let [w, h] = [width, height].map(|v| self.less_one(block, v));
        let (two, three, fourteen, thirty) = (self.dx.i32(2), self.dx.i32(3), self.dx.i32(14), self.dx.i32(30));
        let low = self.bin(block, BinOp::And, w, three);
        let word1 = self.bin(block, BinOp::Shl, low, thirty);
        let high = self.bin(block, BinOp::LShr, w, two);
        let height = self.bin(block, BinOp::Shl, h, fourteen);
        let word2 = self.bin(block, BinOp::Or, high, height);
        self.scalar_word(block, first, 1, word1)?;
        self.scalar_word(block, first, 2, word2)?;
        self.scalar_word(block, first, 3, zero)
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
