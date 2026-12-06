//! Register tables (`Emitter::vreg_array`, `sreg_array`): a program that
//! addresses registers relatively keeps the register class in a zeroed local
//! array (`tb_v[256]`, `tb_s[128]`), and the relative moves index it.
use super::Lowering;
use super::ir::{Reg, Table};
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{BinOp, Constant, Instruction, Type, Value};

impl Lowering<'_, '_> {
    /// A zeroed local array of `len` words, in the entry block.
    fn table(&mut self, len: u32) -> Table {
        let i32 = self.dx.t.i32;
        let array_ty = self.dx.m.ty(Type::Array(u64::from(len), i32));
        let array_ptr = self.dx.m.ty(Type::Pointer(array_ty, 0));
        let word_ptr = self.dx.m.ty(Type::Pointer(i32, 0));
        let one = self.dx.m.constant(Constant::Int(i32, 1));
        let array = self.body.push(0, Instruction::Alloca(array_ty, one, 3), Some(array_ptr));
        let index: Vec<Value> = (0..len).map(|k| self.dx.i32(k)).collect();
        let table = Table { array, array_ty, word_ptr, index };
        let zero = self.dx.i32(0);
        for k in 0..len {
            let at = self.body.table_word(0, &table, table.index[k as usize]);
            self.body.push(0, Instruction::Store(at, zero, 3), None);
        }
        table
    }

    /// The tables the program needs, made before its registers start.
    pub(super) fn register_tables(&mut self) {
        if self.em.vreg_array {
            let table = self.table(256);
            self.body.vtable = Some(table);
        }
        if self.em.sreg_array {
            let table = self.table(128);
            self.body.stable = Some(table);
        }
        // Paired wave64 keeps both console lanes' registers in `tb_v[256][2]`
        // when a move picks its register by M0 (`paired_wave64::emit_program`).
        if self.em.paired && self.em.insns.iter().any(|i| paired_relative_move(&i.mnemonic)) {
            self.body.vtable = Some(self.table(256));
            self.body.vhtable = Some(self.table(256));
        }
    }

    /// `move_relative` in paired wave64: each console lane's source, from its
    /// table at `(n + M0) & 255` or its register, then each lane in EXEC
    /// writes its destination the same way.
    pub(super) fn paired_relative(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (Some(Opnd::Vgpr(to)), Some(Opnd::Vgpr(from))) = (ins.dst.first().copied(), ins.src.first().copied())
        else {
            return Err("direct: register-relative move with a non-VGPR operand".into());
        };
        let tables = [self.body.vtable.clone(), self.body.vhtable.clone()];
        let [Some(low), Some(high)] = tables else { return Err("direct: paired register tables".into()) };
        let tables = [low, high];
        let m0 = self.body.read(Reg::M0, block);
        let mask = self.dx.i32(255);
        let at = |l: &mut Self, n: u8| {
            let base = l.dx.i32(u32::from(n));
            let sum = l.bin(block, BinOp::Add, base, m0);
            l.bin(block, BinOp::And, sum, mask)
        };
        let (source, destination) = (at(self, from), at(self, to));
        let i32 = self.dx.t.i32;
        // Both lanes are read before either is written.
        let mut values = Vec::new();
        for (lane, table) in tables.iter().enumerate() {
            values.push(if m == "v_movreld_b32" {
                self.body.read(if lane == 0 { Reg::V(from) } else { Reg::Vh(from) }, block)
            } else {
                let word = self.body.table_word(block, table, source);
                self.body.push(block, Instruction::Load(i32, word, 3), Some(i32))
            });
        }
        let mut block = block;
        for (lane, (table, value)) in tables.into_iter().zip(values).enumerate() {
            let exec = self.body.read(if lane == 0 { Reg::ExecLo } else { Reg::ExecHi }, block);
            let bit = self.pair_bit(block, exec);
            let zero = self.dx.i32(0);
            let active = self.compare(block, tuxbox_dxil::module::Predicate::Ne, bit, zero);
            block = self.when(block, active, |l, b| {
                if m == "v_movrels_b32" {
                    l.body.write(if lane == 0 { Reg::V(to) } else { Reg::Vh(to) }, b, value);
                } else {
                    let word = l.body.table_word(b, &table, destination);
                    l.body.push(b, Instruction::Store(word, value, 3), None);
                }
                Ok(b)
            })?;
        }
        Ok(block)
    }
}

/// The register-relative moves paired wave64 lowers (`relative_move`).
pub(super) fn paired_relative_move(m: &str) -> bool {
    matches!(m, "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32")
}

impl Lowering<'_, '_> {
    /// The word of `table` at a run-time index.
    fn table_load(&mut self, block: usize, vector: bool, index: Value) -> Value {
        let table = if vector { self.body.vtable.clone() } else { self.body.stable.clone() }.expect("a register table");
        let at = self.body.table_word(block, &table, index);
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::Load(i32, at, 3), Some(i32))
    }

    fn table_store(&mut self, block: usize, vector: bool, index: Value, value: Value) {
        let table = if vector { self.body.vtable.clone() } else { self.body.stable.clone() }.expect("a register table");
        let at = self.body.table_word(block, &table, index);
        self.body.push(block, Instruction::Store(at, value, 3), None);
    }

    /// `(base + (m0 >> shift & 0x3ff)) & mask`, a register-relative index.
    fn relative(&mut self, block: usize, base: u8, shift: u32, field: bool, mask: u32) -> Value {
        let m0 = self.body.read(Reg::M0, block);
        let offset = if field {
            let s = self.dx.i32(shift);
            let v = self.bin(block, BinOp::LShr, m0, s);
            let f = self.dx.i32(0x3ff);
            self.bin(block, BinOp::And, v, f)
        } else {
            m0
        };
        let b = self.dx.i32(u32::from(base));
        let at = self.bin(block, BinOp::Add, b, offset);
        let mask = self.dx.i32(mask);
        self.bin(block, BinOp::And, at, mask)
    }

    /// `v_movrels_b32`, `v_movreld_b32`, `v_movrelsd_b32`, `v_movrelsd_2_b32`,
    /// `v_swaprel_b32`: reads and writes of `tb_v` at M0-relative registers.
    pub(super) fn vector_relative(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (Some(Opnd::Vgpr(dn)), Some(Opnd::Vgpr(sn))) = (ins.dst.first().copied(), ins.src.first().copied()) else {
            return Err("direct: register-relative move with a non-VGPR operand".into());
        };
        if !self.em.vreg_array || self.em.paired {
            return Err(format!("direct: {m} outside VGPR-array mode not ported"));
        }
        let (src, dst) = match m {
            "v_movrels_b32" => (self.relative(block, sn, 0, true, 255), self.dx.i32(u32::from(dn))),
            "v_movreld_b32" => (self.dx.i32(u32::from(sn)), self.relative(block, dn, 0, true, 255)),
            "v_movrelsd_b32" | "v_swaprel_b32" => {
                (self.relative(block, sn, 0, true, 255), self.relative(block, dn, 0, true, 255))
            }
            _ => (self.relative(block, sn, 0, true, 255), self.relative(block, dn, 16, true, 255)),
        };
        let value = self.table_load(block, true, src);
        if m == "v_swaprel_b32" {
            let other = self.table_load(block, true, dst);
            return self.in_exec_then(block, |l, b| {
                l.table_store(b, true, dst, value);
                l.table_store(b, true, src, other);
                Ok(b)
            });
        }
        self.in_exec_then(block, |l, b| {
            l.table_store(b, true, dst, value);
            Ok(b)
        })
    }

    /// `s_movrels*`, `s_movreld*`, `s_movrelsd_2_b32` on `tb_s`.
    pub(super) fn scalar_relative(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        if !self.em.sreg_array {
            return Err(format!("direct: {m} outside SGPR-array mode not ported"));
        }
        let Some(Opnd::Sgpr(dn)) = ins.dst.first().copied() else {
            return Err("direct: scalar register-relative move with a non-SGPR destination".into());
        };
        let wide = m.ends_with("_b64");
        match m {
            "s_movrels_b32" | "s_movrels_b64" => {
                let Opnd::Sgpr(sn) = ins.src[0] else { return Err("direct: s_movrels with a non-SGPR source".into()) };
                let at = self.relative(block, sn, 0, false, 127);
                let low = self.table_load(block, false, at);
                if wide {
                    let next = self.relative(block, sn.wrapping_add(1), 0, false, 127);
                    let high = self.table_load(block, false, next);
                    self.write_scalar(block, &Opnd::Sgpr(dn), low)?;
                    self.write_scalar(
                        block,
                        &Opnd::Sgpr(dn.checked_add(1).ok_or("direct: s_movrels past s255")?),
                        high,
                    )?;
                } else {
                    self.write_scalar(block, &Opnd::Sgpr(dn), low)?;
                }
            }
            "s_movreld_b32" | "s_movreld_b64" => {
                let a = self.read(block, &ins.src[0])?;
                let high = if wide { Some(self.read(block, &crate::hlsl::hi(&ins.src[0]))?) } else { None };
                let at = self.relative(block, dn, 0, false, 127);
                self.table_store(block, false, at, a);
                if let Some(high) = high {
                    let next = self.relative(block, dn.wrapping_add(1), 0, false, 127);
                    self.table_store(block, false, next, high);
                }
            }
            "s_movrelsd_2_b32" => {
                let Opnd::Sgpr(sn) = ins.src[0] else {
                    return Err("direct: s_movrelsd_2 with a non-SGPR source".into());
                };
                let from = self.relative(block, sn, 0, true, 127);
                let value = self.table_load(block, false, from);
                let to = self.relative(block, dn, 16, true, 127);
                self.table_store(block, false, to, value);
            }
            _ => return Err(format!("direct: {m} not ported")),
        }
        Ok(block)
    }
}
