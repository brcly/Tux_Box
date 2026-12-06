//! Constant tables embedded after a program in its code section (`tb_code`):
//! code pointers are byte offsets from the program start, so a reader takes
//! off the program's length before indexing the table that follows it.
use super::Lowering;
use super::ir::Reg;
use crate::rdna2::Opnd;
use tuxbox_dxil::module::{BinOp, Constant, Instruction, Type, Value};

impl Lowering<'_, '_> {
    /// The words after the program, at least one (`ex.isa_data` past `ex.isa`).
    fn code_words(&self) -> Vec<u32> {
        let ex = self.em.ex;
        let words: Vec<u32> = ex
            .isa_data
            .get(ex.isa.len()..)
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words.is_empty() { vec![0] } else { words }
    }

    /// Word `index` of `tb_code`; the table is made the first time.
    fn code_word(&mut self, block: usize, index: Value) -> Value {
        let i32 = self.dx.t.i32;
        let count = u64::try_from(self.code_words().len()).expect("a short table");
        let array = self.dx.m.ty(Type::Array(count, i32));
        let table = match self.code {
            Some(table) => table,
            None => {
                let words: Vec<_> = self
                    .code_words()
                    .into_iter()
                    .map(|w| self.dx.m.constant(Constant::Int(i32, i64::from(w.cast_signed()))))
                    .collect();
                let init = self.dx.m.constant(Constant::Aggregate(array, words));
                let table = Value::Global(self.dx.m.global_constant("tb_code", array, init));
                self.code = Some(table);
                table
            }
        };
        let pointer = self.dx.m.ty(Type::Pointer(i32, 0));
        let zero = self.dx.i32(0);
        let at =
            self.body.push(block, Instruction::GetElementPtr(true, array, vec![table, zero, index]), Some(pointer));
        self.body.push(block, Instruction::Load(i32, at, 3), Some(i32))
    }

    /// The program's length in dwords and the table's.
    fn code_sizes(&self) -> (u32, u32) {
        let program = u32::try_from(self.em.ex.isa.len() / 4).expect("a program under 16 GiB");
        let table = u32::try_from(self.code_words().len()).expect("a short table");
        (program, table)
    }

    /// Word `k` past dword `t` of the code section, wrapped into the table
    /// (`tb_code[(t + k - program) % table]`).
    fn wrapped_code_word(&mut self, block: usize, t: Value, k: u32) -> Value {
        let (program, table) = self.code_sizes();
        let kv = self.dx.i32(k);
        let at = self.bin(block, BinOp::Add, t, kv);
        let start = self.dx.i32(program);
        let at = self.bin(block, BinOp::Sub, at, start);
        let n = self.dx.i32(table);
        let at = self.urem(block, at, n);
        self.code_word(block, at)
    }

    /// `s_load_dword*` from a constant table in the code (`Res::CodeTbl`).
    pub(super) fn code_table_load(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let n = 1u32 << ins.op;
        let Some(Opnd::Sgpr(base)) = ins.dst.first().copied() else {
            return Err("direct: code-table load into a special register".into());
        };
        u8::try_from(u32::from(base) + n - 1).map_err(|_| "direct: code-table load past s255")?;
        let pointer = self.read(block, &ins.src[0])?;
        let two = self.dx.i32(2);
        let mut words = Vec::new();
        if let Some(offset) = em.static_smem_offset(ins) {
            let offset = self.dx.i32(offset);
            let byte = self.bin(block, BinOp::Add, pointer, offset);
            let t = self.bin(block, BinOp::LShr, byte, two);
            for k in 0..n {
                words.push(self.wrapped_code_word(block, t, k));
            }
        } else {
            let reg = em.dynamic_code_offset(i).ok_or("direct: unverified dynamic code-table offset")?;
            let dynamic = self.body.read(Reg::S(reg), block);
            let (imm, length) = (
                self.dx.i32(crate::rdna2::low_word(ins.aux.imm)),
                self.dx.i32(u32::try_from(em.ex.isa.len()).expect("a short program")),
            );
            let byte = self.bin(block, BinOp::Add, pointer, dynamic);
            let byte = self.bin(block, BinOp::Add, byte, imm);
            let byte = self.bin(block, BinOp::Sub, byte, length);
            let t = self.bin(block, BinOp::LShr, byte, two);
            for k in 0..n {
                let kv = self.dx.i32(k);
                let at = self.bin(block, BinOp::Add, t, kv);
                words.push(self.code_word(block, at));
            }
        }
        for (k, word) in (0u8..).zip(words) {
            self.body.write(Reg::S(base + k), block, word);
        }
        Ok(block)
    }

    /// `flat_load_dword*` from a table in the code, at a PC-relative address,
    /// and `flat_load_ushort` from a proven PC-relative half-word table.
    pub(super) fn code_flat_load(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        if ins.raw[0] & (1 << 13) != 0 {
            return Err("direct: FLAT LDS not ported".into());
        }
        let Some(Opnd::Vgpr(vd)) = ins.dst.first().copied() else { return Err("direct: bad FLAT destination".into()) };
        if m == "flat_load_ushort" {
            crate::hlsl::code_table::halfword(&em.insns, i, em.ex.isa.len(), em.ex.isa_data.len())
                .ok_or("direct: halfword load does not address a proven PC-relative table")?;
            let address = self.read(block, &ins.src[0])?;
            let length = self.dx.i32(u32::try_from(em.ex.isa.len()).expect("a short program"));
            let t = self.bin(block, BinOp::Sub, address, length);
            let two = self.dx.i32(2);
            let index = self.bin(block, BinOp::LShr, t, two);
            let word = self.code_word(block, index);
            let (eight, mask) = (self.dx.i32(8), self.dx.i32(0xffff));
            let half = self.bin(block, BinOp::And, t, two);
            let shift = self.bin(block, BinOp::Mul, half, eight);
            let v = self.masked_shift(block, BinOp::LShr, word, shift);
            let v = self.bin(block, BinOp::And, v, mask);
            self.write_vector(block, &Opnd::Vgpr(vd), v)?;
            return Ok(block);
        }
        let n: u8 = match m {
            "flat_load_dword" => 1,
            "flat_load_dwordx2" => 2,
            "flat_load_dwordx3" => 3,
            "flat_load_dwordx4" => 4,
            _ => return Err(format!("direct: {m} not ported")),
        };
        if ins.aux.mask == 1 {
            return Err("direct: scratch-memory load not ported".into());
        }
        if !em.insns.iter().any(|x| x.mnemonic == "s_getpc_b64") {
            return Err("direct: global/flat load in a program that never takes its PC".into());
        }
        vd.checked_add(n - 1).ok_or("direct: data past v255")?;
        let address = self.read(block, &ins.src[0])?;
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        let mut byte = self.bin(block, BinOp::Add, address, imm);
        if ins.src.get(2).is_some_and(|o| *o != Opnd::Null) {
            let extra = self.read(block, &ins.src[2])?;
            byte = self.bin(block, BinOp::Add, byte, extra);
        }
        let two = self.dx.i32(2);
        let t = self.bin(block, BinOp::LShr, byte, two);
        // Every lane reads: the table index wraps into it.
        let words: Vec<Value> = (0..u32::from(n)).map(|k| self.wrapped_code_word(block, t, k)).collect();
        for (k, word) in (0u8..).zip(words) {
            self.write_vector(block, &Opnd::Vgpr(vd + k), word)?;
        }
        Ok(block)
    }
}
