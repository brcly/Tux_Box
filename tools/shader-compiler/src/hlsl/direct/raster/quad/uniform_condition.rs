//! Uniform predicates relative to a selected, potentially empty EXEC mask.
//! A branch needs both the predicate and proof of whether any selected lane exists.
use super::*;

impl QuadExec {
    pub(in super::super) fn clear_condition(&mut self) {
        self.mask_scc = None;
    }

    pub(super) fn mask_condition(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        mask: Mask,
        defined: &mut BTreeMap<Reg, Defined>,
    ) {
        if !matches!(
            ins.mnemonic.as_str(),
            "s_and_b32"
                | "s_and_b64"
                | "s_or_b32"
                | "s_or_b64"
                | "s_xor_b32"
                | "s_xor_b64"
                | "s_andn2_b32"
                | "s_andn2_b64"
                | "s_andn2_wrexec_b32"
                | "s_andn2_wrexec_b64"
                | "s_and_saveexec_b32"
                | "s_and_saveexec_b64"
                | "s_wqm_b32"
                | "s_wqm_b64"
        ) {
            return;
        }
        self.mask_scc = Some(mask);
        l.body.write(Reg::Scc, block, mask.uniform.unwrap_or(mask.bit));
        if mask.uniform.is_some() {
            defined.insert(Reg::Scc, Defined::Word);
        } else {
            defined.remove(&Reg::Scc);
        }
    }

    /// A select of uniform words by a uniform predicate is another broadcast.
    /// Evaluate its scalar without letting helper or masked VGPR bits enter it.
    pub(super) fn uniform_select(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { return Ok(false) };
        if ins.mnemonic != "v_cndmask_b32" || ins.aux.sdwa.is_some() {
            return Ok(false);
        }
        let condition = match (ins.enc, ins.src.as_slice()) {
            (Enc::Vop2, [_, _]) => Opnd::VccLo,
            (Enc::Vop3, [_, _, mask @ (Opnd::Sgpr(_) | Opnd::VccLo)]) => *mask,
            _ => return Ok(false),
        };
        let words = if self.narrow { 1 } else { 2 };
        let predicate = self.relative_operand(l, block, &condition, words, defined).or_else(|| {
            let mask = self.operand(l, block, &condition, words, defined)?;
            (mask.uniform == Some(mask.bit)).then_some(mask.bit)
        });
        let Some(predicate) = predicate else { return Ok(false) };
        if !ins.src[..2].iter().all(|op| self.uniform_source(l, block, op)) {
            return Ok(false);
        }
        let mut inputs = BTreeMap::new();
        for source in &ins.src[..2] {
            l.check_raster_operand(source, defined)?;
            if let Opnd::Vgpr(n) = *source {
                let scalar = self.scalar_value(l, block, n).expect("uniform select operand");
                inputs.insert(Reg::V(n), (l.body.read(Reg::V(n), block), scalar));
            }
        }
        let reg = Reg::V(*dst);
        let prior = l.body.read(reg, block);
        let mask_reg = l.reg(&condition)?;
        let prior_mask = l.body.read(mask_reg, block);
        for (&input, &(_, scalar)) in &inputs {
            l.body.write(input, block, scalar);
        }
        let one = l.dx.i32(1);
        l.body.write(Reg::ExecLo, block, one);
        l.body.write(mask_reg, block, predicate);
        l.instruction(l.current, block)?;
        let scalar = l.body.read(reg, block);
        for (input, (value, _)) in inputs {
            l.body.write(input, block, value);
        }
        l.body.write(mask_reg, block, prior_mask);
        l.body.write(reg, block, prior);
        l.body.write(Reg::ExecLo, block, self.exec.bit);
        l.write_vector(block, &ins.dst[0], scalar)?;
        self.broadcasts.insert(*dst, (l.body.read(reg, block), self.exec, scalar));
        defined.insert(reg, Defined::Word);
        Ok(true)
    }

    pub(in super::super) fn uniform_vcc(
        &self,
        l: &mut Lowering,
        block: usize,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Option<Value> {
        self.operand(l, block, &Opnd::VccLo, if self.narrow { 1 } else { 2 }, defined)?.uniform
    }

    pub(in super::super) fn guarded_vcc(
        &self,
        l: &mut Lowering,
        block: usize,
        defined: &BTreeMap<Reg, Defined>,
        guarded: bool,
    ) -> Option<Value> {
        let mask = self.operand(l, block, &Opnd::VccLo, if self.narrow { 1 } else { 2 }, defined)?;
        mask.uniform.or_else(|| {
            let &(exec, predicate) = self.relative_conditions.get(&mask.bit)?;
            let bounded = l.body.mask_contains(self.exec.bit, mask.bit, l.dx.i32(0), l.dx.i32(1));
            let domain = exec == self.exec.bit || l.body.mask_contains(exec, self.exec.bit, l.dx.i32(0), l.dx.i32(1));
            if !domain || !bounded {
                return None;
            }
            if guarded || self.nonempty() {
                return Some(predicate);
            }
            // A uniform selection can turn all covered lanes off. Its VCC
            // vote is then zero even if the unmasked comparison is true.
            self.exec.uniform.map(|occupied| l.bin(block, BinOp::And, occupied, predicate))
        })
    }

    /// Evaluate a proven uniform comparison without predicating its result.
    /// Restore every temporary substitution before lowering the guest compare.
    pub(super) fn unmasked_comparison(&self, l: &mut Lowering, block: usize, ins: &Insn) -> Result<Value, String> {
        let mut inputs = BTreeMap::new();
        for source in &ins.src[..2] {
            if let Opnd::Vgpr(n) = *source {
                let scalar = self.scalar_value(l, block, n).ok_or("direct: missing uniform comparison input")?;
                inputs.insert(Reg::V(n), (l.body.read(Reg::V(n), block), scalar));
            }
        }
        let dst = l.reg(&ins.dst[0])?;
        let mut outputs = vec![(dst, l.body.read(dst, block))];
        let high = if let Opnd::Sgpr(n) = ins.dst[0] { Reg::S(n + 1) } else { Reg::VccHi };
        outputs.push((high, l.body.read(high, block)));
        let one = l.dx.i32(1);
        l.body.write(Reg::ExecLo, block, one);
        for (&reg, &(_, scalar)) in &inputs {
            l.body.write(reg, block, scalar);
        }
        l.instruction(l.current, block)?;
        let predicate = l.body.read(dst, block);
        for (reg, (prior, _)) in inputs {
            l.body.write(reg, block, prior);
        }
        for (reg, prior) in outputs {
            l.body.write(reg, block, prior);
        }
        l.body.write(Reg::ExecLo, block, self.exec.bit);
        Ok(predicate)
    }

    /// The predicate agrees inside the current EXEC. Complements can have
    /// bits outside that domain; a wave branch must separately prove bounds.
    fn relative_operand(
        &self,
        l: &mut Lowering,
        block: usize,
        op: &Opnd,
        words: u8,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Option<Value> {
        if matches!(op, Opnd::ConstInt(0 | -1)) {
            return Some(l.dx.i32(u32::from(*op == Opnd::ConstInt(-1))));
        }
        let mask = self.operand(l, block, op, words, defined)?;
        if mask.bit == l.dx.i32(0) {
            return Some(mask.bit);
        }
        if mask.bit == self.exec.bit {
            return Some(l.dx.i32(1));
        }
        let &(base, truth) = self.relative_conditions.get(&mask.bit)?;
        (base == self.exec.bit || l.body.mask_contains(base, self.exec.bit, l.dx.i32(0), l.dx.i32(1))).then_some(truth)
    }

    pub(super) fn combine_condition(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        bit: Value,
        defined: &BTreeMap<Reg, Defined>,
    ) {
        let m = ins.mnemonic.as_str();
        if !matches!(
            m,
            "s_and_b32"
                | "s_and_b64"
                | "s_or_b32"
                | "s_or_b64"
                | "s_xor_b32"
                | "s_xor_b64"
                | "s_andn2_b32"
                | "s_andn2_b64"
                | "s_cselect_b32"
                | "s_cselect_b64"
        ) {
            return;
        }
        let words = if self.narrow { 1 } else { 2 };
        let [a, b] = ins.src.as_slice() else { return };
        let Some(left) = self.relative_operand(l, block, a, words, defined) else {
            return;
        };
        let Some(mut right) = self.relative_operand(l, block, b, words, defined) else { return };
        let truth = match m {
            "s_cselect_b32" | "s_cselect_b64" => {
                if defined.get(&Reg::Scc) != Some(&Defined::Word) {
                    return;
                }
                let scc = l.body.read(Reg::Scc, block);
                let zero = l.dx.i32(0);
                let flag = l.compare(block, Predicate::Ne, scc, zero);
                l.select(block, flag, left, right)
            }
            "s_or_b32" | "s_or_b64" => l.bin(block, BinOp::Or, left, right),
            "s_xor_b32" | "s_xor_b64" => l.bin(block, BinOp::Xor, left, right),
            _ => {
                if matches!(m, "s_andn2_b32" | "s_andn2_b64") {
                    let one = l.dx.i32(1);
                    right = l.bin(block, BinOp::Xor, right, one);
                }
                l.bin(block, BinOp::And, left, right)
            }
        };
        self.relative_conditions.insert(bit, (self.exec.bit, truth));
    }
}
