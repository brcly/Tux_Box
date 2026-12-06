//! Remove selected covered lanes while preserving derivative helpers.
use super::*;

impl QuadExec {
    /// EXP's final valid mask removes the other covered pixels. This is used
    /// only after proving that every remaining target shares this exact EXEC.
    pub(in super::super) fn terminal_coverage(&mut self, l: &mut Lowering, block: usize) -> Result<Value, String> {
        let (one, zero) = (l.dx.i32(1), l.dx.i32(0));
        let bit = l.bin(block, BinOp::And, self.coverage, self.exec.bit);
        if self.killed
            && !self
                .saved
                .values()
                .any(|(_, live)| live.lanes == Lanes::Survivors && l.body.mask_contains(live.bit, bit, zero, one))
        {
            return Err("direct: terminal export may restore pixels removed by an earlier discard".into());
        }
        let outside = l.bin(block, BinOp::Xor, self.exec.bit, one);
        let removed = l.bin(block, BinOp::And, self.coverage, outside);
        let killed = l.compare(block, Predicate::Ne, removed, zero);
        self.exec = Mask { lanes: Lanes::Survivors, bit, uniform: None };
        self.killed = true;
        l.body.write(Reg::ExecLo, block, bit);
        Ok(killed)
    }

    /// The kill subtraction and its empty-wave edge only observe covered
    /// pixels. If the live continuation replaces EXEC without reading it,
    /// helpers never observe this CMPX result, even inside WQM.
    pub(in super::super) fn select_survivor_kill(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        live: u8,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<Value, String> {
        let wqm = if self.narrow { "s_wqm_b32" } else { "s_wqm_b64" };
        let restore = l.em.insns[l.current + 3..].iter().find(|op| {
            !(matches!(op.mnemonic.as_str(), "s_nop" | "v_nop" | "s_waitcnt")
                || op.mnemonic == wqm && matches!(op.dst.as_slice(), [Opnd::Sgpr(_)]) && op.src == [Opnd::Sgpr(live)])
        });
        if kill::supported_comparison(ins)
            && ins.src.iter().take(2).any(|op| matches!(op, Opnd::Vgpr(n) if !defined.contains_key(&Reg::V(*n))))
            && restore.is_some_and(|op| {
                op.dst == [Opnd::ExecLo]
                    && matches!(
                        op.mnemonic.as_str(),
                        "s_mov_b32" | "s_mov_b64" | "s_and_b32" | "s_and_b64" | "s_wqm_b32" | "s_wqm_b64"
                    )
                    && op.src.iter().all(|op| matches!(op, Opnd::Sgpr(_)))
            })
        {
            let mut covered = defined.clone();
            let mask = Mask { lanes: Lanes::Coverage, bit: self.coverage, uniform: None };
            self.restore_definitions(l, mask, &mut covered);
            let active = l.bin(block, BinOp::And, self.exec.bit, self.coverage);
            l.body.write(Reg::ExecLo, block, active);
            return kill::compare(l, block, ins, &covered);
        }
        self.select_kill(l, block, ins, defined)
    }

    pub(in super::super) fn survivor_guard(
        &mut self,
        l: &mut Lowering,
        block: usize,
        reg: u8,
        words: u8,
        selected: Value,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(Value, Value), String> {
        self.survivor_guard_after(l, block, reg, words, selected, defined, l.current + 3)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn survivor_guard_after(
        &mut self,
        l: &mut Lowering,
        block: usize,
        reg: u8,
        words: u8,
        selected: Value,
        defined: &mut BTreeMap<Reg, Defined>,
        after: usize,
    ) -> Result<(Value, Value), String> {
        let Some(&(width, entry)) = self.saved.get(&reg) else { return Err("direct: missing saved coverage".into()) };
        let expected = if self.killed { Lanes::Survivors } else { Lanes::Coverage };
        if width != words
            || entry.lanes != expected
            || !matches!(
                self.exec.lanes,
                Lanes::All
                    | Lanes::Coverage
                    | Lanes::Survivors
                    | Lanes::SurvivorQuads
                    | Lanes::PriorSurvivors
                    | Lanes::PriorQuads
                    | Lanes::Selected
                    | Lanes::SelectedQuads
            )
        {
            return Err("direct: pixel kill requires the saved entry mask".into());
        }
        self.remember_full_exec(defined);
        let one = l.dx.i32(1);
        let zero = l.dx.i32(0);
        let keep = l.bin(block, BinOp::Xor, selected, one);
        let keep = l.bin(block, BinOp::And, entry.bit, keep);
        let killed = l.bin(block, BinOp::And, entry.bit, selected);
        let killed = l.compare(block, Predicate::Ne, killed, zero);
        let alive = l.compare(block, Predicate::Ne, keep, zero);
        // An alias of the former live mask can still enable helpers, but it no
        // longer identifies exactly the pixels allowed to export.
        if self.killed {
            for (_, saved) in self.saved.values_mut() {
                saved.prior();
            }
            for (_, lanes, _) in self.broadcasts.values_mut() {
                lanes.prior();
            }
            if let Some(vcc) = &mut self.vcc {
                vcc.prior();
            }
        }
        // CMPX and the all-dead branch do not write VGPRs. A following
        // scalar mask expansion also leaves every pre-kill VGPR untouched.
        // Preserve these definitions only at the first EXEC assignment and
        // only if it enables a subset of the lanes that held them.
        let mut before = self.exec;
        if self.killed {
            before.prior();
        }
        self.survivor_restore =
            l.em.insns
                .iter()
                .enumerate()
                .skip(after)
                .find(|(_, op)| {
                    !(matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop")
                        || matches!(op.mnemonic.as_str(), "s_wqm_b32" | "s_wqm_b64")
                            && matches!(op.dst.as_slice(), [Opnd::Sgpr(_)]))
                })
                .and_then(|(at, op)| {
                    (op.dst == [Opnd::ExecLo]
                        && matches!(op.mnemonic.as_str(), "s_and_b32" | "s_and_b64" | "s_mov_b32" | "s_mov_b64"))
                    .then_some((at, before))
                });
        l.body.write(Reg::ExecLo, block, selected);
        // Whatever CMPX selected is disjoint from the new surviving coverage.
        // Selected helpers may still be needed by a neighboring survivor.
        self.exec = Mask { lanes: Lanes::Removed, bit: selected, uniform: None };
        self.clobber(reg, words);
        // The caller branches on waveAny(keep). Only its nonempty edge
        // continues, so a later wave test of a scalar predicate masked by these
        // lanes (or their expanded quads) can observe that predicate exactly.
        let survivors = Mask { lanes: Lanes::Survivors, bit: keep, uniform: Some(one) };
        self.saved.insert(reg, (words, survivors));
        self.write_saved_mask(l, block, reg, words, survivors);
        for k in 0..words {
            defined.remove(&Reg::S(reg + k));
        }
        self.killed = true;
        Ok((killed, l.wave_any_true_value(block, alive)))
    }
}
