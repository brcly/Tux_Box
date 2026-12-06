//! A whole-wave test inside a selected arm can guard a discard when every
//! selected lane agrees on the comparison. The complement keeps its values.
use super::*;

impl QuadExec {
    pub(in super::super) fn uniform_subset_kill(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        next_branch: Option<usize>,
    ) -> Result<Option<(usize, usize, Value)>, String> {
        let start = l.current;
        let code = &l.em.insns;
        let [save, skip, cmp, mask, branch, _, _, after_kill, ..] = &code[start..] else { return Ok(None) };
        let words = if self.narrow { 1 } else { 2 };
        let save_op = if self.narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
        let and = if self.narrow { "s_and_b32" } else { "s_and_b64" };
        let wqm = if self.narrow { "s_wqm_b32" } else { "s_wqm_b64" };
        let ([Opnd::Sgpr(outer)], [source]) = (save.dst.as_slice(), save.src.as_slice()) else {
            return Ok(None);
        };
        if save.mnemonic != save_op
            || skip.mnemonic != "s_cbranch_execz"
            || cmp.enc != Enc::Vopc
            || !cmp.mnemonic.starts_with("v_cmp_")
            || !cmp.mnemonic.ends_with("_f32")
            || cmp.aux.sdwa.is_some()
            || cmp.dst != [Opnd::VccLo]
            || cmp.src.len() != 2
            || mask.mnemonic != and
            || mask.dst != [Opnd::VccLo]
            || mask.src != [Opnd::ExecLo, Opnd::VccLo]
            || branch.mnemonic != "s_cbranch_vccnz"
            || *outer > 106 - words
            || !self.narrow && !outer.is_multiple_of(2)
        {
            return Ok(None);
        }
        let Ok(live) = kill::survivor_register(l, start + 4) else { return Ok(None) };
        let joined = branch::target(code, skip)?;
        // Some shaders continue in whole-quad mode for derivatives. Others
        // intersect directly with surviving coverage at both restore points.
        let expanded = after_kill.mnemonic == wqm;
        let (temp, active) = if expanded {
            let [Opnd::Sgpr(n)] = after_kill.dst.as_slice() else { return Ok(None) };
            if *n > 106 - words
                || !self.narrow && !n.is_multiple_of(2)
                || [*outer, live].contains(n)
                || after_kill.src != [Opnd::Sgpr(live)]
                || code[joined].mnemonic != wqm
                || code[joined].dst != after_kill.dst
                || code[joined].src != after_kill.src
            {
                return Ok(None);
            }
            (Some(*n), Opnd::Sgpr(*n))
        } else {
            (None, Opnd::Sgpr(live))
        };
        let narrow_at = start + 7 + usize::from(expanded);
        let body = narrow_at + 1;
        let restore = joined + usize::from(expanded);
        if joined < body
            || restore >= next_branch.unwrap_or(code.len())
            || *outer == live
            || branch::target(code, branch)? != body
            || code[narrow_at].mnemonic != and
            || code[narrow_at].dst != [Opnd::ExecLo]
            || code[narrow_at].src != [Opnd::ExecLo, active]
            || code[restore].mnemonic != and
            || code[restore].dst != [Opnd::ExecLo]
            || code[restore].src != [Opnd::Sgpr(*outer), active]
            || !code[body..joined]
                .iter()
                .all(|op| matches!(op.dst.as_slice(), [Opnd::Vgpr(_)]) && uniform_alu_sources(op).is_some())
            || !cmp.src.iter().all(|op| self.uniform_source(l, block, op))
        {
            return Ok(None);
        }

        let mask = self.operand(l, block, source, words, defined).ok_or("direct: missing uniform discard selection")?;
        let selected = self.save_selection(l, block, *outer, words, mask, defined);
        for src in &cmp.src {
            l.check_raster_operand(src, defined)?;
        }
        // The selected lanes agree, and only those lanes can consume this
        // predicate. An empty selection contributes zero without a wave vote.
        let keep = l.float_relation(block, cmp)?;
        let zero = l.dx.i32(0);
        let bits = l.select(block, keep, zero, selected.bit);
        l.current = start + 4;
        let (killed, alive) = self.survivor_guard(l, block, live, words, bits, defined)?;
        let block = branch::surviving_wave(l, block, alive);
        let survivors = self.saved[&live].1;
        let active = if expanded { survivors.expanded(l, block) } else { survivors };
        let narrowed = l.bin(block, BinOp::And, selected.bit, active.bit);
        let bit = l.select(block, keep, selected.bit, narrowed);
        self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
        l.body.write(Reg::ExecLo, block, bit);
        // A guest wave could have skipped the compare and kept its old VCC.
        self.vcc = None;
        defined.remove(&Reg::VccLo);
        defined.remove(&Reg::VccHi);
        if let Some(n) = temp {
            self.clobber(n, words);
            for k in 0..words {
                defined.remove(&Reg::S(n + k));
            }
        }
        let entry = defined.clone();
        for (i, op) in code[body..joined].iter().enumerate() {
            l.current = body + i;
            l.raster_alu_initialized(block, op, defined)?;
        }
        branch::merge_defs(defined, &entry, &BTreeSet::new(), false);
        if let Some(n) = temp {
            self.saved.insert(n, (words, active));
        }
        self.exec = self.saved[outer].1.intersect(l, block, active);
        self.survivor_restore = None;
        l.body.write(Reg::ExecLo, block, self.exec.bit);
        Ok(Some((restore, block, killed)))
    }
}
