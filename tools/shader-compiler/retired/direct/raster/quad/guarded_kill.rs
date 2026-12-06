//! A guarded resource read may compute a second mask that discards pixels.
//! Merge the selected kill bits before testing whether the wave still has a
//! survivor. A quad that skipped the outer arm contributes zero kill bits.
use super::*;

pub(in super::super) struct GuardedKill {
    pub inner: usize,
    pub target: usize,
    scope: branch::Scope,
    entry: Mask,
    live: u8,
    restore: usize,
    scratch: BTreeSet<Reg>,
}

impl GuardedKill {
    pub(in super::super) fn begin(
        l: &mut Lowering,
        block: usize,
        state: &mut branch::State,
        next_branch: Option<usize>,
    ) -> Result<Option<(Self, usize, Value)>, String> {
        let start = l.current;
        let code = &l.em.insns;
        let Some(skip) = code.get(start + 1) else { return Ok(None) };
        if skip.mnemonic != "s_cbranch_execz" || skip.aux.imm <= 0 || !kill::supported_comparison(&code[start]) {
            return Ok(None);
        }
        let target = branch::target(code, skip)?;
        if target >= next_branch.unwrap_or(code.len()) {
            return Ok(None);
        }
        let q = state.quad.as_mut().expect("pixel mask");
        let words = if q.narrow { 1 } else { 2 };
        let and = if q.narrow { "s_and_b32" } else { "s_and_b64" };
        let wqm = if q.narrow { "s_wqm_b32" } else { "s_wqm_b64" };
        let save = if q.narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
        let Some(inner) =
            (start + 2..target).find(|&at| code[at].mnemonic == save || kill::supported_comparison(&code[at]))
        else {
            return Ok(None);
        };
        if inner + 3 > target || !resource_region::fixed_body(l, start + 2, inner, true) {
            return Ok(None);
        }
        let Ok(live) = kill::survivor_register(l, inner) else { return Ok(None) };
        let restore = if code[target].mnemonic == wqm { target + 1 } else { target };
        if restore >= next_branch.unwrap_or(code.len()) {
            return Ok(None);
        }
        let apply = &code[restore];
        let [Opnd::Sgpr(ancestor), Opnd::Sgpr(source)] = apply.src.as_slice() else { return Ok(None) };
        if apply.mnemonic != and || apply.dst != [Opnd::ExecLo] || q.saved.get(ancestor) != Some(&(words, q.exec)) {
            return Ok(None);
        }
        if restore == target {
            if *source != live || *ancestor == live {
                return Ok(None);
            }
        } else {
            let expand = &code[target];
            if expand.src != [Opnd::Sgpr(live)] || expand.dst != [Opnd::Sgpr(*source)] || ancestor == source {
                return Ok(None);
            }
        }
        // Before this common restore, the guest only writes temporary masks
        // and EXEC. Neither temporary mask may supply a value after the join.
        let mut scratch = BTreeSet::new();
        for op in &code[inner + 3..target] {
            match (op.mnemonic.as_str(), op.dst.as_slice(), op.src.as_slice()) {
                (m, [Opnd::Sgpr(n @ 0..=104)], [Opnd::Sgpr(src)])
                    if m == wqm && *src == live && (q.narrow || n.is_multiple_of(2)) =>
                {
                    scratch.extend((*n..*n + words).map(Reg::S));
                }
                (m, [Opnd::ExecLo], [Opnd::ExecLo | Opnd::Sgpr(_), Opnd::Sgpr(_)]) if m == and => {}
                _ => return Ok(None),
            }
        }
        if [live, *ancestor].iter().any(|&n| (n..n + words).any(|r| scratch.contains(&Reg::S(r)))) {
            return Ok(None);
        }
        let entry = q.exec;
        if entry.lanes == Lanes::All {
            q.all_lanes.clone_from(&state.defined);
        }
        let bit = kill::compare(l, block, &code[start], &state.defined)?;
        q.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
        state.defined.remove(&Reg::Scc);
        let active = q.quad_active(l, block);
        let (scope, inside) = branch::Scope::guard(l, block, state, inner + 1, active);
        Ok(Some((Self { inner, target, scope, entry, live, restore, scratch }, inside, active)))
    }

    pub(in super::super) fn finish(
        self,
        l: &mut Lowering,
        block: usize,
        state: &mut branch::State,
    ) -> Result<(usize, Value), String> {
        let q = state.quad.as_mut().expect("pixel mask");
        let selected = q.select_kill(l, block, &l.em.insns[self.inner], &mut state.defined)?;
        let (join, selected) = self.scope.close_selection(l, block, state, selected)?;
        let q = state.quad.as_mut().expect("pixel mask");
        q.forget_guard_writes(&self.scratch);
        state.defined.retain(|reg, _| !self.scratch.contains(reg));
        state.defined.remove(&Reg::Scc);
        let mut before = self.entry;
        if q.killed {
            before.prior();
        }
        q.exec = self.entry;
        let width = if q.narrow { 1 } else { 2 };
        let (killed, alive) = q.survivor_guard(l, join, self.live, width, selected, &mut state.defined)?;
        // The shared AND restores the saved ancestor intersected with
        // the remaining quads. Every vector valid on that ancestor stays
        // defined for its surviving subset, including after earlier kills.
        q.survivor_restore = Some((self.restore, before));
        state.discard = Some(state.discard.map_or(killed, |prior| l.either(join, prior, killed)));
        Ok((branch::surviving_wave(l, join, alive), killed))
    }
}

impl QuadExec {
    /// An unskipped SAVEEXEC selects a subset for a second comparison. Its
    /// all-dead branch tests the whole live wave, even if the subset was empty.
    pub(in super::super) fn subset_kill(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        next_branch: Option<usize>,
    ) -> Result<Option<(usize, usize, Value)>, String> {
        let start = l.current;
        let code = &l.em.insns;
        let [save, copy, cmp, _, _, active, rest @ ..] = &code[start..] else { return Ok(None) };
        let words = if self.narrow { 1 } else { 2 };
        let save_op = if self.narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
        let mov = if self.narrow { "s_mov_b32" } else { "s_mov_b64" };
        let and = if self.narrow { "s_and_b32" } else { "s_and_b64" };
        let ([Opnd::Sgpr(outer)], [source], [Opnd::Sgpr(inner)]) =
            (save.dst.as_slice(), save.src.as_slice(), copy.dst.as_slice())
        else {
            return Ok(None);
        };
        if save.mnemonic != save_op
            || copy.mnemonic != mov
            || copy.src != [Opnd::ExecLo]
            || !kill::supported_comparison(cmp)
            || !matches!(self.exec.lanes, Lanes::Coverage | Lanes::All | Lanes::Survivors)
            || ![*outer, *inner].iter().all(|&n| n <= 106 - words && (self.narrow || n.is_multiple_of(2)))
        {
            return Ok(None);
        }
        let Ok(live) = kill::survivor_register(l, start + 2) else { return Ok(None) };
        let restore = |op: &Insn, reg| {
            op.mnemonic == and && op.dst == [Opnd::ExecLo] && op.src == [Opnd::Sgpr(reg), Opnd::Sgpr(live)]
        };
        if outer == inner || [*outer, *inner].contains(&live) || !restore(active, *inner) {
            return Ok(None);
        }
        let Some(count) = rest
            .iter()
            .position(|op| !matches!(op.dst.as_slice(), [Opnd::Vgpr(2..)]) || uniform_alu_sources(op).is_none())
        else {
            return Ok(None);
        };
        let end = start + 6 + count;
        if !restore(&rest[count], *outer) || next_branch.is_some_and(|at| at <= end) {
            return Ok(None);
        }

        let mask = self.operand(l, block, source, words, defined).ok_or("direct: missing subset discard mask")?;
        let selected = self.save_selection(l, block, *outer, words, mask, defined);
        self.clobber(*inner, words);
        self.saved.insert(*inner, (words, selected));
        for k in 0..words {
            defined.remove(&Reg::S(*inner + k));
        }
        l.body.write(Reg::ExecLo, block, selected.bit);
        l.current = start + 2;
        let bits = kill::compare(l, block, cmp, defined)?;
        let (killed, alive) = self.survivor_guard(l, block, live, words, bits, defined)?;
        let block = branch::surviving_wave(l, block, alive);
        let survivors = self.saved[&live].1;
        self.exec = self.saved[inner].1.intersect(l, block, survivors);
        l.body.write(Reg::ExecLo, block, self.exec.bit);
        let entry = defined.clone();
        for (i, op) in rest[..count].iter().enumerate() {
            l.current = start + 6 + i;
            l.raster_alu_initialized(block, op, defined)?;
        }
        // The complementary survivors kept their incoming VGPR words.
        branch::merge_defs(defined, &entry, &BTreeSet::new(), false);
        self.exec = survivors;
        self.survivor_restore = None;
        l.body.write(Reg::ExecLo, block, survivors.bit);
        Ok(Some((end, block, killed)))
    }
}
