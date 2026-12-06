//! Data flow through forward EXECZ edges in lane-local pixel code. A skipped
//! wave has empty EXEC throughout the skipped block if each widening uses a
//! mask saved inside that block. Its predicated vector writes are then inert.
//! A scalar mask written along the skipped edge cannot escape its join.
use super::*;

type Definitions = BTreeMap<Reg, Defined>;

#[derive(Clone, Copy)]
enum Step {
    Select(Option<u8>),
    Save(u8),
    Switch { saved: u8, complement: bool },
    Skip(usize),
    Compare,
    Vector,
    Nop,
}

fn decode(l: &Lowering, index: usize, narrow: bool) -> Option<Step> {
    let ins = &l.em.insns[index];
    let m = ins.mnemonic.as_str();
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let andn = if narrow { "s_andn2_b32" } else { "s_andn2_b64" };
    let save = if narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
    let reg = |n: u8| n <= 105 && (narrow || n.is_multiple_of(2));
    match (m, ins.dst.as_slice(), ins.src.as_slice()) {
        (_, _, _) if kill::supported_comparison(ins) => Some(Step::Select(None)),
        (_, [Opnd::Sgpr(n)], [_]) if m == save && reg(*n) => Some(Step::Select(Some(*n))),
        (_, [Opnd::Sgpr(n)], [Opnd::ExecLo]) if m == mov && reg(*n) => Some(Step::Save(*n)),
        (_, [Opnd::ExecLo], [Opnd::Sgpr(n)]) if m == mov => Some(Step::Switch { saved: *n, complement: false }),
        (_, [Opnd::ExecLo], [Opnd::Sgpr(n), Opnd::ExecLo]) if m == andn => {
            Some(Step::Switch { saved: *n, complement: true })
        }
        ("s_cbranch_execz", [], _) if ins.aux.imm > 0 => Some(Step::Skip(branch::target(&l.em.insns, ins).ok()?)),
        ("s_waitcnt" | "s_nop" | "v_nop", _, _) => Some(Step::Nop),
        (_, [Opnd::VccLo | Opnd::Sgpr(_)], _)
            if matches!(ins.enc, Enc::Vopc | Enc::Vop3)
                && m.starts_with("v_cmp_")
                && m.ends_with("32")
                && ins.aux.sdwa.is_none() =>
        {
            Some(Step::Compare)
        }
        (_, [Opnd::Vgpr(_)], _)
            if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
                && !m.starts_with("v_interp")
                && !crate::hlsl::is_quad_exchange(ins)
                && !m.ends_with("_dpp")
                && !l.em.epilog_pack.contains_key(&index) =>
        {
            Some(Step::Vector)
        }
        _ => None,
    }
}

struct Region {
    end: usize,
    saved: u8,
    steps: Vec<Step>,
}

impl Region {
    fn find(q: &QuadExec, l: &Lowering, next_branch: Option<usize>) -> Option<Self> {
        let start = l.current;
        let next = l.em.insns.get(start + 1)?;
        if next.mnemonic != "s_cbranch_execz" || next.aux.imm <= 0 {
            return None;
        }
        let width = if q.narrow { 1 } else { 2 };
        let first = decode(l, start, q.narrow)?;
        let target = branch::target(&l.em.insns, next).ok()?;
        let Step::Switch { saved, .. } = decode(l, target, q.narrow)? else { return None };
        let Step::Select(destination) = first else { return None };
        if !destination.map_or_else(|| q.saved.get(&saved) == Some(&(width, q.exec)), |n| n == saved) {
            return None;
        }
        let limit = next_branch.unwrap_or(l.em.insns.len());
        let mut steps = Vec::new();
        for at in start..limit {
            let step = decode(l, at, q.narrow)?;
            if at >= target && matches!(step, Step::Switch { saved: n, complement: false } if n == saved) {
                return Some(Self { end: at, saved, steps });
            }
            if at > start && (0..width).any(|k| crate::rdna2::clobbers_scalar(&l.em.insns[at], saved + k)) {
                return None;
            }
            steps.push(step);
        }
        None
    }
}

struct Edge {
    start: usize,
    end: usize,
    before: Definitions,
    written: BTreeSet<Reg>,
}

impl Edge {
    fn join(self, q: &mut QuadExec, defined: &mut Definitions) {
        branch::merge_defs(defined, &self.before, &self.written, false);
        q.forget_guard_writes(&self.written);
        defined.retain(|r, _| !self.written.contains(r));
    }
}

impl QuadExec {
    /// A remaining-mask exit may precede the first loop trip. Quads whose
    /// driver is empty can skip the whole region only when all later EXEC
    /// restores are bounded by that driver on every path and iteration.
    pub(in super::super) fn driver_guard(
        &self,
        l: &mut Lowering,
        block: usize,
        target: usize,
        loop_head: Option<usize>,
    ) -> Option<(Value, Value)> {
        let at = l.current;
        if l.em.insns[at].mnemonic != "s_cbranch_scc0" || target <= at {
            return None;
        }
        let writer = l.em.insns[..at].iter().rev().find(|ins| branch::invalidates_condition(ins))?;
        let [Opnd::Sgpr(base)] = writer.dst.as_slice() else { return None };
        if writer.mnemonic != if self.narrow { "s_andn2_b32" } else { "s_andn2_b64" }
            || writer.src != [Opnd::Sgpr(*base), Opnd::ExecLo]
        {
            return None;
        }
        let words = if self.narrow { 1 } else { 2 };
        let &(width, mask) = self.saved.get(base)?;
        if width != words
            || self.mask_scc != Some(mask)
            || !match loop_head {
                Some(head) => {
                    super::super::mask_flow::bounded_driver_exit(&l.em.insns, head, at + 1, target, self.narrow, *base)
                }
                None => super::super::mask_flow::bounded_driver(&l.em.insns, at + 1, target, self.narrow, *base),
            }
        {
            return None;
        }
        let expanded = mask.expanded(l, block);
        let zero = l.dx.i32(0);
        Some((l.compare(block, Predicate::Ne, expanded.bit, zero), mask.bit))
    }

    /// Seed the CFG proof with masks whose current SSA values cannot enable
    /// a quad outside this invocation's entry selection.
    pub(in super::super) fn bounded_region(&self, l: &mut Lowering, block: usize, start: usize, end: usize) -> bool {
        if super::super::mask_flow::bounded(&l.em.insns, start, end, self.narrow) {
            return true;
        }
        let entry = self.exec.expanded(l, block);
        let (zero, one) = (l.dx.i32(0), l.dx.i32(1));
        let width = if self.narrow { 1 } else { 2 };
        let mut aliases = Vec::new();
        for (&base, &(words, mask)) in &self.saved {
            if width == words && (entry.contains(mask) || l.body.mask_contains(entry.bit, mask.bit, zero, one)) {
                aliases.extend(base..base + width);
            }
        }
        if let Some(mask) = self.vcc {
            let current = l.body.read(Reg::VccLo, block);
            if l.body.same_value(mask.bit, current)
                && (entry.contains(mask) || l.body.mask_contains(entry.bit, mask.bit, zero, one))
            {
                aliases.extend(106..106 + width);
            }
        }
        super::super::mask_flow::bounded_with_aliases(&l.em.insns, start, end, self.narrow, &aliases)
    }

    /// A forward empty-EXEC edge can end before any later mask assignment.
    /// The body itself proves that an empty quad stays empty on every path;
    /// ordinary lowering then validates operands and tracks the later restore.
    pub(in super::super) fn bounded_selection(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut Definitions,
    ) -> Result<bool, String> {
        let start = l.current;
        let Some(skip) = l.em.insns.get(start + 1) else { return Ok(false) };
        // A peeled loop condition selects retired lanes, subtracts them from
        // its saved driver, then skips the entire loop when none remain.
        // Its first body restore must bound every subsequent vector action.
        let words = if self.narrow { 1 } else { 2 };
        // A VGPR move can record a result for the retiring lanes. It runs
        // under the selected EXEC before the scalar mask subtraction.
        let retire = (start + 1..l.em.insns.len()).find(|&at| {
            let op = &l.em.insns[at];
            !(matches!(op.mnemonic.as_str(), "s_nop" | "v_nop" | "s_waitcnt")
                || op.mnemonic == "v_mov_b32" && matches!(op.dst.as_slice(), [Opnd::Vgpr(_)]))
        });
        if let Some(at) = retire {
            let writer = &l.em.insns[at];
            if let [Opnd::Sgpr(base)] = writer.dst.as_slice()
                && writer.mnemonic == if self.narrow { "s_andn2_b32" } else { "s_andn2_b64" }
                && writer.src == [Opnd::Sgpr(*base), Opnd::ExecLo]
                && self.saved.get(base).is_some_and(|(width, _)| *width == words)
                && let Some(exit) = l.em.insns.get(at + 1)
                && exit.mnemonic == "s_cbranch_scc0"
                && let Ok(end) = branch::target(&l.em.insns, exit)
                && end > at + 1
                && super::super::mask_flow::bounded_driver(&l.em.insns, at + 2, end, self.narrow, *base)
            {
                return self.loop_selection(l, block, &l.em.insns[start], defined);
            }
            if at > start + 1 && kill::survivor_register(l, at - 1).is_ok() {
                return self.loop_selection(l, block, &l.em.insns[start], defined);
            }
        }
        if skip.mnemonic == "s_cbranch_execz" {
            if skip.aux.imm <= 0 {
                return Ok(false);
            }
            let end = branch::target(&l.em.insns, skip)?;
            if !super::super::mask_flow::bounded(&l.em.insns, start + 2, end, self.narrow) {
                return Ok(false);
            }
        } else {
            // Without an empty-mask edge, scalars execute in every guest
            // wave. Stop at the first mask write; a later branch must receive
            // its own proof rather than being silently skipped here.
            let code = &l.em.insns;
            let next = (start + 1..code.len()).find(|&at| {
                let op = &code[at];
                op.dst.contains(&Opnd::ExecLo)
                    || op.enc == Enc::Exp
                    || op.enc == Enc::Sopp && !matches!(op.mnemonic.as_str(), "s_nop" | "s_waitcnt")
                    || op.mnemonic.contains("saveexec")
                    || op.mnemonic.contains("wrexec")
                    || op.mnemonic.starts_with("v_cmpx_")
            });
            // A nested compare or SAVEEXEC consumes the selected lanes as
            // its own input. Let its normal handler check the next region.
            if !next.is_some_and(|at| {
                let op = &code[at];
                // An SCC back edge confined to scalar instructions runs even
                // with empty EXEC. The loop lowerer validates its operands and
                // induction; the following restore uses normal mask tracking.
                let scalar_loop = matches!(op.mnemonic.as_str(), "s_cbranch_scc0" | "s_cbranch_scc1")
                    && code.get(at + 1).is_some_and(|restore| {
                        restore.mnemonic == if self.narrow { "s_mov_b32" } else { "s_mov_b64" }
                            && restore.dst == [Opnd::ExecLo]
                            && matches!(restore.src.as_slice(), [Opnd::Sgpr(_)])
                    })
                    && branch::target(code, op).is_ok_and(|head| {
                        head > start
                            && head < at
                            && code[head..at]
                                .iter()
                                .all(|ins| super::super::alu::scalar_word_alu(ins) || ins.enc == Enc::Sopc)
                    });
                scalar_loop
                    || op.dst == [Opnd::ExecLo]
                    || kill::supported_comparison(op)
                    || matches!(op.mnemonic.as_str(), "s_and_saveexec_b32" | "s_and_saveexec_b64")
            }) && !super::super::terminal_exports(&l.em.insns, start + 1)
            {
                return Ok(false);
            }
        }
        self.loop_selection(l, block, &l.em.insns[start], defined)
    }

    pub(in super::super) fn lane_region(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut Definitions,
        packs: &mut HashMap<usize, [Value; 2]>,
        next_branch: Option<usize>,
    ) -> Result<Option<(usize, Value)>, String> {
        let Some(region) = Region::find(self, l, next_branch) else { return Ok(None) };
        let start = l.current;
        let width = if self.narrow { 1 } else { 2 };
        let entry = self.exec;
        let before = defined.clone();
        let mut edges: Vec<Edge> = Vec::new();
        let mut saves = BTreeMap::from([(region.saved, (start, entry, before.clone()))]);
        let mut condition = entry.bit;
        for (at, step) in (start..region.end).zip(region.steps) {
            self.forget_partial_definitions(defined);
            while edges.last().is_some_and(|e| e.end == at) {
                edges.pop().expect("pending edge").join(self, defined);
            }
            l.current = at;
            let ins = &l.em.insns[at];
            match step {
                Step::Skip(end) => {
                    if end > edges.last().map_or(region.end, |e| e.end) {
                        return Err("direct: crossing EXECZ edges in a lane-local region".into());
                    }
                    edges.push(Edge { start: at, end, before: defined.clone(), written: BTreeSet::new() });
                }
                Step::Save(n) | Step::Select(Some(n)) => {
                    saves.insert(n, (at, self.exec, defined.clone()));
                    for edge in &mut edges {
                        edge.written.extend((n..n + width).map(Reg::S));
                    }
                    if matches!(step, Step::Save(_)) {
                        self.instruction(l, block, ins, defined, packs)?;
                    } else {
                        let bit = self.select_kill(l, block, ins, defined)?;
                        self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
                        l.body.write(Reg::ExecLo, block, bit);
                        defined.remove(&Reg::Scc);
                    }
                }
                Step::Select(None) => {
                    let bit = kill::compare(l, block, ins, defined)?;
                    self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
                }
                Step::Switch { saved, complement } => {
                    let Some((site, parent, prior)) = saves.get(&saved) else {
                        return Err("direct: EXEC switch uses a mask from outside the lane-local region".into());
                    };
                    if edges.last().is_some_and(|edge| *site <= edge.start)
                        || self.saved.get(&saved) != Some(&(width, *parent))
                    {
                        return Err("direct: EXEC switch might reactivate a lane in a skipped block".into());
                    }
                    // A value first defined in the narrower mask may be missing
                    // in the complementary lanes. Parent definitions stay valid.
                    branch::merge_defs(defined, prior, &BTreeSet::new(), false);
                    self.exec = if complement {
                        let one = l.dx.i32(1);
                        let excluded = l.bin(block, BinOp::Xor, self.exec.bit, one);
                        let bit = l.bin(block, BinOp::And, parent.bit, excluded);
                        defined.remove(&Reg::Scc);
                        Mask { lanes: Lanes::Selected, bit, uniform: None }
                    } else {
                        *parent
                    };
                    l.body.write(Reg::ExecLo, block, self.exec.bit);
                }
                Step::Compare | Step::Vector => {
                    let secondary = super::super::alu::carry_writes(ins, self.narrow);
                    for edge in &mut edges {
                        edge.written.extend(&secondary);
                    }
                    if let Step::Compare = step {
                        for edge in &mut edges {
                            if let Opnd::Sgpr(n) = ins.dst[0] {
                                edge.written.extend((n..n + width).map(Reg::S));
                            } else {
                                edge.written.extend([Reg::VccLo, Reg::VccHi]);
                            }
                        }
                    }
                    if !self.instruction(l, block, ins, defined, packs)? {
                        l.raster_alu_initialized(block, ins, defined)?;
                    }
                }
                Step::Nop => {}
            }
            if at == start {
                condition = self.exec.bit;
            }
        }
        while let Some(edge) = edges.pop() {
            edge.join(self, defined);
        }
        branch::merge_defs(defined, &before, &BTreeSet::new(), false);
        defined.remove(&Reg::Scc);
        self.exec = entry;
        l.body.write(Reg::ExecLo, block, entry.bit);
        Ok(Some((region.end, condition)))
    }
}

impl QuadExec {
    pub(in super::super) fn existing_guard(
        &self,
        at: usize,
        target: usize,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Predicated {
        Predicated {
            start: at,
            target,
            skip: Some(super::super::resource_region::Skip { at, end: target, quad: true }),
            alternate: None,
            entry: self.exec,
            incoming: Vec::new(),
            defined: defined.clone(),
        }
    }

    /// Narrow an already guarded arm without introducing a separate restore.
    /// Only the parent's terminal restore may be shared by these empty edges.
    pub(in super::super) fn narrow_chain(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        target: usize,
    ) -> Result<Option<Predicated>, String> {
        let at = l.current;
        let cmp = &l.em.insns[at];
        let Some(skip) = l.em.insns.get(at + 1) else { return Ok(None) };
        let save = if self.narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
        if !(kill::supported_comparison(cmp) || cmp.mnemonic == save) {
            return Ok(None);
        }
        let skipped = skip.mnemonic == "s_cbranch_execz";
        if skipped {
            if skip.aux.imm <= 0 || branch::target(&l.em.insns, skip)? != target {
                return Ok(None);
            }
            if !super::super::mask_flow::bounded(&l.em.insns, at + 2, target, self.narrow)
                && !super::super::resource_region::fixed_body(l, at + 2, target, false)
            {
                return Ok(None);
            }
        }
        let entry = self.exec;
        let prior = defined.clone();
        let bit = self.select_kill(l, block, cmp, defined)?;
        self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
        l.body.write(Reg::ExecLo, block, bit);
        Ok(Some(Predicated {
            start: at,
            target,
            skip: skipped.then_some(super::super::resource_region::Skip { at: at + 1, end: target, quad: true }),
            alternate: None,
            entry,
            incoming: Vec::new(),
            defined: prior,
        }))
    }
}
