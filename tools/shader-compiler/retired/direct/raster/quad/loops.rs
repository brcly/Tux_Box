//! Single-entry pixel loops with scalar, uniform VCC or shrinking EXEC exits.
//! Each lane keeps its own accumulated VGPRs.
use super::*;

#[cfg(test)]
#[path = "../../../../src/tests/hlsl/pixel_loop_masks.rs"]
mod tests;

pub(in super::super) struct Frame {
    pub latch: usize,
    pub header: usize,
    pub shrinking: bool,
    pub changing_exec: bool,
    single_trip: bool,
    pub lane_read: Option<usize>,
    // A nested group samples the same immutable coordinates as its parent.
    pub stable_samples: Vec<usize>,
    scope: Option<branch::Scope>,
    local_scalars: BTreeSet<Reg>,
    entry: Option<Mask>,
    pub(in super::super) start: usize,
    rounds: Reg,
    driver: Option<u8>,
    driver_coverage: Vec<bool>,
}

pub(in super::super) fn begin(
    l: &mut Lowering,
    before: usize,
    latch: usize,
    state: &mut branch::State,
    guarded_driver: Option<Value>,
    parent_samples: &[usize],
) -> Option<Frame> {
    if let Some(frame) = state.quad.as_mut()?.loop_header(l, before, latch, &mut state.defined, guarded_driver) {
        return Some(frame);
    }
    let quad = state.quad.as_ref()?;
    let proof = quad.independent_waterfall(l, latch, &state.defined, parent_samples)?;
    let entry = quad.exec;
    let zero = l.dx.i32(0);
    let active = if proof.quad_driver.is_some() {
        quad.quad_active(l, before)
    } else {
        l.compare(before, Predicate::Ne, entry.bit, zero)
    };
    let (scope, inside) = branch::Scope::guard_quads(l, before, state, latch, active);
    let header = if let Some(driver) = proof.quad_driver {
        let header = l.body.add_block();
        l.body.push(inside, Instruction::Branch(header.try_into().expect("waterfall header")), None);
        l.body.add_edge(inside, header);
        // Preserve the SSA identity of invariant table bases and sampler slots.
        for &reg in state.defined.keys() {
            if matches!(reg, Reg::S(_)) && !proof.scalars.contains(&reg) {
                let value = l.body.read(reg, inside);
                l.body.write(reg, header, value);
            }
        }
        let q = state.quad.as_mut()?;
        q.remember_full_exec(&state.defined);
        q.remember_definitions(&state.defined);
        q.forget_guard_writes(&proof.scalars);
        q.broadcasts.clear();
        let remaining = Mask { lanes: Lanes::Selected, bit: l.body.read(Reg::ExecLo, header), uniform: None };
        q.exec = remaining;
        q.saved.insert(driver, (if q.narrow { 1 } else { 2 }, remaining));
        header
    } else {
        inside
    };
    Some(Frame {
        latch,
        header,
        shrinking: false,
        changing_exec: true,
        single_trip: proof.quad_driver.is_none(),
        lane_read: Some(proof.read),
        stable_samples: proof.stable_samples,
        scope: Some(scope),
        local_scalars: proof.scalars,
        entry: Some(entry),
        start: l.current,
        rounds: Reg::Guard,
        driver: None,
        driver_coverage: Vec::new(),
    })
}

impl Frame {
    pub(in super::super) fn guards_exec(&self, at: usize) -> bool {
        at.checked_sub(self.start).and_then(|offset| self.driver_coverage.get(offset)).copied().unwrap_or(false)
    }

    pub(in super::super) fn grouped_waterfall(&self) -> bool {
        self.lane_read.is_some() && !self.single_trip
    }

    pub(in super::super) fn finish(
        mut self,
        l: &mut Lowering,
        block: usize,
        state: &mut branch::State,
    ) -> Result<(usize, Value), String> {
        let q = state.quad.as_mut().expect("pixel loop");
        let (mut block, repeat) = if self.grouped_waterfall() {
            // Every trip clears at least its selected lane. At most four trips
            // can execute, independently of the native and guest wave widths.
            let repeat = q.quad_active(l, block);
            let exit = l.body.add_block();
            l.body.push(
                block,
                Instruction::CondBranch(
                    repeat,
                    self.header.try_into().expect("waterfall header"),
                    exit.try_into().expect("waterfall exit"),
                ),
                None,
            );
            l.body.add_edge(block, self.header);
            l.body.add_edge(block, exit);
            l.body.seal(self.header);
            l.body.seal(exit);
            (exit, repeat)
        } else {
            q.loop_latch(l, block, &self, &mut state.defined)?
        };
        if let Some(scope) = self.scope.take() {
            block = scope.close(l, block, state)?;
            state.defined.retain(|reg, _| !self.local_scalars.contains(reg));
            let q = state.quad.as_mut().expect("pixel loop");
            q.forget_guard_writes(&self.local_scalars);
            // The body ran once for every lane in the entry mask; skipped
            // invocations had an empty entry. Its writes remain initialized
            // there, while WREXEC leaves every invocation's EXEC clear.
            q.exec = self.entry.expect("independent waterfall entry");
            q.remember_full_exec(&state.defined);
            q.remember_definitions(&state.defined);
            let zero = l.dx.i32(0);
            q.exec = Mask { lanes: Lanes::Selected, bit: zero, uniform: Some(zero) };
            l.body.write(Reg::ExecLo, block, zero);
        }
        Ok((block, repeat))
    }
}

fn remaining_driver(code: &[Insn], head: usize, latch: usize, narrow: bool) -> Option<u8> {
    if code[latch].mnemonic != "s_cbranch_scc1" {
        return None;
    }
    let writer = code[head..latch].iter().rev().find(|ins| branch::invalidates_condition(ins))?;
    let width = if narrow { "_b32" } else { "_b64" };
    if !writer.mnemonic.ends_with(width)
        || !["s_and_", "s_andn2_", "s_or_", "s_xor_"].iter().any(|op| writer.mnemonic.starts_with(op))
    {
        return None;
    }
    let [Opnd::Sgpr(base @ 0..=105)] = writer.dst.as_slice() else { return None };
    (narrow || base % 2 == 0).then_some(*base)
}

pub(in super::super) fn latches(code: &[Insn]) -> BTreeMap<usize, usize> {
    code.iter()
        .enumerate()
        .filter_map(|(i, ins)| {
            if ins.aux.imm >= 0
                || !matches!(
                    ins.mnemonic.as_str(),
                    "s_cbranch_vccnz" | "s_cbranch_vccz" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_execnz"
                )
            {
                return None;
            }
            let head = branch::target(code, ins).ok()?;
            (head < i).then_some((head, i))
        })
        .collect()
}

/// A loop's trip-limit edge may mark a VGPR before both exits restore
/// coverage. The mask analysis separately checks the bounds of that write.
pub(in super::super) fn retirement_join(code: &[Insn], latch: usize, target: usize, narrow: bool) -> bool {
    target > latch
        && code[target].mnemonic == if narrow { "s_mov_b32" } else { "s_mov_b64" }
        && code[target].dst == [Opnd::ExecLo]
        && matches!(code[target].src.as_slice(), [Opnd::Sgpr(_)])
        && code[latch + 1..target].iter().all(|op| {
            op.mnemonic == "s_nop"
                || op.mnemonic == "v_mov_b32" && op.enc == Enc::Vop1 && op.op == 1
                || op.mnemonic == "s_branch" && op.aux.imm >= 0 && branch::target(code, op).is_ok_and(|to| to <= target)
        })
}

fn loop_predecessors(code: &[Insn], head: usize, latch: usize) -> Option<Vec<Vec<usize>>> {
    let mut predecessors = vec![Vec::new(); latch - head + 1];
    for at in head..latch {
        let ins = &code[at];
        if ins.mnemonic == "s_branch" || ins.mnemonic.starts_with("s_cbranch_") {
            let to = branch::target(code, ins).ok()?;
            if (head..=latch).contains(&to) {
                predecessors[to - head].push(at);
            }
        }
        if !matches!(ins.mnemonic.as_str(), "s_branch" | "s_endpgm") {
            predecessors[at + 1 - head].push(at);
        }
    }
    Some(predecessors)
}

/// Only the last reaching physical writes determine the back edge's type.
/// Earlier descriptor/numeric uses of the same SGPRs may be overwritten by
/// a complete mask on every path. A partial write or bypass keeps the refusal.
fn mask_backedge(
    code: &[Insn],
    predecessors: &[Vec<usize>],
    head: usize,
    latch: usize,
    base: u8,
    words: u8,
    narrow: bool,
) -> bool {
    let mut pending = predecessors[latch - head].clone();
    let mut seen = BTreeSet::new();
    while let Some(at) = pending.pop() {
        if !seen.insert(at) {
            continue;
        }
        let ins = &code[at];
        if (0..words).any(|k| crate::rdna2::clobbers_scalar(ins, base + k)) {
            // Removing lanes preserves the register's type only if its old
            // value was itself a mask on every path into the subtraction.
            if ins.mnemonic == if narrow { "s_andn2_b32" } else { "s_andn2_b64" }
                && ins.dst == [Opnd::Sgpr(base)]
                && ins.src == [Opnd::Sgpr(base), Opnd::ExecLo]
            {
                pending.extend(&predecessors[at - head]);
                continue;
            }
            let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
            let save = if narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
            let mask = ins.dst == [Opnd::Sgpr(base)]
                && (ins.mnemonic == mov && ins.src == [Opnd::ExecLo]
                    || ins.mnemonic == save
                    || matches!(ins.enc, Enc::Vopc | Enc::Vop3)
                        && ins.mnemonic.starts_with("v_cmp_")
                        && ins.mnemonic.ends_with("32")
                        && ins.aux.sdwa.is_none());
            if !mask {
                return false;
            }
        } else {
            pending.extend(&predecessors[at - head]);
        }
    }
    true
}

fn clears_driver(code: &[Insn], base: u8, narrow: bool) -> bool {
    let words = if narrow { 1 } else { 2 };
    let and = if narrow { "s_and_b32" } else { "s_and_b64" };
    let andn = if narrow { "s_andn2_b32" } else { "s_andn2_b64" };
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    code.iter().filter(|ins| (0..words).any(|k| crate::rdna2::clobbers_scalar(ins, base + k))).all(|ins| {
        ins.dst == [Opnd::Sgpr(base)]
            && (ins.mnemonic == mov && ins.src == [Opnd::ConstInt(0)]
                || matches!(ins.src.as_slice(), [Opnd::Sgpr(reg), _] if *reg == base)
                    && (ins.mnemonic == and || ins.mnemonic == andn))
    })
}

impl QuadExec {
    pub(in super::super) fn loop_header(
        &mut self,
        l: &mut Lowering,
        before: usize,
        latch: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        guarded_driver: Option<Value>,
    ) -> Option<Frame> {
        if self.one_trip_waterfall(l, before, latch) {
            return Some(Frame {
                latch,
                header: before,
                shrinking: false,
                changing_exec: true,
                single_trip: true,
                lane_read: None,
                stable_samples: Vec::new(),
                scope: None,
                local_scalars: BTreeSet::new(),
                entry: None,
                start: l.current,
                rounds: Reg::Guard,
                driver: None,
                driver_coverage: Vec::new(),
            });
        }
        let scalar_loop = matches!(l.em.insns[latch].mnemonic.as_str(), "s_cbranch_scc0" | "s_cbranch_scc1");
        let driver = remaining_driver(&l.em.insns, l.current, latch, self.narrow);
        let shrinking = l.em.insns[latch].mnemonic == "s_cbranch_execnz" || driver.is_some();
        let words = if self.narrow { 1 } else { 2 };
        if let Some(base) = driver {
            let zero = l.dx.i32(0);
            let initialized_mask = self.saved.get(&base).is_some_and(|(width, _)| *width == words);
            let initialized_zero = (base..base + words)
                .all(|n| defined.get(&Reg::S(n)) == Some(&Defined::Word) && l.body.read(Reg::S(n), before) == zero);
            if !initialized_mask && !initialized_zero {
                return None;
            }
        }
        let full = self.exec.lanes == Lanes::All || !shrinking && self.exec.lanes == Lanes::SurvivorQuads;
        // A scalar loop does not change EXEC. A surrounding resource guard
        // may select only some quads, and vector writes still keep each
        // inactive lane's incoming value on every trip.
        if !(full || scalar_loop || shrinking) {
            return None;
        }
        // If a quad becomes empty, a later trip cannot reactivate it from
        // an outside mask. Other quads can keep executing the guest loop.
        if shrinking {
            let bounded = if let Some(base) = driver {
                super::super::mask_flow::bounded_driver(&l.em.insns, l.current, latch + 1, self.narrow, base)
            } else {
                super::super::mask_flow::bounded(&l.em.insns, l.current, latch + 1, self.narrow)
            };
            if !bounded {
                return None;
            }
        }
        let body = &l.em.insns[l.current..latch];
        let changing_exec = body.iter().any(|ins| {
            ins.dst.contains(&Opnd::ExecLo)
                || ins.mnemonic.starts_with("v_cmpx_")
                || ins.mnemonic.contains("saveexec")
                || ins.mnemonic.contains("wrexec")
        });
        let and = if self.narrow { "s_and_b32" } else { "s_and_b64" };
        let mut scalar_writes = BTreeSet::new();
        for (i, ins) in body.iter().enumerate() {
            scalar_writes.extend(super::super::alu::carry_writes(ins, self.narrow));
            if crate::hlsl::direct::flow::implicit_sample(ins) && !full {
                return None;
            }
            let numeric = matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
                && (uniform_alu_sources(ins).is_some()
                    || ins.mnemonic == "v_cndmask_b32"
                    || ins.mnemonic == "v_fma_mix_f32"
                    || super::super::alu::vector_pair(ins));
            let sample = (full && ins.mnemonic == "image_sample"
                || matches!(ins.mnemonic.as_str(), "image_sample_l" | "image_sample_lz" | "image_sample_d"))
                && ins.enc == Enc::Mimg
                && ins.raw[1] >> 31 == 0
                && matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)]);
            // MUBUF opcodes 0..=3 read one to four channels. A fixed SRV
            // has one binding across trips. The buffer emitter masks the
            // element index and preserves the old VGPR in inactive lanes.
            let typed_srv_load = ins.enc == Enc::Mubuf
                && ins.op <= 3
                && matches!(l.em.res.get(&(l.current + i)).map(Vec::as_slice), Some([Res::TBuf(_, false)]));
            let scalar = matches!(ins.dst.as_slice(), [Opnd::Sgpr(_)]) && super::super::alu::scalar_word_alu(ins);
            let scalar_compare = ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_");
            let scalar_load = ins.enc == Enc::Smem
                && (ins.op <= 4
                    || (8..=12).contains(&ins.op)
                        && matches!(
                            l.em.res.get(&(l.current + i)).map(Vec::as_slice),
                            Some([Res::Cb(_) | Res::Raw(_, false) | Res::Buf(_, false)])
                        ));
            if let [Opnd::Sgpr(dst)] = ins.dst.as_slice() {
                let width = if ins.enc == Enc::Smem {
                    1 << (ins.op % 8)
                } else if ins.mnemonic.ends_with("64") || !self.narrow && ins.mnemonic.starts_with("v_cmp_") {
                    2
                } else {
                    1
                };
                scalar_writes.extend((*dst..dst.checked_add(width)?).map(Reg::S));
            }
            let compare = ins.mnemonic.starts_with("v_cmp_")
                && ins.mnemonic.ends_with("32")
                && matches!(ins.enc, Enc::Vopc | Enc::Vop3)
                && matches!(ins.dst.as_slice(), [Opnd::VccLo | Opnd::Sgpr(_)])
                && ins.aux.sdwa.is_none();
            let mask = ins.mnemonic == and
                && (ins.dst == [Opnd::VccLo] || shrinking && ins.dst == [Opnd::ExecLo])
                && ins.src == [Opnd::ExecLo, Opnd::VccLo];
            let selection = kill::supported_comparison(ins) || ins.mnemonic.starts_with("s_and_saveexec_");
            let mask_alu = matches!(
                ins.mnemonic.as_str(),
                "s_mov_b32"
                    | "s_mov_b64"
                    | "s_cselect_b32"
                    | "s_cselect_b64"
                    | "s_and_b32"
                    | "s_and_b64"
                    | "s_or_b32"
                    | "s_or_b64"
                    | "s_xor_b32"
                    | "s_xor_b64"
                    | "s_andn2_b32"
                    | "s_andn2_b64"
                    | "s_wqm_b32"
                    | "s_wqm_b64"
            );
            let internal = (branch::conditional(ins)
                || matches!(ins.mnemonic.as_str(), "s_cbranch_execnz" | "s_cbranch_execz"))
                && branch::target(&l.em.insns, ins).is_ok_and(|target| {
                    target > l.current
                        && (target <= latch + 1
                            || ins.mnemonic == "s_cbranch_scc0"
                                && retirement_join(&l.em.insns, latch, target, self.narrow))
                });
            let forward_jump = ins.mnemonic == "s_branch"
                && ins.aux.imm >= 0
                && branch::target(&l.em.insns, ins).is_ok_and(|target| target <= latch);
            // The ordinary lowering still validates operands, descriptors,
            // initialization and opcode support. A uniform latch lets
            // all quads execute these instructions on the same loop trip.
            let ordinary = !shrinking
                && matches!(
                    ins.enc,
                    Enc::Sop1
                        | Enc::Sop2
                        | Enc::Sopk
                        | Enc::Sopc
                        | Enc::Smem
                        | Enc::Vop1
                        | Enc::Vop2
                        | Enc::Vop3
                        | Enc::Vopc
                        | Enc::Vinterp
                        | Enc::Mimg
                        | Enc::Mubuf
                        | Enc::Mtbuf
                        | Enc::Ds
                );
            if l.em.epilog_pack.contains_key(&(l.current + i))
                || !(numeric
                    || sample
                    || typed_srv_load
                    || super::super::resources::buffer_atomic(ins)
                    || super::super::resources::texture_atomic(ins)
                    || scalar
                    || scalar_compare
                    || scalar_load
                    || compare
                    || mask
                    || selection
                    || mask_alu
                    || internal
                    || forward_jump
                    || ordinary
                    || matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop"))
            {
                return None;
            }
        }
        let mut aliases = BTreeSet::new();
        for (&base, &(width, mask)) in &self.saved {
            if width == words && l.body.same_value(mask.bit, self.exec.bit) {
                aliases.extend(base..base + words);
            }
        }
        if self.vcc.is_some_and(|mask| l.body.same_value(mask.bit, self.exec.bit)) {
            aliases.extend(106..106 + words);
        }
        let quads =
            matches!(self.exec.lanes, Lanes::All | Lanes::SelectedQuads | Lanes::SurvivorQuads | Lanes::PriorQuads);
        let entry_masks =
            super::super::mask_equal::entry_masks(&l.em.insns, l.current, latch + 1, self.narrow, &aliases, quads);
        let invariant_exec = !changing_exec || !shrinking && entry_masks.as_ref().is_some_and(|masks| masks[0]);
        let mut vector_writes = BTreeSet::new();
        for ins in body.iter().filter(|ins| ins.mnemonic != "v_nop") {
            if let [Opnd::Vgpr(dst)] = ins.dst.as_slice() {
                for k in 0..crate::hlsl::heap_offsets::result_words(ins).max(1) {
                    vector_writes.insert(dst.checked_add(u8::try_from(k).ok()?)?);
                }
            }
        }
        // A monotone driver phi still selects only lanes of its initial
        // value. Invariant vector words initialized there remain valid after
        // a later restore through that phi, even when incoming EXEC held the
        // disjoint set of lanes retired by the peeled entry test.
        let driver_values = driver.and_then(|base| {
            if !clears_driver(body, base, self.narrow) {
                return None;
            }
            let &(width, mask) = self.saved.get(&base)?;
            if width != words {
                return None;
            }
            let mut known = BTreeMap::new();
            self.restore_definitions(l, mask, &mut known);
            known.retain(|reg, _| matches!(reg, Reg::V(n) if !vector_writes.contains(n)));
            Some((mask.bit, known))
        });
        let driver_coverage = driver
            .and_then(|driver| {
                let first = body.first()?;
                let [Opnd::Sgpr(saved), Opnd::Sgpr(source)] = first.src.as_slice() else { return None };
                if *source != driver
                    || first.mnemonic != and
                    || first.dst != [Opnd::ExecLo]
                    || !clears_driver(body, driver, self.narrow)
                {
                    return None;
                }
                let &(width, selected) = self.saved.get(&driver)?;
                let &(saved_width, parent) = self.saved.get(saved)?;
                if width != words
                    || saved_width != words
                    || guarded_driver != Some(selected.bit)
                    || !(parent.contains(selected)
                        || l.body.mask_contains(parent.bit, selected.bit, l.dx.i32(0), l.dx.i32(1)))
                {
                    return None;
                }
                super::super::mask_equal::driver_coverage(&l.em.insns, l.current, latch, self.narrow, *saved, driver)
            })
            .unwrap_or_default();
        // A back-edge-only restore can consume a mask from the last trip.
        // Preserve a mask phi only when every overlapping writer produces
        // a lane predicate or saves the full EXEC at this wave width.
        let predecessors = loop_predecessors(&l.em.insns, l.current, latch)?;
        let vcc_written = body.iter().any(super::super::alu::writes_vcc);
        // A normalized entry predicate can be loop-carried if the final
        // writer also produces a complete predicate. On a straight-line body
        // every trip reaches that writer. CMPX writes EXEC alone.
        let carry_vcc = defined.get(&Reg::VccLo) == Some(&Defined::Word)
            && (!vcc_written
                || !body.iter().any(|ins| ins.mnemonic.starts_with("s_cbranch_") || ins.mnemonic == "s_branch")
                    && body.iter().rev().find(|ins| super::super::alu::writes_vcc(ins)).is_some_and(|ins| {
                        ins.mnemonic.starts_with("v_cmp_") && ins.dst == [Opnd::VccLo]
                            || super::super::alu::carry_mask(ins) == Some(Opnd::VccLo)
                    }));
        let carried_masks: Vec<_> = self
            .saved
            .iter()
            .filter_map(|(&base, &(width, _))| {
                (width == words
                    && scalar_writes.contains(&Reg::S(base))
                    && mask_backedge(&l.em.insns, &predecessors, l.current, latch, base, width, self.narrow))
                .then_some(base)
            })
            .collect();
        // These writes are numeric on every trip. A descriptor or saved mask
        // in the same scalar registers cannot retain its entry interpretation.
        self.forget_guard_writes(&scalar_writes);
        defined.retain(|reg, value| !scalar_writes.contains(reg) || *value == Defined::Word);
        // A header phi is uniform only when both its incoming values are
        // uniform. Remove a candidate if any update can introduce lane data,
        // then propagate the loss through its dependent registers.
        let entry_broadcasts: BTreeMap<_, _> = self
            .broadcasts
            .keys()
            .copied()
            .filter_map(|n| self.scalar_value(l, before, n).map(|scalar| (n, scalar)))
            .collect();
        let mut uniform: BTreeSet<_> = entry_broadcasts.keys().copied().collect();
        loop {
            let count = uniform.len();
            for (at, ins) in body.iter().enumerate() {
                let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { continue };
                if ins.mnemonic == "v_nop" {
                    continue;
                }
                let stays_uniform = uniform_alu_sources(ins).is_some_and(|mut src| {
                    src.all(|op| match op {
                        Opnd::Vgpr(n) => uniform.contains(n),
                        Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => true,
                        Opnd::VccLo
                        | Opnd::VccHi
                        | Opnd::ExecLo
                        | Opnd::ExecHi
                        | Opnd::M0
                        | Opnd::Scc
                        | Opnd::Null
                        | Opnd::Raw(_)
                        | Opnd::Temp(_) => false,
                    })
                });
                let whole_entry = quads && entry_masks.as_ref().is_some_and(|masks| masks[at]);
                if !(stays_uniform && whole_entry) {
                    for k in 0..crate::hlsl::heap_offsets::result_words(ins).max(1) {
                        uniform.remove(&dst.checked_add(u8::try_from(k).ok()?)?);
                    }
                }
            }
            if uniform.len() == count {
                break;
            }
        }
        self.remember_full_exec(defined);
        self.remember_definitions(defined);
        let header = l.body.add_block();
        let counter = l.temporary();
        let rounds = l.reg(&counter).ok()?;
        let zero = l.dx.i32(0);
        l.body.write(rounds, before, zero);
        l.body.push(before, Instruction::Branch(header.try_into().expect("loop header")), None);
        l.body.add_edge(before, header);
        // An unsealed header otherwise creates a phi even for registers the
        // loop never writes. Preserve their entry values explicitly: table
        // high words must remain provably zero when a descriptor is fetched.
        for (&reg, &kind) in defined.iter() {
            if matches!(reg, Reg::S(_)) && kind == Defined::Word && !scalar_writes.contains(&reg) {
                let value = l.body.read(reg, before);
                l.body.write(reg, header, value);
            }
        }
        if changing_exec && !invariant_exec {
            self.exec = Mask { lanes: Lanes::Selected, bit: l.body.read(Reg::ExecLo, header), uniform: None };
        } else {
            l.body.write(Reg::ExecLo, header, self.exec.bit);
        }
        for base in carried_masks {
            let mask = Mask { lanes: Lanes::Selected, bit: l.body.read(Reg::S(base), header), uniform: None };
            self.saved.insert(base, (words, mask));
            for n in base..base + words {
                defined.remove(&Reg::S(n));
            }
        }
        if let Some(base) = driver {
            let raw = l.body.read(Reg::S(base), header);
            // Every driver update only clears bits. Keep the preheader bound
            // in SSA so a comparison inside the loop can prove its domain.
            let bit = if let Some((entry, known)) = driver_values {
                let bounded = l.bin(header, BinOp::And, entry, raw);
                definitions::add_snapshot(&mut self.definitions, bounded, std::sync::Arc::new(known));
                l.body.write(Reg::S(base), header, bounded);
                bounded
            } else {
                raw
            };
            self.saved.insert(base, (words, Mask { lanes: Lanes::Selected, bit, uniform: None }));
            for n in base..base + words {
                defined.remove(&Reg::S(n));
            }
        }
        self.broadcasts.clear();
        for n in uniform {
            let value = l.body.read(Reg::V(n), header);
            let scalar = if vector_writes.contains(&n) { value } else { entry_broadcasts[&n] };
            self.broadcasts.insert(n, (value, self.exec, scalar));
        }
        if carry_vcc {
            if vcc_written {
                self.vcc = Some(Mask { lanes: Lanes::Selected, bit: l.body.read(Reg::VccLo, header), uniform: None });
            } else {
                let bit = l.body.read(Reg::VccLo, before);
                l.body.write(Reg::VccLo, header, bit);
            }
        } else {
            self.vcc = None;
            defined.remove(&Reg::VccLo);
        }
        self.mask_scc = None;
        defined.remove(&Reg::VccHi);
        defined.remove(&Reg::Scc);
        Some(Frame {
            latch,
            header,
            shrinking,
            changing_exec,
            single_trip: false,
            lane_read: None,
            stable_samples: Vec::new(),
            scope: None,
            local_scalars: BTreeSet::new(),
            entry: None,
            start: l.current,
            rounds,
            driver,
            driver_coverage,
        })
    }

    pub(in super::super) fn loop_latch(
        &mut self,
        l: &mut Lowering,
        block: usize,
        frame: &Frame,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(usize, Value), String> {
        if frame.single_trip {
            let zero = l.dx.i32(0);
            if !l.body.same_value(self.exec.bit, zero) {
                return Err("direct: uniform waterfall did not exhaust its entry mask".into());
            }
            return Ok((block, l.dx.int(l.dx.t.i1, 0)));
        }
        let mnemonic = l.em.insns[l.current].mnemonic.as_str();
        let scalar = matches!(mnemonic, "s_cbranch_scc0" | "s_cbranch_scc1");
        let shrinking = frame.shrinking;
        let nz = if let Some(base) = frame.driver {
            let mask = self.mask_scc.ok_or("direct: loop driver needs a current mask condition")?;
            if self.saved.get(&base).map(|(_, value)| value.bit) != Some(mask.bit) {
                return Err("direct: loop driver changed after its condition was set".into());
            }
            let expanded = mask.expanded(l, block);
            let zero = l.dx.i32(0);
            let active = l.compare(block, Predicate::Ne, expanded.bit, zero);
            l.zext(block, active)
        } else if shrinking {
            let active = self.quad_active(l, block);
            l.zext(block, active)
        } else if scalar {
            if defined.get(&Reg::Scc) != Some(&Defined::Word) {
                return Err("direct: pixel loop requires a defined scalar condition".into());
            }
            l.body.read(Reg::Scc, block)
        } else {
            self.uniform_vcc(l, block, defined).ok_or("direct: pixel loop requires a uniform back edge")?
        };
        let zero = l.dx.i32(0);
        let sense = if matches!(mnemonic, "s_cbranch_vccz" | "s_cbranch_scc0") { Predicate::Eq } else { Predicate::Ne };
        let repeat = l.compare(block, sense, nz, zero);
        let rounds = l.body.read(frame.rounds, block);
        let one = l.dx.i32(1);
        let rounds = l.bin(block, BinOp::Add, rounds, one);
        l.body.write(frame.rounds, block, rounds);
        let cap = l.dx.i32(crate::loop_guard::cap(Stage::Pixel));
        let allowed = l.compare(block, Predicate::Ult, rounds, cap);
        let repeat = l.both(block, repeat, allowed);
        let exit = l.body.add_block();
        l.body.push(
            block,
            Instruction::CondBranch(
                repeat,
                frame.header.try_into().expect("loop header"),
                exit.try_into().expect("loop exit"),
            ),
            None,
        );
        l.body.add_edge(block, frame.header);
        l.body.add_edge(block, exit);
        l.body.seal(frame.header);
        l.body.seal(exit);
        if shrinking {
            let mut writes = BTreeSet::new();
            for ins in &l.em.insns[frame.start..l.current] {
                writes.extend(super::super::alu::carry_writes(ins, self.narrow));
                if let Some(Opnd::Sgpr(n)) = ins.dst.first() {
                    let width = if ins.enc == Enc::Smem {
                        1 << (ins.op % 8)
                    } else if ins.mnemonic.ends_with("64") {
                        2
                    } else {
                        1
                    };
                    writes.extend((*n..n.saturating_add(width)).map(Reg::S));
                }
            }
            // Quads can finish on different trips. A scalar produced by
            // another quad of the guest wave cannot escape as numeric data.
            self.forget_guard_writes(&writes);
            defined.retain(|reg, _| !writes.contains(reg));
            defined.remove(&Reg::Scc);
            self.mask_scc = None;
        }
        Ok((exit, repeat))
    }

    pub(in super::super) fn loop_selection(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        if !kill::supported_comparison(ins) && !ins.mnemonic.starts_with("s_and_saveexec_") {
            return Ok(false);
        }
        self.remember_full_exec(defined);
        self.remember_definitions(defined);
        let bit = self.select_kill(l, block, ins, defined)?;
        if !l.body.same_value(bit, self.exec.bit) {
            self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
        }
        l.body.write(Reg::ExecLo, block, bit);
        self.mask_condition(l, block, ins, self.exec, defined);
        Ok(true)
    }
}
