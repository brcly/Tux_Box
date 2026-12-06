//! Forward uniform branches. Resource reads execute only in their guest arm.
//! Registers live on both paths acquire SSA phis at the join.
use super::*;

pub(super) fn conditional(ins: &Insn) -> bool {
    matches!(ins.mnemonic.as_str(), "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz")
}

pub(super) fn target(insns: &[Insn], branch: &Insn) -> Result<usize, String> {
    let pc = branch.pc() + 4 + 4 * branch.aux.imm;
    insns.binary_search_by_key(&pc, Insn::pc).map_err(|_| "direct: raster branch target is not an instruction".into())
}

/// Instructions reachable along an arm before its join. Physical layout can
/// contain an alternate arm that an unconditional edge bypasses completely.
fn arm_instructions(code: &[Insn], start: usize, end: usize) -> BTreeSet<usize> {
    let mut seen = BTreeSet::new();
    let mut pending = vec![start];
    while let Some(at) = pending.pop() {
        if at < start || at >= end || !seen.insert(at) {
            continue;
        }
        let ins = &code[at];
        let jump = ins.mnemonic == "s_branch";
        if jump || ins.mnemonic.starts_with("s_cbranch_") {
            let Ok(to) = target(code, ins) else { return (start..end).collect() };
            if to < start {
                return (start..end).collect();
            }
            pending.push(to);
        }
        if !jump && !matches!(ins.mnemonic.as_str(), "s_endpgm" | "s_setpc_b64") {
            pending.push(at + 1);
        }
    }
    seen
}

pub(super) fn invalidates_condition(ins: &Insn) -> bool {
    matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc)
        && !matches!(
            ins.mnemonic.as_str(),
            "s_mov_b32"
                | "s_mov_b64"
                | "s_movk_i32"
                | "s_cselect_b32"
                | "s_cselect_b64"
                | "s_brev_b32"
                | "s_mul_i32"
                | "s_mulk_i32"
                | "s_getreg_b32"
                | "s_setreg_imm32_b32"
        )
}

pub(super) fn fork(l: &mut Lowering, block: usize, condition: Value) -> (usize, usize) {
    let (yes, no) = (l.body.add_block(), l.body.add_block());
    l.body.push(
        block,
        Instruction::CondBranch(condition, yes.try_into().expect("raster block"), no.try_into().expect("raster block")),
        None,
    );
    l.body.add_edge(block, yes);
    l.body.add_edge(block, no);
    l.body.seal(yes);
    (yes, no)
}

pub(super) fn surviving_wave(l: &mut Lowering, block: usize, condition: Value) -> usize {
    let (alive, empty) = fork(l, block, condition);
    l.body.seal(empty);
    let yes = l.dx.int(l.dx.t.i1, 1);
    kill::discard(l, empty, yes);
    l.body.push(empty, Instruction::Return(None), None);
    alive
}

#[derive(Clone)]
pub(super) struct State {
    pub defined: BTreeMap<Reg, Defined>,
    pub quad: Option<quad::QuadExec>,
    pub bary_overwritten: bool,
    pub discard: Option<Value>,
    pub packs: HashMap<usize, [Value; 2]>,
    /// SGPR holding the vertex count that last narrowed mesh EXEC, if any.
    pub mesh_count: Option<u8>,
    /// True after the vertex-count empty-wave skip. Nested `s_cbranch_execz`
    /// then falls through; vector writes stay EXEC-gated.
    pub mesh_in_region: bool,
}

pub(super) struct Scope {
    start: usize,
    writes_from: usize,
    pub target: usize,
    after: usize,
    other_arm: State,
    other_predecessor: usize,
    quad_guard: bool,
    keep_vectors: bool,
}

impl Scope {
    pub fn begin(l: &mut Lowering, block: usize, state: &State, target: usize) -> Result<(Self, usize), String> {
        Self::begin_guarded(l, block, state, target, false)
    }

    pub fn begin_guarded(
        l: &mut Lowering,
        block: usize,
        state: &State,
        target: usize,
        guarded: bool,
    ) -> Result<(Self, usize), String> {
        let start = l.current;
        let branch = &l.em.insns[start];
        if target <= start {
            return Err("direct: backward uniform raster branch".into());
        }
        let mut block = block;
        let flag = if branch.mnemonic.starts_with("s_cbranch_vcc") {
            match state.defined.get(&Reg::VccLo) {
                Some(&Defined::VertexPredicate { word: 0, uniform: true }) => l.body.read(Reg::VccLo, block),
                Some(&Defined::VertexPredicate { word: 0, uniform: false }) if l.mesh_lane.is_some() => {
                    let lane = l.mesh_lane.expect("mesh lane");
                    let bit = l.body.read(Reg::VccLo, block);
                    let (next, any) = l.mesh_wave_any(block, lane, bit)?;
                    block = next;
                    any
                }
                _ => state
                    .quad
                    .as_ref()
                    .and_then(|q| q.guarded_vcc(l, block, &state.defined, guarded))
                    .ok_or_else(|| format!("direct: VCC branch needs a uniform mask at {:#x}", branch.offset))?,
            }
        } else if state.defined.contains_key(&Reg::Scc) {
            l.body.read(Reg::Scc, block)
        } else {
            return Err(format!("direct: raster branch needs a defined uniform SCC at {:#x}", branch.offset));
        };
        let zero = l.dx.i32(0);
        let predicate = if matches!(branch.mnemonic.as_str(), "s_cbranch_scc1" | "s_cbranch_vccnz") {
            Predicate::Eq
        } else {
            Predicate::Ne
        };
        let condition = l.compare(block, predicate, flag, zero);
        Ok(Self::guard(l, block, state, target, condition))
    }

    pub fn guard(l: &mut Lowering, block: usize, state: &State, target: usize, condition: Value) -> (Self, usize) {
        let (inside, after) = fork(l, block, condition);
        (
            Self {
                start: l.current,
                writes_from: l.current + 1,
                target,
                after,
                other_arm: state.clone(),
                other_predecessor: block,
                quad_guard: false,
                keep_vectors: true,
            },
            inside,
        )
    }

    pub fn guard_quads(
        l: &mut Lowering,
        block: usize,
        state: &State,
        target: usize,
        condition: Value,
    ) -> (Self, usize) {
        let (mut scope, inside) = Self::guard(l, block, state, target, condition);
        scope.quad_guard = true;
        (scope, inside)
    }

    pub fn guard_driver(
        l: &mut Lowering,
        block: usize,
        state: &State,
        target: usize,
        condition: Value,
        loop_head: Option<usize>,
    ) -> (Self, usize) {
        let (mut scope, inside) = Self::guard_quads(l, block, state, target, condition);
        // Empty remaining lanes do not imply empty incoming EXEC: the last
        // retired lanes may still be active on the skipped edge.
        scope.keep_vectors = false;
        if let Some(head) = loop_head {
            // Other quads may execute the beginning of the loop again after
            // this quad exits. Those scalar writes cannot escape either.
            scope.writes_from = head;
        }
        (scope, inside)
    }

    fn scalar_writes(&self, l: &Lowering, end: usize) -> BTreeSet<Reg> {
        let mut written = BTreeSet::new();
        for at in arm_instructions(&l.em.insns, self.writes_from, end) {
            let ins = &l.em.insns[at];
            written.extend(alu::carry_writes(ins, crate::meta::pixel_wave32(&l.em.ex.fssm)));
            if let Some(Opnd::Sgpr(n)) = ins.dst.first() {
                let width = if ins.enc == Enc::Smem {
                    1 << (ins.op % 8)
                } else if ins.mnemonic.ends_with("64")
                    || ins.mnemonic.starts_with("v_cmp_") && !crate::meta::pixel_wave32(&l.em.ex.fssm)
                {
                    2
                } else {
                    1
                };
                written.extend((*n..n.saturating_add(width)).map(Reg::S));
            }
        }
        written
    }

    /// Quads can skip a scalar write even when another quad in their guest
    /// wave executes it. Its SGPR cannot escape the sampling arm as data.
    pub fn close_selection(
        self,
        l: &mut Lowering,
        block: usize,
        state: &mut State,
        selected: Value,
    ) -> Result<(usize, Value), String> {
        let zero = l.dx.i32(0);
        let bit = l.body.merge_value(self.after, l.dx.t.i32, [(block, selected), (self.other_predecessor, zero)]);
        Ok((self.close_resource_arm(l, block, state)?, bit))
    }

    pub fn close_resource_arm(self, l: &mut Lowering, block: usize, state: &mut State) -> Result<usize, String> {
        let mut writes = self.scalar_writes(l, self.target);
        for at in arm_instructions(&l.em.insns, self.writes_from, self.target) {
            let ins = &l.em.insns[at];
            if alu::writes_vcc(ins) {
                writes.extend([Reg::VccLo, Reg::VccHi]);
            }
            if invalidates_condition(ins) || ins.dst == [Opnd::Scc] {
                writes.insert(Reg::Scc);
            }
        }
        if self.keep_vectors
            && let (Some(after), Some(before)) = (&state.quad, &self.other_arm.quad)
        {
            let preserved = after.guard_identity_writes(l, before);
            writes.retain(|reg| !preserved.contains(reg));
        }
        let block = self.merge(l, block, state, false)?;
        state.defined.retain(|reg, _| !writes.contains(reg));
        if let Some(q) = &mut state.quad {
            q.forget_guard_writes(&writes);
        }
        Ok(block)
    }

    pub fn jump(l: &mut Lowering, block: usize, state: &State, target: usize) -> Self {
        let after = l.body.add_block();
        l.body.push(block, Instruction::Branch(after.try_into().expect("raster block")), None);
        l.body.add_edge(block, after);
        Self {
            start: l.current,
            writes_from: l.current + 1,
            target,
            after,
            other_arm: state.clone(),
            other_predecessor: block,
            quad_guard: false,
            keep_vectors: true,
        }
    }

    /// Resume the first incoming edge when the preceding instruction has no fallthrough.
    pub fn after_return(self, l: &mut Lowering, state: &mut State) -> usize {
        let written = self.scalar_writes(l, self.target);
        *state = self.other_arm;
        // This path skipped those writes. A mesh table, heap or root pointer
        // names one value, so the later join still tells it from a rewrite.
        let mesh = l.em.ex.stage == crate::Stage::Mesh;
        state.defined.retain(|r, v| {
            !written.contains(r)
                || matches!(
                    v,
                    Defined::Word
                        | Defined::LowHalf
                        | Defined::HeapSamplerWord(..)
                        | Defined::Descriptor(_)
                        | Defined::HeapBufferWord(_)
                        | Defined::HeapDescriptor(_)
                        | Defined::BufferCount
                        | Defined::VertexExec(_)
                        | Defined::VertexPredicate { .. }
                )
                || mesh
                    && matches!(
                        v,
                        Defined::HeapTable | Defined::MeshHeapUpper | Defined::Table(_) | Defined::RawAddress(..)
                    )
        });
        l.body.seal(self.after);
        self.after
    }

    pub fn close(self, l: &mut Lowering, block: usize, state: &mut State) -> Result<usize, String> {
        if self.quad_guard {
            // Every selected lane executed this bounded arm. A quad on the
            // skipped edge has empty EXEC, so these definitions remain valid
            // for the joined mask, but scalar writes cannot escape the arm.
            let vectors: Vec<_> = state
                .defined
                .iter()
                .filter_map(|(&reg, &kind)| (self.keep_vectors && matches!(reg, Reg::V(_))).then_some((reg, kind)))
                .collect();
            let block = self.close_resource_arm(l, block, state)?;
            state.defined.extend(vectors);
            Ok(block)
        } else {
            self.merge(l, block, state, true)
        }
    }

    fn merge(mut self, l: &mut Lowering, block: usize, state: &mut State, wave_uniform: bool) -> Result<usize, String> {
        let written = self.scalar_writes(l, self.target);
        state.bary_overwritten |= self.other_arm.bary_overwritten;
        if state.discard != self.other_arm.discard {
            let no = l.dx.int(l.dx.t.i1, 0);
            state.discard = Some(l.body.merge_value(
                self.after,
                l.dx.t.i1,
                [(block, state.discard.unwrap_or(no)), (self.other_predecessor, self.other_arm.discard.unwrap_or(no))],
            ));
        }
        if let (Some(left), Some(right)) = (&mut state.quad, &mut self.other_arm.quad) {
            left.remember_full_exec(&state.defined);
            right.remember_full_exec(&self.other_arm.defined);
        }
        let keep_vgprs = l.em.ex.stage == crate::Stage::Mesh;
        merge_defs(&mut state.defined, &self.other_arm.defined, &written, keep_vgprs);
        l.body.push(block, Instruction::Branch(self.after.try_into().expect("raster block")), None);
        l.body.add_edge(block, self.after);
        l.body.seal(self.after);
        if let (Some(q), Some(prior)) = (&mut state.quad, &self.other_arm.quad) {
            q.merge(l, prior, &written, [block, self.other_predecessor, self.after], wave_uniform)?;
            l.body.write(Reg::ExecLo, self.after, q.coverage());
        }
        state.packs.retain(|id, value| self.other_arm.packs.get(id) == Some(value));
        Ok(self.after)
    }
}

/// Keep every forward edge until its destination, including branches which
/// cross another arm. A join with several predecessors is built from binary
/// joins, so the EXEC and discard phis always name their actual predecessors.
#[derive(Default)]
pub(super) struct Forward {
    pending: BTreeMap<usize, Vec<Scope>>,
    no_fallthrough: bool,
    joined_words: Option<JoinedWords>,
}

/// Plain SGPR words present on just one edge of a pixel join.
struct JoinedWords {
    at: usize,
    block: usize,
    missing: [(usize, Vec<u8>); 2],
}

impl JoinedWords {
    fn new(l: &Lowering, state: &State, block: usize, scope: &Scope) -> Option<Self> {
        if l.em.ex.stage != Stage::Pixel || scope.quad_guard {
            return None;
        }
        let only = |a: &State, b: &State| -> Vec<u8> {
            a.defined
                .iter()
                .filter_map(|(reg, kind)| {
                    let Reg::S(n) = reg else { return None };
                    (*kind == Defined::Word && b.defined.get(reg) != Some(kind)).then_some(*n)
                })
                .collect()
        };
        let left = only(state, &scope.other_arm);
        let right = only(&scope.other_arm, state);
        (!left.is_empty() || !right.is_empty()).then_some(Self {
            at: l.current,
            block: scope.after,
            missing: [(scope.other_predecessor, left), (block, right)],
        })
    }
}

impl Forward {
    /// A subsequent guard can exclude the edge on which a word was missing.
    /// Keep the normal SSA phi as its value and the original load in its arm.
    pub fn recover_words(&mut self, l: &Lowering, state: &mut State, scope: &mut Scope, inside: usize) {
        let Some(join) = self.joined_words.take() else { return };
        if join.block != scope.other_predecessor {
            return;
        }
        let span = &l.em.insns[join.at..l.current];
        // Only register operations may intervene. In particular, a synthesized
        // control-flow region can invalidate scalar provenance without writing a word.
        if !span.iter().all(|i| {
            matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk)
                || i.mnemonic.starts_with("v_cmp_")
                || matches!(i.mnemonic.as_str(), "s_nop" | "s_waitcnt" | "v_mov_b32")
        }) {
            return;
        }
        for (pred, words) in join.missing {
            if words.is_empty() {
                continue;
            }
            let Some(to) = l.body.successor_on_edge(join.block, pred, |v| l.known(v)) else { continue };
            let defined = if to == inside { &mut scope.other_arm.defined } else { &mut state.defined };
            for word in words {
                if !span.iter().any(|i| crate::rdna2::clobbers_scalar(i, word)) {
                    defined.entry(Reg::S(word)).or_insert(Defined::Word);
                }
            }
        }
    }

    pub fn add(&mut self, scope: Scope) {
        self.pending.entry(scope.target).or_default().push(scope);
    }

    pub fn guards_exec(&self, exec: Value) -> bool {
        self.pending.values().flatten().any(|scope| {
            scope.quad_guard
                && scope.keep_vectors
                && scope.other_arm.quad.as_ref().is_some_and(|q| q.coverage() == exec)
        })
    }

    pub fn next(&self) -> Option<usize> {
        self.pending.first_key_value().map(|(&index, _)| index)
    }

    pub fn join_start(&self, at: usize) -> Option<usize> {
        self.pending.get(&at)?.first().map(|scope| scope.start)
    }

    pub fn ended(&mut self) {
        self.no_fallthrough = true;
    }

    pub fn enter(&mut self, l: &mut Lowering, mut block: usize, state: &mut State) -> Result<usize, String> {
        for edge in self.pending.remove(&l.current).into_iter().flatten() {
            self.joined_words = if self.no_fallthrough { None } else { JoinedWords::new(l, state, block, &edge) };
            block = if self.no_fallthrough {
                self.no_fallthrough = false;
                edge.after_return(l, state)
            } else {
                edge.close(l, block, state)?
            };
        }
        Ok(block)
    }
}

pub(super) fn merge_defs(
    live: &mut BTreeMap<Reg, Defined>,
    skipped: &BTreeMap<Reg, Defined>,
    written: &BTreeSet<Reg>,
    keep_new_vgprs: bool,
) {
    live.retain(|reg, value| {
        let Some(prior) = skipped.get(reg) else {
            return keep_new_vgprs
                && (matches!(reg, Reg::V(_))
                    && matches!(value, Defined::Word | Defined::WaveUniform | Defined::LowHalf)
                    || matches!(reg, Reg::S(_) | Reg::Scc) && matches!(value, Defined::Word));
        };
        // A numeric VCC word holds packed guest bits; a normalized predicate
        // holds this invocation's bit. They cannot acquire one shared meaning.
        if *reg == Reg::VccLo
            && matches!((*value, *prior), (Defined::Word, Defined::WaveUniform) | (Defined::WaveUniform, Defined::Word))
        {
            return false;
        }
        match (*value, *prior) {
            (Defined::WaveUniform, Defined::WaveUniform) => true,
            (Defined::Word | Defined::WaveUniform, Defined::Word) | (Defined::Word, Defined::WaveUniform) => {
                *value = Defined::Word;
                true
            }
            // A then-arm may overwrite a descriptor field with a buffer load.
            // The join is a number: later AND/compare uses either bit pattern.
            (
                Defined::Word | Defined::WaveUniform,
                Defined::Descriptor(_)
                | Defined::HeapDescriptor(_)
                | Defined::HeapBufferWord(_)
                | Defined::BufferCount
                | Defined::MeshHeapUpper
                | Defined::VertexExec(_)
                | Defined::VertexPredicate { .. },
            )
            | (
                Defined::Descriptor(_)
                | Defined::HeapDescriptor(_)
                | Defined::HeapBufferWord(_)
                | Defined::BufferCount
                | Defined::MeshHeapUpper
                | Defined::VertexExec(_)
                | Defined::VertexPredicate { .. },
                Defined::Word | Defined::WaveUniform,
            ) => {
                *value = Defined::Word;
                true
            }
            (Defined::Word | Defined::WaveUniform | Defined::LowHalf, Defined::LowHalf)
            | (Defined::LowHalf, Defined::Word | Defined::WaveUniform) => {
                *value = Defined::LowHalf;
                true
            }
            (a @ Defined::HeapSamplerWord(..), b) => a == b,
            (Defined::Descriptor(a), Defined::Descriptor(b))
            | (Defined::HeapBufferWord(a), Defined::HeapBufferWord(b))
            | (Defined::HeapDescriptor(a), Defined::HeapDescriptor(b))
            | (Defined::VertexExec(a), Defined::VertexExec(b))
                if a == b =>
            {
                true
            }
            (Defined::VertexPredicate { word: a, uniform: ua }, Defined::VertexPredicate { word: b, uniform: ub })
                if a == b =>
            {
                *value = Defined::VertexPredicate { word: a, uniform: ua && ub };
                true
            }
            (Defined::BufferCount, Defined::BufferCount) => true,
            (a, b) => a == b && !written.contains(reg),
        }
    });
}

#[cfg(test)]
#[path = "../../../src/tests/hlsl/raster_branch.rs"]
mod merge_numeric;
