//! An EXECZ branch around scalar writes or fixed resource operations can skip inactive
//! quads. The active quads execute together so implicit derivatives have
//! their neighboring coordinates. Only selected lanes receive vector results.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Skip {
    pub at: usize,
    pub end: usize,
    pub quad: bool,
}

pub(super) struct Frame {
    pub region: quad::Predicated,
    pub guard: Option<branch::Scope>,
    pub guarded_exec: Option<Value>,
}

impl Frame {
    pub fn new(region: quad::Predicated) -> Self {
        Self { region, guard: None, guarded_exec: None }
    }
}

pub(super) fn push(
    pending: &mut Vec<Frame>,
    region: quad::Predicated,
    next: Option<usize>,
    shared: bool,
) -> Result<(), String> {
    if next.is_some_and(|next| region.target > next) {
        return Err("direct: predicated region crosses a uniform branch target".into());
    }
    if pending.last().is_some_and(|parent| {
        !shared && region.target >= parent.region.skip.map_or(parent.region.target, |skip| skip.end)
    }) {
        return Err("direct: nested EXEC region crosses its parent restore".into());
    }
    pending.push(Frame::new(region));
    Ok(())
}

/// Close selections nested inside a scalar branch before merging that branch.
/// Selections enclosing it remain open until the common restore is consumed.
pub(super) fn before_uniform_join(
    l: &mut Lowering,
    mut block: usize,
    state: &mut branch::State,
    pending: &mut Vec<Frame>,
    start: usize,
) -> Result<usize, String> {
    while pending.last().is_some_and(|frame| frame.region.target == l.current && frame.region.start > start) {
        let Some((next, _)) = advance_one(l, block, state, pending)? else { break };
        block = next;
    }
    Ok(block)
}

/// Enter the selected arm and merge it at its own EXECZ target. Complementary
/// arms can independently require a whole-quad resource guard.
pub(super) fn advance(
    l: &mut Lowering,
    mut block: usize,
    state: &mut branch::State,
    pending: &mut Vec<Frame>,
) -> Result<Option<(usize, Option<Value>)>, String> {
    prepare_existing_guard(l, state, pending)?;
    let mut closed = false;
    loop {
        let depth = pending.len();
        let Some((next, condition)) = advance_one(l, block, state, pending)? else {
            return Ok(closed.then_some((block, None)));
        };
        block = next;
        if condition.is_some() || pending.len() == depth {
            return Ok(Some((block, condition)));
        }
        // Several narrowing comparisons can branch to the same restore.
        // Close their guards from the innermost one through the parent.
        closed = true;
    }
}

fn prepare_existing_guard(l: &Lowering, state: &branch::State, pending: &mut Vec<Frame>) -> Result<(), String> {
    let Some(parent) = pending.last() else { return Ok(()) };
    let ins = &l.em.insns[l.current];
    if ins.mnemonic != "s_cbranch_execz"
        || ins.aux.imm <= 0
        || parent.region.alternate.is_some()
        || parent.region.skip.is_some_and(|skip| skip.at == l.current)
    {
        return Ok(());
    }
    let q = state.quad.as_ref().expect("pixel guard");
    if q.nonempty() {
        return Ok(());
    }
    let target = branch::target(&l.em.insns, ins)?;
    if target == parent.region.target
        && super::mask_flow::bounded(&l.em.insns, l.current + 1, target, crate::meta::pixel_wave32(&l.em.ex.fssm))
    {
        pending.push(Frame::new(q.existing_guard(l.current, target, &state.defined)));
    }
    Ok(())
}

fn advance_one(
    l: &mut Lowering,
    mut block: usize,
    state: &mut branch::State,
    pending: &mut Vec<Frame>,
) -> Result<Option<(usize, Option<Value>)>, String> {
    let Some(Frame { region, guard, guarded_exec }) = pending.last_mut() else { return Ok(None) };
    if let Some(skip) = region.skip
        && skip.at == l.current
    {
        if !skip.quad {
            return Ok(Some((block, None)));
        }
        let condition = state.quad.as_ref().expect("pixel EXEC").quad_active(l, block);
        *guarded_exec = Some(state.quad.as_ref().expect("pixel EXEC").coverage());
        let (scope, inside) = branch::Scope::guard(l, block, state, skip.end, condition);
        *guard = Some(scope);
        return Ok(Some((inside, Some(condition))));
    }
    let alternate = region.alternate.filter(|(at, _)| *at == l.current);
    if alternate.is_none() && region.target != l.current {
        return Ok(None);
    }
    if let Some(scope) = guard.take() {
        *guarded_exec = None;
        // Every selected lane executed the arm. Keep those lanes' vector
        // definitions until complement or restore intersects the two masks.
        let vectors: Vec<_> =
            state.defined.iter().filter_map(|(&r, &v)| matches!(r, Reg::V(_)).then_some((r, v))).collect();
        block = scope.close_resource_arm(l, block, state)?;
        state.defined.extend(vectors);
        // Another quad may have executed a scalar write while this quad
        // skipped it. The next arm must establish such scalars before use.
        region.defined.retain(|r, _| matches!(r, Reg::V(_)) || state.defined.contains_key(r));
    }
    let q = state.quad.as_mut().expect("pixel EXEC");
    if let Some((_, other_skip)) = alternate {
        q.complement(l, block, region, &mut state.defined);
        region.skip = other_skip;
        region.alternate = None;
    } else {
        q.restore(l, block, pending.pop().expect("pending region").region, &mut state.defined);
    }
    Ok(Some((block, None)))
}

/// Offset from EXECZ to the first instruction after its arm.
pub(super) fn end(l: &Lowering, start: usize, general: bool) -> Option<usize> {
    let branch = l.em.insns.get(start)?;
    if branch.mnemonic != "s_cbranch_execz" || branch.aux.imm <= 0 {
        return None;
    }
    let end = branch::target(&l.em.insns, branch).ok()?;
    (fixed_body(l, start + 1, end, false)
        || general && super::mask_flow::bounded(&l.em.insns, start + 1, end, crate::meta::pixel_wave32(&l.em.ex.fssm)))
    .then_some(end - start)
}

/// The nested-kill path may also build its kill predicate from scalar masks.
pub(super) fn fixed_body(l: &Lowering, start: usize, end: usize, kill: bool) -> bool {
    classify_body(l, start, end, kill).is_some_and(|guard| guard)
}

fn classify_body(l: &Lowering, start: usize, end: usize, kill: bool) -> Option<bool> {
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let mut saved = std::collections::BTreeSet::new();
    let mut needs_guard = false;
    let mut index = start;
    while index < end {
        let at = index;
        let ins = &l.em.insns[at];
        index += 1;
        if !kill
            && ins.mnemonic == mov
            && ins.src == [Opnd::ExecLo]
            && let [Opnd::Sgpr(reg @ 0..=105)] = ins.dst.as_slice()
            && (narrow || reg.is_multiple_of(2))
        {
            saved.insert(*reg);
            continue;
        }
        if !kill && (kill::supported_comparison(ins) || ins.mnemonic.starts_with("s_and_saveexec_")) {
            if kill::supported_comparison(ins)
                && let Some(skip) = l.em.insns.get(at + 1)
                && skip.mnemonic == "s_cbranch_execz"
                && skip.aux.imm > 0
                && branch::target(&l.em.insns, skip).ok() == Some(end)
            {
                classify_body(l, at + 2, end, false)?;
                return Some(true);
            }
            index = nested_end(l, at, end, &saved)?;
            needs_guard = true;
            continue;
        }
        if matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop") {
            continue;
        }
        if ins.mnemonic == "s_mov_b32" && ins.dst == [Opnd::Null] {
            continue;
        }
        if !kill && (branch::conditional(ins) || ins.mnemonic == "s_branch") {
            let Ok(target) = branch::target(&l.em.insns, ins) else { return None };
            // Close each inner branch before the outer EXEC restore. This
            // keeps its SSA joins inside the resource guard's selected quads.
            if target <= at || target >= end {
                return None;
            }
            needs_guard = true;
            continue;
        }
        if !kill
            && (ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_")
                || ins.enc == Enc::Sopk && ins.mnemonic.starts_with("s_cmpk_") && ins.mnemonic.ends_with("32"))
        {
            needs_guard = true;
            continue;
        }
        if ins.mnemonic == "v_readfirstlane_b32"
            && ins.aux.sdwa.is_none()
            && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=105)])
            && !kill
        {
            needs_guard = true;
            continue;
        }
        if ins.enc == Enc::Smem
            && matches!(ins.op, 2 | 3)
            && (l.em.dsel_loads.contains_key(&at)
                || matches!(l.em.res.get(&at).map(Vec::as_slice), Some([Res::HeapLoad(_) | Res::HeapSamplerLoad(_)])))
            && !l.em.field_reads.contains_key(&at)
            && l.em.pointer_base(at).is_none()
        {
            continue;
        }
        if ins.enc == Enc::Smem
            && (8..=12).contains(&ins.op)
            && matches!(
                l.em.res.get(&at).map(Vec::as_slice),
                Some([Res::Cb(_) | Res::Raw(_, false) | Res::Buf(_, false)])
            )
        {
            needs_guard = true;
            continue;
        }
        if matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=105)]) && alu::scalar_word_alu(ins) {
            // EXECZ skips scalar writes too. Active lanes can consume them
            // here, and close_resource_arm invalidates the writes at the join.
            needs_guard |= !kill;
            continue;
        }
        // Comparisons produce a per-lane VCC or SGPR mask. Its consumers
        // execute inside this arm and the join invalidates its scalar outputs.
        if matches!(ins.enc, Enc::Vopc | Enc::Vop3)
            && ins.mnemonic.starts_with("v_cmp_")
            && ins.mnemonic.ends_with("32")
            && ins.aux.sdwa.is_none()
            && matches!(ins.dst.as_slice(), [Opnd::VccLo | Opnd::Sgpr(0..=104)])
        {
            needs_guard |= !kill;
            continue;
        }
        if matches!(
            ins.mnemonic.as_str(),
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
        ) && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=104) | Opnd::VccLo])
            && ins
                .src
                .iter()
                .all(|s| matches!(s, Opnd::Sgpr(0..=104) | Opnd::VccLo | Opnd::ExecLo | Opnd::ConstInt(0 | -1)))
        {
            needs_guard |= !kill;
            continue;
        }
        if kill
            && (ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_")
                || matches!(ins.mnemonic.as_str(), "s_cselect_b32" | "s_cselect_b64" | "s_or_b32" | "s_or_b64")
                    && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=104)]))
        {
            continue;
        }
        if !matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)]) {
            return None;
        }
        // Quad broadcasts use the selected EXEC bit for each source and
        // execute for the whole guarded quad, including inactive neighbors.
        if (matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) || ins.mnemonic == "ds_swizzle_b32")
            && !ins.mnemonic.starts_with("v_interp")
            && !l.em.epilog_pack.contains_key(&at)
        {
            continue;
        }
        let resource = l.em.res.get(&at).map(Vec::as_slice);
        match (ins.enc, ins.mnemonic.as_str(), resource) {
            (
                Enc::Mubuf,
                "buffer_load_dword" | "buffer_load_dwordx2" | "buffer_load_dwordx3" | "buffer_load_dwordx4",
                Some([Res::Raw(_, false) | Res::Buf(_, false)]),
            ) => {}
            (Enc::Mimg, "image_store", Some([Res::Uav(_, 1)])) => {}
            (Enc::Mimg, "image_load" | "image_load_mip", Some([Res::Tex(_, 1 | 5)])) => {}
            (
                Enc::Mimg,
                "image_sample" | "image_sample_lz" | "image_sample_l" | "image_sample_b" | "image_sample_d",
                Some(
                    [
                        Res::Tex(_, 1 | 5) | Res::HeapTexture(_, 1 | 5),
                        Res::Samp(_) | Res::HeapSampler(_) | Res::HeapSamplerDyn(_),
                    ],
                ),
            ) => {}
            (Enc::Mimg, "image_sample_lz", Some([Res::Tex(_, 3), Res::Samp(slot)]))
                if !l.em.heap_sampler_slots.contains(slot) => {}
            (Enc::Mimg, "image_gather4_lz", Some([Res::Tex(_, 1), Res::Samp(slot)]))
                if !l.em.heap_sampler_slots.contains(slot) => {}
            _ => return None,
        }
        needs_guard = true;
    }
    Some(needs_guard)
}

/// A child arm restores only the mask saved at its own entry. Parent restores
/// remain outside it, so a skipped child cannot enable its parent's other lanes.
fn nested_end(l: &Lowering, start: usize, limit: usize, saved: &std::collections::BTreeSet<u8>) -> Option<usize> {
    let code = &l.em.insns;
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let save = if narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let andn = if narrow { "s_andn2_b32" } else { "s_andn2_b64" };
    let skip = code.get(start + 1)?;
    if skip.mnemonic != "s_cbranch_execz" {
        return unskipped_end(l, start, limit, saved);
    }
    if skip.aux.imm <= 0 {
        return None;
    }
    let end = branch::target(code, skip).ok()?;
    if end <= start + 1 || end >= limit {
        return None;
    }
    classify_body(l, start + 2, end, false)?;
    let switch = &code[end];
    let Opnd::Sgpr(reg) = switch.src.first()? else { return None };
    let own_save = code[start].mnemonic == save && code[start].dst == [Opnd::Sgpr(*reg)];
    if !(own_save || saved.contains(reg)) || switch.dst != [Opnd::ExecLo] {
        return None;
    }
    if switch.mnemonic == mov && switch.src.len() == 1 {
        return Some(end + 1);
    }
    if switch.mnemonic != andn || switch.src != [Opnd::Sgpr(*reg), Opnd::ExecLo] {
        return None;
    }
    let other = code.get(end + 1)?;
    if other.mnemonic != "s_cbranch_execz" || other.aux.imm <= 0 {
        return None;
    }
    let restore = branch::target(code, other).ok()?;
    if restore <= end + 1 || restore >= limit {
        return None;
    }
    classify_body(l, end + 2, restore, false)?;
    let last = &code[restore];
    (last.mnemonic == mov && last.dst == [Opnd::ExecLo] && last.src == [Opnd::Sgpr(*reg)]).then_some(restore + 1)
}

/// An inner numeric arm may omit EXECZ. Its scalar predicates still execute
/// under empty EXEC, and its own saved mask bounds both complementary arms.
fn unskipped_end(l: &Lowering, start: usize, limit: usize, saved: &BTreeSet<u8>) -> Option<usize> {
    let code = &l.em.insns;
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let andn = if narrow { "s_andn2_b32" } else { "s_andn2_b64" };
    let save = if narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
    let arm_end = |begin: usize| {
        (begin..limit).find(|&at| {
            let ins = &code[at];
            !(matches!(ins.mnemonic.as_str(), "s_nop" | "s_waitcnt" | "v_nop")
                || ins.mnemonic == "s_mov_b32"
                    && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=105)])
                    && matches!(ins.src.as_slice(), [Opnd::Literal(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_)])
                || matches!(ins.enc, Enc::Vopc | Enc::Vop3)
                    && ins.mnemonic.starts_with("v_cmp_")
                    && ins.mnemonic.ends_with("32")
                    && ins.aux.sdwa.is_none()
                    && matches!(ins.dst.as_slice(), [Opnd::VccLo | Opnd::Sgpr(0..=104)])
                || matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
                    && (matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) || ins.mnemonic == "ds_swizzle_b32")
                    && !ins.mnemonic.starts_with("v_interp")
                    && !l.em.epilog_pack.contains_key(&at))
        })
    };
    let first = arm_end(start + 1)?;
    let switch = &code[first];
    let [Opnd::Sgpr(reg), ..] = switch.src.as_slice() else { return None };
    let own_save = code[start].mnemonic == save && code[start].dst == [Opnd::Sgpr(*reg)];
    if !(own_save || saved.contains(reg)) || switch.dst != [Opnd::ExecLo] {
        return None;
    }
    let restore = if switch.mnemonic == mov && switch.src == [Opnd::Sgpr(*reg)] {
        first
    } else if switch.mnemonic == andn && switch.src == [Opnd::Sgpr(*reg), Opnd::ExecLo] {
        let next = code.get(first + 1)?;
        if next.mnemonic == "s_cbranch_execz" {
            let target = branch::target(code, next).ok()?;
            if next.aux.imm <= 0 || target >= limit {
                return None;
            }
            // The numeric first arm always runs its scalar predicates. Only
            // the complementary arm may skip resource or scalar accesses.
            classify_body(l, first + 2, target, false)?;
            target
        } else {
            arm_end(first + 1)?
        }
    } else {
        return None;
    };
    let last = &code[restore];
    (last.mnemonic == mov
        && last.dst == [Opnd::ExecLo]
        && last.src == [Opnd::Sgpr(*reg)]
        && !code[start + 1..restore]
            .iter()
            .any(|ins| (0..if narrow { 1 } else { 2 }).any(|k| crate::rdna2::clobbers_scalar(ins, reg + k))))
    .then_some(restore + 1)
}
