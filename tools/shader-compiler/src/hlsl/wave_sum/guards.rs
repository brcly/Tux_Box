//! The branch guards a reduction region may sit behind: forward EXECZ, SCC and uniform-condition
//! guards, and the region check they share.

use super::*;

// Restrict the proof to a small straight-line scalar slice. Only literals and
// the final broadcast from the previous verified reduction can supply its inputs.
// The caller checks all control-flow edges crossing this entire slice.
pub(super) fn uniform_scalar_chain(
    insns: &[Insn],
    end: usize,
    operand: Opnd,
    previous_read: Option<usize>,
) -> Option<usize> {
    use std::collections::BTreeSet;
    let Opnd::Sgpr(reg @ 0..=105) = operand else { return None };
    let mut needed = BTreeSet::from([reg]);
    let end = insns[..end].iter().rposition(|i| !matches!(i.mnemonic.as_str(), "s_nop" | "s_waitcnt"))? + 1;
    for index in (end.saturating_sub(32)..end).rev() {
        if let Some(read) = previous_read.filter(|&read| read + 1 == index) {
            let [Opnd::Sgpr(result)] = insns[read].dst[..] else { return None };
            return (needed.len() == 1 && needed.contains(&result)).then_some(read);
        }
        let ins = &insns[index];
        if matches!(ins.mnemonic.as_str(), "s_nop" | "s_waitcnt") {
            continue;
        }
        let [Opnd::Sgpr(dst @ 0..=105)] = ins.dst.as_slice() else { return None };
        let ordinary = matches!(
            (ins.enc, ins.mnemonic.as_str(), ins.src.len()),
            (Enc::Sop1, "s_mov_b32", 1)
                | (
                    Enc::Sop2,
                    "s_add_u32"
                        | "s_add_i32"
                        | "s_sub_u32"
                        | "s_sub_i32"
                        | "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_lshl_b32"
                        | "s_lshr_b32",
                    2
                )
        );
        if !ordinary {
            return None;
        }
        if needed.remove(dst) {
            for source in &ins.src {
                match source {
                    Opnd::Sgpr(r @ 0..=105) => {
                        needed.insert(*r);
                    }
                    Opnd::ConstInt(_) | Opnd::Literal(_) => (),
                    Opnd::Sgpr(_)
                    | Opnd::Vgpr(_)
                    | Opnd::VccLo
                    | Opnd::VccHi
                    | Opnd::ExecLo
                    | Opnd::ExecHi
                    | Opnd::M0
                    | Opnd::Scc
                    | Opnd::Null
                    | Opnd::ConstF32(_)
                    | Opnd::Raw(_)
                    | Opnd::Temp(_) => return None,
                }
            }
        }
        if needed.is_empty() {
            return Some(index);
        }
    }
    None
}

/// A forward SCC branch can skip a whole reduction without divergence when
/// its comparison uses only immediates or the immediately preceding verified
/// reduction's scalar result. Require the entire proof window to be free of
/// other control-flow edges: a lane skipping the comparison, entering its
/// body, or revisiting it on a loop could otherwise break uniformity.
pub(super) fn uniform_forward_guard(
    insns: &[Insn],
    branch_index: usize,
    reduction_end: usize,
    verified_reads: &[usize],
) -> bool {
    let branch = &insns[branch_index];
    let pc = branch.pc();
    let target = pc + 4 + 4 * branch.aux.imm;
    if !matches!(branch.op, 2 | 4 | 5) || target <= crate::rdna2::pc(reduction_end) {
        return false;
    }
    if branch.op == 2 {
        // Every invocation reaching an unconditional branch takes it, so the
        // skipped interval cannot cause divergence: any branch inside it is
        // checked by its own guard. Only unbounded (indirect) edges and early
        // exits are unsafe here.
        return insns.iter().enumerate().all(|(i, op)| {
            if i == branch_index {
                return true;
            }
            if matches!(op.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64" | "s_trap") {
                return false;
            }
            !(op.enc == Enc::Sopp && op.op == 1 && (op.pc()) < target)
        });
    }
    let Some(compare_index) = branch_index.checked_sub(1) else { return false };
    let compare = &insns[compare_index];
    if compare.enc != Enc::Sopc
        || !matches!(
            compare.mnemonic.as_str(),
            "s_cmp_eq_u32"
                | "s_cmp_lg_u32"
                | "s_cmp_gt_u32"
                | "s_cmp_ge_u32"
                | "s_cmp_lt_u32"
                | "s_cmp_le_u32"
                | "s_cmp_eq_i32"
                | "s_cmp_lg_i32"
                | "s_cmp_gt_i32"
                | "s_cmp_ge_i32"
                | "s_cmp_lt_i32"
                | "s_cmp_le_i32"
        )
        || compare.src.len() != 2
    {
        return false;
    }

    // A final READ_LANE of an already checked reduction broadcasts the same
    // scalar to every host invocation. Its EXEC restore marks the end of that reduction.
    let previous_read = verified_reads.last().copied().filter(|&read| {
        read + 1 < compare_index
            && insns[read].op == READ_LANE
            && insns[read].enc == Enc::Vop3
            && insns[read + 1].mnemonic.starts_with("s_mov_b")
            && insns[read + 1].dst == [Opnd::ExecLo]
    });
    let mut proof_start = compare.pc();
    for src in &compare.src {
        match src {
            Opnd::ConstInt(_) | Opnd::Literal(_) => (),
            Opnd::Sgpr(_) => {
                let Some(first) = uniform_scalar_chain(insns, compare_index, *src, previous_read) else { return false };
                proof_start = proof_start.min(insns[first].pc());
            }
            Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstF32(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => return false,
        }
    }

    for (index, op) in insns.iter().enumerate() {
        if index == branch_index {
            continue;
        }
        // Indirect edges do not have a statically bounded target.
        if matches!(op.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64" | "s_trap") {
            return false;
        }
        if op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_some() {
            let from = op.pc();
            let to = from + 4 + 4 * op.aux.imm;
            if from.min(to) < target && from.max(to) > proof_start {
                return false;
            }
        } else if op.enc == Enc::Sopp && op.op == 1 && (op.pc()) < target {
            return false;
        }
    }
    true
}

/// The branch emitter predicates regions per host invocation. HLSL lane reads
/// require the source invocation to participate, including lane zero when guest
/// EXEC has masked it. A branch around or into the region can violate that.
/// Whole-wave forward skip. Either a proven scalar/unconditional skip, or
/// an EXEC-empty skip of a masked full-mask region. The EXEC-empty case is
/// only sound when the region's prologue actually verified itself as a
/// masked (self-contained) full-mask reduction; otherwise the region would
/// run with a partial mask and stale values.
pub(super) fn execz_forward_guard(
    insns: &[Insn],
    branch_index: usize,
    region_start: usize,
    reduction_end: usize,
    first: usize,
    operation: &str,
    verified_reads: &[usize],
) -> bool {
    let branch = &insns[branch_index];
    if branch.op == 8 {
        let masked = masked_identity(operation).map(|id| masked_prologue(insns, first, id).is_some()).unwrap_or(false);
        if !masked {
            if std::env::var("TUXBOX_WAVE_DEBUG").is_ok() {
                eprintln!(
                    "WAVEDEBUG execz_guard: not masked (region_start={region_start:#x}, reduction_end={reduction_end:#x}, op={operation})"
                );
            }
            return false;
        }
        let pc = branch.pc();
        let target = pc + 4 + 4 * branch.aux.imm;
        if target <= crate::rdna2::pc(reduction_end) {
            if std::env::var("TUXBOX_WAVE_DEBUG").is_ok() {
                eprintln!("WAVEDEBUG execz_guard: target {target:#x} <= reduction_end {reduction_end:#x}");
            }
            return false;
        }
        // Branches between the guard and the region whose edges skip or
        // enter the region (or lands exactly at the region start) are
        // non-uniform and would make the whole-wave reduction execute
        // partially. Anything else in the window is a local conditional that
        // cannot skip the region; branches after the region are independent
        // of its execution (the guard skips it wholesale). Indirect edges
        // are never statically bounded.
        for (index, op) in insns.iter().enumerate() {
            if index == branch_index {
                continue;
            }
            if matches!(op.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64" | "s_trap") {
                return false;
            }
            if op.enc == Enc::Sopp && (Emitter::branch_cond(op.op).is_some() || op.op == 1) {
                let from = op.pc();
                let target_edge = from + 4 + 4 * op.aux.imm;
                // An earlier EXECZ or SCC branch past the whole region is a
                // decision of the whole wave: `check_control_flow` checks it
                // as a skip of this region in its own right, and votes it if
                // it is an EXECZ. So the wave still arrives here together.
                if from < pc && target_edge > crate::rdna2::pc(reduction_end) && matches!(op.op, 4 | 5 | 8) {
                    continue;
                }
                // Every invocation must reach the guard's wave vote. A forward
                // rejoin at the guard is safe; bypasses and enclosing loops are not.
                if (from < pc && target_edge > pc) || (target_edge <= pc && pc <= from) {
                    return false;
                }
                if from < pc || from >= crate::rdna2::pc(region_start) {
                    continue;
                }
                if target_edge > crate::rdna2::pc(reduction_end) {
                    // A uniform branch (EXEC, unconditional, or SCC) that skips past
                    // the region is a uniform skip: it only fires when every lane
                    // leaves together, so it cannot make the reduction run
                    // partially. Only a divergent (VCC) skip is non-uniform.
                    if matches!(op.op, 6 | 7) {
                        if std::env::var("TUXBOX_WAVE_DEBUG").is_ok() {
                            eprintln!(
                                "WAVEDEBUG execz_guard: divergent skip idx={} pc={from:#x} target={target_edge:#x} op={} region_start={region_start:#x} region_end={reduction_end:#x}",
                                index, op.op
                            );
                        }
                        return false;
                    }
                    continue;
                }
                if target_edge >= crate::rdna2::pc(region_start) {
                    // A uniform branch landing exactly on the region start is a
                    // merge (all active lanes arrive together); it is safe.
                    // Anything that lands inside the region, or any divergent
                    // branch, is not.
                    if target_edge == crate::rdna2::pc(region_start) && matches!(op.op, 2 | 4 | 5) {
                        continue;
                    }
                    if std::env::var("TUXBOX_WAVE_DEBUG").is_ok() {
                        eprintln!(
                            "WAVEDEBUG execz_guard: offending branch idx={} pc={from:#x} target={target_edge:#x} op={} region_start={region_start:#x} region_end={reduction_end:#x}",
                            index, op.op
                        );
                    }
                    return false;
                }
            }
        }
        return true;
    }
    uniform_forward_guard(insns, branch_index, reduction_end, verified_reads)
}

/// Instruction ranges from the save-EXEC prologue through the EXEC restore.
pub(in crate::hlsl) fn reduction_regions(
    insns: &[Insn],
    width: u32,
) -> impl Iterator<Item = (usize, std::ops::RangeInclusive<usize>)> + '_ {
    insns.iter().enumerate().filter_map(move |(first, ins)| {
        if ins.op == DPP_SCAN {
            // From the SAVEEXEC through the scan's own EXEC restore to -1.
            let start = masked_prologue(insns, first, NeutralIdentity::Immediate(0))
                .map_or(first.saturating_sub(2), |(index, _, _)| index);
            return Some((first, start..=first + 7));
        }
        if ins.op != DPP_REDUCE || ins.aux.imm != 0 {
            return None;
        }
        let prologue_len = if matches!(ins.mnemonic.as_str(), "v_min_f32" | "v_max_f32") { 3 } else { 2 };
        let start = masked_identity(&ins.mnemonic)
            .and_then(|neutral| masked_prologue(insns, first, neutral))
            .map_or_else(|| first - prologue_len, |(index, _, _)| index);
        let restore = first + if width == 32 { 7 } else { 9 };
        Some((first, start..=restore))
    })
}

/// A forward SCC branch that skips a reduction is safe without proving its
/// comparison sources are uniform: the SCC is a scalar register, identical in
/// every lane, so the branch is uniform. When it fires all active lanes skip the
/// region; when it does not fire all active lanes fall through to it. The region
/// is therefore never executed on a partial lane set. Only branches on the
/// skip path that could make the region run partially are rejected.
pub(super) fn scc_forward_guard(
    insns: &[Insn],
    branch_index: usize,
    region_start: usize,
    reduction_end: usize,
) -> bool {
    let branch = &insns[branch_index];
    let pc = branch.pc();
    let target = pc + 4 + 4 * branch.aux.imm;
    if target <= crate::rdna2::pc(reduction_end) {
        return false;
    }
    // Branches between the guard and the region whose edges skip or enter the
    // region are non-uniform and would make the whole-wave reduction execute
    // partially. Anything else in the window is a local conditional that cannot
    // skip the region; branches after the region are independent of its execution.
    // Indirect edges are never statically bounded.
    for (index, op) in insns.iter().enumerate() {
        if index == branch_index {
            continue;
        }
        if matches!(op.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64" | "s_trap") {
            return false;
        }
        if op.enc == Enc::Sopp && (Emitter::branch_cond(op.op).is_some() || op.op == 1) {
            let from = op.pc();
            if from < pc || from >= crate::rdna2::pc(region_start) {
                continue;
            }
            let target_edge = from + 4 + 4 * op.aux.imm;
            if target_edge > crate::rdna2::pc(reduction_end) {
                // A uniform branch that skips past the region is a uniform skip:
                // it only fires when every lane leaves together, so it cannot make
                // the reduction run partially. Only a divergent (VCC) skip is not.
                if matches!(op.op, 6 | 7) {
                    return false;
                }
                continue;
            }
            if target_edge >= crate::rdna2::pc(region_start) {
                // A uniform branch landing exactly on the region start is a merge
                // (all active lanes arrive together); anything that lands strictly
                // inside the region is not.
                if target_edge == crate::rdna2::pc(region_start) && matches!(op.op, 2 | 4 | 5) {
                    continue;
                }
                return false;
            }
        }
    }
    true
}

/// Decide whether a branch crossing a reduction region is safe.
///
/// Only VCC branches (op 6/7) are divergent: their condition differs per lane.
/// SCC, EXEC and unconditional branches are uniform — every active lane takes or
/// falls through together — so they cannot make the reduction run partially.
/// A uniform branch that skips past the region is therefore safe: when it fires
/// (EXEC empty, or the scalar condition holds) every lane leaves the region
/// together, and when it does not fire every active lane reaches it together.
/// A uniform branch that lands exactly on the region start is a merge: every
/// active lane reaches the region together.
///
/// A backward branch that re-enters the region is the back-edge of a loop whose
/// header sits before the region. It is safe when the loop body up to the region
/// contains no divergent branch and no branch that lands strictly inside the
/// region, so the reduction is reached by every active lane on each iteration.
pub(super) fn guard_region(
    insns: &[Insn],
    branch_index: usize,
    region_start: usize,
    reduction_end: usize,
    first: usize,
    operation: &str,
    verified_reads: &[usize],
) -> bool {
    let branch = &insns[branch_index];
    let pc = branch.pc();
    if pc < crate::rdna2::pc(region_start) {
        // A divergent (VCC) branch crossing the region is never safe: its
        // condition differs per lane, so it can make the reduction run on only
        // a subset of the active lanes.
        if matches!(branch.op, 6 | 7) {
            return false;
        }
        // A uniform branch that lands exactly on the region start is a merge:
        // every active lane either takes it (to the region) or falls through to
        // the region, so the reduction is reached by all active lanes together.
        // Any divergent branch on the fall-through path is rejected by its own
        // check, so nothing further needs to be proven here.
        if matches!(branch.op, 2 | 4 | 5) && pc + 4 + 4 * branch.aux.imm == crate::rdna2::pc(region_start) {
            return true;
        }
        // A forward SCC branch that skips the region is uniform (the SCC is a
        // scalar register), so it is safe without proving the comparison sources.
        if matches!(branch.op, 4 | 5) {
            return scc_forward_guard(insns, branch_index, region_start, reduction_end);
        }
        // Forward branch: the existing forward guards handle it (they reject
        // divergent branches and accept uniform skips of a masked region).
        return execz_forward_guard(insns, branch_index, region_start, reduction_end, first, operation, verified_reads);
    }
    if pc > crate::rdna2::pc(reduction_end) {
        // Backward branch entering the region: the back-edge of a loop whose
        // header sits before the region. It is safe when the loop body up to the
        // region cannot make the reduction run on only some lanes: no divergent
        // (VCC) branch may sit there, and no branch may land strictly inside the
        // region. Uniform branches (EXEC, unconditional, SCC) are safe: they
        // preserve the property that all active lanes reach the region together
        // on each iteration (a uniform skip or merge leaves every lane in the
        // same place).
        // The back-edge itself must be uniform: a divergent (VCC) loop condition
        // makes different lanes iterate different numbers of times, so the
        // reduction in the body would run on a partial lane set.
        if branch.op == 1 || Emitter::branch_cond(branch.op).is_none() || matches!(branch.op, 6 | 7) {
            return false;
        }
        let target = pc + 4 + 4 * branch.aux.imm;
        if target >= crate::rdna2::pc(region_start) {
            return false;
        }
        for (index, op) in insns.iter().enumerate() {
            if index == branch_index {
                continue;
            }
            if op.enc == Enc::Sopp && (Emitter::branch_cond(op.op).is_some() || op.op == 1) {
                let from = op.pc();
                if from < target || from >= crate::rdna2::pc(region_start) {
                    continue;
                }
                // A divergent branch in the loop body before the region can make
                // the reduction execute on only a subset of the active lanes.
                if matches!(op.op, 6 | 7) {
                    return false;
                }
                let target_edge = from + 4 + 4 * op.aux.imm;
                // A branch landing strictly inside the region makes the reduction
                // execute partially.
                if target_edge > crate::rdna2::pc(region_start) && target_edge < crate::rdna2::pc(reduction_end) {
                    return false;
                }
            }
        }
        return true;
    }
    // A branch inside the region cannot be uniform.
    false
}
