//! Whether a loop around a shared exchange keeps it safe.
use super::*;

/// Decide whether the loop closing at the backward branch `branch_index` keeps a
/// shared exchange safe.
///
/// Every invocation in the group must execute the loop the same number of times,
/// or the group would dead-lock at the exchange's barriers (or observe half-written
/// shared memory). That holds for a single 32-lane host wave with a uniform
/// back-edge (unconditional or SCC) whose body branches only forward, inside the
/// body, and either unconditionally or where `whole_wave` says the branch is
/// lowered as a vote over the wave, so every invocation takes it together.
///
/// Refusals kept for everything else:
/// - VCC branches (per-lane exit) and EXEC branches (per-thread bit in this emitter),
/// - inverted conditions (s_cbranch_execz / s_cbranch_vccz): the console takes the
///   branch only when the whole wave's mask is zero, but a vote over a per-lane
///   condition repeats while any single lane's bit is clear, so it needs a
///   uniform condition rather than a vote it cannot keep in step,
/// - multi-wave groups (independent SCC per host wave),
/// - a branch in the body that leaves it, goes back, or is taken per invocation,
///   since any of those can skip the exchange or a barrier on a per-invocation basis.
pub(super) fn exchange_loop_safe(
    insns: &[crate::rdna2::Insn],
    count: u32,
    branch_index: usize,
    head: i64,
    whole_wave: impl Fn(usize, u32) -> bool,
) -> bool {
    if count > 32 {
        return false;
    }
    let branch = &insns[branch_index];
    // Unconditional (2) and SCC branches (4, 5) are uniform for the wave. Anything
    // else - per-lane VCC/EXEC, or the inverted (taken-when-zero) polarities - is refused.
    if !matches!(branch.op, 2 | 4 | 5) {
        return false;
    }
    let back = branch.pc();
    for (index, ins) in insns.iter().enumerate() {
        if index == branch_index {
            continue;
        }
        let from = ins.pc();
        if from < head || from > back {
            continue;
        }
        if ins.op == 1 && ins.enc == Enc::Sopp {
            return false;
        }
        if ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some() {
            // A forward step that stays in the body changes no invocation's
            // iteration count when every invocation takes it together.
            let target = from + 4 + 4 * ins.aux.imm;
            let inside = target > from && target <= back;
            if !(inside && (ins.op == 2 || whole_wave(index, ins.op))) {
                return false;
            }
        }
    }
    true
}
