//! A saved EXEC is represented by one bit per host invocation. WQM on
//! that value must exchange bits with the other three pixels of the quad.
//!
//! Boundaries: this module admits the straight-prefix optimization only when
//! decoded instructions and raw DPP16 fields prove converged axis moves.
use super::{
    Emitter, Enc, Insn, OP_QUAD_MOVE, Opnd, is_quad_exchange, is_row_move, uniform_control_flow, wave_sum,
    writes_scalar,
};

/// Whether every lane-crossing operation in `code` is a quad exchange that
/// `emit_pixel_quad_exchange` lowers from the host quad alone.
///
/// A quad exchange with FI=1 reads the partner lane whatever EXEC says, and the
/// lowering reproduces that with `QuadReadAcross*` over the host quad, so it needs
/// no known wave width. Anything else in the program that observes another lane
/// (a reduction, a lane read or election, a 16-lane permute, a row move, a masked
/// exchange) keeps its own wave-width requirement.
pub(super) fn per_quad_only(code: &[Insn]) -> bool {
    let quad_local = |ins: &Insn| {
        // FI=1: the source is read regardless of EXEC, as `QuadReadAcross*` does.
        // The full row/bank masks leave every destination written.
        ins.raw.get(1).is_some_and(|control| control >> 24 == 0xff && control & (1 << 18) != 0)
    };
    code.iter().any(is_quad_exchange)
        && code.iter().enumerate().all(|(at, ins)| {
            if is_quad_exchange(ins) {
                !is_row_move(ins) && quad_local(ins)
            } else {
                // A first-lane read of a value every lane shares reads the
                // pixel's own, whichever lane the console elects.
                !observes_other_lanes(ins)
                    || (ins.mnemonic == "v_readfirstlane_b32" && uniform_control_flow::first_lane_is_own(code, at))
            }
        })
}

/// The guard that keeps a per-quad site from running for every lane of its
/// quad, named so a refusal can say which one blocked it.
///
/// `emit_pixel_quad_exchange` hoists the quad read out of a guarded region, but
/// a host wave operation only sees the invocations active with it, so a site
/// behind a branch — or behind EXEC narrowed to part of the quad — cannot be
/// shown to read the four pixels the console reads. A forward conditional branch
/// the quad takes together keeps the pixels converged, and is admitted when
/// [`uniform_control_flow`] proves its condition quad-uniform; an unconditional
/// or backward branch, a guard whose flag is not proven, and EXEC narrowing are
/// refused.
pub(super) fn quad_guard(code: &[Insn]) -> Option<String> {
    let last = code.iter().rposition(is_quad_exchange)?;
    let end = code.last().map(|ins| crate::rdna2::pc(ins.offset + ins.dwords * 4))?;
    for (at, ins) in code.iter().enumerate() {
        let mnemonic = ins.mnemonic.as_str();
        if matches!(mnemonic, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64" | "s_subvector_loop_begin") {
            return Some(format!("an indirect branch {mnemonic} at {:#x}", ins.offset));
        }
        if ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some() {
            let target = ins.pc() + 4 + 4 * ins.aux.imm;
            let boundary = target == end || code.binary_search_by_key(&target, |i| i.pc()).is_ok();
            if at > last && target > code[last].pc() && boundary {
                continue;
            }
            // A guard the quad takes together still reaches the exchange with all
            // four pixels, so only its condition has to be proven uniform.
            if ins.op != 2 && target > ins.pc() && boundary && uniform_control_flow::branch_is_quad_uniform(code, at) {
                continue;
            }
            // SOPP 2 is s_branch; 4..=9 test SCC, VCC or EXEC for one lane.
            let kind = if ins.op == 2 { "an unconditional" } else { "a conditional" };
            return Some(format!("{kind} branch {mnemonic} at {:#x} to {target:#x}", ins.offset));
        }
        if at > last {
            continue;
        }
        if mnemonic.contains("saveexec") || mnemonic.contains("wrexec") || mnemonic.starts_with("v_cmpx") {
            return Some(format!("{mnemonic} at {:#x} narrowing EXEC", ins.offset));
        }
        // The entry WQM and a whole-wave EXEC move leave every quad complete.
        let writes_exec = ins.dst.iter().any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi));
        if writes_exec && !matches!(mnemonic, "s_wqm_b64" | "s_wqm_b32" | "s_mov_b64") {
            return Some(format!("{mnemonic} at {:#x} narrowing EXEC", ins.offset));
        }
    }
    None
}

/// Whether an admitted program branches on VCC. The only VCC guard `quad_guard`
/// passes with lane-varying operands tests a count over the quad
/// (`quad_forms`), and that is the console's count only when EXEC is the
/// pixel's coverage: the emitter then starts EXEC from coverage.
pub(super) fn counts_coverage(code: &[Insn]) -> bool {
    code.iter().any(|ins| ins.enc == Enc::Sopp && matches!(ins.op, 6 | 7) && ins.aux.imm > 0)
}

/// The refusal for a wave width a desktop pixel stage cannot ask for, naming the
/// guard that stopped the per-quad lowering when one did.
pub(super) fn wave_refusal(width: u32, guard: Option<&str>) -> String {
    let complete = format!("wave operation requires complete {width}-lane compute waves");
    match guard {
        Some(guard) => format!("{complete}: quad exchange behind {guard}"),
        None => complete,
    }
}

/// Operations whose emission reads another lane of the host wave.
fn observes_other_lanes(ins: &Insn) -> bool {
    ins.op == wave_sum::DPP_REDUCE
        || (ins.enc == Enc::Vop3 && ins.op == wave_sum::READ_LANE)
        // `emit_readfirstlane` broadcasts with a ballot plus `WaveReadLaneAt`
        // outside the `pixel_wave` heap path, so the value comes from the host wave.
        || matches!(ins.mnemonic.as_str(),
            "v_readfirstlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32")
}

/// Return the entry WQM index for converged FI=1 axis swaps in a straight prefix.
/// Raw DPP16 fields and lowered operands must agree before bypassing wave lane reads.
/// After the final swap, branches may target only instruction boundaries beyond that
/// swap (or the program end); no tail backedge may re-enter the converged prefix.
pub(super) fn straight_prefix(code: &[Insn]) -> Option<usize> {
    let last = code.iter().rposition(is_quad_exchange)?;
    let mut entry = None;
    for (at, ins) in code.iter().enumerate() {
        let m = ins.mnemonic.as_str();
        if is_quad_exchange(ins) && !straight_axis_move(ins) {
            return None;
        }
        // Only resolved relative scalar branches have a known destination.
        let branch = ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some();
        if m.contains("branch") && !branch || matches!(m, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64") {
            return None;
        }
        if branch {
            let target = ins.pc() + 4 + 4 * ins.aux.imm;
            let end = code.last().map(|i| crate::rdna2::pc(i.offset + i.dwords * 4))?;
            if at <= last
                || target <= code[last].pc()
                || !(target == end || code.binary_search_by_key(&target, |i| i.pc()).is_ok())
            {
                return None;
            }
        }
        if at > last {
            continue;
        }
        if m.starts_with("s_endpgm")
            || matches!(m, "s_sendmsghalt" | "s_trap" | "s_sethalt")
            || m.starts_with("v_cmpx")
            || m.contains("_saveexec_")
            || m.contains("_wrexec_")
        {
            return None;
        }
        let writes_exec = ins.dst.iter().any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi));
        if writes_exec {
            if entry.is_some() || m != "s_wqm_b64" || ins.dst != [Opnd::ExecLo] || ins.src != [Opnd::ExecLo] {
                return None;
            }
            entry = Some(at);
        }
        // Entry setup may save EXEC or load scalar constants, but vector work
        // must see the whole quad from its first instruction onward.
        if entry.is_none() && !(m.starts_with("s_") || m == "v_nop") {
            return None;
        }
    }
    entry
}

/// Admit only native VOP1 DPP16 axis moves with FI=1 and every destination enabled.
/// The raw opcode, registers and selector must match their lowered representation.
pub(super) fn straight_axis_move(ins: &Insn) -> bool {
    let [word, control] = ins.raw.as_slice() else { return false };
    ins.enc == Enc::Vop1 && ins.op == OP_QUAD_MOVE && ins.mnemonic == "v_mov_b32"
        && ins.dwords == 2 && word & 0xfe01_ffff == 0x7e00_02fa
        && control >> 24 == 0xff && control & (1 << 18) != 0
        // Bit 17 is reserved; source modifiers are outside this integer-move proof.
        && control & 0x00f2_0000 == 0 && ins.aux.sdwa.is_none()
        && matches!(ins.aux.imm, 0xb1 | 0x4e)
        && ins.aux.imm == i64::from((control >> 8) & 0x1ff)
        && ins.src == [Opnd::Vgpr((*control & 0xff) as u8)]
        && ins.dst == [Opnd::Vgpr(((word >> 17) & 0xff) as u8)]
}

pub(super) fn saved_exec(code: &[Insn], at: usize) -> bool {
    let op = &code[at];
    let [Opnd::Sgpr(low)] = op.src.as_slice() else {
        return false;
    };
    if op.mnemonic != "s_wqm_b64" || *low >= 127 {
        return false;
    }
    let pair = Opnd::Sgpr(*low);
    let mut saved = false;
    for ins in &code[..at] {
        if !writes_scalar(ins, *low) && !writes_scalar(ins, *low + 1) {
            continue;
        }
        if ins.dst != [pair] {
            return false;
        }
        match ins.mnemonic.as_str() {
            "s_mov_b64" if ins.src == [Opnd::ExecLo] => saved = true,
            "s_andn2_b64" if saved && ins.src == [pair, Opnd::ExecLo] => {}
            _ => return false,
        }
    }
    // A loop back to this instruction could carry a later register definition.
    saved
        && !code[at..].iter().any(|ins| {
            ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some() && ins.pc() + 4 + 4 * ins.aux.imm <= op.pc()
        })
}

pub(super) fn guards_expansion(code: &[Insn], at: usize) -> bool {
    let Some([branch, wqm]) = code.get(at + 1..at + 3) else {
        return false;
    };
    branch.mnemonic == "s_cbranch_scc0" && branch.aux.imm > 0 && code[at].dst == wqm.src && saved_exec(code, at + 2)
}

pub(super) fn vote(id: usize, mask: &str) -> String {
    // Use bitwise OR so all four quad operations execute even where the
    // current lane's bit is already set.
    format!(
        "uint qb{id} = {mask} & 1u; uint q{id} = qb{id} | QuadReadAcrossX(qb{id}) | QuadReadAcrossY(qb{id}) | QuadReadAcrossDiagonal(qb{id});"
    )
}

#[cfg(test)]
#[path = "../tests/hlsl/pixel_quad.rs"]
mod tests;
