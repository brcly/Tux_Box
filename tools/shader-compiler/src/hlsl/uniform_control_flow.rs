//! Whether a guard holds one value for every lane of a pixel quad.
//!
//! A per-quad lowering calls `QuadReadAcross*`, which exchanges a value with the
//! other three invocations of the host quad. That reproduces the console's FI=1
//! read only when all four pixels reach the exchange together, so an exchange
//! behind a guard is admitted only when the guard is provably quad-uniform. The
//! decision comes from the instruction stream alone.
//!
//! * Scalar values are one value per invocation of the translated HLSL: an SGPR
//!   (a scalar load, root constant or interpolation state reaches every lane
//!   equal), `SCC`, `M0`, and constants. A branch on them is quad-uniform once
//!   the flag it tests is proven. `s_cbranch_scc0/scc1` is admitted when a
//!   scalar compare or scalar ALU result wrote `SCC` before the branch; the ISA
//!   leaves `SCC` undefined at shader entry, so a branch on an unset bit proves
//!   nothing. `s_cbranch_execz/execnz` tests the wave's own active mask.
//!
//! * A `v_cmp*` writes `VCC` per lane, and `s_cbranch_vccz/vccnz` tests that
//!   bit. Such a branch is quad-uniform only when every operand of the compare
//!   is quad-uniform, so every lane's bit agrees: a constant, a scalar read, a
//!   `v_readfirstlane_b32` broadcast, or values derived from those by
//!   lane-independent arithmetic.
//!
//! * A VGPR pattern written from lane-varying inputs differs between the four
//!   pixels and is refused: interpolants, LDS and buffer loads, `v_mbcnt_*`
//!   lane counts, DPP permutes, `v_readlane_b32`, `v_cndmask_b32` and a compare
//!   mask read as data. `EXEC`/`VCC` read as vector operands are the own lane's
//!   bit in the emitted model and are refused for the same reason.
//!
//! * One compare of lane-varying operands is admitted: an integer equality
//!   whose two sides are sums over the quad that differ by a quad-symmetric
//!   amount (`quad_forms`). The console compiler counts the quad's helper
//!   pixels that way.
//!
//! A definition is searched for by walking back inside one straight-line block:
//! a branch or a branch target ends the block, so a value that may come from
//! another path is refused rather than guessed.
use super::{Emitter, Enc, Insn, Opnd};
use std::collections::BTreeSet;

/// Prefixes of mnemonics whose result is the arithmetic of their lane's
/// operands, so a uniform operand list stays uniform. Lane-indexed and
/// mask-consuming moves are deliberately absent.
const LANE_INDEPENDENT: &[&str] = &[
    "v_mov_b32",
    "v_mov_b16",
    "v_mov_f32",
    "v_add_",
    "v_sub_",
    "v_mul",
    "v_mad",
    "v_min",
    "v_max",
    "v_and",
    "v_or",
    "v_xor",
    "v_not_",
    "v_bfe",
    "v_bfi",
    "v_lshl",
    "v_lshr",
    "v_ashr",
    "v_cvt",
    "v_alignbit",
    "v_alignbyte",
];

/// Whether the conditional branch at `at` takes the same path for every lane
/// of a quad.
pub(super) fn branch_is_quad_uniform(code: &[Insn], at: usize) -> bool {
    let Some(branch) = code.get(at) else { return false };
    if branch.enc != Enc::Sopp {
        return false;
    }
    match branch.op {
        // s_cbranch_scc0/scc1. SCC is one bit per wave, but only a scalar
        // instruction before the branch proves it has a value.
        4 | 5 => definition(code, at, writes_scc).is_some(),
        // s_cbranch_vccz/vccnz.
        6 | 7 => vcc_is_quad_uniform(code, at, 0),
        // s_cbranch_execz/execnz: EXEC is the wave's active-lane mask.
        8 | 9 => true,
        _ => false,
    }
}

/// Whether `op` read at `at` holds one value across the four lanes of a quad.
fn operand_is_quad_uniform(code: &[Insn], at: usize, op: Opnd, depth: u32) -> bool {
    // A self-referential definition is a cycle, not a proof.
    if depth > 8 {
        return false;
    }
    match op {
        Opnd::Sgpr(_)
        | Opnd::Scc
        | Opnd::M0
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Null => true,
        Opnd::Vgpr(reg) => vgpr_is_quad_uniform(code, at, reg, depth + 1),
        Opnd::VccLo | Opnd::VccHi => vcc_is_quad_uniform(code, at, depth + 1),
        // The emitted model keeps this lane's own active bit in EXEC.
        Opnd::ExecLo | Opnd::ExecHi | Opnd::Raw(_) | Opnd::Temp(_) => false,
    }
}

/// Whether the VCC bits read at `at` were computed from quad-uniform operands.
fn vcc_is_quad_uniform(code: &[Insn], at: usize, depth: u32) -> bool {
    let Some((def_at, def)) = definition(code, at, writes_vcc) else { return false };
    // A `v_cmp*` compares its operands per lane; a scalar write moves or merges
    // masks. Both are uniform when nothing lane-varying feeds them. An integer
    // compare of values that differ between the pixels is still uniform when
    // each pixel compares the same four values in another order.
    def.src.iter().all(|&src| operand_is_quad_uniform(code, def_at, src, depth + 1))
        || super::quad_forms::symmetric_compare(code, def_at)
}

/// Whether the VGPR value read at `at` was derived only from quad-uniform values.
fn vgpr_is_quad_uniform(code: &[Insn], at: usize, reg: u8, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    let Some((def_at, def)) = definition(code, at, |ins| writes_vector(ins, reg)) else {
        // An entry VGPR holds per-pixel interpolation state.
        return false;
    };
    if def.aux.sdwa.is_some() || def.mnemonic.starts_with("v_movrel") {
        return false;
    }
    let plain_encoding = match def.raw.len() {
        1 => true,
        // VOP3 always carries two dwords; VOP1/VOP2 only when a literal follows.
        2 => def.enc == Enc::Vop3 || matches!(def.src.last(), Some(Opnd::Literal(_))),
        _ => false,
    };
    plain_encoding
        && matches!(def.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
        && LANE_INDEPENDENT.iter().any(|prefix| def.mnemonic.starts_with(prefix))
        && def.src.iter().all(|&src| operand_is_quad_uniform(code, def_at, src, depth + 1))
}

/// Whether the `v_readfirstlane_b32` at `at` reads a value that is the same in
/// every lane of the wave, so that any lane's copy is the first active lane's.
///
/// This is stricter than quad uniformity: the value must come from scalars and
/// constants alone, through lane-independent arithmetic, in the block of the
/// read, with EXEC unchanged between the last write and the read. A value that
/// depends on a compare mask is not admitted: a mask can be uniform within each
/// quad and still differ between quads.
pub(super) fn first_lane_is_own(code: &[Insn], at: usize) -> bool {
    let Some(read) = code.get(at) else { return false };
    let [Opnd::Vgpr(reg)] = read.src[..] else { return false };
    vgpr_is_wave_uniform(code, at, reg, 0)
}

fn vgpr_is_wave_uniform(code: &[Insn], at: usize, reg: u8, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    let Some((def_at, def)) = definition(code, at, |ins| writes_vector(ins, reg)) else { return false };
    let exec_kept = !code[def_at..at].iter().any(|ins| {
        ins.dst.iter().any(|op| matches!(op, Opnd::ExecLo | Opnd::ExecHi))
            || ins.mnemonic.starts_with("v_cmpx")
            || ins.mnemonic.contains("saveexec")
            || ins.mnemonic.contains("wrexec")
    });
    let plain_encoding = match def.raw.len() {
        1 => true,
        2 => def.enc == Enc::Vop3 || matches!(def.src.last(), Some(Opnd::Literal(_))),
        _ => false,
    };
    exec_kept
        && plain_encoding
        && def.aux.sdwa.is_none()
        && matches!(def.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
        && LANE_INDEPENDENT.iter().any(|prefix| def.mnemonic.starts_with(prefix))
        && def.src.iter().all(|&src| match src {
            Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => true,
            Opnd::Vgpr(source) => vgpr_is_wave_uniform(code, def_at, source, depth + 1),
            Opnd::Scc
            | Opnd::M0
            | Opnd::Null
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::Raw(_)
            | Opnd::Temp(_) => false,
        })
}

/// SCC is written explicitly by a scalar compare and implicitly by scalar ALU.
fn writes_scc(ins: &Insn) -> bool {
    ins.dst.contains(&Opnd::Scc)
        || ins.enc == Enc::Sopk && ins.mnemonic.starts_with("s_cmpk")
        // SOP2 arithmetic sets SCC; the conditional select passes it through.
        || ins.enc == Enc::Sop2 && !ins.mnemonic.starts_with("s_cselect")
}

fn writes_vcc(ins: &Insn) -> bool {
    ins.dst.iter().any(|op| matches!(op, Opnd::VccLo | Opnd::VccHi))
}

/// Whether instruction `ins` writes VGPR `reg`, including the second word of a
/// pair written by a 64-bit operation.
fn writes_vector(ins: &Insn, reg: u8) -> bool {
    let width = if ins.mnemonic.ends_with("_b64") || ins.mnemonic.ends_with("dwordx2") { 2 } else { 1 };
    ins.dst.iter().any(|op| match *op {
        Opnd::Vgpr(base) => (base..base.saturating_add(width)).contains(&reg),
        Opnd::Sgpr(_)
        | Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecLo
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_) => false,
    })
}

/// The last instruction before `at` in the same straight-line block that writes
/// the register selected by `writes`.
///
/// A branch ends the block, and so does a branch target, because an instruction
/// before either may not have run on the path that reaches `at`.
fn definition(code: &[Insn], at: usize, writes: impl Fn(&Insn) -> bool) -> Option<(usize, &Insn)> {
    let targets: BTreeSet<i64> = code
        .iter()
        .filter(|ins| ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some())
        .map(|ins| ins.pc() + 4 + 4 * ins.aux.imm)
        .collect();
    for i in (0..at.min(code.len())).rev() {
        if code.get(i + 1).is_some_and(|next| targets.contains(&next.pc())) {
            return None;
        }
        let ins = &code[i];
        if ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some() {
            return None;
        }
        if writes(ins) {
            return Some((i, ins));
        }
    }
    None
}

#[cfg(test)]
#[path = "../tests/hlsl/uniform_control_flow.rs"]
mod tests;
