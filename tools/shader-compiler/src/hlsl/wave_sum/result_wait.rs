//! A reduction whose result read waits for outstanding loads first.
//!
//! The console compiler can schedule `s_waitcnt` between the last combine of a
//! reduction and the lane read that takes its result:
//!
//! ```text
//!   v_min_f32      vR, vT, vR      ; last combine
//!   s_waitcnt      ...
//!   v_readlane_b32 sRes, vR, 0     ; the result
//!   s_mov_b32      exec_lo, sX     ; restore EXEC
//! ```
//!
//! `s_waitcnt` writes no register and no memory. It only holds the wave until
//! its outstanding loads have arrived. The lane read and the EXEC restore read
//! and write registers only, so the wave reaches the same state when the wait
//! runs after them. The reduction lowering and everything that later walks a
//! lowered reduction expect the read and the restore directly after the
//! combine, so the wait is moved behind the restore here.
use super::{Enc, Insn, Opnd};

/// Move a wait that sits directly before the result read of the reduction
/// whose first DPP instruction is at `first` to directly after its EXEC
/// restore. Returns whether it moved one.
///
/// Nothing moves when a branch lands on the read or on the restore: the wait
/// would then run on a path that did not have it.
pub(in crate::hlsl) fn defer(insns: &mut [Insn], first: usize) -> bool {
    // The result read is the seventh instruction after the first DPP step in
    // a 32-lane reduction, and the ninth in a 64-lane one.
    for wait in [first + 6, first + 8] {
        let Some([w, read, restore]) = insns.get(wait..wait + 3) else {
            continue;
        };
        if w.enc != Enc::Sopp
            || w.mnemonic != "s_waitcnt"
            || read.mnemonic != "v_readlane_b32"
            || read.src.get(1) != Some(&Opnd::ConstInt(0))
            || !matches!(restore.mnemonic.as_str(), "s_mov_b32" | "s_mov_b64")
            || restore.dst != [Opnd::ExecLo]
        {
            continue;
        }
        let inside = [read.pc(), restore.pc()];
        let lands_inside = insns.iter().any(|i| {
            i.enc == Enc::Sopp
                && (i.mnemonic == "s_branch" || i.mnemonic.starts_with("s_cbranch_"))
                && inside.contains(&(i.pc() + 4 + 4 * i.aux.imm))
        });
        if lands_inside {
            return false;
        }
        let mut offset = insns[wait].offset;
        insns[wait..wait + 3].rotate_left(1);
        for ins in &mut insns[wait..wait + 3] {
            ins.offset = offset;
            offset += 4 * ins.dwords;
        }
        return true;
    }
    false
}

#[cfg(test)]
#[path = "../../tests/hlsl/wave_sum_result_wait.rs"]
mod tests;
