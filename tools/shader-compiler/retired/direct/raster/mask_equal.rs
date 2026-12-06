//! Prove that every back edge restores the loop's exact entry EXEC. A mask
//! that merely stays inside the entry quads is insufficient for this proof.
use super::{Enc, Insn, Opnd, branch};
use std::collections::BTreeSet;

fn register(op: &Opnd) -> Option<usize> {
    match *op {
        Opnd::Sgpr(n) => Some(usize::from(n)),
        Opnd::VccLo => Some(106),
        Opnd::VccHi => Some(107),
        Opnd::ExecLo => Some(126),
        Opnd::ExecHi => Some(127),
        Opnd::Vgpr(_)
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_) => None,
    }
}

fn transfer(state: &mut [bool; 128], ins: &Insn, narrow: bool, quads: bool) {
    let old = *state;
    for n in 0u8..128 {
        if crate::rdna2::clobbers_scalar(ins, n) {
            state[usize::from(n)] = false;
        }
    }
    let m = ins.mnemonic.as_str();
    for dst in &ins.dst {
        if let Some(n) = register(dst) {
            state[n] = false;
            if (m.ends_with("64") || *dst == Opnd::VccLo && !narrow) && n + 1 < state.len() {
                state[n + 1] = false;
            }
        }
    }
    if m.contains("_co_") {
        state[106..108].fill(false);
    }
    if m.starts_with("v_cmpx_") || m.contains("saveexec") || m.contains("wrexec") {
        state[126..128].fill(false);
    }
    if m.starts_with("v_cmpx_") {
        state[106..108].copy_from_slice(&old[106..108]);
    }
    if !matches!(ins.enc, Enc::Sop1 | Enc::Sop2) {
        return;
    }
    let Some(dst) = ins.dst.first().and_then(register) else { return };
    let words = if m.ends_with("_b64") { 2 } else { 1 };
    for k in 0..words {
        let operand =
            |at: usize| ins.src.get(at).and_then(register).and_then(|n| old.get(n + k)).copied().unwrap_or(false);
        let value = match m {
            "s_mov_b32" | "s_mov_b64" => operand(0),
            "s_and_b32" | "s_and_b64" | "s_or_b32" | "s_or_b64" | "s_cselect_b32" | "s_cselect_b64" => {
                operand(0) && operand(1)
            }
            "s_wqm_b32" | "s_wqm_b64" => quads && operand(0),
            "s_and_saveexec_b32" | "s_and_saveexec_b64" if matches!(ins.dst.as_slice(), [Opnd::Sgpr(_)]) => {
                state[126 + k] = old[126 + k] && operand(0);
                old[126 + k]
            }
            _ => false,
        };
        if let Some(word) = state.get_mut(dst + k) {
            *word = value;
        }
    }
}

#[cfg(test)]
pub(super) fn preserves(
    code: &[Insn],
    start: usize,
    end: usize,
    narrow: bool,
    aliases: &BTreeSet<u8>,
    quads: bool,
) -> bool {
    entry_masks(code, start, end, narrow, aliases, quads).is_some_and(|masks| masks[0])
}

pub(super) fn entry_masks(
    code: &[Insn],
    start: usize,
    end: usize,
    narrow: bool,
    aliases: &BTreeSet<u8>,
    quads: bool,
) -> Option<Vec<bool>> {
    if start >= end || end > code.len() {
        return None;
    }
    let mut entry = [false; 128];
    entry[126] = true;
    entry[127] = !narrow;
    for &n in aliases {
        entry[usize::from(n)] = true;
    }
    let incoming = propagate(code, start, end, narrow, quads, entry)?;
    Some(incoming.into_iter().map(|state| state.is_some_and(|s| s[126] && (narrow || s[127]))).collect())
}

/// Assume the saved mask covers the driver on entry. Every mask operation
/// that preserves an exact alias also preserves containment. Check a single
/// trip and require the saved pair still to cover the original driver at its
/// latch. A monotonically shrinking driver therefore satisfies the assumption
/// on every subsequent trip.
pub(super) fn driver_coverage(
    code: &[Insn],
    start: usize,
    latch: usize,
    narrow: bool,
    saved: u8,
    driver: u8,
) -> Option<Vec<bool>> {
    if start >= latch || latch >= code.len() {
        return None;
    }
    let words = if narrow { 1 } else { 2 };
    let mut entry = [false; 128];
    for base in [saved, driver] {
        entry[usize::from(base)..usize::from(base) + words].fill(true);
    }
    // Stop before the back edge. Its next driver is a subset of this trip's.
    let incoming = propagate(code, start, latch, narrow, false, entry)?;
    let last = incoming.last()?.as_ref()?;
    last[usize::from(saved)..usize::from(saved) + words]
        .iter()
        .all(|word| *word)
        .then(|| incoming.into_iter().map(|state| state.is_some_and(|s| s[126] && (narrow || s[127]))).collect())
}

fn propagate(
    code: &[Insn],
    start: usize,
    end: usize,
    narrow: bool,
    quads: bool,
    entry: [bool; 128],
) -> Option<Vec<Option<[bool; 128]>>> {
    let mut incoming = vec![None; end - start + 1];
    incoming[0] = Some(entry);
    let mut pending = BTreeSet::from([start]);
    while let Some(at) = pending.pop_first() {
        if at == end {
            continue;
        }
        let mut state = incoming[at - start].expect("reachable equality-flow node");
        let ins = &code[at];
        transfer(&mut state, ins, narrow, quads);
        let jump = ins.mnemonic == "s_branch";
        let conditional =
            branch::conditional(ins) || matches!(ins.mnemonic.as_str(), "s_cbranch_execz" | "s_cbranch_execnz");
        let target = if jump || conditional {
            let Ok(to) = branch::target(code, ins) else { return None };
            if to < start || to > end {
                return None;
            }
            Some(to)
        } else {
            None
        };
        for next in target.into_iter().chain((!jump).then_some(at + 1)) {
            let merged = &mut incoming[next - start];
            let previous = *merged;
            if let Some(prior) = merged {
                for (a, b) in prior.iter_mut().zip(state) {
                    *a &= b;
                }
            } else {
                *merged = Some(state);
            }
            if *merged != previous {
                pending.insert(next);
            }
        }
    }
    incoming[end - start]?;
    Some(incoming)
}

#[cfg(test)]
#[path = "../../../src/tests/hlsl/pixel_mask_equal.rs"]
mod tests;
