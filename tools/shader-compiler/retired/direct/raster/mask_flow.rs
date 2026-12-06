//! Prove that a forward region cannot enable a quad outside its entry EXEC.
//! WQM may enable neighbors within those quads. Scalar outputs still
//! need the resource guard's invalidation at the join; they are wave values.
use super::{Enc, Insn, Opnd, branch};
use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bound {
    Empty,
    Entry,
    Unknown,
}

impl Bound {
    fn join(self, other: Self) -> Self {
        if self == other {
            self
        } else if self == Self::Unknown || other == Self::Unknown {
            Self::Unknown
        } else {
            Self::Entry
        }
    }

    fn and(self, other: Self) -> Self {
        if self == Self::Empty || other == Self::Empty {
            Self::Empty
        } else if self == Self::Entry || other == Self::Entry {
            Self::Entry
        } else {
            Self::Unknown
        }
    }
}

type State = [Bound; 128];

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

fn operand(state: &State, op: &Opnd, high: usize) -> Bound {
    if matches!(op, Opnd::ConstInt(0) | Opnd::Literal(0)) {
        return Bound::Empty;
    }
    register(op).and_then(|n| state.get(n + high)).copied().unwrap_or(Bound::Unknown)
}

fn transfer(state: &mut State, ins: &Insn, narrow: bool) -> Option<()> {
    if (ins.mnemonic.contains("saveexec")
        && !matches!(ins.mnemonic.as_str(), "s_and_saveexec_b32" | "s_and_saveexec_b64"))
        || ins.mnemonic.contains("wrexec")
            && !matches!(ins.mnemonic.as_str(), "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64")
    {
        return None;
    }
    // A vector comparison writes one bit per guest lane. Its scalar result
    // occupies only one word in wave32, even for a comparison of 64-bit inputs.
    if ins.mnemonic.starts_with("v_cmp_") && matches!(ins.enc, Enc::Vopc | Enc::Vop3) {
        let dst = register(ins.dst.first()?)?;
        let width = if narrow { 1 } else { 2 };
        let exec = [state[126], state[127]];
        state.get_mut(dst..dst + width)?.copy_from_slice(&exec[..width]);
        return Some(());
    }
    let old = *state;
    // Partial and multiword writes invalidate their entire physical extent.
    for n in 0..106 {
        if crate::rdna2::clobbers_scalar(ins, n) {
            state[usize::from(n)] = Bound::Unknown;
        }
    }
    for dst in &ins.dst {
        if let Some(n) = register(dst) {
            state[n] = Bound::Unknown;
            if ins.mnemonic.ends_with("64") && n + 1 < state.len() {
                state[n + 1] = Bound::Unknown;
            }
            if *dst == Opnd::VccLo && !narrow {
                state[107] = Bound::Unknown;
            }
        }
    }
    let m = ins.mnemonic.as_str();
    if m.starts_with("v_cmpx_") {
        // GFX10 CMPX changes EXEC, not VCC. The decoder's printed VCC
        // operand must not manufacture a new mask provenance for it.
        state[106..108].copy_from_slice(&old[106..108]);
        state[126..128].copy_from_slice(&old[126..128]);
    } else if matches!(ins.enc, Enc::Sop1 | Enc::Sop2) {
        let width = if m.ends_with("_b64") { 2 } else { 1 };
        if let Some(dst) = ins.dst.first().and_then(register) {
            for k in 0..width {
                let a = ins.src.first().map_or(Bound::Unknown, |op| operand(&old, op, k));
                let b = ins.src.get(1).map_or(Bound::Unknown, |op| operand(&old, op, k));
                let value = match m {
                    "s_mov_b32" | "s_mov_b64" => a,
                    "s_wqm_b32" | "s_wqm_b64" => a,
                    "s_and_b32" | "s_and_b64" => a.and(b),
                    "s_andn2_b32" | "s_andn2_b64" => a,
                    "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" => a.join(b),
                    "s_cselect_b32" | "s_cselect_b64" => a.join(b),
                    "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                        // Both outputs receive source & ~old_EXEC. Clearing
                        // bits cannot enable lanes outside the source's quads.
                        state[126 + k] = a;
                        a
                    }
                    "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                        state[126 + k] = old[126 + k].and(a);
                        old[126 + k]
                    }
                    _ => Bound::Unknown,
                };
                *state.get_mut(dst + k)? = value;
            }
        }
    }
    Some(())
}

/// Every reachable instruction executes within the entry mask's quads. Both
/// successors of a conditional branch are considered; joins retain only the
/// bounds established by all incoming paths, including loop back edges.
/// The finite lattice reaches a fixed point without assuming that a later
/// iteration's definition is available on the first trip.
pub(super) fn bounded(code: &[Insn], start: usize, end: usize, narrow: bool) -> bool {
    analyze(code, start..end, start, narrow, None, &[])
}

/// Masks already proven to stay in the entry quads can supply restores
/// inside a guarded block. Every later write still invalidates these facts.
pub(super) fn bounded_with_aliases(code: &[Insn], start: usize, end: usize, narrow: bool, aliases: &[u8]) -> bool {
    analyze(code, start..end, start, narrow, None, aliases)
}

/// A loop may carry its remaining lanes in an SGPR pair. EXEC can arrive
/// from the preceding selection, so the body must establish its new bounds
/// before executing any vector work, on the first and every later trip.
pub(super) fn bounded_driver(code: &[Insn], start: usize, end: usize, narrow: bool, base: u8) -> bool {
    if base > 105 || !narrow && !base.is_multiple_of(2) {
        return false;
    }
    analyze(code, start..end, start, narrow, Some(base), &[])
}

/// The all-dead coverage edge terminates with a null export. It cannot
/// reactivate a quad on any path that continues to the region's join.
pub(super) fn null_exit(code: &[Insn], at: usize, target: usize, narrow: bool) -> bool {
    let Some(previous) = at.checked_sub(1).and_then(|i| code.get(i)) else { return false };
    let [keep @ Opnd::Sgpr(_)] = previous.dst.as_slice() else { return false };
    if code[at].mnemonic != "s_cbranch_scc0"
        || previous.mnemonic != if narrow { "s_andn2_b32" } else { "s_andn2_b64" }
        || previous.src != [*keep, Opnd::ExecLo]
    {
        return false;
    }
    let scheduling = |mut index: usize| {
        while code.get(index).is_some_and(|op| matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop")) {
            index += 1;
        }
        index
    };
    let mut index = scheduling(target);
    let and = if narrow { "s_and_b32" } else { "s_and_b64" };
    if code
        .get(index)
        .is_some_and(|op| op.mnemonic == and && op.dst == [Opnd::ExecLo] && op.src == [Opnd::ExecLo, *keep])
    {
        index = scheduling(index + 1);
    }
    let Some(restore) = code.get(index) else { return false };
    if restore.mnemonic != if narrow { "s_mov_b32" } else { "s_mov_b64" }
        || restore.dst != [Opnd::ExecLo]
        || restore.src != [*keep]
    {
        return false;
    }
    index = scheduling(index + 1);
    let Some(null) = code.get(index) else { return false };
    null.enc == Enc::Exp
        && null.aux.imm == 9
        && null.aux.mask == 0
        && null.raw[0] & 0x1800 == 0x1800
        && code.get(scheduling(index + 1)).is_some_and(|end| end.mnemonic == "s_endpgm")
}

pub(super) fn bounded_driver_exit(
    code: &[Insn],
    head: usize,
    entry: usize,
    end: usize,
    narrow: bool,
    base: u8,
) -> bool {
    // Start after the retirement test. A later loop trip can revisit code
    // before this test, with only the bounds established on the back edge.
    base <= 105 && (narrow || base.is_multiple_of(2)) && analyze(code, head..end, entry, narrow, Some(base), &[])
}

fn analyze(
    code: &[Insn],
    region: std::ops::Range<usize>,
    entry_at: usize,
    narrow: bool,
    driver: Option<u8>,
    aliases: &[u8],
) -> bool {
    let (start, end) = (region.start, region.end);
    if !(start..=end).contains(&entry_at) || end >= code.len() || !super::mode_flow::local_rounding(code, start, end) {
        return false;
    }
    let mut entry = [Bound::Unknown; 128];
    if let Some(base) = driver {
        entry[usize::from(base)] = Bound::Entry;
        if !narrow {
            entry[usize::from(base) + 1] = Bound::Entry;
        }
    } else {
        entry[126] = Bound::Entry;
        entry[127] = if narrow { Bound::Empty } else { Bound::Entry };
    }
    for &alias in aliases {
        let Some(word) = entry.get_mut(usize::from(alias)) else { return false };
        *word = Bound::Entry;
    }
    let mut incoming = vec![None; end - start + 1];
    incoming[entry_at - start] = Some(entry);
    let mut pending = BTreeSet::from([entry_at]);
    while let Some(at) = pending.pop_first() {
        if at == end {
            continue;
        }
        let mut state = incoming[at - start].expect("reachable mask-flow node");
        let ins = &code[at];
        let vector = matches!(
            ins.enc,
            Enc::Vop1
                | Enc::Vop2
                | Enc::Vop3
                | Enc::Vopc
                | Enc::Vinterp
                | Enc::Mimg
                | Enc::Mubuf
                | Enc::Mtbuf
                | Enc::Ds
                | Enc::Flat
                | Enc::Exp
        ) && ins.mnemonic != "v_nop";
        let known = |s: &State| s[126] != Bound::Unknown && (narrow || s[127] != Bound::Unknown);
        if vector && !known(&state) {
            return false;
        }
        if ins.enc == Enc::Exp
            || ins.mnemonic.starts_with("s_setreg") && !super::mode_flow::rounding_write(ins)
            || ins.dst.contains(&Opnd::M0)
                && !(ins.mnemonic == "s_mov_b32" && matches!(ins.src.as_slice(), [Opnd::Sgpr(_)]))
            || matches!(ins.mnemonic.as_str(), "s_endpgm" | "s_barrier" | "s_swappc_b64" | "s_setpc_b64")
        {
            return false;
        }
        if transfer(&mut state, ins, narrow).is_none() {
            return false;
        }
        if driver.is_none() && !known(&state) {
            return false;
        }
        let jump = ins.mnemonic == "s_branch";
        let conditional =
            branch::conditional(ins) || matches!(ins.mnemonic.as_str(), "s_cbranch_execz" | "s_cbranch_execnz");
        let target = if jump || conditional {
            let Ok(target) = branch::target(code, ins) else { return false };
            if target < start || target > end {
                if !null_exit(code, at, target, narrow) {
                    return false;
                }
                None
            } else {
                Some(target)
            }
        } else {
            None
        };
        for next in target.into_iter().chain((!jump).then_some(at + 1)) {
            let merged = &mut incoming[next - start];
            let previous = *merged;
            if let Some(prior) = merged {
                for (dst, value) in prior.iter_mut().zip(state) {
                    *dst = dst.join(value);
                }
            } else {
                *merged = Some(state);
            }
            if *merged != previous {
                pending.insert(next);
            }
        }
    }
    incoming[end - start].is_some()
}

#[cfg(test)]
#[path = "../../../src/tests/hlsl/pixel_mask_flow.rs"]
mod tests;
