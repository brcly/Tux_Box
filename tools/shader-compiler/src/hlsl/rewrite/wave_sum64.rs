//! Whole-wave sums of 64-bit integers.
//!
//! ProjectScarlett's ray binning counts lanes with a 64-bit total over the
//! active lanes of a wave32:
//!
//! ```text
//!   s_or_saveexec_b32 sS, -1           ; save EXEC, enable every lane
//!   v_mov_b32 vA, 0 ; v_mov_b32 vB, 0
//!   v_cndmask_b32 vA, vA, vX, sS       ; inactive lanes contribute zero
//!   v_cndmask_b32 vB, vB, vY, sS
//!   v_mov_b32 vT, vA <dpp> ; v_mov_b32 vU, vB <dpp>   ; or v_permlanex16_b32
//!   v_add_co_u32 vA, vT, vA ; v_add_co_ci_u32 vB, vU, vB
//!   ...                                ; more steps
//!   v_readlane_b32 sR, vA, 0 ; v_readlane_b32 sR+1, vB, 0
//!   s_mov_b32 exec_lo, sS
//! ```
//!
//! The steps are accepted when, followed lane by lane, each adds sets of
//! lanes that do not overlap and lane 0 ends with every lane of the wave. The
//! region becomes one synthetic instruction that writes the total, under the
//! contract of the min/max reductions in `reductions`: every invocation runs
//! it, and inactive lanes contribute zero.
use super::*;

thread_local!(static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Run `f` with the lowering on. The pipeline tries it only after every
/// other route has refused a program, so a program that already translates
/// keeps its translation.
pub(in crate::hlsl) fn with_wave_sums<T>(f: impl FnOnce() -> T) -> T {
    ENABLED.with(|c| c.set(true));
    let out = f();
    ENABLED.with(|c| c.set(false));
    out
}

/// The synthetic total: dst `[sR, sR+1]`, src `[vX, vY, sS]`.
pub(in crate::hlsl) const OP_WAVE_SUM_U64: u32 = 0x7fe8;

/// The lane each lane reads in one exchange step, or `None` when the step is
/// not a plain whole-wave move.
fn source(op: &Insn) -> Option<(u8, [u32; 32])> {
    let mut lanes = [0u32; 32];
    match (op.mnemonic.as_str(), op.src.as_slice()) {
        ("v_mov_b32", [Opnd::Raw(233 | 234)]) => {
            let ctrl = *op.raw.get(1)?;
            let sel = ctrl >> 8;
            for (i, lane) in (0u32..).zip(lanes.iter_mut()) {
                *lane = (i & !7) | ((sel >> (3 * (i & 7))) & 7);
            }
            Some(((ctrl & 0xff) as u8, lanes))
        }
        ("v_mov_b32", [Opnd::Raw(250)]) => {
            let ctrl = *op.raw.get(1)?;
            // Full row and bank masks, no source modifiers.
            if ctrl >> 24 != 0xff || (ctrl >> 20) & 3 != 0 {
                return None;
            }
            let field = (ctrl >> 8) & 0x1ff;
            for (i, lane) in (0u32..).zip(lanes.iter_mut()) {
                *lane = match field {
                    0..=0xff => (i & !3) | ((field >> (2 * (i & 3))) & 3),
                    0x140 => (i & !15) | (15 - (i & 15)),
                    0x141 => (i & !7) | (7 - (i & 7)),
                    _ => return None,
                };
            }
            Some(((ctrl & 0xff) as u8, lanes))
        }
        ("v_permlanex16_b32", [Opnd::Vgpr(v), low, high]) => {
            let word = |o: &Opnd| match o {
                Opnd::ConstInt(k) => Some(crate::rdna2::low_word(*k)),
                Opnd::Literal(k) => Some(*k),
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
                | Opnd::Temp(_) => None,
            };
            let selectors = u64::from(word(low)?) | (u64::from(word(high)?) << 32);
            for (i, lane) in (0u32..).zip(lanes.iter_mut()) {
                *lane = ((i ^ 16) & !15) | ((selectors >> (4 * (i & 15))) & 15) as u32;
            }
            Some((*v, lanes))
        }
        _ => None,
    }
}

fn vgpr(o: Option<&Opnd>) -> Option<u8> {
    match o {
        Some(Opnd::Vgpr(v)) => Some(*v),
        _ => None,
    }
}

/// Recognise one region starting at `a`; returns its last index.
fn region(insns: &[Insn], a: usize) -> Option<(usize, u8, u8, u8, u8, u8, Vec<u8>)> {
    let op = |i: usize| insns.get(i);
    let save = op(a)?;
    let Some(&Opnd::Sgpr(saved)) = save.dst.first() else { return None };
    if save.mnemonic != "s_or_saveexec_b32" || save.src.as_slice() != [Opnd::ConstInt(-1)] {
        return None;
    }
    let zero = |i: usize| {
        op(i)
            .filter(|x| x.mnemonic == "v_mov_b32" && x.src.as_slice() == [Opnd::ConstInt(0)])
            .and_then(|x| vgpr(x.dst.first()))
    };
    let (acc_lo, acc_hi) = (zero(a + 1)?, zero(a + 2)?);
    let select = |i: usize, acc: u8| -> Option<u8> {
        let x = op(i)?;
        (x.mnemonic == "v_cndmask_b32"
            && vgpr(x.dst.first()) == Some(acc)
            && vgpr(x.src.first()) == Some(acc)
            && x.src.get(2) == Some(&Opnd::Sgpr(saved)))
        .then(|| vgpr(x.src.get(1)))
        .flatten()
    };
    let (in_lo, in_hi) = (select(a + 3, acc_lo)?, select(a + 4, acc_hi)?);
    // Which lanes each lane has summed.
    let mut sets: [u32; 32] = std::array::from_fn(|i| 1 << i);
    let mut scratch = vec![acc_lo, acc_hi];
    let mut i = a + 5;
    loop {
        let x = op(i)?;
        if x.mnemonic == "v_readlane_b32" {
            break;
        }
        let (move_lo, move_hi, add_lo, add_hi) = (x, op(i + 1)?, op(i + 2)?, op(i + 3)?);
        let (from_lo, lanes) = source(move_lo)?;
        let (from_hi, lanes_hi) = source(move_hi)?;
        let (t, u) = (vgpr(move_lo.dst.first())?, vgpr(move_hi.dst.first())?);
        if from_lo != acc_lo
            || from_hi != acc_hi
            || lanes != lanes_hi
            || t == u
            || [t, u].iter().any(|r| [acc_lo, acc_hi, in_lo, in_hi].contains(r))
            || add_lo.mnemonic != "v_add_co_u32"
            || vgpr(add_lo.dst.first()) != Some(acc_lo)
            || add_lo.src.get(..2) != Some(&[Opnd::Vgpr(t), Opnd::Vgpr(acc_lo)][..])
            || add_hi.mnemonic != "v_add_co_ci_u32"
            || vgpr(add_hi.dst.first()) != Some(acc_hi)
            || add_hi.src.get(..2) != Some(&[Opnd::Vgpr(u), Opnd::Vgpr(acc_hi)][..])
        {
            return None;
        }
        // A lane that adds a lane it already counted would count it twice.
        if (0..32).any(|l| sets[l] & sets[lanes[l] as usize] != 0) {
            return None;
        }
        sets = std::array::from_fn(|l| sets[l] | sets[lanes[l] as usize]);
        scratch.extend([t, u]);
        i += 4;
    }
    if sets[0] != u32::MAX {
        return None;
    }
    let read = |i: usize, acc: u8| -> Option<u8> {
        let x = op(i)?;
        (x.mnemonic == "v_readlane_b32" && vgpr(x.src.first()) == Some(acc) && x.src.get(1) == Some(&Opnd::ConstInt(0)))
            .then(|| match x.dst.first() {
                Some(Opnd::Vgpr(n) | Opnd::Sgpr(n)) => Some(*n),
                _ => None,
            })
            .flatten()
    };
    let (res_lo, res_hi) = (read(i, acc_lo)?, read(i + 1, acc_hi)?);
    let restore = op(i + 2)?;
    if res_hi != res_lo.checked_add(1)?
        || restore.mnemonic != "s_mov_b32"
        || restore.dst.first() != Some(&Opnd::ExecLo)
        || restore.src.as_slice() != [Opnd::Sgpr(saved)]
    {
        return None;
    }
    scratch.sort_unstable();
    scratch.dedup();
    Some((i + 2, saved, in_lo, in_hi, res_lo, acc_lo, scratch))
}

/// Whether every register in `regs` is written before it is read on every
/// path after `end`.
fn dead_after(insns: &[Insn], end: usize, regs: &[u8]) -> bool {
    let at: std::collections::HashMap<usize, usize> = insns.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let all = (1u32 << regs.len()) - 1;
    let bit = |v: u8| regs.iter().position(|&r| r == v).map(|k| 1u32 << k);
    let mut seen = std::collections::HashSet::new();
    let mut work = vec![(end + 1, all)];
    while let Some((i, mut open)) = work.pop() {
        if open == 0 || !seen.insert((i, open)) {
            continue;
        }
        let Some(x) = insns.get(i) else { return false };
        if x.src.iter().any(|o| matches!(o, Opnd::Vgpr(v) if bit(*v).is_some_and(|b| open & b != 0))) {
            return false;
        }
        if x.mnemonic == "s_endpgm" {
            continue;
        }
        if matches!(x.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64") {
            return false;
        }
        for d in &x.dst {
            if let Opnd::Vgpr(v) = d {
                open &= !bit(*v).unwrap_or(0);
            }
        }
        if x.enc == Enc::Sopp && Emitter::branch_cond(x.op).is_some() {
            let Some(&target) = usize::try_from(branch_pc(x)).ok().and_then(|t| at.get(&t)) else { return false };
            work.push((target, open));
            if x.op == 2 {
                continue;
            }
        }
        work.push((i + 1, open));
    }
    true
}

/// Lower every recognised region. Returns whether any was lowered; each
/// needs the host wave to be the guest's 32 lanes.
pub(in crate::hlsl) fn lower_wave_sums_u64(insns: &mut [Insn]) -> bool {
    if !ENABLED.with(std::cell::Cell::get) {
        return false;
    }
    let mut any = false;
    let mut a = 0;
    while a < insns.len() {
        let Some((end, saved, in_lo, in_hi, res, acc_lo, scratch)) = region(insns, a) else {
            a += 1;
            continue;
        };
        if !dead_after(insns, end, &scratch) {
            a = end + 1;
            continue;
        }
        let save = &mut insns[a];
        save.mnemonic = "s_mov_b32".into();
        save.op = 3;
        save.src = vec![Opnd::ExecLo];
        for x in &mut insns[a + 1..end - 2] {
            x.enc = Enc::Vop1;
            x.op = 0;
            x.mnemonic = "v_nop".into();
            x.dst = vec![Opnd::Vgpr(acc_lo)];
            x.src = vec![];
            x.aux = Default::default();
            x.raw = vec![0x7e00_0000]; // v_nop, one word
        }
        let sum = &mut insns[end - 2];
        sum.enc = Enc::Vop3;
        sum.op = OP_WAVE_SUM_U64;
        sum.mnemonic = "tb_wave_sum_u64".into();
        sum.dst = vec![Opnd::Sgpr(res), Opnd::Sgpr(res + 1)];
        sum.src = vec![Opnd::Vgpr(in_lo), Opnd::Vgpr(in_hi), Opnd::Sgpr(saved)];
        let second = &mut insns[end - 1];
        second.enc = Enc::Vop1;
        second.op = 0;
        second.mnemonic = "v_nop".into();
        second.dst = vec![Opnd::Vgpr(acc_lo)];
        second.src = vec![];
        second.aux = Default::default();
        second.raw = vec![0x7e00_0000];
        any = true;
        a = end + 1;
    }
    any
}

#[cfg(test)]
#[path = "../../tests/hlsl/wave_sum64.rs"]
mod tests;
