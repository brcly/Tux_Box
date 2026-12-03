//! Group-memory addresses private to their lane.
//!
//! ProjectScarlett's BVH walks keep a per-lane stack in group memory: the
//! slot is the lane index times four plus a wave-uniform base, a push or pop
//! moves it by 128 bytes, and a mask keeps it in the stack area:
//!
//! ```text
//! v_mbcnt_lo_u32_b32 v12, -1, 0          ; lane
//! v_lshl_add_u32     v34, v12, 2, s2     ; 4 * lane + base
//! v_add_nc_u32       v34, 0x80, v34      ; push
//! v_and_b32          v36, 0x3fc, v34     ; the slot
//! ds_wrxchg_rtn_b32  v36, v36, v43
//! ```
//!
//! Such an address is congruent to 4 * lane plus one fixed value modulo the
//! row (4 bytes times the console wave's lanes: 128 for wave32, 256 for
//! wave64), so no two lanes of a wave ever name the same slot, whatever their
//! stack depths. An exchange there touches only its own lane's word, and needs
//! no agreement between lanes about the branches around it.
//!
//! The fixed value must be the same for every lane. A slot therefore records
//! its base: a constant, or a scalar added by an instruction that runs once,
//! for the whole wave, before the first branch. Slots with different bases
//! never merge, at a join or a select.
use super::{Emitter, Enc, Insn, Opnd, branch_pc};
use std::collections::HashMap;

/// The wave-uniform part of a slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Base {
    /// A constant, modulo the row.
    Const(u32),
    /// The scalar added by the instruction at this index.
    Def(usize),
}

/// What is known of a VGPR's value in every lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Lane {
    /// The lane's position in the lower 32 lanes of a 64-lane wave
    /// (`v_mbcnt_lo_u32_b32 v, -1, 0`), which the upper half saturates.
    Low,
    /// The lane index.
    Index,
    /// 4 * lane plus the base, modulo the row.
    Slot(Base),
}

pub(super) type State = HashMap<u8, Lane>;

fn constant(o: Option<&Opnd>) -> Option<i64> {
    match o {
        Some(Opnd::ConstInt(v)) => Some(*v),
        Some(Opnd::Literal(v)) => Some(i64::from((*v).cast_signed())),
        _ => None,
    }
}

fn fact(state: &State, o: Option<&Opnd>) -> Option<Lane> {
    match o {
        Some(Opnd::Vgpr(v)) => state.get(v).copied(),
        _ => None,
    }
}

fn slot(state: &State, o: Option<&Opnd>) -> Option<Base> {
    match fact(state, o) {
        Some(Lane::Slot(base)) => Some(base),
        _ => None,
    }
}

/// Whether the program keeps EXEC in two words, as a 64-lane console wave does.
pub(super) fn wave64(code: &[Insn]) -> bool {
    code.iter().any(|i| {
        i.dst.iter().chain(&i.src).any(|o| matches!(o, Opnd::ExecHi))
            || (i.mnemonic.starts_with("s_")
                && i.mnemonic.ends_with("_b64")
                && i.dst.iter().chain(&i.src).any(|o| matches!(o, Opnd::ExecLo)))
    })
}

/// What the analysis knows of the program.
struct Shape {
    wave64: bool,
    /// Bytes per stack row: 4 * lanes.
    row: i64,
    /// Instructions before this index run once, for the whole wave.
    prologue: usize,
    /// Indices that a branch reaches.
    targets: std::collections::HashSet<usize>,
}

/// The constant a scalar holds at `idx`, when the nearest write to it is a
/// constant move that every path to `idx` passes.
fn scalar_constant(code: &[Insn], shape: &Shape, idx: usize, reg: u8) -> Option<i64> {
    for i in (0..idx).rev() {
        let op = &code[i];
        if op.dst.contains(&Opnd::Sgpr(reg))
            || (op.mnemonic.ends_with("_b64") && op.dst.contains(&Opnd::Sgpr(reg.wrapping_sub(1))))
        {
            return match op.mnemonic.as_str() {
                "s_movk_i32" => Some(op.aux.imm), // Already a sign-extended SIMM16.
                "s_mov_b32" => constant(op.src.first()),
                _ => None,
            };
        }
        if shape.targets.contains(&i) {
            return None;
        }
    }
    None
}

/// The fact an instruction gives its vector destination.
fn transfer(code: &[Insn], shape: &Shape, state: &State, idx: usize) -> Option<Lane> {
    let ins = &code[idx];
    let s = &ins.src;
    let row = shape.row;
    let low_clear = |c: i64| c & (row - 1) == 0;
    match ins.mnemonic.as_str() {
        "v_mbcnt_lo_u32_b32" if constant(s.first()) == Some(-1) && constant(s.get(1)) == Some(0) => {
            Some(if shape.wave64 { Lane::Low } else { Lane::Index })
        }
        "v_mbcnt_hi_u32_b32"
            if constant(s.first()) == Some(-1) && matches!(fact(state, s.get(1)), Some(Lane::Low | Lane::Index)) =>
        {
            Some(Lane::Index)
        }
        "v_mov_b32" => fact(state, s.first()),
        "v_lshlrev_b32" if constant(s.first()) == Some(2) && fact(state, s.get(1)) == Some(Lane::Index) => {
            Some(Lane::Slot(Base::Const(0)))
        }
        "v_lshl_add_u32" if fact(state, s.first()) == Some(Lane::Index) && constant(s.get(1)) == Some(2) => {
            let value = match s.get(2) {
                Some(Opnd::Sgpr(reg)) => scalar_constant(code, shape, idx, *reg),
                o => constant(o),
            };
            match (value, s.get(2)) {
                (Some(c), _) => Some(Lane::Slot(Base::Const(u32::try_from(c & (row - 1)).ok()?))),
                (None, Some(Opnd::Sgpr(_))) if idx < shape.prologue => Some(Lane::Slot(Base::Def(idx))),
                _ => None,
            }
        }
        // A push or pop: a whole number of rows.
        "v_add_nc_u32" | "v_add_u32" | "v_sub_nc_u32" => [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
            let base = slot(state, s.get(a))?;
            constant(s.get(b)).is_some_and(low_clear).then_some(Lane::Slot(base))
        }),
        // A mask that keeps the lane bits and clears bits 0..1. A constant
        // base loses its own low two bits; 4 * lane has none to carry.
        "v_and_b32" => [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
            let mask = constant(s.get(a))?;
            let base = slot(state, s.get(b))?;
            (mask & (row - 4) == row - 4 && mask & 3 == 0).then_some(Lane::Slot(match base {
                Base::Const(r) => Base::Const(r & !3),
                def @ Base::Def(_) => def,
            }))
        }),
        // Flags kept above the row: bits that leave the slot's low bits alone.
        "v_or_b32" => [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
            let base = slot(state, s.get(b))?;
            constant(s.get(a)).is_some_and(low_clear).then_some(Lane::Slot(base))
        }),
        "v_and_or_b32" => {
            let base = slot(state, s.get(2))?;
            (constant(s.first()).is_some_and(low_clear) || constant(s.get(1)).is_some_and(low_clear))
                .then_some(Lane::Slot(base))
        }
        "v_bfe_u32" if constant(s.get(1)) == Some(0) && constant(s.get(2)).is_some_and(|w| w < 32 && 1 << w >= row) => {
            slot(state, s.first()).map(Lane::Slot)
        }
        // A per-lane choice between two slots of one base.
        "v_cndmask_b32" => match (slot(state, s.first()), slot(state, s.get(1))) {
            (Some(a), Some(b)) if a == b => Some(Lane::Slot(a)),
            _ => None,
        },
        _ => None,
    }
}

/// For each instruction, the VGPRs known to hold a lane-private slot when it runs.
pub(super) fn slots(code: &[Insn]) -> Vec<Option<State>> {
    let n = code.len();
    let at: HashMap<usize, usize> = code.iter().enumerate().map(|(i, op)| (op.offset, i)).collect();
    let branch = |op: &Insn| op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_some();
    let target = |op: &Insn| usize::try_from(branch_pc(op)).ok().and_then(|t| at.get(&t).copied());
    let first_branch = code.iter().position(branch).unwrap_or(n);
    let first_target = code.iter().filter(|op| branch(op)).map(|op| target(op).unwrap_or(0)).min().unwrap_or(n);
    let wave64 = wave64(code);
    let targets = code.iter().filter(|op| branch(op)).filter_map(target).collect();
    let shape =
        Shape { wave64, row: if wave64 { 256 } else { 128 }, prologue: first_branch.min(first_target + 1), targets };
    let successors = |i: usize| -> Vec<usize> {
        let op = &code[i];
        if op.mnemonic == "s_endpgm" {
            return Vec::new();
        }
        if branch(op) {
            let mut out: Vec<usize> = target(op).into_iter().collect();
            if op.op != 2 && i + 1 < n {
                out.push(i + 1);
            }
            return out;
        }
        if i + 1 < n { vec![i + 1] } else { Vec::new() }
    };
    let mut states: Vec<Option<State>> = vec![None; n];
    if n == 0 {
        return states;
    }
    states[0] = Some(State::new());
    let mut work = vec![0usize];
    while let Some(i) = work.pop() {
        let Some(mut state) = states[i].clone() else { continue };
        let op = &code[i];
        let result = transfer(code, &shape, &state, i);
        for d in &op.dst {
            if let Opnd::Vgpr(v) = d {
                state.remove(v);
            }
        }
        // Wider results end the facts of the registers they also fill.
        if let (Some(Opnd::Vgpr(v)), true) = (
            op.dst.first(),
            op.mnemonic.contains("_b64") || op.mnemonic.contains("dwordx") || op.mnemonic.contains("bvh"),
        ) {
            for k in 1..4 {
                state.remove(&v.wrapping_add(k));
            }
        }
        if let (Some(fact), Some(Opnd::Vgpr(v))) = (result, op.dst.first()) {
            state.insert(*v, fact);
        }
        for next in successors(i) {
            let merged = match &states[next] {
                None => Some(state.clone()),
                Some(old) => {
                    let joined: State =
                        old.iter().filter(|(k, v)| state.get(k) == Some(v)).map(|(k, v)| (*k, *v)).collect();
                    (joined.len() != old.len()).then_some(joined)
                }
            };
            if let Some(merged) = merged {
                states[next] = Some(merged);
                work.push(next);
            }
        }
    }
    states
}

impl Emitter<'_> {
    pub(super) fn lane_slots(&self) -> &[Option<State>] {
        self.lane_slot_facts.get_or_init(|| slots(&self.insns))
    }
}

/// Whether the address operand of the group-memory instruction at `idx` is a
/// lane-private slot.
pub(super) fn private(slots: &[Option<State>], code: &[Insn], idx: usize) -> bool {
    let Some(Opnd::Vgpr(address)) = code[idx].src.first() else { return false };
    slots.get(idx).and_then(Option::as_ref).is_some_and(|state| matches!(state.get(address), Some(Lane::Slot(_))))
}

#[cfg(test)]
#[path = "../tests/hlsl/lane_slots.rs"]
mod tests;
