//! Remove unused copies of wave masks through fixed VGPR lanes. Track EXEC,
//! each half of VCC and the independently addressable lanes of one VGPR.
//! Other instructions and unresolved edges can observe all of that state.
use super::raster_peel::target;
use super::*;

const LANES: u64 = u32::MAX as u64;
const LO: u64 = 1 << 32;
const HI: u64 = 1 << 33;
const VCC: u64 = LO | HI;
const EXEC: u64 = 1 << 34;
const ALL: u64 = LANES | VCC | EXEC;

fn input(operand: Opnd, vector: u8) -> u64 {
    match operand {
        Opnd::VccLo => LO,
        Opnd::VccHi => HI,
        Opnd::ExecLo | Opnd::ExecHi => EXEC,
        Opnd::Vgpr(v) if v == vector => LANES,
        Opnd::Vgpr(_) | Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => 0,
        Opnd::M0 | Opnd::Scc | Opnd::Null | Opnd::Raw(_) | Opnd::Temp(_) => ALL,
    }
}

// Only track lane indices common to both guest wave widths. Other indices
// and dynamic indexing can alias these slots and take the conservative path.
fn lane(ins: &Insn) -> Option<u64> {
    if ins.enc != Enc::Vop3 || ins.aux.mask != 0 || ins.aux.imm != 0 || ins.aux.imm2 != 0 {
        return None;
    }
    let Opnd::ConstInt(n @ 0..=31) = ins.src.get(1)? else { return None };
    Some(1 << n)
}

fn mask_pair(operands: &[Opnd]) -> Option<u64> {
    match operands {
        [Opnd::ExecLo] => Some(EXEC),
        [Opnd::VccLo] => Some(VCC),
        [Opnd::Sgpr(n)] if *n <= 104 && n.is_multiple_of(2) => Some(0),
        _ => None,
    }
}

// Return liveness before the instruction and whether its sole effect is dead.
fn transfer(ins: &Insn, vector: u8, after: u64, compare_mask: u64) -> (u64, bool) {
    let name = ins.mnemonic.as_str();
    let copy = |dst: u64, src: u64, removable: bool| {
        if removable && after & dst == 0 { (after, true) } else { ((after & !dst) | src, false) }
    };
    match (name, ins.dst.as_slice(), ins.src.as_slice()) {
        ("v_writelane_b32", [Opnd::Vgpr(v)], [value @ (Opnd::VccLo | Opnd::VccHi), ..]) if *v == vector => {
            if let Some(slot) = lane(ins) {
                return copy(slot, input(*value, vector), true);
            }
        }
        // The VOP3 decoder exposes VDST as a VGPR selector. READLANE uses
        // those eight bits as a scalar destination, including VCC_LO/HI.
        ("v_readlane_b32", [Opnd::Vgpr(d @ (106 | 107))], [Opnd::Vgpr(v), ..]) if *v == vector => {
            if let Some(slot) = lane(ins) {
                return copy(if *d == 106 { LO } else { HI }, slot, true);
            }
        }
        ("s_mov_b64", dst, src) => {
            if let (Some(dst), Some(src)) = (mask_pair(dst), mask_pair(src)) {
                return copy(dst, src, matches!((dst, src), (EXEC, VCC) | (VCC, EXEC)));
            }
        }
        ("s_nop" | "v_nop", ..) => return (after, false),
        _ => {}
    }
    // For single-dword vector operations the operand list covers every
    // VGPR source. Preserve implicit EXEC and conditional-select VCC reads.
    let ordinary = matches!(
        name,
        "v_mov_b32"
            | "v_xor_b32"
            | "v_and_b32"
            | "v_add_nc_u32"
            | "v_lshl_add_u32"
            | "v_cndmask_b32"
            | "v_cvt_u32_f32"
            | "v_cvt_pkrtz_f16_f32"
            | "exp"
    );
    let compare = ins.enc == Enc::Vopc && (name.ends_with("_u32") || name.ends_with("_i32") || name.ends_with("_f32"));
    if (ordinary || compare) && ins.aux.sdwa.is_none() {
        let sources = ins.src.iter().fold(EXEC, |used, op| used | input(*op, vector));
        // CMPX changes EXEC. An ordinary wave32 compare overwrites VCC_LO
        // and leaves VCC_HI available to scalar instructions.
        let killed = if compare && name.starts_with("v_cmp_") { compare_mask } else { 0 };
        let condition = if name == "v_cndmask_b32" { VCC } else { 0 };
        return ((after & !killed) | sources | condition, false);
    }
    (ALL, false)
}

pub(super) fn discard_dead_masks(code: &mut [Insn], guest_wave_size: Option<u8>) {
    let compare_mask = if guest_wave_size == Some(64) { VCC } else { LO };
    let vectors: std::collections::BTreeSet<_> = code
        .iter()
        .filter_map(|ins| match ins.dst.as_slice() {
            [Opnd::Vgpr(v)]
                if ins.mnemonic == "v_writelane_b32" && matches!(ins.src.first(), Some(Opnd::VccLo | Opnd::VccHi)) =>
            {
                Some(*v)
            }
            _ => None,
        })
        .collect();
    if vectors.is_empty()
        || code.iter().any(|ins| ins.mnemonic.contains("gpr_idx") || ins.mnemonic.starts_with("s_setreg"))
    {
        return;
    }
    for vector in vectors {
        let mut live = vec![ALL; code.len() + 1];
        for at in (0..code.len()).rev() {
            let ins = &code[at];
            let fallthrough = live[at + 1];
            let (before, dead) = match ins.mnemonic.as_str() {
                "s_endpgm" => (VCC | EXEC, false),
                name @ ("s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_execz" | "s_cbranch_execnz"
                | "s_cbranch_vccz" | "s_cbranch_vccnz") => {
                    // Back edges still have ALL at their target in this scan.
                    let taken = target(code, ins).map_or(ALL, |to| live[to]);
                    let before = match name {
                        "s_branch" => taken,
                        "s_cbranch_execz" | "s_cbranch_execnz" => taken | fallthrough | EXEC,
                        "s_cbranch_vccz" | "s_cbranch_vccnz" => taken | fallthrough | VCC,
                        _ => taken | fallthrough,
                    };
                    (before, false)
                }
                _ => transfer(ins, vector, fallthrough, compare_mask),
            };
            live[at] = before;
            if dead {
                let ins = &mut code[at];
                ins.mnemonic = "s_nop".into();
                ins.enc = Enc::Sopp;
                ins.op = 0;
                ins.aux = Default::default();
                ins.dst.clear();
                ins.src.clear();
                ins.raw.fill(0xbf80_0000);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/hlsl/raster_spills.rs"]
mod tests;
