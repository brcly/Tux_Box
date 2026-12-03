//! Scalar operations that preserve wave uniformity in the full-mask emitter.
use super::super::{Emitter, Enc, Insn, LANE_TEMP_BASE, Opnd, Res, ray_resolve, wave_sum};
use super::{Flow, first_lane, scalar};
use crate::rdna2::clobbers_scalar;
use std::collections::BTreeSet;

pub(super) struct Effect {
    pub(super) scalar_writes: u128,
    pub(super) writes_scc: bool,
}

impl Effect {
    pub(super) fn new(op: &Insn) -> Self {
        let m = op.mnemonic.as_str();
        let mut scalar_writes = 0;
        if let Some((reg, _)) = first_lane(op) {
            scalar_writes = 1 << reg;
        } else if m.starts_with("v_cmp_") {
            if let Some(reg) = op.dst.first().copied().and_then(scalar) {
                scalar_writes = 1 << reg;
            }
        } else if !m.starts_with("v_cmpx_")
            && !m.starts_with("s_cmpk_")
            && !matches!(m, "s_setreg_b32" | "s_setreg_imm32_b32")
            && (!op.dst.is_empty() || op.enc == Enc::Vop3)
        {
            scalar_writes = (0..106).filter(|&reg| clobbers_scalar(op, reg)).fold(0, |set, reg| set | (1 << reg));
        }
        let writes_scc = op.dst.contains(&Opnd::Scc)
            || matches!(op.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc)
                && !matches!(
                    m,
                    "s_mov_b32"
                        | "s_mov_b64"
                        | "s_movk_i32"
                        | "s_ff1_i32_b32"
                        | "s_mul_i32"
                        | "s_mulk_i32"
                        | "s_cselect_b32"
                        | "s_cselect_b64"
                        | "s_getpc_b64"
                        | "s_setreg_b32"
                        | "s_setreg_imm32_b32"
                        | "s_waitcnt_vscnt"
                        | "s_waitcnt_vmcnt"
                        | "s_waitcnt_expcnt"
                        | "s_waitcnt_lgkmcnt"
                );
        Self { scalar_writes, writes_scc }
    }

    /// The effect in a 32-lane program, where a VOP3B carry-out is one SGPR.
    /// `clobbers_scalar` does not know the wave size and also counts the next
    /// register, which only a 64-lane wave writes.
    pub(super) fn new_wave32(op: &Insn) -> Self {
        let mut effect = Self::new(op);
        let carry = op.enc == Enc::Vop3
            && (op.mnemonic.contains("_co_")
                || matches!(
                    op.mnemonic.as_str(),
                    "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64"
                ));
        let next = ((op.raw[0] >> 8) & 127) + 1;
        if carry && next < 106 && !op.dst.iter().any(|d| matches!(d, Opnd::Sgpr(n) if u32::from(*n) == next)) {
            effect.scalar_writes &= !(1u128 << next);
        }
        effect
    }

    pub(super) fn writes(&self, reg: u8) -> bool {
        self.scalar_writes & (1 << reg) != 0
    }
}

fn scalar_value(op: Opnd) -> bool {
    matches!(
        op,
        Opnd::Sgpr(0..=105)
            | Opnd::ExecLo
            | Opnd::VccLo
            | Opnd::Scc
            | Opnd::M0
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
    ) || matches!(op, Opnd::Temp(n) if n >= LANE_TEMP_BASE)
}

fn root_pointer(insns: &[Insn], flow: &Flow, effects: &[Effect], at: usize, base: u8, table: u8) -> bool {
    let mut pending = vec![(at, base)];
    let mut seen = BTreeSet::new();
    while let Some((at, reg)) = pending.pop() {
        if !seen.insert((at, reg)) {
            continue;
        }
        let (defs, fully_defined) = flow.reaching_writes(at, None, None, |i| effects[i].writes(reg));
        if !fully_defined && reg != table {
            return false;
        }
        for i in defs {
            let op = &insns[i];
            let [Opnd::Sgpr(src @ 0..=105)] = op.src[..] else {
                return false;
            };
            if op.mnemonic != "s_mov_b32" || op.dst != [Opnd::Sgpr(reg)] {
                return false;
            }
            pending.push((i, src));
        }
    }
    true
}

/// Recover all four descriptor dwords before treating the read as uniform.
/// The resolver may keep a descriptor at a merge with an unknown arm.
fn fixed_buffer(em: &Emitter<'_>, flow: &Flow, effects: &[Effect], at: usize, kind: u32) -> bool {
    let code = &em.insns;
    let [Opnd::Sgpr(base @ 0..=102)] = code[at].src[..] else {
        return false;
    };
    if em.bsel.contains_key(&at) {
        return false;
    }
    let mask = 0b1111 << base;
    let Some(defs) = flow.definitions(at, 0, None, |i| effects[i].scalar_writes & mask != 0) else {
        return false;
    };
    let mut identity = None;
    for i in defs {
        let op = &code[i];
        let Some(&(dest, id)) = em.dsel_loads.get(&i) else {
            return false;
        };
        let [Opnd::Sgpr(pointer @ 0..=104)] = op.src[..] else {
            return false;
        };
        let table = (id >> 24) as u8;
        if op.enc != Enc::Smem
            || op.op != 2
            || op.raw[1] >> 25 != 0x7d
            || dest != u16::from(base)
            || identity.is_some_and(|other| id != other)
            || !matches!(em.table_binding_space(table, id & 0xff_ffff, 32), Ok((Some(k), _, _)) if k == kind)
        {
            return false;
        }
        // The full-mask compute ABI reflects table pointers in one user SGPR.
        let reflected = tuxbox_dxbc::compute_table::user_data_records(&em.ex.fssm).is_some_and(|mut rows| {
            rows.any(|[class, _, width, _, location]| class == 3 && width == 1 && location & 0xff == u32::from(table))
        });
        if !reflected || !root_pointer(code, flow, effects, i, pointer, table) {
            return false;
        }
        identity = Some(id);
    }
    true
}

/// Whether no store or atomic in the program can reach UAV `slot`: every
/// memory write names another, known UAV.
fn unwritten_uav(em: &Emitter<'_>, slot: u32) -> bool {
    em.insns.iter().enumerate().all(|(i, op)| {
        let write = op.enc != Enc::Ds
            && !op.mnemonic.starts_with("scratch_")
            && (op.mnemonic.contains("store") || op.mnemonic.contains("atomic"));
        if !write {
            return true;
        }
        em.res.get(&i).is_some_and(|resources| {
            !resources.is_empty()
                && resources.iter().all(|r| match r {
                    Res::Buf(s, true) | Res::Raw(s, true) | Res::TBuf(s, true) | Res::Uav(s, _) => *s != slot,
                    Res::HeapLoad(_)
                    | Res::HeapBuffer(_)
                    | Res::HeapRaw(_)
                    | Res::HeapTexture(..)
                    | Res::Cb(_)
                    | Res::Tex(..)
                    | Res::Samp(_)
                    | Res::HeapSampler(_)
                    | Res::HeapSamplerLoad(_)
                    | Res::HeapSamplerDyn(_)
                    | Res::Buf(..)
                    | Res::Raw(..)
                    | Res::TBuf(..)
                    | Res::CbDyn(_)
                    | Res::CodeTbl => false,
                })
        })
    })
}

pub(super) fn scalar_step(em: &Emitter<'_>, flow: &Flow, effects: &[Effect], i: usize) -> bool {
    let op = &em.insns[i];
    let m = op.mnemonic.as_str();
    match op.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => {
            if m == ray_resolve::READ_LANE {
                return matches!(op.src[..], [Opnd::Vgpr(_), lane] if scalar_value(lane));
            }
            // The scalar emitter uses ordinary integer operations, the PC
            // constant, and mode state written by scalar instructions.
            !m.contains("movrel")
                && !m.contains("memtime")
                && !m.contains("realtime")
                && op.src.iter().all(|&src| scalar_value(src))
        }
        Enc::Smem => {
            // VCC can hold a scalar offset; in this mode even its comparison
            // masks are wave-uniform ballots (see the VALU arm below).
            let offset = op.raw[1] >> 25;
            if !matches!(offset, 0..=107 | 0x7d) {
                return false;
            }
            // A load through a buffer's own address (`descriptor_address`): the
            // address is in scalars, which this mode keeps wave-uniform.
            if em.pointer_loads.contains_key(&i) {
                return true;
            }
            match em.res.get(&i).map(Vec::as_slice) {
                Some([Res::Cb(_)]) => fixed_buffer(em, flow, effects, i, 2),
                Some([Res::Raw(_, false) | Res::Buf(_, false)]) => fixed_buffer(em, flow, effects, i, 0),
                // A UAV the program never writes holds the same words for every
                // lane during the dispatch.
                Some([Res::Raw(slot, true) | Res::Buf(slot, true)]) => {
                    unwritten_uav(em, *slot) && fixed_buffer(em, flow, effects, i, 1)
                }
                Some([Res::HeapLoad(0..=105) | Res::HeapBuffer(0..=105)]) => em.compute_heap,
                Some([Res::CodeTbl | Res::HeapSamplerLoad(_)]) => true,
                None => op.op <= 4, // Descriptor-only load resolved before emission.
                _ => false,
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => {
            // These scalar destinations are broadcasts, including comparison
            // and carry masks that the full-mask emitter produces with ballots.
            // A whole-wave total (`wave_sum64`) is the same in every lane.
            if op.op == super::super::OP_WAVE_SUM_U64 {
                return true;
            }
            if m == "v_readfirstlane_b32" {
                return first_lane(op).is_some();
            }
            // One lane, named by a scalar, of a vector register: the same value in
            // every host thread.
            if m == "v_readlane_b32" {
                return matches!(op.src[..], [Opnd::Vgpr(_), lane, ..] if scalar_value(lane));
            }
            // A validated physical lane write changes only its vector destination.
            if m == super::super::mixed_lane::WRITE_LANE {
                return matches!(op.dst.as_slice(), [Opnd::Vgpr(_)])
                    && matches!(op.src.as_slice(), [value, Opnd::ConstInt(_) | Opnd::Literal(_)] if scalar_value(*value));
            }
            if op.op == wave_sum::READ_LANE
                || m.starts_with("v_cmp_")
                || m.starts_with("v_cmpx_")
                || matches!(
                    m,
                    "v_add_co_u32"
                        | "v_sub_co_u32"
                        | "v_subrev_co_u32"
                        | "v_add_co_ci_u32"
                        | "v_sub_co_ci_u32"
                        | "v_subrev_co_ci_u32"
                        | "v_mad_u64_u32"
                        | "v_mad_i64_i32"
                )
            {
                return true;
            }
            effects[i].scalar_writes == 0
                && !op.dst.iter().any(|o| matches!(o, Opnd::VccLo | Opnd::ExecLo | Opnd::M0 | Opnd::Scc))
        }
        Enc::Sopp
        | Enc::Vinterp
        | Enc::Ds
        | Enc::Mubuf
        | Enc::Mtbuf
        | Enc::Mimg
        | Enc::Flat
        | Enc::Exp
        | Enc::Unknown => effects[i].scalar_writes == 0,
    }
}
