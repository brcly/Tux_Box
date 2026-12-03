//! Control-flow classification for the per-quad lowering.
//!
//! The classification is unit-tested here so a program shape that never reaches
//! translation can still be checked instruction by instruction.
use super::*;

/// One decoded instruction with the fields the classification reads.
fn ins(offset: usize, enc: Enc, op: u32, mnemonic: &str, dst: Vec<Opnd>, src: Vec<Opnd>) -> Insn {
    let dwords = if matches!(
        enc,
        Enc::Vop3 | Enc::Smem | Enc::Ds | Enc::Flat | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Exp
    ) {
        2
    } else {
        1
    };
    Insn { offset, dwords, enc, op, raw: vec![0; dwords], mnemonic: mnemonic.into(), dst, src, aux: Default::default() }
}

fn branch(offset: usize, op: u32, mnemonic: &str, target: i64) -> Insn {
    let mut ins = ins(offset, Enc::Sopp, op, mnemonic, Vec::new(), Vec::new());
    ins.aux.imm = (target - offset as i64 - 4) / 4;
    ins
}

fn scalar_compare(offset: usize) -> Insn {
    ins(offset, Enc::Sopc, 6, "s_cmp_eq_u32", vec![Opnd::Scc], vec![Opnd::Sgpr(0), Opnd::Sgpr(1)])
}

/// A scalar compare sets SCC to one bit for the wave, so a branch on it is uniform.
#[test]
fn scalar_compare_guard_is_quad_uniform() {
    let code = vec![scalar_compare(0), branch(4, 4, "s_cbranch_scc0", 12)];
    assert!(branch_is_quad_uniform(&code, 1));
    let code = vec![scalar_compare(0), branch(4, 5, "s_cbranch_scc1", 12)];
    assert!(branch_is_quad_uniform(&code, 1));
}

/// SCC is undefined at shader entry: a branch on it proves nothing until a
/// scalar instruction writes it.
#[test]
fn scalar_branch_without_a_definition_is_refused() {
    let code = vec![
        ins(0, Enc::Sop1, 4, "s_mov_b64", vec![Opnd::Sgpr(8)], vec![Opnd::ExecLo]),
        ins(4, Enc::Sop1, 10, "s_wqm_b64", vec![Opnd::ExecLo], vec![Opnd::ExecLo]),
        branch(8, 4, "s_cbranch_scc0", 20),
    ];
    assert!(!branch_is_quad_uniform(&code, 2));
}

/// An unconditional branch carries no condition and is not a proven guard.
#[test]
fn unconditional_branch_is_not_a_uniform_guard() {
    let code = vec![scalar_compare(0), branch(4, 2, "s_branch", 12)];
    assert!(!branch_is_quad_uniform(&code, 1));
}

/// EXEC is the wave's own active-lane mask, so an EXEC test is uniform.
#[test]
fn exec_guard_is_quad_uniform() {
    let code = vec![branch(0, 8, "s_cbranch_execz", 8)];
    assert!(branch_is_quad_uniform(&code, 0));
    let code = vec![branch(0, 9, "s_cbranch_execnz", 8)];
    assert!(branch_is_quad_uniform(&code, 0));
}

/// A compare of scalar reads and constants agrees in every lane, so VCC is too.
#[test]
fn vcc_from_uniform_sources_is_quad_uniform() {
    let code = vec![
        ins(0, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Sgpr(4), Opnd::ConstInt(0)]),
        branch(4, 6, "s_cbranch_vccz", 12),
    ];
    assert!(branch_is_quad_uniform(&code, 1));
}

/// A VCC compare of an entry VGPR reads four different pixels.
#[test]
fn vcc_from_lane_varying_vgpr_is_refused() {
    let code = vec![
        ins(0, Enc::Vop1, 1, "v_mov_b32", vec![Opnd::Vgpr(5)], vec![Opnd::Vgpr(0)]),
        ins(4, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Vgpr(5), Opnd::ConstInt(0)]),
        branch(8, 7, "s_cbranch_vccnz", 16),
    ];
    assert!(!branch_is_quad_uniform(&code, 2));
}

/// `v_mbcnt_*` counts the active lanes below the current one, a lane id.
#[test]
fn vcc_from_a_lane_count_is_refused() {
    let code = vec![
        ins(0, Enc::Vop3, 869, "v_mbcnt_lo_u32_b32", vec![Opnd::Vgpr(5)], vec![Opnd::ConstInt(-1), Opnd::Vgpr(0)]),
        ins(8, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Vgpr(5), Opnd::ConstInt(0)]),
        branch(12, 7, "s_cbranch_vccnz", 20),
    ];
    assert!(!branch_is_quad_uniform(&code, 2));
}

/// A first-lane election broadcasts one value to every lane, including through
/// lane-independent arithmetic.
#[test]
fn vcc_from_a_first_lane_broadcast_is_quad_uniform() {
    let code = vec![
        ins(0, Enc::Vop1, 2, "v_readfirstlane_b32", vec![Opnd::Sgpr(4)], vec![Opnd::Vgpr(0)]),
        ins(4, Enc::Vop1, 1, "v_mov_b32", vec![Opnd::Vgpr(5)], vec![Opnd::Sgpr(4)]),
        ins(8, Enc::Vop1, 1, "v_mov_b32", vec![Opnd::Vgpr(6)], vec![Opnd::ConstInt(1)]),
        ins(12, Enc::Vop2, 0, "v_add_nc_u32", vec![Opnd::Vgpr(7)], vec![Opnd::Vgpr(5), Opnd::Vgpr(6)]),
        ins(16, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Vgpr(7), Opnd::ConstInt(2)]),
        branch(20, 7, "s_cbranch_vccnz", 28),
    ];
    assert!(branch_is_quad_uniform(&code, 5));
}

/// A compare mask read as data carries the own lane's bit, not a wave-wide value.
#[test]
fn vcc_from_an_exec_read_is_refused() {
    let code = vec![
        ins(0, Enc::Vop1, 1, "v_mov_b32", vec![Opnd::Vgpr(5)], vec![Opnd::ExecLo]),
        ins(4, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Vgpr(5), Opnd::ConstInt(0)]),
        branch(8, 7, "s_cbranch_vccnz", 16),
    ];
    assert!(!branch_is_quad_uniform(&code, 2));
}

/// A VCC written after the branch cannot prove the branch's condition.
#[test]
fn vcc_defined_after_the_branch_is_refused() {
    let code = vec![
        branch(0, 7, "s_cbranch_vccnz", 8),
        ins(8, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Sgpr(4), Opnd::ConstInt(0)]),
    ];
    assert!(!branch_is_quad_uniform(&code, 0));
}

/// A scalar merge of a lane-varying compare mask stays lane-varying.
#[test]
fn merged_vcc_keeps_the_lane_varying_bit() {
    let code = vec![
        ins(0, Enc::Vopc, 194, "v_cmp_eq_u32", vec![Opnd::VccLo], vec![Opnd::Vgpr(0), Opnd::Vgpr(1)]),
        ins(4, Enc::Sop2, 15, "s_and_b64", vec![Opnd::VccLo], vec![Opnd::VccLo, Opnd::Sgpr(8)]),
        branch(8, 7, "s_cbranch_vccnz", 16),
    ];
    assert!(!branch_is_quad_uniform(&code, 2));
}
