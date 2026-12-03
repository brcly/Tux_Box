//! Whole-wave 64-bit sums. Encodings are from llvm-mc `-mcpu=gfx1030 -mattr=+wavefrontsize32`.
use super::*;

/// A 64-bit total of v[7:8] over the active lanes into s[2:3], then a use of it.
const SUM: &[u32] = &[
    0xbe8a3dc1, // s_or_saveexec_b32 s10, -1
    0x7e020280, // v_mov_b32_e32 v1, 0
    0x7e040280, // v_mov_b32_e32 v2, 0
    0xd5010001, 0x002a0f01, // v_cndmask_b32_e64 v1, v1, v7, s10
    0xd5010002, 0x002a1102, // v_cndmask_b32_e64 v2, v2, v8, s10
    0x7e0602e9, 0xde54c101, // v_mov_b32_dpp v3, v1 dpp8:[1,0,3,2,5,4,7,6]
    0x7e0802e9, 0xde54c102, // v_mov_b32_dpp v4, v2 dpp8:[1,0,3,2,5,4,7,6]
    0xd70f6a01, 0x02020303, // v_add_co_u32 v1, vcc_lo, v3, v1
    0x50040504, // v_add_co_ci_u32_e32 v2, vcc_lo, v4, v2, vcc_lo
    0x7e0602e9, 0x93601201, // v_mov_b32_dpp v3, v1 dpp8:[2,2,0,0,6,6,4,4]
    0x7e0802e9, 0x93601202, // v_mov_b32_dpp v4, v2 dpp8:[2,2,0,0,6,6,4,4]
    0xd70f6a01, 0x02020303, // v_add_co_u32 v1, vcc_lo, v3, v1
    0x50040504, // v_add_co_ci_u32_e32 v2, vcc_lo, v4, v2, vcc_lo
    0x7e0602e9, 0x00092401, // v_mov_b32_dpp v3, v1 dpp8:[4,4,4,4,0,0,0,0]
    0x7e0802e9, 0x00092402, // v_mov_b32_dpp v4, v2 dpp8:[4,4,4,4,0,0,0,0]
    0xd70f6a01, 0x02020303, // v_add_co_u32 v1, vcc_lo, v3, v1
    0x50040504, // v_add_co_ci_u32_e32 v2, vcc_lo, v4, v2, vcc_lo
    0x7e0602fa, 0xff014001, // v_mov_b32_dpp v3, v1 row_mirror row_mask:0xf bank_mask:0xf
    0x7e0802fa, 0xff014002, // v_mov_b32_dpp v4, v2 row_mirror row_mask:0xf bank_mask:0xf
    0xd70f6a01, 0x02020303, // v_add_co_u32 v1, vcc_lo, v3, v1
    0x50040504, // v_add_co_ci_u32_e32 v2, vcc_lo, v4, v2, vcc_lo
    0xd7780003, 0x02010101, // v_permlanex16_b32 v3, v1, 0, 0
    0xd7780004, 0x02010102, // v_permlanex16_b32 v4, v2, 0, 0
    0xd70f6a01, 0x02020303, // v_add_co_u32 v1, vcc_lo, v3, v1
    0x50040504, // v_add_co_ci_u32_e32 v2, vcc_lo, v4, v2, vcc_lo
    0xd7600002, 0x02010101, // v_readlane_b32 s2, v1, 0
    0xd7600003, 0x02010102, // v_readlane_b32 s3, v2, 0
    0xbefe030a, // s_mov_b32 exec_lo, s10
    0x7e120202, // v_mov_b32_e32 v9, s2
    0x7e140203, // v_mov_b32_e32 v10, s3
    0xbf810000, // s_endpgm
];

fn lowered(words: &[u32]) -> Vec<Insn> {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut insns = tuxbox_dxbc::rdna2::disassemble(&isa);
    with_wave_sums(|| lower_wave_sums_u64(&mut insns));
    insns
}

fn sum_of(insns: &[Insn]) -> Option<&Insn> {
    insns.iter().find(|i| i.op == OP_WAVE_SUM_U64)
}

#[test]
fn a_full_wave_64_bit_total_becomes_one_sum() {
    let insns = lowered(SUM);
    let sum = sum_of(&insns).expect("lowered");
    assert_eq!(sum.dst, [Opnd::Sgpr(2), Opnd::Sgpr(3)]);
    assert_eq!(sum.src, [Opnd::Vgpr(7), Opnd::Vgpr(8), Opnd::Sgpr(10)]);
    assert!(insns.iter().all(|i| !i.mnemonic.starts_with("v_readlane") && !i.mnemonic.starts_with("v_permlane")));
}

#[test]
fn a_step_that_counts_lanes_twice_is_not_a_sum() {
    // Repeat the first exchange: each lane would add its partner again.
    let mut words = SUM[..14].to_vec();
    words.extend_from_slice(&SUM[7..]);
    assert!(sum_of(&lowered(&words)).is_none());
}

#[test]
fn a_scratch_register_read_afterwards_keeps_the_region() {
    // v_mov_b32 v9, v3 reads an exchange temporary after the region.
    let mut words = SUM.to_vec();
    let end = words.len() - 1;
    words.insert(end, 0x7e120303);
    assert!(sum_of(&lowered(&words)).is_none());
}
