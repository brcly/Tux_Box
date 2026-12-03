use super::*;
fn op(name: &str, enc: Enc, dst: Vec<Opnd>, src: Vec<Opnd>, offset: usize) -> Insn {
    Insn { offset, dwords: 1, enc, op: 0, raw: vec![0], mnemonic: name.into(), dst, src, aux: Default::default() }
}
#[test]
fn election_ignores_independent_single_word_moves() {
    let mut ops = vec![
        op("v_mbcnt_lo_u32_b32", Enc::Vop3, vec![Opnd::Vgpr(2)], vec![Opnd::ConstInt(-1), Opnd::ConstInt(0)], 0),
        op("s_ff1_i32_b32", Enc::Sop1, vec![Opnd::Sgpr(7)], vec![Opnd::ExecLo], 4),
        op("s_mov_b32", Enc::Sop1, vec![Opnd::Sgpr(8)], vec![Opnd::Sgpr(6)], 8),
        op("v_cmp_eq_u32", Enc::Vop3, vec![Opnd::VccLo], vec![Opnd::Vgpr(2), Opnd::Sgpr(7)], 12),
    ];
    assert!(verify_lane_election(&mut ops, 1, true).is_ok());
    ops[2].mnemonic = "s_mov_b64".into(); // s[6:7] reads the elected lane.
    assert!(verify_lane_election(&mut ops, 1, true).is_err());
    ops[2].mnemonic = "s_mov_b32".into();
    ops[2].dst = vec![Opnd::Sgpr(7)];
    assert!(verify_lane_election(&mut ops, 1, true).is_err());
}

#[test]
fn later_saveexec_uses_the_redefined_vcc() {
    let mut ops = vec![
        op("v_mbcnt_lo_u32_b32", Enc::Vop3, vec![Opnd::Vgpr(2)], vec![Opnd::ConstInt(-1), Opnd::ConstInt(0)], 0),
        op("s_ff1_i32_b32", Enc::Sop1, vec![Opnd::Sgpr(7)], vec![Opnd::ExecLo], 4),
        op("v_cmp_eq_u32", Enc::Vopc, vec![Opnd::VccLo], vec![Opnd::Sgpr(7), Opnd::Vgpr(2)], 8),
        op("v_cmp_eq_u32", Enc::Vopc, vec![Opnd::VccLo], vec![Opnd::ConstInt(0), Opnd::Vgpr(4)], 12),
        op("s_and_saveexec_b32", Enc::Sop1, vec![Opnd::Sgpr(20)], vec![Opnd::VccLo], 16),
    ];
    assert!(verify_lane_election(&mut ops, 1, true).is_ok());
    ops.remove(3);
    assert!(verify_lane_election(&mut ops, 1, true).is_err());
}

#[test]
fn symmetric_equality_still_requires_full_lane_count() {
    let mut ops = vec![
        op("v_mbcnt_lo_u32_b32", Enc::Vop3, vec![Opnd::Vgpr(2)], vec![Opnd::ConstInt(-1), Opnd::ConstInt(0)], 0),
        op("s_ff1_i32_b32", Enc::Sop1, vec![Opnd::Sgpr(7)], vec![Opnd::ExecLo], 4),
        op("v_cmp_eq_u32", Enc::Vop3, vec![Opnd::VccLo], vec![Opnd::Vgpr(2), Opnd::Sgpr(7)], 8),
    ];
    assert!(verify_lane_election(&mut ops, 1, true).is_ok());
    ops[2].src.swap(0, 1);
    assert!(verify_lane_election(&mut ops, 1, true).is_ok());
    ops[2].mnemonic = "v_cmp_ne_u32".into();
    assert!(verify_lane_election(&mut ops, 1, true).is_err());
    ops[2].mnemonic = "v_cmp_eq_u32".into();
    ops[0].src[0] = Opnd::ConstInt(0);
    assert!(verify_lane_election(&mut ops, 1, true).is_err());
}

#[test]
fn scalar_load_beside_the_elected_lane_is_not_a_use() {
    // No offset register: SOFFSET names the null register.
    let load = |name: &str, dst: u8, base: u8, offset: u32| Insn {
        raw: vec![0, offset << 25],
        ..op(name, Enc::Smem, vec![Opnd::Sgpr(dst)], vec![Opnd::Sgpr(base)], 8)
    };
    let program = |load: Insn| {
        vec![
            op("v_mbcnt_lo_u32_b32", Enc::Vop3, vec![Opnd::Vgpr(2)], vec![Opnd::ConstInt(-1), Opnd::ConstInt(0)], 0),
            op("s_ff1_i32_b32", Enc::Sop1, vec![Opnd::Sgpr(7)], vec![Opnd::ExecLo], 4),
            load,
            op("v_cmpx_eq_i32", Enc::Vopc, vec![Opnd::VccLo], vec![Opnd::Sgpr(7), Opnd::Vgpr(2)], 12),
        ]
    };
    // The descriptor s[8:11] and the result s75 leave the elected lane in s7 alone.
    assert!(verify_lane_election(&mut program(load("s_buffer_load_dword", 75, 8, 0x7d)), 1, false).is_ok());
    assert!(verify_lane_election(&mut program(load("s_load_dwordx4", 8, 5, 0x7d)), 1, false).is_ok());
    // A descriptor s[4:7], a table pointer s[6:7], an offset in s7 and a result
    // word in s7 all touch it.
    assert!(verify_lane_election(&mut program(load("s_buffer_load_dword", 75, 4, 0x7d)), 1, false).is_err());
    assert!(verify_lane_election(&mut program(load("s_load_dwordx4", 8, 6, 0x7d)), 1, false).is_err());
    assert!(verify_lane_election(&mut program(load("s_buffer_load_dword", 75, 8, 7)), 1, false).is_err());
    assert!(verify_lane_election(&mut program(load("s_buffer_load_dword", 7, 8, 0x7d)), 1, false).is_err());
    assert!(verify_lane_election(&mut program(load("s_load_dwordx4", 4, 12, 0x7d)), 1, false).is_err());
}

#[test]
fn lane_spill_padding_is_not_a_use_of_the_elected_lane() {
    // `v_writelane_b32 v86, s2, 0` decodes its unused third source field as s0.
    let program = |value: Opnd, lane: Opnd| {
        vec![
            op("v_mbcnt_lo_u32_b32", Enc::Vop3, vec![Opnd::Vgpr(7)], vec![Opnd::ConstInt(-1), Opnd::ConstInt(0)], 0),
            op("s_ff1_i32_b32", Enc::Sop1, vec![Opnd::Sgpr(0)], vec![Opnd::ExecLo], 4),
            op("v_writelane_b32", Enc::Vop3, vec![Opnd::Vgpr(86)], vec![value, lane, Opnd::Sgpr(0)], 8),
            op("v_cmpx_eq_i32", Enc::Vopc, vec![Opnd::VccLo], vec![Opnd::Sgpr(0), Opnd::Vgpr(7)], 16),
        ]
    };
    assert!(verify_lane_election(&mut program(Opnd::Sgpr(2), Opnd::ConstInt(0)), 1, false).is_ok());
    // Spilling the elected lane, or writing the lane it names, does use it.
    assert!(verify_lane_election(&mut program(Opnd::Sgpr(0), Opnd::ConstInt(0)), 1, false).is_err());
    assert!(verify_lane_election(&mut program(Opnd::Sgpr(2), Opnd::Sgpr(0)), 1, false).is_err());
}

fn decoded(words: &[u32]) -> Vec<Insn> {
    crate::rdna2::disassemble(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
}

#[test]
fn one_word_neighbours_of_the_elected_lane_are_not_uses() {
    let program = |neighbour: u32| {
        decoded(&[
            0xd765_0001,
            0x0001_00c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0xd766_0001,
            0x0002_02c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
            0xbe84_147e, // s_ff1_i32_b64 s4, exec
            neighbour,
            0xd766_0002,
            0x0002_0403, // v_mbcnt_hi_u32_b32 v2, s3, v2
            0x7d24_0204, // v_cmpx_eq_i32 s4, v1
            0xbf81_0000, // s_endpgm
        ])
    };
    // `s_cselect_b32 s3` and the 32-bit mask s3 leave the elected lane in s4 alone.
    let mut ops = program(0x8503_8081);
    assert_eq!(ops[3].mnemonic, "s_cselect_b32");
    assert!(verify_lane_election(&mut ops, 2, false).is_ok());
    // `s_cselect_b64 s[3:4]` writes it.
    let mut ops = program(0x8583_8081);
    assert_eq!(ops[3].mnemonic, "s_cselect_b64");
    assert!(verify_lane_election(&mut ops, 2, false).is_err());
    // Carry-out s2 is the pair s[2:3]. The elected lane in s4 is not in it.
    // llvm-mc: v_add_co_u32 v5, s2, v1, v2 -> 0xd70f0205, 0x02020501.
    let mut ops = decoded(&[
        0xd765_0001,
        0x0001_00c1,
        0xd766_0001,
        0x0002_02c1,
        0xbe84_147e,
        0xd70f_0205,
        0x0202_0501,
        0x7d24_0204,
        0xbf81_0000,
    ]);
    assert_eq!(ops[3].mnemonic, "v_add_co_u32");
    assert!(verify_lane_election(&mut ops, 2, false).is_ok());
    // Carry-out s3 is the pair s[3:4], which includes the elected lane.
    // The SDST field is bits 14:8; LLVM rejects an odd `s[3:4]` operand.
    let mut ops = decoded(&[
        0xd765_0001,
        0x0001_00c1,
        0xd766_0001,
        0x0002_02c1,
        0xbe84_147e,
        0xd70f_0305,
        0x0202_0501,
        0x7d24_0204,
        0xbf81_0000,
    ]);
    assert_eq!(ops[3].mnemonic, "v_add_co_u32");
    assert!(verify_lane_election(&mut ops, 2, false).is_err());
}

#[test]
fn counted_compare_mask_is_found_past_the_election_cmpx() {
    let mut ops = decoded(&[
        0xd765_0001,
        0x0001_00c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xd766_0001,
        0x0002_02c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7d8a_0680, // v_cmp_ne_u32 vcc, 0, v3
        0xbe80_147e, // s_ff1_i32_b64 s0, exec
        0x7d24_0200, // v_cmpx_eq_i32 s0, v1 (writes EXEC only)
        0xbe84_106a, // s_bcnt1_i32_b64 s4, vcc
        0x7e00_0204, // v_mov_b32 v0, s4
        0xbf81_0000, // s_endpgm
    ]);
    assert_eq!(ops[4].mnemonic, "v_cmpx_eq_i32");
    assert!(verify_lane_election(&mut ops, 3, false).is_ok());
    assert_eq!(ops[5].mnemonic, COUNT_LANES);
    // Without a compare before the election, VCC holds no counted predicate.
    let mut ops = decoded(&[
        0xd765_0001,
        0x0001_00c1,
        0xd766_0001,
        0x0002_02c1,
        0xbe80_147e,
        0x7d24_0200,
        0xbe84_106a,
        0x7e00_0204,
        0xbf81_0000,
    ]);
    assert!(verify_lane_election(&mut ops, 2, false).is_err());
}

#[test]
fn a_two_source_vop3_between_the_election_and_its_compare_is_not_a_use() {
    // ProjectScarlett (51aa5543): `v_mul_legacy_f32 v6, lit, v10` in its VOP3
    // form decodes its unused third field as s0, the elected lane.
    let program = |between: &[u32]| {
        let mut words = vec![
            0xd765_0001,
            0x0001_00c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0xd766_0001,
            0x0002_02c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
            0xbe80_147e, // s_ff1_i32_b64 s0, exec
        ];
        words.extend(between);
        words.push(0x7d24_0200); // v_cmpx_eq_i32 vcc, s0, v1
        decoded(&words)
    };
    let mut mul = program(&[0xd507_8006, 0x0002_14ff, 0x3b80_8081]);
    assert_eq!(mul[3].mnemonic, "v_mul_legacy_f32");
    assert!(verify_lane_election(&mut mul, 2, false).is_ok());
    // v_cndmask_b32 reads its third field: here the elected lane as its mask.
    let mut select = program(&[0xd501_0006, 0x0002_0501]);
    assert_eq!(select[3].mnemonic, "v_cndmask_b32");
    assert!(verify_lane_election(&mut select, 2, false).is_err());
}
