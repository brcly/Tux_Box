use super::*;
use crate::{ShaderExtract, Stage, hlsl::translate};

mod fixture {
    include!("../../../examples/support/wave_guard_fixture.rs");
}

/// The translation of a wave32 program given as native words.
fn translated(words: &[u32]) -> Result<String, String> {
    let (mut shader, _, _): (ShaderExtract, _, _) = fixture::shader(32);
    assert!(matches!(shader.stage, Stage::Compute));
    shader.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    translate(&shader).map(|shader| shader.hlsl)
}

/// The OR-saveexec, DPP and lane-read sum of `v0` into s7, restoring EXEC from s0.
const REDUCTION: [u32; 17] = [
    0xbe803dc1, 0xd5010002, 0x00020080, 0x4a0404e9, 0xde54c102, 0x4a0404e9, 0x93601202, 0x4a0404e9, 0x00092402,
    0x4a0404fa, 0xff094002, 0xd7780003, 0x02010102, 0x4a040503, 0xd7600007, 0x00010102, 0xbefe0300,
];

/// `body` between a save and a restore of EXEC, then the reduction behind a
/// branch on VCC, which only a program that branches with the whole wave keeps.
fn behind_a_mask_branch(body: &[u32]) -> Vec<u32> {
    // s_mov_b32 s12, exec_lo ... s_mov_b32 exec_lo, s12; v_cmp_eq_u32 vcc_lo, v1, v1; s_cbranch_vccz end
    [&[0xbe8c037e], body, &[0xbefe030c, 0x7d840301, 0xbf860011], &REDUCTION[..], &[0xbf810000]].concat()
}

fn insn(mnemonic: &str, enc: Enc, op: u32, dst: Vec<Opnd>, src: Vec<Opnd>) -> Insn {
    Insn {
        offset: 0,
        dwords: 1,
        enc,
        op,
        raw: vec![0, 125 << 25],
        mnemonic: mnemonic.into(),
        dst,
        src,
        aux: Default::default(),
    }
}

fn program(mut ops: Vec<Insn>) -> Vec<Insn> {
    ops.push(insn("s_endpgm", Enc::Sopp, 1, vec![], vec![]));
    for (i, op) in ops.iter_mut().enumerate() {
        op.offset = i * 4;
    }
    ops
}

fn jump(op: u32, over: i64) -> Insn {
    let mut branch = insn("s_cbranch", Enc::Sopp, op, vec![], vec![]);
    branch.aux.imm = over;
    branch
}

fn compare() -> Insn {
    insn("v_cmp_gt_u32", Enc::Vopc, 0, vec![Opnd::VccLo], vec![Opnd::Vgpr(0), Opnd::Vgpr(1)])
}

fn scalar(mnemonic: &str, dst: u8, src: Vec<Opnd>) -> Insn {
    let enc = if src.len() == 1 { Enc::Sop1 } else { Enc::Sop2 };
    insn(mnemonic, enc, 0, vec![Opnd::Sgpr(dst)], src)
}

#[test]
fn mask_operations_vote_on_their_condition_code() {
    let ops = program(vec![
        compare(),
        scalar("s_and_b32", 4, vec![Opnd::VccLo, Opnd::ExecLo]),
        jump(4, 1),
        scalar("s_and_saveexec_b32", 5, vec![Opnd::VccLo]),
        insn("s_cmp_eq_u32", Enc::Sopc, 0, vec![Opnd::Scc], vec![Opnd::Sgpr(4), Opnd::ConstInt(0)]),
    ]);
    let votes = prove(&ops, 32).unwrap().votes;
    assert_eq!(votes[&1], Vote { mask: Opnd::Sgpr(4), none: false, count: false });
    assert_eq!(votes[&3], Vote { mask: Opnd::ExecLo, none: false, count: false });
    assert_eq!(votes[&4], Vote { mask: Opnd::Sgpr(4), none: true, count: false });
}

#[test]
fn a_counted_mask_is_a_number_for_the_whole_wave() {
    let ops = program(vec![
        compare(),
        scalar("s_bcnt1_i32_b32", 4, vec![Opnd::VccLo]),
        scalar("s_add_u32", 5, vec![Opnd::Sgpr(4), Opnd::ConstInt(1)]),
    ]);
    let votes = prove(&ops, 32).unwrap().votes;
    assert_eq!(votes[&1], Vote { mask: Opnd::VccLo, none: false, count: true });
    assert_eq!(votes.len(), 1);
}

#[test]
fn wrexec_leaves_a_mask_and_votes() {
    let ops = program(vec![
        scalar("s_mov_b32", 4, vec![Opnd::ExecLo]),
        scalar("s_andn2_wrexec_b32", 4, vec![Opnd::Sgpr(4)]),
        scalar("s_mov_b32", 5, vec![Opnd::Sgpr(4)]),
    ]);
    assert_eq!(prove(&ops, 32).unwrap().votes[&1], Vote { mask: Opnd::ExecLo, none: false, count: false });
    let number = program(vec![scalar("s_andn2_wrexec_b32", 4, vec![Opnd::Sgpr(8)])]);
    assert_eq!(prove(&number, 32), None);
}

#[test]
fn lane_reads_name_their_scalar_destination() {
    let read = insn(
        "v_readlane_b32",
        Enc::Vop3,
        0,
        vec![Opnd::Vgpr(2)],
        vec![Opnd::Vgpr(1), Opnd::ConstInt(0), Opnd::Sgpr(0)],
    );
    let save = scalar("s_and_saveexec_b32", 8, vec![Opnd::VccLo]);
    let mut ops = program(vec![save.clone(), read.clone()]);
    lower_lane_reads([32, 1, 1], &mut ops).unwrap();
    assert_eq!(ops[1].dst, [Opnd::Sgpr(2)]);
    assert_eq!(ops[1].src, [Opnd::Vgpr(1), Opnd::ConstInt(0)]);
    // Partial waves, 64-lane masks and shared swizzles are not covered.
    assert!(lower_lane_reads([48, 1, 1], &mut program(vec![save.clone(), read.clone()])).is_err());
    let wide = scalar("s_and_saveexec_b64", 8, vec![Opnd::VccLo]);
    assert!(lower_lane_reads([64, 1, 1], &mut program(vec![wide, read.clone()])).is_err());
    let swizzle = insn("ds_swizzle_b32", Enc::Ds, 0, vec![Opnd::Vgpr(3)], vec![Opnd::Vgpr(1)]);
    assert!(lower_lane_reads([32, 1, 1], &mut program(vec![save, swizzle, read])).is_err());
}

fn buffer_load(descriptor: Opnd, offset: Opnd) -> Insn {
    insn("buffer_load_dword", Enc::Mubuf, 0, vec![Opnd::Vgpr(1)], vec![Opnd::Vgpr(0), descriptor, offset])
}

#[test]
fn a_descriptor_bound_to_one_resource_may_hold_a_mask_on_a_path() {
    // s4 is EXEC on the path that does not jump: as a descriptor it is never read.
    let ops = |load| program(vec![jump(5, 1), scalar("s_mov_b32", 4, vec![Opnd::ExecLo]), load]);
    let bound = BTreeSet::from([2]);
    let fixed = ops(buffer_load(Opnd::Sgpr(4), Opnd::ConstInt(0)));
    assert_eq!(prove(&fixed, 32), None);
    assert!(prove_bound(&fixed, 32, &bound, false).is_some());
    // The offset register is read whatever the descriptor is.
    let offset = ops(buffer_load(Opnd::Sgpr(8), Opnd::Sgpr(4)));
    assert_eq!(prove_bound(&offset, 32, &bound, false), None);
}

/// s4 holds EXEC, then a number on every path that EXEC can take: the second
/// `execz` branch follows a test that EXEC holds a lane, and the narrowing by
/// `narrow` between them is by a copy of the launch EXEC when it is s80.
fn behind_a_dead_branch(narrow: u8) -> Vec<Insn> {
    program(vec![
        scalar("s_mov_b32", 80, vec![Opnd::ExecLo]),
        compare(),
        scalar("s_mov_b32", 4, vec![Opnd::ExecLo]),
        jump(8, 4),
        scalar("s_and_saveexec_b32", 40, vec![Opnd::Sgpr(narrow)]),
        jump(8, 1),
        scalar("s_mov_b32", 4, vec![Opnd::ConstInt(7)]),
        insn("v_mov_b32", Enc::Vop1, 0, vec![Opnd::Vgpr(2)], vec![Opnd::Sgpr(4)]),
    ])
}

#[test]
fn a_branch_on_no_lane_after_a_test_for_one_is_not_followed() {
    let none = BTreeSet::new();
    assert!(prove_bound(&behind_a_dead_branch(80), 32, &none, true).is_some());
    // Only with the whole wave launched, and only through a launch copy.
    assert_eq!(prove_bound(&behind_a_dead_branch(80), 32, &none, false), None);
    assert_eq!(prove_bound(&behind_a_dead_branch(81), 32, &none, true), None);
}

#[test]
fn a_launch_copy_is_taken_before_exec_changes_and_kept() {
    let copy = |n| scalar("s_mov_b32", n, vec![Opnd::ExecLo]);
    assert_eq!(launch_copies(&program(vec![copy(80), copy(81)])), BTreeSet::from([80, 81]));
    // Taken after EXEC narrowed, or copied again later, it may hold fewer lanes.
    let narrow = scalar("s_and_saveexec_b32", 9, vec![Opnd::VccLo]);
    assert!(launch_copies(&program(vec![compare(), narrow.clone(), copy(80)])).is_empty());
    assert!(launch_copies(&program(vec![copy(80), compare(), narrow, copy(80)])).is_empty());
    // A 64-bit write over its register.
    assert!(launch_copies(&program(vec![copy(80), scalar("s_mov_b64", 79, vec![Opnd::Sgpr(0)])])).is_empty());
}

#[test]
fn ordinary_scalar_work_needs_no_vote() {
    let ops = program(vec![
        scalar("s_add_u32", 4, vec![Opnd::Sgpr(0), Opnd::ConstInt(1)]),
        scalar("s_and_b32", 5, vec![Opnd::Sgpr(4), Opnd::ConstInt(-1)]),
        jump(5, 0),
    ]);
    assert_eq!(prove(&ops, 32).unwrap(), Proof::default());
}

#[test]
fn masks_used_as_numbers_are_refused() {
    let mask = || scalar("s_mov_b32", 4, vec![Opnd::ExecLo]);
    for misuse in [
        scalar("s_add_u32", 5, vec![Opnd::Sgpr(4), Opnd::ConstInt(1)]),
        // A 64-bit count of a 32-bit mask.
        scalar("s_bcnt1_i32_b64", 6, vec![Opnd::Sgpr(4)]),
        scalar("s_lshl_b32", 5, vec![Opnd::Sgpr(4), Opnd::ConstInt(1)]),
        scalar("s_and_b32", 5, vec![Opnd::Sgpr(4), Opnd::Sgpr(0)]),
        insn("v_mov_b32", Enc::Vop1, 0, vec![Opnd::Vgpr(2)], vec![Opnd::Sgpr(4)]),
        insn("s_cmp_gt_u32", Enc::Sopc, 0, vec![Opnd::Scc], vec![Opnd::Sgpr(4), Opnd::ConstInt(0)]),
    ] {
        let name = misuse.mnemonic.clone();
        assert_eq!(prove(&program(vec![mask(), misuse]), 32), None, "{name}");
    }
}

#[test]
fn numbers_used_as_masks_are_refused() {
    // A literal written to EXEC selects lanes by position.
    let write = scalar("s_mov_b32", 126, vec![Opnd::Literal(0xffff)]);
    let mut write = write;
    write.dst = vec![Opnd::ExecLo];
    assert_eq!(prove(&program(vec![write, jump(8, 0)]), 32), None);
    // A register that is a mask on only one path cannot be read after them.
    let after = |read: Vec<Insn>| {
        prove(&program([vec![jump(5, 1), scalar("s_mov_b32", 4, vec![Opnd::ExecLo])], read].concat()), 32)
    };
    assert_eq!(after(vec![scalar("s_and_b32", 5, vec![Opnd::Sgpr(4), Opnd::ExecLo])]), None);
    assert_eq!(after(vec![scalar("s_add_u32", 5, vec![Opnd::Sgpr(4), Opnd::ConstInt(1)])]), None);
    // A copy is no more than its source, and is refused where it is read in turn.
    let copy = || scalar("s_mov_b32", 5, vec![Opnd::Sgpr(4)]);
    assert!(after(vec![copy()]).is_some());
    assert_eq!(after(vec![copy(), scalar("s_and_b32", 6, vec![Opnd::Sgpr(5), Opnd::ExecLo])]), None);
}

#[test]
fn masks_survive_loops_and_saved_exec() {
    let mut restore = scalar("s_mov_b32", 0, vec![Opnd::Sgpr(10)]);
    restore.dst = vec![Opnd::ExecLo];
    let ops = program(vec![
        scalar("s_and_saveexec_b32", 10, vec![Opnd::ExecLo]),
        compare(),
        scalar("s_and_saveexec_b32", 11, vec![Opnd::VccLo]),
        jump(9, -3),
        restore,
    ]);
    assert_eq!(prove(&ops, 32).unwrap().votes.len(), 2);
}

#[test]
fn unused_source_fields_are_not_reads() {
    // The long encoding's third field of a two-operand instruction names s0.
    let spare = |mnemonic: &str, enc, dst: Vec<Opnd>| {
        insn(mnemonic, enc, 0, dst, vec![Opnd::Vgpr(1), Opnd::Vgpr(2), Opnd::Sgpr(0)])
    };
    let mask = || scalar("s_mov_b32", 0, vec![Opnd::ExecLo]);
    for op in [
        spare("v_cmp_eq_u32", Enc::Vop3, vec![Opnd::Sgpr(4)]),
        spare("v_fmac_f32", Enc::Vop3, vec![Opnd::Vgpr(3)]),
        spare("image_load", Enc::Mimg, vec![Opnd::Vgpr(3)]),
    ] {
        let name = op.mnemonic.clone();
        assert!(prove(&program(vec![mask(), op]), 32).is_some(), "{name}");
    }
    // The decoder gives s_getpc_b64 its empty source field, s0. The PC is one
    // number for the whole wave, so code can offset it to load its own constants.
    let pc = insn("s_getpc_b64", Enc::Sop1, 0x1f, vec![Opnd::Sgpr(2)], vec![Opnd::Sgpr(0)]);
    let offset = scalar("s_add_u32", 2, vec![Opnd::Sgpr(2), Opnd::Literal(0x19e0)]);
    assert!(prove(&program(vec![mask(), pc, offset]), 32).is_some());
    for op in
        [spare("v_fma_f32", Enc::Vop3, vec![Opnd::Vgpr(3)]), spare("image_sample", Enc::Mimg, vec![Opnd::Vgpr(3)])]
    {
        let name = op.mnemonic.clone();
        assert_eq!(prove(&program(vec![mask(), op]), 32), None, "{name}");
    }
}

#[test]
fn branch_conditions_cover_both_masks_and_polarities() {
    assert_eq!(branch_condition(8).unwrap(), "!WaveActiveAnyTrue((exec_lo & 1u) != 0u)");
    assert_eq!(branch_condition(7).unwrap(), "WaveActiveAnyTrue((vcc_lo & 1u) != 0u)");
    assert_eq!(branch_condition(4), None);
}

#[test]
fn counts_of_a_mask_read_the_whole_wave() {
    let mask = || scalar("s_mov_b32", 4, vec![Opnd::ExecLo]);
    let below = |name: &str, source| {
        insn(name, Enc::Vop3, 0, vec![Opnd::Vgpr(2)], vec![source, Opnd::ConstInt(0), Opnd::Sgpr(0)])
    };
    for (count, width) in [
        (scalar("s_ff1_i32_b32", 5, vec![Opnd::Sgpr(4)]), 32),
        // A count into its own mask reads the mask before it replaces it.
        (scalar("s_bcnt1_i32_b32", 4, vec![Opnd::Sgpr(4)]), 32),
        (scalar("s_bcnt1_i32_b64", 5, vec![Opnd::Sgpr(4)]), 64),
        (scalar("s_ff1_i32_b64", 5, vec![Opnd::Sgpr(4)]), 64),
        // EXEC names its own half in a wave of either width.
        (scalar("s_bcnt1_i32_b32", 5, vec![Opnd::ExecLo]), 64),
        (scalar("s_bcnt1_i32_b64", 5, vec![Opnd::ExecLo]), 32),
        (below("v_mbcnt_lo_u32_b32", Opnd::Sgpr(4)), 32),
    ] {
        let name = count.mnemonic.clone();
        let wide = width == 64 && name.ends_with("_b64");
        let save = scalar(if wide { "s_mov_b64" } else { "s_mov_b32" }, 4, vec![Opnd::ExecLo]);
        // The count is a number every lane agrees on, which a mask is not.
        let ops = program(vec![save, count, scalar("s_add_u32", 6, vec![Opnd::Sgpr(5), Opnd::ConstInt(1)])]);
        let proof = prove(&ops, width).unwrap_or_else(|| panic!("{name} in {width} lanes"));
        assert_eq!(proof.ballots, BTreeSet::from([1]), "{name}");
        assert!(proof.votes.is_empty(), "{name}");
    }
    // The emitter takes the ballot of EXEC below a lane itself.
    for name in ["v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"] {
        let proof = prove(&program(vec![below(name, Opnd::ExecLo)]), 64).unwrap();
        assert!(proof.ballots.is_empty(), "{name}");
    }
    // A register holds one half of a wide mask, and which half is not known.
    for (count, width) in [
        (scalar("s_bcnt1_i32_b32", 5, vec![Opnd::Sgpr(4)]), 64),
        (scalar("s_ff1_i32_b64", 5, vec![Opnd::Sgpr(4)]), 32),
        (below("v_mbcnt_lo_u32_b32", Opnd::Sgpr(4)), 64),
        (below("v_mbcnt_hi_u32_b32", Opnd::Sgpr(4)), 32),
    ] {
        let name = count.mnemonic.clone();
        assert_eq!(prove(&program(vec![mask(), count]), width), None, "{name} in {width} lanes");
    }
    // A number is counted as it is.
    let ops = program(vec![scalar("s_bcnt1_i32_b32", 5, vec![Opnd::Sgpr(0)])]);
    assert_eq!(prove(&ops, 32).unwrap(), Proof::default());
}

#[test]
fn retiring_lanes_through_exec_votes_like_saving_it() {
    let retire = |source| scalar("s_andn2_wrexec_b32", 5, vec![source]);
    let ops = program(vec![
        scalar("s_mov_b32", 4, vec![Opnd::ExecLo]),
        compare(),
        scalar("s_and_saveexec_b32", 6, vec![Opnd::VccLo]),
        retire(Opnd::Sgpr(4)),
        jump(4, 0),
        // The destination is the new EXEC, a mask.
        scalar("s_and_b32", 7, vec![Opnd::Sgpr(5), Opnd::ExecLo]),
    ]);
    let proof = prove(&ops, 32).unwrap();
    assert_eq!(proof.votes[&3], Vote { mask: Opnd::ExecLo, none: false, count: false });
    assert_eq!(proof.votes[&5], Vote { mask: Opnd::Sgpr(7), none: false, count: false });
    // A number selects lanes by position.
    let ops = program(vec![scalar("s_add_u32", 4, vec![Opnd::Sgpr(0), Opnd::ConstInt(1)]), retire(Opnd::Sgpr(4))]);
    assert_eq!(prove(&ops, 32), None);
}

#[test]
fn a_stale_restore_refuses_only_what_runs_under_it() {
    let restore = |from| {
        let mut op = scalar("s_mov_b32", 0, vec![Opnd::Sgpr(from)]);
        op.dst = vec![Opnd::ExecLo];
        op
    };
    // s4 is a mask on one path and a number on the other.
    let stale = |after: Vec<Insn>| {
        let mut ops = vec![
            scalar("s_mov_b32", 10, vec![Opnd::ExecLo]),
            scalar("s_mov_b32", 4, vec![Opnd::ExecLo]),
            jump(5, 1),
            scalar("s_add_u32", 4, vec![Opnd::Sgpr(0), Opnd::ConstInt(1)]),
            restore(4),
        ];
        ops.extend(after);
        ops.push(restore(10));
        ops.push(insn("v_mov_b32", Enc::Vop1, 0, vec![Opnd::Vgpr(2)], vec![Opnd::Vgpr(1)]));
        prove(&program(ops), 32)
    };
    assert!(stale(vec![]).is_some());
    assert!(stale(vec![scalar("s_add_u32", 5, vec![Opnd::Sgpr(0), Opnd::ConstInt(1)])]).is_some());
    for under in [
        insn("v_mov_b32", Enc::Vop1, 0, vec![Opnd::Vgpr(2)], vec![Opnd::Vgpr(1)]),
        insn(
            "buffer_store_dword",
            Enc::Mubuf,
            0,
            vec![Opnd::Vgpr(2)],
            vec![Opnd::Vgpr(1), Opnd::Sgpr(20), Opnd::ConstInt(0)],
        ),
        jump(8, 0),
        scalar("s_mov_b32", 5, vec![Opnd::ExecLo]),
        scalar("s_and_saveexec_b32", 5, vec![Opnd::VccLo]),
        scalar("s_bcnt1_i32_b32", 5, vec![Opnd::ExecLo]),
    ] {
        let name = under.mnemonic.clone();
        // The copy made under it is itself refused where it is read.
        let reads = name == "s_mov_b32";
        let after = if reads {
            vec![under, scalar("s_add_u32", 6, vec![Opnd::Sgpr(5), Opnd::ConstInt(1)])]
        } else {
            vec![under]
        };
        assert_eq!(stale(after), None, "{name}");
    }
}

#[test]
fn a_buffer_offset_is_one_register() {
    let load = |offset| {
        insn("buffer_load_dword", Enc::Mubuf, 0, vec![Opnd::Vgpr(2)], vec![Opnd::Vgpr(1), Opnd::Sgpr(20), offset])
    };
    // s9 is a mask, beside the offset in s8 and after the descriptor in s[20:23].
    let mask = |register| scalar("s_mov_b32", register, vec![Opnd::ExecLo]);
    assert!(prove(&program(vec![mask(9), load(Opnd::Sgpr(8))]), 32).is_some());
    assert!(prove(&program(vec![mask(24), load(Opnd::Sgpr(8))]), 32).is_some());
    assert_eq!(prove(&program(vec![mask(8), load(Opnd::Sgpr(8))]), 32), None);
    assert_eq!(prove(&program(vec![mask(23), load(Opnd::Sgpr(8))]), 32), None);
}

#[test]
fn lanes_read_through_the_group_are_numbers() {
    for name in ["tb_indexed_readlane", crate::hlsl::GROUP_READ] {
        let read = |lane| insn(name, Enc::Sop1, 0, vec![Opnd::Sgpr(5)], vec![Opnd::Vgpr(1), lane]);
        let ops = program(vec![
            scalar("s_mov_b32", 5, vec![Opnd::ExecLo]),
            read(Opnd::Sgpr(0)),
            scalar("s_add_u32", 6, vec![Opnd::Sgpr(5), Opnd::ConstInt(1)]),
        ]);
        assert_eq!(prove(&ops, 32).unwrap(), Proof::default(), "{name}");
        // Each lane would read the one its own bit names.
        let ops = program(vec![scalar("s_mov_b32", 4, vec![Opnd::ExecLo]), read(Opnd::Sgpr(4))]);
        assert_eq!(prove(&ops, 32), None, "{name}");
    }
}

#[test]
fn a_mask_filled_behind_a_branch_is_counted_across_the_wave() {
    // s_mov_b32 s11, 0; v_cmp_lt_u32 vcc_lo, 1000, v0; s_cbranch_vccz +1; s_and_b32 s11, vcc_lo, exec_lo;
    // s_bcnt1_i32_b32 s20, s11; s_ff1_i32_b32 s21, s11; v_mbcnt_lo_u32_b32 v10, s11, 0
    let hlsl = translated(&behind_a_mask_branch(&[
        0xbe8b0380, 0x7d8200ff, 0x000003e8, 0xbf860001, 0x870b7e6a, 0xbe940f0b, 0xbe95130b, 0xd765000a, 0x0001000b,
    ]))
    .unwrap();
    let ballot = "WaveActiveBallot((s11 & 1u) != 0u).x";
    assert!(hlsl.contains("s20 = WaveActiveCountBits((s11 & 1u) != 0u);"), "{hlsl}");
    assert!(hlsl.contains(&format!("s21 = firstbitlow({ballot});")), "{hlsl}");
    assert!(hlsl.contains(&format!("countbits({ballot} & ")), "{hlsl}");
    // Structured, with the branch the whole wave's.
    assert!(hlsl.contains("if (WaveActiveAnyTrue((vcc_lo & 1u) != 0u)) {"), "{hlsl}");
    assert!(!hlsl.contains("tb_skip"), "{hlsl}");
}

#[test]
fn lanes_retired_through_exec_vote_on_the_rest() {
    // v_cmp_lt_u32 vcc_lo, 1000, v0; s_and_saveexec_b32 s10, vcc_lo; v_mov_b32 v10, 5; s_andn2_wrexec_b32 s11, s10;
    // s_cbranch_scc0 +2; s_mov_b32 s20, 9; v_mov_b32 v10, 6; s_bcnt1_i32_b32 s21, s11; s_mov_b32 exec_lo, s10
    let hlsl = translated(&behind_a_mask_branch(&[
        0x7d8200ff, 0x000003e8, 0xbe8a3c6a, 0x7e140285, 0xbe8b470a, 0xbf840002, 0xbe940389, 0x7e140286, 0xbe950f0b,
        0xbefe030a,
    ]))
    .unwrap();
    let retire = hlsl.find("s_andn2_wrexec_b32").unwrap();
    // The structured branch on the vote of the lanes left.
    let branch = hlsl.find("if (scc != 0u) {").unwrap();
    assert!(hlsl[retire..branch].contains("= s10 & ~exec_lo;"), "{hlsl}");
    assert!(
        hlsl[retire..branch].trim_end().ends_with("scc = uint(WaveActiveAnyTrue((exec_lo & 1u) != 0u));"),
        "{hlsl}"
    );
    assert!(hlsl.contains("s21 = WaveActiveCountBits((s11 & 1u) != 0u);"), "{hlsl}");
}

#[test]
fn a_restore_nothing_runs_under_does_not_refuse_the_program() {
    // s_mov_b32 s10, exec_lo; v_cmp_lt_u32 vcc_lo, 1000, v0; s_cbranch_vccz +1; s_mov_b32 s10, 5;
    // s_mov_b32 exec_lo, s10; s_mov_b32 exec_lo, s12; s_mov_b32 s20, 4; v_mov_b32 v10, s20
    let body =
        [0xbe8a037e, 0x7d8200ff, 0x000003e8, 0xbf860001, 0xbe8a0385, 0xbefe030a, 0xbefe030c, 0xbe940384, 0x7e140214];
    let hlsl = translated(&behind_a_mask_branch(&body)).unwrap();
    assert!(hlsl.contains("if (WaveActiveAnyTrue((vcc_lo & 1u) != 0u)) {"), "{hlsl}");
    // With a vector write under the stale EXEC lockstep can't prove the program, and the
    // whole wave still takes the branch.
    let mut under = body.to_vec();
    under.insert(6, 0x7e140285); // v_mov_b32 v10, 5
    let hlsl = translated(&behind_a_mask_branch(&under)).unwrap();
    assert!(!hlsl.contains("scc = uint(WaveActiveAnyTrue"), "{hlsl}");
    assert!(hlsl.contains("WaveActiveAnyTrue((vcc_lo & 1u) != 0u)"), "{hlsl}");
    assert!(!hlsl.contains("(vcc_lo & 1u) == 0u"), "{hlsl}");
}

#[test]
fn the_lane_a_mask_elects_is_read_from_the_wave() {
    // s_and_b32 s11, s12, exec_lo; s_ff1_i32_b32 s11, s11; v_readlane_b32 s21, v0, s11; s_mov_b32 s20, s11
    let hlsl =
        translated(&behind_a_mask_branch(&[0x870b7e0c, 0xbe8b130b, 0xd7600015, 0x00001700, 0xbe94030b])).unwrap();
    assert!(hlsl.contains("= WaveReadLaneAt(v0, s11 & 31u);"), "{hlsl}");
    assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync"), "{hlsl}");
    assert!(hlsl.contains("!WaveActiveAnyTrue((vcc_lo & 1u) != 0u)"), "{hlsl}");
}

#[test]
fn a_guarded_reduction_behind_interleaved_loops_is_structured_and_branches_with_the_wave() {
    // Two loops that share their bodies, a restore of EXEC and an EXECZ guard before the reduction.
    let loops = [
        0xbe8c037e, 0x7d8200ff, 0x000003e8, 0x80148114, 0xbf860001, 0x80158115, 0xbe8a3c6a, 0xbf880001, 0x4a141481,
        0xbefe030a, 0x80168116, 0xbf0a8314, 0xbf85fff6, 0xbf0a8616, 0xbf85fff5, 0xbefe030c,
    ];
    let words = [&loops[..], &[0xbf880011], &REDUCTION[..], &[0xbf810000]].concat();
    let hlsl = translated(&words).unwrap();
    // Structured loops, not the block dispatcher, with every mask branch the wave's.
    assert!(!hlsl.contains("tb_pc"), "{hlsl}");
    assert!(hlsl.contains("WaveActiveAnyTrue((exec_lo & 1u) != 0u)"), "{hlsl}");
    assert!(hlsl.contains("WaveActiveAnyTrue((vcc_lo & 1u) != 0u)"), "{hlsl}");
    assert!(!hlsl.contains("(vcc_lo & 1u) == 0u") && !hlsl.contains("(exec_lo & 1u) == 0u"), "{hlsl}");
    // Without the loops every branch on a mask is still the whole wave's.
    let straight = [
        &[0xbe8c037eu32, 0x7d8200ff, 0x000003e8, 0xbf860001, 0x80158115, 0xbf880011][..],
        &REDUCTION[..],
        &[0xbf810000],
    ]
    .concat();
    let hlsl = translated(&straight).unwrap();
    assert!(hlsl.contains("!WaveActiveAnyTrue((vcc_lo & 1u) != 0u)"), "{hlsl}");
    assert!(!hlsl.contains("(vcc_lo & 1u) == 0u"), "{hlsl}");
    assert!(hlsl.contains("!WaveActiveAnyTrue((exec_lo & 1u) != 0u)"), "{hlsl}");
}

#[test]
fn a_prefix_sum_over_the_wave_keeps_its_lanes_together() {
    let prefix = || insn(crate::hlsl::wave_alloc::PREFIX, Enc::Sop1, 0, vec![Opnd::Vgpr(2)], vec![Opnd::Vgpr(1)]);
    assert_eq!(prove(&program(vec![compare(), jump(7, 1), prefix()]), 64).unwrap(), Proof::default());
    // It is written under EXEC, which a number in EXEC cannot say.
    let mut number = scalar("s_mov_b32", 0, vec![Opnd::Literal(0xffff)]);
    number.dst = vec![Opnd::ExecLo];
    assert_eq!(prove(&program(vec![number, prefix()]), 64), None);
}

/// A backward permute inside a block that only lanes whose neighbour is active enter:
/// v_lshlrev_b32 v11, 2, v0; v_cmp_lt_u32 vcc_lo, 1000, v0; s_and_saveexec_b32 s10, vcc_lo;
/// s_and_b32 s11, vcc_lo, exec_lo; v_lshlrev_b32 v12, v1, 1; v_and_b32 v12, s11, v12;
/// v_cmpx_ne_u32 0, v12; s_cbranch_execz 2; ds_bpermute_b32 v10, v11, v0; s_mov_b32 exec_lo, s10.
const PERMUTE: [u32; 14] = [
    0x34160082, 0x7d8200ff, 0x000003e8, 0xbe8a3c6a, 0x870b7e6a, 0xd51a000c, 0x00010301, 0x3618180b, 0x7daa1880,
    0xbf880002, 0xdacc0000, 0x0a00000b, 0xbefe030a, 0xbf810000,
];

#[test]
fn a_permute_behind_a_branch_keeps_the_wave_together() {
    let hlsl = translated(&PERMUTE).unwrap();
    assert!(hlsl.contains("[WaveSize(32)]"), "{hlsl}");
    // The whole wave takes the branch or none of it, so every source lane runs the permute.
    assert!(hlsl.contains("if (WaveActiveAnyTrue((exec_lo & 1u) != 0u)) {"), "{hlsl}");
    assert!(!hlsl.contains("(exec_lo & 1u) == 0u"), "{hlsl}");
    assert!(hlsl.contains("= WaveReadLaneAt(((exec_lo & 1u) != 0u) ? v0 : 0u, ((v11 + 0u) >> 2) & 31u);"), "{hlsl}");
    // The mask each lane tests a bit of is the whole wave's.
    assert!(hlsl.contains("= WaveActiveBallot((s11 & 1u) != 0u).x;"), "{hlsl}");
    // The same test of a bit stays refused in a 64-lane wave, where a register holds half a mask.
    let save = || scalar("s_mov_b64", 4, vec![Opnd::ExecLo]);
    let test = || insn("v_and_b32", Enc::Vop2, 27, vec![Opnd::Vgpr(2)], vec![Opnd::Sgpr(4), Opnd::Vgpr(3)]);
    assert_eq!(prove(&program(vec![save(), test()]), 64), None);
    let narrow = program(vec![scalar("s_mov_b32", 4, vec![Opnd::ExecLo]), test()]);
    assert_eq!(prove(&narrow, 32).unwrap().ballots, BTreeSet::from([1]));
    // So does a program that names its masks by pairs.
    let mut wide = PERMUTE;
    wide[3] = 0xbe8a246a; // s_and_saveexec_b64 s[10:11], vcc
    assert_eq!(translated(&wide).unwrap_err(), PERMUTE_BEHIND_BRANCH);
    // A permute that sends to a lane tests each sender where the others don't follow.
    let mut send = PERMUTE;
    send[10] = 0xdac80000; // ds_permute_b32 v10, v11, v0
    assert_eq!(translated(&send).unwrap_err(), PERMUTE_BEHIND_BRANCH);
}

#[cfg(feature = "direct-dxil")]
#[test]
fn standalone_backward_permute_keeps_wave32_branches_and_rejects_scatter() {
    let direct = |words: &[u32], dims: [u32; 3], wave32_host| {
        let (mut shader, _, _) = fixture::shader(32);
        shader.psv_threads = Some(dims);
        shader.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        shader.isa_data = shader.isa.clone();
        crate::hlsl::translate_compute_dxil(&shader, wave32_host)
    };
    for dims in [[4, 8, 1], [160, 1, 1]] {
        let bytes = direct(&PERMUTE, dims, false).expect("convergent wave32 gather").bytes;
        assert_eq!(bytes, direct(&PERMUTE, dims, true).unwrap().bytes);
    }
    let mut scatter = PERMUTE;
    scatter[10] = 0xdac80000;
    assert_eq!(direct(&scatter, [32, 1, 1], false).err().as_deref(), Some(PERMUTE_BEHIND_BRANCH));
    let mut wide = PERMUTE;
    wide[3] = 0xbe8a246a;
    assert!(direct(&wide, [64, 1, 1], false).is_err());
    assert!(direct(&PERMUTE, [48, 1, 1], false).is_err());
    let barrier = [&[0xbf8a0000], PERMUTE.as_slice()].concat();
    assert_eq!(
        direct(&barrier, [160, 1, 1], false).err().as_deref(),
        Some("direct: multiwave lane numbering needs independent waves")
    );
}

#[test]
fn a_permute_behind_interleaved_loops_is_structured_and_reads_its_lane_from_the_wave() {
    // Two loops that share their bodies (see above), a lane read by number, and the permute.
    let loops = [
        0xbe8c037e, 0x7d8200ff, 0x000003e8, 0x80148114, 0xbf860001, 0x80158115, 0xbe8a3c6a, 0xbf880001, 0x4a141481,
        0xbefe030a, 0x80168116, 0xbf0a8314, 0xbf85fff6, 0xbf0a8616, 0xbf85fff5, 0xbefe030c,
    ];
    // v_readlane_b32 s21, v0, s22
    let hlsl = translated(&[&loops[..], &[0xd7600015, 0x00002d00], &PERMUTE[..]].concat()).unwrap();
    assert!(!hlsl.contains("tb_pc") && hlsl.contains("s21 = WaveReadLaneAt(v0, (s22 & 31u));"), "{hlsl}");
}

#[test]
fn lane_moves_in_a_wave_kept_together_follow_their_controls() {
    let with = |control: u32, word: u32| translated(&[&PERMUTE[..13], &[word, control, 0xbf810000]].concat());
    let (mov, add) = (0x7e2c02fa, 0x062c04fa); // v_mov_b32 v22, v10 and v_add_f32 v22, v10, v2
    // Fetch inactive: the source lane's register whatever its EXEC bit.
    let hlsl = with(0xff04_b10a, mov).unwrap();
    assert!(hlsl.contains("src = (t") && hlsl.contains("& ~3u) | ((0xb1u >> (2u * (t"), "{hlsl}");
    assert!(!hlsl.contains("value = 0u;"), "{hlsl}");
    // Bound control: an inactive source reads zero.
    assert!(with(0xff08_b10a, mov).unwrap().contains("value = 0u;"));
    // An arithmetic instruction takes the moved value as its first source.
    let hlsl = with(0xff04_b10a, add).unwrap();
    assert!(hlsl.contains("{ uint tb_s60001 = t") && hlsl.contains("asfloat(tb_s60001)"), "{hlsl}");
    // Neither modifier keeps the destination, a masked row keeps part of it and a
    // negated source changes the value: none is verified.
    for (control, word) in [(0xff00_b10a, mov), (0xfe04_b10a, mov), (0xff14_b10a, add)] {
        assert!(with(control, word).is_err(), "{control:08x}");
    }
}

/// A walk over the lanes of one 32-lane wave: pass n reads lane n by number and,
/// where its value is odd, reads lane n + 1 and writes their sum back to lane
/// n + 1 alone. The branch inside the loop keeps the program from being read
/// one invocation at a time. Assembled from `tools/check_lockstep_gpu.py`'s `SWEEP`.
const LANE_SWEEP: [u32; 23] = [
    0xbe8c037e, 0xd765000d, 0x000100c1, 0x7e140300, 0xbe940380, 0x7d841b0d, 0xbe8a3c6a, 0xd7600016, 0x0000290a,
    0x80158114, 0x87188116, 0xbf840006, 0xd7600017, 0x00002b0a, 0x80161716, 0x7da41a15, 0x7e140216, 0xbefe030a,
    0x80148114, 0xbf0a9f14, 0xbf85fff2, 0xbefe030c, 0xbf810000,
];

fn sweep_program(group: [u32; 3]) -> crate::ShaderExtract {
    let mut ex = fixture::shader(32).0;
    ex.isa = LANE_SWEEP.iter().flat_map(|word| word.to_le_bytes()).collect();
    ex.isa_data = ex.isa.clone();
    ex.isa_preamble = [0, group[0], group[1], group[2]];
    ex
}

#[test]
fn a_walk_over_the_lanes_keeps_the_wave_together_and_numbers_lanes_by_the_host() {
    let translated = crate::hlsl::translate(&sweep_program([32, 1, 1])).expect("the walk translates");
    assert_eq!(translated.required_wave_size, Some(32));
    let hlsl = &translated.hlsl;
    // The lane a read names is a host lane, so the thread number is the host's too.
    assert!(hlsl.contains("    v0 = WaveGetLaneIndex(); v1 = gtid.y; v2 = gtid.z;\n"), "{hlsl}");
    assert!(!hlsl.contains("gtid.x"), "{hlsl}");
    assert!(hlsl.contains("s22 = WaveReadLaneAt(v10, (s20 & 31u));"), "{hlsl}");
    assert!(hlsl.contains("s23 = WaveReadLaneAt(v10, (s21 & 31u));"), "{hlsl}");
    assert!(!hlsl.contains("tb_lane"), "{hlsl}");
    // The next program is numbered by thread again.
    assert!(!lane_sweep() && !for_lane_reads());
}

#[test]
fn only_the_host_lane_may_number_the_threads_of_a_walk() {
    const ROW: [u32; 3] = [32, 1, 1];
    let numbered = format!("void main() {{\n    {HOST_LANE_NUMBER}\n}}");
    assert!(numbered_by_host_lane(&numbered, Some(32), ROW));
    // Any other wave width, or none asked for, does not hold the group in one wave.
    assert!(!numbered_by_host_lane(&numbered, None, ROW));
    assert!(!numbered_by_host_lane(&numbered, Some(64), ROW));
    // Numbered by thread.
    assert!(!numbered_by_host_lane("void main() {\n    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;\n}", Some(32), ROW));
    // Not numbered at all.
    assert!(!numbered_by_host_lane("void main() {}", Some(32), ROW));
    // A second source of a thread or lane number beside the host's.
    for other in ["uint tb_lane = 3u;", "uint t = gtid.x;", "uint i : SV_GroupIndex", "uint3 d : SV_DispatchThreadID"] {
        assert!(!numbered_by_host_lane(&format!("{numbered}\n{other}"), Some(32), ROW), "{other}");
    }
    // A group with rows takes every coordinate from the lane, and no other from its thread.
    let rows = format!("void main(uint3 gtid : SV_GroupThreadID) {{\n    {}\n}}", host_lane_number([4, 8, 1]));
    assert!(numbered_by_host_lane(&rows, Some(32), [4, 8, 1]));
    assert!(!numbered_by_host_lane(&format!("{rows}\nuint t = gtid.y;"), Some(32), [4, 8, 1]));
    assert!(!numbered_by_host_lane(&numbered, Some(32), [4, 8, 1]));
    assert!(!numbered_by_host_lane(&rows, Some(32), [4, 16, 1]));
}

#[test]
fn a_group_with_rows_numbers_its_threads_x_first_from_the_lane() {
    assert_eq!(host_lane_number([32, 1, 1]), HOST_LANE_NUMBER);
    assert_eq!(
        host_lane_number([4, 8, 1]),
        "v0 = WaveGetLaneIndex() % 4u; v1 = (WaveGetLaneIndex() / 4u) % 8u; v2 = WaveGetLaneIndex() / 32u;"
    );
}

#[test]
fn a_walk_in_a_group_of_32_with_rows_is_numbered_by_the_lane() {
    for group in [[8, 4, 1], [4, 8, 1]] {
        let shader = sweep_program(group);
        let translated = crate::hlsl::translate(&shader).expect("the walk translates");
        #[cfg(feature = "direct-dxil")]
        assert_eq!(
            crate::hlsl::translate_compute_dxil(&shader, false).unwrap().bytes,
            *translated.direct.as_ref().unwrap()
        );
        let hlsl = &translated.hlsl;
        assert!(hlsl.contains(&format!("    {}\n", host_lane_number(group))), "{hlsl}");
        assert!(!hlsl.contains("gtid."), "{hlsl}");
        assert!(hlsl.contains("s22 = WaveReadLaneAt(v10, (s20 & 31u));"), "{hlsl}");
    }
}

#[test]
fn a_walk_in_a_group_that_is_not_one_wave_of_32_stays_refused() {
    for group in [[64, 1, 1], [16, 1, 1]] {
        let Err(reason) = crate::hlsl::translate(&sweep_program(group)) else {
            panic!("only one row of 32 is numbered by lane: {group:?}")
        };
        assert_ne!(reason, "", "{group:?}");
    }
}

#[test]
fn the_walk_is_refused_one_invocation_at_a_time() {
    // What the walk is refused for before the wave is kept together.
    let first = super::super::translate_outputs_before_lockstep(&sweep_program([32, 1, 1]), None, &[], None);
    assert_eq!(first.err().as_deref(), Some(LANE_READ_IN_LOOP));
}
