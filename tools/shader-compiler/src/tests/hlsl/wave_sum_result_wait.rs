//! Encodings follow the GFX10.3 instruction formats; the registers are this
//! test's own.
use super::*;
use crate::hlsl::lower_wave_reductions;
use crate::hlsl::wave_sum::READ_LANE;

/// A 32-lane minimum of v9 over the active lanes into s7, with a wait before
/// the result read.
fn minimum32(wait: bool) -> Vec<u32> {
    let mut words = vec![
        0xbe843dc1, // s_or_saveexec_b32 s4, -1
        0x7e0a02ff, 0x7f800000, // v_mov_b32 v5, +inf
        0xd5010005, 0x00121305, // v_cndmask_b32 v5, v5, v9, s4
        0x1e0a0ae9, 0xde54c105, // v_min_f32_dpp v5, v5, v5 dpp8:[1,0,3,2,5,4,7,6]
        0x1e0a0ae9, 0x93601205, // v_min_f32_dpp v5, v5, v5 dpp8:[2,2,0,0,6,6,4,4]
        0x1e0a0ae9, 0x00092405, // v_min_f32_dpp v5, v5, v5 dpp8:[4,4,4,4,0,0,0,0]
        0x1e0a0afa, 0xff094005, // v_min_f32_dpp v5, v5, v5 row_mirror
        0xd7780006, 0x02010105, // v_permlanex16_b32 v6, v5, 0, 0
        0x1e0a0b06, // v_min_f32 v5, v6, v5
    ];
    if wait {
        words.push(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
    }
    words.extend([
        0xd7600007, 0x00010105, // v_readlane_b32 s7, v5, 0
        0xbefe0304, // s_mov_b32 exec_lo, s4
        0x7e100207, // v_mov_b32 v8, s7
        0xbf810000, // s_endpgm
    ]);
    words
}

fn decoded(words: &[u32]) -> Vec<Insn> {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    tuxbox_dxbc::rdna2::disassemble(&isa)
}

fn names(insns: &[Insn]) -> Vec<&str> {
    insns.iter().map(|i| i.mnemonic.as_str()).collect()
}

#[test]
fn a_wait_before_the_result_read_moves_behind_the_restore() {
    let mut insns = decoded(&minimum32(true));
    let before: Vec<usize> = insns.iter().map(|i| i.offset).collect();
    let first = insns.iter().position(|i| i.mnemonic == "v_min_f32").expect("the first step");
    assert!(defer(&mut insns, first));
    assert_eq!(names(&insns[first + 6..first + 9]), ["v_readlane_b32", "s_mov_b32", "s_waitcnt"]);
    // The three keep the bytes they had between them, in their new order.
    let after: Vec<usize> = insns.iter().map(|i| i.offset).collect();
    assert_eq!(after[first + 6], before[first + 6]);
    assert_eq!(after[first + 7], before[first + 6] + 8);
    assert_eq!(after[first + 8], before[first + 6] + 12);
    assert!(after.windows(2).zip(&insns).all(|(pair, ins)| pair[1] == pair[0] + 4 * ins.dwords));
    assert!(!defer(&mut insns, first), "nothing is left to move");
}

#[test]
fn the_reduction_lowers_as_it_does_without_the_wait() {
    let mut waited = decoded(&minimum32(true));
    let mut plain = decoded(&minimum32(false));
    assert_eq!(lower_wave_reductions(&mut waited), Ok(Some(32)));
    assert_eq!(lower_wave_reductions(&mut plain), Ok(Some(32)));
    let wait = waited.iter().position(|i| i.mnemonic == "s_waitcnt").expect("the wait stays in the program");
    assert_eq!(waited[wait - 2].op, READ_LANE);
    assert_eq!(waited[wait - 2].dst, [Opnd::Sgpr(7)]);
    waited.remove(wait);
    let shape = |insns: &[Insn]| -> Vec<(String, u32, Vec<Opnd>, Vec<Opnd>)> {
        insns.iter().map(|i| (i.mnemonic.clone(), i.op, i.dst.clone(), i.src.clone())).collect()
    };
    assert_eq!(shape(&waited), shape(&plain));
}

#[test]
fn the_reduction_accepts_inline_zero_in_the_unused_readlane_operand() {
    let mut words = minimum32(false);
    let read = words.iter().position(|&word| word == 0xd760_0007).expect("readlane");
    words[read + 1] |= 128 << 18;
    assert_eq!(lower_wave_reductions(&mut decoded(&words)), Ok(Some(32)));
}

#[test]
fn a_wait_a_branch_jumps_past_stays_where_it_is() {
    // s_branch and s_cbranch_scc0, patched below.
    for branch in [0xbf820000u32, 0xbf840000] {
        // A branch in front of the reduction that lands on the result read.
        let mut words = vec![branch];
        words.extend(minimum32(true));
        let mut insns = decoded(&words);
        let read = insns.iter().position(|i| i.mnemonic == "v_readlane_b32").expect("the read");
        insns[0].aux.imm = (insns[read].pc() - 4) / 4;
        let first = insns.iter().position(|i| i.mnemonic == "v_min_f32").expect("the first step");
        assert!(!defer(&mut insns, first));
        assert_eq!(names(&insns[first + 6..first + 9]), ["s_waitcnt", "v_readlane_b32", "s_mov_b32"]);
        // The same branch landing on the restore.
        insns[0].aux.imm = (insns[read + 1].pc() - 4) / 4;
        assert!(!defer(&mut insns, first));
        // Landing on the wait itself reaches the read first either way.
        insns[0].aux.imm = (insns[read - 1].pc() - 4) / 4;
        assert!(defer(&mut insns, first));
    }
}

#[test]
fn only_a_wait_directly_before_the_lane_0_read_moves() {
    let first_of = |insns: &[Insn]| insns.iter().position(|i| i.mnemonic == "v_min_f32").expect("the first step");
    // No wait.
    let mut insns = decoded(&minimum32(false));
    let first = first_of(&insns);
    assert!(!defer(&mut insns, first));
    // A read of another lane.
    let mut insns = decoded(&minimum32(true));
    let read = insns.iter().position(|i| i.mnemonic == "v_readlane_b32").expect("the read");
    insns[read].src[1] = Opnd::ConstInt(1);
    assert!(!defer(&mut insns, first));
    // Something other than the EXEC restore after the read.
    let mut insns = decoded(&minimum32(true));
    insns[read + 1].dst = vec![Opnd::Sgpr(9)];
    assert!(!defer(&mut insns, first));
}

/// The 64-lane form: the upper half is folded in before the result read.
fn minimum64(wait: bool) -> Vec<u32> {
    let mut words = minimum32(false);
    words[0] = 0xbe8425c1; // s_or_saveexec_b64 s4, -1
    words.truncate(words.len() - 5);
    words.extend([
        0xd7600008, 0x00014105, // v_readlane_b32 s8, v5, 32
        0x1e0a0a08, // v_min_f32 v5, s8, v5
    ]);
    if wait {
        words.push(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
    }
    words.extend([
        0xd7600007, 0x00010105, // v_readlane_b32 s7, v5, 0
        0xbefe0404, // s_mov_b64 exec, s4
        0x7e100207, // v_mov_b32 v8, s7
        0xbf810000, // s_endpgm
    ]);
    words
}

#[test]
fn the_64_lane_reduction_lowers_with_the_wait_too() {
    let mut waited = decoded(&minimum64(true));
    let mut plain = decoded(&minimum64(false));
    assert_eq!(lower_wave_reductions(&mut plain), Ok(Some(64)));
    assert_eq!(lower_wave_reductions(&mut waited), Ok(Some(64)));
    let wait = waited.iter().position(|i| i.mnemonic == "s_waitcnt").expect("the wait stays in the program");
    assert_eq!(names(&waited[wait - 2..wait]), ["v_readlane_b32", "s_mov_b64"]);
    assert_eq!(waited[wait - 2].op, READ_LANE);
}
