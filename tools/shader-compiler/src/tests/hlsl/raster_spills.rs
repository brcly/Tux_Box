use super::*;

const SAVE: u32 = 0xbeea047e; // VCC = EXEC
const RESTORE: u32 = 0xbefe046a; // EXEC = VCC
const RESET: u32 = 0xbefe0400; // EXEC = s[0:1]
const CMP: u32 = 0x7d840a80; // VCC = (0 == v5)
const END: u32 = 0xbf810000;

fn spill(vector: u8, lane: u8, tail: &[u32]) -> Vec<Insn> {
    spill_half(vector, lane, 106, tail)
}

fn spill_half(vector: u8, lane: u8, vcc: u32, tail: &[u32]) -> Vec<Insn> {
    let slot = 0x10000 | u32::from(lane) << 9;
    let mut words =
        vec![SAVE, 0xd7610000 | u32::from(vector), slot | vcc, 0xd7600000 | vcc, slot | 256 | u32::from(vector)];
    words.extend_from_slice(tail);
    crate::rdna2::disassemble(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
}

#[test]
fn removes_only_dead_mask_copies_and_preserves_instruction_addresses() {
    for (vector, lane) in [(8, 0), (27, 19)] {
        let mut ops = spill(vector, lane, &[RESTORE, RESET, CMP, END]);
        let layout: Vec<_> = ops.iter().map(|op| (op.offset, op.dwords)).collect();
        discard_dead_masks(&mut ops, Some(64));
        assert!(ops[..4].iter().all(|op| op.mnemonic == "s_nop"));
        assert_eq!(ops[4].mnemonic, "s_mov_b64");
        assert_eq!(layout, ops.iter().map(|op| (op.offset, op.dwords)).collect::<Vec<_>>());
    }
}

#[test]
fn retains_mask_if_either_path_uses_it() {
    // One path jumps over the unconditional reset and the vector move reads EXEC.
    let mut ops = spill(8, 0, &[RESTORE, 0xbf850001, RESET, 0x7e0a0281, CMP, END]);
    discard_dead_masks(&mut ops, Some(64));
    assert_eq!(ops[1].mnemonic, "v_writelane_b32");
    assert_eq!(ops[2].mnemonic, "v_readlane_b32");
    assert_eq!(ops[3].mnemonic, "s_mov_b64");
}

#[test]
fn keeps_a_lane_write_visible_to_an_ordinary_vector_read() {
    let mut ops = spill(8, 0, &[RESTORE, RESET, CMP, 0x7e0a0308, END]); // v_mov_b32 v5, v8
    discard_dead_masks(&mut ops, Some(64));
    assert_eq!(ops[1].mnemonic, "v_writelane_b32");
    assert_eq!(ops[2].mnemonic, "s_nop");
}

#[test]
fn keeps_high_and_low_halves_independent() {
    // Restore only VCC_LO. The vector move that reads VCC_HI after the EXEC
    // reset still needs the original high half from SAVE.
    let mut ops = spill(12, 9, &[RESTORE, RESET, 0x7e0a026b, CMP, END]);
    discard_dead_masks(&mut ops, Some(64));
    assert_eq!(ops[0].mnemonic, "s_mov_b64");
    assert!(ops[1..4].iter().all(|op| op.mnemonic == "s_nop"));
}

#[test]
fn back_edges_and_dynamic_lane_indices_keep_their_inputs() {
    let mut looped = spill(8, 0, &[RESTORE, 0xbf85fffa, RESET, CMP, END]);
    discard_dead_masks(&mut looped, Some(64));
    assert_eq!(looped[1].mnemonic, "v_writelane_b32");
    assert_eq!(looped[2].mnemonic, "v_readlane_b32");

    // Reading a dynamically selected lane can observe an earlier fixed write.
    let mut dynamic = spill(8, 0, &[RESTORE, RESET, CMP, 0xd7600001, 0x00000508, END]);
    discard_dead_masks(&mut dynamic, Some(64));
    assert_eq!(dynamic[1].mnemonic, "v_writelane_b32");
}

#[test]
fn wave_width_dependent_indices_and_modified_accesses_stay_intact() {
    let mut upper = spill(8, 32, &[RESTORE, RESET, CMP, END]);
    discard_dead_masks(&mut upper, Some(64));
    assert_eq!(upper[1].mnemonic, "v_writelane_b32");
    assert_eq!(upper[2].mnemonic, "v_readlane_b32");

    let mut modified = spill(8, 2, &[RESTORE, RESET, CMP, END]);
    modified[2].aux.mask = 1;
    discard_dead_masks(&mut modified, Some(64));
    assert_eq!(modified[1].mnemonic, "v_writelane_b32");
    assert_eq!(modified[2].mnemonic, "v_readlane_b32");
}

#[test]
fn wave32_compare_preserves_the_numeric_high_half() {
    // After the reset, CMP replaces only VCC_LO on wave32. The vector move
    // still reads the high word restored by READLANE.
    for width in [Some(32), Some(64), None] {
        let mut ops = spill_half(8, 1, 107, &[RESTORE, RESET, CMP, 0x7e0a026b, END]);
        discard_dead_masks(&mut ops, width);
        assert_eq!(ops[2].mnemonic, if width == Some(64) { "s_nop" } else { "v_readlane_b32" });
    }
}
