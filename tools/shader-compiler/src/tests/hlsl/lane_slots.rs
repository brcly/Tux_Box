//! Lane-private group-memory slots. Encodings are from llvm-mc `-mcpu=gfx1030`.
use super::super::disassemble;
use super::{private, slots};

const LANE: [u32; 2] = [0xd765000c, 0x020100c1]; // v_mbcnt_lo_u32_b32 v12, -1, 0
const BASE: [u32; 2] = [0xd7460022, 0x0009050c]; // v_lshl_add_u32 v34, v12, 2, s2
const PUSH: [u32; 2] = [0x4a4444ff, 0x00000080]; // v_add_nc_u32 v34, 0x80, v34
const MASK: [u32; 2] = [0x364844ff, 0x000003fc]; // v_and_b32 v36, 0x3fc, v34
const EXCHANGE: [u32; 2] = [0xd8b40000, 0x24002b24]; // ds_wrxchg_rtn_b32 v36, v36, v43
const SCALAR_ADD: u32 = 0x4a444403; // v_add_nc_u32 v34, s3, v34
const END: u32 = 0xbf810000;

fn exchange_is_private(words: &[&[u32]]) -> bool {
    let isa: Vec<u8> = words.concat().iter().chain([END].iter()).flat_map(|w| w.to_le_bytes()).collect();
    let code = disassemble(&isa);
    let at = code.iter().position(|i| i.mnemonic == "ds_wrxchg_rtn_b32").unwrap();
    private(&slots(&code), &code, at)
}

#[test]
fn a_stack_slot_from_the_lane_index_is_private() {
    assert!(exchange_is_private(&[&LANE, &BASE, &PUSH, &MASK, &EXCHANGE]));
}

#[test]
fn a_slot_moved_by_a_scalar_is_not_known_private() {
    // Lanes that skipped the add would sit at another offset from the rest.
    assert!(!exchange_is_private(&[&LANE, &BASE, &[SCALAR_ADD], &MASK, &EXCHANGE]));
}

#[test]
fn a_mask_that_drops_lane_bits_is_not_private() {
    let narrow = [0x364844ff, 0x00000300]; // v_and_b32 v36, 0x300, v34
    assert!(!exchange_is_private(&[&LANE, &BASE, &PUSH, &narrow, &EXCHANGE]));
}

// A 64-lane walk's stack (rows of 256 bytes) packed with flags above the slot.
const EXEC64: u32 = 0x87fe0e02; // s_and_b64 exec, s[2:3], s[14:15]
const LOW9: [u32; 2] = [0xd7650009, 0x020100c1]; // v_mbcnt_lo_u32_b32 v9, -1, 0
const HIGH9: [u32; 2] = [0xd7660009, 0x020212c1]; // v_mbcnt_hi_u32_b32 v9, -1, v9
const SLOT16: u32 = 0x34201282; // v_lshlrev_b32 v16, 2, v9
const ROW16: [u32; 2] = [0x4a2020ff, 0x00000100]; // v_add_nc_u32 v16, 0x100, v16
const HALF_ROW16: [u32; 2] = [0x4a2020ff, 0x00000080]; // v_add_nc_u32 v16, 0x80, v16
const FLAG16: [u32; 2] = [0x382020ff, 0x00040000]; // v_or_b32 v16, 0x40000, v16
const KEEP_HIGH16: [u32; 3] = [0xd7710010, 0x0441ff1e, 0xfff00000]; // v_and_or_b32 v16, v30, 0xfff00000, v16
const FIELD31: [u32; 2] = [0xd548001f, 0x024d0110]; // v_bfe_u32 v31, v16, 0, 19
const CHOOSE16: [u32; 2] = [0xd5010010, 0x000a3f10]; // v_cndmask_b32 v16, v16, v31, s2
const MASK31: [u32; 2] = [0x363e20ff, 0x00000ffc]; // v_and_b32 v31, 0xffc, v16
const EXCHANGE31: [u32; 2] = [0xd8b40004, 0x2100211f]; // ds_wrxchg_rtn_b32 v33, v31, v33 offset:4
const OTHER17: [u32; 2] = [0xd7460011, 0x02110509]; // v_lshl_add_u32 v17, v9, 2, 4
const CHOOSE_OTHER16: [u32; 2] = [0xd5010010, 0x000a2310]; // v_cndmask_b32 v16, v16, v17, s2
const SKIP_BASE: u32 = 0xbf840002; // s_cbranch_scc0 2 (over BASE)

#[test]
fn a_wave64_slot_with_flags_above_its_row_is_private() {
    assert!(exchange_is_private(&[
        &[EXEC64],
        &LOW9,
        &HIGH9,
        &[SLOT16],
        &ROW16,
        &FLAG16,
        &KEEP_HIGH16,
        &FIELD31,
        &CHOOSE16,
        &MASK31,
        &EXCHANGE31
    ]));
}

#[test]
fn a_wave64_push_of_half_a_row_is_not_private() {
    // Lane 0 one push deep meets lane 32.
    assert!(!exchange_is_private(&[&[EXEC64], &LOW9, &HIGH9, &[SLOT16], &HALF_ROW16, &MASK31, &EXCHANGE31]));
}

#[test]
fn the_low_lane_count_of_a_wave64_is_not_a_lane() {
    // Lanes 32..63 all count 32.
    assert!(!exchange_is_private(&[&[EXEC64], &LOW9, &[SLOT16], &MASK31, &EXCHANGE31]));
}

#[test]
fn a_choice_between_slots_of_two_bases_is_not_private() {
    assert!(!exchange_is_private(&[&LOW9, &[SLOT16], &OTHER17, &CHOOSE_OTHER16, &MASK31, &EXCHANGE31]));
}

#[test]
fn a_scalar_base_added_after_a_branch_is_not_private() {
    // Lanes that reach it at different times may see different scalars.
    assert!(!exchange_is_private(&[&LANE, &[SKIP_BASE], &BASE, &PUSH, &MASK, &EXCHANGE]));
}

const SKIP_NOP: u32 = 0xbf880001; // s_cbranch_execz 1 (over NOP)
const NOP: u32 = 0xbf800000; // s_nop 0
const STACK_BASE: u32 = 0xb001ff80; // s_movk_i32 s1, 0xff80
const BASE_S1: [u32; 2] = [0xd7460022, 0x0005050c]; // v_lshl_add_u32 v34, v12, 2, s1

#[test]
fn a_constant_scalar_base_after_a_branch_is_private() {
    // Every lane reads the same -128 whenever it adds it.
    assert!(exchange_is_private(&[&LANE, &[SKIP_NOP, NOP, STACK_BASE], &BASE_S1, &PUSH, &MASK, &EXCHANGE]));
}
