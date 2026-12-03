use super::{
    isa_table_image_writes, isa_writes_no_image, may_write_images, stage_table_image_writes, stage_writes_no_image,
    table_image_writes,
};
use crate::rdna2;

fn isa(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

const ENDPGM: u32 = 0xbf81_0000;
/// MIMG instructions of two dwords with the opcode in bits 18..26.
fn mimg(op: u32) -> [u32; 2] {
    [0xf000_0108 | op << 18, 0]
}

fn mnemonics(words: &[u32]) -> Vec<String> {
    rdna2::instructions(&isa(words)).map(|op| op.mnemonic).collect()
}

#[test]
fn a_program_that_only_loads_images_writes_none() {
    let [load, operands] = mimg(0);
    let words = [load, operands, ENDPGM];
    assert_eq!(mnemonics(&words), ["image_load", "s_endpgm"]);
    assert!(isa_writes_no_image(&isa(&words)).is_some());
}

#[test]
fn every_store_and_atomic_counts_as_a_write() {
    for (op, name) in [
        (8, "image_store"),
        (9, "image_store_mip"),
        (10, "image_store_pck"),
        (11, "image_store_mip_pck"),
        (15, "image_atomic_swap"),
        (16, "image_atomic_cmpswap"),
        (17, "image_atomic_add"),
        (31, "image_atomic_fmax"),
    ] {
        let [first, operands] = mimg(op);
        let words = [first, operands, ENDPGM];
        assert_eq!(mnemonics(&words)[0], name);
        assert!(isa_writes_no_image(&isa(&words)).is_none(), "{name}");
    }
}

#[test]
fn what_cannot_be_read_counts_as_a_write() {
    // Nothing to read, a partial dword, and a truncated final instruction.
    assert!(isa_writes_no_image(&[]).is_none());
    assert!(isa_writes_no_image(&isa(&[ENDPGM])[..3]).is_none());
    assert!(isa_writes_no_image(&isa(&[mimg(0)[0]])).is_none());
    // An opcode the decoder has no name for.
    let unknown = rdna2::instructions(&isa(&[0xf3fc_0108, 0])).next().unwrap();
    assert!(unknown.mnemonic.contains('<'), "{}", unknown.mnemonic);
    assert!(isa_writes_no_image(&isa(&[0xf3fc_0108, 0, ENDPGM])).is_none());
    // Desktop or unknown containers are not console code.
    assert!(may_write_images(&[]));
    assert!(may_write_images(b"DXBC not a container"));
}

/// s_mov_b32 s0, s5 and s_mov_b32 s1, 0: the address of table 1's pointer.
const TABLE_ADDRESS: [u32; 2] = [0xbe80_0305, 0xbe81_0380];
/// s_load_dwordx8 s[8:15], s[0:1], with a constant byte offset.
fn fetch(offset: u32) -> [u32; 2] {
    [0xf40c_0200, 0xfa00_0000 | offset]
}
/// image_store v0, v[1:2], s[8:15] dmask:0x1 dim:2D
const STORE: [u32; 2] = [0xf020_1108, 0x0002_0001];
/// Table 1's pointer arrives in s5.
const TABLES: [(u8, u32); 1] = [(5, 1)];

fn program(parts: &[&[u32]]) -> Vec<u8> {
    isa(&parts.concat())
}

#[test]
fn a_store_through_a_table_slot_names_that_slot() {
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &STORE, &[ENDPGM]]);
    assert_eq!(mnemonics_of(&code), ["s_mov_b32", "s_mov_b32", "s_load_dwordx8", "image_store", "s_endpgm"]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3)]));
    // A fetch that no store uses names nothing.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(Vec::new()));
}

fn mnemonics_of(code: &[u8]) -> Vec<String> {
    rdna2::instructions(code).map(|op| op.mnemonic).collect()
}

#[test]
fn a_store_that_cannot_be_traced_to_a_table_slot_is_unknown() {
    // The pointer's register is not a table pointer: the heap base, say.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &[(6, 2)]), None);
    // The high half of the address was never cleared.
    let code = program(&[&TABLE_ADDRESS[..1], &fetch(0x60), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // The offset comes from a register (s0 here), not a constant.
    let code = program(&[&TABLE_ADDRESS, &[0xf40c_0200, 0x0000_0000], &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // An offset that is not a whole descriptor.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x64), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // One dword of the descriptor is overwritten before the store: s_mov_b32 s9, 0.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &[0xbe89_0380], &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // No descriptor was loaded at all.
    assert_eq!(isa_table_image_writes(&program(&[&STORE, &[ENDPGM]]), &TABLES), None);
}

/// s_cbranch_scc0 over the next `dwords`.
fn skip(dwords: u32) -> [u32; 1] {
    [0xbf84_0000 | dwords]
}
/// s_mov_b32 s`to`, s`from`.
fn mov(to: u32, from: u32) -> [u32; 1] {
    [0xbe80_0300 | to << 16 | from]
}
/// A literal move to s9, which is dword 1 of the descriptor in s[8:15].
const OVERWRITE: [u32; 1] = [0xbe89_0380];

#[test]
fn paths_that_load_different_slots_name_each() {
    // The store sees slot 3 or slot 4.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &skip(2), &fetch(0x80), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3), (1, 4)]));
    // Both paths fetch the same slot: still that slot.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &skip(2), &fetch(0x60), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3)]));
    // Two stores through two slots name both.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &STORE, &fetch(0x20), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 1), (1, 3)]));
    // Three paths, through two merges.
    let code =
        program(&[&TABLE_ADDRESS, &fetch(0x60), &skip(2), &fetch(0x80), &skip(2), &fetch(0xa0), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3), (1, 4), (1, 5)]));
    // A loop: the store, then a fetch, then back to the store (s_cbranch_scc0 -6).
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &STORE, &fetch(0x80), &[0xbf84_fffb], &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3), (1, 4)]));
}

#[test]
fn a_merged_descriptor_is_one_only_as_a_whole() {
    // One path overwrites a dword of its own descriptor.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &skip(3), &fetch(0x80), &OVERWRITE, &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // A dword is overwritten after the merge.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &skip(2), &fetch(0x80), &OVERWRITE, &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // One path holds no descriptor at all.
    let code = program(&[&TABLE_ADDRESS, &skip(2), &fetch(0x80), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // Dword 1 goes away and comes back: it may be another pass's.
    let code =
        program(&[&TABLE_ADDRESS, &fetch(0x60), &skip(2), &fetch(0x80), &mov(40, 9), &mov(9, 40), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    // A descriptor of one load may be copied as before.
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &mov(40, 9), &mov(9, 40), &STORE, &[ENDPGM]]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3)]));
}

/// The table's address in s[92:93], and a fetch of s[8:15] from there.
const HIGH_ADDRESS: [u32; 2] = [0xbedc_0305, 0xbedd_0380];
fn high_fetch(offset: u32) -> [u32; 2] {
    [0xf40c_022e, 0xfa00_0000 | offset]
}
/// v_cmp_eq_u32 s`to`, 7, v23.
fn compare(to: u32) -> [u32; 2] {
    [0xd4c2_0000 | to, 0x0002_2e87]
}

#[test]
fn a_32_lane_comparison_writes_one_register() {
    let names: Vec<_> = mnemonics_of(&program(&[&HIGH_ADDRESS, &compare(91), &high_fetch(0x60), &STORE, &[ENDPGM]]));
    assert_eq!(names, ["s_mov_b32", "s_mov_b32", "v_cmp_eq_u32", "s_load_dwordx8", "image_store", "s_endpgm"]);
    let writes = |parts: &[&[u32]]| isa_table_image_writes(&program(parts), &TABLES);
    // An odd destination: s91 alone, and the address in s92 stands.
    assert_eq!(writes(&[&HIGH_ADDRESS, &compare(91), &high_fetch(0x60), &STORE, &[ENDPGM]]), Some(vec![(1, 3)]));
    // It proves the program's other comparisons too: s92 is written, s93 is not.
    assert_eq!(writes(&[&HIGH_ADDRESS, &compare(93), &high_fetch(0x60), &STORE, &[ENDPGM]]), None, "s93 itself");
    assert_eq!(
        writes(&[&HIGH_ADDRESS, &compare(92), &compare(51), &high_fetch(0x60), &STORE, &[ENDPGM]]),
        None,
        "s92 itself"
    );
    assert_eq!(
        writes(&[
            &[0xbedd_0305, 0xbede_0380],
            &compare(92),
            &compare(51),
            &[0xbedc_035d, 0xbedd_0380],
            &high_fetch(0x60),
            &STORE,
            &[ENDPGM]
        ]),
        Some(vec![(1, 3)]),
        "a pair at s92 would have taken s93"
    );
    assert_eq!(
        writes(&[
            &[0xbedd_0305, 0xbede_0380],
            &compare(92),
            &[0xbedc_035d, 0xbedd_0380],
            &high_fetch(0x60),
            &STORE,
            &[ENDPGM]
        ]),
        None,
        "with nothing to prove 32 lanes it may have"
    );
}

#[test]
fn a_program_that_may_run_64_lanes_keeps_comparison_pairs() {
    let writes = |parts: &[&[u32]]| isa_table_image_writes(&program(parts), &TABLES);
    // s_mov_b64 exec, s[2:3] beside the odd destination: not one wave size.
    assert_eq!(writes(&[&HIGH_ADDRESS, &compare(91), &[0xbefe_0402], &high_fetch(0x60), &STORE, &[ENDPGM]]), None);
    // An odd destination only in words control never reaches.
    let unreached = [0xbf82_0002, 0xd4c2_005b, 0x0002_2e87];
    let spare = [0xbedd_0305, 0xbede_0380];
    assert_eq!(
        writes(&[&spare, &unreached, &compare(92), &[0xbedc_035d, 0xbedd_0380], &high_fetch(0x60), &STORE, &[ENDPGM]]),
        None
    );
}

/// v_writelane_b32 v`to`, s`from`, `lane` and v_readlane_b32 s`to`, v`from`, `lane`.
fn spill(to: u32, from: u32, lane: u32) -> [u32; 2] {
    [0xd761_0000 | to, (0x80 + lane) << 9 | from]
}
fn reload(to: u32, from: u32, lane: u32) -> [u32; 2] {
    [0xd760_0000 | to, (0x80 + lane) << 9 | 0x100 | from]
}
/// s_mov_b32 s0, 0: the table address's low half is gone.
const LOSE: [u32; 1] = [0xbe80_0380];

#[test]
fn an_address_spilled_to_a_lane_and_back_is_the_address() {
    let names = mnemonics_of(&program(&[&TABLE_ADDRESS, &spill(111, 0, 4), &LOSE, &reload(0, 111, 4), &[ENDPGM]]));
    assert_eq!(names, ["s_mov_b32", "s_mov_b32", "v_writelane_b32", "s_mov_b32", "v_readlane_b32", "s_endpgm"]);
    // `mid` runs between the spill to lane 4 and the reload.
    let writes = |mid: &[u32], lane: u32| {
        isa_table_image_writes(
            &program(&[
                &TABLE_ADDRESS,
                &spill(111, 0, 4),
                &LOSE,
                mid,
                &reload(0, 111, lane),
                &fetch(0x60),
                &STORE,
                &[ENDPGM],
            ]),
            &TABLES,
        )
    };
    assert_eq!(writes(&[], 4), Some(vec![(1, 3)]));
    assert_eq!(writes(&[], 5), None, "another lane");
    // Another spill to the same register, another lane: both stand.
    assert_eq!(writes(&spill(111, 9, 5), 4), Some(vec![(1, 3)]));
    assert_eq!(writes(&spill(111, 9, 4), 4), None, "its own lane is written again");
    assert_eq!(writes(&spill(111, 9, 36), 4), None, "lane 36 is lane 4 of a 32-lane wave");
    // s_mov_b64 exec, s[2:3]: EXEC takes two words, so the wave has 64 lanes.
    let pair = [&[0xbefe_0402][..], &spill(111, 9, 36)].concat();
    assert_eq!(writes(&pair, 4), Some(vec![(1, 3)]), "lane 36 is its own");
    // An odd comparison beside it: the program is neither.
    let mixed = [&pair[..], &compare(51)].concat();
    assert_eq!(writes(&mixed, 4), None);
    // v_writelane_b32 v111, s9, m0: some lane.
    assert_eq!(writes(&[0xd761_006f, 0x7c << 9 | 9], 4), None);
    // A vector write to the register, or one that may reach it.
    assert_eq!(writes(&[0x7ede_0280], 4), None, "v_mov_b32 v111, 0");
    assert_eq!(writes(&[0x7edc_0280], 4), Some(vec![(1, 3)]), "v_mov_b32 v110, 0 ends before it");
    assert_eq!(mnemonics(&[0x7edc_0880, ENDPGM])[0], "v_cvt_f64_i32");
    assert_eq!(writes(&[0x7edc_0880], 4), None, "v_cvt_f64_i32 v[110:111], 0");
    // image_load with its first register v108: as many as its mask has channels.
    assert_eq!(writes(&[0xf000_0f08, 0x0002_6c01], 4), None, "v[108:111]");
    assert_eq!(writes(&[0xf000_0708, 0x0002_6c01], 4), Some(vec![(1, 3)]), "v[108:110]");
    assert_eq!(writes(&[0xf001_0708, 0x0002_6c01], 4), None, "v[108:110] and a status word");
    // image_gather4 writes four whatever its mask.
    assert_eq!(writes(&[0xf100_0108, 0x0002_6c01], 4), None);
    // v_movreld_b32 writes the register M0 picks.
    assert_eq!(writes(&[0x7e00_8480], 4), None);
}

#[test]
fn a_path_that_did_not_spill_leaves_the_lane_unknown() {
    let code = program(&[
        &TABLE_ADDRESS,
        &skip(2),
        &spill(111, 0, 4),
        &LOSE,
        &reload(0, 111, 4),
        &fetch(0x60),
        &STORE,
        &[ENDPGM],
    ]);
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
}

#[test]
fn a_container_that_is_not_console_code_is_unknown() {
    assert_eq!(table_image_writes(&[]), None);
    assert_eq!(table_image_writes(b"DXBC not a container"), None);
}

#[test]
fn setting_a_hardware_register_leaves_the_descriptor_alone() {
    // s_setreg_imm32_b32 with 9 in its scalar field, then its literal: the
    // field names no scalar the instruction writes.
    let setreg = [0xba89_0001, 0x0000_0003];
    let code = program(&[&TABLE_ADDRESS, &fetch(0x60), &setreg, &STORE, &[ENDPGM]]);
    assert_eq!(mnemonics_of(&code)[3], "s_setreg_imm32_b32");
    assert_eq!(isa_table_image_writes(&code, &TABLES), Some(vec![(1, 3)]));
}

/// s_swappc_b64 s[12:13], s[12:13]: a vertex program's call into its fetch program.
const FETCH_CALL: u32 = 0xbe8c_210c;

#[test]
fn a_vertex_fetch_call_writes_nothing_because_the_translation_drops_it() {
    assert_eq!(mnemonics(&[FETCH_CALL, ENDPGM]), ["s_swappc_b64", "s_endpgm"]);
    let code = isa(&[FETCH_CALL, ENDPGM]);
    assert!(stage_writes_no_image(&code, true).is_some());
    assert_eq!(stage_table_image_writes(&code, &TABLES, true), Some(Vec::new()));
    // Stores of the vertex program itself are still traced.
    let code = program(&[&[FETCH_CALL], &TABLE_ADDRESS, &fetch(0x60), &STORE, &[ENDPGM]]);
    assert_eq!(stage_table_image_writes(&code, &TABLES, true), Some(vec![(1, 3)]));
}

#[test]
fn a_call_outside_a_vertex_program_still_counts_as_a_write() {
    let code = isa(&[FETCH_CALL, ENDPGM]);
    assert!(isa_writes_no_image(&code).is_none());
    assert!(stage_writes_no_image(&code, false).is_none());
    assert_eq!(isa_table_image_writes(&code, &TABLES), None);
    assert_eq!(stage_table_image_writes(&code, &TABLES, false), None);
    // Other calls stay unknown in a vertex program too.
    let set_pc = 0xbe80_200c; // s_setpc_b64 s[12:13]
    assert_eq!(mnemonics(&[set_pc])[0], "s_setpc_b64");
    assert!(stage_writes_no_image(&isa(&[set_pc, ENDPGM]), true).is_none());
}
