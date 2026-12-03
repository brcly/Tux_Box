use super::*;

// gfx1030 wave32, checked with llvm-mc.
const SAVE_EXEC: u32 = 0xbe90_037e; // s_mov_b32 s16, exec_lo
const SERVE_EXEC: u32 = 0xbe91_037e; // s_mov_b32 s17, exec_lo
const SERVE_OTHER: u32 = 0xbe91_0303; // s_mov_b32 s17, s3
const LOOP: [u32; 9] = [
    0x7e10_0524, // loop: v_readfirstlane_b32 s8, v36
    0x7da4_4808, // v_cmpx_eq_u32 s8, v36
    0xf408_0200,
    0x1000_0000, // s_load_dwordx4 s[8:11], s[0:1], s8
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xe034_100c,
    0x8002_2a26, // buffer_load_dwordx2 v[42:43], v38, s[8:11], 0 offen offset:12
    0xbe91_4711, // s_andn2_wrexec_b32 s17, s17
    0xbf89_fff7, // s_cbranch_execnz loop
];
const STORE: [u32; 2] = [0xe070_1000, 0x8001_0102]; // buffer_store_dword v1, v2, s[4:7], 0 offen
const RESTORE: u32 = 0xbefe_0310; // s_mov_b32 exec_lo, s16
const READ_S9: u32 = 0x8001_8109; // s_add_u32 s1, s9, 1
const CLEAR: [u32; 4] = [0xbe88_0380, 0xbe89_0380, 0xbe8a_0380, 0xbe8b_0380]; // s_mov_b32 s8..s11, 0
const JUMP: u32 = 0xbf82_0000; // s_branch to the next instruction
const END: u32 = 0xbf81_0000;

fn program(serve: u32, body: &[u32], after: &[u32]) -> Vec<Insn> {
    let mut words = vec![SAVE_EXEC, serve];
    words.extend_from_slice(body);
    words.push(RESTORE);
    words.extend_from_slice(after);
    words.push(END);
    disassemble(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
}

#[test]
fn a_descriptor_waterfall_runs_once() {
    let mut ops = program(SERVE_EXEC, &LOOP, &[]);
    let found = descriptor_waterfalls(&ops);
    assert_eq!(found, [DescriptorWaterfall { read: 2, compare: 3, load: 4, branch: 8 }]);
    run_once(&mut ops, &found);
    let names: Vec<&str> = ops.iter().map(|o| o.mnemonic.as_str()).collect();
    assert_eq!(
        names,
        [
            "s_mov_b32",
            "s_mov_b32",
            "v_readfirstlane_b32",
            "v_nop",
            "s_load_dwordx4",
            "s_waitcnt",
            "buffer_load_dwordx2",
            "s_andn2_wrexec_b32",
            "v_nop",
            "s_mov_b32",
            "s_endpgm"
        ]
    );
}

#[test]
fn a_later_read_of_the_descriptor_keeps_the_loop() {
    assert!(descriptor_waterfalls(&program(SERVE_EXEC, &LOOP, &[READ_S9])).is_empty());
    // Written first, the registers are dead again.
    assert_eq!(
        descriptor_waterfalls(&program(SERVE_EXEC, &LOOP, &[CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3], READ_S9])).len(),
        1
    );
}

#[test]
fn a_branch_before_the_registers_die_keeps_the_loop() {
    assert!(descriptor_waterfalls(&program(SERVE_EXEC, &LOOP, &[JUMP])).is_empty());
}

#[test]
fn lanes_served_from_another_mask_keep_the_loop() {
    // The loop would also serve the lanes of s3 that EXEC left out.
    assert!(descriptor_waterfalls(&program(SERVE_OTHER, &LOOP, &[])).is_empty());
}

#[test]
fn a_store_in_the_loop_keeps_it() {
    let mut body = LOOP[..7].to_vec();
    body.extend_from_slice(&STORE);
    body.extend_from_slice(&LOOP[7..]);
    // The branch now jumps two dwords further back.
    *body.last_mut().unwrap() = 0xbf89_fff5;
    assert!(descriptor_waterfalls(&program(SERVE_EXEC, &body, &[])).is_empty());
}
