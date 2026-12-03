//! Encodings follow the GFX10.3 instruction formats; the program is this test's own.
use super::*;
use crate::rdna2::disassemble;

/// Whole-quad mode, a per-pixel flag in v4 (1 for a helper pixel), the count
/// of flags over the quad built with one X move and one Y move, and the
/// compare `v8 != -v13` of the two rows' counts, into VCC.
fn count_words() -> Vec<u32> {
    vec![
        0xbe8e047e, // s_mov_b64 s[14:15], exec
        0xbefe0a7e, // s_wqm_b64 exec, exec
        0x8a900e7e, // s_andn2_b64 s[16:17], exec, s[14:15]
        0xd5010004, 0x00410280, // v_cndmask_b32 v4, 0, 1, s[16:17]
        0x7e0e02fa, 0xff0cb104, // v_mov_b32 v7, v4 quad_perm:[1,0,3,2]
        0x4a100f04, // v_add_nc_u32 v8, v4, v7
        0x7e1a02fa, 0xff0c4e08, // v_mov_b32 v13, v8 quad_perm:[2,3,0,1]
        0x4c0c1a80, // v_sub_nc_u32 v6, 0, v13
        0x7d8a0d08, // v_cmp_ne_u32 vcc, v8, v6
        0xbf810000, // s_endpgm
    ]
}

/// The instructions after the DPP lowering, with the index of the compare.
fn lowered(words: &[u32]) -> (Vec<Insn>, usize) {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut code = disassemble(&isa);
    crate::hlsl::lower_wave_reductions(&mut code).expect("quad moves lower");
    let compare = code.iter().position(|ins| ins.mnemonic.starts_with("v_cmp_")).expect("a compare");
    (code, compare)
}

fn proved(words: &[u32]) -> bool {
    let (code, compare) = lowered(words);
    symmetric_compare(&code, compare)
}

/// `count_words` with the word at `at` replaced.
fn with(at: usize, word: u32) -> Vec<u32> {
    let mut words = count_words();
    words[at] = word;
    words
}

#[test]
fn a_count_over_the_quad_compares_alike_in_every_pixel() {
    assert!(proved(&count_words()));
    // Equality is as uniform as inequality.
    assert!(proved(&with(11, 0x7d840d08))); // v_cmp_eq_u32 vcc, v8, v6
}

#[test]
fn a_count_over_one_row_does_not() {
    // v13 is this pixel's row count, not the other row's: the two sides then
    // differ by twice one row, which the rows do not share.
    let mut words = count_words();
    words.splice(8..10, [0x7e1a0308]); // v_mov_b32 v13, v8
    assert!(!proved(&words));
}

#[test]
fn only_wrapping_integer_sums_are_followed() {
    assert!(!proved(&with(7, 0x06100f04))); // v_add_f32 v8, v4, v7
    assert!(!proved(&with(10, 0x080c1a80))); // v_sub_f32 v6, 0, v13
}

#[test]
fn only_equality_is_admitted() {
    assert!(!proved(&with(11, 0x7d820d08))); // v_cmp_lt_u32 vcc, v8, v6
    assert!(!proved(&with(11, 0x7c1a0d08))); // v_cmp_neq_f32 vcc, v8, v6
}

#[test]
fn only_whole_quad_axis_moves_carry_a_form() {
    // FI=0: the move depends on the neighbour's EXEC bit.
    assert!(!proved(&with(6, 0xff08b104)));
    // A partial bank mask leaves some pixels unwritten.
    assert!(!proved(&with(6, 0xf70cb104)));
    // quad_perm:[3,2,1,0], the diagonal: only the two axis moves are followed.
    assert!(!proved(&with(6, 0xff0c1b04)));
}

#[test]
fn the_compare_must_run_under_the_whole_quad_entry() {
    // No whole-quad entry at all.
    assert!(!proved(&with(1, 0xbf800000))); // s_nop
    // EXEC narrowed between the entry and the compare.
    let mut narrowed = count_words();
    narrowed.insert(5, 0x87fe0e7e); // s_and_b64 exec, exec, s[14:15]
    assert!(!proved(&narrowed));
    // A branch that lands between them: the count may not have been built.
    let mut landed = vec![0xbf820007u32]; // s_branch over the entry, into the count
    landed.extend(count_words());
    assert!(!proved(&landed));
}

#[test]
fn forms_follow_the_quad() {
    let value = Form::value(3);
    // Seen from this pixel, what the X neighbour holds is the value across X.
    assert_eq!(value.across(true).weights, [0, 1, 0, 0]);
    assert_eq!(value.across(false).weights, [0, 0, 1, 0]);
    assert_eq!(value.across(true).across(false).weights, [0, 0, 0, 1]);
    assert_eq!(value.across(true).across(true), value);
    let row = value.combine(value.across(true), false).expect("one value");
    assert_eq!(row.weights, [1, 1, 0, 0]);
    let quad = row.combine(row.across(false), false).expect("one value");
    assert!(quad.same_in_every_pixel());
    assert!(!row.same_in_every_pixel());
    // Subtraction wraps, and a constant shifts every pixel alike.
    let negated = Form::constant(0).combine(row, true).expect("a constant joins any value");
    assert_eq!(negated.weights, [u32::MAX, u32::MAX, 0, 0]);
    assert!(quad.combine(Form::constant(7), false).expect("a constant").same_in_every_pixel());
    // Two different per-pixel values have no common form.
    assert_eq!(value.combine(Form::value(4), false), None);
}
