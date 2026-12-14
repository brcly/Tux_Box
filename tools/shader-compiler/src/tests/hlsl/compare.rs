use super::super::translate_valu_probe;

#[test]
fn wave32_comparisons_and_carry_leave_the_next_scalar_intact() {
    // v_cmp_gt_u32 s3,v0,v1 witnesses wave32. The following comparison
    // and add-with-carry use even destinations in that same program.
    let words = [0xd4c40003, 0x02020300, 0xd4c40022, 0x02020300, 0xd70f0200, 0x02020300];
    let narrow = translate_valu_probe(&words, 2).unwrap();
    for assignment in ["s4 = 0u;", "s35 = 0u;", "s3 = 0u;"] {
        assert!(!narrow.lines().any(|line| line.trim() == assignment));
    }
    // Even-only masks retain the existing high word when width is unknown.
    let wide = translate_valu_probe(&words[2..], 2).unwrap();
    assert!(wide.lines().any(|line| line.trim() == "s35 = 0u;"));
    assert!(wide.lines().any(|line| line.trim() == "s3 = 0u;"));
}

/// `v_cmp_lt_f32_e32 vcc_lo, src0, v1`.
fn lt_with(src0: u32) -> u32 {
    0x7c00_0000 | (1 << 17) | (1 << 9) | src0
}

#[test]
fn a_compare_with_a_normal_constant_is_a_host_compare() {
    // A literal 1.5: no denormal can order differently from a zero against it.
    let hlsl = translate_valu_probe(&[lt_with(255), 0x3fc0_0000], 2).unwrap();
    assert!(!hlsl.contains("tb_float_relation(uint2("), "{hlsl}");
    // Above 1.5 is the bits from just past it to infinity, which hold no NaN.
    assert!(hlsl.contains("(((v1) - 0x3fc00001u) < 0x3fc00000u)"), "{hlsl}");
}

#[test]
fn a_compare_with_zero_is_a_range_of_bits_in_the_denormal_mode() {
    // Inline 0 in the default mode, which flushes: above zero is from the
    // smallest normal to infinity.
    let hlsl = translate_valu_probe(&[lt_with(128)], 2).unwrap();
    assert!(!hlsl.contains("tb_float_relation(uint2("), "{hlsl}");
    assert!(hlsl.contains("(((v1) - 0x800000u) <= 0x7f000000u)"), "{hlsl}");
}

#[test]
fn a_compare_with_a_denormal_or_nan_constant_keeps_the_general_form() {
    for literal in [0x0000_0001, 0x7fc0_0000] {
        let hlsl = translate_valu_probe(&[lt_with(255), literal], 2).unwrap();
        assert!(hlsl.contains("tb_float_relation(uint2("), "{literal:#x}: {hlsl}");
    }
}
