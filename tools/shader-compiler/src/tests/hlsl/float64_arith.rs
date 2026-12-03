use crate::{ShaderExtract, Stage};

fn vop3(op: u32, vdst: u8, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
    [0xd400_0000 | ((op & 0x3ff) << 16) | u32::from(vdst), (s0 & 511) | ((s1 & 511) << 9) | ((s2 & 511) << 18)]
}

fn translate_compute(words: &[u32]) -> String {
    let mut isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    isa.extend_from_slice(&0xbf81_0000u32.to_le_bytes()); // s_endpgm
    let ex = ShaderExtract {
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        stage: Stage::Compute,
        shader_model: (6, 0),
        required_features: None,
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        fssm: Vec::new(),
        entry: Some("main".into()),
        isa_data: isa.clone(),
        isa,
        isa_offset_in_fssm: 0,
        psv_threads: Some([64, 1, 1]),
        isa_preamble: [0, 64, 1, 1],
        has_input_sig: false,
        has_output_sig: false,
        has_psv0: false,
        has_root_sig: false,
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    };
    crate::hlsl::translate(&ex).expect("FP64 arith shader should translate").hlsl
}

#[test]
fn soft_fp64_arith_and_div_helpers_translate() {
    let mut words = Vec::new();
    // VOP1 f64 unary: v_rcp_f64 v[10:11], v[2:3] (op 47), v_rsq_f64 (49), v_sqrt_f64 (52)
    words.push(0x7e00_0000 | (10 << 17) | (47 << 9) | 258);
    words.push(0x7e00_0000 | (12 << 17) | (49 << 9) | 258);
    words.push(0x7e00_0000 | (14 << 17) | (52 << 9) | 258);
    // VOP3: v_add_f64 (356), v_mul_f64 (357), v_fma_f64 (332)
    words.extend_from_slice(&vop3(356, 16, 258, 260, 0));
    words.extend_from_slice(&vop3(357, 18, 258, 260, 0));
    words.extend_from_slice(&vop3(332, 20, 258, 260, 262));
    // VOP3 div / trig ops with VOP3B sdst = vcc_lo (106 << 8) for div_scale
    let mut ds32 = vop3(365, 22, 258, 259, 260);
    ds32[0] |= 106 << 8;
    words.extend_from_slice(&ds32);
    let mut ds64 = vop3(366, 24, 258, 260, 262);
    ds64[0] |= 106 << 8;
    words.extend_from_slice(&ds64);
    words.extend_from_slice(&vop3(367, 26, 258, 259, 260)); // v_div_fmas_f32
    words.extend_from_slice(&vop3(368, 28, 258, 260, 262)); // v_div_fmas_f64
    words.extend_from_slice(&vop3(351, 30, 258, 259, 260)); // v_div_fixup_f32
    words.extend_from_slice(&vop3(352, 32, 258, 260, 262)); // v_div_fixup_f64
    words.extend_from_slice(&vop3(863, 34, 258, 259, 260)); // v_div_fixup_f16
    words.extend_from_slice(&vop3(372, 36, 258, 260, 0)); // v_trig_preop_f64

    let hlsl = translate_compute(&words);
    assert!(hlsl.contains("tb_f64_rcp("), "{hlsl}");
    assert!(hlsl.contains("tb_f64_rsq("), "{hlsl}");
    assert!(hlsl.contains("tb_f64_sqrt_bits("), "{hlsl}");
    assert!(hlsl.contains("tb_f64_add("), "{hlsl}");
    assert!(hlsl.contains("tb_f64_mul("), "{hlsl}");
    assert!(hlsl.contains("tb_f64_fma("), "{hlsl}");
    assert!(hlsl.contains("tb_div_scale_f32("), "{hlsl}");
    assert!(hlsl.contains("tb_div_scale_f64("), "{hlsl}");
    assert!(hlsl.contains("tb_div_fmas_f32("), "{hlsl}");
    assert!(hlsl.contains("tb_div_fmas_f64("), "{hlsl}");
    assert!(hlsl.contains("tb_div_fixup_f32("), "{hlsl}");
    assert!(hlsl.contains("tb_div_fixup_f64("), "{hlsl}");
    assert!(hlsl.contains("tb_div_fixup_f16("), "{hlsl}");
    assert!(hlsl.contains("tb_trig_preop_f64("), "{hlsl}");
    assert!(hlsl.contains("vcc_lo ="), "{hlsl}");
}

/// DXC's late inlining leaves a vector that is assigned on several paths as a
/// vector merge, which its validator refuses. The unpack helper is inlined
/// into every soft FP64 operation, so it joins two scalars instead.
#[test]
fn unpack_assigns_its_significand_once_from_scalars() {
    let hlsl = translate_compute(&vop3(356, 16, 258, 260, 0)); // v_add_f64
    let start = hlsl.find("void tb_f64_unpack(").expect("the helper is emitted");
    let body = &hlsl[start..start + hlsl[start..].find("\n}\n").expect("the helper ends")];
    assert_eq!(body.matches("sig = ").count(), 1, "{body}");
    assert!(body.contains("sig = uint2(low, high);"), "{body}");
    assert!(!body.contains("return;"), "an early return makes the out vector a merge again: {body}");
}

/// Native RDNA2 execution (tools/native_rdna2/check_translated.py) settled
/// these: V_DIV_FMAS scales by 2^±128 (f64) or 2^±64 (f32) by the exponent of
/// S2, before its one rounding and keeping denormal sources; the fixup forms quiet a NaN
/// source only under MODE.IEEE; V_TRIG_PREOP_F64 flushes a denormal result
/// unless MODE allows f64 output denormals and holds 1,184 bits of 2/pi; a
/// f16 dot product rounds its exact sum once, flushes a denormal S2 and
/// returns the first NaN source quiet.
#[test]
fn division_steps_follow_the_measured_mode_rules() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop3(367, 26, 258, 259, 260)); // v_div_fmas_f32
    words.extend_from_slice(&vop3(368, 28, 258, 260, 262)); // v_div_fmas_f64
    words.extend_from_slice(&vop3(351, 30, 258, 259, 260)); // v_div_fixup_f32
    words.extend_from_slice(&vop3(352, 32, 258, 260, 262)); // v_div_fixup_f64
    words.extend_from_slice(&vop3(863, 34, 258, 259, 260)); // v_div_fixup_f16
    words.extend_from_slice(&vop3(372, 36, 258, 260, 0)); // v_trig_preop_f64
    words.push(0x0400_0000 | (3 << 17) | (2 << 9) | 257); // v_dot2c_f32_f16 v3, v1, v2
    let hlsl = translate_compute(&words);
    assert!(hlsl.contains("tb_f64_fma_scaled(s0, s1, s2, k, mode | 0x40u)"), "{hlsl}");
    assert!(hlsl.contains(">= 1024u ? 128 : -128"), "{hlsl}");
    assert!(hlsl.contains(">= 128u ? 64 : -64) : 0;\n    return tb_f32_fma_scaled(s0, s1, s2, k, mode);"), "{hlsl}");
    assert!(!hlsl.contains("precise float r = mad("), "{hlsl}");
    assert!(!hlsl.contains("tb_f64_ldexp(r, 64, mode)"), "{hlsl}");
    assert!(hlsl.contains("tb_div_fixup_f32(v2, v3, v4, 0xc0u)"), "{hlsl}");
    assert!(hlsl.contains("((v4) & 0xffffu), 0xc0u)"), "{hlsl}");
    assert!(hlsl.contains("tb_div_fixup_f64(uint2(v2, v3), uint2(v4, v5), uint2(v6, v7), 0xc0u)"), "{hlsl}");
    assert!(hlsl.contains("uint quiet = (mode & 0x200u) != 0u ? 0x400000u : 0u;"), "{hlsl}");
    assert!(hlsl.contains("uint quiet = (mode & 0x200u) != 0u ? 0x200u : 0u;"), "{hlsl}");
    assert!(hlsl.contains("return tb_f64_qnan(s2, mode);"), "{hlsl}");
    assert!(!hlsl.contains("s2 | 0x200u") && !hlsl.contains("s2 | 0x400000u"), "{hlsl}");
    assert!(hlsl.contains("0x40u | (mode & 0x80u)"), "{hlsl}");
    assert!(hlsl.contains("idx < 37u ? tb_two_over_pi[idx] : 0u") && !hlsl.contains("0xfc7b6babu"), "{hlsl}");
    assert!(hlsl.contains("tb_trig_preop_f64(uint2(v2, v3), v4, 0xc0u)"), "{hlsl}");
    assert!(hlsl.contains("return ((h[i] & 0x8000u) << 16) | 0x7fc00000u | ((h[i] & 0x3ffu) << 13);"), "{hlsl}");
    assert!(hlsl.contains("if ((acc & 0x7f800000u) == 0u) acc &= 0x80000000u;"), "{hlsl}");
    assert!(hlsl.contains("return tb_f32_norm128(s, top, tb_u128_add(m, mc), 0x20u);"), "{hlsl}");
    assert!(hlsl.contains("uint tb_f32_norm128("), "{hlsl}");
}

/// V_DIV_SCALE as native execution measured it over every exponent pair:
/// raw exponent fields, out-of-range quotients from a difference of 96 (768)
/// either way, a reciprocal counted denormal from an S1 exponent of 253
/// (2045), the denominator scaled down when both hold, and MODE's denormal
/// bits on sources and result.
#[test]
fn division_scale_follows_the_measured_thresholds() {
    let mut words = Vec::new();
    let mut ds32 = vop3(365, 22, 258, 259, 260);
    ds32[0] |= 106 << 8;
    words.extend_from_slice(&ds32);
    let mut ds64 = vop3(366, 24, 258, 260, 262);
    ds64[0] |= 106 << 8;
    words.extend_from_slice(&ds64);
    let hlsl = translate_compute(&words);
    assert!(hlsl.contains("tb_div_scale_f32(v2, v3, v4, 0xc0u, t"), "{hlsl}");
    assert!(hlsl.contains("tb_div_scale_f64(uint2(v2, v3), uint2(v4, v5), uint2(v6, v7), 0xc0u, t"), "{hlsl}");
    for rule in [
        "int e1 = int((s1 >> 23) & 0xffu), e2 = int((s2 >> 23) & 0xffu), d = e2 - e1;",
        "vccBit = abs(d) >= 96 ? 1u : 0u;",
        "} else if (e1 >= 253 && d <= -96) {",
        "if (s0 == s1) r = tb_f32_scale(s0, -64);",
        "} else if (e2 <= 24) {",
        "return tb_f32_denorm(r, (mode & 0x20u) != 0u);",
        "vccBit = abs(d) >= 768 ? 1u : 0u;",
        "} else if (e1 >= 2045 && d <= -768) {",
        "if (all(s0 == s1)) r = tb_f64_ldexp(s0, -128, 0xc0u);",
        "return tb_f64_out(r, mode);",
    ] {
        assert!(hlsl.contains(rule), "{rule}\n{hlsl}");
    }
    assert!(!hlsl.contains("ne2 - ne1 < -126"), "{hlsl}");
}

/// With f64 output denormals off, native execution keeps a result that
/// rounds up to 2^-1022, flushes every other tiny result to a signed zero
/// under every round mode, and flushes a denormal that an add or fused
/// multiply-add with a zero passes through. Zero times infinity gives the
/// default NaN even when S2 is a NaN.
#[test]
fn f64_arithmetic_flushes_after_rounding() {
    let hlsl = translate_compute(&vop3(332, 20, 258, 260, 262)); // v_fma_f64
    let order = |a: &str, b: &str| hlsl.find(a).zip(hlsl.find(b)).is_some_and(|(x, y)| x < y);
    for rule in [
        "if (E == -1023 && m.z == 0xffffffffu && (m.w & 0x1fffffu) == 0x1fffffu && up0) return uint2(0u, sign | 0x100000u);",
        "            return uint2(0u, sign);\n",
        "if (za) return tb_f64_out(b, mode);",
        "if (za || zb) return k == 0 ? tb_f64_out(c, mode) : tb_f64_norm128(sc, ec + k, addend, mode);",
    ] {
        assert!(hlsl.contains(rule), "{rule}\n{hlsl}");
    }
    assert!(!hlsl.contains("upZero"), "{hlsl}");
    assert!(
        order("if ((ia && zb) || (za && ib)) return uint2(0u, 0xfff80000u);\n    if (nc)", "if (ip && ic)"),
        "{hlsl}"
    );
}

/// V_DIV_FIXUP as native execution measured it under every MODE value: S1
/// and S2 flushed by MODE but not S0, underflow from an exponent difference
/// of -151 (-1076) or less, and an infinite or NaN S0 overflowing, both
/// rounded by MODE.
#[test]
fn division_fixup_follows_the_measured_ranges() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop3(351, 30, 258, 259, 260)); // v_div_fixup_f32
    words.extend_from_slice(&vop3(352, 32, 258, 260, 262)); // v_div_fixup_f64
    words.extend_from_slice(&vop3(863, 34, 258, 259, 260)); // v_div_fixup_f16
    let hlsl = translate_compute(&words);
    for rule in [
        "s1 = tb_f32_denorm(s1, keepIn); s2 = tb_f32_denorm(s2, keepIn);",
        "if (int(e2) - int(e1) <= -151) return sign | (away && (mode & 0x20u) != 0u ? 1u : 0u);",
        "if (((s0 >> 23) & 0xffu) == 0xffu) return sign | (rmode == 0u || away ? 0x7f800000u : 0x7f7fffffu);",
        "if ((s0 & 0x7c00u) == 0x7c00u) return sign | (rmode == 0u || away ? 0x7c00u : 0x7bffu);",
        "s1 = tb_f64_flush(s1, mode); s2 = tb_f64_flush(s2, mode);",
        "if (int(e2) - int(e1) <= -1076) return uint2(away && (mode & 0x80u) != 0u ? 1u : 0u, sign);",
    ] {
        assert!(hlsl.contains(rule), "{rule}\n{hlsl}");
    }
}

/// V_RCP_F64, V_SQRT_F64 and V_RSQ_F64 as native execution measured them: the
/// card ignores MODE's rounding field, so an overflow is an infinity under
/// every round mode. The helpers round to nearest.
#[test]
fn f64_approximations_ignore_the_round_mode() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop3(431, 20, 258, 0, 0)); // v_rcp_f64
    words.extend_from_slice(&vop3(436, 22, 258, 0, 0)); // v_sqrt_f64
    words.extend_from_slice(&vop3(433, 24, 258, 0, 0)); // v_rsq_f64
    let hlsl = translate_compute(&words);
    for helper in [
        "uint2 tb_f64_rcp(uint2 x, uint mode) {\n    mode &= ~0xcu;",
        "uint2 tb_f64_sqrt_bits(uint2 x, uint mode) {\n    mode &= ~0xcu;",
    ] {
        assert!(hlsl.contains(helper), "{helper}\n{hlsl}");
    }
}

fn translate_for_host_f64(words: &[u32]) -> String {
    crate::hlsl::with_host_f64(|| translate_compute(words))
}

/// A host with IEEE-754 doubles adds natively; any other host, and a translation
/// that was not told the host has them, keeps the integer helper.
#[test]
fn native_f64_add_needs_a_host_with_doubles() {
    let add = vop3(356, 16, 258, 260, 0); // v_add_f64 v[16:17], v[2:3], v[4:5]
    let soft = translate_compute(&add);
    assert!(soft.contains("tb_f64_add(uint2(v2, v3), uint2(v4, v5), 0xc0u)"), "{soft}");
    assert!(!soft.contains("asdouble("), "{soft}");
    let native = translate_for_host_f64(&add);
    assert!(native.contains("tb_f64_add_native(uint2(v2, v3), uint2(v4, v5), 0xc0u)"), "{native}");
    assert!(!native.contains("tb_f64_add(uint2("), "{native}");
    for rule in [
        "precise double sum = asdouble(a.x, a.y) + asdouble(b.x, b.y);",
        "r = opposed ? uint2(0u, 0xfff80000u) : r;",
        "r = nb ? tb_f64_qnan(b, mode) : r;",
        "return na ? tb_f64_qnan(a, mode) : r;",
    ] {
        assert!(native.contains(rule), "{rule}\n{native}");
    }
    // Only the add is native: the multiply and fused multiply-add stay exact in integers.
    let mut words = vop3(357, 18, 258, 260, 0).to_vec(); // v_mul_f64
    words.extend_from_slice(&vop3(332, 20, 258, 260, 262)); // v_fma_f64
    let others = translate_for_host_f64(&words);
    assert!(
        others.contains("tb_f64_mul(") && others.contains("tb_f64_fma(") && !others.contains("asdouble("),
        "{others}"
    );
}

/// The native add rounds to nearest even and keeps f64 denormals, so it is used only
/// where every MODE write leaves f64 so; MODE.IEEE and the f32 fields don't matter.
#[test]
fn native_f64_add_only_under_an_ieee_f64_mode() {
    let add = vop3(356, 16, 258, 260, 0);
    let with = |prefix: &[u32]| {
        let mut words = prefix.to_vec();
        words.extend_from_slice(&add);
        translate_for_host_f64(&words)
    };
    for (prefix, native, what) in [
        (&[0xbfa4_0003][..], true, "s_round_mode 3: f32 toward zero, f64 nearest"),
        (&[0xbfa4_0004][..], false, "s_round_mode 4: f64 toward +inf"),
        (&[0xbfa4_000c][..], false, "s_round_mode 12: f64 toward zero"),
        (&[0xbfa5_000c][..], true, "s_denorm_mode 12: f64 denormals kept"),
        (&[0xbfa5_0004][..], false, "s_denorm_mode 4: f64 output denormals flushed"),
        (&[0xbfa5_0008][..], false, "s_denorm_mode 8: f64 input denormals flushed"),
        (&[0xba80_4801, 0x2f3][..], true, "MODE[9:0] = 0x2f3: IEEE, f32 fields"),
        (&[0xba80_4801, 0x1c0][..], true, "MODE[9:0] = 0x1c0: DX10 clamp"),
        (&[0xba80_4801, 0x0c8][..], false, "MODE[9:0] = 0x0c8: f64 toward -inf"),
        (&[0xba80_4801, 0x040][..], false, "MODE[9:0] = 0x040: f64 output denormals flushed"),
        (&[0xba80_0801, 0x3][..], true, "MODE[1:0] = 3"),
        (&[0xba80_0881, 0x0][..], true, "MODE[3:2] = 0: f64 nearest"),
        (&[0xba80_0881, 0x1][..], false, "MODE[3:2] = 1: f64 toward +inf"),
        (&[0xb980_4801][..], false, "MODE[9:0] from s0"),
        (&[0xb980_0a01][..], true, "MODE[9:8] from s0"),
        (&[0xb900_4801][..], true, "s_getreg_b32 only reads MODE"),
    ] {
        let hlsl = with(prefix);
        let expected = if native { "tb_f64_add_native(uint2(v2" } else { "tb_f64_add(uint2(v2" };
        assert!(hlsl.contains(expected), "{what}\n{hlsl}");
    }
}
