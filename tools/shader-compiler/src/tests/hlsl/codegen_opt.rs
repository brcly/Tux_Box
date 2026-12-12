use super::*;

fn compute_shader(words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        flat_inputs: Vec::new(),
        half_inputs: Vec::new(),
        flat_outputs: Vec::new(),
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
        psv_threads: None,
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
    }
}

fn translate_compute(words: &[u32]) -> Result<String, String> {
    let mut ex = compute_shader(words);
    ex.psv_threads = Some([64, 1, 1]);
    translate(&ex).map(|t| t.hlsl)
}

#[test]
fn branchless_shift64_and_readfirstlane() {
    // v_lshlrev_b64 v[2:3], 4, v[0:1] (VOP3 op=0x2ff, vdst=2, src0=0x84(4), src1=0x100(v0))
    let hlsl = translate_compute(&[0xd6ff_0002, 0x0002_0084, 0xbf81_0000]).unwrap();
    assert!(hlsl.contains("(v0 << 4u)"), "{hlsl}");
    assert!(hlsl.contains("((v1 << 4u) | (v0 >> 28u))"), "{hlsl}");

    // v_readfirstlane_b32 s2, v1 uses branchless select on the ballot lane.
    let w64_hlsl = translate_compute(&[0x7e04_0501, 0xbf81_0000]).unwrap();
    assert!(w64_hlsl.contains("WaveReadLaneAt(v1, select(t0 == 0xffffffffu, 0u, t0))"), "{w64_hlsl}");

    // resolve_wave32 v_readfirstlane_b32 s2, v1 uses branchless select on exec_lo.
    let mut ex = compute_shader(&[0x7e04_0501, 0xbf81_0000]);
    ex.psv_threads = Some([32, 1, 1]);
    ex.isa_preamble = [0, 32, 1, 1];
    let insns = crate::rdna2::disassemble(&ex.isa);
    let mut em = Emitter::new(&ex, insns);
    em.resolve_wave32 = true;
    em.emit_body(false).unwrap();
    assert!(
        em.body.contains("WaveReadLaneAt(v1, select(exec_lo == 0u, 0u, uint(firstbitlow(exec_lo))))"),
        "{}",
        em.body
    );
}

#[test]
fn legacy_mul_specializes_constants_dyadic_literals_and_dead_exec_hi() {
    assert_eq!(f32_literal(0x0000_0000), "0.0f");
    assert_eq!(f32_literal(0x8000_0000), "asfloat(0x80000000u)");
    assert_eq!(f32_literal(0x3f80_0000), "1.0f");
    assert_eq!(f32_literal(0xbf00_0000), "(-0.5f)");
    assert_eq!(f32_literal(0x3e2aaaab), "asfloat(0x3e2aaaabu)");

    let words: &[u32] = &[
        0x0e04_00f0, // v_mul_legacy_f32 v2, 0.5, v0
        0x0e06_0080, // v_mul_legacy_f32 v3, 0, v0
        0x7da4_0300, // v_cmpx_eq_u32 v0, v1
        0xbe80_0385, // s_mov_b32 s0, 5
        0xbe84_0380, // s_mov_b32 s4, 0
        0xbe85_0380, // s_mov_b32 s5, 0
        0xbe84_1e00, // s_bitset1_b64 s[4:5], s0
        0xbf81_0000, // s_endpgm
    ];
    let hlsl = translate_compute(words).unwrap();
    assert!(hlsl.contains("tb_mullc(asfloat(v0), 0.5f)"), "{hlsl}");
    assert!(hlsl.contains("asuint(0.0f)"), "{hlsl}");
    assert!(!hlsl.contains("exec_hi = 0u;"), "{hlsl}");
    assert!(hlsl.contains("select(tb_bit0i < 32u, 1u << (tb_bit0i & 31u), 0u)"), "{hlsl}");
}

#[test]
fn const_fold_vector_shifts_and_bfe() {
    let words: &[u32] = &[
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x3406_0080, // v_lshlrev_b32 v3, 0, v0 (identity)
        0xd548_0004,
        0x0229_1501, // v_bfe_u32 v4, v1, 10, 10
        0xd549_000b,
        0x021d_0701, // v_bfe_i32 v11, v1, 3, 7
        0xbf81_0000, // s_endpgm
    ];
    let hlsl = translate_compute(words).unwrap();
    assert!(hlsl.contains("(v0 << 2u)"), "{hlsl}");
    assert!(hlsl.contains("v3 = v0;"), "{hlsl}");
    assert!(hlsl.contains("((v1 >> 10u) & 0x3ffu)"), "{hlsl}");
    assert!(hlsl.contains("asuint(asint((v1) << 22u) >> 25u)"), "{hlsl}");
}

#[test]
fn elide_null_writes_in_wv_and_ws() {
    let ex = compute_shader(&[0xbf81_0000]);
    let mut em = Emitter::new(&ex, Vec::new());
    em.wv(&Opnd::Null, "123u").unwrap();
    em.ws(&Opnd::Null, "456u").unwrap();
    assert!(em.body.is_empty(), "{}", em.body);
}

#[test]
fn structured_buffer_stride_specialization() {
    let ex = compute_shader(&[0xbf81_0000]);
    let mut em = Emitter::new(&ex, Vec::new());
    em.sbuf.insert((false, 0), 1);
    em.sbuf.insert((false, 1), 4);
    em.sbuf.insert((false, 2), 3);
    em.reflected_strides.insert((false, 2));
    for slot in 0..=2 {
        em.sbuf_flat.insert((false, slot));
    }
    let decls = em.resource_decls().unwrap();
    assert!(!decls.contains("GetDimensions"), "{decls}");
    assert!(decls.contains("uint tb_sbw_sbuf0(uint off) { return sbuf0[off >> 2].w[0]; }"), "{decls}");
    assert!(decls.contains("uint tb_sbw_sbuf1(uint off) { return sbuf1[off >> 4u].w[(off >> 2) & 0x3u]; }"), "{decls}");
    assert!(
        decls.contains("uint tb_sbw_sbuf2(uint off) { uint e = off / 12u; return sbuf2[e].w[(off - e * 12u) >> 2]; }"),
        "{decls}"
    );
}

#[test]
fn compact_select_omits_redundant_uint_cast() {
    let body = "    if (exec_lo & 1u) v1 = asuint(1.0 * asfloat(v2));\n    if (exec_lo & 1u) v4 = v1;\n    if (exec_lo & 1u) v5 = (v1 + 1u);\n";
    let out = exec_group::predicate(body);
    assert!(out.contains("v1 = select((exec_lo & 1u) != 0u, asuint(1.0 * asfloat(v2)), v1);"), "{out}");
    assert!(out.contains("v4 = select((exec_lo & 1u) != 0u, v1, v4);"), "{out}");
    assert!(out.contains("v5 = select((exec_lo & 1u) != 0u, (uint)((v1 + 1u)), v5);"), "{out}");
}
