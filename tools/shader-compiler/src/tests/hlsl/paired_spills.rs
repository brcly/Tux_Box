use super::*;

// START + spill_loop_program() from tools/check_paired_wave64.py, encoded with llvm-mc
// gfx1030 wave64: lanes leave the loop at different times, lanes 0 and 32 are read in
// every iteration, and EXEC and a running sum are spilled to lanes of v20.
const SPILL_LOOP: &[u32] = &[
    0x2c06009f, 0x360000ff, 0x7fffffff, 0x7daa0680, 0xbe8a047e, 0xd7610014, 0x0001000a, 0xd7610014, 0x00017e0b,
    0xd7610014, 0x000142ff, 0x00012345, 0xbefe04c1, 0x36080087, 0x7e0a0289, 0x7e140280, 0xbefe040a, 0xbe950380,
    0xbe8c25c1, 0x4a080881, 0xbefe040c, 0xd7600016, 0x00014104, 0xd7600017, 0x00010104, 0xd760000a, 0x00014314,
    0x800a160a, 0xd7610014, 0x0001420a, 0x4a141417, 0x7d820b04, 0x87fe6a7e, 0x80158115, 0xbf0a9116, 0xbf85ffee,
    0xd7600014, 0x00014314, 0xd760000a, 0x00010114, 0xd760000b, 0x00017f14, 0xbefe040a, 0x8f188d14, 0x8019ff14,
    0x40300000, 0x7e161e18, 0xbf810000,
];

fn program(words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    ShaderExtract {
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
        has_psv0: true,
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

/// The program as the paired translation reads it.
fn lowered(words: &[u32]) -> Vec<Insn> {
    let mut insns = disassemble(&program(words).isa);
    lower_scalar_spills(&mut insns);
    insns
}

fn accesses(insns: &[Insn]) -> usize {
    insns.iter().filter(|i| matches!(i.mnemonic.as_str(), "v_readlane_b32" | "v_writelane_b32")).count()
}

#[test]
fn a_loop_of_lane_reads_that_spills_scalars_runs_as_a_paired_wave() {
    let shader = program(SPILL_LOOP);
    // The host flag only selects the direct comparison.
    #[cfg_attr(not(feature = "direct-dxil"), expect(unused_variables))]
    for (wave32_host, translated) in [(false, translate(&shader)), (true, translate_for_wave32_host(&shader))] {
        let translated = translated.expect("a spill reads and writes one scalar of the wave");
        assert_eq!(translated.required_wave_size, Some(32));
        #[cfg(feature = "direct-dxil")]
        {
            let dxil = translate_compute_dxil(&shader, wave32_host).expect("standalone paired scalar spills");
            assert_eq!(&dxil.bytes, translated.direct.as_ref().unwrap());
        }
        let hlsl = translated.hlsl;
        assert!(hlsl.contains("WaveReadLaneAt(v4__[1], tb_leader - 32u)"), "{hlsl}");
        // The spilled scalars live in three registers of their own.
        assert!(
            ["tb_s10000 = s10;", "tb_s10001 = s11;", "tb_s10002 = 0x12345u;", "s20 = tb_s10002;"]
                .iter()
                .all(|l| hlsl.contains(l)),
            "{hlsl}"
        );
        assert!(hlsl.contains("tb_s10000 = 0u, tb_s10001 = 0u, tb_s10002 = 0u") && !hlsl.contains("v20__"), "{hlsl}");
        // The double of two scalars is one value for the wave.
        assert!(hlsl.contains("tb_f64_to_f32(uint2(s24, s25), "), "{hlsl}");
    }
}

#[test]
fn a_lane_write_must_be_the_documented_one() {
    let reason =
        "v_readlane_b32 at 0x54: inside non-uniform loop (0x48..=0x8c); barrier/wave read cannot be proven convergent";
    assert!(takes_over(&program(SPILL_LOOP), reason));
    for (index, value) in [
        (6, 0x0000140a), // The lane is s10, not a constant.
        (6, 0x0001800a), // Lane 64 does not exist.
        (6, 0x00010104), // The value is a vector register.
        (5, 0xd7610114), // Modified encoding.
        (6, 0x2001000a), // Negated source.
    ] {
        let mut words = SPILL_LOOP.to_vec();
        words[index] = value;
        assert!(!takes_over(&program(&words), reason), "word {index} = {value:#x}");
    }
}

// s_load_dwordx4 s[8:11], s[2:3], 0x0; spill it to v20; s_load_dwordx4 s[8:11], s[2:3], 0x40;
// s_buffer_load_dword s20, s[8:11], 0x0; restore s[8:11]; s_buffer_load_dword s21, s[8:11], 0x4
const SPILLED_DESCRIPTOR: &[u32] = &[
    0xf4080201, 0xfa000000, 0xd7610014, 0x00010008, 0xd7610014, 0x00010209, 0xd7610014, 0x0001040a, 0xd7610014,
    0x0001060b, 0xf4080201, 0xfa000040, 0xf4200504, 0xfa000000, 0xd7600008, 0x00010114, 0xd7600009, 0x00010314,
    0xd760000a, 0x00010514, 0xd760000b, 0x00010714, 0xf4200544, 0xfa000004, 0x7e140214, 0x7e160215, 0xbf810000,
];

#[test]
fn a_restored_descriptor_names_the_buffer_that_was_spilled() {
    let hlsl = translate_paired(&program(SPILLED_DESCRIPTOR), true).unwrap().hlsl;
    assert!(hlsl.contains("s20 = cb2[0].x;") && hlsl.contains("s21 = cb0[0].y;"), "{hlsl}");
}

#[test]
fn a_lane_read_over_a_descriptor_leaves_no_buffer_behind() {
    // v_writelane_b32 v20, s4, 0; s_load_dwordx4 s[8:11], s[2:3], 0x0; v_readlane_b32 of v1
    // into each of s8 to s11; s_buffer_load_dword s20, s[8:11], 0x0
    let refused = translate_paired(
        &program(&[
            0xd7610014, 0x00010004, 0xf4080201, 0xfa000000, 0xd7600008, 0x00010101, 0xd7600009, 0x00010301, 0xd760000a,
            0x00010501, 0xd760000b, 0x00010701, 0xf4200504, 0xfa000000, 0x7e140214, 0xbf810000,
        ]),
        true,
    )
    .map(|t| t.hlsl)
    .expect_err("s8 no longer holds a descriptor");
    assert!(refused.contains("base s8 is not a buffer descriptor"), "{refused}");
}

#[test]
fn a_register_anything_else_touches_stays_a_vector() {
    // s_mov_b32 s4, 7; v_writelane_b32 v20, s4, 63; BODY; v_readlane_b32 s20, v20, 63
    let with = |body: &[u32]| {
        [&[0xbe840387, 0xd7610014, 0x00017e04][..], body, &[0xd7600014, 0x00017f14, 0x7e140214, 0xbf810000]].concat()
    };
    assert_eq!(accesses(&lowered(&with(&[0x7e180301]))), 0); // v_mov_b32 v12, v1
    for body in [
        &[0x7e180314][..],         // v_mov_b32 v12, v20
        &[0x7e280301],             // v_mov_b32 v20, v1
        &[0x7e1802fa, 0xff011114], // v_mov_b32_dpp v12, v20 row_shr:1
        &[0x7e1802e9, 0xde54c114], // v_mov_b32 v12, v20 dpp8
        &[0x7e1802f9, 0x00051614], // v_mov_b32_sdwa v12, v20
        &[0xd5640013, 0x00020902], // v_add_f64 v[19:20], v[2:3], v[4:5]
        &[0x7e181f13],             // v_cvt_f32_f64 v12, v[19:20]
        &[0xd9dc0100, 0x11000001], // ds_read2_b64 v[17:20], v1
        &[0xd7600005, 0x00017d14], // v_readlane_b32 s5, v20, 62, which nothing wrote
        &[0xd7600005, 0x00000914], // v_readlane_b32 s5, v20, s4
    ] {
        let words = with(body);
        assert_eq!(accesses(&lowered(&words)), accesses(&disassemble(&program(&words).isa)), "{body:x?}");
    }
    // A program that spills nothing is left as it was decoded.
    let plain = [0xd7600014, 0x00017f01, 0xbf810000];
    assert_eq!(format!("{:?}", lowered(&plain)), format!("{:?}", disassemble(&program(&plain).isa)));
}
