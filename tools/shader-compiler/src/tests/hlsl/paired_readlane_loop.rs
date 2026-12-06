use super::*;

// START + readlane_loop_program() from tools/check_paired_wave64.py, encoded
// with llvm-mc gfx1030 wave64. The scalar loop bound is read from lane 63;
// different console waves need not execute the loop the same number of times.
const LOOP: &[u32] = &[
    0x2c06009f, 0x360000ff, 0x7fffffff, 0x7daa0680, 0xbe8a25c1, 0x36080087, 0x7e1402ff, 0x12345678, 0x7e1602ff,
    0x76543210, 0xbefe040a, 0xbe950380, 0xbf8a0000, 0xbefe04c1, 0x4a080881, 0xbefe040a, 0xd7600014, 0x02017f04,
    0x4a141414, 0x80158115, 0xbf0a9114, 0xbf85fff7, 0xbf8a0000, 0x7e160215, 0xbf810000,
];

// Two interleaved back edges require the block dispatcher rather than nested loops.
const DISPATCH_LOOP: &[u32] =
    &[0xbe940380, 0xbe950380, 0x80148114, 0x80158115, 0xbf0a8314, 0xbf85fffc, 0xbf0a8615, 0xbf85fffb, 0xbf810000];

fn program(group: [u32; 3], words: &[u32]) -> ShaderExtract {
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
        psv_threads: Some(group),
        isa_preamble: [0, group[0], group[1], group[2]],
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

fn ordinary_refusal(shader: &ShaderExtract) -> String {
    let mut ops = disassemble(&shader.isa);
    let before = format!("{ops:?}");
    let why = indexed_lane::lower_constant_reads(compute_group(shader), &mut ops, None, false, true, false)
        .expect_err("the per-thread read cannot prove workgroup convergence");
    assert!(why.contains(": inside non-uniform loop ("), "{why}");
    assert_eq!(format!("{ops:?}"), before, "refusal must be transactional");
    why
}

#[test]
fn readlane_nonuniform_loop_selects_paired_execution_without_relaxing_the_ordinary_proof() {
    for group in [[64, 1, 1], [128, 1, 1], [256, 1, 1], [8, 8, 2]] {
        let shader = program(group, LOOP);
        ordinary_refusal(&shader);
        let explicit = translate_paired_wave64(&shader).expect("paired wave executes a scalar read as one");
        #[cfg(feature = "direct-dxil")]
        for wave32_host in [false, true] {
            let direct = translate_compute_dxil(&shader, wave32_host).expect("standalone paired loop");
            assert_eq!(&direct.bytes, explicit.direct.as_ref().unwrap());
        }
        for translated in [translate(&shader), translate_for_wave32_host(&shader)] {
            let translated = translated.expect("select the proven paired route after ordinary loop refusal");
            assert_eq!(translated.required_wave_size, Some(32));
            assert_eq!(translated.hlsl, explicit.hlsl);
            assert!(translated.hlsl.contains("WaveReadLaneAt(v4__[1], tb_leader - 32u)"), "{}", translated.hlsl);
        }
    }
}

#[test]
fn readlane_loop_fallback_keeps_unproved_widths_and_barrier_placements_refused() {
    let shader = program([128, 1, 1], LOOP);
    let reason = ordinary_refusal(&shader);
    let refused = |shader: ShaderExtract| assert!(!takes_over(&shader, &reason));
    for group in [[32, 1, 1], [96, 1, 1], [0, 1, 1], [2112, 1, 1], [u32::MAX, 64, 2]] {
        refused(program(group, LOOP));
    }
    for (index, value) in [
        (0, 0xbf810000),  // Early termination can make a later group barrier divergent.
        (11, 0xbf880001), // Forward branch bypasses the first barrier.
        (14, 0xbf8a0000), // Group barrier inside the data-dependent loop.
        (21, 0xbf85fff6), // Back edge now includes the first group barrier.
        (21, 0xbf85fffb), // Back edge targets the second word of v_readlane.
        (17, 0x02018104), // Constant lane 64 is outside a console wave.
        (17, 0x02003d04), // Dynamic SGPR selector is not part of this fallback.
        (16, 0xd7600114), // Modified readlane encoding is not proven here.
        (15, 0xbefe030a), // Mixing EXEC widths must not select wave64.
    ] {
        let mut words = LOOP.to_vec();
        words[index] = value;
        refused(program([128, 1, 1], &words));
    }
    let mut narrow = shader.clone();
    narrow.fspx_config = Some([0, 0, 0, 0, 0x100001, 0, 0]);
    refused(narrow);
    let mut pixel = shader;
    pixel.stage = Stage::Pixel;
    refused(pixel);
    assert!(!takes_over(&program([128, 1, 1], LOOP), "descriptor dataflow did not converge"));
}

#[test]
fn paired_loops_keep_a_high_runaway_watchdog() {
    let structured = translate(&program([128, 1, 1], LOOP)).unwrap().hlsl;
    assert!(structured.contains("uint tb_guard = 0u;"), "{structured}");
    assert!(structured.contains(" && ++tb_guard < 16777216u"), "{structured}");
    assert!(!structured.contains("++tb_guard < 65536u"), "valid long paired loops keep running");
}

#[test]
fn paired_dispatch_keeps_a_high_runaway_watchdog() {
    let dispatched = translate_paired_wave64(&program([64, 1, 1], DISPATCH_LOOP)).unwrap().hlsl;
    assert!(dispatched.contains("tb_pc"));
    assert!(dispatched.contains("uint tb_dispatch_guard = 0u;"), "{dispatched}");
    assert!(dispatched.contains(" && tb_dispatch_guard++ < 16777216u"), "{dispatched}");
    assert!(!dispatched.contains("1000000u"), "paired dispatch uses the higher ceiling");
}

#[test]
fn paired_dispatch_from_nonzero_entry_has_its_own_watchdog() {
    let shader = program([64, 1, 1], DISPATCH_LOOP);
    let mut emitter = Emitter::new(&shader, disassemble(&shader.isa));
    emitter.paired = true;
    // A resumed dispatcher may follow structured code with an existing loop counter.
    emitter.body.push_str("uint tb_guard = 9u;\n");
    emitter.emit_body_dispatch(false, 1).unwrap();
    let body = emitter.body;
    assert!(body.contains("uint tb_pc = 1u;"), "{body}");
    assert!(body.contains("uint tb_dispatch_guard = 0u;"), "{body}");
    assert!(body.contains(" && tb_dispatch_guard++ < 16777216u"), "{body}");
    assert_eq!(body.matches("uint tb_guard = ").count(), 1, "do not redeclare the structured counter");
    assert!(!body.contains("tb_guard++"), "do not consume the structured counter");
}

#[test]
fn ordinary_loop_and_dispatch_watchdogs_are_unchanged() {
    let words = [0xbe940380, 0x80148114, 0xbf0a8314, 0xbf85fffd, 0xbf810000];
    let shader = program([64, 1, 1], &words);
    let mut emitter = Emitter::new(&shader, disassemble(&shader.isa));
    emitter.emit_body(false).unwrap();
    // The ordinary limit, as a skip-flag guard or as a structured loop's bound.
    assert!(
        emitter.body.contains(" && ++tb_guard < 65536u") || emitter.body.contains(" == 65536u) break; tb_g"),
        "{}",
        emitter.body
    );
    assert!(!emitter.body.contains("16777216u"));

    let shader = program([64, 1, 1], DISPATCH_LOOP);
    let mut emitter = Emitter::new(&shader, disassemble(&shader.isa));
    emitter.emit_body(false).unwrap();
    // Ordinary interleaved loops keep the ordinary limits: the block
    // dispatcher's, or each structured loop's when they can be structured.
    if emitter.body.contains("tb_pc") {
        assert!(emitter.body.contains("uint tb_pc = 0u; uint tb_guard = 0u;"), "{}", emitter.body);
        let passes = crate::loop_guard::dispatch_cap(Stage::Compute);
        assert!(emitter.body.contains(&format!(" && tb_guard++ < {passes}u")), "{}", emitter.body);
    } else {
        assert!(emitter.body.contains(" == 65536u) break; tb_g"), "{}", emitter.body);
    }
    assert!(!emitter.body.contains("tb_dispatch_guard") && !emitter.body.contains("16777216u"));
}

#[test]
fn paired_readlane_loop_allows_an_early_end_only_after_the_last_group_barrier() {
    let words = [LOOP[..LOOP.len() - 1].as_ref(), &[0xbf850001, 0xbf810000, 0x7e140280, 0xbf810000]].concat();
    let shader = program([128, 1, 1], &words);
    ordinary_refusal(&shader);
    assert_eq!(translate(&shader).expect("all group rendezvous precede the exit").required_wave_size, Some(32));
    let mut later_barrier = words;
    let at = later_barrier.len() - 2;
    later_barrier[at] = 0xbf8a0000;
    let unsafe_shader = program([128, 1, 1], &later_barrier);
    let refusal = ordinary_refusal(&unsafe_shader);
    assert!(!takes_over(&unsafe_shader, &refusal));
    #[cfg(feature = "direct-dxil")]
    for wave32_host in [false, true] {
        assert_eq!(translate_compute_dxil(&unsafe_shader, wave32_host).err(), Some(refusal.clone()));
    }
}
