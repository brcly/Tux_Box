use crate::{ShaderExtract, Stage};

fn ds_insn(op: u32, imm: u32, vdst: u8, addr: u8, d0: u8, d1: u8) -> [u32; 2] {
    [
        (0x36 << 26) | ((op & 0xff) << 18) | (imm & 0xffff),
        ((vdst as u32) << 24) | ((d1 as u32) << 16) | ((d0 as u32) << 8) | (addr as u32),
    ]
}

fn compute_extract(words: &[u32]) -> ShaderExtract {
    let mut isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    isa.extend_from_slice(&0xbf81_0000u32.to_le_bytes()); // s_endpgm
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

fn compute_program(words: &[u32]) -> crate::hlsl::Translated {
    crate::hlsl::translate(&compute_extract(words)).expect("DS gap shader should translate")
}

#[test]
fn lds_32bit_d16_multidword_addtid_append_and_permute_translate() {
    let mut words = Vec::new();
    words.extend_from_slice(&ds_insn(222, 0, 0, 1, 4, 0)); // ds_write_b96
    words.extend_from_slice(&ds_insn(254, 0, 8, 1, 0, 0)); // ds_read_b96
    words.extend_from_slice(&ds_insn(255, 0, 12, 1, 0, 0)); // ds_read_b128
    words.extend_from_slice(&ds_insn(79, 0x0201, 0, 1, 4, 6)); // ds_write2st64_b64
    words.extend_from_slice(&ds_insn(160, 4, 0, 1, 4, 0)); // ds_write_b8_d16_hi
    words.extend_from_slice(&ds_insn(162, 4, 8, 1, 0, 0)); // ds_read_u8_d16
    words.extend_from_slice(&ds_insn(163, 4, 8, 1, 0, 0)); // ds_read_u8_d16_hi
    words.extend_from_slice(&ds_insn(164, 4, 8, 1, 0, 0)); // ds_read_i8_d16
    words.extend_from_slice(&ds_insn(165, 4, 8, 1, 0, 0)); // ds_read_i8_d16_hi
    words.extend_from_slice(&ds_insn(176, 8, 0, 0, 4, 0)); // ds_write_addtid_b32
    words.extend_from_slice(&ds_insn(177, 8, 9, 0, 0, 0)); // ds_read_addtid_b32
    words.extend_from_slice(&ds_insn(62, 12, 10, 0, 0, 0)); // ds_append
    words.extend_from_slice(&ds_insn(61, 12, 11, 0, 0, 0)); // ds_consume
    words.extend_from_slice(&ds_insn(1, 0, 0, 1, 4, 0)); // ds_sub_u32
    words.extend_from_slice(&ds_insn(34, 0, 14, 1, 4, 0)); // ds_rsub_rtn_u32
    words.extend_from_slice(&ds_insn(35, 0, 15, 1, 4, 0)); // ds_inc_rtn_u32
    words.extend_from_slice(&ds_insn(36, 0, 16, 1, 4, 0)); // ds_dec_rtn_u32
    words.extend_from_slice(&ds_insn(44, 0, 17, 1, 4, 5)); // ds_mskor_rtn_b32
    words.extend_from_slice(&ds_insn(48, 0, 18, 1, 4, 5)); // ds_cmpst_rtn_b32
    words.extend_from_slice(&ds_insn(49, 0, 19, 1, 4, 5)); // ds_cmpst_rtn_f32
    words.extend_from_slice(&ds_insn(85, 0, 20, 1, 4, 0)); // ds_add_rtn_f32
    words.extend_from_slice(&ds_insn(50, 0, 21, 1, 4, 0)); // ds_min_rtn_f32
    words.extend_from_slice(&ds_insn(51, 0, 22, 1, 4, 0)); // ds_max_rtn_f32
    words.extend_from_slice(&ds_insn(52, 0, 23, 1, 4, 5)); // ds_wrap_rtn_b32
    words.extend_from_slice(&ds_insn(46, 0x0201, 24, 1, 4, 5)); // ds_wrxchg2_rtn_b32
    words.extend_from_slice(&ds_insn(47, 0x0201, 26, 1, 4, 5)); // ds_wrxchg2st64_rtn_b32
    words.extend_from_slice(&ds_insn(178, 0, 28, 1, 4, 0)); // ds_permute_b32

    let out = compute_program(&words);
    assert!(!out.typed_int64_atomics);
    assert_eq!(out.required_wave_size, Some(32));
    assert!(out.hlsl.contains("groupshared uint tb_lds[TB_LDS_WORDS]"));
    assert!(out.hlsl.contains("InterlockedCompareExchange(tb_lds["));
    assert!(out.hlsl.contains("WaveActiveCountBits("));
    assert!(out.hlsl.contains("WaveReadLaneAt("));
    assert!(out.hlsl.contains("tb_min("));
    assert!(out.hlsl.contains("tb_max("));

    // GDS bit (bit 17) must stay refused.
    let gds = ds_insn(1, 0, 0, 1, 4, 0);
    let ex = compute_extract(&[gds[0] | (1 << 17), gds[1]]);
    assert!(crate::hlsl::translate(&ex).is_err());
}

#[test]
fn every_lane_makes_every_read_of_a_forward_permute() {
    let out = compute_program(&ds_insn(178, 0, 28, 1, 4, 0)); // ds_permute_b32
    let line = out.hlsl.lines().find(|line| line.contains("[unroll]") && line.contains("WaveReadLaneAt(")).unwrap();
    // The test of the sender's target differs between lanes, so no read may follow it.
    let (reads, test) = line.split_once("if (").expect("the lanes a value is sent to keep it");
    assert_eq!(reads.matches("WaveReadLaneAt(").count(), 3, "{line}");
    assert!(!test.contains("WaveReadLaneAt("), "{line}");
}

#[test]
fn lds_64bit_atomics_and_waveid_translate() {
    let mut words = Vec::new();
    words.extend_from_slice(&ds_insn(64, 0, 0, 1, 4, 0)); // ds_add_u64
    words.extend_from_slice(&ds_insn(96, 0, 8, 1, 4, 0)); // ds_add_rtn_u64
    words.extend_from_slice(&ds_insn(101, 0, 10, 1, 4, 0)); // ds_min_rtn_i64
    words.extend_from_slice(&ds_insn(113, 0, 12, 1, 4, 6)); // ds_cmpst_rtn_f64
    words.extend_from_slice(&ds_insn(114, 0, 14, 1, 4, 0)); // ds_min_rtn_f64
    words.extend_from_slice(&ds_insn(115, 0, 16, 1, 4, 0)); // ds_max_rtn_f64
    words.extend_from_slice(&ds_insn(111, 0x0201, 18, 1, 4, 6)); // ds_wrxchg2st64_rtn_b64
    words.extend_from_slice(&ds_insn(126, 0, 22, 1, 4, 0)); // ds_condxchg32_rtn_b64
    words.extend_from_slice(&ds_insn(1, 0, 0, 1, 4, 0)); // mixed 32-bit atomic ds_sub_u32
    // s_get_waveid_in_workgroup s12 (SMEM op=42=0x2a, sdst=12 -> 0xc000_0000 | (42<<18) | (12<<6))
    words.extend_from_slice(&[(0x3d << 26) | (42 << 18) | (12 << 6), 0]);

    let out = compute_program(&words);
    assert!(out.typed_int64_atomics);
    assert!(out.hlsl.contains("groupshared uint64_t tb_lds64[TB_LDS_WORDS / 2u];"), "{}", out.hlsl);
    assert!(out.hlsl.contains("tb_f64_min("), "{}", out.hlsl);
    assert!(out.hlsl.contains("tb_f64_max("), "{}", out.hlsl);
    assert!(out.hlsl.contains("WaveGetLaneCount()"), "{}", out.hlsl);
}

/// A layout-6 compute FSSM whose stage descriptor allocates `lds_bytes` of group memory
/// (see `tuxbox_dxbc::fssm::compute_lds_bytes`).
fn fssm_with_lds(lds_bytes: u32) -> Vec<u8> {
    let mut image = 6u64.to_le_bytes().to_vec();
    // Slots 0 to 10 hold no stage (`fssm::ABSENT`); slot 11 points at the compute descriptor.
    image.extend(std::iter::repeat_n(0xdead_beef_dead_beef_u64.to_le_bytes(), 11).flatten());
    image.extend_from_slice(&104u64.to_le_bytes());
    image.resize(104 + 0x50, 0);
    image[104 + 0x4c..104 + 0x50].copy_from_slice(&lds_bytes.to_le_bytes());
    let mut fssm = b"FSSM\x01\x01\0\0".to_vec();
    fssm.extend_from_slice(&(image.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&image);
    fssm
}

fn lds_words_declared(fssm: Vec<u8>) -> String {
    let mut words = Vec::new();
    words.extend_from_slice(&ds_insn(13, 0, 0, 1, 4, 0)); // ds_write_b32
    words.extend_from_slice(&ds_insn(54, 0, 8, 1, 0, 0)); // ds_read_b32
    let mut ex = compute_extract(&words);
    ex.fssm = fssm;
    let out = crate::hlsl::translate(&ex).expect("group memory program should translate");
    out.hlsl.lines().find(|line| line.starts_with("#define TB_LDS_WORDS")).expect("group memory declared").to_owned()
}

#[test]
fn group_memory_is_the_console_allocation_in_its_granules() {
    // 2 KiB is four 512-byte granules; 100 bytes takes one.
    assert_eq!(lds_words_declared(fssm_with_lds(2048)), "#define TB_LDS_WORDS 512u");
    assert_eq!(lds_words_declared(fssm_with_lds(100)), "#define TB_LDS_WORDS 128u");
    assert_eq!(lds_words_declared(fssm_with_lds(32768)), "#define TB_LDS_WORDS 8192u");
    // Without a known allocation the whole 32 KiB stays declared.
    assert_eq!(lds_words_declared(fssm_with_lds(0)), "#define TB_LDS_WORDS 8192u");
    assert_eq!(lds_words_declared(Vec::new()), "#define TB_LDS_WORDS 8192u");
}

#[cfg(feature = "direct-dxil")]
/// Exchange words between the two halves of a 64-lane group. The second
/// exchange overwrites the first tile, so it also needs a read-to-write barrier.
#[test]
fn direct_lds_waits_for_the_gpu_check() {
    use crate::hlsl::{DirectProbe, translate_compute_dxil, with_direct_probe};
    let translate = |wait, prefix: &[u32], guard: &[u32]| {
        let mut words = prefix.to_vec();
        words.extend([
            0x3402_0082,
            0x3a04_00a0,
            0x3404_0482, // v1 = lane * 4, v2 = (lane ^ 32) * 4
            0xd834_0000,
            0x0000_0001, // write v0 to own slot
        ]);
        words.extend_from_slice(guard);
        words.extend([
            wait,
            0xd8d8_0000,
            0x0300_0002, // read opposite slot into v3
            wait,
            0xd834_0000,
            0x0000_0301, // overwrite own slot with v3
            wait,
            0xd8d8_0000,
            0x0400_0002, // read opposite slot into v4
        ]);
        let shader = compute_extract(&words);
        let probe = DirectProbe { outputs: vec![3, 4], stride: 2, ..Default::default() };
        with_direct_probe(probe, || translate_compute_dxil(&shader, false)).unwrap().bytes
    };
    let bytes = translate(0xbf8c_c07f, &[], &[]); // s_waitcnt lgkmcnt(0)
    assert_eq!(bytes, translate(0xbf8a_0000, &[], &[])); // s_barrier at each phase boundary
    assert_eq!(translate(0xbf8c_c17f, &[], &[]), translate(0xbf80_0000, &[], &[])); // lgkmcnt(1) does not drain
    println!("BEGIN_DIRECT");
    // The first program branches over the draining wait after restoring EXEC.
    // The second has overlapping back edges before the exchange starts. The
    // wait following both loops must still publish the LDS writes.
    let restored = [0xbefe_04c1, 0xbf06_8080, 0xbf85_0001];
    let interleaved = [0xbf06_8180, 0xbf80_0000, 0xbf80_0000, 0xbf85_fffd, 0xbf85_fffd];
    let after_loops = translate(0xbf8c_c07f, &interleaved, &[]);
    assert_eq!(after_loops, translate(0xbf8a_0000, &interleaved, &[]));
    for (name, shader) in
        [("exchange", bytes), ("restored", translate(0xbf8c_c07f, &[], &restored)), ("interleaved", after_loops)]
    {
        let hex: String = shader.iter().map(|byte| format!("{byte:02x}")).collect();
        println!("{name} {hex}");
    }
    println!("END_DIRECT");
}
