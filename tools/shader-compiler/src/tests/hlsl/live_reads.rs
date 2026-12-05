use super::*;
use crate::meta::SigElement;
use crate::{ShaderExtract, Stage};
use tuxbox_dxbc::rdna2::disassemble;

fn program(stage: Stage, words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        stage,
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
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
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

fn live(words: &[u32]) -> Vec<String> {
    let ex = program(Stage::Compute, words);
    Emitter::new(&ex, disassemble(&ex.isa)).live_in()
}

fn has(live: &[String], register: &str) -> bool {
    live.iter().any(|r| r == register)
}

// LLVM gfx1030 encodings. Each instruction is the first to name v2 or s2.
#[test]
fn accumulators_and_partial_writes_read_their_destination() {
    for (words, what) in [
        (&[0x5604_0300][..], "v_fmac_f32 v2, v0, v1"),
        (&[0xd52b_0002, 0x0002_0300], "v_fmac_f32_e64 v2, v0, v1"),
        (&[0x6c04_0300], "v_fmac_f16 v2, v0, v1"),
        (&[0x7804_0300], "v_pk_fmac_f16 v2, v0, v1"),
        (&[0x0404_0300], "v_dot2c_f32_f16 v2, v0, v1"),
        (&[0x1a04_0300], "v_dot4c_i32_i8 v2, v0, v1"),
        (&[0x5604_02fa, 0xff00_b100], "v_fmac_f32_dpp v2, v0, v1 quad_perm:[1,0,3,2]"),
        (&[0x7e04_02f9, 0x0004_1500], "v_mov_b32_sdwa v2, v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE"),
        (&[0xcc21_0002, 0x040e_0300], "v_fma_mixlo_f16 v2, v0, v1, v3"),
        (&[0xd761_0002, 0x0001_0200], "v_writelane_b32 v2, s0, 1"),
        (&[0x7e04_cb00], "v_swap_b32 v2, v0"),
        (&[0xd703_0002, 0x0002_0300], "v_add_nc_u16 v2, v0, v1"),
    ] {
        assert!(has(&live(words), "v2"), "{what}: {:?}", live(words));
    }
    for (words, what) in [
        (&[0xb482_0005][..], "s_cmpk_eq_u32 s2, 5"),
        (&[0xb102_0005], "s_cmovk_i32 s2, 5"),
        (&[0xbe82_0500], "s_cmov_b32 s2, s0"),
        (&[0xbe82_1d00], "s_bitset1_b32 s2, s0"),
        (&[0xb782_0005], "s_addk_i32 s2, 5"),
        (&[0xb802_0005], "s_mulk_i32 s2, 5"),
    ] {
        assert!(has(&live(words), "s2"), "{what}: {:?}", live(words));
    }
    // A 64-bit conditional move or bit set keeps both registers of the pair.
    for words in [&[0xbe82_0600u32][..], &[0xbe82_1c04]] {
        let live = live(words);
        assert!(has(&live, "s2") && has(&live, "s3"), "{live:?}");
    }
}

#[test]
fn full_writes_do_not_read_their_destination() {
    // v_fmac_f32 v2, v0, v1 then v_mov_b32 v2, 0: only the accumulator reads v2.
    assert!(!has(&live(&[0x7e04_0280, 0x5604_0300]), "v2"));
    // v_cvt_pkrtz_f16_f32 v3, v1, v1 writes the whole register.
    assert!(!has(&live(&[0x5e06_0301]), "v3"));
}

#[test]
fn a_lane_read_writes_the_scalar_its_vector_field_names() {
    // v_readlane_b32 s3, v1, 1; v_mov_b32 v4, v3; s_mov_b32 s5, s3
    let live = live(&[0xd760_0003, 0x0001_0301, 0x7e08_0303, 0xbe85_0303]);
    assert!(has(&live, "v3"), "v3 is still the launch value: {live:?}");
    assert!(!has(&live, "s3"), "s3 was written: {live:?}");
    // s_cmpk_eq_u32 s3, 5 compares s3 and writes nothing.
    let compared = super::super::super::emitter::live_reads::written_instead(
        &disassemble(&program(Stage::Compute, &[0xb483_0005]).isa)[0],
    );
    assert_eq!(compared, Some(None));
}

/// A pixel program whose first use of the fragment position is as an
/// accumulator: `v_fmac_f32 v2, K, v1` scales the barycentric J into x, then
/// `v_fmac_f32 v3, v2, v2` adds x*x to y, as an ordered-dither hash does.
#[test]
fn position_read_only_as_an_accumulator_is_supplied() {
    let words = [
        0x5604_02ff,
        0x40b2_d2d8, // v_fmac_f32 v2, 0x40b2d2d8, v1
        0x5606_0502, // v_fmac_f32 v3, v2, v2
        0xf800_180f,
        0x0303_0203, // exp mrt0 v3, v2, v3, v3 done vm
        0xbf81_0000, // s_endpgm
    ];
    let mut ex = program(Stage::Pixel, &words);
    // SPI_PS_INPUT_ENA: PERSP_CENTER (v0, v1), POS_X (v2), POS_Y (v3).
    let mut fssm = vec![0u8; 0x250];
    fssm[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    fssm[0x248..0x24c].copy_from_slice(&0x302u32.to_le_bytes());
    ex.fssm = fssm;
    ex.psv_threads = None;
    let element = |name: &str, sysval, register, rw_mask| SigElement {
        interpolation: None,
        name: name.into(),
        index: 0,
        sysval,
        comp_type: 3,
        register,
        mask: 15,
        rw_mask,
    };
    ex.input_sig = vec![element("SV_Position", 1, 0, 3)];
    ex.output_sig = vec![element("SV_Target", 64, 0, 15)];
    ex.has_input_sig = true;
    ex.has_output_sig = true;
    let hlsl = crate::hlsl::translate(&ex).expect("translates").hlsl;
    assert!(hlsl.contains("v2 = asuint(i.i0.x);"), "{hlsl}");
    assert!(hlsl.contains("v3 = asuint(i.i0.y);"), "{hlsl}");
    // With only the barycentrics enabled the rasterizer puts no position in
    // v2 or v3, whatever the signature says.
    ex.fssm[0x248..0x24c].copy_from_slice(&0x2u32.to_le_bytes());
    ex.input_sig = vec![element("SV_Position", 1, 0, 0)];
    let hlsl = crate::hlsl::translate(&ex).expect("translates").hlsl;
    assert!(!hlsl.contains("asuint(i.i0") && !hlsl.contains("1.0 / i.i0"), "{hlsl}");
}

#[test]
fn a_comparison_and_a_carry_write_both_registers_of_their_pair() {
    // v_cmp_eq_u32_e64 s[36:37], v0, v1; v_add_co_u32 v2, s[38:39], v0, v1;
    // s_mov_b32 s0, s37; s_mov_b32 s1, s39
    let pairs = live(&[0xd4c2_0024, 0x0002_0300, 0xd70f_2602, 0x0002_0300, 0xbe80_0325, 0xbe81_0327]);
    assert!(!has(&pairs, "s37") && !has(&pairs, "s39"), "{pairs:?}");
}
