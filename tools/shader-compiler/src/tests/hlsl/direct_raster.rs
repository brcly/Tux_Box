//! A raster export may consume only values established for this invocation.
use super::*;

fn pixel(words: &[u32]) -> ShaderExtract {
    let mut ex = pixel_wave_test_extract();
    ex.has_output_sig = true;
    ex.output_sig.push(crate::meta::SigElement {
        interpolation: None,
        name: "SV_Target".into(),
        index: 0,
        sysval: 64,
        comp_type: 1,
        register: 0,
        mask: 1,
        rw_mask: 1,
    });
    ex.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    ex
}

#[test]
fn export_needs_a_written_or_bound_source() {
    let export_and_end = [0xf800_1801, 0, 0xbf81_0000];
    let mut words = vec![0x7e00_0297]; // v_mov_b32 v0, 23
    words.extend(export_and_end);
    translate_dxil(&pixel(&words), false).unwrap();
    let error = translate_dxil(&pixel(&export_and_end), false).err().unwrap();
    assert!(error.contains("unbound raster operand"), "{error}");
}

#[test]
fn interpolation_requires_both_halves_and_the_original_weights() {
    let mut ex = pixel(&[]);
    ex.fssm.resize(0x24c, 0);
    ex.fssm[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    ex.fssm[0x248] = 2; // Enable only perspective-center barycentrics.
    ex.input_sig.push(crate::meta::SigElement {
        interpolation: None,
        name: "TEXCOORD".into(),
        index: 0,
        sysval: 0,
        comp_type: 3,
        register: 0,
        mask: 1,
        rw_mask: 1,
    });
    let lower = |words: &[u32]| {
        let mut trial = ex.clone();
        trial.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        translate_dxil(&trial, false)
    };
    // P1/P2 write v4 from attr0.x, then export v4.
    let pair = [0xc810_0000, 0xc811_0001, 0xf800_1801, 4, 0xbf81_0000];
    assert!(lower(&pair).is_ok());
    for words in [pair[1..].to_vec(), [&[0x7e00_0280][..], &pair].concat()] {
        let error = lower(&words).err().unwrap();
        assert!(error.contains("perspective-center pair"), "{error}");
    }
}

#[test]
fn half_interpolation_exposes_only_the_defined_bits() {
    let mut ex = pixel(&[]);
    ex.fssm.resize(0x24c, 0);
    ex.fssm[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    ex.fssm[0x248] = 2;
    ex.input_sig.push(crate::meta::SigElement {
        interpolation: None,
        name: "TEXCOORD".into(),
        index: 0,
        sysval: 0,
        comp_type: 6,
        register: 8,
        mask: 3,
        rw_mask: 3,
    });
    ex.half_inputs.push((8, 3));
    let lower = |p1_dst: u32, p2_src: u32, tail: &[u32]| {
        let mut trial = ex.clone();
        // Interpolate attr0.x low into v5, using the P1 destination as its partial.
        let pair = [0xd742_0000 | p1_dst, 0x0202_0000, 0xd75a_0005, p2_src];
        trial.isa = pair.iter().chain(tail).flat_map(|word| word.to_le_bytes()).collect();
        translate_dxil(&trial, false)
    };
    let convert_export = [0x7e0a_1705, 0xf800_1801, 5, 0xbf81_0000];
    for (partial, source) in [(5, 0x0416_0200), (9, 0x0426_0200)] {
        assert!(lower(partial, source, &convert_export).is_ok());
        // Both an aliased P1 result and a fresh P2 destination have an unknown upper half.
        assert!(lower(partial, source, &convert_export[1..]).is_err());
    }
    // SDWA can consume a low-half result directly. Its high half is still undefined.
    for (control, accepted) in [(0x0004_0605, true), (0x0005_0605, false)] {
        let code = [0x7e0a_16f9, control, 0xf800_1801, 5, 0xbf81_0000];
        assert_eq!(lower(9, 0x0426_0200, &code).is_ok(), accepted);
    }
    // A delayed pack and mixed-precision FMA can read the defined low half.
    // A full-width read or a high-half select still requires the whole word.
    for (first, second, accepted) in [
        (0xd711_0005, 0x0002_0b05, true),
        (0xd711_1005, 0x0002_0b05, false),
        (0xcc20_0005, 0x1a02_0b05, true),
        (0xcc20_0005, 0x1202_0b05, false),
        (0xcc20_0805, 0x1a02_0b05, false),
    ] {
        let code = [&[first, second], &convert_export[1..]].concat();
        assert_eq!(lower(9, 0x0426_0200, &code).is_ok(), accepted, "{first:x} {second:x}");
    }
    // Issue two halves of one attribute before retiring either partial.
    let interleaved = [
        0xba80_0881,
        3,
        0xd742_0009,
        0x0202_0000,
        0xd742_000a,
        0x0202_0100,
        0xd75a_0006,
        0x042a_0300,
        0xd75a_0005,
        0x0426_0200,
    ];
    let scheduled = |code: &[u32]| {
        let mut trial = ex.clone();
        trial.isa = code.iter().chain(&convert_export).flat_map(|word| word.to_le_bytes()).collect();
        translate_dxil(&trial, false)
    };
    scheduled(&interleaved).unwrap();
    for conflicting_dst in [1, 9] {
        let mut bad = interleaved;
        bad[6] = 0xd75a_0000 | conflicting_dst;
        assert!(scheduled(&bad).is_err());
    }
    // Mismatched attribute halves, partial registers and barycentric weights.
    for source in [0x0426_0300, 0x0416_0200, 0x0426_0000] {
        assert!(lower(9, source, &convert_export).is_err());
    }
}

#[test]
fn pixel_sampling_does_not_require_a_compute_group() {
    // An implicit-LOD sample in a pixel shader has raster quads even without PSV thread counts.
    let mut ex = pixel(&[0xf080_0108, 0x00a1_0704, 0xf800_1801, 7, 0xbf81_0000]);
    ex.psv_threads = None;
    let em = Emitter::new(&ex, crate::rdna2::disassemble(&ex.isa));
    let reason = direct::lower_raster(&em).unwrap_err();
    assert!(reason.contains("image_sample"), "{reason}");
}

#[test]
fn pixel_quad_requires_intact_masks_and_defined_helper_values() {
    let save = 0xbe88_047e; // s_mov_b64 s[8:9], exec
    let enter = 0xbefe_0a7e;
    let restore = 0xbefe_0408;
    let set = 0x7e00_0297; // v_mov_b32 v0, 23
    let export = [0xf800_1801, 0, 0xbf81_0000];
    let translate = |prefix: &[u32]| translate_dxil(&pixel(&[prefix, &export].concat()), false);
    assert!(translate(&[save, enter, set, 0x87fe_087e]).is_ok()); // Restore by intersection.
    for clobber in [0xbe88_0380, 0xbe89_0380] {
        // s_mov_b32 s8/s9, 0
        assert!(translate(&[save, enter, set, clobber, restore]).is_err());
    }
    // Saved masks may be used for EXEC but do not contain a uniform integer per pixel.
    assert!(translate(&[save, enter, 0x7e00_0208]).is_err());
    // A write on covered pixels alone cannot initialize the helpers.
    assert!(translate(&[save, set, enter, 0x7e00_02fa, 0xff0c_b100, restore]).is_err());
    // A low-word write could leave half of a wide guest wave unexpanded.
    assert!(translate(&[save, 0xbefe_097e, set, restore]).is_err());
    // A stable terminal VM now supplies coverage, including a final WQM expansion.
    let selected = [save, enter, set, 0x7d84_0080, 0x87fe_6a7e];
    assert!(translate(&selected).is_ok());
    assert!(translate(&[&selected[..], &[enter]].concat()).is_ok());
}

#[test]
fn killed_pixels_can_supply_whole_quad_neighbors_before_the_final_export() {
    // Save entry coverage, compute in WQM, then form a second WQM region from the survivors.
    let words = [
        0xbe84_047e,
        0xbefe_0a7e,
        0x7e04_0281,
        0xbe80_047e,
        0x7da4_0480,
        0x8a84_7e04,
        0xbf84_0008,
        0xbe8a_0a04,
        0x87fe_0a00,
        0x7e08_02fa,
        0xff0c_b102,
        0x87fe_047e,
        0xf800_1801,
        4,
        0xbf81_0000,
        0xbefe_0404,
        0xf800_1890,
        0,
        0xbf81_0000,
    ];
    translate_dxil(&pixel(&words), false).unwrap();
}

#[test]
fn uncovered_helpers_cannot_read_pre_kill_vectors() {
    // Both masks have nonempty survivor quads. Only intersecting with entry
    // coverage guarantees v8 was written for every lane that reads it.
    for (restore, accepted) in [(0x87fe_0a00, true), (0xbefe_040a, false)] {
        let words = [
            0xbe84_047e,
            0xbe80_047e,
            0x7e10_0297,
            0x7da4_1080,
            0x8a84_7e04,
            0xbf84_0007,
            0xbe8a_0a04,
            restore,
            0x4a0e_1087,
            0xbefe_0404,
            0xf800_1801,
            7,
            0xbf81_0000,
            0xbefe_0404,
            0xf800_1890,
            0,
            0xbf81_0000,
        ];
        let result = translate_dxil(&pixel(&words), false);
        if accepted {
            result.unwrap();
        } else {
            let error = result.err().unwrap();
            assert!(error.contains("unbound raster operand Vgpr(8)"), "{error}");
        }
    }
}

#[test]
fn wide_scalar_comparisons_require_two_defined_words() {
    let tail = [0xbf12_8006, 0x8506_978b, 0x7e00_0206, 0xf800_1801, 0, 0xbf81_0000];
    let mut words = vec![0xbe86_0380]; // s6 = 0, missing s7
    words.extend(tail);
    assert!(translate_dxil(&pixel(&words), false).err().unwrap().contains("unbound raster operand Sgpr(7)"));
    words.insert(1, 0xbe87_0381);
    translate_dxil(&pixel(&words), false).unwrap();
    words[2] = 0xbf12_8007;
    assert!(translate_dxil(&pixel(&words), false).err().unwrap().contains("numeric pair"));
}

#[test]
fn raster_binary_e64_ops_and_accumulators_have_two_encoded_inputs() {
    // SRC2 is reserved for these instructions. The accumulator is the old destination.
    let words = [0x7e0002f2, 0x7e0202f4, 0xd5070000, 0x00020300, 0xd52b0000, 0x00020300, 0xf8001801, 0, 0xbf810000];
    translate_dxil(&pixel(&words), false).unwrap();
}

#[test]
fn flat_p0_selects_the_constant_parameter() {
    let mut ex = pixel(&[0xc8020002, 0xf8001801, 0, 0xbf810000]);
    ex.input_sig.push(crate::meta::SigElement {
        interpolation: None,
        name: "TEXCOORD".into(),
        index: 0,
        sysval: 0,
        comp_type: 1,
        register: 0,
        mask: 1,
        rw_mask: 1,
    });
    translate_dxil(&ex, false).unwrap();
    // P10 and P20 use other vertices' parameter data.
    ex.isa[0] = 0;
    assert!(translate_dxil(&ex, false).is_err());
}

#[test]
fn scalar_register_comparison_mask_is_only_a_predicate() {
    let mut words = vec![0x7e0402f0, 0xd4030006, 0x0201e102];
    let tail = [0xd5010004, 0x00190280, 0xd76f0004, 0x020d0904, 0xf8001801, 4, 0xbf810000];
    translate_dxil(&pixel(&[&words[..], &tail].concat()), false).unwrap();
    // Overwriting just the high half invalidates the pair.
    words.push(0xbe870380);
    assert!(translate_dxil(&pixel(&[&words[..], &tail].concat()), false).is_err());
    // An SGPR holding the ballot is not an ordinary scalar color value.
    words.pop();
    words.extend([0x7e080206, 0xf8001801, 4, 0xbf810000]);
    assert!(translate_dxil(&pixel(&words), false).is_err());
}

#[test]
fn conditional_vector_arithmetic_preserves_the_skipped_value() {
    let tail = [0xbe800381, 0xbf068000, 0xbf850001, 0x7e080282, 0xf8001801, 4, 0xbf810000];
    let words = [&[0x7e080281][..], &tail].concat();
    translate_dxil(&pixel(&words), false).unwrap();
    // The branch can skip the only write to the exported register.
    assert!(translate_dxil(&pixel(&tail), false).is_err());
}

#[test]
fn scheduled_scalar_condition_selects_a_lane_mask() {
    let cmp = 0xbf06_8181; // s_cmp_eq_u32 1, 1
    let mov = 0xbe82_0397; // s_mov_b32 s2, 23 leaves SCC intact
    let mask = 0x8584_807e; // s_cselect_b64 s[4:5], exec, 0
    let select = [0xd501_0006, 0x0012_0500]; // v_cndmask_b32 v6, v0, v2, s[4:5]
    let end = [0xf800_1801, 6, 0xbf81_0000];
    let start = [0x7e00_0281, 0x7e04_0282];
    let run = |ops: &[u32]| translate_dxil(&pixel(&[&start[..], ops, &select, &end].concat()), false);
    run(&[cmp, mov, mask]).unwrap();
    assert!(run(&[mov, mask]).is_err());
    // s_wqm_b64 overwrites SCC with a wave-wide mask test.
    assert!(run(&[cmp, 0xbefe_0a7e, mask]).is_err());
    // Replacing either word of the selected pair loses the mask.
    assert!(run(&[cmp, mask, 0xbe85_0380]).is_err());
}
