#[test]
fn comparison_sampler_recovers_opaque_white_border_and_less_equal() {
    // State seen in ProjectScarlett issue #39. No game shader bytes needed.
    let words = [0x30b6, 0xc00000, 0x18500000, 0x80000000];
    assert_eq!(
        super::descriptor(words, 7, 32765, 5, true),
        Some([0x95, 4, 4, 3, 0, 1, 4, 2, 0, 12.0_f32.to_bits(), 7, 32765, 5])
    );
    assert!(super::descriptor(words, 7, 32765, 5, false).is_none());
    for (word, mask) in [(0, 0x8000), (1, 0x0100_0000), (2, 0x10000), (3, 1), (3, 0x40000000)] {
        let mut bad = words;
        bad[word] ^= mask;
        assert!(super::descriptor(bad, 7, 32765, 5, true).is_none());
    }
}

#[test]
fn comparison_sampler_state_is_recovered_at_the_image_site() {
    let mut words = [
        0xb008_30b6u32,
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1850_0000,
        0xbe8b_03ff,
        0x8000_0000,
        0xf0a0_0f08,
        0x0040_0a0a, // image_sample_c
        0xbf81_0000,
    ];
    let classify = |code: &[u32]| {
        let isa: Vec<_> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
        super::sites(&isa, 5)
    };
    let sample = classify(&words).unwrap();
    assert_eq!(sample.descriptors.len(), 1);
    assert_eq!(sample.descriptors[0], [0x95, 4, 4, 3, 0, 1, 4, 2, 0, 12.0_f32.to_bits(), 0, 32765, 5]);
    assert_eq!(sample.sites.get(&28), Some(&0));
    words[7] = 0xf080_0f08; // ordinary image_sample must not receive a comparison sampler
    assert!(classify(&words).is_none());
}

#[test]
fn identical_literal_has_distinct_normal_and_comparison_slots() {
    let words = [
        0xb008_0092u32,
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1450_0000,
        0xbe8b_0380,
        0xf080_0f08,
        0x0040_0a0a, // image_sample
        0xf0a0_0f08,
        0x0040_0a0a, // image_sample_c
        0xbf81_0000,
    ];
    let isa: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let sample = super::sites(&isa, 5).unwrap();
    assert_eq!(sample.descriptors.len(), 2);
    assert_eq!(sample.descriptors[0][0], 0x14);
    assert_eq!(sample.descriptors[1][0], 0x94);
    assert_eq!(sample.sites.get(&24), Some(&0));
    assert_eq!(sample.sites.get(&32), Some(&1));
}

#[test]
fn all_six_logged_literal_states_match_the_same_static_sampler_decoder() {
    // Six distinct states observed in the ProjectScarlett #39 log.
    for (words, compare, filter, aniso) in [
        ([0x30b6, 0xc00000, 0x18500000, 0x80000000], true, 0x95, 1),
        ([0x92, 0xc00000, 0x14500000, 0], false, 0x14, 1),
        ([0, 0xc00000, 0x14000000, 0], false, 0, 1),
        ([0x92, 0xc00000, 0x14000000, 0], false, 0, 1),
        ([0x400, 0xc00000, 0x18f00000, 0], false, 0x55, 4),
        ([0x92, 0xc00000, 0x18500000, 0], false, 0x15, 1),
    ] {
        let sampler = super::descriptor(words, 3, 7, 5, compare).unwrap();
        assert_eq!((sampler[0], sampler[5]), (filter, aniso));
        assert!(super::matches_static(words, &sampler, compare));
        // All state fields (including LODs, compare function, and
        // anisotropy) must match. Register/space are binding identity.
        for index in 0..10 {
            let mut wrong = sampler;
            wrong[index] ^= 1;
            assert!(!super::matches_static(words, &wrong, compare), "field {index}");
        }
        assert!(!super::matches_static(words, &sampler, !compare));
    }
    for border in 0..=2 {
        let words = [0x1b6, 0xc00000, 0x14500000, border << 30];
        let sampler = super::descriptor(words, 0, 0, 0, false).unwrap();
        assert_eq!(sampler[7], border);
        assert!(super::matches_static(words, &sampler, false));
    }
}

#[test]
fn pair_moves_recover_both_words_without_guessing() {
    let mut words = [
        0xb00c_0092u32, // s_movk_i32 s12, 0x92
        0xbe8d_03ff,
        0x00c0_0000, // s_mov_b32 s13, max LOD
        0xbe8e_03ff,
        0x1450_0000, // s_mov_b32 s14, linear
        0xbe8f_0380, // s_mov_b32 s15, zero
        0xbe88_040c, // s_mov_b64 s[8:9], s[12:13]
        0xbe8a_040e, // s_mov_b64 s[10:11], s[14:15]
        0xf080_0f08,
        0x0040_0a0a,
        0xbf81_0000,
    ];
    let classify = |code: &[u32]| {
        let isa: Vec<_> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
        super::sites(&isa, 5)
    };
    let result = classify(&words).unwrap();
    assert_eq!(result.descriptors[0][0], 0x14);
    assert_eq!(result.sites.get(&32), Some(&0));
    words[6] = 0xbe88_040a; // reads uninitialized s[10:11]
    assert!(classify(&words).is_none());
}

#[test]
fn a_loop_backedge_cannot_initialize_a_sampler_at_entry() {
    let words = [
        0xf080_0f08u32,
        0x0040_0a0a, // sample before any initialization
        0xb008_0092,
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1450_0000,
        0xbe8b_0380,
        0xbf82_fff7, // branch back to entry
    ];
    let isa: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert!(super::sites(&isa, 5).is_none());
}

#[test]
fn sampler_words_must_agree_on_every_reachable_loop_path() {
    // s[8:11] describe linear clamped sampling. The preheader skips a
    // conflicting definition of s10 immediately before the loop header.
    let mut words = [
        0xb008_0092u32, // s_movk_i32 s8, 0x92
        0xbe89_03ff,
        0x00c0_0000, // s_mov_b32 s9, max LOD 12
        0xbe8a_03ff,
        0x1450_0000, // s_mov_b32 s10, linear filtering
        0xbe8b_0380, // s_mov_b32 s11, 0
        0xbf82_0002, // s_branch sample
        0xbe8a_03ff,
        0x1400_0000, // unreachable point filtering
        0xf080_0f08,
        0x0040_0a0a, // sample: image_sample ... s[8:11]
        0xbf85_fffd, // s_cbranch_scc1 sample
        0xbf81_0000, // s_endpgm
    ];
    let classify = |code: &[u32]| {
        let isa: Vec<_> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
        super::sites(&isa, 5)
    };
    let sample = classify(&words).unwrap();
    assert_eq!(sample.descriptors.len(), 1);
    assert_eq!(sample.descriptors[0][0], 0x14);
    assert_eq!(sample.descriptors[0][12], 5);
    assert_eq!(sample.sites.get(&36), Some(&0));
    words[6] = 0xbf84_0002; // s_cbranch_scc0 also allows the point filter.
    assert!(classify(&words).is_none());
}

#[test]
fn a_static_sampler_the_root_leaves_out_takes_its_declared_register() {
    // image_sample_c with the comparison state, then image_sample with a
    // linear clamped state the root does carry.
    let words = [
        0xb008_30b6u32, // s_movk_i32 s8
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1850_0000,
        0xbe8b_03ff,
        0x8000_0000,
        0xf0a0_0f08,
        0x0040_0a0a, // image_sample_c
        0xb008_0092, // s_movk_i32 s8, clamp
        0xbe8b_0380, // s_mov_b32 s11, 0
        0xf080_0f08,
        0x0040_0a0a, // image_sample
        0xbf81_0000,
    ];
    let isa: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let carried = super::descriptor([0x92, 0xc00000, 0x18500000, 0], 1, 1, 0, false).unwrap();
    let shadow = [0x95, 4, 4, 3, 0, 1, 4, 2, 0, 12.0_f32.to_bits(), 17, 1, 5];
    let omitted = |declared: &[(u32, u32)], recorded: &[u32], statics: &[[u32; 13]]| {
        super::omitted_states(&isa, declared, recorded, statics)
    };
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[17, 1], &[carried]), Some(vec![shadow]));
    // The root already has that state, or covers every declared register.
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[17, 1], &[carried, shadow]), None);
    let mut other = carried;
    other[10] = 17;
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[17, 1], &[carried, other]), None);
    // A sampler visible only to another stage does not cover the register.
    other[12] = 1;
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[17, 1], &[carried, other]), Some(vec![shadow]));
    // PSV and FSSM disagree, or the root has no static samplers of its own.
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[1], &[carried]), None);
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[1, 18], &[carried]), None);
    assert_eq!(omitted(&[(1, 1), (17, 1)], &[17, 1], &[]), None);
    // With neither state in the root both are missing. They take the free
    // registers in order, and need one each.
    let mut elsewhere = carried;
    (elsewhere[0], elsewhere[10]) = (0, 9);
    let both = omitted(&[(17, 1), (1, 1)], &[17, 1], &[elsewhere]).unwrap();
    assert_eq!(both.iter().map(|s| (s[10], s[11], s[12])).collect::<Vec<_>>(), [(1, 1, 5), (17, 1, 5)]);
    assert!(both.iter().any(|s| s[..10] == shadow[..10]) && both.iter().any(|s| s[..10] == carried[..10]));
    elsewhere[10] = 1;
    assert_eq!(omitted(&[(17, 1), (1, 1)], &[17, 1], &[elsewhere]), None);
}

#[test]
fn a_literal_state_no_static_sampler_has_takes_a_private_register() {
    // The program above: a comparison state, then a linear clamped one.
    let words = [
        0xb008_30b6u32, // s_movk_i32 s8
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1850_0000,
        0xbe8b_03ff,
        0x8000_0000,
        0xf0a0_0f08,
        0x0040_0a0a, // image_sample_c
        0xb008_0092, // s_movk_i32 s8, clamp
        0xbe8b_0380, // s_mov_b32 s11, 0
        0xf080_0f08,
        0x0040_0a0a, // image_sample
        0xbf81_0000,
    ];
    let isa: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let carried = super::descriptor([0x92, 0xc00000, 0x18500000, 0], 1, 1, 0, false).unwrap();
    let shadow = [0x95, 4, 4, 3, 0, 1, 4, 2, 0, 12.0_f32.to_bits(), 20, 32765, 5];
    let unmatched = |statics: &[[u32; 13]], first| super::unmatched_states(&isa, 5, statics, first);
    // Only the state the root lacks is added, from the first free register.
    assert_eq!(unmatched(&[carried], 20), Some(vec![shadow]));
    // The register a static sampler has does not matter, only its state.
    let mut other = carried;
    other[10] = 17;
    assert_eq!(unmatched(&[other], 20), Some(vec![shadow]));
    // One visible only to another stage does not count; both states are added.
    other[12] = 1;
    let both = unmatched(&[other], 20).unwrap();
    assert_eq!(both.iter().map(|s| (s[10], s[11], s[12])).collect::<Vec<_>>(), [(20, 32765, 5), (21, 32765, 5)]);
    assert!(both.iter().any(|s| s[..10] == shadow[..10]) && both.iter().any(|s| s[..10] == carried[..10]));
    // The root has every state, has no static samplers of its own (`private`
    // recovers those), or was built with private samplers already.
    let mut carried_shadow = shadow;
    carried_shadow[11] = 1;
    assert_eq!(unmatched(&[carried, carried_shadow], 20), None);
    assert_eq!(unmatched(&[], 0), None);
    assert_eq!(unmatched(&[carried, shadow], 21), None);
    assert_eq!(unmatched(&[carried], u32::MAX - 1), None);
}

#[test]
fn private_sampler_registers_follow_every_sampler_register_of_the_root() {
    use crate::rootsig::{RootParam, RootParamKind, RootRange, RootSig};
    let table = |range_type, base_register, num| RootParam {
        visibility: 0,
        kind: RootParamKind::Table(vec![RootRange { range_type, num, base_register, space: 2, offset_in_table: 0 }]),
    };
    let mut statics = super::descriptor([0x92, 0xc00000, 0x18500000, 0], 6, 1, 0, false).unwrap();
    let mut root = RootSig {
        version: 2,
        flags: 0,
        params: vec![table(3, 0, 4)],
        num_static_samplers: 1,
        static_samplers: vec![statics],
    };
    assert_eq!(super::private_base(&root), Some(7));
    // Sampler tables count in any space; views do not.
    root.params = vec![table(3, 9, 3), table(0, 40, 1)];
    assert_eq!(super::private_base(&root), Some(12));
    statics[10] = 30;
    root.static_samplers = vec![statics];
    assert_eq!(super::private_base(&root), Some(31));
    // An unbounded sampler range leaves no register after it.
    root.params = vec![table(3, 9, u32::MAX)];
    assert_eq!(super::private_base(&root), None);
}

#[test]
fn extended_lod_filter_reduction_and_xbox_address_modes_decode_cleanly() {
    // Unbounded MaxLOD (0x00fff000) with MinLOD=1.0 (0x100) and MAX reduction linear filter.
    let max_red = [0x4000_0092, 0x00ff_f100, 0x1850_0000, 0];
    let mut root_sampler = [0x195, 3, 3, 3, 0, 1, 1, 0, 1.0_f32.to_bits(), f32::MAX.to_bits(), 4, 0, 0];
    assert_eq!(super::descriptor(max_red, 4, 0, 0, false), Some(root_sampler));
    assert!(super::matches_static(max_red, &root_sampler, false));
    // Xbox DX12 MaxLOD = 16.0 also clamps to 0xfff in hardware S#.
    root_sampler[9] = 16.0_f32.to_bits();
    assert!(super::matches_static(max_red, &root_sampler, false));

    // MINIMUM reduction asymmetric min-point mag-linear mip-point.
    let min_red = [0x2000_0000, 0x00c0_0000, 0x1410_0000, 0];
    assert_eq!(super::descriptor(min_red, 0, 0, 0, false).unwrap()[0], 0x104);

    // COMPARISON_ANISOTROPIC (max ratio 4 -> 16x) and Xbox address modes (5=HALF_BORDER, 7=MIRROR_ONCE_BORDER, 4=MIRROR_ONCE_HALF_BORDER).
    let cmp_aniso = [0x3800 | (4 << 9) | (5 << 6) | (7 << 3) | 4, 0, 0x18f0_0000, 0];
    let decoded = super::descriptor(cmp_aniso, 2, 0, 7, true).unwrap();
    assert_eq!((decoded[0], decoded[1], decoded[2], decoded[3], decoded[5], decoded[6]), (0xd5, 5, 5, 4, 16, 4));
    // Matches static sampler serialized with Xbox address modes 6..=8.
    let xbox_static = [0xd5, 8, 7, 6, 0, 16, 4, 0, 0, 0, 2, 0, 7];
    assert!(super::matches_static(cmp_aniso, &xbox_static, true));

    // Mesh shader visibility (7) works with sites().
    let mesh_words = [
        0xb008_0092u32,
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1450_0000,
        0xbe8b_0380,
        0xf080_0f08,
        0x0040_0a0a,
        0xbf81_0000,
    ];
    let mesh_isa: Vec<u8> = mesh_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mesh_sites = super::sites(&mesh_isa, 7).unwrap();
    assert_eq!(mesh_sites.descriptors[0][12], 7);
}

#[test]
fn non_literal_sampler_sites_are_skipped_not_fatal() {
    // s[8:11] is a literal S#; the second image_sample takes its S# from
    // s[12:15], which has no literal definition (a table or heap load).
    let words = [
        0xb008_0092u32,
        0xbe89_03ff,
        0x00c0_0000,
        0xbe8a_03ff,
        0x1450_0000,
        0xbe8b_0380,
        0xf080_0f08,
        0x0040_0a0a, // image_sample with SSAMP = s[8:11]
        0xf080_0f08,
        0x0060_0a0a, // image_sample with SSAMP = s[12:15]
        0xbf81_0000,
    ];
    let isa: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert!(super::sites(&isa, 5).is_none(), "strict sites() rejects mixed non-literal samplers");
    let sites = super::literal_sites(&isa, 5).expect("literal_sites() keeps the literal site's private sampler");
    assert_eq!(sites.descriptors.len(), 1);
    assert_eq!(sites.sites.len(), 1);
    assert_eq!(sites.sites.get(&24), Some(&0));
    assert!(!sites.sites.contains_key(&32));
}

#[test]
fn wave32_compare_writes_one_sgpr() {
    // v_cmp_le_u32_e64 into s8 after s9 holds sampler word 1: a 64-bit
    // mask in wave64 (s[8:9]), one SGPR in wave32. s_movk then rewrites s8 only.
    let program = |exec: u32| {
        let words = [
            0xbe89_03ffu32,
            0x00c0_0000,
            0xbe8a_03ff,
            0x1450_0000,
            0xbe8b_0380,
            0xd4c3_0008,
            0x0002_0501, // v_cmp_le_u32_e64 s8, v1, v2
            0xb008_0092, // s_movk_i32 s8, 0x92
            exec,        // s_and_saveexec_b32 s0, vcc_lo / _b64 s[0:1], vcc
            0xf080_0f08,
            0x0040_0a0a, // image_sample with SSAMP = s[8:11]
            0xbf81_0000,
        ];
        words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()
    };
    let wave32 = super::sites(&program(0xbe80_3c6a), 5).expect("s9 survives a wave32 compare");
    assert_eq!(wave32.sites.get(&36), Some(&0));
    assert!(super::sites(&program(0xbe80_246a), 5).is_none());
}

#[test]
fn wave32_carry_out_writes_one_sgpr() {
    // v_add_co_u32 with SDST=s8 writes s[8:9] in wave64, only s8 in wave32.
    // Across a loop backedge, s9 (sampler word 1) must survive in wave32.
    let program = |exec: u32| {
        let words = [
            0xbe89_03ffu32,
            0x00c0_0000, // 0x00: s_mov_b32 s9, 0x00c00000
            0xbe8a_03ff,
            0x1450_0000, // 0x08: s_mov_b32 s10, 0x14500000
            0xbe8b_0380, // 0x10: s_mov_b32 s11, 0
            0xb008_0092, // 0x14: loop: s_movk_i32 s8, 0x92
            exec,        // 0x18: s_and_saveexec_b32 / _b64
            0xf080_0f08,
            0x0040_0a0a, // 0x1c: image_sample ... s[8:11]
            0xd70f_0801,
            0x0002_0501, // 0x24: v_add_co_u32 v1, s8, v1, v2
            0xbf85_fff9, // 0x2c: s_cbranch_scc1 loop (0x14)
            0xbf81_0000, // 0x30: s_endpgm
        ];
        words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()
    };
    let wave32 = super::sites(&program(0xbe80_3c6a), 5).expect("s9 survives wave32 v_add_co_u32");
    assert_eq!(wave32.sites.get(&28), Some(&0));
    assert!(super::sites(&program(0xbe80_246a), 5).is_none());
}

#[test]
fn local_far_jump_keeps_literal_sampler_across_branches() {
    // Local PC-relative far jump (`s_getpc_b64` + `s_add_u32` + `s_addc_u32` +
    // `s_setpc_b64`) is a direct CFG edge, so later `s_branch` targets do not
    // become unknown entries that discard prior sampler word definitions.
    let mut words = [
        0xbf89_0005u32, // 0x00: s_cbranch_execnz +5 -> 0x18
        0xbe80_1f00,    // 0x04: s_getpc_b64 s[0:1] (next = 0x08)
        0x8000_ff00,
        0x0000_003c, // 0x08: s_add_u32 s0, s0, 0x3c -> 0x44 (s_endpgm)
        0x8201_8001, // 0x10: s_addc_u32 s1, s1, 0
        0xbe80_2000, // 0x14: s_setpc_b64 s[0:1]
        0xbe89_03ff,
        0x00c0_0000, // 0x18: s_mov_b32 s9, 0x00c00000
        0xbe8a_03ff,
        0x1850_0000, // 0x20: s_mov_b32 s10, 0x18500000
        0xbe8b_0380, // 0x28: s_mov_b32 s11, 0
        0xbf82_0001, // 0x2c: s_branch +1 -> 0x34 (skips dead nop)
        0xbf80_0000, // 0x30: s_nop
        0xb008_0092, // 0x34: s_movk_i32 s8, 0x92 (after s_branch!)
        0xf080_0f08,
        0x0040_0a0a, // 0x38: image_sample ... s[8:11]
        0xbf80_0000, // 0x40: s_nop
        0xbf81_0000, // 0x44: s_endpgm
    ];
    let classify = |code: &[u32]| {
        let isa: Vec<_> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
        super::sites(&isa, 0)
    };
    let sample = classify(&words).expect("resolved far jump keeps s9..s11 across s_branch");
    assert_eq!(sample.descriptors.len(), 1);
    assert_eq!(sample.descriptors[0][0], 0x15);
    assert_eq!(sample.sites.get(&0x38), Some(&0));
    // A branch landing inside the getpc..=setpc sequence invalidates direct resolution.
    words[0] = 0xbf89_0001; // targets 0x08 (s_add_u32 inside sequence)
    assert!(classify(&words).is_none());
}

#[test]
fn literal_words_written_inside_an_exec_guard_are_recovered() {
    // Wave64: s_mov_b64 s40, exec / s_and_saveexec_b64 s20, s40 /
    // s_cbranch_execz restore / literal words / s_mov_b64 exec, s20 / sample.
    let wave64 = [
        0xbea8_047eu32, // 0x00 s_mov_b64 s40, exec
        0xbe94_2428,    // 0x04 s_and_saveexec_b64 s20, s40
        0xbf88_0006,    // 0x08 s_cbranch_execz -> 0x24
        0xb000_0092,    // 0x0c s_movk_i32 s0, 0x92
        0xbe81_03ff,
        0x00c0_0000, // 0x10 s_mov_b32 s1, max LOD
        0xbe82_03ff,
        0x1450_0000, // 0x18 s_mov_b32 s2, linear
        0xbe83_0380, // 0x20 s_mov_b32 s3, 0
        0xbefe_0414, // 0x24 s_mov_b64 exec, s20
        0xf080_0f08,
        0x0001_0a0a, // 0x28 image_sample ... s4, s0
        0xbf81_0000,
    ];
    let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let found = super::sites(&bytes(&wave64), 0).expect("guarded literal words");
    assert_eq!(found.descriptors.len(), 1);
    assert_eq!(found.descriptors[0][0], 0x14);
    assert_eq!(found.sites.get(&0x28), Some(&0));

    // Without the EXEC capture the guard proves nothing.
    let mut no_capture = wave64;
    no_capture[0] = 0xbf80_0000; // s_nop
    assert!(super::sites(&bytes(&no_capture), 0).is_none());

    // A branch into the block from elsewhere defeats the proof.
    let mut entered = wave64.to_vec();
    entered.insert(0, 0xbf85_0006); // s_cbranch_scc1 -> inside the guarded block
    assert!(super::sites(&bytes(&entered), 0).is_none());

    // Wave32 uses the 32-bit EXEC forms.
    let wave32 = [
        0xbea8_037eu32, // s_mov_b32 s40, exec_lo
        0xbe94_3c28,    // s_and_saveexec_b32 s20, s40
        0xbf88_0006,
        0xb000_0092,
        0xbe81_03ff,
        0x00c0_0000,
        0xbe82_03ff,
        0x1450_0000,
        0xbe83_0380,
        0xbefe_0314, // s_mov_b32 exec_lo, s20
        0xf080_0f08,
        0x0001_0a0a,
        0xbf81_0000,
    ];
    let found = super::sites(&bytes(&wave32), 0).expect("guarded literal words in wave32");
    assert_eq!(found.sites.get(&0x28), Some(&0));
}

#[test]
fn console_only_encodings_match_the_desktop_states_they_sample_as() {
    let lod = 12.0_f32.to_bits();
    // Border color: the unsigned-integer colors sample like their float twins.
    let words = [0x1b6, 0xc00000, 0x14500000, 2 << 30]; // opaque white
    let decoded = super::descriptor(words, 3, 0, 0, false).unwrap();
    let mut root = decoded;
    root[7] = 4; // OPAQUE_WHITE_UINT
    assert!(super::matches_static(words, &root, false));
    root[7] = 3; // OPAQUE_BLACK_UINT is another color
    assert!(!super::matches_static(words, &root, false));
    let black = super::descriptor([0x1b6, 0xc00000, 0x14500000, 1 << 30], 3, 0, 0, false).unwrap();
    let mut root = black;
    root[7] = 3;
    assert!(super::matches_static([0x1b6, 0xc00000, 0x14500000, 1 << 30], &root, false));
    // An unbounded hardware MaxLOD matches a root MaxLOD of 16 but not of 12.
    let unbounded = [0x92, 0x00ff_f000, 0x14500000, 0];
    let state = super::descriptor(unbounded, 0, 0, 0, false).unwrap();
    let mut root = state;
    root[9] = 16.0_f32.to_bits();
    assert!(super::matches_static(unbounded, &root, false));
    root[9] = lod;
    assert!(!super::matches_static(unbounded, &root, false));
    // unmatched_states and omitted_states see the same equivalences and append nothing.
    let program: Vec<u8> = [
        0xb008_0092u32,
        0xbe89_03ff,
        0x00ff_f000,
        0xbe8a_03ff,
        0x1450_0000,
        0xbe8b_0380,
        0xf080_0f08,
        0x0040_0a0a,
        0xbf81_0000,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let mut root = super::descriptor([0x92, 0x00ff_f000, 0x14500000, 0], 1, 1, 5, false).unwrap();
    root[9] = 16.0_f32.to_bits();
    assert!(super::unmatched_states(&program, 5, &[root], 2).is_none());
    assert!(super::omitted_states(&program, &[(1, 1), (2, 1)], &[1, 2], &[root]).is_none());
    // Console address modes 6..=8 equal border and mirror-once.
    let words = [0x176, 0xc00000, 0x14500000, 0]; // W = half border -> BORDER
    let decoded = super::descriptor(words, 3, 0, 0, false).unwrap();
    let mut root = decoded;
    root[3] = 6;
    assert!(super::matches_static(words, &root, false));
}
