use super::*;
use crate::rdna2::disassemble;

/// Assemble a pixel program with saved coverage, WQM, X/Y swaps, and a masked export.
fn axis_words() -> Vec<u32> {
    vec![
        0xbe88047e, 0xbefe0a7e, 0x7e040f02, 0x7e060f03, 0x34060685, 0x4a080702, 0x4a0808ff, 99, 0x7e0a02fa, 0xff0cb104,
        0x4a0c0905, 0x7e0e02fa, 0xff0c4e06, 0x4a140f06, 0x87fe087e, 0xf800180f, 0x040a0705, 0xbf810000,
    ]
}

/// Build a nonheap pixel extraction whose ISA is supplied as instruction words.
fn pixel(words: &[u32]) -> crate::ShaderExtract {
    let isa: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::ShaderExtract {
        stage: crate::Stage::Pixel,
        shader_model: (5, 0),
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
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        isa_preamble: [0, 64, 1, 1],
        has_input_sig: false,
        has_output_sig: false,
        has_psv0: false,
        has_root_sig: false,
        input_sig: Vec::new(),
        output_sig: vec![super::super::SigElement {
            interpolation: None,
            name: "SV_Target".into(),
            index: 0,
            sysval: 64,
            comp_type: 1,
            register: 0,
            mask: 15,
            rw_mask: 15,
        }],
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}

/// Decode test words and apply the DPP lowering used by shader translation.
fn lowered(words: &[u32]) -> Vec<Insn> {
    let mut code = disassemble(&pixel(words).isa);
    super::super::lower_wave_reductions(&mut code).unwrap();
    code
}

/// Axis swaps in a proven straight prefix lower to quad reads without a fixed wave width.
#[test]
fn straight_nonheap_axis_swaps_translate_without_wave_width() {
    let translated = super::super::translate(&pixel(&axis_words())).unwrap();
    assert_eq!(translated.profile, "ps_6_6");
    assert_eq!(translated.required_wave_size, None);
    let h = &translated.hlsl;
    assert!(h.contains("QuadReadAcrossX(v4)"), "{h}");
    assert!(h.contains("QuadReadAcrossY(v6)"), "{h}");
    assert!(!h.contains("WaveReadLaneAt("), "{h}");
    assert!(!h.contains("QuadReadAcrossDiagonal("), "{h}");
    assert!(!h.contains("WaveActiveBallot("), "{h}");
    assert!(h.contains("l = 1u, t"), "{h}");
    assert!(h.contains("scc = ((t"), "{h}");
}

/// NOP setup and a forward branch over the masked export retain prefix eligibility.
#[test]
fn straight_prefix_accepts_nop_setup_and_forward_masked_tail() {
    let mut words = axis_words();
    words.insert(0, 0x7e000000); // v_nop padding before entry setup.
    // The branch after the last swap skips only the masked export.
    words.insert(16, 0xbf880002);
    assert_eq!(straight_prefix(&lowered(&words), false), Some(2));
    let translated = super::super::translate(&pixel(&words)).unwrap();
    assert_eq!(translated.required_wave_size, None);
    assert_eq!(translated.profile, "ps_6_6");
    assert!(translated.hlsl.contains("QuadReadAcrossX(v4)"));
    assert!(translated.hlsl.contains("QuadReadAcrossY(v6)"));
}

/// A quad exchange behind an SCC guard the quad takes together still translates:
/// a scalar compare sets one SCC bit for the whole wave.
#[test]
fn scc_guarded_quad_exchange_translates() {
    let mut words = axis_words();
    words[9] = 0xff0c1b04; // Diagonal, so the straight prefix does not apply.
    words.insert(2, 0xbf068000); // s_cmp_eq_u32 s0, 0: a scalar result sets SCC.
    words.insert(3, 0xbf840002); // s_cbranch_scc0 +2 skips the two position conversions.
    let code = lowered(&words);
    assert_eq!(straight_prefix(&code, false), None);
    assert!(per_quad_only(&code));
    assert_eq!(quad_guard(&code), None);
    let translated = super::super::translate(&pixel(&words)).unwrap();
    assert_eq!(translated.required_wave_size, None);
    assert!(translated.hlsl.contains("QuadReadAcrossDiagonal("), "{}", translated.hlsl);
}

/// A quad exchange behind a VCC guard is refused: the compare reads the pixels'
/// own interpolated positions, so VCC differs between the four lanes.
#[test]
fn vcc_guarded_quad_exchange_is_refused() {
    let mut words = axis_words();
    words[9] = 0xff0c1b04;
    words.insert(2, 0x7d840300); // v_cmp_eq_u32 vcc, v0, v1: per-pixel positions.
    words.insert(3, 0xbf860002); // s_cbranch_vccz +2.
    let code = lowered(&words);
    assert!(per_quad_only(&code));
    assert!(quad_guard(&code).is_some());
    let error =
        super::super::translate(&pixel(&words)).err().unwrap_or_else(|| panic!("per-lane VCC guard must be refused"));
    assert!(error.contains("quad exchange behind a conditional branch s_cbranch_vccz at 0xc to 0x18"), "{error}");
}

/// Prefix analysis rejects these straight-line prefixes, but the per-quad
/// lowering still reproduces their exchanges without a known wave width.
#[test]
fn non_straight_prefix_straight_line_still_lowers_per_quad() {
    let per_quad = |words: &[u32]| {
        let translated = super::super::translate(&pixel(words)).unwrap();
        assert_eq!(translated.required_wave_size, None);
        assert!(translated.hlsl.contains("QuadReadAcrossDiagonal("), "{}", translated.hlsl);
    };
    // An unconditional end before either exchange leaves them unreachable.
    let mut words = axis_words();
    words[2] = 0xbf810000;
    assert_eq!(straight_prefix(&lowered(&words), false), None);
    per_quad(&words);
    let mut words = axis_words();
    words[9] = 0xff0c0004; // Broadcast is outside the admitted axis permutations.
    assert_eq!(straight_prefix(&lowered(&words), false), None);
    per_quad(&words);
}

/// A quad exchange behind a conditional branch is refused with the guard named,
/// because a host wave operation cannot be shown to see the whole quad there.
#[test]
fn guarded_quad_exchange_is_refused() {
    let guarded = |words: &[u32]| {
        assert_eq!(straight_prefix(&lowered(words), false), None);
        let error =
            super::super::translate(&pixel(words)).err().unwrap_or_else(|| panic!("guarded exchange must be refused"));
        // The GPU control's `straight-pixel-quads` check matches this wording.
        assert!(error.contains("wave operation requires complete 32-lane compute waves"), "{error}");
        error
    };
    // s_cbranch_scc0 +2: skips the two position conversions before the swaps.
    let mut branch = axis_words();
    branch[2] = 0xbf840002;
    branch[9] = 0xff0c1b04; // Diagonal, so the straight prefix does not apply.
    let error = guarded(&branch);
    assert!(error.contains("quad exchange behind a conditional branch s_cbranch_scc0 at 0x8 to 0x14"), "{error}");

    // The same branch with the axis swaps the straight prefix would admit is
    // still only reachable by the lanes that take the branch.
    let mut axis = axis_words();
    axis[2] = 0xbf840002;
    assert_eq!(straight_prefix(&lowered(&axis), false), None);
    let error = guarded(&axis);
    assert!(error.contains("conditional branch s_cbranch_scc0 at 0x8"), "{error}");

    // A backedge after the last swap re-enters the exchange region.
    let mut back = axis_words();
    back[9] = 0xff0c1b04;
    back.insert(17, 0xbf82fff0);
    let error = guarded(&back);
    assert!(error.contains("quad exchange behind an unconditional branch s_branch at 0x44 to 0x8"), "{error}");

    // EXEC narrowed by a save pattern before the exchange leaves part of the quad
    // masked at the site.
    let mut narrowed = axis_words();
    narrowed[9] = 0xff0c1b04;
    narrowed[2] = 0x87fe087e;
    let error = guarded(&narrowed);
    assert!(error.contains("quad exchange behind s_and_b64 at 0x8 narrowing EXEC"), "{error}");
}

/// FI, bank and row masks, and selectors determine axis-prefix eligibility.
#[test]
fn straight_prefix_requires_fi_full_masks_and_axis_controls() {
    for control in [
        0xff08_b104, // FI=0; bound control remains enabled.
        0xff04_b104, // FI=1 also works with bound control disabled.
        0xfe0c_b104, // One bank disabled.
        0xef0c_b104, // One row disabled.
        0xff0c_e404, // Identity permutation.
        0xff0c_1b04, // Diagonal permutation.
        0xff0c_4e04, // Y is admitted independently of X.
    ] {
        let mut words = axis_words();
        words[9] = control;
        let straight = matches!(control, 0xff04_b104 | 0xff0c_4e04);
        // An FI=1 exchange is quad-local whatever its permutation, so the
        // per-quad lowering takes the rest. A masked or FI=0 exchange is not.
        let per_quad = matches!(control, 0xff0c_e404 | 0xff0c_1b04);
        assert_eq!(straight_prefix(&lowered(&words), false).is_some(), straight, "{control:08x}");
        let translated = super::super::translate(&pixel(&words));
        if straight || per_quad {
            let translated = translated.unwrap();
            assert_eq!(translated.required_wave_size, None);
            let diagonal = translated.hlsl.contains("QuadReadAcrossDiagonal(");
            assert_eq!(diagonal, per_quad, "{control:08x}");
        } else {
            assert!(translated.is_err(), "neighboring pixel DPP remains refused: {control:08x}");
        }
    }
}

/// Raw instruction fields and lowered operands must agree for prefix eligibility.
#[test]
fn straight_prefix_checks_raw_and_lowered_move_provenance() {
    let code = lowered(&axis_words());
    let at = code.iter().position(is_quad_exchange).unwrap();
    for (word, mask) in
        [(0, 1), (0, 1 << 9), (1, 1 << 17), (1, 1 << 20), (1, 1 << 21), (1, 1 << 22), (1, 1 << 23), (1, 1), (1, 1 << 8)]
    {
        let mut changed = code.clone();
        changed[at].raw[word] ^= mask;
        assert_eq!(straight_prefix(&changed, false), None, "word={word} mask={mask:x}");
    }
    let mut changed = code.clone();
    changed[at].src[0] = Opnd::Vgpr(99);
    assert_eq!(straight_prefix(&changed, false), None);
    let mut changed = code.clone();
    changed[at].dst[0] = Opnd::Vgpr(99);
    assert_eq!(straight_prefix(&changed, false), None);
    let mut changed = code.clone();
    changed[at].dwords = 1;
    assert_eq!(straight_prefix(&changed, false), None);
    let mut changed = code;
    changed[at].raw.pop();
    assert_eq!(straight_prefix(&changed, false), None);
}

/// A prefix the straight-prefix proof rejects still lowers each exchange per quad:
/// `QuadReadAcross*` permutes the host quad, so the host wave width does not matter.
#[test]
fn non_straight_prefix_lowers_quad_exchanges_per_quad() {
    let mut words = axis_words();
    // Diagonal permutation: outside the straight prefix's converged axis moves.
    words[9] = 0xff0c_1b04;
    assert_eq!(straight_prefix(&lowered(&words), false), None);
    let translated = super::super::translate(&pixel(&words)).unwrap();
    assert_eq!(translated.required_wave_size, None);
    assert_eq!(translated.profile, "ps_6_6");
    let h = &translated.hlsl;
    assert!(h.contains("QuadReadAcrossDiagonal(v4)"), "{h}");
    assert!(h.contains("QuadReadAcrossDiagonal(v6)"), "{h}");
    // The 2-bit per-lane selector, not a single axis read.
    assert!(h.matches("WaveGetLaneIndex() & 3u").count() >= 2, "{h}");
    assert!(h.contains("(27u >> (2u * q"), "{h}");
    assert!(!h.contains("WaveReadLaneAt("), "{h}");
}

/// The per-quad admission covers quad-local exchanges only; every other lane
/// observation keeps the wave-width refusal it had.
#[test]
fn per_quad_admission_covers_quad_exchanges_only() {
    let mut words = axis_words();
    words[9] = 0xff0c_1b04;
    let code = lowered(&words);
    assert!(per_quad_only(&code));
    let at = code.iter().position(is_quad_exchange).unwrap();
    // FI=0 reads only lanes inside EXEC, which needs a proven source mask.
    let mut exec_checked = code.clone();
    exec_checked[at].raw[1] &= !(1 << 18);
    assert!(!per_quad_only(&exec_checked));
    // A masked exchange leaves some destinations unchanged.
    let mut masked = code.clone();
    masked[at].raw[1] &= 0x00ff_ffff;
    assert!(!per_quad_only(&masked));
    // A row move crosses sixteen lanes, not four.
    let mut row = code.clone();
    row[at].op = super::super::OP_ROW_SHIFT_MOVE;
    assert!(!per_quad_only(&row));
    // A lane read returns another pixel's value.
    let mut read = code.clone();
    read.push(Insn {
        offset: 0x100,
        dwords: 2,
        enc: Enc::Vop3,
        op: wave_sum::READ_LANE,
        raw: vec![0xd760_0005, 0x0001_0101],
        mnemonic: "v_readlane_b32".into(),
        dst: vec![Opnd::Sgpr(5)],
        src: vec![Opnd::Vgpr(1), Opnd::ConstInt(0)],
        aux: Default::default(),
    });
    assert!(!per_quad_only(&read));
    // A first-lane election reads the host wave's first active lane.
    let mut elected = code;
    elected.push(Insn {
        offset: 0x100,
        dwords: 1,
        enc: Enc::Vop1,
        op: 0x7e,
        raw: vec![0x7e0802bf],
        mnemonic: "v_readfirstlane_b32".into(),
        dst: vec![Opnd::Sgpr(4)],
        src: vec![Opnd::Vgpr(1)],
        aux: Default::default(),
    });
    assert!(!per_quad_only(&elected));

    // The masked exchange keeps the wave-width refusal, in the same bucket.
    let mut words = axis_words();
    words[9] = 0xfe0c_b104;
    let error = super::super::translate(&pixel(&words)).err().expect("masked exchange still refused");
    assert_eq!(error, "wave operation requires complete 32-lane compute waves");
}

/// An independent bpermute still imposes its wave-width requirement.
#[test]
fn straight_prefix_preserves_independent_wave_width() {
    let mut words = axis_words();
    // DS bpermute v11, v0, v4 independently requires a wave32 mapping.
    words.splice(14..14, [0xdacc_0000, 0x0b00_0400]);
    assert_eq!(straight_prefix(&lowered(&words), false), Some(1));
    let error = super::super::translate(&pixel(&words)).err().unwrap();
    assert_eq!(error, "wave operation requires complete 32-lane compute waves");
}

/// Prefix eligibility requires entry WQM before vector work and excludes implicit EXEC writes.
#[test]
fn straight_prefix_checks_entry_and_implicit_exec_writes() {
    let code = lowered(&axis_words());
    assert_eq!(straight_prefix(&code, false), Some(1));
    for mnemonic in ["v_cmpx_eq_u32", "s_and_saveexec_b64", "s_and_wrexec_b64"] {
        let mut changed = code.clone();
        changed[3].mnemonic = mnemonic.into();
        assert_eq!(straight_prefix(&changed, false), None);
    }
    let mut late_entry = code.clone();
    late_entry.swap(1, 2);
    assert_eq!(straight_prefix(&late_entry, false), None);
    for mnemonic in ["s_setpc_b64", "s_swappc_b64", "s_rfe_b64", "s_call_b64"] {
        let mut indirect = code.clone();
        indirect.last_mut().unwrap().mnemonic = mnemonic.into();
        assert_eq!(straight_prefix(&indirect, false), None);
    }
}

#[test]
fn distinguishes_saved_coverage_from_scalar_bits() {
    // save EXEC, mask it with VCC, subtract it from the saved coverage,
    // skip an empty result, expand to whole quads, restore working EXEC.
    let words: [u32; 6] = [0xbe9a047e, 0xbe8c246a, 0x8a9a7e1a, 0xbf840002, 0xbe8e0a1a, 0x87fe0e0c];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut code = disassemble(&bytes);
    assert!(guards_expansion(&code, 2));
    assert!(saved_exec(&code, 4));
    code[0].src[0] = Opnd::Sgpr(30);
    assert!(!guards_expansion(&code, 2));
    assert!(!saved_exec(&code, 4));
}

#[test]
fn pixel_embedded_table_offset_is_bounded_and_aligned() {
    // gfx1030: getpc; mask and scale a scalar offset; load; export uint.
    let words =
        [0xbe881f00, 0x870a830c, 0x8f0a820a, 0xf4000404, 0x14000020, 0x7e080210, 0xf800080f, 0x04040404, 0xbf810000];
    let mut ex = pixel(&words);
    ex.isa_data.extend([101u32, 217, 333, 449].iter().flat_map(|x| x.to_le_bytes()));
    let translated = super::super::translate(&ex).unwrap();
    assert!(translated.hlsl.contains("tb_code["));
    assert!(translated.hlsl.contains("s8 + s10 + 0x20u - 36u"));
    println!("BEGIN_HLSL\n{}\nEND_HLSL", translated.hlsl);
    let mut bad = ex.clone();
    bad.isa_data.truncate(48);
    assert!(super::super::translate(&bad).is_err());
    let mut bad = ex.clone();
    bad.isa[8..12].copy_from_slice(&0x8f0a810au32.to_le_bytes()); // scale by 2, not 4
    bad.isa_data[..36].copy_from_slice(&bad.isa);
    assert!(super::super::translate(&bad).is_err());
}

/// A coverage test the console compiles for a quad: count the quad's helper
/// pixels, and where there are none test the sum of a value over the quad,
/// otherwise the pixel's own value.
fn counted_guard_words() -> Vec<u32> {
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
        0x7e0c0f02, // v_cvt_u32_f32 v6, v2: the pixel's value
        0xbf870007, // s_cbranch_vccnz to the own-value arm
        0x7e1002fa, 0xff0cb106, // v_mov_b32 v8, v6 quad_perm:[1,0,3,2]
        0x4a100d08, // v_add_nc_u32 v8, v8, v6
        0x7e1a02fa, 0xff0c4e08, // v_mov_b32 v13, v8 quad_perm:[2,3,0,1]
        0x4a101b08, // v_add_nc_u32 v8, v8, v13
        0xbf820001, // s_branch over the own-value arm
        0x7e100306, // v_mov_b32 v8, v6
        0x87fe0e7e, // s_and_b64 exec, exec, s[14:15]
        0xf800180f, 0x08080808, // exp mrt0 v8, v8, v8, v8 done vm
        0xbf810000, // s_endpgm
    ]
}

#[test]
fn a_guard_on_a_count_over_the_quad_is_admitted() {
    let words = counted_guard_words();
    let code = lowered(&words);
    assert_eq!(straight_prefix(&code, false), None);
    assert!(per_quad_only(&code));
    assert_eq!(quad_guard(&code), None);
    let translated = super::super::translate(&pixel(&words)).expect("the counted guard translates");
    assert_eq!(translated.required_wave_size, None);
    assert_eq!(translated.profile, "ps_6_6");
    let hlsl = &translated.hlsl;
    // EXEC starts as coverage, and whole-quad mode is a vote over the quad.
    assert!(hlsl.contains("uint exec_lo = (IsHelperLane() ? 0u : 1u),"), "{hlsl}");
    assert!(hlsl.contains("| QuadReadAcrossX(qb"), "{hlsl}");
    assert!(!hlsl.contains("WaveActiveBallot"), "{hlsl}");
    // Two moves build the count and two more the sum in the guarded arm.
    assert!(hlsl.matches("= QuadReadAcrossX(").count() >= 4, "{hlsl}");
}

#[test]
fn a_guard_on_one_row_of_the_quad_stays_refused() {
    let mut words = counted_guard_words();
    // The compare's right side becomes this row's own count: the rows differ.
    words.splice(8..10, [0x7e1a0308]); // v_mov_b32 v13, v8
    let code = lowered(&words);
    assert!(quad_guard(&code).is_some());
    let error = super::super::translate(&pixel(&words)).err().expect("a guard that differs within the quad");
    assert!(error.contains("quad exchange behind a conditional branch s_cbranch_vccnz"), "{error}");
}

#[test]
fn a_first_lane_read_of_a_shared_value_is_the_pixels_own() {
    // v11 = s0 * 0.5 holds one value in every lane; reading its first lane back
    // into s16 reads that value.
    let mut words = counted_guard_words();
    let at = words.len() - 3;
    words.splice(at..at, [0xd507000b, 0x0001e000, 0x7e20050b]); // v_mul_legacy_f32 v11, s0, 0.5; v_readfirstlane_b32 s16, v11
    let code = lowered(&words);
    assert!(per_quad_only(&code));
    let translated = super::super::translate(&pixel(&words)).expect("a shared value's first lane is any lane");
    assert!(!translated.hlsl.contains("WaveReadLaneAt"), "{}", translated.hlsl);
    // The first lane of a per-pixel value is another pixel's: still refused.
    let mut varying = counted_guard_words();
    let at = varying.len() - 3;
    varying.splice(at..at, [0x7e200508]); // v_readfirstlane_b32 s16, v8
    assert!(!per_quad_only(&lowered(&varying)));
    assert!(super::super::translate(&pixel(&varying)).is_err());
}

#[test]
fn converge_only_execz_arms_with_predicated_quad_broadcasts() {
    use super::super::pixel_quad::converge_swizzle_arms;
    let words = [
        0xbf88_0003, // s_cbranch_execz past the broadcast and move
        0xd8d4_8055,
        0x0400_0001, // ds_swizzle_b32 v4, v1, broadcast lane 1
        0x7e0a_0304, // v_mov_b32 v5, v4
        0xbf81_0000,
    ];
    for (offset, word, converged) in [
        (0, words[0], true),
        (0, 0xbf88_0001, false), // target is the second word of the broadcast
        (0, 0xbf89_0003, false), // EXECNZ has the opposite sense
        (1, 0xd8d4_804e, false), // different source per lane
        (3, 0xbe85_0387, false), // scalar write must skip the arm when EXEC is empty
    ] {
        let mut input = words;
        input[offset] = word;
        let mut code = disassemble(&pixel(&input).isa);
        let original = code[0].mnemonic.clone();
        converge_swizzle_arms(&mut code);
        assert_eq!(code[0].mnemonic, if converged { "s_nop" } else { &original });
    }
}

mod wave_or {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/pixel_wave_or_fixture.rs"));
}

/// A console pixel wave holds whichever quads were ready, so a 64-lane OR in a
/// pixel program runs over the host wave instead of being refused (run 589:
/// the last null stand-in, PS 52e73faa).
#[test]
fn a_pixel_wave_or_runs_over_the_host_wave() {
    let t = super::super::translate(&pixel(&wave_or::words(0x38))).expect("translated");
    assert_eq!(t.profile, "ps_6_6");
    assert_eq!(t.required_wave_size, None);
    assert_eq!(t.hlsl.matches("WaveActiveBitOr(").count(), 1, "{}", t.hlsl);
    assert!(!t.hlsl.contains("WaveReadLaneAt"), "{}", t.hlsl);
}

/// Repeating an XOR changes its value, so the steps after the first cannot
/// keep the whole-wave result.
#[test]
fn a_pixel_wave_xor_keeps_its_refusal() {
    let error = super::super::translate(&pixel(&wave_or::words(0x3a))).err().expect("refused");
    assert_eq!(error, "wave operation requires complete 64-lane compute waves");
}

/// Any other read of a lane keeps the guest's width.
#[test]
fn host_wave_reductions_admit_only_the_reduction_and_first_lane_reads() {
    let words = wave_or::words(0x38);
    let mut code = lowered(&words);
    assert!(host_wave_reductions(&code));
    // The reduction's own lane-0 read, as a plain read after it.
    let mut lane_read = code.iter().rfind(|i| i.op == super::super::wave_sum::READ_LANE).expect("lane read").clone();
    lane_read.op = 0x360;
    code.insert(code.len() - 1, lane_read);
    assert!(!host_wave_reductions(&code));
}
