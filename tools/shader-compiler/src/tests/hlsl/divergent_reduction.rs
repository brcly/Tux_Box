//! A reduction behind control flow that some lanes skip.
//!
//! The console branches once per wave, so every lane a reduction reads is at the
//! reduction. The translator branches once per thread, so where neither the
//! targeted guards nor the whole-wave analysis can show that the wave arrives
//! together, the permute tree is replaced by the one whole-wave intrinsic that
//! computes the same value (see `hlsl::wave_alloc::lower_divergent_reductions`).
use super::*;

mod fixture {
    include!("../../../examples/support/wave_guard_fixture.rs");
}

/// The native `s_or_saveexec_b32`, DPP and lane-read sum of v0 into s7, or the
/// same tree with the reduction opcode of `fixture::extrema`'s `operation`.
fn reduction_words(operation: &str) -> Vec<u32> {
    let shader = if operation == "sum" { fixture::shader(32).0 } else { fixture::extrema(32, operation) };
    let insns = crate::rdna2::disassemble(&shader.isa);
    // The fixture's second copy of the tree measures whether the first ran.
    let end = insns.iter().find(|i| matches!(i.mnemonic.as_str(), "s_cmp_eq_u32" | "s_endpgm")).unwrap().offset / 4;
    shader.isa[..end * 4].chunks(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

/// A branch on a per-lane predicate (`v_cmp_eq_u32 vcc_lo, v1, v1`) past the
/// whole program, then `body` and an exit. `mask_as_number` puts a lane mask into
/// a scalar add first, which the whole-wave analysis refuses, so the reduction has
/// to be translated without it.
fn behind_a_per_lane_branch(body: &[u32], mask_as_number: bool) -> ShaderExtract {
    let skip = body.len() + 1;
    let misuse = [0xbe81_037e, 0x8002_8101]; // s_mov_b32 s1, exec_lo; s_add_u32 s2, s1, 1
    let words = [
        if mask_as_number { &misuse[..] } else { &[] },
        &[0x7d84_0301, 0xbf87_0000 | skip as u32], // s_cbranch_vccnz exit
        body,
        &[0xbf81_0000],
    ]
    .concat();
    compute_shader(&words)
}

/// A 32-thread compute program holding `words`.
fn compute_shader(words: &[u32]) -> ShaderExtract {
    let (mut shader, _, _): (ShaderExtract, _, _) = fixture::shader(32);
    assert!(matches!(shader.stage, Stage::Compute));
    shader.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    shader
}

#[test]
fn a_group_sum_behind_a_per_lane_branch_is_a_whole_wave_sum() {
    let translated = translate(&behind_a_per_lane_branch(&reduction_words("sum"), true))
        .expect("a group sum behind a per-lane branch");
    // The whole wave runs the region: the branch is the wave's decision, so every
    // lane reaches the intrinsic and the guest's own select gives the lanes it
    // left inactive the sum's identity.
    assert!(translated.hlsl.contains("WaveActiveSum(v2)"), "{}", translated.hlsl);
    assert!(translated.hlsl.contains("WaveActiveAnyTrue((vcc_lo & 1u) != 0u)"), "{}", translated.hlsl);
    assert!(translated.hlsl.contains("((s0 & 1u) != 0u) ? v0 : 0x0u"), "{}", translated.hlsl);
    // The permute tree is gone, and so is its per-lane lane read.
    assert!(!translated.hlsl.contains("WaveGetLaneIndex() ^ 1u"), "{}", translated.hlsl);
    // A group runs as whole 32-lane waves, so the host wave is the guest's.
    assert_eq!(translated.required_wave_size, Some(32));
}

#[test]
fn extreme_reductions_behind_a_per_lane_branch_keep_their_identity() {
    for (operation, intrinsic, select, identity) in [
        ("umin", "WaveActiveMin(v2)", "? v0 : 0xffffffffu", "0xffffffffu"),
        ("umax", "WaveActiveMax(v2)", "? v0 : 0x0u", "0x0u"),
        ("smin", "WaveActiveMin(asint(v2))", "? v0 : v4", "0x7fffffffu"),
        ("smax", "WaveActiveMax(asint(v2))", "? v0 : v4", "0x80000000u"),
        ("fmin", "WaveActiveMin(asfloat(v2))", "? v0 : v4", "0x7f800000u"),
        ("fmax", "WaveActiveMax(asfloat(v2))", "? v0 : v4", "0xff800000u"),
    ] {
        let translated = translate(&behind_a_per_lane_branch(&reduction_words(operation), true))
            .unwrap_or_else(|e| panic!("{operation}: {e}"));
        let hlsl = &translated.hlsl;
        assert!(hlsl.contains(intrinsic), "{operation}: {hlsl}");
        // The guest's own select is kept, with the operation's identity for the
        // lanes it left inactive: an inline constant where the compiler used one,
        // and v4 where it filled a register instead.
        assert!(hlsl.contains(select), "{operation}: no `{select}`: {hlsl}");
        assert!(hlsl.contains(identity), "{operation}: the identity must be {identity}: {hlsl}");
        assert!(!hlsl.contains("WaveGetLaneIndex() ^ 1u"), "{operation}: {hlsl}");
    }
}

#[test]
fn a_uniform_reduction_keeps_its_per_lane_form() {
    // Nothing crosses the tree, so the existing per-lane lowering stays: the
    // generalisation only fills the arm the refusal used to take.
    let translated = translate(&compute_shader(&reduction_words("sum"))).expect("uniform sum");
    assert!(translated.hlsl.contains("WaveGetLaneIndex() ^ 1u"), "{}", translated.hlsl);
    assert!(!translated.hlsl.contains("WaveActiveSum("), "{}", translated.hlsl);
    let translated = translate(&compute_shader(&reduction_words("umin"))).expect("uniform min");
    assert!(!translated.hlsl.contains("WaveActiveMin(v2)"), "{}", translated.hlsl);
}

#[test]
fn a_partial_wave_group_is_still_refused() {
    // 48 threads are one whole console wave and a half: the last wave is partial,
    // and a host wave that holds lanes of two guest waves would reduce the wrong
    // lanes, so the group must be a whole number of waves.
    let mut shader = behind_a_per_lane_branch(&reduction_words("sum"), true);
    shader.isa_preamble = [0, 48, 1, 1];
    let error = match translate(&shader) {
        Ok(translated) => panic!("a partial wave group translated: {}", translated.hlsl),
        Err(error) => error,
    };
    assert!(error.contains("complete 32-lane compute waves"), "{error}");
}
