//! Back-edge hang guards: every translated loop is bounded, barrier loops by a
//! group-uniform budget, and caps follow the stage.
use super::{Emitter, Res};
use crate::loop_guard::*;
use crate::rdna2::{Enc, Insn, disassemble};
use crate::{ShaderExtract, Stage};

// s_buffer_load_dword s2, s[0:3], 0x0 ; s_waitcnt lgkmcnt(0)
const LOAD_BOUND: [u32; 3] = [0xf420_0080, 0xfa00_0000, 0xbf8c_c07f];
// s_add_i32 s3, s3, 1 ; s_cmp_lt_u32 s3, s2 ; s_cbranch_scc1 -3
const SCALAR_LOOP: [u32; 3] = [0x8103_8103, 0xbf0a_0203, 0xbf85_fffd];
// v_add_nc_u32 v1, 1, v1 ; v_cmp_gt_u32 vcc, s2, v1 ; s_cbranch_vccnz -3
const VECTOR_LOOP: [u32; 3] = [0x4a02_0281, 0x7d88_0202, 0xbf87_fffd];
const ENDPGM: u32 = 0xbf81_0000;

pub(super) fn extract(stage: Stage, words: &[u32], threads: [u32; 3]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        flat_inputs: Vec::new(),
        half_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        stage,
        shader_model: (6, 5),
        required_features: None,
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        fssm: Vec::new(),
        entry: Some("main".into()),
        isa_data: isa.clone(),
        isa,
        isa_offset_in_fssm: 0,
        psv_threads: Some(threads),
        isa_preamble: [0, threads[0], threads[1], threads[2]],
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

fn program(body: &[u32]) -> Vec<u32> {
    LOAD_BOUND.iter().chain(body).chain(&[ENDPGM]).copied().collect()
}

/// Emit the skip-flag body of `words` with `mode` applied to the emitter.
fn emit(stage: Stage, words: &[u32], extra: Option<Insn>, mode: impl FnOnce(&mut Emitter<'_>)) -> String {
    let ex = extract(stage, words, [64, 1, 1]);
    let mut insns = disassemble(&ex.isa);
    let names: Vec<&str> = insns.iter().map(|i| i.mnemonic.as_str()).collect();
    assert!(names.contains(&"s_buffer_load_dword"), "{names:?}");
    insns.extend(extra);
    let mut em = Emitter::new(&ex, insns);
    em.is_cs = stage == Stage::Compute;
    // The bound is the first dword of constant buffer 0.
    em.res.insert(0, vec![Res::Cb(0)]);
    em.cb_size.insert(0, 4);
    mode(&mut em);
    em.emit_body(false).expect("emit loop body");
    em.body
}

/// A `tb_radiance_query` pseudo-op marks a probe trace (radiance_probe::prepare).
fn probe_query(words: &[u32]) -> Insn {
    let mut query =
        disassemble(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).pop().expect("s_endpgm");
    query.mnemonic = "tb_radiance_query".into();
    query.enc = Enc::Vop1;
    query.offset = 0x57c;
    query.src.clear();
    query.dst.clear();
    query
}

fn back_edges(body: &str) -> Vec<&str> {
    body.lines().map(str::trim).filter(|l| l.starts_with("} while (")).collect()
}

#[test]
fn caps_follow_the_stage_and_parse_overrides() {
    for stage in [Stage::Vertex, Stage::Pixel, Stage::Mesh, Stage::Amplification, Stage::Geometry] {
        assert_eq!(cap_from(stage, None), 65536, "{stage:?}");
    }
    assert_eq!(cap_from(Stage::Compute, None), 65536);
    assert_eq!(cap_from(Stage::Pixel, Some(" 512 ")), 512);
    assert_eq!(cap_from(Stage::Compute, Some("1000")), 1000);
    // Zero or garbage keeps the default instead of an unbounded or zero-trip loop.
    assert_eq!(cap_from(Stage::Compute, Some("0")), 65536);
    assert_eq!(cap_from(Stage::Mesh, Some("lots")), 65536);
    assert!(enabled_from(None) && enabled_from(Some("1")) && !enabled_from(Some("0")));
    assert_eq!(dispatch_cap(Stage::Compute), cap(Stage::Compute) * 16);
}

#[test]
fn classify_separates_barrier_loops() {
    let barrier = "    GroupMemoryBarrierWithGroupSync();\n";
    assert_eq!(classify(barrier, false, false, false), BackEdge::Group);
    assert_eq!(classify("tb_c9 = (!any(tb_page_ballot(tb_wave_tid, x)));", false, false, false), BackEdge::Group);
    // A wave intrinsic only synchronizes the group under wave64-on-wave32 lowering.
    assert_eq!(classify("s2 = WaveReadLaneFirst(v1);", false, false, false), BackEdge::Lane);
    assert_eq!(classify("s2 = WaveReadLaneFirst(v1);", true, false, false), BackEdge::Group);
    assert_eq!(classify(barrier, false, true, false), BackEdge::Copy);
    assert_eq!(classify(barrier, false, false, true), BackEdge::Bounded);
    assert_eq!(condition(Stage::Compute, BackEdge::Bounded, 4, false), "");
    assert_eq!(
        condition(Stage::Compute, BackEdge::Copy, 4, true),
        format!(" && ++tb_copy_guard4 < {}u", dispatch_cap(Stage::Compute))
    );
}

#[test]
fn memory_bound_loop_is_guarded_in_every_formerly_unguarded_mode() {
    let words = program(&SCALAR_LOOP);
    let lane = format!("&& ++tb_guard < {}u);", cap(Stage::Compute));
    // The default mode takes the structured emitter, whose loops count their own rounds.
    let structured = emit(Stage::Compute, &words, None, |_| {});
    assert!(
        structured.contains(&format!(
            "if (tb_g0 == {cap}u) break; tb_g0 = min(tb_g0 + 1u, {cap}u);",
            cap = cap(Stage::Compute)
        )),
        "{structured}"
    );
    let modes: [(&str, Box<dyn Fn(&mut Emitter<'_>)>, Option<Insn>); 3] = [
        ("wave_cull", Box::new(|em| em.wave_cull = true), None),
        ("light_grid", Box::new(|em| em.light_grid = true), None),
        ("probe_trace", Box::new(|_| {}), Some(probe_query(&words))),
    ];
    for (name, mode, extra) in modes {
        let body = emit(Stage::Compute, &words, extra, mode);
        assert!(!body.contains("[loop] while"), "{name} took the structured emitter: {body}");
        assert_eq!(name == "probe_trace", body.contains("traceProbe("), "{name}: {body}");
        let edges = back_edges(&body);
        assert_eq!(edges.len(), 1, "{name}: {body}");
        assert!(edges[0].ends_with(&lane), "{name}: {}", edges[0]);
    }
}

#[test]
fn barrier_loop_exits_on_the_group_uniform_budget() {
    // In wave-cull programs the vector back edge votes through tb_page_ballot,
    // whose group barriers every invocation must reach on every round.
    let words = program(&VECTOR_LOOP);
    let body = emit(Stage::Compute, &words, None, |em| em.wave_cull = true);
    let edges = back_edges(&body);
    assert_eq!(edges.len(), 1, "{body}");
    assert!(body.contains("tb_page_ballot("), "{body}");
    assert!(body.contains("uint tb_sync_guard = 0u;"), "{body}");
    assert!(edges[0].ends_with(&format!("&& ++tb_sync_guard < {}u);", cap(Stage::Compute))), "{}", edges[0]);
    assert!(!edges[0].contains("tb_guard"), "a per-lane budget in a barrier loop: {}", edges[0]);
    // tb_sync_guard only advances at barrier back edges, nowhere else.
    assert_eq!(body.matches("++tb_sync_guard").count(), 1, "{body}");
}

#[test]
fn graphics_and_compute_back_edges_use_their_own_caps() {
    let words = program(&SCALAR_LOOP);
    for stage in [Stage::Compute, Stage::Pixel, Stage::Vertex] {
        let structured = emit(stage, &words, None, |_| {});
        assert!(structured.contains(&format!("if (tb_g0 == {}u) break;", cap(stage))), "{stage:?}: {structured}");
        // light_grid keeps the skip-flag emitter.
        let skip_flags = emit(stage, &words, None, |em| em.light_grid = true);
        assert!(skip_flags.contains(&format!("&& ++tb_guard < {}u);", cap(stage))), "{stage:?}: {skip_flags}");
    }
    assert_eq!(cap_from(Stage::Pixel, None), 65536);
    assert_eq!(cap_from(Stage::Compute, None), 65536);
    assert_eq!(cap_from(Stage::Pixel, Some("4096")), 4096);
    assert_eq!(dispatch_cap(Stage::Pixel), cap(Stage::Pixel) * 16);
}

#[test]
fn mesh_loop_uses_the_graphics_cap() {
    let words = program(&SCALAR_LOOP);
    let body = emit(Stage::Mesh, &words, None, |em| em.hoist_wave_exchanges = true);
    let edges = back_edges(&body);
    assert_eq!(edges.len(), 1, "{body}");
    assert!(edges[0].ends_with(&format!("&& ++tb_guard < {}u);", cap(Stage::Mesh))), "{}", edges[0]);
}

#[test]
fn nested_structured_loops_share_a_parented_budget() {
    // Two nested scalar loops inside LOAD_BOUND:
    //   0..3: s_buffer_load_dword + waitcnt (3 dwords)
    //   outer head (word 3): s_add_i32 s3, s3, 1 (1 dword)
    //   inner body (word 4..7): s_add_i32 s4, s4, 1 ; s_cmp_lt_u32 s4, s2 ; s_cbranch_scc1 -3
    //   outer latch (word 7..9): s_cmp_lt_u32 s3, s2 ; s_cbranch_scc1 -6
    //   word 9: s_endpgm
    let nested_loops: Vec<u32> = LOAD_BOUND
        .iter()
        .copied()
        .chain([
            0x8103_8103, // s_add_i32 s3, s3, 1
            0x8104_8104, // s_add_i32 s4, s4, 1
            0xbf0a_0204, // s_cmp_lt_u32 s4, s2
            0xbf85_fffd, // s_cbranch_scc1 inner (-3 -> word 4)
            0xbf0a_0203, // s_cmp_lt_u32 s3, s2
            0xbf85_fffa, // s_cbranch_scc1 outer (-6 -> word 3)
            ENDPGM,
        ])
        .collect();

    // Verify single loop does not declare or advance tb_nested_guard.
    let single = emit(Stage::Compute, &program(&SCALAR_LOOP), None, |_| {});
    assert!(!single.contains("tb_nested_guard"), "{single}");

    for stage in [Stage::Compute, Stage::Pixel] {
        let body = emit(stage, &nested_loops, None, |_| {});
        let expected_cap = cap(stage);
        let expected_nested = dispatch_cap(stage);
        assert!(body.contains("uint tb_nested_guard = 0u;"), "{stage:?}: {body}");
        assert!(
            body.contains(&format!("if (tb_g0 == {expected_cap}u) break; tb_g0 = min(tb_g0 + 1u, {expected_cap}u);")),
            "{stage:?}: outer loop should not use tb_nested_guard:\n{body}"
        );
        assert!(
            body.contains(&format!(
                "if (tb_g1 == {expected_cap}u || tb_nested_guard == {expected_nested}u) break; tb_g1 = min(tb_g1 + 1u, {expected_cap}u); tb_nested_guard = min(tb_nested_guard + 1u, {expected_nested}u);"
            )),
            "{stage:?}: inner loop should share tb_nested_guard:\n{body}"
        );
    }
}

#[test]
fn probe_traversal_template_is_bounded() {
    let probe = super::radiance_probe::DECLARATIONS;
    assert!(probe.contains("if (++visits >= TB_LOOP_CAP) query.Abort();"));
    assert_eq!(define(Stage::Compute), format!("#define TB_LOOP_CAP {}u\n", cap(Stage::Compute)));
    let shadow = include_str!("../compute_hlsl/card_direct_shadow.hlsl");
    assert!(shadow.contains("if (++visits >= TB_LOOP_CAP) query.Abort();"));
}
