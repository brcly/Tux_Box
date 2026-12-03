use super::emit::RegionEmitter;
use super::{BasicBlock, DominatorTree, FlowGraph, LoopForest, Terminator};
use crate::hlsl::translate;
use crate::{ShaderExtract, Stage};

fn block(line: &str, term: Terminator) -> BasicBlock {
    BasicBlock { lines: vec![line.to_string()], term }
}

fn run_graph(blocks: Vec<BasicBlock>) -> Option<String> {
    let exit = blocks.len();
    let mut succs = vec![Vec::new(); exit + 1];
    for (i, b) in blocks.iter().enumerate() {
        match &b.term {
            Terminator::Exit => succs[i].push(exit),
            Terminator::Jump(t) => succs[i].push(*t),
            Terminator::Branch { taken, fallthrough, .. } => {
                succs[i].push(*taken);
                succs[i].push(*fallthrough);
            }
        }
    }
    let g = FlowGraph { blocks, succs, exit };
    let dom = DominatorTree::build(&g.succs, 0);
    let forest = LoopForest::build(&g.succs, &dom).ok()?;
    let (mut em, top) = RegionEmitter::new(&g, &forest).ok()?;
    em.emit_top(&top).ok()?;
    Some(em.lines.join("\n"))
}

#[test]
fn emits_structured_diamond_if_else() {
    let hlsl = run_graph(vec![
        block("v0 = 1u;", Terminator::Branch { cond: "scc != 0u".into(), taken: 1, fallthrough: 2 }),
        block("v1 = 10u;", Terminator::Jump(3)),
        block("v1 = 20u;", Terminator::Jump(3)),
        block("v2 = v1;", Terminator::Exit),
    ])
    .expect("structured diamond");
    assert!(hlsl.contains("if (scc != 0u) {"), "{hlsl}");
    assert!(hlsl.contains("} else {"), "{hlsl}");
    assert!(!hlsl.contains("tb_pc"), "{hlsl}");
    assert!(hlsl.contains("v2 = v1;"), "{hlsl}");
}

#[test]
fn emits_natural_loop_with_break_and_continue() {
    let hlsl = run_graph(vec![
        block("v0 = 0u;", Terminator::Jump(1)),
        block("v0 += 1u;", Terminator::Branch { cond: "scc == 0u".into(), taken: 4, fallthrough: 2 }),
        block("v1 = v0;", Terminator::Branch { cond: "v0 == 0u".into(), taken: 1, fallthrough: 3 }),
        block("v2 = v1;", Terminator::Jump(1)),
        block("v3 = v2;", Terminator::Exit),
    ])
    .expect("structured loop");
    assert!(hlsl.contains("[loop] while (true) { if (tb_g0 == 65536u) break;"), "{hlsl}");
    assert!(hlsl.contains("break;"), "{hlsl}");
    assert!(hlsl.contains("if (v0 != 0u) {"), "{hlsl}");
    assert!(hlsl.contains("v2 = v1;"), "{hlsl}");
    assert!(hlsl.contains("v3 = v2;"), "{hlsl}");
}

#[test]
fn detects_irreducible_loop_cleanly() {
    // Entry 0 -> (1 or 2); 1 <-> 2 (two entries into cycle = irreducible).
    let res = run_graph(vec![
        block("v0 = 0u;", Terminator::Branch { cond: "scc != 0u".into(), taken: 1, fallthrough: 2 }),
        block("v1 = 1u;", Terminator::Branch { cond: "v0 == 0u".into(), taken: 2, fallthrough: 3 }),
        block("v2 = 2u;", Terminator::Branch { cond: "v0 == 1u".into(), taken: 1, fallthrough: 3 }),
        block("v3 = 3u;", Terminator::Exit),
    ]);
    assert!(res.is_none());
}

#[test]
fn emits_loop_whose_only_exit_is_iteration_guard() {
    // 0 -> 1; 1 <-> 2 with no exit edge out of {1, 2}.
    let hlsl = run_graph(vec![
        block("v0 = 0u;", Terminator::Jump(1)),
        block("v1 += 1u;", Terminator::Branch { cond: "scc != 0u".into(), taken: 2, fallthrough: 1 }),
        block("v2 = v1;", Terminator::Jump(1)),
    ])
    .expect("guard-only loop stays structured");
    // The watchdog counts inside the body: a `for` header's induction
    // variable costs DXC's loop passes time and changes nothing in the DXIL.
    assert!(hlsl.contains("uint tb_g0 = 0u;\n"), "{hlsl}");
    assert!(
        hlsl.contains("[loop] while (true) { if (tb_g0 == 65536u) break; tb_g0 = min(tb_g0 + 1u, 65536u);"),
        "{hlsl}"
    );
    assert!(!hlsl.contains("[loop] for (uint tb_g"), "{hlsl}");
    assert!(hlsl.contains("v2 = v1;"), "{hlsl}");
}

#[test]
fn loop_guard_steps_through_min_so_dxc_finds_no_trip_count() {
    // An `n += 1` counter is an induction variable whose exit DXC's scalar
    // evolution solves for every loop, and then walks every user of the
    // loop's header values. The `min` never changes the count (the check
    // before it leaves the count below the cap) but hides the induction.
    let hlsl = run_graph(vec![
        block("v0 = 0u;", Terminator::Jump(1)),
        block("v1 += 1u;", Terminator::Branch { cond: "scc != 0u".into(), taken: 1, fallthrough: 2 }),
        block("v2 = v1;", Terminator::Exit),
    ])
    .expect("structured loop");
    assert!(hlsl.contains("if (tb_g0 == 65536u) break; tb_g0 = min(tb_g0 + 1u, 65536u);"), "{hlsl}");
    assert!(!hlsl.contains("tb_g0 += 1u"), "{hlsl}");
}

#[test]
fn deep_nesting_keeps_a_bounded_indent() {
    // A chain of 20 nested diamonds: each block branches into a further
    // branch or the shared exit block.
    let n = 20;
    let mut blocks = Vec::new();
    for i in 0..n {
        blocks.push(block(
            &format!("v{i} = {i}u;"),
            Terminator::Branch { cond: format!("s{i} != 0u"), taken: i + 1, fallthrough: n + 1 },
        ));
    }
    blocks.push(block("v_last = 1u;", Terminator::Jump(n + 1)));
    blocks.push(block("v_end = 2u;", Terminator::Exit));
    let hlsl = run_graph(blocks).expect("nested diamonds");
    assert!(hlsl.contains("v_last = 1u;"), "{hlsl}");
    let widest = hlsl.lines().map(|l| l.len() - l.trim_start().len()).max().unwrap_or(0);
    assert_eq!(widest, 4 + 2 * 8, "{hlsl}");
}

#[test]
fn lowers_reducible_interleaved_loops() {
    // Two back-edges to distinct headers where the CFG remains reducible:
    // 0 -> 1 -> 2 -> 3 (back to 1 or continue to 4) -> 4 (back to 2 or exit to 5).
    // Note: header 2 is dominated by 1, and back-edge 4->2 targets 2 (not dominated by 4, dominated by 2).
    let hlsl = run_graph(vec![
        block("v0 = 0u;", Terminator::Jump(1)),
        block("v1 = 1u;", Terminator::Jump(2)),
        block("v2 = 2u;", Terminator::Jump(3)),
        block("v3 = 3u;", Terminator::Branch { cond: "scc != 0u".into(), taken: 1, fallthrough: 4 }),
        block("v4 = 4u;", Terminator::Branch { cond: "scc == 0u".into(), taken: 2, fallthrough: 5 }),
        block("v5 = 5u;", Terminator::Exit),
    ]);
    // 1..=3 and 2..=4 have interleaved textual bounds; LoopForest identifies whether reducible.
    // Wait: loop 2 has natural body {2,3,4} entered only at 2? No, 1->2 enters externally, and 3->1->2.
    // So body for header 2 is {2,3,4} (entry 1->2 at header 2), while body for header 1 is {1,2,3,4} (proper nesting!).
    let hlsl = hlsl.expect("nested reducible loops with interleaved textual back-edges");
    assert!(hlsl.contains("[loop] while (true) { if (tb_g0 == 65536u) break;"), "{hlsl}");
    assert!(hlsl.contains("v5 = 5u;"), "{hlsl}");
}

#[test]
fn translates_branching_compute_program_with_structured_cfg() {
    // RDNA2 compute shader with a forward diamond branch and backward loop:
    //   0: s_cmp_eq_u32 s0, 0           (bf00_0000 -wait / wait, let's encode real SOPC)
    //   Using explicit RDNA2 SOPC / SOP1 / VOP1 / SOPP opcodes:
    let words: [u32; 9] = [
        0xbf00_0000 | 0x80,               // s_cmp_eq_u32 s0, 0
        0xbf84_0002,                      // s_cbranch_scc0 +2 -> insn 4 (+2 dwords after pc+4)
        0x7e00_0281,                      // v_mov_b32 v0, 1
        0xbf82_0001,                      // s_branch +1 -> insn 5
        0x7e00_0282,                      // v_mov_b32 v0, 2
        0x7e02_0280,                      // v_mov_b32 v1, 0
        (0xbf00_0000 | (1 << 16)) | 0x80, // s_cmp_eq_u32 s0, 1
        0xbf85_fffe,                      // s_cbranch_scc1 -2 -> insn 5
        0xbf81_0000,                      // s_endpgm
    ];
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ex = ShaderExtract {
        stage: Stage::Compute,
        shader_model: (6, 6),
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
        flat_inputs: Vec::new(),
        half_inputs: Vec::new(),
        flat_outputs: Vec::new(),
    };
    let out = translate(&ex).expect("structured CFG compute translation");
    assert!(out.hlsl.contains("if (scc == 0u)"), "{}", out.hlsl);
    assert!(out.hlsl.contains("} else {"), "{}", out.hlsl);
    assert!(out.hlsl.contains("[loop] while (true) { if (tb_g"), "{}", out.hlsl);
    assert!(!out.hlsl.contains("tb_skip"), "{}", out.hlsl);
    assert!(!out.hlsl.contains("tb_pc"), "{}", out.hlsl);
    // A program whose structured form is over the compiler budget is translated
    // again without it (`xshader`'s main): the earlier form, and nothing else changes.
    let flat = super::without(|| translate(&ex)).expect("translation without structured CFG");
    assert!(!flat.hlsl.contains("[loop] while (true) { if (tb_g"), "{}", flat.hlsl);
    assert!(flat.hlsl.contains("tb_skip"), "{}", flat.hlsl);
    let again = translate(&ex).expect("structured CFG after the retry");
    assert_eq!(again.hlsl, out.hlsl, "the switch is only on inside `without`");
    // The structured form has the larger compiler budget; the skip chain keeps the old one.
    assert_eq!(crate::hlsl::hlsl_budget(&out.hlsl), crate::hlsl::MAX_STRUCTURED_HLSL_BYTES);
    assert_eq!(crate::hlsl::hlsl_budget(&flat.hlsl), crate::hlsl::MAX_HLSL_BYTES);
}
