//! Loop round reports: with the report UAV in a compute root, each guarded
//! loop notes its rounds under its program's key.
use super::{Emitter, Res};
use crate::meta::{RootParam, RootParamKind, RootSig};
use crate::rdna2::disassemble;
use crate::{ShaderExtract, Stage};
use tuxbox_dxbc::loop_report::key;

// s_buffer_load_dword s2, s[0:3], 0x0 ; s_waitcnt lgkmcnt(0)
const LOAD_BOUND: [u32; 3] = [0xf420_0080, 0xfa00_0000, 0xbf8c_c07f];
// s_add_i32 s3, s3, 1 ; s_cmp_lt_u32 s3, s2 ; s_cbranch_scc1 -3
const SCALAR_LOOP: [u32; 3] = [0x8103_8103, 0xbf0a_0203, 0xbf85_fffd];
const ENDPGM: u32 = 0xbf81_0000;
const PROGRAM: u32 = 0xb3078;

fn report_root() -> RootSig {
    RootSig {
        version: 2,
        flags: 0,
        params: vec![RootParam {
            visibility: 0,
            kind: RootParamKind::Descriptor {
                kind: 4,
                register: tuxbox_dxbc::loop_report::REGISTER,
                space: tuxbox_dxbc::loop_report::SPACE,
            },
        }],
        num_static_samplers: 0,
        static_samplers: Vec::new(),
    }
}

fn extract(stage: Stage, root: Option<RootSig>) -> ShaderExtract {
    let words: Vec<u32> = LOAD_BOUND.iter().chain(&SCALAR_LOOP).chain(&[ENDPGM]).copied().collect();
    let mut ex = super::loop_guard_tests::extract(stage, &words, [64, 1, 1]);
    ex.has_root_sig = root.is_some();
    ex.root_sig = root;
    ex
}

/// The body of the scalar loop in the form `form` chooses, and the header.
fn emit(ex: &ShaderExtract, form: impl FnOnce(&mut Emitter<'_>)) -> (String, String) {
    crate::loop_report::with_program(PROGRAM, || {
        let mut em = Emitter::new(ex, disassemble(&ex.isa));
        em.is_cs = ex.stage == Stage::Compute;
        em.res.insert(0, vec![Res::Cb(0)]);
        em.cb_size.insert(0, 4);
        form(&mut em);
        let header = if em.loop_report.is_some() { crate::loop_report::header() } else { String::new() };
        (em.body, header)
    })
}

#[test]
fn a_structured_loop_notes_its_own_count() {
    let (body, header) = emit(&extract(Stage::Compute, Some(report_root())), |em| em.emit_body(false).unwrap());
    let site = key(PROGRAM, 0);
    assert!(body.contains(&format!("tb_g0 = min(tb_g0 + 1u, 65536u); tb_loop_note({site}u, tb_g0);")), "{body}");
    assert!(header.contains("RWByteAddressBuffer tb_loop_report : register(u1, space32766);"), "{header}");
    assert!(header.contains("void tb_loop_note(uint key, uint rounds)"), "{header}");
}

#[test]
fn a_skip_flag_loop_counts_from_its_entry() {
    let (body, _) = emit(&extract(Stage::Compute, Some(report_root())), |em| {
        em.light_grid = true;
        em.emit_body(false).unwrap();
    });
    assert!(!body.contains("[loop] while"), "took the structured emitter: {body}");
    let site = body
        .lines()
        .find_map(|line| line.trim().strip_prefix("bool tb_c")?.strip_suffix(" = false;")?.parse::<usize>().ok())
        .expect("a skip-flag loop");
    let reset = body.find(&format!("tb_lr{site} = 0u;\n")).expect("reset on entry");
    let entry = body[reset..].find("do {").expect("loop entry") + reset;
    let tick = body.find(&format!("if (tb_c{site}) tb_loop_tick({}u, tb_lr{site});", key(PROGRAM, site as u32)));
    assert!(tick.is_some_and(|at| at > entry), "{body}");
}

#[test]
fn the_dispatcher_counts_passes_that_restart_at_one_block() {
    let (body, _) = emit(&extract(Stage::Compute, Some(report_root())), |em| em.emit_body_dispatch(false, 0).unwrap());
    assert!(body.contains("uint tb_lr_at = 0xffffffffu, tb_lr = 0u;"), "{body}");
    let base = key(PROGRAM, 0);
    assert!(body.contains(&format!("tb_loop_tick({base}u | (tb_pc & 0xfffu), tb_lr);")), "{body}");
}

#[test]
fn without_the_report_uav_or_outside_compute_nothing_is_noted() {
    for ex in [extract(Stage::Compute, None), extract(Stage::Pixel, Some(report_root()))] {
        let (body, header) = emit(&ex, |em| em.emit_body(false).unwrap());
        assert!(!body.contains("tb_loop_") && !body.contains("tb_lr"), "{body}");
        assert!(header.is_empty());
    }
}

/// The whole translated program with the report root compiles with DXC, as
/// the runtime compiles it.
#[test]
fn a_reporting_program_compiles() {
    // s_mov_b32 s2, 64 ; s_mov_b32 s3, 0 ; the scalar loop ; s_endpgm
    let words: Vec<u32> = [0xbe82_03c0, 0xbe83_0380].iter().chain(&SCALAR_LOOP).chain(&[ENDPGM]).copied().collect();
    let mut ex = super::loop_guard_tests::extract(Stage::Compute, &words, [64, 1, 1]);
    ex.has_root_sig = true;
    ex.root_sig = Some(report_root());
    let hlsl = crate::loop_report::with_program(PROGRAM, || crate::hlsl::translate(&ex)).unwrap().hlsl;
    assert!(hlsl.contains(&format!("tb_loop_note({}u,", key(PROGRAM, 0))), "{hlsl}");
    let Some(dxc) = std::env::var_os("DXC") else { return };
    let dir = std::env::temp_dir().join(format!("tuxbox-loop-report-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("report.hlsl");
    std::fs::write(&source, &hlsl).unwrap();
    let run = std::process::Command::new(dxc).args(["-T", "cs_6_5", "-E", "main"]).arg(&source).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(run.status.success(), "{}\n{hlsl}", String::from_utf8_lossy(&run.stderr));
}
