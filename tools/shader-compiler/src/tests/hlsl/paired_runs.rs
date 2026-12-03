use super::*;

fn paired(words: &[u32]) -> String {
    let isa: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut ex = super::super::mesh::heap_extract(&[], 0, &isa);
    ex.stage = crate::Stage::Compute;
    ex.required_features = None;
    ex.root_sig = None;
    ex.has_root_sig = false;
    ex.psv_threads = Some([64, 1, 1]);
    ex.isa_preamble = [0, 64, 1, 1];
    ex.has_psv0 = true;
    super::super::translate_paired_wave64(&ex).unwrap().hlsl
}

// gfx1030 wave64, checked with llvm-mc.
const ADD: u32 = 0x0602_0100; // v1 = v0 + v0
const MUL: u32 = 0x1004_0301; // v2 = v1 * v1
const MOV: u32 = 0xbe80_0381; // s0 = 1
const CMP: u32 = 0x7c02_0300; // vcc = v0 < v1
const SELECT: u32 = 0x0206_0501; // v3 = vcc ? v2 : v1
const END: u32 = 0xbf81_0000;

#[test]
fn neighbouring_lane_arithmetic_tests_exec_once() {
    let hlsl = paired(&[ADD, MUL, END]);
    assert_eq!(hlsl.matches("#define TB_P").count(), 1, "{hlsl}");
    assert_eq!(hlsl.matches("if (exec_lo & 1u) {").count(), 1, "{hlsl}");
    // Each lane still runs the two in program order.
    let add = hlsl.find("v1__[tb_h] = asuint(asfloat(v0__[tb_h]) + asfloat(v0__[tb_h]));").expect(&hlsl);
    let mul = hlsl.find("v2__[tb_h] = asuint(asfloat(v1__[tb_h]) * asfloat(v1__[tb_h]));").expect(&hlsl);
    assert!(add < mul, "{hlsl}");
    assert!(!hlsl.contains("TB_L"), "{hlsl}");
}

#[test]
fn a_scalar_instruction_ends_a_run() {
    let hlsl = paired(&[ADD, MOV, MUL, END]);
    assert_eq!(hlsl.matches("#define TB_P").count(), 2, "{hlsl}");
}

#[test]
fn a_mask_write_is_not_merged_and_its_reader_copies_the_new_mask() {
    let hlsl = paired(&[ADD, CMP, SELECT, END]);
    assert_eq!(hlsl.matches("#define TB_L").count(), 1, "{hlsl}");
    assert_eq!(hlsl.matches("#define TB_P").count(), 2, "{hlsl}");
    let ballot = hlsl.find("vcc_lo = WaveActiveBallot(tbm_vcc_lo[0])").expect(&hlsl);
    let copy = hlsl.rfind("uint tbx_vcc_lo[2] = {vcc_lo, vcc_hi};").expect(&hlsl);
    assert!(ballot < copy, "{hlsl}");
}

#[test]
fn only_guarded_single_statements_count_as_pure() {
    let shadow = "    uint exec_lo = (tbx_exec_lo[tb_h] >> tb_pair) & 1u;\n";
    assert!(guarded(&format!("{shadow}    if (exec_lo & 1u) v1__[tb_h] = 0u;\n")));
    assert!(!guarded(shadow));
    assert!(!guarded(&format!("{shadow}    if (exec_lo & 1u) v1__[tb_h] = 0u; v2__[tb_h] = 0u;\n")));
    assert!(!guarded(&format!("{shadow}    if (exec_lo & 1u) {{ v1__[tb_h] = 0u; }}\n")));
    assert!(!guarded(&format!("{shadow}    uint t5 = v0__[tb_h];\n    if (exec_lo & 1u) v1__[tb_h] = t5;\n")));
    assert!(!guarded(&format!("    if (exec_lo & 1u) v1__[tb_h] = 0u;\n{shadow}")));
}

fn pure_block(index: usize, shadow: &str, statement: &str) -> String {
    format!(
        "    {{\n    uint tbx_exec_lo[2] = {{exec_lo, exec_hi}};\n    uint tbx_vcc_lo[2] = {{vcc_lo, vcc_hi}};\n    \
         #define TB_P{index}(tb_h) {{ \\\n    uint exec_lo = (tbx_exec_lo[tb_h] >> tb_pair) & 1u; \\\n    {shadow} \\\n    \
         if (exec_lo & 1u) {statement} \\\n    }}\n    TB_P{index}(0u) TB_P{index}(1u)\n    }}\n"
    )
}

#[test]
fn a_mask_declared_two_ways_ends_a_run() {
    let low = "uint vcc_lo = (tbx_vcc_lo[tb_h] >> tb_pair) & 1u;";
    let both = "uint vcc_lo = (tbx_vcc_lo[tb_h] >> tb_pair) & 1u, vcc_hi = 0u;";
    let same = [pure_block(1, low, "v1__[tb_h] = vcc_lo;"), pure_block(2, low, "v2__[tb_h] = vcc_lo;")].concat();
    assert_eq!(merge(&same).matches("#define").count(), 1, "{}", merge(&same));
    let clash = [pure_block(1, low, "v1__[tb_h] = vcc_lo;"), pure_block(2, both, "v2__[tb_h] = vcc_hi;")].concat();
    assert_eq!(merge(&clash).matches("#define").count(), 2, "{}", merge(&clash));
}

#[test]
fn instruction_comments_move_above_the_run() {
    let low = "uint vcc_lo = (tbx_vcc_lo[tb_h] >> tb_pair) & 1u;";
    let body = [
        "    // 0x0000 v_add_f32\n".to_string(),
        pure_block(1, low, "v1__[tb_h] = 1u;"),
        "    // 0x0004 v_add_f32\n".to_string(),
        pure_block(2, low, "v2__[tb_h] = 2u;"),
    ]
    .concat();
    let merged = merge(&body);
    assert_eq!(merged.matches("#define").count(), 1, "{merged}");
    assert!(merged.starts_with("    // 0x0000 v_add_f32\n    // 0x0004 v_add_f32\n    {\n"), "{merged}");
    assert_eq!(merged.matches("uint tbx_vcc_lo[2]").count(), 1, "{merged}");
    assert_eq!(merged.matches(low).count(), 1, "{merged}");
}
