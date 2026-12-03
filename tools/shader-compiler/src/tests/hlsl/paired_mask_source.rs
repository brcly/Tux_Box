use super::*;

fn paired(words: &[u32]) -> String {
    attempt(words).unwrap()
}

fn attempt(words: &[u32]) -> Result<String, String> {
    let isa: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut ex = super::super::mesh::heap_extract(&[], 0, &isa);
    ex.stage = Stage::Compute;
    ex.required_features = None;
    ex.root_sig = None;
    ex.has_root_sig = false;
    ex.psv_threads = Some([64, 1, 1]);
    ex.isa_preamble = [0, 64, 1, 1];
    ex.has_psv0 = true;
    super::super::translate_paired_wave64(&ex).map(|translated| translated.hlsl)
}

/// The one instruction, followed by the end of the program.
fn instruction(words: &[u32]) -> Result<String, String> {
    attempt(&[words, &END].concat())
}

/// The lines between the block's opening brace and its end, for the first block that holds `text`.
fn block<'a>(hlsl: &'a str, text: &str) -> &'a str {
    let at = hlsl.find(text).unwrap_or_else(|| panic!("{text}\n{hlsl}"));
    let start = hlsl[..at].rfind("\n    {\n").unwrap();
    &hlsl[start..at + hlsl[at..].find("\n    TB_L").unwrap()]
}

// gfx1030 wave64, checked with llvm-mc.
const END: [u32; 1] = [0xbf810000];
// s0 = 0x3f000000; s[0:1] = s0 < v0 (f32); v1 = s[0:1] ? 1 : 0
const SAME: [u32; 6] = [0xbe8003ff, 0x3f000000, 0xd4010000, 0x00020000, 0xd5010001, 0x00010280];
// s2 = 0x3f000000; s[0:1] = s2 < v0
const OTHER: [u32; 4] = [0xbe8203ff, 0x3f000000, 0xd4010000, 0x00020002];
// vcc_lo = 0x3f000000; vcc = vcc_lo < v0
const VCC: [u32; 4] = [0xbeea03ff, 0x3f000000, 0x7c02006a, 0xbf800000];

#[test]
fn a_compare_reads_the_scalar_its_mask_replaces() {
    let hlsl = paired(&[&SAME[..], &END].concat());
    assert!(hlsl.contains("uint tbs_s0 = s0, tbs_s1 = s1;"), "{hlsl}");
    let block = block(&hlsl, "uint tbs_s0 = s0");
    assert!(block.contains("uint s0 = tbs_s0, s1 = tbs_s1;"), "{block}");
    assert!(!block.contains("uint s0 = 0u"), "{block}");
}

#[test]
fn a_mask_that_is_no_source_still_starts_clear() {
    let hlsl = paired(&[&OTHER[..], &END].concat());
    assert!(!hlsl.contains("tbs_"), "{hlsl}");
    assert!(hlsl.contains("uint s0 = 0u, s1 = 0u;"), "{hlsl}");
}

#[test]
fn a_compare_reads_vcc_as_a_scalar() {
    let hlsl = paired(&[&VCC[..], &END].concat());
    assert!(hlsl.contains("uint vcc_lo = tbs_vcc_lo, vcc_hi = tbs_vcc_hi;"), "{hlsl}");
    assert!(!hlsl.contains("uint tbx_vcc_lo[2]"), "{hlsl}");
}

#[test]
fn every_form_that_writes_a_mask_reads_its_registers_first() {
    let pair = |words: &[u32], low: &str, high: &str, read: &str| {
        let hlsl = instruction(words).unwrap();
        assert!(hlsl.contains(&format!("uint tbs_{low} = {low}, tbs_{high} = {high};")), "{hlsl}");
        assert!(hlsl.contains(&format!("uint {low} = tbs_{low}, {high} = tbs_{high};")), "{hlsl}");
        assert!(hlsl.contains(read), "{read}\n{hlsl}");
        // The mask itself still comes from the active lanes only.
        let mask = format!("{low} = WaveActiveBallot(tbm_{low}[0]).x & tbx_exec_lo[0];");
        assert!(hlsl.contains(&mask), "{mask}\n{hlsl}");
    };
    // s[0:1] = s1 < v0
    pair(&[0xd4010000, 0x00020001], "s0", "s1", "uint2(0u, s1)");
    // s[0:1] = s0 > s1
    pair(&[0xd4040000, 0x00000200], "s0", "s1", "uint2(0u, s0), uint2(0u, s1)");
    // s[0:1] = s[0:1] < v[2:3] (f64)
    pair(&[0xd4210000, 0x00020400], "s0", "s1", "uint2(s0, s1)");
    // s[0:1] = s0 < v0 (f16)
    pair(&[0xd4c90000, 0x00020000], "s0", "s1", "uint2(0u, s0)");
    // s[0:1] = class of s0, in v0
    pair(&[0xd4880000, 0x00020000], "s0", "s1", "tb_cmp_class((uint2(0u, s0)).y");
    // s[0:1] = low half of s0 < v0 (SDWA)
    pair(&[0x7c0200f9, 0x06848000], "s0", "s1", "((s0 >> 0) & 0xffffu)");
    // vcc = vcc_hi < v0
    pair(&[0x7c02006b], "vcc_lo", "vcc_hi", "uint2(0u, vcc_hi)");
    // v1, s[0:1] = s0 + v0, and the same with VCC
    pair(&[0xd70f0001, 0x00020000], "s0", "s1", "= s0 + v0__[tb_h]");
    pair(&[0xd70f6a01, 0x0002006a], "vcc_lo", "vcc_hi", "= vcc_lo + v0__[tb_h]");
    // v[6:7], s[0:1] = s0 * v0 + v[4:5], and the same with VCC
    pair(&[0xd5760006, 0x04120000], "s0", "s1", "= s0 * v0__[tb_h]");
    pair(&[0xd5766a06, 0x0412006a], "vcc_lo", "vcc_hi", "= vcc_lo * v0__[tb_h]");
}

#[test]
fn a_compare_into_exec_reads_outer_scalars() {
    // exec = s0 < v0
    let hlsl = instruction(&[0x7c220000]).unwrap();
    assert!(!hlsl.contains("tbs_") && !hlsl.contains("tbx_s0"), "{hlsl}");
}

#[test]
fn each_of_two_compares_reads_what_the_one_before_left() {
    // s[0:1] = s0 < v0, twice
    let hlsl = instruction(&[0xd4010000, 0x00020000, 0xd4010000, 0x00020000]).unwrap();
    let reads: Vec<usize> = hlsl.match_indices("uint tbs_s0 = s0, tbs_s1 = s1;").map(|(at, _)| at).collect();
    let writes: Vec<usize> = hlsl.match_indices("s0 = WaveActiveBallot(tbm_s0[0]).x").map(|(at, _)| at).collect();
    assert!(reads.len() == 2 && writes.len() == 2, "{hlsl}");
    assert!(reads[0] < writes[0] && writes[0] < reads[1] && reads[1] < writes[1], "{hlsl}");
}

#[test]
fn vcc_as_a_value_is_not_a_lane_bit() {
    for (words, read) in [
        // v1 = vcc_lo + v0; v1 = vcc_hi; v1 = mad(vcc_lo, v0, v2)
        (&[0x0602006a][..], "asfloat(vcc_lo) + "),
        (&[0x7e02026b], "= vcc_hi;"),
        (&[0xcc200001, 0x040a006a], "mad(asfloat(vcc_lo)"),
        // s[4:5] = vcc_lo < v0
        (&[0xd4010004, 0x0002006a], "uint2(0u, vcc_lo)"),
        // v1 = s[0:1] ? v0 : vcc_lo
        (&[0xd5010001, 0x0002006a], ": vcc_lo;"),
    ] {
        let hlsl = instruction(words).unwrap();
        assert!(hlsl.contains(read), "{read}\n{hlsl}");
        assert!(!hlsl.contains("tbx_vcc_lo") && !hlsl.contains("uint vcc_lo = ("), "{hlsl}");
    }
}

#[test]
fn a_mask_operand_is_still_the_lanes_bit() {
    for (words, mask) in [
        // v1 = vcc ? v0 : s0; v1 = s[0:1] ? v0 : s2
        (&[0x02020000][..], "vcc_lo"),
        (&[0xd5010001, 0x00020002], "s0"),
        // v1, s[0:1] = v0 + v0 + s[0:1]; v1, vcc = s0 + v0 + vcc
        (&[0xd5280001, 0x00020100], "s0"),
        (&[0x50020000], "vcc_lo"),
        // v1 = div_fmas(s0, v2, v3)
        (&[0xd56f0001, 0x040e0400], "vcc_lo"),
    ] {
        let hlsl = instruction(words).unwrap();
        assert!(hlsl.contains(&format!("uint {mask} = (tbx_{mask}[tb_h] >> tb_pair) & 1u")), "{mask}\n{hlsl}");
        assert!(!hlsl.contains("tbs_"), "{hlsl}");
    }
}

#[test]
fn a_register_that_is_mask_and_value_at_once_is_refused() {
    for (words, reason) in [
        // v1 = s[0:1] ? v0 : s0, and s1; v1 = vcc ? v0 : vcc_lo
        (&[0xd5010001, 0x00020000][..], "reads s0 as a mask and as a value"),
        (&[0xd5010001, 0x00020001], "reads s0 as a mask and as a value"),
        (&[0x0202006a], "reads VCC as a mask and as a value"),
        // v1, s[2:3] = s0 + v0 + s[0:1]; v1, vcc = vcc_lo + v0 + vcc
        (&[0xd5280201, 0x00020000], "reads s0 as a mask and as a value"),
        (&[0x5002006a], "reads VCC as a mask and as a value"),
        // v1 = div_fmas(vcc_lo, v2, v3)
        (&[0xd56f0001, 0x040e046a], "reads VCC as a mask and as a value"),
        // v1 = exec_lo; s[0:1] = exec_lo < v0
        (&[0x7e02027e], "reads EXEC as a value"),
        (&[0xd4c10000, 0x0002007e], "reads EXEC as a value"),
    ] {
        let error = instruction(words).unwrap_err();
        assert!(error.contains(reason), "{reason}: {error}");
    }
}
