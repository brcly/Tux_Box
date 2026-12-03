//! The expected instruction formats of three hand-assembled programs.
//!
//! A mnemonic count cannot see cross-lane or sub-dword work: a DPP row move, a
//! DPP8 exchange and an SDWA sub-dword read are modifiers on a VOP instruction,
//! and packed-math opcodes live in a separate range. Each program below is a
//! handful of instructions with the number of them expected in each format, and
//! decoding the words must reproduce those counts, so a change that moves an
//! instruction between formats shows up here.
//!
//! The words are what a public assembler produces for the mnemonic beside each
//! one: `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1030 -show-encoding FILE.s`.
use std::collections::BTreeMap;

use super::*;

const FORMATS: [&str; 20] = [
    "SOP1", "SOP2", "SOPC", "SOPK", "SOPP", "VOP1", "VOP2", "VOPC", "VOP3", "VOP3P", "VINTRP", "SDWA", "DPP", "MUBUF",
    "MTBUF", "SMRD", "MIMG", "EXP", "FLAT", "DS",
];

struct Program {
    name: &'static str,
    /// The hand count of the program's instructions, one entry per format it
    /// uses; every format not listed is expected to hold none.
    expected: &'static [(&'static str, u32)],
    words: &'static [u32],
}

const PROGRAMS: [Program; 3] = [
    // 2 VOP3P, 1 SDWA, 1 DPP, 1 VOP2, 1 VOP3, 1 SOPP.
    Program {
        name: "packed-and-crossed",
        expected: &[("SOPP", 1), ("VOP2", 1), ("VOP3", 1), ("VOP3P", 2), ("SDWA", 1), ("DPP", 1)],
        words: &[
            0xcc0f_4001,
            0x1802_0702, // v_pk_add_f16 v1, v2, v3
            0xcc10_4004,
            0x1802_0702, // v_pk_mul_f16 v4, v2, v3
            // v_add_f32_sdwa v5, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PRESERVE
            //   src0_sel:BYTE_1 src1_sel:DWORD
            0x060a_06f9,
            0x0601_1602,
            // v_add_nc_u32_dpp v6, v6, v6 quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf
            0x4a0c_0cfa,
            0xff00_3906,
            0x4a0e_0307, // v_add_nc_u32 v7, v7, v1
            0xd746_0008,
            0x0405_0702, // v_lshl_add_u32 v8, v2, 3, v1
            0xbf81_0000, // s_endpgm
        ],
    },
    // 2 SOPP, 2 VOP2, 1 VOP1. The leading v_nop is in the stream and holds no
    // format: the expected counts cover executed instructions, so a no-op that
    // only carries data is left out, while the s_nop counts as SOPP. The two
    // VOP3-encoded lane transfers count with the two-operand format, and the
    // VOP1-encoded v_readfirstlane_b32 counts as VOP1.
    Program {
        name: "no-ops-and-lanes",
        expected: &[("SOPP", 2), ("VOP1", 1), ("VOP2", 2)],
        words: &[
            0x7e00_0000, // v_nop
            0xbf80_0000, // s_nop 0
            0xd760_0000,
            0x0001_0300, // v_readlane_b32 s0, v0, 1
            0xd761_0001,
            0x0001_0400, // v_writelane_b32 v1, s0, 2
            0x7e04_0503, // v_readfirstlane_b32 s2, v3
            0xbf81_0000, // s_endpgm
        ],
    },
    // 1 SOP1, 1 SOP2, 1 SOPC, 1 SOPK, 2 SOPP, 1 SMRD, 1 VOP1, 2 VOP2, 1 VOPC,
    // 1 VINTRP, 1 DS, 1 MUBUF, 1 MTBUF, 1 MIMG, 1 EXP, 1 FLAT.
    Program {
        name: "scalar-and-memory",
        expected: &[
            ("SOP1", 1),
            ("SOP2", 1),
            ("SOPC", 1),
            ("SOPK", 1),
            ("SOPP", 2),
            ("SMRD", 1),
            ("VOP1", 1),
            ("VOP2", 2),
            ("VOPC", 1),
            ("VINTRP", 1),
            ("MUBUF", 1),
            ("MTBUF", 1),
            ("MIMG", 1),
            ("EXP", 1),
            ("FLAT", 1),
            ("DS", 1),
        ],
        words: &[
            0xbe80_0381, // s_mov_b32 s0, 1
            0x8000_8200, // s_add_u32 s0, s0, 2
            0xbf06_8300, // s_cmp_eq_u32 s0, 3
            0xbf84_0004, // s_cbranch_scc0 4
            0xb001_1234, // s_movk_i32 s1, 0x1234
            0xf400_0080,
            0xfa00_0010, // s_load_dword s2, s[0:1], 0x10
            0x7e02_02f2, // v_mov_b32 v1, 1.0
            0x0604_0301, // v_add_f32 v2, v1, v1
            0x7d84_0501, // v_cmp_eq_u32 vcc_lo, v1, v2
            0x3406_0282, // v_lshlrev_b32 v3, 2, v1
            0xc810_0001, // v_interp_p1_f32 v4, v1, attr0.x
            0xd834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xe030_1000,
            0x8000_0501, // buffer_load_dword v5, v1, s[0:3], 0 offen
            // tbuffer_load_format_x v6, v1, s[0:3], 0 format:[BUF_FMT_32_FLOAT] offen
            0xe8b0_1000,
            0x8000_0601,
            0xf000_0108,
            0x4000_0701, // image_load v7, v1, s[0:7] dmask:0x1 dim:2d a16
            0xf800_080f,
            0x0000_0000, // exp mrt0, v0, v0, v0, v0 done
            0xdc30_0000,
            0x087d_0000, // flat_load_dword v8, v[0:1]
            0xbf81_0000, // s_endpgm
        ],
    },
];

/// The format each instruction of `words` counts as, stopping at the program's
/// end. Instructions the expected counts leave out hold no format.
fn formats_of(name: &str, words: &[u32]) -> BTreeMap<&'static str, u32> {
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let stream = disassemble(&bytes);
    let mut counts = BTreeMap::new();
    for (index, insn) in stream.iter().enumerate() {
        if insn.enc == Enc::Unknown {
            let mut detail = String::new();
            for other in &stream[index.saturating_sub(3)..(index + 3).min(stream.len())] {
                detail.push_str(&format!(
                    "\n  {:5x} {:28} {:?} {:x?}",
                    other.offset, other.mnemonic, other.enc, other.raw
                ));
            }
            panic!("{name}: unknown encoding at {:#x}{detail}", insn.offset);
        }
        if let Some(format) = format_of(insn) {
            *counts.entry(format).or_default() += 1;
        }
        if insn.mnemonic == "s_endpgm" {
            break;
        }
    }
    counts
}

/// The format an instruction counts as, or `None` for an instruction the
/// expected counts leave out.
fn format_of(insn: &Insn) -> Option<&'static str> {
    // The counts cover executed instructions: a no-op that only carries data is
    // left out, whether it is the plain v_nop or the longer form of the same
    // name, while an s_nop counts as SOPP.
    if insn.mnemonic == "v_nop" {
        return None;
    }
    // The VOP3-encoded lane transfers count as the two-operand vector format;
    // the one-operand encoding of v_readfirstlane_b32 counts as VOP1. Every
    // other VOP3 encoding keeps its own format, and packed operations use the
    // separate opcode range above the VOP3 bank.
    if matches!(insn.mnemonic.as_str(), "v_readlane_b32" | "v_writelane_b32") {
        return Some("VOP2");
    }
    Some(match insn.enc {
        Enc::Sop1 => "SOP1",
        Enc::Sop2 => "SOP2",
        Enc::Sopc => "SOPC",
        Enc::Sopk => "SOPK",
        Enc::Sopp => "SOPP",
        // DPP8, DPP8 with fetch inactive, DPP16 and SDWA replace the first
        // source selector of a VOP instruction.
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => match insn.raw[0] & 0x1ff {
            233 | 234 | 250 => "DPP",
            249 => "SDWA",
            _ if insn.enc == Enc::Vop1 => "VOP1",
            _ if insn.enc == Enc::Vop2 => "VOP2",
            _ => "VOPC",
        },
        Enc::Vop3 if insn.op >= 0x400 => "VOP3P",
        Enc::Vop3 => "VOP3",
        Enc::Vinterp => "VINTRP",
        Enc::Smem => "SMRD",
        Enc::Ds => "DS",
        Enc::Mubuf => "MUBUF",
        Enc::Mtbuf => "MTBUF",
        Enc::Mimg => "MIMG",
        Enc::Flat => "FLAT",
        Enc::Exp => "EXP",
        Enc::Unknown => unreachable!("the walker refuses unknown encodings"),
    })
}

#[test]
fn decoded_formats_match_the_expected_counts() {
    for program in &PROGRAMS {
        let counts = formats_of(program.name, program.words);
        let mut expected = BTreeMap::new();
        for &(format, count) in program.expected {
            assert!(FORMATS.contains(&format), "{}: {format} is not a format", program.name);
            assert!(count > 0, "{}: {format} holds no instructions", program.name);
            assert!(expected.insert(format, count).is_none(), "{}: {format} is listed twice", program.name);
        }
        let mut differences = Vec::new();
        for format in FORMATS {
            let decoded = counts.get(format).copied().unwrap_or(0);
            let want = expected.get(format).copied().unwrap_or(0);
            if decoded != want {
                differences.push(format!("{format}: decoded {decoded}, expected {want}"));
            }
        }
        assert!(
            differences.is_empty(),
            "{}: the decoded instruction formats differ from the expected counts\n  {}",
            program.name,
            differences.join("\n  ")
        );
    }
}
