//! Conformance of the decoder with recorded console encodings.
//!
//! `fixtures/isa-conformance/expected.txt` holds, for every case, the encoded
//! instruction words and the decode those words are expected to produce. The
//! words are LLVM's encoding of the case text and the expected decode is
//! `llvm-objdump`'s reading of the same object, so the expectations are plain
//! values in the tree and nothing is regenerated at test time.
//!
//! Two naming differences between that text and this decoder are normalised
//! here rather than in the record:
//!
//! * LLVM names the encoding form of an instruction: `_e32` for the 32-bit VOP2
//!   form, `_e64` for the 64-bit VOP3 form, and `_dpp`/`_sdwa` for the modified
//!   forms. The decoder names the operation, so the suffix is dropped from the
//!   expected mnemonic.
//! * LLVM 22 names the low half of the condition register `vcc_lo`; the decoder
//!   reports it as `vcc`.

use super::*;

const RECORD: &str = include_str!("../../../../../fixtures/isa-conformance/expected.txt");

/// Cases whose decoded register order differs from the expected decode. The decoder
/// describes these encodings by base opcode only: a DPP or SDWA modifier
/// hides the instruction's first source, `v_readlane_b32` reports its scalar
/// destination from the vector field, and a VOP3B secondary destination is not
/// named. Tests must fail if one of these starts matching without the lists
/// being shortened.
const OPERAND_GAPS: &[&str] = &[
    "dpp16-quad-perm",
    "dpp16-row-shr",
    "dpp16-row-shr-bound-ctrl",
    "dpp16-row-shr-fi",
    "dpp8-mov",
    "vop3-add-co-u32",
    "wave-readlane-const",
];

/// How many instructions the decoder describes with exactly the expected
/// register list. A drop means an operand regression; raise it when the
/// recorded gaps close.
const EXACT_OPERANDS: usize = 208;

/// Cases whose expected decode carries a modifier the decoder does not name.
/// The decoder reports the base operation only, so these are recorded rather
/// than fixed here. A case that starts or stops losing its modifier fails the
/// test until it moves between these lists.
const MODIFIER_GAPS: &[&str] = &[
    "dpp16-quad-perm",
    "dpp16-row-shr",
    "dpp16-row-shr-bound-ctrl",
    "dpp16-row-shr-fi",
    "dpp8-mov",
    "sdwa-byte-select",
];

/// Modifiers the expected decode names and the decoder drops. Addressing and
/// arithmetic controls such as `offen`, `clamp` and `mul` are not listed: the
/// decoder keeps those in `InsnAux`.
const DROPPED_MODIFIERS: &[&str] = &[
    "abs",
    "bank_mask",
    "bound_ctrl",
    "dpp8",
    "dst_sel",
    "dst_unused",
    "fi",
    "neg",
    "quad_perm",
    "row_bcast",
    "row_mask",
    "row_shr",
    "sext",
    "src0_sel",
    "src1_sel",
];

/// LLVM's encoding-form suffixes; see the module comment.
const ENCODING_SUFFIXES: &[&str] = &["_e32", "_e64", "_dpp", "_sdwa"];

fn base_mnemonic(mnemonic: &str) -> &str {
    for suffix in ENCODING_SUFFIXES {
        if let Some(base) = mnemonic.strip_suffix(suffix) {
            return base;
        }
    }
    mnemonic
}

struct Case {
    id: String,
    compare: String,
    words: Vec<u32>,
    lines: Vec<String>,
}

fn recorded() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in RECORD.lines() {
        if let Some(rest) = line.strip_prefix("case ") {
            let mut fields = rest.split(' ');
            let id = fields.next().unwrap_or_default().to_string();
            let mut compare = "registers".to_string();
            while let (Some(key), Some(value)) = (fields.next(), fields.next()) {
                if key == "compare" {
                    compare = value.to_string();
                }
            }
            cases.push(Case { id, compare, words: Vec::new(), lines: Vec::new() });
        } else if let Some(rest) = line.strip_prefix("bytes ") {
            let case = cases.last_mut().expect("bytes before a case");
            case.words = rest.split_whitespace().map(|word| u32::from_str_radix(word, 16).expect("word")).collect();
        } else if let Some(rest) = line.strip_prefix("line ") {
            cases.last_mut().expect("line before a case").lines.push(rest.trim().to_string());
        }
    }
    assert!(!cases.is_empty(), "the conformance record is empty");
    cases
}

/// Register groups are named by their base register, both here and in the
/// decoder, so `s[4:5]` and `s4` compare equal.
fn groups(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let ch = bytes[index] as char;
        if (ch == 's' || ch == 'v') && bytes.get(index + 1) == Some(&b'[') {
            let close = line[index..].find(']').map(|at| index + at);
            if let Some(close) = close {
                let base: String = line[index + 2..close].chars().take_while(char::is_ascii_digit).collect();
                if !base.is_empty() {
                    out.push(ch);
                    out.push_str(&base);
                    index = close + 1;
                    continue;
                }
            }
        }
        if ch == '['
            && let Some(close) = line[index..].find(']')
        {
            index += close + 1;
            continue;
        }
        out.push(ch);
        index += 1;
    }
    out
}

/// Whether a token names a register. Immediates are left out because the
/// decoder keeps several of them in `aux` rather than among the operands.
fn operand(token: &str) -> bool {
    let token = token.trim_end_matches(',');
    let mut chars = token.chars();
    matches!(chars.next(), Some('s' | 'v'))
        && chars.clone().next().is_some_and(|ch| ch.is_ascii_digit())
        && chars.all(|ch| ch.is_ascii_digit())
        || matches!(token, "vcc" | "vcc_lo" | "vcc_hi" | "exec" | "exec_hi" | "exec_lo" | "m0" | "null")
}

fn operands(line: &str) -> Vec<String> {
    let named = groups(line);
    named
        .split_whitespace()
        .skip(1)
        .map(|token| token.trim_end_matches(',').to_string())
        .filter(|token| operand(token))
        // LLVM's name for the low half of the condition register.
        .map(|token| if token == "vcc_lo" { "vcc".to_string() } else { token })
        .collect()
}

/// Whether the expected decode names a modifier this line that the decoder drops.
fn has_modifier(line: &str) -> bool {
    groups(line)
        .split_whitespace()
        .skip(1)
        .map(|token| token.split([':', '[']).next().unwrap_or_default())
        .any(|name| DROPPED_MODIFIERS.contains(&name))
}

/// The decoder's operands, in the order the expected decode lists them.
fn rendered(insn: &Insn) -> Option<Vec<String>> {
    let mut tokens = Vec::with_capacity(insn.dst.len() + insn.src.len());
    for operand in insn.dst.iter().chain(&insn.src) {
        tokens.push(match *operand {
            Opnd::Sgpr(register) => format!("s{register}"),
            Opnd::Vgpr(register) => format!("v{register}"),
            Opnd::VccLo => "vcc".into(),
            Opnd::VccHi => "vcc_hi".into(),
            Opnd::ExecLo => "exec".into(),
            Opnd::ExecHi => "exec_hi".into(),
            Opnd::M0 => "m0".into(),
            // A scalar compare has no destination in the expected decode.
            Opnd::Scc => return None,
            Opnd::Null => "null".into(),
            // Immediates and raw selectors are compared only through the
            // mnemonic and instruction boundaries.
            Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) | Opnd::Raw(_) | Opnd::Temp(_) => continue,
        });
    }
    Some(tokens)
}

#[test]
fn decodes_every_recorded_case_as_expected() {
    let mut modifiers = Vec::new();
    let mut operand_gaps = Vec::new();
    let mut exact = 0;
    let mut extra = 0;
    let mut missing = 0;
    let mut differences = Vec::new();
    let mut compared = 0;
    for case in recorded() {
        let bytes: Vec<u8> = case.words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let stream = disassemble(&bytes);
        assert_eq!(
            stream.len(),
            case.lines.len(),
            "{}: {} instructions for {} expected lines",
            case.id,
            stream.len(),
            case.lines.len()
        );
        let dwords: usize = stream.iter().map(|insn| insn.dwords).sum();
        assert_eq!(dwords, case.words.len(), "{}: instruction boundaries cover the whole program", case.id);
        for (insn, line) in stream.iter().zip(&case.lines) {
            let expected = base_mnemonic(line.split_whitespace().next().unwrap_or_default());
            assert_eq!(insn.mnemonic, expected, "{}: mnemonic at {:#x}", case.id, insn.offset);
            if case.compare != "registers" {
                continue;
            }
            if let Some(ours) = rendered(insn) {
                let theirs = operands(line);
                if theirs.len() <= ours.len() && ours[..theirs.len()] == theirs[..] {
                    compared += 1;
                    if ours.len() > theirs.len() {
                        extra += 1;
                    } else if ours.len() < theirs.len() {
                        missing += 1;
                    } else {
                        exact += 1;
                    }
                } else if OPERAND_GAPS.contains(&case.id.as_str()) {
                    operand_gaps.push(case.id.clone());
                } else {
                    differences.push(format!(
                        "{} at {:#x}: decoder {ours:?}, expected {theirs:?} ({line})",
                        case.id, insn.offset
                    ));
                }
            }
            if has_modifier(line) {
                modifiers.push(case.id.clone());
            }
        }
    }
    assert!(differences.is_empty(), "operand differences:\n{}", differences.join("\n"));
    assert!(compared > 100, "only {compared} instructions compared by operand");
    assert!(
        exact >= EXACT_OPERANDS,
        "{exact} instructions match the expected registers exactly, expected at least {EXACT_OPERANDS} \
         ({extra} name extra registers, {missing} name fewer)"
    );
    for (name, actual, expected) in
        [("modifier", &mut modifiers, MODIFIER_GAPS), ("operand", &mut operand_gaps, OPERAND_GAPS)]
    {
        actual.sort();
        actual.dedup();
        let expected: Vec<&str> = expected.to_vec();
        assert_eq!(
            actual.as_slice(),
            expected.as_slice(),
            "the set of cases with a recorded {name} difference changed"
        );
    }
}
