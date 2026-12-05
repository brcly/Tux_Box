//! Containers in the console's shader format, built by this test from our own bytes.
//!
//! Nothing here is read from disk: `container()` writes the DXBC directory, the
//! DXIL program header, an XDAT directory whose native sections hold zlib-packed
//! FSSM programs, and each program's stage descriptor and code region. The
//! instruction words are ones we choose, so a failure names the field that was
//! misread instead of a difference from a recording.
//!
//! The reader must follow those bytes: the program count and directory order, the
//! stage number in the DXIL header word, the code region it extracts, and where
//! the end-of-program words stop and a hardware shader's 256-byte code padding
//! starts.

use super::{Dxbc, float64, fssm, xdat};
use crate::container::tests::container_with;
use crate::xdat::tests::{container as xdat_container, xbch};

/// The last dword of a hardware shader's code pads it to a 256-byte block.
const CODE_PADDING: [u8; 4] = 0xbf9f_0000u32.to_le_bytes();
const CODE_BLOCK_BYTES: usize = 256;

/// Every stage directory slot is absent except the one describing the program.
const ABSENT: u64 = 0xdead_beef_dead_beef;
const STAGE_SLOT: usize = 7;
/// FSSM image layout this test writes: the fields `fssm::decode` reads.
const LAYOUT: u64 = 5;
const DESCRIPTOR: usize = 0x80;
const CODE: usize = 0x100;

const S_MOV_B32: u32 = 0xbe80_0000;
const S_NOP: u32 = 0xbf80_0000;
const S_ENDPGM: u32 = 0xbf81_0000;
const NATIVE_PROGRAM: u32 = 13;

/// One program a container should hold: its code words and, optionally, an
/// entry name.
struct Shader {
    words: &'static [u32],
    entry: Option<&'static str>,
}

const fn s_mov(destination: u32, source: u32) -> u32 {
    S_MOV_B32 | (source << 16) | destination
}

/// A program whose code is `shader.words` followed by one s_endpgm, and whose
/// FSSM code region continues with the end-of-program words a producer writes.
fn program(shader: &Shader) -> Vec<u8> {
    let mut code: Vec<u32> = shader.words.to_vec();
    code.push(S_ENDPGM);
    let code_offset = CODE;
    let code_bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();

    // Two end-of-program dwords after the code: the decoder must strip them
    // rather than read them as instructions.
    let mut region = code_bytes;
    region.extend(CODE_PADDING);
    region.extend(CODE_PADDING);

    let entry_size = shader.entry.map_or(0, |name| 20 + name.len());
    let mut image = vec![0u8; CODE + region.len()];
    image[0..8].copy_from_slice(&LAYOUT.to_le_bytes());
    for slot in 0..12 {
        let value = if slot == STAGE_SLOT { DESCRIPTOR as u64 } else { ABSENT };
        image[8 + 8 * slot..16 + 8 * slot].copy_from_slice(&value.to_le_bytes());
    }
    image[DESCRIPTOR..DESCRIPTOR + 8].copy_from_slice(&(code_offset as u64).to_le_bytes());
    image[DESCRIPTOR + 8..DESCRIPTOR + 16].copy_from_slice(&(region.len() as u64).to_le_bytes());
    if let Some(name) = shader.entry {
        let record = CODE - entry_size;
        image[DESCRIPTOR + 0x58..DESCRIPTOR + 0x60].copy_from_slice(&(record as u64).to_le_bytes());
        image[DESCRIPTOR + 0x60..DESCRIPTOR + 0x64].copy_from_slice(&1u32.to_le_bytes());
        image[DESCRIPTOR + 0x64..DESCRIPTOR + 0x68].copy_from_slice(&(entry_size as u32).to_le_bytes());
        image[record + 18..record + 20].copy_from_slice(&(name.len() as u16).to_le_bytes());
        image[record + 20..record + 20 + name.len()].copy_from_slice(name.as_bytes());
    }
    image[code_offset..].copy_from_slice(&region);

    let mut fssm = Vec::from(*b"FSSM");
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(image.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&image);
    fssm
}

/// A DXIL part: the program header word (stage in its high half), the twenty
/// header bytes the reader skips, and the XDAT directory of packed programs.
fn dxil(kind: u16, shaders: &[Shader]) -> Vec<u8> {
    let sections: Vec<(u32, Vec<u8>)> = shaders.iter().map(|s| (NATIVE_PROGRAM, xbch(&program(s)))).collect();
    let mut payload = Vec::new();
    payload.extend_from_slice(&((u32::from(kind) << 16) | 1).to_le_bytes());
    payload.resize(24, 0);
    payload.extend_from_slice(&xdat_container(&sections));
    payload
}

fn container(kind: u16, shaders: &[Shader]) -> Vec<u8> {
    container_with(&[(b"DXIL", &dxil(kind, shaders))])
}

fn programs(bytes: &[u8]) -> (u16, Vec<Vec<u8>>) {
    let directory = Dxbc::parse(bytes).expect("the built container has a DXBC directory");
    let part = directory.chunk(b"DXIL").expect("the built container has a DXIL part");
    let payload = &bytes[part.offset..part.offset + part.size];
    let header = u32::from_le_bytes(payload[..4].try_into().unwrap());
    let programs = xdat::programs(&payload[24..]).expect("the built container has an XDAT directory");
    ((header >> 16) as u16, programs)
}

/// The code a hardware shader interface reports: the extracted region followed
/// by end-of-program dwords up to a whole 256-byte block.
fn reported(decoded: &fssm::Program) -> Vec<u8> {
    let mut code = decoded.isa_data.clone();
    while !code.len().is_multiple_of(CODE_BLOCK_BYTES) {
        code.extend(CODE_PADDING);
    }
    code
}

fn padding_words(code: &[u8], from: usize) -> impl Iterator<Item = &[u8]> {
    code[from..].as_chunks::<4>().0.iter().map(|word| word.as_slice())
}

#[test]
fn reads_the_program_count_stage_and_code_a_container_declares() {
    // Two instructions of our own and one s_nop, then the reader's s_endpgm.
    static WORDS: [u32; 3] = [s_mov(0, 1), s_mov(2, 3), S_NOP];
    let shader = Shader { words: &WORDS, entry: None };
    for kind in [0u16, 5] {
        let (read_kind, programs) = programs(&container(kind, std::slice::from_ref(&shader)));
        assert_eq!(read_kind, kind, "stage number from the DXIL header word");
        assert_eq!(programs.len(), 1, "one native program");
        let decoded = fssm::decode(&programs[0]).expect("the program decodes");
        assert_eq!(decoded.entry, None, "no entry name was written");

        let mut expected: Vec<u8> = WORDS.iter().flat_map(|word| word.to_le_bytes()).collect();
        expected.extend(S_ENDPGM.to_le_bytes());
        assert_eq!(decoded.isa, expected, "the instruction span the region holds");
        // The two end-of-program dwords at the end of the region are not code.
        assert_eq!(decoded.isa_data.len(), expected.len(), "end-of-program words are stripped");

        let code = reported(&decoded);
        assert_eq!(code.len() % CODE_BLOCK_BYTES, 0, "a reported block is whole");
        assert_eq!(&code[..decoded.isa.len()], decoded.isa.as_slice(), "the span starts the block");
        assert_eq!(&code[..decoded.isa_data.len()], decoded.isa_data.as_slice(), "the region starts the block");
        for word in padding_words(&code, decoded.isa_data.len()) {
            assert_eq!(word, CODE_PADDING, "the block is padded with one dword");
        }
    }
}

#[test]
fn follows_two_containers_with_different_counts_stages_and_names() {
    static ONE: [u32; 1] = [s_mov(0, 1)];
    static TWO: [u32; 2] = [s_mov(4, 5), S_NOP];
    static THREE: [u32; 3] = [s_mov(6, 7), s_mov(8, 9), S_NOP];
    let compute = [Shader { words: &ONE, entry: Some("main") }, Shader { words: &THREE, entry: None }];
    let pixel = [Shader { words: &TWO, entry: None }];
    for (kind, shaders) in [(5u16, &compute[..]), (0u16, &pixel[..])] {
        let (read_kind, programs) = programs(&container(kind, shaders));
        assert_eq!(read_kind, kind, "stage number for a {} shader container", shaders.len());
        assert_eq!(programs.len(), shaders.len(), "the directory's program count");
        for (index, shader) in shaders.iter().enumerate() {
            let decoded = fssm::decode(&programs[index]).unwrap_or_else(|reason| panic!("program {index}: {reason}"));
            let mut expected: Vec<u8> = shader.words.iter().flat_map(|word| word.to_le_bytes()).collect();
            expected.extend(S_ENDPGM.to_le_bytes());
            assert_eq!(decoded.isa, expected, "program {index}: its own instruction span");
            assert_eq!(decoded.entry.as_deref(), shader.entry, "program {index}: its own entry name");
        }
    }
}

/// A compute program (stage 5) is asked for under its own key on a host with
/// doubles only when one of its programs decodes a `v_add_f64`.
#[test]
fn finds_a_double_add_in_any_program_of_a_container() {
    // v_add_f64 v[16:17], v[2:3], v[4:5] and v_mul_f64 v[16:17], v[2:3], v[4:5].
    static ADD: [u32; 3] = [s_mov(0, 1), 0xd564_0010, 0x0002_0902];
    static MUL: [u32; 2] = [0xd565_0010, 0x0002_0902];
    static PLAIN: [u32; 2] = [s_mov(0, 1), S_NOP];
    let add = Shader { words: &ADD, entry: None };
    let mul = Shader { words: &MUL, entry: None };
    let plain = Shader { words: &PLAIN, entry: None };
    assert!(float64::adds_f64(&container(5, std::slice::from_ref(&add))));
    assert!(float64::adds_f64(&container(5, &[plain, add])), "the second program adds");
    let plain = Shader { words: &PLAIN, entry: None };
    assert!(!float64::adds_f64(&container(5, &[plain, mul])), "a multiply is not an add");
    assert!(!float64::adds_f64(b"DXBC not a container"));
    assert!(!float64::adds_f64(&[]));
}

#[test]
fn bound_stride_uses_only_the_static_structured_srv_row() {
    use crate::structured_srv::{apply, bindings, request};
    let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
    let mut program = program(&Shader { words: &[0xe0302000, 0x80000100], entry: None });
    // Leave the fixed resource directory free by moving the stage record after the ISA.
    let stage = program.len() - 16;
    program.extend_from_within(16 + DESCRIPTOR..16 + DESCRIPTOR + 0x68);
    let at = 16 + 8 + 8 * STAGE_SLOT;
    program[at..at + 8].copy_from_slice(&(stage as u64).to_le_bytes());
    let user = program.len() - 16;
    program.extend(bytes(&[3, 32, 1, 7, 4]));
    let used = program.len() - 16;
    program.extend(bytes(&[0x300, 32, 7, 16, 0x404]));
    let size = (program.len() - 16) as u64;
    for (at, value) in [(8, size), (0xe8, user as u64), (0xf0, used as u64)] {
        program[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    program[0xf8..0x100].copy_from_slice(&bytes(&[1, 1]));
    let root = bytes(&[2, 1, 24, 0, 0, 0, 0, 0, 36, 1, 44, 0, 1, 7, 3, 0, 4]);
    let psv = bytes(&[0, 1, 24, 5, 3, 7, 7, 12, 0]);
    let mut dxil = bytes(&[5 << 16, 0, 0, 0, 0, 0]);
    dxil.extend(xdat_container(&[(NATIVE_PROGRAM, xbch(&program))]));
    let make = |root: &[u8]| container_with(&[(b"RTS0", root), (b"DXIL", &dxil), (b"PSV0", &psv)]);
    let shader = make(&root);
    let found = bindings(&shader, &root).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].table, found[0].slot, found[0].row, found[0].stride), (0, 4, 0, 16));
    for stride in [4, 28, 2048] {
        let mut result = program.clone();
        apply(&request(&shader, &[(0, stride)]).unwrap(), &mut result).unwrap();
        let mut expected = program.clone();
        expected[16 + used + 12..16 + used + 16].copy_from_slice(&stride.to_le_bytes());
        assert_eq!(result, expected);
    }
    for changes in [vec![(0, 2)], vec![(0, 2052)], vec![(0, 4), (1, 8)], vec![(0, 4), (0, 8)]] {
        let mut result = program.clone();
        assert!(apply(&request(&shader, &changes).unwrap(), &mut result).is_err());
        assert_eq!(result, program);
    }
    let mut volatile = root;
    volatile[60..64].copy_from_slice(&1u32.to_le_bytes());
    assert!(bindings(&make(&volatile), &volatile).unwrap().is_empty());
}

#[test]
fn compute_fma_uses_the_host_double_profile() {
    let fma = Shader { words: &[0xd54b_0007, 0x041a_0b04], entry: None };
    assert!(float64::uses_host_doubles(&container(5, &[fma])));
}

#[test]
fn native_compute_fma_uses_the_same_host_profile() {
    let fspx = |code: &[u32]| {
        let size = 4 * code.len() as u32;
        let header = [u32::from_le_bytes(*b"FSPX"), 1, 1, 32 + size, 6, 32, size, 0];
        let bytes: Vec<u8> = header.iter().chain(code).flat_map(|w| w.to_le_bytes()).collect();
        container_with(&[(b"ACCC", &bytes)])
    };
    assert!(float64::uses_host_doubles(&fspx(&[0xd54b_0007, 0x041a_0b04, S_ENDPGM])));
    // A constant after the executable region must not choose a host profile.
    assert!(!float64::uses_host_doubles(&fspx(&[S_ENDPGM, 0xd54b_0007, 0x041a_0b04])));
}
