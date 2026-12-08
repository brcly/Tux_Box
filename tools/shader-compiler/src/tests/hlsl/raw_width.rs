//! Raw buffer transfers stay one dword per HLSL `Load`/`Store`.
//!
//! The MUBUF address is 32-bit (`vaddr + soffset + offset`), so a title can produce an offset
//! that wraps, such as 0xFFFFFFFC. Under vkd3d-proton on NVIDIA, a multi-dword raw load
//! (`Load2`..`Load4`) is lowered through `VK_NV_raw_access_chains`; one 16-byte load at
//! 0xFFFFFFFC lost the device (Xid 109) on an RTX 5080 with Proton Experimental 11.0-20261112.
//! Four 4-byte loads at the same offsets completed and returned zero for the out-of-range word.
//! Merging the per-dword transfers would reintroduce that fault, so this test pins the form.
use super::Emitter;
use super::exec_gated_loads_tests::{exec_tests_of_reads, reads_outside_exec};
use crate::rdna2::disassemble;
use crate::{ShaderExtract, Stage};

fn compute_extract(words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        stage: Stage::Compute,
        shader_model: (6, 0),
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
        output_sig: Vec::new(),
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}

#[test]
fn raw_buffer_transfers_are_emitted_one_dword_at_a_time() {
    // vaddr v2 (OFFEN), vdata v[4:7], srsrc s[8:11], soffset 0.
    let cases = [
        ([0xe038_1000, 0x8002_0402], "buffer_load_dwordx4", "Load"),
        ([0xe078_1000, 0x8002_0402], "buffer_store_dwordx4", "Store"),
    ];
    for (words, mnemonic, op) in cases {
        let ex = compute_extract(&words);
        let insns = disassemble(&ex.isa);
        assert_eq!(insns[0].mnemonic, mnemonic);
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw_transfer_on(&insns[0], "raw_ubuf0", true).unwrap();
        assert_eq!(em.body.matches(&format!("raw_ubuf0.{op}(")).count(), 4, "{mnemonic}:\n{}", em.body);
        for wide in ["2(", "3(", "4("] {
            assert!(!em.body.contains(&format!("{op}{wide}")), "{mnemonic} merged:\n{}", em.body);
        }
    }
}

#[test]
fn guest_barrier_orders_an_in_place_uav_access_across_the_group() {
    use super::Res;
    // An indexed dword load, s_barrier and an indexed dword store.
    let ex = compute_extract(&[0xe030_2000, 0x8002_0400, 0xbf8a_0000, 0xe070_2000, 0x8002_0400]);
    for (input, output, expected) in [
        (Res::Buf(0, true), Res::Buf(0, true), "AllMemoryBarrierWithGroupSync"),
        (Res::Buf(0, false), Res::Buf(0, true), "GroupMemoryBarrierWithGroupSync"),
        // Two UAV registers may view one buffer (`two_uav_registers_may_view_one_buffer`).
        (Res::Buf(0, true), Res::Buf(1, true), "AllMemoryBarrierWithGroupSync"),
    ] {
        let ops = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, ops.clone());
        em.res.insert(0, vec![input]);
        em.res.insert(2, vec![output]);
        em.emit_insn(1, &ops[1], false, None).unwrap();
        assert_eq!(em.body.lines().last().unwrap().trim(), format!("{expected}();"));
    }
}

/// The lines that read `buffer` without testing the lane's EXEC bit first.
fn loads_outside_exec(hlsl: &str, buffer: &str) -> Vec<String> {
    reads_outside_exec(hlsl, &format!("{buffer}.Load("))
}

#[test]
fn raw_loads_read_only_for_lanes_in_exec() {
    // A lane outside EXEC performs no memory access, and its address register can hold
    // anything. vdata v[4:7], srsrc s[8:11], soffset 0: no address register, OFFEN v2,
    // IDXEN v2, IDXEN v2 with OFFEN v3.
    for first in [0xe038_0000u32, 0xe038_1000, 0xe038_2000, 0xe038_3000] {
        let ex = compute_extract(&[first, 0x8002_0402]);
        let insns = disassemble(&ex.isa);
        assert_eq!(insns[0].mnemonic, "buffer_load_dwordx4");
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw_byte_index.insert(insns[0].offset);
        em.raw_transfer_on(&insns[0], "raw_sbuf0", false).unwrap();
        assert_eq!(em.body.matches("raw_sbuf0.Load(").count(), 4, "{first:#x}:\n{}", em.body);
        assert_eq!(loads_outside_exec(&em.body, "raw_sbuf0"), Vec::<String>::new(), "{first:#x}:\n{}", em.body);
        assert_eq!(exec_tests_of_reads(&em.body, "raw_sbuf0.Load("), 1, "one EXEC test per load:\n{}", em.body);
    }
}

#[test]
fn a_stale_address_outside_exec_is_never_read() {
    // ProjectScarlett's skinned mesh programs divide by a meshlet count, which leaves the
    // reciprocal (0xFFFFFF00 / n) in v1, then narrow EXEC to the meshlet's vertices and
    // load at a byte offset only those lanes compute. Read by the other lanes through a
    // root SRV, which has no bounds, the reciprocal faulted the GPU up to 4 GiB past the
    // buffer. Encodings produced by llvm-mc -mcpu=gfx1030.
    let mut ex = compute_extract(&[
        0xbe8b_03ff,
        0x1101_4fac, // s_mov_b32 s11, 0x11014fac: format
        0xbe8a_03c1, // s_mov_b32 s10, -1: count
        0xbe88_030c, // s_mov_b32 s8, s12: low address
        0x8809_ff0d,
        0x0001_0000, // s_or_b32 s9, s13, 0x10000: high address | byte stride
        0x7e04_02ff,
        0x7fff_ff80, // v_mov_b32 v2, 0x7fffff80
        0x7da8_000e, // v_cmpx_gt_u32 s14, v0
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xe030_1000,
        0x8002_0302, // buffer_load_dword v3, v2, s[8:11], 0 offen
        0xbf81_0000,
    ]);
    ex.resources.push(crate::psv::PsvResource { res_type: 4, space: 0, lower: 0, upper: 0 });
    let hlsl = super::translate(&ex).unwrap().hlsl;
    assert_eq!(hlsl.matches("raw_sbuf0.Load(").count(), 1, "{hlsl}");
    assert_eq!(loads_outside_exec(&hlsl, "raw_sbuf0"), Vec::<String>::new(), "{hlsl}");
}

#[test]
fn store_beyond_a_single_srv_range_uses_only_a_corroborated_uav() {
    use crate::meta::{RootParam, RootParamKind, RootRange};
    // Load the descriptor at physical slot 1, then store through it.
    let words = [0xf408_0402u32, 0xfa00_0020, 0xe070_1000, 0x8004_0405, 0xbf81_0000];
    let isa: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut ex = super::mesh::heap_extract(&[[3, 8, 1, 0, 4]], 0, &isa);
    ex.stage = Stage::Compute;
    ex.psv_threads = Some([64, 1, 1]);
    ex.required_features = None;
    // The matching used-resource and PSV rows identify a raw UAV at u0.
    let used_at = (ex.fssm.len() - 16) as u64;
    ex.fssm[0xf0..0xf8].copy_from_slice(&used_at.to_le_bytes());
    ex.fssm[0xfc..0x100].copy_from_slice(&1u32.to_le_bytes());
    ex.fssm.extend([0x303u32, 8, 0, 1, 0x404].into_iter().flat_map(u32::to_le_bytes));
    let size = (ex.fssm.len() - 16) as u32;
    ex.fssm[8..12].copy_from_slice(&size.to_le_bytes());
    ex.resources.push(crate::psv::PsvResource { res_type: 7, space: 0, lower: 0, upper: 0 });
    let root = ex.root_sig.as_mut().unwrap();
    root.version = 2;
    root.params.push(RootParam {
        visibility: 0,
        kind: RootParamKind::Table(vec![RootRange {
            range_type: 0,
            num: 1,
            base_register: 0,
            space: 0,
            offset_in_table: 0,
        }]),
    });
    let hlsl = super::translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("RWByteAddressBuffer raw_ubuf0 : register(u0)"), "{hlsl}");
    assert!(hlsl.contains("raw_ubuf0.Store("), "{hlsl}");

    // Removing the independent user-data record leaves no proof for the uncovered slot.
    ex.fssm[0xf8..0xfc].fill(0);
    assert!(matches!(super::translate(&ex), Err(e) if e.contains("non-UAV table")));
    // An explicit SRV at slot 1 takes precedence even with corroborating metadata.
    ex.fssm[0xf8..0xfc].copy_from_slice(&1u32.to_le_bytes());
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else { unreachable!() };
    ranges[0].num = 2;
    assert!(matches!(super::translate(&ex), Err(e) if e.contains("non-UAV table")));
}

/// Locally constructed linear SRV, followed by both indexed address forms.
/// Encodings produced by llvm-mc -mcpu=gfx1030.
fn indexed_fixture() -> ShaderExtract {
    let mut ex = compute_extract(&[
        0xbe8b_03ff,
        0x1101_4fac, // format
        0xbe8a_03c1, // count
        0xbe88_030c, // low address
        0x8809_ff0d,
        0x0001_0000, // high address | byte stride
        0xe038_2000,
        0x8002_0402, // IDXEN
        0xe038_300c,
        0x8002_0402, // IDXEN + OFFEN, immediate 12
        0xbf81_0000,
    ]);
    ex.resources.push(crate::psv::PsvResource { res_type: 4, space: 0, lower: 0, upper: 0 });
    ex
}

#[test]
fn byte_index_proof_rejects_unknown_stride_and_clobbers() {
    let ex = indexed_fixture();
    let ops = disassemble(&ex.isa);
    assert!(super::raw_index::local_byte_descriptor(&ops[..4], 8));
    assert!(super::raw_index::local_byte_descriptor(&ops[..5], 8));
    assert!(!super::raw_index::local_byte_descriptor(&ops[1..4], 8));
    assert!(!super::raw_index::local_byte_descriptor(&ops[..4], 12));
    let mut wrong = ops[..4].to_vec();
    wrong[3].src[1] = crate::rdna2::Opnd::Literal(0x40000);
    assert!(!super::raw_index::local_byte_descriptor(&wrong, 8));
    wrong = ops[..4].to_vec();
    wrong.push(ops[1].clone()); // clobbers count
    assert!(!super::raw_index::local_byte_descriptor(&wrong, 8));
}

#[test]
fn proven_byte_index_emits_addresses_without_widening_loads() {
    let ex = indexed_fixture();
    let translated = super::translate(&ex).unwrap();
    assert_eq!(translated.hlsl.matches("raw_sbuf0.Load(").count(), 8);
    // Captured by the ordinary test harness; available to the GPU control
    // with --nocapture, without exposing a test-only API in the library.
    println!("BEGIN_HLSL\n{}\nEND_HLSL", translated.hlsl);
    let ops = disassemble(&ex.isa);
    let mut em = Emitter::new(&ex, ops.clone());
    em.resolve_resources().unwrap();
    assert_eq!(em.raw_byte_index.len(), 2);
    assert!(em.raw_byte_index.contains(&ops[4].offset));
    assert!(em.raw_byte_index.contains(&ops[5].offset));
    em.emit_mubuf(4, &ops[4]).unwrap();
    em.emit_mubuf(5, &ops[5]).unwrap();
    assert!(em.body.contains("= v2 + 0x0u + 0u;"), "{}", em.body);
    assert!(em.body.contains("= (v2 + v3) + 0x0u + 12u;"), "{}", em.body);
    assert_eq!(em.body.matches("raw_sbuf0.Load(").count(), 8);
    assert!(!em.body.contains("raw_sbuf0.Load4("));
    assert!(em.regs.contains("v3"));
    em.raw_byte_index.clear();
    assert!(em.emit_mubuf(4, &ops[4]).unwrap_err().contains("stride"));
}

#[test]
fn byte_index_accepts_commuted_stride_one_in_descriptor_high_word() {
    let mut ex = indexed_fixture();
    // gfx1030: s_or_b32 s9, 0x10000, s13
    ex.isa[16..20].copy_from_slice(&0x8809_0dffu32.to_le_bytes());
    ex.isa_data.clone_from(&ex.isa);
    let translated = super::translate(&ex).unwrap();
    assert_eq!(translated.hlsl.matches("raw_sbuf0.Load(").count(), 8);
    println!("BEGIN_HLSL\n{}\nEND_HLSL", translated.hlsl);
    ex.isa[20..24].copy_from_slice(&0x40000u32.to_le_bytes());
    ex.isa_data.clone_from(&ex.isa);
    assert!(super::translate(&ex).is_err());
}

#[test]
fn indexed_descriptor_proof_does_not_cross_a_basic_block() {
    let mut ex = indexed_fixture();
    // Insert an unconditional branch between construction and the load.
    let mut words: Vec<u32> = ex.isa.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    words.insert(6, 0xbf82_0000);
    ex.isa = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ops = disassemble(&ex.isa);
    let mut em = Emitter::new(&ex, ops);
    em.resolve_resources().unwrap();
    assert!(em.raw_byte_index.is_empty());
}

#[test]
fn static_zero_scalar_offset_matches_immediate_descriptor_load() {
    // s_mov_b32 s66, 0; s_load_dwordx4 s[64:67], s[0:1], 0.
    // The offset register overlaps the destination, so the proof must use
    // the value BEFORE the load, not the outgoing dataflow state.
    let variants =
        [[0xbec2_0380, 0xf408_1000, 0xfa00_0000, 0xbf81_0000], [0xbec2_0380, 0xf408_1000, 66u32 << 25, 0xbf81_0000]];
    let mut loads = Vec::new();
    for words in variants {
        let ex = compute_extract(&words);
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns);
        em.resolve_resources().unwrap();
        loads.push(em.dsel_loads.clone());
    }
    assert_eq!(loads[0], loads[1]);
    assert!(!loads[0].is_empty());
    let ex = compute_extract(&[0xbec2_0381, 0xf408_1000, 66u32 << 25, 0xbf81_0000]);
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    let reason = em.resolve_resources().unwrap_err();
    assert!(reason.contains("dynamic soffset unsupported"), "{reason}");
}

#[test]
fn exact_nonzero_scalar_offset_matches_static_descriptor_and_unknown_refuses() {
    // s66 = 32; compare a dynamic encoding with the equivalent immediate.
    let variants =
        [[0xbec2_03a0, 0xf408_1000, 0xfa00_0020, 0xbf81_0000], [0xbec2_03a0, 0xf408_1000, 66u32 << 25, 0xbf81_0000]];
    let mut loads = Vec::new();
    for words in variants {
        let ex = compute_extract(&words);
        let mut em = Emitter::new(&ex, disassemble(&ex.isa));
        em.resolve_resources().unwrap();
        loads.push(em.dsel_loads.clone());
    }
    assert_eq!(loads[0], loads[1]);
    assert_eq!(loads[0].get(&1), Some(&(64, 32)));
    // A path can skip the definition; no constant can be inferred.
    let ex = compute_extract(&[0xbf84_0001, 0xbec2_03a0, 0xf408_1000, 66u32 << 25, 0xbf81_0000]);
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    assert!(em.resolve_resources().unwrap_err().contains("dynamic soffset"));
}

#[test]
fn bounded_runtime_code_offset_uses_real_table_index_without_modulo() {
    // llvm-mc gfx1030: getpc s[8:9]; and s10,s12,3; lshl s10,s10,2;
    // s_load_dword s16,s[8:9],s10 offset:20; endpgm.
    let words = [0xbe881f00, 0x870a830c, 0x8f0a820a, 0xf4000404, 0x14000014, 0xbf810000];
    let mut ex = compute_extract(&words);
    ex.isa_data.extend([11u32, 22, 33, 44].iter().flat_map(|v| v.to_le_bytes()));
    let ops = disassemble(&ex.isa);
    assert_eq!(super::code_offset::prove(&ops, 3, 24, 40), Some(10));
    let translated = super::translate(&ex).unwrap();
    assert!(translated.hlsl.contains("tb_code[t"), "{}", translated.hlsl);
    assert!(!translated.hlsl.contains("% 4u]"), "{}", translated.hlsl);
    assert!(translated.hlsl.contains("s8 + s10 + 0x14u - 24u"), "{}", translated.hlsl);
    println!("BEGIN_HLSL\n{}\nEND_HLSL", translated.hlsl);
    assert_eq!(super::code_offset::prove(&ops, 3, 24, 36), None); // final dword would exceed table
    assert_eq!(super::code_offset::prove(&ops, 3, 24, 24), None); // empty table
    let mut bad = ops.clone();
    bad[2].src[1] = crate::rdna2::Opnd::ConstInt(1);
    assert_eq!(super::code_offset::prove(&bad, 3, 24, 40), None); // unaligned
    let mut bad = ops.clone();
    bad[1].src[1] = crate::rdna2::Opnd::ConstInt(7);
    assert_eq!(super::code_offset::prove(&bad, 3, 24, 40), None); // mask too large
    let mut bad = ops.clone();
    bad[1].dst[0] = crate::rdna2::Opnd::Sgpr(9);
    assert_eq!(super::code_offset::prove(&bad, 3, 24, 40), None); // PC high clobber
    let mut bad = ops.clone();
    bad[3].op = 1; // two dwords: the last possible load crosses the table end
    assert_eq!(super::code_offset::prove(&bad, 3, 24, 40), None);
    let mut bad = ops;
    // A branch entering directly at the load invalidates both proofs.
    let branch = disassemble(&0xbf82_fffcu32.to_le_bytes()).remove(0);
    let mut branch = branch;
    branch.offset = 24;
    bad.push(branch);
    assert_eq!(super::code_offset::prove(&bad, 3, 24, 40), None);
}

#[test]
fn bounded_bitwise_offsets_index_only_complete_aligned_tables() {
    // getpc s[8:9]; and s10,s12,12; combine s10 with a mask;
    // load s16 from PC + 20 + s10. Both masks select bytes 16, 20, 24 and 28.
    let translate = |combine: u32, table_words: u32| {
        let words = [0xbe881f00, 0x870a8c0c, combine, 0xf4000404, 0x14000014, 0xbf810000];
        let mut ex = compute_extract(&words);
        ex.isa_data.extend((0..table_words).flat_map(u32::to_le_bytes));
        super::translate(&ex)
    };
    // OR 16 sets the bank bit. XOR 20 also flips a bit that varies with the index.
    for combine in [0x880a900a, 0x890a940a] {
        assert!(translate(combine, 8).is_ok());
        assert!(translate(combine, 7).is_err());
    }
    for combine in [0x880a810a, 0x890a810a, 0x880a0d0a, 0x890a0d0a] {
        // An immediate 1 makes the offset unaligned. An unconstrained s13 can exceed the table.
        assert!(translate(combine, 8).is_err());
    }
}

#[test]
fn extracted_bit_fields_bound_the_entire_scalar_table_load() {
    // getpc s[8:9]; bfe_u32 s10,s12,field; lshl s10,s10,2;
    // load s16 from PC + 24 + s10. The first table word follows endpgm.
    let translate = |field: u32, table_words: u32| {
        let words = [0xbe881f00, 0x938aff0c, field, 0x8f0a820a, 0xf4000404, 0x14000018, 0xbf810000];
        let mut ex = compute_extract(&words);
        ex.isa_data.extend((0..table_words).flat_map(u32::to_le_bytes));
        super::translate(&ex)
    };
    // Two middle bits, or the two bits remaining after a right shift by 30.
    for field in [0x0002_000b, 0x0020_001e, 0x007f_001e] {
        assert!(translate(field, 4).is_ok(), "field {field:#x}");
        assert!(translate(field, 3).is_err(), "field {field:#x}");
    }
    assert!(translate(0x0000_000b, 1).is_ok()); // Zero width always selects word zero.
    assert!(translate(0x0020_0000, 4).is_err()); // All 32 input bits remain available.
}

fn bounded_cbv_fixture() -> ShaderExtract {
    // gfx1030: and s10,s8,1; lshl s10,s10,5; load descriptor s[16:19]
    // from s[4:5]+s10; buffer_load s20; endpgm.
    let mut ex = compute_extract(&[0x870a8108, 0x8f0a850a, 0xf4080402, 0x14000000, 0xf4200508, 0xfa000000, 0xbf810000]);
    ex.isa_preamble = [0, 1, 1, 1];
    ex.resources.push(crate::psv::PsvResource { res_type: 2, space: 0, lower: 0, upper: 1 });
    ex.root_sig = Some(crate::meta::RootSig {
        version: 1,
        flags: 0,
        num_static_samplers: 0,
        static_samplers: Vec::new(),
        params: vec![crate::meta::RootParam {
            visibility: 0,
            kind: crate::meta::RootParamKind::Table(vec![crate::meta::RootRange {
                range_type: 2,
                num: 2,
                base_register: 0,
                space: 0,
                offset_in_table: 0,
            }]),
        }],
    });
    ex
}

#[test]
fn bounded_dynamic_cbv_descriptors_select_only_reflected_slots() {
    let ex = bounded_cbv_fixture();
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    em.resolve_resources().unwrap();
    assert_eq!(em.dsel_runtime.get(&2), Some(&(16, 4, 10, 0)));
    assert_eq!(em.bsel.get(&3).map(|x| x.1.len()), Some(2));
    let translated = super::translate(&ex).unwrap();
    assert!(translated.hlsl.contains("tb_dsel16 = 0x4000000u | (s10 + 0x0u)"));
    assert!(translated.hlsl.contains("tb_dsel16 == 0x4000020u"));
    println!("BEGIN_HLSL\n{}\nEND_HLSL", translated.hlsl);
    let mut bad = bounded_cbv_fixture();
    bad.resources[0].upper = 0;
    assert!(Emitter::new(&bad, disassemble(&bad.isa)).resolve_resources().is_err());
    let mut bad = bounded_cbv_fixture();
    bad.isa.splice(0..0, 0xbe850380u32.to_le_bytes()); // clobber base high
    assert!(Emitter::new(&bad, disassemble(&bad.isa)).resolve_resources().is_err());
    let mut bad = bounded_cbv_fixture();
    bad.isa.splice(24..24, 0xbe950310u32.to_le_bytes()); // descriptor word escapes
    assert!(Emitter::new(&bad, disassemble(&bad.isa)).resolve_resources().is_err());
    let mut bad = bounded_cbv_fixture();
    bad.isa.splice(0..0, 0xbf820000u32.to_le_bytes()); // control-flow boundary
    assert!(Emitter::new(&bad, disassemble(&bad.isa)).resolve_resources().is_err());
    let mut bad = bounded_cbv_fixture();
    bad.root_sig = None;
    assert!(Emitter::new(&bad, disassemble(&bad.isa)).resolve_resources().is_err());
    let mut bad = bounded_cbv_fixture();
    bad.isa[4..8].copy_from_slice(&0x8f0a840au32.to_le_bytes());
    assert!(Emitter::new(&bad, disassemble(&bad.isa)).resolve_resources().is_err());
}

#[test]
fn extracted_descriptor_index_requires_every_selected_cbv() {
    let mut ex = bounded_cbv_fixture();
    // Extract bit 11 of s8 instead of masking bit zero, then scale the slot by 32.
    ex.isa.splice(0..4, [0x938aff08u32, 0x0001000b].into_iter().flat_map(u32::to_le_bytes));
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    em.resolve_resources().unwrap();
    assert_eq!(em.bsel.get(&3).unwrap().1.len(), 2);
    ex.resources[0].upper = 0;
    assert!(Emitter::new(&ex, disassemble(&ex.isa)).resolve_resources().is_err());
}

#[test]
fn conditional_cbv_offset_checks_both_possible_addresses() {
    let resolves = |select: u32| {
        let mut ex = bounded_cbv_fixture();
        // Test bit 4 of the group ID, then choose a descriptor byte offset into s10.
        ex.isa[..4].copy_from_slice(&0xbf0d8405u32.to_le_bytes());
        ex.isa[4..8].copy_from_slice(&select.to_le_bytes());
        let mut em = Emitter::new(&ex, disassemble(&ex.isa));
        em.resolve_resources().is_ok()
    };
    assert!(resolves(0x850a80a0)); // SCC ? 32 : 0
    assert!(resolves(0x850aa080)); // SCC ? 0 : 32
    assert!(!resolves(0x850aa081)); // unaligned true arm
    assert!(!resolves(0x850ac0a0)); // false arm beyond the reflected range
    assert!(!resolves(0x850a0ca0)); // unbounded false arm in s12
}

#[test]
fn xor_flips_the_dynamic_cbv_slot_within_the_reflected_range() {
    let mut ex = bounded_cbv_fixture();
    // The existing selector is 0 or 32. XOR 32 swaps the two descriptors.
    ex.isa.splice(8..8, 0x890aa00au32.to_le_bytes());
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    em.resolve_resources().unwrap();
    assert_eq!(em.dsel_runtime.get(&3), Some(&(16, 4, 10, 0)));
    assert_eq!(em.bsel.get(&4).unwrap().1.len(), 2);

    ex.resources[0].upper = 0;
    assert!(Emitter::new(&ex, disassemble(&ex.isa)).resolve_resources().is_err());
}

#[test]
fn dynamic_cbv_rejects_incompatible_reflection_and_range_bounds() {
    use crate::meta::RootParamKind;
    for variant in 0..8 {
        let mut ex = bounded_cbv_fixture();
        let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else {
            panic!("fixture root table")
        };
        match variant {
            0 => ranges[0].range_type = 0,           // SRV rather than CBV
            1 => ranges[0].num = 1,                  // second candidate out of bounds
            2 => ranges[0].num = u32::MAX,           // unbounded table
            3 => ranges[0].offset_in_table = 1,      // ambiguous physical base
            4 => ranges[0].base_register = u32::MAX, // register overflow
            5 => ex.resources[0].space = 1,          // reflection space mismatch
            6 => {
                ex.resources.push(crate::psv::PsvResource { res_type: 2, space: 0, lower: 1, upper: 1 });
            } // overlapping reflection
            7 => ex.resources[0].res_type = 4,       // wrong resource class
            _ => unreachable!(),
        }
        let mut em = Emitter::new(&ex, disassemble(&ex.isa));
        assert!(em.resolve_resources().is_err(), "accepted incompatible variant {variant}");
    }
    // A mask with five independently possible bits would expand to 32
    // descriptors; even a large finite range does not bypass the cap.
    let mut ex = bounded_cbv_fixture();
    ex.isa[0..4].copy_from_slice(&0x870a9f08u32.to_le_bytes()); // AND 31
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else {
        panic!("fixture root table")
    };
    ranges[0].num = 32;
    ex.resources[0].upper = 31;
    assert!(Emitter::new(&ex, disassemble(&ex.isa)).resolve_resources().is_err());
}

#[test]
fn third_compute_table_recovers_a_proven_atomic_uav() {
    use crate::meta::{RootParam, RootParamKind, RootRange};
    // s_load_dwordx4 s[16:19], s[6:7], 0x40; buffer_atomic_add v4,v5,s[16:19],0 offen
    let words = [0xf4080403u32, 0xfa000040, 0xe0c81000, 0x80040405, 0xbf810000];
    let isa: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut ex = super::mesh::heap_extract(&[[3, 16, 1, 0, 0x206]], 0, &isa);
    ex.stage = Stage::Compute;
    ex.psv_threads = Some([64, 1, 1]);
    ex.required_features = None;
    let used_at = (ex.fssm.len() - 16) as u64;
    ex.fssm[0xf0..0xf8].copy_from_slice(&used_at.to_le_bytes());
    ex.fssm[0xfc..0x100].copy_from_slice(&1u32.to_le_bytes());
    ex.fssm.extend([0x303u32, 16, 0, 1, 0x20604].into_iter().flat_map(u32::to_le_bytes));
    let size = (ex.fssm.len() - 16) as u32;
    ex.fssm[8..12].copy_from_slice(&size.to_le_bytes());
    ex.resources.push(crate::psv::PsvResource { res_type: 7, space: 0, lower: 0, upper: 0 });
    let root = ex.root_sig.as_mut().unwrap();
    root.version = 2;
    root.params = (0..3)
        .map(|_| RootParam {
            visibility: 0,
            kind: RootParamKind::Table(vec![RootRange {
                range_type: 0,
                num: 1,
                base_register: 0,
                space: 0,
                offset_in_table: 0,
            }]),
        })
        .collect();
    let hlsl = super::translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("RWByteAddressBuffer raw_ubuf0 : register(u0)"), "{hlsl}");
    assert!(hlsl.contains("raw_ubuf0.InterlockedAdd("), "{hlsl}");
    println!("BEGIN_HLSL\n{hlsl}\nEND_HLSL");
    // A real SRV occupying this slot is not evidence that an atomic can write it.
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[2].kind else { unreachable!() };
    ranges[0].num = 3;
    assert!(super::translate(&ex).is_err());
    // An uncovered slot without the independent user-data record is refused.
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[2].kind else { unreachable!() };
    ranges[0].num = 1;
    ex.fssm[0xf8..0xfc].fill(0);
    assert!(super::translate(&ex).is_err());
}

/// Shader metadata names t5, space3, but the pipeline assigns the same
/// root parameter to t1, space3. User SGPRs identify the physical argument.
fn remapped_compute_root_srv() -> ShaderExtract {
    use crate::meta::{RootParam, RootParamKind};
    let mut ex = indexed_fixture();
    let fixture = super::mesh::heap_extract(&[[1, 0, 2, 5, 0x30c]], 0, &ex.isa);
    ex.fssm = fixture.fssm;
    let used_at = (ex.fssm.len() - 16) as u64;
    ex.fssm[0xf0..0xf8].copy_from_slice(&used_at.to_le_bytes());
    ex.fssm[0xfc..0x100].copy_from_slice(&1u32.to_le_bytes());
    ex.fssm.extend([0x100u32, 0, 5, 1, 0x30c04].into_iter().flat_map(u32::to_le_bytes));
    let size = (ex.fssm.len() - 16) as u32;
    ex.fssm[8..12].copy_from_slice(&size.to_le_bytes());
    ex.resources[0].lower = 5;
    ex.resources[0].upper = 5;
    ex.resources[0].space = 3;
    let mut root = fixture.root_sig.unwrap();
    root.flags = 0;
    root.params = (0..3).map(|_| RootParam { visibility: 0, kind: RootParamKind::Table(Vec::new()) }).collect();
    root.params.push(RootParam { visibility: 0, kind: RootParamKind::Descriptor { kind: 3, register: 1, space: 3 } });
    ex.root_sig = Some(root);
    ex
}

#[test]
fn compute_root_srv_uses_the_pipeline_register_not_the_shader_register() {
    let ex = remapped_compute_root_srv();
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    let binding = em.root_raw_srv(12).expect("corroborated root SRV");
    assert!(matches!(binding, super::Res::Raw(1, false)), "{binding:?}");
    let translated = super::translate(&ex).unwrap();
    assert!(translated.hlsl.contains("ByteAddressBuffer raw_sbuf1 : register(t1, space3)"), "{}", translated.hlsl);
    assert!(!translated.hlsl.contains("register(t5, space3)"));
    assert_eq!(translated.hlsl.matches("raw_sbuf1.Load(").count(), 8);
    println!("BEGIN_HLSL\n{}\nEND_HLSL", translated.hlsl);
}

#[test]
fn compute_root_srv_remapping_requires_unambiguous_metadata() {
    use crate::meta::RootParamKind;
    for variant in 0..8 {
        let mut ex = remapped_compute_root_srv();
        match variant {
            0 => ex.fssm[0xf8..0xfc].fill(0),                // missing user row
            1 => ex.resources[0].res_type = 3,               // typed instead of raw
            2 => ex.resources.push(ex.resources[0].clone()), // ambiguous PSV
            3 => {
                ex.root_sig.as_mut().unwrap().params[3].kind =
                    RootParamKind::Descriptor { kind: 4, register: 1, space: 3 }
            }
            4 => ex.root_sig.as_mut().unwrap().params[3].visibility = 5,
            5 => ex.root_sig.as_mut().unwrap().params.truncate(3),
            6 => {
                let n = ex.fssm.len();
                ex.fssm[n - 4..].copy_from_slice(&0x30d04u32.to_le_bytes());
            }
            7 => {
                let n = ex.fssm.len();
                ex.fssm[n - 8..n - 4].copy_from_slice(&2u32.to_le_bytes());
            }
            _ => unreachable!(),
        }
        let mut em = Emitter::new(&ex, disassemble(&ex.isa));
        assert!(em.root_raw_srv(12).is_none(), "accepted invalid case {variant}");
        let ops = disassemble(&ex.isa);
        assert!(em.direct_raw_descriptor(&ops[..4], &Default::default()).is_none(), "accepted invalid case {variant}");
        assert!(super::translate(&ex).is_err(), "translated invalid case {variant}");
    }
}

#[test]
fn a_one_of_n_buffer_is_selected_once_for_both_lanes() {
    // Either of the fixture's two buffers, chosen by a scalar branch, then a per-lane load:
    // s_cmp_eq_u32 s20, 0; s_cbranch_scc1 +3; s_load_dwordx4 s[16:19], s[4:5], 0x0; s_branch +2;
    // s_load_dwordx4 s[16:19], s[4:5], 0x20; buffer_load_dword v1, off, s[16:19], 0 offset:8.
    let mut ex = bounded_cbv_fixture();
    ex.isa = [
        0xbf068014u32,
        0xbf850003,
        0xf4080402,
        0xfa000000,
        0xbf820002,
        0xf4080402,
        0xfa000020,
        0xe0300008,
        0x80040100,
        0xbf810000,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    ex.isa_data = ex.isa.clone();
    ex.isa_preamble = [0, 64, 1, 1];
    let hlsl = crate::hlsl::translate_paired_wave64(&ex).unwrap().hlsl;
    // The scalar choice wraps the two lanes, and each copy reads its own buffer.
    for (choice, buffer) in
        [("if (tb_dsel16 == 0x4000000u) {", "cb0["), ("else if (tb_dsel16 == 0x4000020u) {", "cb1[")]
    {
        let copy = hlsl.split(choice).nth(1).unwrap_or_else(|| panic!("{hlsl}"));
        let copy = &copy[..copy.find("(1u)\n").unwrap()];
        assert!(copy.contains("#define TB_L") && copy.contains(buffer), "{hlsl}");
    }
    // Each copy has a macro of its own.
    let names: Vec<&str> = hlsl
        .lines()
        .filter_map(|line| line.trim().strip_prefix("#define "))
        .map(|d| d.split('(').next().unwrap())
        .collect();
    assert!(names.len() == 2 && names[0] != names[1], "{hlsl}");
}

#[test]
fn two_word_srv_uses_the_bound_stride_regardless_of_entry_name() {
    use std::collections::BTreeMap;
    let mut shader = compute_extract(&[0xbf81_0000]);
    for entry in [None, Some("InstanceCullBuildInstanceIdBufferCS")] {
        shader.entry = entry.map(String::from);
        let mut em = Emitter::new(&shader, disassemble(&shader.isa));
        em.sbuf.insert((false, 0), 2);
        for bytes in [8, 16, 24] {
            super::set_stride_hints(BTreeMap::from([((false, 0, 0), bytes)]));
            let words = em.sbuf_words((false, 0));
            super::set_stride_hints(BTreeMap::new());
            assert_eq!(words * 4, bytes, "stride changed for {entry:?}");
        }
    }
}

#[test]
fn stride_hints_replace_valid_guesses_and_report_refusals() {
    use std::collections::BTreeMap;
    let ex = compute_extract(&[0xbf81_0000]);
    let mut em = Emitter::new(&ex, disassemble(&ex.isa));
    em.sbuf.insert((false, 0), 25); // extent 100 bytes -> default guess 28 words (112 bytes)

    // Without a hint: guesses 28 words and reports extent=100, stride=112.
    let _ = super::take_stride_report();
    super::set_stride_hints(BTreeMap::new());
    assert_eq!(em.sbuf_words((false, 0)), 28);
    assert_eq!(
        super::take_stride_report(),
        vec![super::StrideGuess {
            uav: false,
            register: 0,
            space: 0,
            extent_bytes: 100,
            stride_bytes: 112,
            rejected_hint: None,
        }]
    );

    // Valid hint (multiple of 4 and >= extent): accepted and omitted from report.
    super::set_stride_hints(BTreeMap::from([((false, 0, 0), 104)]));
    assert_eq!(em.sbuf_words((false, 0)), 26);
    assert!(super::take_stride_report().is_empty());

    // Too-small or unaligned hint: rejected, keeps guess, and records rejected_hint.
    super::set_stride_hints(BTreeMap::from([((false, 0, 0), 64)]));
    assert_eq!(em.sbuf_words((false, 0)), 28);
    assert_eq!(
        super::take_stride_report(),
        vec![super::StrideGuess {
            uav: false,
            register: 0,
            space: 0,
            extent_bytes: 100,
            stride_bytes: 112,
            rejected_hint: Some(64),
        }]
    );

    super::set_stride_hints(BTreeMap::new());
}

#[test]
fn typed_count_load_uses_the_lane_address_only_when_idxen_is_set() {
    // GDK controls loading counts[0] and counts[SV_GroupIndex] differ in IDXEN.
    // Both encodings have v0 in VADDR and load a regular typed SRV.
    for (opcode, address) in [(0xe000_0000, "0u"), (0xe000_2000, "v0")] {
        let ex = compute_extract(&[opcode, 0x8001_0100]);
        let ops = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, ops.clone());
        em.res.insert(0, vec![super::Res::TBuf(0, false)]);
        em.emit_mubuf(0, &ops[0]).unwrap();
        assert!(em.body.contains(&format!("stb0[{address}]")), "{}", em.body);
    }
}

#[test]
fn structured_typed_and_cbdyn_mubuf_loads_guard_with_exec_mask() {
    let words = [0xe038_1000, 0x8002_0402]; // buffer_load_dwordx4 v4, v2, s[8:11], 0 offen
    let ex = compute_extract(&words);
    let insns = disassemble(&ex.isa);

    let mut em_sbuf = Emitter::new(&ex, insns.clone());
    em_sbuf.sbuf.insert((false, 0), 4);
    em_sbuf.res.insert(0, vec![super::Res::Buf(0, false)]);
    em_sbuf.emit_mubuf(0, &insns[0]).unwrap();
    let sbuf_loads: Vec<&str> = em_sbuf.body.lines().filter(|line| line.contains("sbuf0[")).collect();
    assert_eq!(sbuf_loads.len(), 4, "{}", em_sbuf.body);
    assert_eq!(reads_outside_exec(&em_sbuf.body, "sbuf0["), Vec::<String>::new(), "{}", em_sbuf.body);
    assert_eq!(exec_tests_of_reads(&em_sbuf.body, "sbuf0["), 1, "one EXEC test per load:\n{}", em_sbuf.body);

    let typed_words = [0xe000_2000, 0x8002_0402]; // buffer_load_format_x v4, v2, s[8:11], 0 idxen
    let ex_tbuf = compute_extract(&typed_words);
    let typed_insns = disassemble(&ex_tbuf.isa);
    let mut em_tbuf = Emitter::new(&ex_tbuf, typed_insns.clone());
    em_tbuf.tbuf.insert((false, 0));
    em_tbuf.res.insert(0, vec![super::Res::TBuf(0, false)]);
    em_tbuf.emit_mubuf(0, &typed_insns[0]).unwrap();
    let tbuf_loads: Vec<&str> = em_tbuf.body.lines().filter(|line| line.contains("stb0[")).collect();
    assert_eq!(tbuf_loads.len(), 1, "{}", em_tbuf.body);
    assert!(tbuf_loads[0].contains("if (exec_lo & 1u)"), "{}", em_tbuf.body);

    // uint-typed UAV MUBUF load also guards its read with the EXEC mask.
    let mut em_utbuf = Emitter::new(&ex_tbuf, typed_insns.clone());
    em_utbuf.tbuf.insert((true, 0));
    em_utbuf.tbuf_uint.insert(0);
    em_utbuf.res.insert(0, vec![super::Res::TBuf(0, true)]);
    em_utbuf.emit_mubuf(0, &typed_insns[0]).unwrap();
    let utbuf_loads: Vec<&str> = em_utbuf.body.lines().filter(|line| line.contains("utb0[")).collect();
    assert_eq!(utbuf_loads.len(), 1, "{}", em_utbuf.body);
    assert!(utbuf_loads[0].contains("if (exec_lo & 1u)"), "{}", em_utbuf.body);

    let mut em_cb = Emitter::new(&ex, insns.clone());
    em_cb.cb_size.insert(0, 4096 * 4);
    em_cb.res.insert(0, vec![super::Res::CbDyn(0)]);
    em_cb.emit_mubuf(0, &insns[0]).unwrap();
    let cb_loads: Vec<&str> = em_cb.body.lines().filter(|line| line.contains("cb0[")).collect();
    assert_eq!(cb_loads.len(), 4, "{}", em_cb.body);
    assert_eq!(reads_outside_exec(&em_cb.body, "cb0["), Vec::<String>::new(), "{}", em_cb.body);
    assert_eq!(exec_tests_of_reads(&em_cb.body, "cb0["), 1, "one EXEC test per load:\n{}", em_cb.body);
}
