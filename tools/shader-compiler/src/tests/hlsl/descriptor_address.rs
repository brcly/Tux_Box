//! Loads through a buffer's own address. Encodings are from llvm-mc `-mcpu=gfx1030`.
use super::*;
use crate::meta::{RootParam, RootParamKind, RootRange, RootSig};
use crate::psv::PsvResource;

const END: u32 = 0xbf810000;
const WAIT: u32 = 0xbf8c0070; // s_waitcnt vmcnt(0) lgkmcnt(0)
const DESCRIPTOR: [u32; 2] = [0xf4080202, 0xfa000060]; // s_load_dwordx4 s[8:11], s[4:5], 0x60
const MASK_WORD1: [u32; 2] = [0x8709ff09, 0x0000ffff]; // s_and_b32 s9, s9, 0xffff
const PAGE: u32 = 0x908c8808; // s_lshr_b64 s[12:13], s[8:9], 8
const COPY_PAGE: u32 = 0xbe80030c; // s_mov_b32 s0, s12
const ZERO_HIGH: u32 = 0xbe810380; // s_mov_b32 s1, 0
const BASE: u32 = 0x8f808800; // s_lshl_b64 s[0:1], s[0:1], 8
const FIELD: u32 = 0x8800b000; // s_or_b32 s0, s0, 48
const SCALAR_LOAD: [u32; 2] = [0xf4000500, 0xfa000000]; // s_load_dword s20, s[0:1], 0x0
const KEEP_SCALAR: u32 = 0x7e0c0214; // v_mov_b32 v6, s20
const LOW: [u32; 2] = [0x870eff08, 0xffffff00]; // s_and_b32 s14, s8, 0xffffff00
const HIGH: [u32; 2] = [0x870fff09, 0x000000ff]; // s_and_b32 s15, s9, 0xff
const COPY_ADDRESS: [u32; 2] = [0x7e04020e, 0x7e06020f]; // v_mov_b32 v2, s14; v_mov_b32 v3, s15
const ADD_OFFSET: [u32; 3] = [0xd70f6a02, 0x02020b02, 0x50060680]; // v_add_co_u32 v2, vcc_lo, v2, v5; v_add_co_ci_u32 v3, vcc_lo, 0, v3, vcc_lo
const FLAT_LOAD: [u32; 2] = [0xdc300000, 0x017d0002]; // flat_load_dword v1, v[2:3]
const KEEP_VECTOR: u32 = 0x7e0e0301; // v_mov_b32 v7, v1
const COMPARE: u32 = 0xbf068500; // s_cmp_eq_u32 s0, 5

/// A compute program under one table whose fourth entry, t3, is a raw buffer.
fn program(words: &[&[u32]]) -> ShaderExtract {
    let isa: Vec<u8> = [&words.concat()[..], &[END]].concat().iter().flat_map(|w| w.to_le_bytes()).collect();
    let range = RootRange { range_type: 0, num: 4, base_register: 0, space: 0, offset_in_table: 0 };
    ShaderExtract {
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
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
        isa_preamble: [0, 32, 1, 1],
        has_input_sig: false,
        has_output_sig: false,
        has_psv0: false,
        has_root_sig: true,
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        resources: vec![PsvResource { res_type: 4, space: 0, lower: 3, upper: 3 }],
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: Some(RootSig {
            version: 1,
            flags: 0,
            num_static_samplers: 0,
            static_samplers: Vec::new(),
            params: vec![RootParam { visibility: 0, kind: RootParamKind::Table(vec![range]) }],
        }),
    }
}

fn scalar_read(extra: &[u32]) -> ShaderExtract {
    program(&[
        &DESCRIPTOR,
        &MASK_WORD1,
        &[PAGE, COPY_PAGE, ZERO_HIGH, BASE, FIELD],
        extra,
        &SCALAR_LOAD,
        &[WAIT, KEEP_SCALAR],
    ])
}

#[test]
fn a_scalar_load_through_a_scene_base_reads_the_console_copy() {
    let hlsl = translate(&scalar_read(&[])).unwrap().hlsl;
    // A raw SRV is a title acceleration structure: its base is the scene's
    // offset in the runtime's console-format buffer, which the load reads.
    for line in [
        "s8 = tb_scene_base[0].x;",
        "s9 = 0u;",
        "tb_bvh_heap.Load(t",
        "register(t0, space901)",
        "register(b0, space901)",
    ] {
        assert!(hlsl.contains(line), "{line}: {hlsl}");
    }
    assert!(!hlsl.contains("raw_sbuf3"), "{hlsl}");
}

/// The same program under a root that numbers the scene's slot 234, while the
/// shader's own metadata calls it t356 of space 1 and `row` says the metadata
/// places it in that slot.
fn renumbered_root(row: bool) -> ShaderExtract {
    let mut ex = scalar_read(&[]);
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else { unreachable!() };
    ranges[0].base_register = 231;
    ex.resources = vec![
        PsvResource { res_type: 4, space: 1, lower: 355, upper: 355 },
        PsvResource { res_type: 4, space: 1, lower: 356, upper: 356 },
    ];
    let mut fssm = vec![0u8; 0x100];
    fssm[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    fssm[0xf0..0xf8].copy_from_slice(&0xf0u64.to_le_bytes());
    fssm[0xfc..0x100].copy_from_slice(&u32::from(row).to_le_bytes());
    if row {
        // An SRV at dword 24 of the table in s[4:5].
        fssm.extend([0x300u32, 24, 356, 0, 4 << 8 | 4].iter().flat_map(|w| w.to_le_bytes()));
    }
    let length = (fssm.len() - 16) as u32;
    fssm[8..12].copy_from_slice(&length.to_le_bytes());
    ex.fssm = fssm;
    ex
}

#[test]
fn a_scene_the_root_numbers_differently_keeps_its_own_base() {
    let hlsl = translate(&renumbered_root(true)).unwrap().hlsl;
    for line in ["s8 = tb_scene_base[0].y;", "tb_bvh_heap.Load(t"] {
        assert!(hlsl.contains(line), "{line}: {hlsl}");
    }
}

#[test]
fn a_raw_buffer_that_is_no_scene_does_not_read_the_console_copy() {
    // Nothing says what is in the slot, so it is not taken for a scene at the
    // start of the node buffer.
    if let Ok(out) = translate(&renumbered_root(false)) {
        assert!(!out.hlsl.contains("tb_bvh_heap"), "{}", out.hlsl);
    }
}

#[test]
fn a_flat_load_through_a_scene_base_reads_the_console_copy() {
    let ex = program(&[&DESCRIPTOR, &LOW, &HIGH, &COPY_ADDRESS, &ADD_OFFSET, &FLAT_LOAD, &[WAIT, KEEP_VECTOR]]);
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("tb_bvh_heap.Load(t"), "{hlsl}");
    assert!(!hlsl.contains("tb_code"), "{hlsl}");
}

#[test]
fn a_flat_load_through_a_scene_base_guards_inactive_lanes() {
    let ex = program(&[&DESCRIPTOR, &LOW, &HIGH, &COPY_ADDRESS, &ADD_OFFSET, &FLAT_LOAD, &[WAIT, KEEP_VECTOR]]);
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("(exec_lo & 1u) ? ("), "{hlsl}");
    assert!(hlsl.contains("[branch] if (exec_lo & 1u)"), "{hlsl}");
    let scalar_hlsl = translate(&scalar_read(&[])).unwrap().hlsl;
    assert!(!scalar_hlsl.contains("[branch] if (exec_lo & 1u)"), "{scalar_hlsl}");
}

#[test]
fn a_console_bvh_node_test_guards_inactive_lanes_and_invalid_types() {
    // Load raw descriptor into s[8:11], build its page word in s12, and run
    // image_bvh_intersect_ray on s[12:15] (without a ray-query loop).
    const BVH_INTERSECT: [u32; 5] = [
        0xf198_9f07,
        0x0003_1e18,
        0x0302_0107,
        0x0806_0504,
        0x0000_0a09, // image_bvh_intersect_ray v[30:33], [v24, v7, v1..v6, v8..v10], s[12:15]
    ];
    const KEEP_HIT: u32 = 0x7e0e_031e; // v_mov_b32 v7, v30
    let ex = program(&[&DESCRIPTOR, &MASK_WORD1, &[PAGE], &BVH_INTERSECT, &[WAIT, KEEP_HIT]]);
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("[branch] if (exec_lo & 1u) {"), "{hlsl}");
    assert!(hlsl.contains("= tb_bvh_intersect(tb_bvh_heap,"), "{hlsl}");
    let type_check = hlsl.find("if (type > 1u && type != 4u && type != 5u)").expect("type check");
    let node_load = hlsl.find("nodes.Load4(").expect("nodes.Load4");
    assert!(type_check < node_load, "expected type check before nodes.Load4:\n{hlsl}");
}

#[test]
fn an_address_used_as_data_is_refused() {
    let reason = translate(&scalar_read(&[COMPARE])).err().expect("refused");
    assert!(reason.contains("buffer address used as data"), "{reason}");
}

#[test]
fn a_base_shifted_without_its_high_half_cleared_is_not_an_address() {
    // Without `s_mov_b32 s1, 0` the shift reads whatever s1 held.
    let ex = program(&[&DESCRIPTOR, &MASK_WORD1, &[PAGE, COPY_PAGE, BASE, FIELD], &SCALAR_LOAD, &[WAIT, KEEP_SCALAR]]);
    assert!(translate(&ex).is_err());
}

#[test]
fn a_load_through_a_constant_buffer_base_reads_the_constant_buffer() {
    let mut ex = scalar_read(&[]);
    ex.resources = vec![PsvResource { res_type: 2, space: 0, lower: 0, upper: 0 }];
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else { unreachable!() };
    ranges[0] = RootRange { range_type: 2, num: 4, base_register: 0, space: 0, offset_in_table: 0 };
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("cb3[((t"), "{hlsl}");
}

const SAVE_EXEC: u32 = 0xbe813c01; // s_and_saveexec_b32 s1, s1
const FLOAT_WRITE: u32 = 0x1e34311c; // v_min_f32 v26, v28, v24
const ELSE: u32 = 0x8a7e7e01; // s_andn2_b32 exec_lo, s1, exec_lo
const RESTORE: u32 = 0xbefe0301; // s_mov_b32 exec_lo, s1

fn arm(words: &[u32]) -> bool {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    super::first_arm(&tuxbox_dxbc::rdna2::disassemble(&isa), 1)
}

#[test]
fn a_write_before_the_else_runs_in_some_lanes_only() {
    // The lanes the else arm enables keep the old value.
    assert!(arm(&[SAVE_EXEC, FLOAT_WRITE, ELSE]));
}

#[test]
fn a_write_before_exec_is_restored_is_not_an_arm() {
    assert!(!arm(&[SAVE_EXEC, FLOAT_WRITE, RESTORE]));
}

#[cfg(feature = "direct-dxil")]
#[test]
fn a_buffer_load_overwrites_the_old_address_in_its_destination() {
    // The buffer index v1 is one word. v2 used to hold the low word of
    // another address and now receives the loaded data.
    let ex = program(&[
        &DESCRIPTOR,
        &LOW,
        &HIGH,
        &COPY_ADDRESS,
        &FLAT_LOAD,
        &[0xe0301000, 0x80020201, WAIT, 0x360404a0], // buffer_load_dword v2, v1, s[8:11], 0 offen; v_and_b32 v2, 32, v2
    ]);
    translate_compute_dxil(&ex, false).expect("the mask reads buffer data");
}

#[test]
fn a_heap_selected_scene_uses_the_dispatch_scene_table() {
    let words = [
        0x8f04_8504,
        0xf408_0205,
        0x0800_0000, // s[8:11] = heap[s4 << 5]
        MASK_WORD1[0],
        MASK_WORD1[1],
        PAGE,
        0xf198_9f07,
        0x0003_1e18,
        0x0302_0107,
        0x0806_0504,
        0x0000_0a09,
        WAIT,
        0x7e0e_031e,
        END,
    ];
    let ex = super::heap_resinfo::heap_extract(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("register(t1, space901)"));
    assert!(hlsl.contains("s8 = tb_heap_scene("));
    assert!(hlsl.contains("s9 = 0u;"));
    #[cfg(feature = "direct-dxil")]
    translate_compute_dxil(&ex, false).unwrap();
}

#[test]
fn an_unrelated_heap_page_in_a_ray_shader_is_not_a_scene() {
    // The first fetch reaches the node test. The second is an ordinary
    // buffer whose page is used for a scalar load, under the same shader.
    let words = [
        0x8f04_8504,
        0xf408_0201,
        0x0800_0000,
        MASK_WORD1[0],
        MASK_WORD1[1],
        PAGE,
        0xf198_9f07,
        0x0003_1e18,
        0x0302_0107,
        0x0806_0504,
        0x0000_0a09,
        WAIT,
        0x7e0e_031e,
        0x8f06_8506,
        0xf408_0201,
        0x0c00_0000,
        MASK_WORD1[0],
        MASK_WORD1[1],
        PAGE,
        COPY_PAGE,
        ZERO_HIGH,
        BASE,
        FIELD,
        SCALAR_LOAD[0],
        SCALAR_LOAD[1],
        WAIT,
        KEEP_SCALAR,
        END,
    ];
    let mut ex = super::heap_resinfo::heap_extract(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
    ex.fssm = super::heap_resinfo::fssm_rows(&[[5, 0, 1, 0, 2]]);
    let reason = translate(&ex).err();
    assert!(reason.as_deref().is_some_and(|r| r.contains("does not reach a BVH node test")), "{reason:?}");
}

#[test]
fn a_wide_scalar_load_overwrites_the_heap_address_pair() {
    let words = [0xf410_000a, 0xfa00_0000, MASK_WORD1[0], MASK_WORD1[1], PAGE];
    let isa = words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let insns = tuxbox_dxbc::rdna2::disassemble(&isa);
    assert_eq!(insns[0].mnemonic, "s_load_dwordx16");
    assert!(!heap_page(&insns, 8));
}
