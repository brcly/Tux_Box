//! A group barrier between accesses of one UAV by different threads. Encodings
//! are from llvm-mc `-mcpu=gfx1030 -mattr=+wavefrontsize64`.
use super::*;
use crate::meta::{RootParam, RootParamKind, RootRange, RootSig};
use crate::psv::PsvResource;

const TABLE: [u32; 4] = [
    0xbe800304, // s_mov_b32 s0, s4
    0xbe810380, // s_mov_b32 s1, 0
    0xf4080400, 0xfa000000, // s_load_dwordx4 s[16:19], s[0:1], 0x0
];
const OFFSET: u32 = 0x34020082; // v_lshlrev_b32_e32 v1, 2, v0
const WAIT_LGKM: u32 = 0xbf8cc07f; // s_waitcnt lgkmcnt(0)
const LOAD: [u32; 2] = [0xe0301000, 0x80040201]; // buffer_load_dword v2, v1, s[16:19], 0 offen
const WAIT_VM: u32 = 0xbf8c3f70; // s_waitcnt vmcnt(0)
const BARRIER: u32 = 0xbf8a0000; // s_barrier
const NEIGHBOR: u32 = 0x3a020284; // v_xor_b32_e32 v1, 4, v1
const STORE: [u32; 2] = [0xe0701000, 0x80040201]; // buffer_store_dword v2, v1, s[16:19], 0 offen
const SEVEN: u32 = 0x7e040287; // v_mov_b32_e32 v2, 7
const LDS_WRITE: [u32; 2] = [0xd8340000, 0x00000201]; // ds_write_b32 v1, v2
const ATOMIC: [u32; 2] = [0xe0c81000, 0x80040201]; // buffer_atomic_add v2, v1, s[16:19], 0 offen
const SCALAR_LOAD: [u32; 2] = [0xf4200588, 0xfa000000]; // s_buffer_load_dword s22, s[16:19], 0x0
const FROM_SCALAR: u32 = 0x7e040216; // v_mov_b32_e32 v2, s22
const END: u32 = 0xbf810000; // s_endpgm

/// A 64-thread wave64 program under one table holding raw UAV u0.
fn program(words: &[&[u32]]) -> ShaderExtract {
    let isa: Vec<u8> = [&words.concat()[..], &[END]].concat().iter().flat_map(|w| w.to_le_bytes()).collect();
    let range = RootRange { range_type: 1, num: 1, base_register: 0, space: 0, offset_in_table: 0 };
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
        psv_threads: Some([64, 1, 1]),
        isa_preamble: [0, 64, 1, 1],
        has_input_sig: false,
        has_output_sig: false,
        has_psv0: true,
        has_root_sig: true,
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        resources: vec![PsvResource { res_type: 7, space: 0, lower: 0, upper: 0 }],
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

fn both_forms(ex: &ShaderExtract) -> [String; 2] {
    let native = translate(ex).unwrap().hlsl;
    let paired = paired_wave64::translate_paired_wave64(ex).unwrap().hlsl;
    [native, paired]
}

#[test]
fn a_barrier_between_reads_and_writes_of_one_uav_orders_device_memory() {
    // Each thread reads its word, then overwrites its neighbor's. The guest's
    // wait for the load before S_BARRIER orders the read before the other
    // thread's write. A barrier over group memory alone does not order UAV
    // accesses in D3D12 or SPIR-V.
    let ex = program(&[&TABLE, &[OFFSET, WAIT_LGKM], &LOAD, &[WAIT_VM, BARRIER, NEIGHBOR], &STORE]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("raw_ubuf0.Load("), "{hlsl}");
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
    // An atomic writes the UAV as well.
    let ex = program(&[&TABLE, &[OFFSET, WAIT_LGKM], &LOAD, &[WAIT_VM, BARRIER, NEIGHBOR], &ATOMIC]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn a_barrier_over_group_memory_alone_stays_a_group_barrier() {
    // The UAV is only written: no thread reads what another one writes.
    let ex = program(&[&TABLE, &[OFFSET, SEVEN], &LDS_WRITE, &[WAIT_LGKM, BARRIER], &STORE]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn a_scalar_load_of_the_uav_counts_as_a_read() {
    // The only read is a scalar load of the UAV that the vector store writes.
    let ex = program(&[&TABLE, &[OFFSET], &SCALAR_LOAD, &[WAIT_LGKM, BARRIER, FROM_SCALAR], &STORE]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("raw_ubuf0.Load("), "{hlsl}");
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn an_atomic_after_a_store_reads_the_stored_words() {
    // No ordinary load: the atomic reads what another thread stored before
    // the barrier.
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &STORE, &[WAIT_VM, BARRIER, NEIGHBOR], &ATOMIC]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn a_uav_selected_at_run_time_counts_for_every_candidate() {
    // A scalar branch picks one of two UAVs, then each thread reads its word
    // and overwrites its neighbor's in the chosen one:
    // s_cmp_eq_u32 s20, 0; s_cbranch_scc1 3; s_load_dwordx4 s[16:19], s[0:1], 0x0;
    // s_branch 2; s_load_dwordx4 s[16:19], s[0:1], 0x20.
    const CHOOSE: [u32; 7] = [0xbf068014, 0xbf850003, 0xf4080400, 0xfa000000, 0xbf820002, 0xf4080400, 0xfa000020];
    let mut ex = program(&[&TABLE[..2], &CHOOSE, &[OFFSET, WAIT_LGKM], &LOAD, &[WAIT_VM, BARRIER, NEIGHBOR], &STORE]);
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else { unreachable!() };
    ranges[0].num = 2;
    ex.resources = vec![PsvResource { res_type: 7, space: 0, lower: 0, upper: 1 }];
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("tb_dsel16 =="), "{hlsl}");
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn atomics_alone_keep_the_group_barrier() {
    // Each atomic is atomic in device memory, so their order across the
    // barrier can't be observed without a plain load or store.
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &ATOMIC, &[WAIT_VM, BARRIER, NEIGHBOR], &ATOMIC]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn a_returning_atomic_reads_what_earlier_atomics_added() {
    // Every thread adds to a word, then reads the total back with an atomic
    // that returns the old value after the barrier.
    const FETCH: [u32; 2] = [0xe0c85000, 0x80040201]; // buffer_atomic_add v2, v1, s[16:19], 0 offen glc
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &ATOMIC, &[WAIT_VM, BARRIER, NEIGHBOR], &FETCH]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}
