//! A group barrier between UAV accesses by different threads. Encodings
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
fn two_uav_registers_may_view_one_buffer() {
    // Each thread reads its word of u0, then writes its neighbor's in u1: the
    // two views may describe the same buffer.
    const LOAD_U1: [u32; 2] = [0xf408_0500, 0xfa00_0020]; // s_load_dwordx4 s[20:23], s[0:1], 0x20
    const STORE_U1: [u32; 2] = [0xe070_1000, 0x8005_0201]; // buffer_store_dword v2, v1, s[20:23], 0 offen
    let mut ex = program(&[&TABLE, &LOAD_U1, &[OFFSET, WAIT_LGKM], &LOAD, &[WAIT_VM, BARRIER, NEIGHBOR], &STORE_U1]);
    let RootParamKind::Table(ranges) = &mut ex.root_sig.as_mut().unwrap().params[0].kind else { unreachable!() };
    ranges[0].num = 2;
    ex.resources = vec![PsvResource { res_type: 7, space: 0, lower: 0, upper: 1 }];
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("raw_ubuf0.Load("), "{hlsl}");
        assert!(hlsl.contains("raw_ubuf1.Store("), "{hlsl}");
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn atomics_alone_keep_the_group_barrier() {
    // Two adds commute, so their order across the barrier can't change the
    // result.
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &ATOMIC, &[WAIT_VM, BARRIER, NEIGHBOR], &ATOMIC]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn an_exchange_and_an_add_do_not_commute() {
    // Each thread exchanges 7 into its word, then adds 1 to its neighbor's
    // after the barrier: every word must end as 8, so the exchange must land
    // first although neither atomic returns a value.
    const SWAP: [u32; 2] = [0xe0c0_1000, 0x8004_0201]; // buffer_atomic_swap v2, v1, s[16:19], 0 offen
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &SWAP, &[WAIT_VM, BARRIER, NEIGHBOR], &ATOMIC]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("InterlockedExchange("), "{hlsl}");
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn stores_on_both_sides_of_a_barrier_are_ordered() {
    // Each thread stores its word, then its neighbor's: the second store must
    // land last.
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &STORE, &[WAIT_VM, BARRIER, NEIGHBOR], &STORE]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
    }
}

#[test]
fn one_store_in_a_loop_meets_itself_across_the_barrier() {
    // The store runs before the barrier in one pass and after it in the
    // previous one: s_cmp_eq_u32 s20, 0; s_cbranch_scc0 back to the store.
    const LOOP: [u32; 5] = [WAIT_VM, BARRIER, NEIGHBOR, 0xbf06_8014, 0xbf84_fff9];
    let ex = program(&[&TABLE, &[OFFSET, SEVEN, WAIT_LGKM], &STORE, &LOOP]);
    for hlsl in both_forms(&ex) {
        assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
        assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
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

/// s4 = s4 << 5; then per access: s[16:23] = heap[s4 + offset]; an image op through s[16:23].
fn heap_program(load_offset: u32, store_offset: u32) -> ShaderExtract {
    let words = [
        0x8f04_8504, // s_lshl_b32 s4, s4, 5
        0xf40c_0405, // s_load_dwordx8 s[16:23], s[10:11], s4 offset:load_offset
        0x0800_0000 | load_offset,
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xf000_1108,
        0x0004_0001, // image_load v0, v[1:2], s[16:23] dmask:0x1 dim:2D
        WAIT_VM,
        BARRIER,
        0xf40c_0405, // s_load_dwordx8 s[16:23], s[10:11], s4 offset:store_offset
        0x0800_0000 | store_offset,
        0xbf8c_c07f,
        0xf020_1108,
        0x0004_0001, // image_store v0, v[1:2], s[16:23] dmask:0x1 dim:2D
        END,
    ];
    heap_words(&words)
}

fn heap_words(words: &[u32]) -> ShaderExtract {
    super::heap_resinfo::heap_extract(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
}

const HEAP_INDEX: u32 = 0x8f04_8504; // s_lshl_b32 s4, s4, 5
const WAIT_DESCRIPTOR: u32 = 0xbf8c_c07f; // s_waitcnt lgkmcnt(0)
const LOAD_ENTRY_16: [u32; 2] = [0xf40c_0405, 0x0800_0000]; // s_load_dwordx8 s[16:23], s[10:11], s4
const LOAD_ENTRY_16_AT_32: [u32; 2] = [0xf40c_0405, 0x0800_0020]; // the same, offset:0x20
const IMAGE_LOAD_16: [u32; 2] = [0xf000_1108, 0x0004_0001]; // image_load v0, v[1:2], s[16:23] dmask:0x1 dim:2D
const IMAGE_STORE_16: [u32; 2] = [0xf020_1108, 0x0004_0001]; // image_store v0, v[1:2], s[16:23] dmask:0x1 dim:2D
const IMAGE_STORE_24: [u32; 2] = [0xf020_1108, 0x0006_0001]; // image_store v0, v[1:2], s[24:31] dmask:0x1 dim:2D

fn device_fence(ex: &ShaderExtract) {
    let hlsl = translate(ex).unwrap().hlsl;
    assert!(hlsl.contains("ResourceDescriptorHeap["), "{hlsl}");
    assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
    assert!(!hlsl.contains("GroupMemoryBarrierWithGroupSync();"), "{hlsl}");
}

#[test]
fn a_heap_entry_reloaded_into_the_same_registers_is_one_uav() {
    let hlsl = translate(&heap_program(0, 0)).unwrap().hlsl;
    assert!(hlsl.contains("ResourceDescriptorHeap["), "{hlsl}");
    assert!(hlsl.contains("AllMemoryBarrierWithGroupSync();"), "{hlsl}");
}

#[test]
fn different_heap_entries_may_view_one_resource() {
    // Entries 0 and 0x20 can describe the same buffer or texture.
    device_fence(&heap_program(0, 0x20));
}

#[test]
fn a_heap_offset_copied_to_another_register_names_the_same_entry() {
    // s6 = s4, then the store's descriptor is loaded through s6 into s[24:31].
    const COPY: u32 = 0xbe86_0304; // s_mov_b32 s6, s4
    const LOAD_ENTRY_24_BY_S6: [u32; 2] = [0xf40c_0605, 0x0c00_0000]; // s_load_dwordx8 s[24:31], s[10:11], s6
    device_fence(&heap_words(
        &[
            &[HEAP_INDEX, COPY][..],
            &LOAD_ENTRY_16,
            &[WAIT_DESCRIPTOR],
            &IMAGE_LOAD_16,
            &[WAIT_VM, BARRIER],
            &LOAD_ENTRY_24_BY_S6,
            &[WAIT_DESCRIPTOR],
            &IMAGE_STORE_24,
            &[END],
        ]
        .concat(),
    ));
}

#[test]
fn a_heap_descriptor_loaded_on_two_paths_may_be_either_entry() {
    // The read is entry 0. A branch then loads entry 0 or entry 0x20 into
    // s[16:23] for the store, so the store may write the entry just read:
    // s_cmp_eq_u32 s20, 0; s_cbranch_scc1 3; load entry 0; s_branch 2; load entry 0x20.
    const LOAD_ENTRY_24: [u32; 2] = [0xf40c_0605, 0x0800_0000]; // s_load_dwordx8 s[24:31], s[10:11], s4
    const IMAGE_LOAD_24: [u32; 2] = [0xf000_1108, 0x0006_0001]; // image_load v0, v[1:2], s[24:31] dmask:0x1 dim:2D
    device_fence(&heap_words(
        &[
            &[HEAP_INDEX][..],
            &LOAD_ENTRY_24,
            &[WAIT_DESCRIPTOR],
            &IMAGE_LOAD_24,
            &[WAIT_VM, BARRIER, 0xbf06_8014, 0xbf85_0003],
            &LOAD_ENTRY_16,
            &[0xbf82_0002],
            &LOAD_ENTRY_16_AT_32,
            &[WAIT_DESCRIPTOR],
            &IMAGE_STORE_16,
            &[END],
        ]
        .concat(),
    ));
}

#[test]
fn a_copied_heap_descriptor_may_be_any_entry() {
    // The store goes through a copy of the read's descriptor: s[24:31] = s[16:23].
    const COPY: [u32; 4] = [
        0xbe98_0410, // s_mov_b64 s[24:25], s[16:17]
        0xbe9a_0412, // s_mov_b64 s[26:27], s[18:19]
        0xbe9c_0414, // s_mov_b64 s[28:29], s[20:21]
        0xbe9e_0416, // s_mov_b64 s[30:31], s[22:23]
    ];
    device_fence(&heap_words(
        &[
            &[HEAP_INDEX][..],
            &LOAD_ENTRY_16,
            &[WAIT_DESCRIPTOR],
            &IMAGE_LOAD_16,
            &[WAIT_VM, BARRIER],
            &COPY,
            &IMAGE_STORE_24,
            &[END],
        ]
        .concat(),
    ));
}

#[test]
fn heap_offsets_set_by_readfirstlane_may_name_one_entry() {
    // Each access picks its entry with its own v_readfirstlane_b32 into s4;
    // v5 and v6 may hold the same index.
    const PICK_A: [u32; 1] = [0x7e08_0505]; // v_readfirstlane_b32 s4, v5
    const PICK_B: [u32; 1] = [0x7e08_0506]; // v_readfirstlane_b32 s4, v6
    device_fence(&heap_words(
        &[
            &PICK_A[..],
            &LOAD_ENTRY_16,
            &[WAIT_DESCRIPTOR],
            &IMAGE_LOAD_16,
            &[WAIT_VM, BARRIER],
            &PICK_B,
            &LOAD_ENTRY_16,
            &[WAIT_DESCRIPTOR],
            &IMAGE_STORE_16,
            &[END],
        ]
        .concat(),
    ));
}

#[test]
fn heap_offsets_set_from_one_constant_name_the_same_entry() {
    // s4 = 0x40 for the read and s6 = 0x40 for the store's descriptor.
    const SET_S4: u32 = 0xbe84_03c0; // s_mov_b32 s4, 64
    const SET_S6: u32 = 0xbe86_03c0; // s_mov_b32 s6, 64
    const LOAD_ENTRY_24_BY_S6: [u32; 2] = [0xf40c_0605, 0x0c00_0000]; // s_load_dwordx8 s[24:31], s[10:11], s6
    device_fence(&heap_words(
        &[
            &[SET_S4][..],
            &LOAD_ENTRY_16,
            &[WAIT_DESCRIPTOR],
            &IMAGE_LOAD_16,
            &[WAIT_VM, BARRIER, SET_S6],
            &LOAD_ENTRY_24_BY_S6,
            &[WAIT_DESCRIPTOR],
            &IMAGE_STORE_24,
            &[END],
        ]
        .concat(),
    ));
}
