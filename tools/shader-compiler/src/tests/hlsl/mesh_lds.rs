use super::*;
use crate::hlsl::{
    disassemble,
    group_loops::tests::{LOOP_67, mesh},
    translate,
};

const WRITE: [u32; 2] = [0xd8340000, 0x00000101]; // ds_write_b32 v1, v1
const READ: [u32; 2] = [0xd8d80000, 0x28000001]; // ds_read_b32 v40, v1
const WAIT: u32 = 0xbf8cc07f; // s_waitcnt lgkmcnt(0)
const BARRIER: u32 = 0xbf8a0000; // s_barrier

fn body(words: &[u32]) -> Vec<Insn> {
    disassemble(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
}

#[test]
fn the_words_decode_as_named() {
    let names: Vec<_> =
        body(&[WRITE[0], WRITE[1], WAIT, BARRIER, READ[0], READ[1]]).into_iter().map(|op| op.mnemonic).collect();
    assert_eq!(names, ["ds_write_b32", "s_waitcnt", "s_barrier", "ds_read_b32"]);
}

#[test]
fn only_a_128_lane_group_holds_shared_memory_in_whole_words() {
    assert!(fits(128, 10368) && fits(128, 3072) && fits(128, 0));
    assert!(!fits(256, 3072));
    assert!(!fits(128, 3070));
    assert!(!fits(128, 32768));
}

#[test]
fn a_barrier_separates_the_writes_from_the_reads() {
    assert_eq!(validate(&body(&[WRITE[0], WRITE[1], WAIT, BARRIER, READ[0], READ[1]])), Ok(()));
    // Another host thread of the guest wave may not have written yet.
    assert!(validate(&body(&[WRITE[0], WRITE[1], READ[0], READ[1]])).is_err());
    // Or may not have read yet.
    assert!(validate(&body(&[READ[0], READ[1], WRITE[0], WRITE[1]])).is_err());
    // s_cbranch_scc0 over the barrier: a skipping thread would not meet it.
    assert!(validate(&body(&[WRITE[0], WRITE[1], 0xbf840001, BARRIER, READ[0], READ[1]])).is_err());
    // s_branch back to the write: the next iteration writes after the reads.
    assert!(validate(&body(&[WRITE[0], WRITE[1], BARRIER, READ[0], READ[1], 0xbf82fffa])).is_err());
}

#[test]
fn a_mesh_group_exchanges_through_its_reflected_shared_memory() {
    // The exchange after the launch sequence, before any branch of loop-67.
    let mut words = LOOP_67[..10].to_vec();
    words.extend([WRITE[0], WRITE[1], WAIT, BARRIER, READ[0], READ[1]]);
    words.extend(&LOOP_67[10..]);
    let mut ex = mesh(&words);
    assert!(translate(&ex).is_err());
    ex.mesh_info.as_mut().unwrap().shared_bytes = 512;
    let hlsl = translate(&ex).unwrap().hlsl;
    assert!(hlsl.contains("#define TB_LDS_WORDS 128u\ngroupshared uint tb_lds[TB_LDS_WORDS];"), "{hlsl}");
    let evaluate = &hlsl[hlsl.find("MeshLane evaluate(").unwrap()..];
    let store = evaluate.find("tb_lds_store(").expect("store");
    let barrier = store + evaluate[store..].find("GroupMemoryBarrierWithGroupSync();").expect("barrier");
    let load = evaluate.find("tb_lds_load(").expect("load");
    assert!(store < barrier && barrier < load, "{evaluate}");
}
