use super::*;

mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}

// Synthetic half_reduce_program() encoded by llvm-mc, not a title shader.
const TREE: &[u32] = &[
    0x2c06009f, 0x360000ff, 0x7fffffff, 0x7daa0680, 0xbe8a25c1, 0xd501000a, 0x002a0080, 0x641414e9, 0xde54c10a,
    0x641414e9, 0xb3e21a0a, 0x641414e9, 0x688fac0a, 0x641414fa, 0xff01280a, 0xd778000b, 0x0201010a, 0x6414150b,
    0xd7600014, 0x0201410a, 0x64141414, 0xd7600014, 0x0201010a, 0x7e16030a, 0xbefe040a, 0xbe95107e, 0xbf810000,
];

fn shader(threads: u32) -> ShaderExtract {
    let (mut shader, _, _) = fixture::shader(64);
    shader.isa = TREE.iter().flat_map(|word| word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    shader.psv_threads = Some([threads, 1, 1]);
    shader.isa_preamble = [0, threads, 1, 1];
    shader
}

#[test]
fn half_reduction_selects_paired_without_replacing_its_rounding_tree() {
    for threads in [64, 128, 256] {
        let shader = shader(threads);
        let paired = translate_paired_wave64(&shader).unwrap();
        let normal = translate(&shader).expect("execute each half add instead of using a float32 wave sum");
        assert_eq!(normal.hlsl, paired.hlsl);
        assert!(normal.hlsl.contains("tb_f16_rne"));
        assert!(!normal.hlsl.contains("WaveActiveSum"));
    }
}

#[test]
fn half_reduction_fallback_keeps_unproved_width_and_group_rendezvous_refused() {
    for reason in [
        "wave reduction at 0x1c: unsupported reduction op v_add_f16",
        "wave reduction at 0x1c: unrecognized DPP reduction shuffle",
    ] {
        assert!(takes_over(&shader(64), reason));
        for threads in [32, 96] {
            assert!(!takes_over(&shader(threads), reason));
        }
        let mut narrow = shader(64);
        narrow.fspx_config = Some([0, 0, 0, 0, 0x100001, 0, 0]);
        assert!(!takes_over(&narrow, reason));
        let mut bypass = shader(128);
        let mut words = TREE.to_vec();
        words.splice(4..4, [0xbf880001, 0xbf8a0000]); // Empty waves skip a group barrier.
        bypass.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert!(!takes_over(&bypass, reason));
    }
    let why = "wave reduction at 0x1c: unrecognized DPP reduction shuffle";
    let mut different = shader(64);
    let mut words = TREE.to_vec();
    words[7] = 0x4a1414e9; // The reported instruction is now integer, not a half add.
    different.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    assert!(!takes_over(&different, why));
    assert!(!takes_over(&shader(64), "wave reduction at 0x8: unrecognized DPP reduction shuffle"));
}
