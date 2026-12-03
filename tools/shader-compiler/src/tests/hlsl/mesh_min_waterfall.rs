use super::*;
use crate::{ShaderExtract, Stage};
use tuxbox_dxbc::rdna2::disassemble;

/// A loop around the wave64 `WaveActiveMin` scan, in the form the Scarlett
/// compiler emits it: each lane's index is v42, the scan works in v40/v41 and
/// the minimum lands in s52. Instruction 13 (word 21) leaves the loop and
/// instruction 18 (word 26) repeats it.
pub(crate) const WATERFALL: [u32; 27] = [
    0xbeb2_25c1, // s_or_saveexec_b64 s[50:51], -1
    0xd501_0028,
    0x00ca_54c1, // v_cndmask_b32 v40, -1, v42, s[50:51]
    0x2650_50e9,
    0xde54_c128, // v_min_u32_dpp v40, v40, v40 dpp8:[1,0,3,2,5,4,7,6]
    0x2650_50e9,
    0x9360_1228, // v_min_u32_dpp v40, v40, v40 dpp8:[2,3,0,1,6,7,4,5]
    0x2650_50e9,
    0x0009_2428, // v_min_u32_dpp v40, v40, v40 dpp8:[4,5,6,7,0,1,2,3]
    0x2650_50fa,
    0xff09_4028, // v_min_u32_dpp v40, v40, v40 row_mirror bound_ctrl:1
    0xd778_0029,
    0x0201_0128, // v_permlanex16_b32 v41, v40, 0, 0
    0x2650_5129, // v_min_u32 v40, v41, v40
    0xd760_0034,
    0x0001_4128, // v_readlane_b32 s52, v40, 32
    0x2650_5034, // v_min_u32 v40, s52, v40
    0xd760_0034,
    0x0001_0128, // v_readlane_b32 s52, v40, 0
    0xbefe_0432, // s_mov_b64 exec, s[50:51]
    0xbf06_c134, // s_cmp_eq_u32 s52, -1
    0xbf85_0005, // s_cbranch_scc1 past the loop
    0xbeb6_047e, // s_mov_b64 s[54:55], exec
    0x7da4_5434, // v_cmpx_eq_u32 s52, v42
    0x4a54_5481, // v_add_nc_u32 v42, 1, v42
    0xbefe_0436, // s_mov_b64 exec, s[54:55]
    0xbf82_ffe5, // s_branch to the s_or_saveexec_b64
];

fn lowered(words: &[u32]) -> (Vec<Insn>, BTreeSet<usize>) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut body = disassemble(&bytes);
    let reads = lower(&mut body);
    (body, reads)
}

#[test]
fn a_min_waterfall_in_a_loop_reads_each_lane_s_own_index() {
    let (body, reads) = lowered(&WATERFALL);
    assert_eq!(reads, BTreeSet::from([10]));
    let read = &body[10];
    assert_eq!(read.mnemonic, "v_readfirstlane_b32");
    assert_eq!((read.dst.as_slice(), read.src.as_slice()), (&[Opnd::Sgpr(52)][..], &[Opnd::Vgpr(40)][..]));
    // Nothing else of the scan exchanges lanes.
    assert!(
        body.iter().all(|op| !op.mnemonic.starts_with("v_min") && !op.mnemonic.contains("lane")
            || op.mnemonic == "v_readfirstlane_b32")
    );
}

#[test]
fn a_min_waterfall_is_kept_unless_its_loop_repeats_it_over_the_same_lanes() {
    // Run once, the scan selects only the lanes that hold the minimum.
    let mut once = WATERFALL;
    once[26] = 0xbf80_0000; // s_nop
    assert!(lowered(&once).1.is_empty());
    // The exit must leave the loop, not branch inside it.
    let mut inside = WATERFALL;
    inside[21] = 0xbf85_0002;
    assert!(lowered(&inside).1.is_empty());
    // A DPP step that reads another register is not a minimum of v40.
    let mut other = WATERFALL;
    other[4] = 0xde54_c129;
    assert!(lowered(&other).1.is_empty());
    // The lanes are selected by the minimum's own index.
    let mut compared = WATERFALL;
    compared[23] = 0x7da4_5634; // v_cmpx_eq_u32 s52, v43
    assert!(lowered(&compared).1.is_empty());
}

fn extract(words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        stage: Stage::Mesh,
        shader_model: (6, 5),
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
fn launch_registers_exclude_addresses_the_hardware_does_not_read() {
    let live = |words: &[u32]| {
        let ex = extract(words);
        let em = Emitter::new(&ex, disassemble(&ex.isa));
        (em.live_in(), em.read_live_in())
    };
    // buffer_load_dword v3, off, s[8:11], 0 names v2 as VADDR without using it.
    let (named, read) = live(&[0xe030_0000, 0x8002_0302]);
    assert!(named.contains(&"v2".into()) && !read.contains(&"v2".into()), "{read:?}");
    // With IDXEN the load reads v2.
    let (_, read) = live(&[0xe030_2000, 0x8002_0302]);
    assert!(read.contains(&"v2".into()), "{read:?}");
    // image_load v4, [v6, v7], s[0:7] dim:2D: the NSA word pads with v0.
    let (named, read) = live(&[0xf000_110a, 0x0000_0406, 0x0000_0007]);
    assert!(named.contains(&"v0".into()) && !read.contains(&"v0".into()), "{read:?}");
    assert!(read.contains(&"v6".into()) && read.contains(&"v7".into()), "{read:?}");
    // At 3D the third address is v0 itself.
    let (_, read) = live(&[0xf000_1112, 0x0000_0406, 0x0000_0007]);
    assert!(read.contains(&"v0".into()), "{read:?}");
}
