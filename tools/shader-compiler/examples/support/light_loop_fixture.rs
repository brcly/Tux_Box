// Synthetic 64-lane pixel light loop, shared with the translator regression.
//
// The shape of a clustered forward-lighting pixel shader: the wave's smallest
// and largest light index (unsigned MIN and MAX), then one scalar pass per
// 32-light word over that range. Each pass ORs the lanes' words of the word
// index, keeps the bits in range, and walks them with `s_ff1`; each lane tests
// the bit in its own word before it accumulates the light. The outer loop
// leaves on a VCC compare with a copy of the scalar end, so the translator can't
// prove the loop uniform. Pixel (x, y) has lights `x + y` to
// `x + y + ((3x + y) & 31)`, words `h & rotr(h, 13)` and `rotr(that, 7) | x`
// with `h = x * 0x9e3779b9 ^ y * 0x85ebca6b`, and exports the fold
// `acc = 33 * acc + light + 1` with its first and last light and first word.
use super::{ShaderExtract, Stage};

pub const WORDS: &[u32] = &[
        0xbe88047e, // 000 s_mov_b64 s[8:9], exec
        0xbefe0a7e, // 004 s_wqm_b64 exec, exec
        0x7e040f02, // 008 v_cvt_u32_f32_e32 v2, v2
        0x7e060f03, // 00C v_cvt_u32_f32_e32 v3, v3
        0x4a140702, // 010 v_add_nc_u32_e32 v10, v2, v3
        0xd543000b, 0x040d0702, // 014 v_mad_u32_u24 v11, v2, 3, v3
        0x3616169f, // 01C v_and_b32_e32 v11, 31, v11
        0x4a16170a, // 020 v_add_nc_u32_e32 v11, v10, v11
        0xd569000c, 0x0201ff02, 0x9e3779b9, // 024 v_mul_lo_u32 v12, v2, 0x9e3779b9
        0xd569000d, 0x0201ff03, 0x85ebca6b, // 030 v_mul_lo_u32 v13, v3, 0x85ebca6b
        0x3a181b0c, // 03C v_xor_b32_e32 v12, v12, v13
        0xd54e000d, 0x0236190c, // 040 v_alignbit_b32 v13, v12, v12, 13
        0x36181b0c, // 048 v_and_b32_e32 v12, v12, v13
        0xd54e000d, 0x021e190c, // 04C v_alignbit_b32 v13, v12, v12, 7
        0x381a050d, // 054 v_or_b32_e32 v13, v13, v2
        0x7e280280, // 058 v_mov_b32_e32 v20, 0
        0xbe8025c1, // 05C s_or_saveexec_b64 s[0:1], -1
        0xd5010005, 0x000214c1, // 060 v_cndmask_b32_e64 v5, -1, v10, s[0:1]
        0x260a0ae9, 0xde54c105, // 068 v_min_u32_dpp v5, v5, v5 dpp8:[1,0,3,2,5,4,7,6]
        0x260a0ae9, 0x93601205, // 070 v_min_u32_dpp v5, v5, v5 dpp8:[2,2,0,0,6,6,4,4]
        0x260a0ae9, 0x00092405, // 078 v_min_u32_dpp v5, v5, v5 dpp8:[4,4,4,4,0,0,0,0]
        0x260a0afa, 0xff094005, // 080 v_min_u32_dpp v5, v5, v5 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
        0xd7780006, 0x02010105, // 088 v_permlanex16_b32 v6, v5, 0, 0
        0x260a0b06, // 090 v_min_u32_e32 v5, v6, v5
        0xd7600002, 0x02014105, // 094 v_readlane_b32 s2, v5, 32
        0x260a0a02, // 09C v_min_u32_e32 v5, s2, v5
        0xd7600045, 0x02010105, // 0A0 v_readlane_b32 s69, v5, 0
        0xbefe0400, // 0A8 s_mov_b64 exec, s[0:1]
        0xbe8025c1, // 0AC s_or_saveexec_b64 s[0:1], -1
        0xd5010005, 0x00021680, // 0B0 v_cndmask_b32_e64 v5, 0, v11, s[0:1]
        0x280a0ae9, 0xde54c105, // 0B8 v_max_u32_dpp v5, v5, v5 dpp8:[1,0,3,2,5,4,7,6]
        0x280a0ae9, 0x93601205, // 0C0 v_max_u32_dpp v5, v5, v5 dpp8:[2,2,0,0,6,6,4,4]
        0x280a0ae9, 0x00092405, // 0C8 v_max_u32_dpp v5, v5, v5 dpp8:[4,4,4,4,0,0,0,0]
        0x280a0afa, 0xff094005, // 0D0 v_max_u32_dpp v5, v5, v5 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
        0xd7780006, 0x02010105, // 0D8 v_permlanex16_b32 v6, v5, 0, 0
        0x280a0b06, // 0E0 v_max_u32_e32 v5, v6, v5
        0xd7600002, 0x02014105, // 0E4 v_readlane_b32 s2, v5, 32
        0x280a0a02, // 0EC v_max_u32_e32 v5, s2, v5
        0xd7600002, 0x02010105, // 0F0 v_readlane_b32 s2, v5, 0
        0xbefe0400, // 0F8 s_mov_b64 exec, s[0:1]
        0xd5160027, 0x02000485, // 0FC v_lshrrev_b32_e64 v39, 5, s2
        0xd5160029, 0x02008a85, // 104 v_lshrrev_b32_e64 v41, 5, s69
        0x7d864f29, // 10C v_cmp_le_u32_e32 vcc, v41, v39
        0xbebc246a, // 110 s_and_saveexec_b64 s[60:61], vcc
        0xbf880040, // 114 s_cbranch_execz done
        0x81c64581, // 118 s_sub_i32 s70, 1, s69
        0x81460246, // 11C s_add_i32 s70, s70, s2
        0xbf820002, // 120 s_branch first
        //  <next:
        0x8100814b, // 124 s_add_i32 s0, s75, 1
        0x7e520200, // 128 v_mov_b32_e32 v41, s0
        //  <first:
        0x7e960529, // 12C v_readfirstlane_b32 s75, v41
        0xbf06804b, // 130 s_cmp_eq_u32 s75, 0
        0x85ea80c1, // 134 s_cselect_b64 vcc, -1, 0
        0x021c190d, // 138 v_cndmask_b32_e32 v14, v13, v12, vcc
        0xbe8025c1, // 13C s_or_saveexec_b64 s[0:1], -1
        0xd5010005, 0x00021c80, // 140 v_cndmask_b32_e64 v5, 0, v14, s[0:1]
        0x380a0ae9, 0xde54c105, // 148 v_or_b32_dpp v5, v5, v5 dpp8:[1,0,3,2,5,4,7,6]
        0x380a0ae9, 0x93601205, // 150 v_or_b32_dpp v5, v5, v5 dpp8:[2,2,0,0,6,6,4,4]
        0x380a0ae9, 0x00092405, // 158 v_or_b32_dpp v5, v5, v5 dpp8:[4,4,4,4,0,0,0,0]
        0x380a0afa, 0xff094005, // 160 v_or_b32_dpp v5, v5, v5 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
        0xd7780006, 0x02010105, // 168 v_permlanex16_b32 v6, v5, 0, 0
        0x380a0b06, // 170 v_or_b32_e32 v5, v6, v5
        0xd7600002, 0x02014105, // 174 v_readlane_b32 s2, v5, 32
        0x380a0a02, // 17C v_or_b32_e32 v5, s2, v5
        0xd7600002, 0x02010105, // 180 v_readlane_b32 s2, v5, 0
        0xbefe0400, // 188 s_mov_b64 exec, s[0:1]
        0x8f4c854b, // 18C s_lshl_b32 s76, s75, 5
        0x81804c45, // 190 s_sub_i32 s0, s69, s76
        0xd558002a, 0x027d0000, // 194 v_med3_i32 v42, s0, 0, 31
        0x4c5654a0, // 19C v_sub_nc_u32_e32 v43, 32, v42
        0x22565646, // 1A0 v_min_i32_e32 v43, s70, v43
        0xd763002a, 0x0202552b, // 1A4 v_bfm_b32 v42, v43, v42
        0x7d8a56a0, // 1AC v_cmp_ne_u32_e32 vcc, 32, v43
        0x025454c1, // 1B0 v_cndmask_b32_e32 v42, -1, v42, vcc
        0x7e00052a, // 1B4 v_readfirstlane_b32 s0, v42
        0x87000200, // 1B8 s_and_b32 s0, s0, s2
        0xd4c2006a, 0x02010000, // 1BC v_cmp_eq_u32_e64 vcc, s0, 0
        0xbf870012, // 1C4 s_cbranch_vccnz skip
        0xbebe047e, // 1C8 s_mov_b64 s[62:63], exec
        //  <bit:
        0x7e540200, // 1CC v_mov_b32_e32 v42, s0
        0x7e9a052a, // 1D0 v_readfirstlane_b32 s77, v42
        0xbed0134d, // 1D4 s_ff1_i32_b32 s80, s77
        0x87009f50, // 1D8 s_and_b32 s0, s80, 31
        0x8f4e0081, // 1DC s_lshl_b32 s78, 1, s0
        0x36541c4e, // 1E0 v_and_b32_e32 v42, s78, v14
        0x7daa5480, // 1E4 v_cmpx_ne_u32_e32 0, v42
        0xbf880005, // 1E8 s_cbranch_execz untested
        0x81504c50, // 1EC s_add_i32 s80, s80, s76
        0xd5690014, 0x02014314, // 1F0 v_mul_lo_u32 v20, v20, 33
        0xd76d0014, 0x0204a114, // 1F8 v_add3_u32 v20, v20, s80, 1
        //  <untested:
        0xbefe043e, // 200 s_mov_b64 exec, s[62:63]
        0x89004d4e, // 204 s_xor_b32 s0, s78, s77
        0xbf064e4d, // 208 s_cmp_eq_u32 s77, s78
        0xbf84ffef, // 20C s_cbranch_scc0 bit
        //  <skip:
        0x7d844e4b, // 210 v_cmp_eq_u32_e32 vcc, s75, v39
        0xbf86ffc3, // 214 s_cbranch_vccz next
        //  <done:
        0xbefe0408, // 218 s_mov_b64 exec, s[8:9]
        0xf800180f, 0x0c0b0a14, // 21C exp mrt0, v20, v10, v11, v12 done vm
        0xbf810000, // 224 s_endpgm
];

pub fn shader() -> ShaderExtract {
    let isa: Vec<u8> = WORDS.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        stage: Stage::Pixel,
        shader_model: (6, 6),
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
        has_input_sig: true,
        has_output_sig: true,
        has_psv0: false,
        has_root_sig: false,
        input_sig: vec![super::meta::SigElement {
            interpolation: None,
            name: "SV_Position".into(),
            index: 0,
            sysval: 1,
            comp_type: 3,
            register: 0,
            mask: 15,
            rw_mask: 15,
        }],
        output_sig: vec![super::meta::SigElement {
            interpolation: None,
            name: "SV_Target".into(),
            index: 0,
            sysval: 64,
            comp_type: 1,
            register: 0,
            mask: 15,
            rw_mask: 15,
        }],
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}
