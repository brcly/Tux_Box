// Synthetic native reduction fixture, shared with the translator regression.
use super::{ShaderExtract, Stage};

pub fn shader(width: u32) -> (ShaderExtract, Vec<u32>, usize) {
    let mut block = vec![
        if width == 32 { 0xbe80_3dc1u32 } else { 0xbe80_25c1 },
        0xd501_0002, 0x0002_0080, // v_cndmask v2, 0, v0, s0
        0x4a04_04e9, 0xde54_c102,
        0x4a04_04e9, 0x9360_1202,
        0x4a04_04e9, 0x0009_2402,
        0x4a04_04fa, 0xff09_4002,
        0xd778_0003, 0x0201_0102, // v_permlanex16 v3, v2, 0, 0
        0x4a04_0503,
    ];
    if width == 64 {
        block.extend([0xd760_0006, 0x0001_4102, 0x4a04_0406]);
    }
    block.extend([0xd760_0007, 0x0001_0102,
                  if width == 32 { 0xbefe_0300 } else { 0xbefe_0400 }]);
    let mut words = block.clone();
    let cmp = words.len();
    // Compare the first sum to zero; skip the second reduction if equal.
    // Otherwise increment the active lane inputs before the second sum so
    // the readback can distinguish an executed reduction from a skipped one.
    words.extend([0xbf06_8007, 0xbf85_0000 | (block.len() as u32 + 1), 0x4a00_0081]);
    words.extend(&block);
    words.push(0xbf81_0000);
    let isa: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let ex = ShaderExtract { flat_inputs: Vec::new(), flat_outputs: Vec::new(), half_inputs: Vec::new(),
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
        isa_preamble: [0, width, 1, 1],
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
    };
    (ex, words, cmp)
}

/// Two 64-lane float extrema, a maximum and a minimum, that share their tail:
/// the maximum ends in a jump to the minimum's lane-0 read and EXEC restore,
/// as ProjectScarlett's `CS_WaterTransmittanceOpticalDepthProcessing` does.
/// `jump` is the dword offset of that jump (19 reaches the shared tail).
#[allow(dead_code)]
pub fn shared_tail_extrema(jump: u32) -> ShaderExtract {
    let (mut shader, _, _) = shader(64);
    let words = [
        0xbe8425c1, // s_or_saveexec_b64 s4, -1
        0x7e0402ff, 0xff800000, // v_mov_b32 v2, -inf
        0xd5010002, 0x00120902, // v_cndmask_b32 v2, v2, v4, s4
        0x200404e9, 0xde54c102, // v_max_f32 DPP8 pairs
        0x200404e9, 0x93601202, // quads
        0x200404e9, 0x00092402, // octets
        0x200404fa, 0xff094002, // DPP16 row mirror
        0xd7780003, 0x02010102, // v_permlanex16_b32 v3, v2, 0, 0
        0x20040503, // v_max_f32 v2, v3, v2
        0xd7600008, 0x00014102, // v_readlane_b32 s8, v2, 32
        0x20040408, // v_max_f32 v2, s8, v2
        0xbf820000 | jump, // s_branch
        0xbe8425c1, // s_or_saveexec_b64 s4, -1
        0x7e0402ff, 0x7f800000, // v_mov_b32 v2, +inf
        0xd5010002, 0x00120902,
        0x1e0404e9, 0xde54c102,
        0x1e0404e9, 0x93601202,
        0x1e0404e9, 0x00092402,
        0x1e0404fa, 0xff094002,
        0xd7780003, 0x02010102,
        0x1e040503,
        0xd7600008, 0x00014102,
        0x1e040408,
        0xd7600008, 0x00010102, // v_readlane_b32 s8, v2, 0 (the shared tail)
        0xbefe0404, // s_mov_b64 exec, s[4:5]
        0xbf810000, // s_endpgm
    ];
    shader.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    shader
}

#[allow(dead_code)]
pub fn extrema(width: u32, operation: &str) -> ShaderExtract {
    // "-wait" schedules a wait for outstanding loads directly before the
    // result read, as the console compiler does when a load is still pending.
    let (operation, wait) = match operation.strip_suffix("-wait") {
        Some(plain) => (plain, true),
        None => (operation, false),
    };
    let (mut shader, mut words, end) = shader(width);
    words.truncate(end);
    if wait {
        // Before the two words of the lane-0 read and the EXEC restore.
        let read = words.len() - 3;
        words.insert(read, 0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
    }
    // gfx1030 LLVM-assembled opcodes. Replace only the reduction op;
    // the existing DPP8/DPP16 controls and lane reads are unchanged.
    let (opcode, identity) = match operation {
        "umin" => (0x26000000, None),
        "umax" => (0x28000000, None),
        "smin" => (0x22000000, Some(i32::MAX as u32)),
        "smax" => (0x24000000, Some(i32::MIN as u32)),
        "fmin" => (0x1e000000, Some(0x7f800000)),
        "fmax" => (0x20000000, Some(0xff800000)),
        // v_add_f16. The inactive-lane select is already +0, which is the
        // half-precision identity as well as the integer one.
        "f16sum" => (0x64000000, None),
        _ => panic!("invalid operation"),
    };
    for word in &mut words {
        if *word >> 24 == 0x4a { *word = opcode | (*word & 0x00ffffff); }
    }
    if operation == "umin" { words[2] = 0x000200c1; }
    if let Some(bits) = identity {
        words[2] = 0x00020104;
        words.splice(1..1, [0x7e0802ff, bits]);
    }
    words.push(0xbf810000);
    shader.isa = words.iter().flat_map(|word|word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    shader
}
