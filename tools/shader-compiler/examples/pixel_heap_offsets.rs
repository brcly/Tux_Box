//! Synthetic native pixel shader with direct texture and sampler heaps.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};
mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}

fn main() {
    let variant = std::env::args().nth(1).expect("variant: copy, inplace, scalar, branch, loop, packed");
    let (mut ex, _, _) = fixture::shader(32);
    ex.stage = Stage::Pixel;
    ex.shader_model = (6, 6);
    ex.required_features = Some(3 << 25);
    ex.psv_threads = None;
    ex.resources = vec![tuxbox_xshader::psv::PsvResource { res_type: 2, space: 0, lower: 500, upper: 500 }];
    ex.has_output_sig = true;
    ex.output_sig = vec![tuxbox_xshader::meta::SigElement {
        interpolation: None,
        name: "SV_Target".into(),
        index: 0,
        sysval: 64,
        comp_type: 3,
        register: 0,
        mask: 15,
        rw_mask: 15,
    }];
    let user = [[0u32, 0, 2, 500, 0x30a], [5, 0, 1, 0, 0x0e], [6, 0, 1, 0, 0x10]];
    let used = [[2u32, 0, 500, 0, 0x30a04]];
    let mut fssm = vec![0u8; 0x110];
    fssm[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    for (rows, field, count) in [(&user[..], 0xe8, 0xf8), (&used[..], 0xf0, 0xfc)] {
        let off = (fssm.len() - 16) as u64;
        fssm[field..field + 8].copy_from_slice(&off.to_le_bytes());
        fssm[count..count + 4].copy_from_slice(&(rows.len() as u32).to_le_bytes());
        fssm.extend(rows.iter().flatten().copied().flat_map(u32::to_le_bytes));
    }
    let size = (fssm.len() - 16) as u32;
    fssm[8..12].copy_from_slice(&size.to_le_bytes());
    ex.fssm = fssm;
    let mut words = vec![0x8f00850au32]; // s0 = texture index << 5
    if variant == "packed" {
        // The texture's heap offset waits in v14 while a sample with a packed
        // 16-bit result writes v12 and v13: four components, two registers. The
        // second fetch takes the offset back from v14, which the sample left alone.
        words.extend([
            0x8f01840b, // s1 = sampler index << 4
            0x7e1c020a, 0x341c1c85, // v14 = s10 << 5
            0xf40c0107, 0x00000000, 0xf4080508, 0x02000000, // texture and sampler descriptors
            0x7e0802ff, 0x3ec00000, 0x7e0a02ff, 0x3ec00000, // (0.375, 0.375)
            0xf0800f08, 0x80a10c04, // image_sample v[12:13], D16
            0x7e00050e, // v_readfirstlane_b32 s0, v14
        ]);
    }
    match variant.as_str() {
        "packed" => {}
        "scalar" | "branch" | "loop" => words.push(0x8f01840b),
        "copy" => words.extend([0x7e0a020b, 0x340c0a84, 0x7e0e0306, 0x7e020507]),
        "inplace" => words.extend([0x7e0a020b, 0x340c0a84, 0x7e0c0306, 0x7e020506]),
        _ => panic!("unknown variant"),
    }
    // Fetch both descriptors, sample at normalized (0.375,0.375), export RGBA.
    if variant == "branch" {
        // Select the texture index or the sampler index using SCC from
        // the sampler shift; both paths fetch a complete descriptor.
        words.extend([0x8f02850b, 0x8f01840b, 0xbf840003, 0xf40c0107, 0x04000000, 0xbf820002, 0xf40c0107, 0x00000000]);
    } else if variant == "loop" {
        // Two fresh executions of the same descriptor load site, with distinct indices.
        words.extend([0xbe830382, 0xf40c0107, 0x00000000, 0x8900a000, 0x80838103, 0xbf068003, 0xbf84fffa]);
    } else {
        words.extend([0xf40c0107, 0x00000000]);
    }
    words.extend([
        0xf4080508, 0x02000000, 0x7e0802ff, 0x3ec00000, 0x7e0a02ff, 0x3ec00000, 0xf0800f08, 0x00a10704, 0xf800080f,
        0x0a090807, 0xbf810000,
    ]);
    ex.isa = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ex.isa_data = ex.isa.clone();
    let t = hlsl::translate(&ex).expect("native heap pixel translation");
    assert_eq!(t.profile, "ps_6_6");
    print!("{}", t.hlsl);
}
