//! Synthetic pixel programs that query the level of detail of a heap texture.
//!
//! The texture and sampler come from the directly indexed heaps, as in
//! `pixel_heap_offsets`. The coordinates are the pixel position scaled by the
//! two numbers given on the command line, so the level the query returns is
//! known from them. The program exports the clamped and the unclamped level.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};
mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}

fn main() {
    let mut args = std::env::args().skip(1);
    let variant = args.next().expect("variant: 2d or array, then the u and v scales");
    let scale = |text: Option<String>| text.and_then(|t| t.parse::<f32>().ok()).expect("a scale").to_bits();
    let (u_scale, v_scale) = (scale(args.next()), scale(args.next()));
    // The view dimension sits in bits 3 to 5 of the query: 1 is 2D, 5 a 2D array.
    let dim = match variant.as_str() {
        "2d" => 1u32,
        "array" => 5,
        _ => panic!("variant must be 2d or array"),
    };
    let (mut ex, _, _) = fixture::shader(32);
    ex.stage = Stage::Pixel;
    ex.shader_model = (6, 6);
    ex.required_features = Some(3 << 25);
    ex.psv_threads = None;
    ex.resources = vec![tuxbox_xshader::psv::PsvResource { res_type: 2, space: 0, lower: 500, upper: 500 }];
    ex.has_input_sig = true;
    ex.input_sig = vec![tuxbox_xshader::meta::SigElement {
        interpolation: None,
        name: "SV_Position".into(),
        index: 0,
        sysval: 1,
        comp_type: 3,
        register: 0,
        mask: 15,
        rw_mask: 15,
    }];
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
    let words = [
        0x8f00850au32, // s0 = texture index << 5
        0x8f01840b,    // s1 = sampler index << 4
        0xf40c0107,
        0x00000000, // s[4:11] = resource heap[s0]
        0xf4080508,
        0x02000000, // s[20:23] = sampler heap[s1]
        0x100804ff,
        u_scale, // v_mul_f32 v4, scale, v2: u = x * scale
        0x100a06ff,
        v_scale,    // v_mul_f32 v5, scale, v3: v = y * scale
        0x7e0c0280, // v_mov_b32 v6, 0: the slice an array query carries
        0xf1800300 | (dim << 3),
        0x00a10704, // image_get_lod v[7:8], v[4:6], s[4:11], s[20:23]
        0xf800080f,
        0x05040807, // exp mrt0 v7, v8, v4, v5 done
        0xbf810000, // s_endpgm
    ];
    ex.isa = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ex.isa_data = ex.isa.clone();
    let t = hlsl::translate(&ex).expect("a heap level query translates");
    assert_eq!(t.profile, "ps_6_6");
    print!("{}", t.hlsl);
}
