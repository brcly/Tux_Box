//! Translate a synthetic wave32 ray-resolve compute program of 32 threads, supplied as
//! native words, that indexes the resource heap (its base in s10). The name, group and user data
//! put it on the one-host-lane-per-console-lane path that runs descriptor waterfalls
//! once (`descriptor_waterfall`).
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};

mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}

fn main() {
    let words: Vec<u32> =
        std::env::args().skip(1).map(|s| u32::from_str_radix(&s, 16).expect("hex native word")).collect();
    assert!(!words.is_empty() && words.last() == Some(&0xbf810000));
    let (mut shader, _, _): (ShaderExtract, _, _) = fixture::shader(32);
    shader.entry = Some("CS_RaytracingResolve_DescriptorWaterfallCheck".into());
    shader.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    shader.isa_preamble = [0, 32, 1, 1];
    shader.psv_threads = Some([32, 1, 1]);
    // A ray resolve's user data (`resolve_constants_register`): two tables, the
    // constants, the resource heap in s10 and the sampler heap in s11. Records are
    // class, offset, width, register and location. The root indexes the heap directly.
    let records = [[3u32, 0, 1, 0, 4], [3, 0, 1, 0, 0x105], [0, 0, 4, 0, 0x206], [5, 0, 1, 0, 10], [6, 0, 1, 0, 11]];
    let mut fssm = vec![0u8; 0x100];
    fssm[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    fssm[0xe8..0xf0].copy_from_slice(&0xf0u64.to_le_bytes());
    fssm[0xf8..0xfc].copy_from_slice(&5u32.to_le_bytes());
    fssm.extend(records.into_iter().flatten().flat_map(u32::to_le_bytes));
    let size = u32::try_from(fssm.len() - 16).expect("a small table");
    fssm[8..12].copy_from_slice(&size.to_le_bytes());
    shader.fssm = fssm;
    shader.shader_model = (6, 6);
    shader.required_features = Some(1 << 25);
    shader.has_root_sig = true;
    shader.root_sig = Some(tuxbox_dxbc::rootsig::RootSig {
        version: 1,
        flags: 0x400,
        params: Vec::new(),
        num_static_samplers: 0,
        static_samplers: Vec::new(),
    });
    assert!(matches!(shader.stage, Stage::Compute));
    match hlsl::translate(&shader) {
        Ok(result) => print!("{}", result.hlsl),
        Err(reason) => {
            eprintln!("{reason}");
            std::process::exit(65);
        }
    }
}
