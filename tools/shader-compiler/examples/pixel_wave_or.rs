//! A pixel program that ORs a one-hot value over its wave with the console
//! compiler's 64-lane idiom, for GPU readback (`check_pixel_wave_or_gpu.py`).
//!
//! The words and their exports are described in
//! `support/pixel_wave_or_fixture.rs`. `or` must translate; `xor`, whose steps
//! cannot repeat, must be refused.
//!
//! # Boundaries
//!
//! This example builds synthetic shader metadata and delegates translation to
//! `tuxbox_xshader`. It prints translated HLSL on stdout, or the refusal on
//! stderr with status 1.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};

mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/pixel_wave_or_fixture.rs"));
}

fn signature(name: &str, sysval: u32, comp_type: u32) -> tuxbox_xshader::meta::SigElement {
    tuxbox_xshader::meta::SigElement {
        interpolation: None,
        name: name.into(),
        index: 0,
        sysval,
        comp_type,
        register: 0,
        mask: 15,
        rw_mask: 15,
    }
}

fn shader(reduction: u32) -> ShaderExtract {
    let isa: Vec<u8> = fixture::words(reduction).iter().flat_map(|w| w.to_le_bytes()).collect();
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
        input_sig: vec![signature("SV_Position", 1, 3)],
        output_sig: vec![signature("SV_Target", 64, 1)],
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}

/// Translate the `or` or `xor` command-line variant.
fn main() {
    let reduction = match std::env::args().nth(1).as_deref() {
        Some("or") => 0x38,
        Some("xor") => 0x3a,
        _ => panic!("variant: or, xor"),
    };
    match hlsl::translate(&shader(reduction)) {
        Ok(t) => {
            assert_eq!(t.profile, "ps_6_6");
            assert_eq!(t.required_wave_size, None);
            print!("{}", t.hlsl);
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
