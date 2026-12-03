//! Lower a small synthetic compute program, supplied as native words, straight
//! to DXIL with its registers in and out of a raw buffer at `u0`, for the
//! checks that compare the translation with native RDNA 2 execution
//! (`tools/native_rdna2/check_direct.py`).
//!
//!     direct_registers [--f64-host] [--source-isa xbox|gfx10.3] [--threads X] --stride N --inputs R:LITERAL,... --outputs R,... --out FILE WORD...
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};
fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let f64_host = args.next_if(|a| a == "--f64-host").is_some();
    let mut probe = hlsl::DirectProbe::default();
    let mut threads = 1;
    let mut source_isa = tuxbox_xshader::rdna2::SourceIsa::Xbox;
    let mut out = None;
    let mut words = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || args.next().expect("an option value");
        match arg.as_str() {
            "--source-isa" => source_isa = value().parse().expect("source ISA"),
            "--threads" => threads = value().parse().expect("threads per group"),
            "--stride" => probe.stride = value().parse().expect("words per record"),
            "--inputs" => {
                probe.inputs = value()
                    .split(',')
                    .map(|pair| {
                        let (reg, literal) = pair.split_once(':').expect("REG:LITERAL");
                        (
                            reg.parse().expect("an input register"),
                            u32::from_str_radix(literal, 16).expect("a hex literal"),
                        )
                    })
                    .collect();
            }
            "--outputs" => probe.outputs = value().split(',').map(|r| r.parse().expect("an output register")).collect(),
            "--out" => out = Some(value()),
            word => words.push(u32::from_str_radix(word, 16).expect("hex native word")),
        }
    }
    assert!(!words.is_empty() && words.last() == Some(&0xbf81_0000), "native words ending in s_endpgm");
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ex = ShaderExtract {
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
        psv_threads: None,
        isa_preamble: [0, threads, 1, 1],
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
    let run = || {
        hlsl::with_direct_probe(probe, || tuxbox_xshader::rdna2::with_source_isa(source_isa, || hlsl::translate(&ex)))
    };
    let translated = if f64_host { hlsl::with_host_f64(run) } else { run() };
    match translated.and_then(|t| t.direct) {
        Ok(dxil) => std::fs::write(out.expect("--out FILE"), dxil).expect("write the DXIL"),
        Err(reason) => {
            eprintln!("{reason}");
            std::process::exit(65);
        }
    }
}
