//! Translate a cooked shader, optionally linking its outputs to a pixel shader.
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
#![cfg_attr(
    not(test),
    deny(
        clippy::undocumented_unsafe_blocks,
        clippy::unwrap_used,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_lossless
    )
)]
use std::{
    collections::BTreeMap,
    env,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};
use tuxbox_xshader::{ShaderExtract, Stage, extract};

// Deterministic refusals by the requested output backend.
const UNSUPPORTED_SHADER: u8 = 65;
use tuxbox_xshader::hlsl::hlsl_budget;

/// SHA-256 (FIPS 180-4) for printing the variant digest the host records.
fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let bit_len = (bytes.len() as u64) * 8;
    let mut message = bytes.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in message.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, d) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(d.try_into().expect("a 4-byte range"));
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

enum Error {
    Other(String),
    Unsupported(String),
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Other(message.into())
    }
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(feature = "legacy-hlsl")]
fn translate(
    shader: &ShaderExtract,
    consumer: Option<&Path>,
    pixel_order: Option<&Path>,
    stencil_target: Option<u32>,
    wave32_host: bool,
) -> Result<(String, &'static str), Error> {
    use tuxbox_xshader::{hlsl, meta};

    let translated = if let Some(path) = consumer {
        let bytes = read(path)?;
        if !matches!(shader.stage, Stage::Vertex | Stage::Geometry | Stage::Mesh) {
            return Err("expected a vertex, geometry or mesh producer and a pixel consumer".into());
        }
        let actual = pixel_order.map(read).transpose()?;
        // A portable original consumer has no native ISA to translate. Read
        // its interpolation directly; retain native consumer handling otherwise.
        let portable = tuxbox_xshader::psv::portable_pixel_interface(&bytes);
        let is_portable = portable.is_some();
        let mut producer = shader.clone();
        let interp =
            if let Some(interface) = portable {
                if actual.as_deref().is_some_and(|code| code != bytes.as_slice()) {
                    return Err(Error::Unsupported("portable pixel consumer differs from its bound bytecode".into()));
                }
                // Portable consumers need the same component-type repair as
                // native consumers. Only established 32-bit types are supported.
                // Mesh programs also feed per-primitive attributes to the pixel stage.
                for output in
                    producer.output_sig.iter_mut().chain(producer.primitive_sig.iter_mut()).filter(|o| o.sysval == 0)
                {
                    let mut matches = interface.inputs.iter().filter(|i| {
                        i.sysval == 0 && i.index == output.index && i.name.eq_ignore_ascii_case(&output.name)
                    });
                    if let Some(input) = matches.next() {
                        // A packed half output has no integer form.
                        if matches.next().is_some()
                            || !matches!(input.comp_type, 1..=3)
                            || output.comp_type == 6 && input.comp_type != 3
                        {
                            return Err(Error::Unsupported(
                                "ambiguous or unsupported portable pixel component type".into(),
                            ));
                        }
                        output.comp_type = input.comp_type;
                    }
                }
                hlsl::InputInterp(interface.interpolation)
            } else {
                let pixel = extract(&bytes)?;
                if pixel.stage != Stage::Pixel {
                    return Err("expected a pixel consumer".into());
                }
                // Console interpolants are raw dwords, so a title may write an element
                // as float and read it as uint (or the reverse). Desktop drivers reject
                // the pair (vkd3d: "signature element ... not compatible"). Give each
                // producer output the consumer's component type; exports keep the bits.
                for output in
                    producer.output_sig.iter_mut().chain(producer.primitive_sig.iter_mut()).filter(|o| o.sysval == 0)
                {
                    let input = pixel.input_sig.iter().find(|i| {
                        i.sysval == 0 && i.index == output.index && i.name.eq_ignore_ascii_case(&output.name)
                    });
                    // 1 = uint, 2 = sint; 0, 3 (float) and 6 (float16) all emit as float.
                    let integer = |t: u32| matches!(t, 1 | 2);
                    match input.map(|i| i.comp_type) {
                        Some(t) if integer(t) => output.comp_type = t,
                        Some(_) if integer(output.comp_type) => output.comp_type = 3,
                        _ => {}
                    }
                }
                hlsl::pixel_input_interp(&pixel).map_err(Error::Unsupported)?
            };
        let order = actual
            .as_deref()
            .map(meta::pixel_input_order)
            .unwrap_or_else(|| if is_portable { meta::pixel_input_order(&bytes) } else { Vec::new() });
        hlsl::translate_ordered(&producer, Some(&interp), &order)
    } else if let Some(target) = stencil_target {
        hlsl::translate_stencil_target(shader, target)
    } else if wave32_host {
        hlsl::translate_for_wave32_host(shader)
    } else {
        hlsl::translate(shader)
    }
    .map_err(Error::Unsupported)?;
    hlsl::keep_direct(&translated);
    let model = if translated.required_wave_size.is_some()
        || translated.typed_int64_atomics
        || matches!(translated.profile, "ps_6_6" | "cs_6_6" | "ms_6_6")
    {
        "6_6"
    } else if shader.stage == Stage::Mesh || translated.profile == "cs_6_5" {
        "6_5"
    } else if translated.packed_dot_product {
        "6_4"
    } else if translated.needs_barycentrics {
        "6_1"
    } else {
        "6_0"
    };
    Ok((translated.hlsl, model))
}

#[cfg(not(feature = "legacy-hlsl"))]
fn translate(
    shader: &ShaderExtract,
    consumer: Option<&Path>,
    _pixel_order: Option<&Path>,
    stencil_target: Option<u32>,
    _wave32_host: bool,
) -> Result<(String, &'static str), Error> {
    if consumer.is_some() {
        return Err(Error::Unsupported("independent HLSL emitter does not support linked shaders".into()));
    }
    if stencil_target.is_some() {
        return Err(Error::Unsupported("independent HLSL emitter does not support stencil exports".into()));
    }
    let hlsl = tuxbox_xshader::independent_hlsl(shader)
        .ok_or_else(|| format!("unsupported {:?} program for the independent HLSL emitter", shader.stage))
        .map_err(Error::Unsupported)?;
    Ok((hlsl, if tuxbox_xshader::requires_inline_ray_query(shader) { "6_5" } else { "6_0" }))
}

fn run() -> Result<(), Error> {
    let mut args = env::args_os().skip(1);
    let source = args.next().ok_or("expected a cooked shader path")?;
    if source == "--list-emitters" {
        if args.next().is_some() {
            return Err("--list-emitters takes no arguments".into());
        }
        println!("independent");
        #[cfg(feature = "legacy-hlsl")]
        println!("legacy");
        return Ok(());
    }
    if source == "--capabilities" {
        if args.next().is_some() {
            return Err("--capabilities takes no arguments".into());
        }
        // Machine-readable: callers probe for options before passing them to this binary.
        println!("{}", capabilities_json());
        return Ok(());
    }
    let mut output = None;
    let mut profile_output = None;
    let mut dxil_output = None;
    let mut consumer = None;
    let mut pixel_order = None;
    let mut stride_report = None;
    let mut stride_hints = None;
    let mut stencil_target = None;
    let mut source_isa = None;
    let mut wave32_host = false;
    let mut f64_host = false;
    let mut stride_table = false;
    let mut root_override: Option<PathBuf> = None;
    while let Some(argument) = args.next() {
        if argument == "--source-isa" {
            let name = args.next().ok_or("missing --source-isa value")?;
            let source = name.to_str().ok_or("invalid source ISA name")?.parse()?;
            if source_isa.replace(source).is_some() {
                return Err("duplicate --source-isa".into());
            }
            continue;
        }
        if argument == "--stride-table" {
            if std::mem::replace(&mut stride_table, true) {
                return Err("duplicate --stride-table".into());
            }
            continue;
        }
        if argument == "--wave32-host" {
            if std::mem::replace(&mut wave32_host, true) {
                return Err("duplicate --wave32-host".into());
            }
            continue;
        }
        if argument == "--f64-host" {
            if std::mem::replace(&mut f64_host, true) {
                return Err("duplicate --f64-host".into());
            }
            continue;
        }
        if argument == "--stencil-target" {
            let index: u32 = args
                .next()
                .and_then(|v| v.to_str()?.parse().ok())
                .ok_or("--stencil-target requires a render target index")?;
            if stencil_target.replace(index).is_some() {
                return Err("duplicate --stencil-target".into());
            }
            continue;
        }
        if argument == "--root" {
            if root_override.replace(PathBuf::from(args.next().ok_or("missing root path")?)).is_some() {
                return Err("duplicate --root".into());
            }
            continue;
        }
        let slot = match argument.to_str() {
            Some("--hlsl-out") => &mut output,
            Some("--profile-out") => &mut profile_output,
            Some("--dxil-out") => &mut dxil_output,
            Some("--link-pixel") => &mut consumer,
            Some("--pixel-order") => &mut pixel_order,
            Some("--stride-report") => &mut stride_report,
            Some("--stride-hints") => &mut stride_hints,
            _ => return Err(format!("unknown option {argument:?}").into()),
        };
        if slot.replace(PathBuf::from(args.next().ok_or("missing path")?)).is_some() {
            return Err(format!("duplicate option {argument:?}").into());
        }
    }
    if dxil_output.is_some() && !cfg!(feature = "direct-dxil") {
        return Err("--dxil-out needs the retired direct DXIL backend (build with --features direct-dxil)".into());
    }
    if output.is_none() && dxil_output.is_none() {
        let required = if cfg!(feature = "direct-dxil") { "--dxil-out or --hlsl-out" } else { "--hlsl-out" };
        return Err(format!("{required} is required").into());
    }
    if consumer.is_some() && stencil_target.is_some() {
        return Err("a stencil export requires an unlinked pixel shader".into());
    }
    if wave32_host && (consumer.is_some() || stencil_target.is_some()) {
        return Err("--wave32-host applies to an unlinked compute shader".into());
    }
    if pixel_order.is_some() && consumer.is_none() {
        return Err("--pixel-order requires --link-pixel".into());
    }
    let source_isa = source_isa.unwrap_or_default();
    let source_bytes = read(source.as_ref())?;
    // Loop reports name the program as its request file does (`loop_report`).
    let report_program = tuxbox_dxbc::loop_report::program_id(&sha256_hex(&source_bytes)).unwrap_or(0);
    let (source_bytes, stride_digest) = if stride_table {
        if consumer.is_some() || stencil_target.is_some() {
            return Err("--stride-table applies to an unlinked standalone shader".into());
        }
        let candidate = tuxbox_dxbc::rootsig::stride_table_variant(&source_bytes)
            .ok_or("could not build the stride-table variant of this shader")?;
        let digest = sha256_hex(&candidate);
        (candidate, Some(digest))
    } else {
        (source_bytes, None)
    };
    if source_bytes.starts_with(&2_u32.to_le_bytes()) {
        let output =
            output.as_ref().ok_or_else(|| Error::Unsupported("direct: ray libraries are not supported".into()))?;
        if consumer.is_some() || stencil_target.is_some() {
            return Err("raster linking options cannot be applied to a ray library".into());
        }
        let (name, library) =
            tuxbox_xshader::rdna2::with_source_isa(source_isa, || tuxbox_xshader::ray::library(&source_bytes))?;
        fs::write(output, library).map_err(|e| format!("{}: {e}", output.display()))?;
        if let Some(path) = profile_output {
            fs::write(&path, "lib_6_3").map_err(|e| format!("{}: {e}", path.display()))?;
        }
        println!("entry={name}");
        return Ok(());
    }
    let root_bytes = match &root_override {
        Some(path) => Some(read(path)?),
        None => None,
    };
    let mut shader = tuxbox_xshader::extract_with_root(&source_bytes, root_bytes.as_deref())?;
    if let Some(path) = &stride_hints {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        tuxbox_xshader::hlsl::set_stride_hints(parse_stride_hints(&text)?);
    }
    tuxbox_dxbc::structured_srv::apply(&source_bytes, &mut shader.fssm)?;
    let store_view = tuxbox_dxbc::store_view::requested(&source_bytes)?;
    let direct = |shader: &ShaderExtract| {
        if consumer.is_some() || stencil_target.is_some() {
            return Err("direct: linked raster signatures and stencil redirection are unsupported".into());
        }
        tuxbox_xshader::rdna2::with_source_isa(source_isa, || {
            let run = || {
                tuxbox_xshader::hlsl::with_store_view(store_view, || {
                    tuxbox_xshader::translate_dxil(shader, wave32_host)
                })
            };
            if f64_host { tuxbox_xshader::hlsl::with_host_f64(run) } else { run() }
        })
    };
    let Some(output) = output else {
        let path = dxil_output.as_ref().ok_or("missing DXIL output")?;
        let dxil = direct(&shader).map_err(Error::Unsupported)?;
        if let Some(profile) = profile_output {
            let (major, minor) = dxil.model;
            let stage = match shader.stage {
                Stage::Vertex => "vs",
                Stage::Pixel => "ps",
                Stage::Compute => "cs",
                Stage::Geometry => "gs",
                Stage::Mesh => "ms",
                Stage::Hull | Stage::Domain | Stage::Amplification | Stage::Unknown(_) => {
                    return Err(Error::Unsupported(format!("direct: unsupported profile for {:?}", shader.stage)));
                }
            };
            fs::write(&profile, format!("{stage}_{major}_{minor}"))
                .map_err(|e| format!("{}: {e}", profile.display()))?;
        }
        if let Some(report) = stride_report {
            let strides = tuxbox_xshader::hlsl::take_stride_report();
            fs::write(&report, format_stride_report(&strides)).map_err(|e| format!("{}: {e}", report.display()))?;
        }
        fs::write(path, dxil.bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(digest) = stride_digest {
            println!("stride-digest={digest}");
        }
        return Ok(());
    };
    // A root ending with the runtime's group base is a split dispatch's variant.
    let group_base = tuxbox_xshader::group_base::take(&mut shader);
    let translate_shader = || {
        tuxbox_xshader::loop_report::with_program(report_program, || {
            tuxbox_xshader::rdna2::with_source_isa(source_isa, || {
                let run = || {
                    tuxbox_xshader::hlsl::with_store_view(store_view, || {
                        translate(&shader, consumer.as_deref(), pixel_order.as_deref(), stencil_target, wave32_host)
                    })
                };
                // The host runs IEEE-754 doubles (D3D12 DoublePrecisionFloatShaderOps).
                if f64_host { tuxbox_xshader::hlsl::with_host_f64(run) } else { run() }
            })
        })
    };
    let (mut hlsl, mut model) =
        if dxil_output.is_none() { tuxbox_xshader::hlsl::hlsl_only(translate_shader) } else { translate_shader() }?;
    // DXIL written directly, where the program's every part is ported.
    if let Some(path) = &dxil_output {
        let result = if matches!(shader.stage, Stage::Vertex | Stage::Pixel | Stage::Geometry | Stage::Mesh) {
            Some(direct(&shader).map(|program| program.bytes))
        } else {
            tuxbox_xshader::hlsl::take_direct()
        };
        match result {
            Some(Ok(dxil)) => fs::write(path, dxil).map_err(|e| format!("{}: {e}", path.display()))?,
            Some(Err(reason)) => eprintln!("{reason}"),
            None => eprintln!("direct: not attempted on this path"),
        }
    }
    let mut guesses = tuxbox_xshader::hlsl::take_stride_report();
    // Structured control flow can grow a program past the budget. The block
    // dispatcher form of the same program is then the one to keep, if smaller.
    if hlsl.len() > hlsl_budget(&hlsl)
        && let Ok((flat, flat_model)) =
            tuxbox_xshader::hlsl::structured_cfg::without(|| tuxbox_xshader::hlsl::hlsl_only(translate_shader))
    {
        let flat_guesses = tuxbox_xshader::hlsl::take_stride_report();
        if flat.len() < hlsl.len() {
            (hlsl, model) = (flat, flat_model);
            guesses = flat_guesses;
        }
    }
    if let Some(path) = &stride_report {
        fs::write(path, format_stride_report(&guesses)).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let hlsl = if group_base { tuxbox_xshader::group_base::offset(&hlsl).map_err(Error::Unsupported)? } else { hlsl };
    // DXC needed about 1.1 GB of memory per MB of unstructured HLSL at -O0: two
    // 10 MB programs took 11 GB each and starved the running title. Refuse such
    // a translation rather than hand it to the compiler.
    let budget = hlsl_budget(&hlsl);
    if hlsl.len() > budget {
        return Err(Error::Unsupported(format!(
            "translated HLSL of {} MiB exceeds the {} MiB compiler budget",
            hlsl.len() >> 20,
            budget >> 20
        )));
    }
    if let Some(path) = profile_output {
        let stage = match shader.stage {
            Stage::Pixel => "ps",
            Stage::Vertex => "vs",
            Stage::Geometry => "gs",
            Stage::Compute => "cs",
            Stage::Mesh => "ms",
            Stage::Hull | Stage::Domain | Stage::Amplification | Stage::Unknown(_) => {
                return Err("unsupported DXC stage".into());
            }
        };
        fs::write(&path, format!("{stage}_{model}")).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let mut instructions = 0;
    let mut consumed = 0;
    let mut ended = false;
    for ins in tuxbox_xshader::rdna2::instructions_for(&shader.isa, source_isa) {
        instructions += 1;
        consumed += ins.dwords * 4;
        ended |= ins.mnemonic == "s_endpgm";
    }
    println!("entry={:?}", shader.entry);
    println!(
        "decode: {instructions} instrs, consumed {consumed}/{} bytes, terminated_on_s_endpgm={ended}",
        shader.isa.len()
    );
    if let Some(digest) = stride_digest {
        println!("stride-digest={digest}");
    }
    fs::write(&output, hlsl).map_err(|e| format!("{}: {e}", output.display()))?;
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(Error::Other(error)) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
        Err(Error::Unsupported(error)) => {
            eprintln!("{error}");
            std::process::ExitCode::from(UNSUPPORTED_SHADER)
        }
    }
}

fn capabilities_json() -> &'static str {
    // `--dxil-out` needs the retired direct backend (`direct-dxil`).
    if cfg!(feature = "direct-dxil") {
        r#"{"options":["--hlsl-out","--profile-out","--dxil-out","--source-isa","--link-pixel","--pixel-order","--stencil-target","--wave32-host","--f64-host","--stride-table","--root","--stride-report","--stride-hints"]}"#
    } else {
        r#"{"options":["--hlsl-out","--profile-out","--source-isa","--link-pixel","--pixel-order","--stencil-target","--wave32-host","--f64-host","--stride-table","--root","--stride-report","--stride-hints"]}"#
    }
}

fn format_stride_report(guesses: &[tuxbox_xshader::hlsl::StrideGuess]) -> String {
    let mut out = String::from("{\n  \"strides\": [");
    for (i, g) in guesses.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let kind = if g.uav { "uav" } else { "srv" };
        let rejected = match g.rejected_hint {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        };
        let _ = write!(
            out,
            "\n    {{\n      \"kind\": \"{kind}\",\n      \"register\": {},\n      \"space\": {},\n      \"extent_bytes\": {},\n      \"stride_bytes\": {},\n      \"rejected_hint\": {rejected}\n    }}",
            g.register, g.space, g.extent_bytes, g.stride_bytes
        );
    }
    if !guesses.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

enum JsonValue {
    Null,
    Bool,
    U32(Option<u32>),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(text: &str) -> Result<JsonValue, String> {
        let mut p = JsonParser { bytes: text.as_bytes(), pos: 0 };
        let val = p.parse_value()?;
        if p.peek().is_some() {
            return Err(format!("trailing characters at byte {}", p.pos));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.consume(b"true").map(|()| JsonValue::Bool),
            Some(b'f') => self.consume(b"false").map(|()| JsonValue::Bool),
            Some(b'n') => self.consume(b"null").map(|()| JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!("unexpected byte '{}' at byte {}", c as char, self.pos)),
            None => Err("unexpected end of JSON input".into()),
        }
    }

    fn consume(&mut self, literal: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.bytes.get(self.pos..self.pos + 4).ok_or("invalid \\u escape")?;
                            let hex_str = std::str::from_utf8(hex).map_err(|_| "invalid \\u escape")?;
                            let code = u32::from_str_radix(hex_str, 16).map_err(|_| "invalid \\u escape")?;
                            let ch = char::from_u32(code).ok_or("invalid unicode scalar in \\u escape")?;
                            self.pos += 4;
                            out.push(ch);
                        }
                        _ => return Err(format!("invalid escape '\\{}'", esc as char)),
                    }
                }
                0..=0x1f => return Err("unescaped control character in string".into()),
                _ if b < 0x80 => out.push(b as char),
                _ => {
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..]).map_err(|_| "invalid UTF-8 in JSON string")?;
                    let ch = s.chars().next().ok_or("invalid UTF-8 in JSON string")?;
                    self.pos = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at byte {start}")),
        }
        let mut is_int = true;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_int = false;
            self.pos += 1;
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err(format!("invalid fraction in number at byte {start}"));
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_int = false;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err(format!("invalid exponent in number at byte {start}"));
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "invalid number")?;
        let val = if is_int { raw.parse::<u32>().ok() } else { None };
        Ok(JsonValue::U32(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(format!("expected string key at byte {}", self.pos));
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at byte {}", self.pos));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            map.insert(key, value);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
    }
}

/// `--stride-hints`: `{"strides": [{"kind": "srv"|"uav", "register": N, "space": N, "stride_bytes": N}, ...]}`.
fn parse_stride_hints(text: &str) -> Result<BTreeMap<(bool, u32, u32), u32>, String> {
    let root = JsonParser::parse_root(text).map_err(|e| format!("--stride-hints: {e}"))?;
    let JsonValue::Object(map) = root else {
        return Err("--stride-hints: expected an object with a \"strides\" array".into());
    };
    let Some(JsonValue::Array(entries)) = map.get("strides") else {
        return Err("--stride-hints: expected an object with a \"strides\" array".into());
    };
    let mut hints = BTreeMap::new();
    for (n, entry) in entries.iter().enumerate() {
        let bad = |what: &str| format!("--stride-hints: strides[{n}]: {what}");
        let JsonValue::Object(fields) = entry else {
            return Err(bad("expected an object"));
        };
        let uav = match fields.get("kind") {
            Some(JsonValue::Str(s)) if s == "srv" => false,
            Some(JsonValue::Str(s)) if s == "uav" => true,
            _ => return Err(bad("\"kind\" must be \"srv\" or \"uav\"")),
        };
        let field = |name: &str| match fields.get(name) {
            Some(JsonValue::U32(Some(v))) => Ok(*v),
            _ => Err(bad(&format!("\"{name}\" must be a 32-bit unsigned integer"))),
        };
        hints.insert((uav, field("register")?, field("space")?), field("stride_bytes")?);
    }
    Ok(hints)
}

#[cfg(test)]
#[path = "tests/main.rs"]
mod tests;
