//! Read Xbox shader containers and translate their native programs for desktop D3D12.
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

mod compute_hlsl;
mod constant_pixel;
pub mod group_base;
pub(crate) mod loop_guard;
pub mod loop_report;
use tuxbox_dxbc::fssm;
#[cfg(feature = "legacy-hlsl")]
pub mod hlsl;
#[cfg(feature = "legacy-hlsl")]
pub use hlsl::{ComputeDxil, ShaderDxil, translate_compute_dxil, translate_dxil};
#[cfg(feature = "legacy-hlsl")]
pub mod meta;
mod native_compute;
pub mod psv;
pub mod ray;
pub mod rdna2;
use tuxbox_dxbc::rootsig;
use tuxbox_dxbc::xdat;

pub use tuxbox_dxbc::{Chunk, Dxbc};
use tuxbox_dxbc::{SigElement, parse_signature_part};

/// Emits a pixel shader whose exports and live samples can be determined statically.
#[must_use]
pub fn independent_pixel_hlsl(shader: &ShaderExtract) -> Option<String> {
    constant_pixel::hlsl(shader)
}

/// Whether the lowering needs the runtime's native TLAS root descriptor.
#[must_use]
pub fn requires_inline_ray_query(shader: &ShaderExtract) -> bool {
    #[cfg(feature = "legacy-hlsl")]
    if hlsl::radiance_probe::identify(shader).is_some() {
        return true;
    }
    #[cfg(feature = "legacy-hlsl")]
    if hlsl::scarlett_rays::identify(shader).is_some() {
        return true;
    }
    compute_hlsl::card_direct_shadow(shader)
}

/// Translate a standalone shader when its complete behavior is supported by TuxBox.
#[must_use]
pub fn independent_hlsl(shader: &ShaderExtract) -> Option<String> {
    match shader.stage {
        Stage::Pixel => independent_pixel_hlsl(shader),
        Stage::Compute => compute_hlsl::hlsl(shader),
        Stage::Vertex
        | Stage::Geometry
        | Stage::Hull
        | Stage::Domain
        | Stage::Mesh
        | Stage::Amplification
        | Stage::Unknown(_) => None,
    }
}

/// The shader stage a program runs as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Pixel shader.
    Pixel,
    /// Vertex shader.
    Vertex,
    /// Geometry shader.
    Geometry,
    /// Hull shader.
    Hull,
    /// Domain shader.
    Domain,
    /// Compute shader.
    Compute,
    /// Mesh shader.
    Mesh,
    /// Amplification shader.
    Amplification,
    /// A program kind this translator does not name, by its DXIL value.
    Unknown(u16),
}

impl From<u16> for Stage {
    fn from(kind: u16) -> Self {
        match kind {
            0 => Self::Pixel,
            1 => Self::Vertex,
            2 => Self::Geometry,
            3 => Self::Hull,
            4 => Self::Domain,
            5 => Self::Compute,
            13 => Self::Mesh,
            14 => Self::Amplification,
            other => Self::Unknown(other),
        }
    }
}

/// Native code, launch configuration and Direct3D interface for one stage.
#[derive(Clone, Debug)]
pub struct ShaderExtract {
    /// The stage the program runs as.
    pub stage: Stage,
    /// Shader model `(major, minor)`.
    pub shader_model: (u32, u32),
    /// Feature requirements declared in the container's SFI0 part.
    pub required_features: Option<u64>,
    /// Entry point name, when the container records one.
    pub entry: Option<String>,
    /// The program's native RDNA 2 instructions.
    pub isa: Vec<u8>,
    /// Includes any constants addressed relative to the program counter.
    pub isa_data: Vec<u8>,
    /// Where `isa` starts inside `fssm`.
    pub isa_offset_in_fssm: usize,
    /// The four dwords before the program in `fssm`.
    pub isa_preamble: [u32; 4],
    /// The FSSM part that holds the native program.
    pub fssm: Vec<u8>,
    /// Whether the DXIL bitcode was stripped from the container.
    pub bitcode_stripped: bool,
    /// The FSPX launch configuration, when present.
    pub fspx_config: Option<[u32; 7]>,
    /// The pixel inputs a PS09 raster configuration declares.
    pub ps09_pixel_inputs: Option<u32>,
    /// Signature registers declared constant over a primitive.
    pub flat_inputs: Vec<u32>,
    /// Output registers declared without interpolation.
    pub flat_outputs: Vec<u32>,
    /// Interpolated half-float input elements, `(register, component mask)` in declaration order.
    pub half_inputs: Vec<(u32, u8)>,
    /// Thread group size from the PSV0 part.
    pub psv_threads: Option<[u32; 3]>,
    /// Input signature elements.
    pub input_sig: Vec<SigElement>,
    /// Output signature elements.
    pub output_sig: Vec<SigElement>,
    /// Per-primitive signature elements.
    pub primitive_sig: Vec<SigElement>,
    /// Whether the container has an input signature part.
    pub has_input_sig: bool,
    /// Whether the container has an output signature part.
    pub has_output_sig: bool,
    /// Whether the container has a root signature part.
    pub has_root_sig: bool,
    /// Whether the container has a PSV0 part.
    pub has_psv0: bool,
    /// Resource bindings from PSV0.
    pub resources: Vec<psv::PsvResource>,
    /// Geometry shader launch information from PSV0.
    pub gs_info: Option<psv::GsInfo>,
    /// Mesh shader launch information from PSV0.
    pub mesh_info: Option<psv::MeshInfo>,
    /// The root signature, when present.
    pub root_sig: Option<rootsig::RootSig>,
}

struct NativeProgram {
    stage: Stage,
    sm: (u32, u32),
    bitcode_stripped: bool,
    entry: Option<String>,
    fssm: Vec<u8>,
    isa: Vec<u8>,
    isa_data: Vec<u8>,
    isa_off: usize,
    isa_preamble: [u32; 4],
    fspx_config: Option<[u32; 7]>,
}

fn feeds_rasterizer(code: &[u8]) -> bool {
    use rdna2::{Enc, Opnd};
    for (number, ins) in rdna2::instructions(code).enumerate() {
        match ins.enc {
            // POS0 or PARAM exports. A merged stage can call a separate
            // fetch program through the s[12:13] pair before producing outputs.
            Enc::Exp if ins.aux.imm == 12 || (32..64).contains(&ins.aux.imm) => return true,
            Enc::Sop1
                if number < 16
                    && ins.mnemonic == "s_swappc_b64"
                    && ins.dst == [Opnd::Sgpr(12)]
                    && ins.src == [Opnd::Sgpr(12)] =>
            {
                return true;
            }
            Enc::Sop2
            | Enc::Sopk
            | Enc::Sop1
            | Enc::Sopc
            | Enc::Sopp
            | Enc::Smem
            | Enc::Vop2
            | Enc::Vop1
            | Enc::Vopc
            | Enc::Vop3
            | Enc::Vinterp
            | Enc::Ds
            | Enc::Mubuf
            | Enc::Mtbuf
            | Enc::Mimg
            | Enc::Flat
            | Enc::Exp
            | Enc::Unknown => {}
        }
    }
    false
}

fn native_dxil(body: &[u8]) -> Result<NativeProgram, String> {
    let (header, _) = body.split_at_checked(24).ok_or("truncated DXIL program header")?;
    let fields = header.as_chunks::<4>().0;
    if &fields[2] != b"DXIL" {
        return Err("missing DXIL bitcode header".into());
    }
    let version = u32::from_le_bytes(fields[0]);
    let size = (u32::from_le_bytes(fields[1]) as usize).checked_mul(4).ok_or("invalid DXIL size")?;
    let program = body.get(..size).ok_or("DXIL program exceeds part")?;
    let bitcode = program
        .get(8..)
        .and_then(|p| p.get(u32::from_le_bytes(fields[4]) as usize..))
        .and_then(|p| p.get(..u32::from_le_bytes(fields[5]) as usize))
        .ok_or("invalid DXIL bitcode range")?;
    let stage = Stage::from((version >> 16) as u16);
    let variants = xdat::programs(program.get(24..).ok_or("invalid XDAT program size")?)?;
    let choose_vertex = stage == Stage::Vertex && variants.len() > 1;
    let mut first = None;
    let mut error = String::from("XDAT contains no executable shader");
    for bytes in variants {
        match fssm::decode(&bytes) {
            Ok(decoded) => {
                let preferred = !choose_vertex || feeds_rasterizer(&decoded.isa);
                if preferred || first.is_none() {
                    first = Some((bytes, decoded));
                }
                if preferred {
                    break;
                }
            }
            Err(reason) => error = reason,
        }
    }
    let (fssm, decoded) = first.ok_or(error)?;
    Ok(NativeProgram {
        stage,
        sm: ((version >> 4) & 15, version & 15),
        bitcode_stripped: bitcode == b"NOBC",
        entry: decoded.entry,
        isa: decoded.isa,
        isa_data: decoded.isa_data,
        isa_off: decoded.isa_offset,
        isa_preamble: decoded.preamble,
        fssm,
        fspx_config: None,
    })
}

/// The serialized root signature inside `bytes`: a DXBC container with an RTS0
/// chunk, or a bare RTS0 payload.
fn root_payload(bytes: &[u8]) -> Result<&[u8], String> {
    if bytes.get(..4) != Some(b"DXBC") {
        return Ok(bytes);
    }
    let container = Dxbc::parse(bytes)?;
    container
        .chunk(b"RTS0")
        .map(|chunk| &bytes[chunk.offset..chunk.offset + chunk.size])
        .ok_or_else(|| "the root signature container has no RTS0 chunk".to_string())
}

/// Extracts the native stage and the metadata used to compile and link it.
///
/// # Errors
///
/// As [`extract_with_root`] without a replacement root.
pub fn extract(bytes: &[u8]) -> Result<ShaderExtract, String> {
    extract_with_root(bytes, None)
}

/// As [`extract`], with `root` standing in for the container's own RTS0.
///
/// A title can pair a program with a root other than the one it was compiled
/// with, and the runtime grafts that root in before translating. A record of a
/// pipeline keeps the title's bytecode and its root apart, so a replay passes
/// the root here instead of rewriting the container.
///
/// # Errors
///
/// A message when the container is not valid DXBC, holds no native Xbox program, lacks compute group
/// dimensions, has an invalid pixel configuration, or has a signature or root that cannot be read.
///
/// # Panics
///
/// Never: each `expect` converts a value the function has already bounded.
pub fn extract_with_root(bytes: &[u8], root: Option<&[u8]>) -> Result<ShaderExtract, String> {
    let container = Dxbc::parse(bytes)?;
    let part = |tag: &[u8; 4]| container.chunk(tag).map(|c| &bytes[c.offset..c.offset + c.size]);
    let signature = |tags: &[&[u8; 4]]| -> Result<Option<Vec<SigElement>>, String> {
        tags.iter().find_map(|tag| part(tag).map(|payload| parse_signature_part(tag, payload))).transpose()
    };
    let validation = part(b"PSV0");
    let threads = validation.and_then(psv::parse_compute_threads);
    let code = match (part(b"DXIL"), part(b"ACCC")) {
        (Some(payload), _) => native_dxil(payload)?,
        (_, Some(payload)) => native_compute::extract(payload, threads.ok_or("missing compute group dimensions")?)?,
        _ => return Err("DXBC contains no native Xbox program".into()),
    };
    let ps09_pixel_inputs = match part(b"TBGP") {
        Some(config) if code.stage == Stage::Pixel && config.len() == 380 => {
            Some(u32::from_le_bytes(config[88..92].try_into().expect("a 4-byte range")))
        }
        Some(_) => return Err("invalid PS09 pixel configuration".into()),
        None => None,
    };
    let mut inputs = signature(&[b"ISG1", b"ISGN"])?;
    if code.stage == Stage::Pixel
        && let (Some(sig), Some(psv)) = (&mut inputs, validation)
    {
        for position in sig.iter_mut().filter(|e| e.sysval == 1) {
            position.interpolation = hlsl::position_mode(psv, position);
        }
    }
    let outputs = signature(&[b"OSG1", b"OSG5", b"OSGN"])?;
    let primitive_sig = if code.stage == Stage::Mesh { signature(&[b"PSG1"])?.unwrap_or_default() } else { Vec::new() };
    let embedded = part(b"RTS0");
    let root = match root {
        Some(bytes) => Some(root_payload(bytes)?),
        None => embedded,
    };
    let (flat_inputs, flat_outputs) = validation.and_then(hlsl::flat_registers).unwrap_or_default();
    let half_inputs = validation.and_then(hlsl::half_inputs).unwrap_or_default();
    Ok(ShaderExtract {
        stage: code.stage,
        shader_model: code.sm,
        required_features: part(b"SFI0").and_then(|p| p.try_into().ok()).map(u64::from_le_bytes),
        entry: code.entry,
        isa: code.isa,
        isa_data: code.isa_data,
        isa_offset_in_fssm: code.isa_off,
        isa_preamble: code.isa_preamble,
        fssm: code.fssm,
        bitcode_stripped: code.bitcode_stripped,
        fspx_config: code.fspx_config,
        ps09_pixel_inputs,
        flat_inputs,
        flat_outputs,
        half_inputs,
        psv_threads: threads,
        has_input_sig: inputs.is_some(),
        has_output_sig: outputs.is_some(),
        input_sig: inputs.unwrap_or_default(),
        output_sig: outputs.unwrap_or_default(),
        primitive_sig,
        has_psv0: validation.is_some(),
        resources: validation.map(psv::parse_psv0).transpose()?.unwrap_or_default(),
        gs_info: validation.and_then(psv::parse_psv0_gs),
        mesh_info: validation.and_then(psv::parse_mesh_info),
        has_root_sig: root.is_some(),
        root_sig: root.map(rootsig::parse_rts0).transpose()?,
    })
}
