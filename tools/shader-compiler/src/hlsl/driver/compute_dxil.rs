//! Standalone entry for the direct compute backend.
use super::*;

/// Direct compute output and the shader model encoded in its container.
pub struct ComputeDxil {
    /// DXBC container containing the DXIL program.
    pub bytes: Vec<u8>,
    /// Shader model (major, minor).
    pub model: (u32, u32),
}

/// Translate the compute stage to a DXIL container and its shader model.
/// The preparation and lowering do not run either source-text emitter.
///
/// # Errors
///
/// Reports unsupported stages, incomplete programs, incompatible wave sizes,
/// and operations or binding plans the direct backend cannot reproduce.
pub fn translate_compute_dxil(ex: &ShaderExtract, wave32_host: bool) -> Result<ComputeDxil, String> {
    if ex.stage != Stage::Compute {
        return Err(format!("direct: {:?} stage is not supported", ex.stage));
    }
    if ex
        .root_sig
        .as_ref()
        .and_then(|r| r.params.last())
        .is_some_and(|p| tuxbox_dxbc::group_base::is_group_base(&p.kind))
    {
        return Err("direct: split dispatch group base is not supported".into());
    }
    let dims @ [_, _, z] = compute_group(ex);
    let total = dims.into_iter().try_fold(1u32, u32::checked_mul);
    if !matches!(total, Some(1..=1024)) || z > 64 {
        return Err(format!("direct: invalid compute group dimensions {dims:?}"));
    }
    if ex.resources.is_empty() && crate::rdna2::empty_dispatch(&ex.isa) {
        return Ok(ComputeDxil { bytes: direct::empty(dims), model: direct::MODEL });
    }
    let insns = disassemble(&ex.isa);
    if let Some(ins) = insns.iter().find(|ins| !ins.is_complete()) {
        return Err(format!("direct: truncated {} at {:#x}", ins.mnemonic, ins.offset));
    }
    if !ex.isa.len().is_multiple_of(4) || !insns.iter().any(|ins| ins.mnemonic == "s_endpgm") {
        return Err("direct: incomplete compute instruction stream".into());
    }
    let lower = |insns| {
        let prepared = pipeline::prepare_stage(ex, insns, None, &mut false)?
            .ok_or("direct: persistent compute lowering is not supported")?;
        if wave32_host && prepared.em.required_wave_size == Some(64) {
            return Err("direct: this program needs a paired wave64 lowering on a wave32 host".into());
        }
        prepared.lower()
    };
    let bytes = match lower(insns) {
        Err(reason) if reason == lockstep::DISPATCHED_VOTE => lockstep::without_guards(|| lower(disassemble(&ex.isa)))?,
        result => result?,
    };
    Ok(ComputeDxil { bytes, model: direct::MODEL })
}
