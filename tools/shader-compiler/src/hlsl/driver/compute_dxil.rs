//! Standalone entry for the direct compute backend.
use super::*;

/// Direct shader output and the shader model encoded in its container.
pub struct ShaderDxil {
    /// DXBC container containing the DXIL program.
    pub bytes: Vec<u8>,
    /// Shader model (major, minor).
    pub model: (u32, u32),
}

/// Standalone compute output.
pub type ComputeDxil = ShaderDxil;

/// Translate the compute stage to a DXIL container and its shader model.
/// The preparation and lowering do not run either source-text emitter.
///
/// # Errors
///
/// Reports unsupported stages, incomplete programs, incompatible wave sizes,
/// and operations or binding plans the direct backend cannot reproduce.
pub fn translate_compute_dxil(ex: &ShaderExtract, wave32_host: bool) -> Result<ComputeDxil, String> {
    if !direct_enabled() {
        return Err(DIRECT_RETIRED.into());
    }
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
    let total = dims.into_iter().try_fold(1u32, u32::checked_mul).unwrap_or(0);
    if !(1..=1024).contains(&total) || z > 64 {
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
    if allocation_wave::selects(ex, &insns) {
        return Err(allocation_wave::DIRECT_REFUSAL.into());
    }
    let lower = |insns| {
        let prepared = pipeline::prepare_stage(ex, insns, None, &mut false, false, None)?
            .ok_or("direct: persistent compute lowering is not supported")?;
        if wave32_host && prepared.em.required_wave_size == Some(64) {
            if paired_wave64::single_wave_control(ex, total) {
                return paired_wave64::lower_paired(ex, false);
            }
            return Err("direct: this program needs a paired wave64 lowering on a wave32 host".into());
        }
        prepared.lower()
    };
    let bytes = match lower(insns) {
        Err(reason) if reason == lockstep::DISPATCHED_VOTE => lockstep::without_guards(|| lower(disassemble(&ex.isa)))?,
        Err(reason) if reason == lockstep::LANE_READ_IN_LOOP => {
            match lockstep::swizzle_loop(dims, || lower(disassemble(&ex.isa))) {
                Ok(bytes) => bytes,
                Err(_) if paired_wave64::takes_over(ex, &reason) => paired_wave64::lower_taken_over(ex, &reason)?,
                Err(_) => return Err(reason),
            }
        }
        Err(reason)
            if reason == lockstep::PERMUTE_BEHIND_BRANCH
                || total == 32 && indexed_lane::read_in_nonuniform_loop(&reason) =>
        {
            // Every host lane participates in the read, including lanes outside guest EXEC.
            // Preparation proves that scalar branches and mask operations stay wave-wide.
            lockstep::numbered_wave(|| lower(disassemble(&ex.isa)))?
        }
        Err(reason) if reason == paired_wave64::INCOMPLETE_WAVE64 && total < 64 => {
            paired_wave64::lower_taken_over(ex, &reason)?
        }
        Err(reason)
            if paired_wave64::takes_over_wave_control(ex, total, &reason)
                || paired_wave64::takes_over_row_scan(ex, total, &reason)
                || reason.starts_with("v_readlane_b32 at ") && paired_wave64::takes_over(ex, &reason) =>
        {
            paired_wave64::lower_taken_over(ex, &reason)?
        }
        result => result?,
    };
    Ok(ComputeDxil { bytes, model: direct::MODEL })
}
