//! Entry points: from an extracted shader to its translation.
use super::*;

mod abi;
mod compute_dxil;
mod exchange_loop;
mod pipeline;
mod prepared;
mod probes;
mod raster_counted;
mod raster_layout;
mod raster_peel;
mod raster_spills;
pub(in crate::hlsl) use abi::*;
pub use compute_dxil::{ComputeDxil, ShaderDxil, translate_compute_dxil};
pub use pipeline::*;
pub use probes::*;

/// Emit standalone DXIL for a supported compute or raster stage.
///
/// # Errors
/// Returns the unsupported stage, instruction or interface when lowering cannot preserve it.
pub fn translate_dxil(ex: &ShaderExtract, wave32_host: bool) -> Result<ShaderDxil, String> {
    if !direct_enabled() {
        return Err(DIRECT_RETIRED.into());
    }
    if ex.stage == Stage::Compute {
        return translate_compute_dxil(ex, wave32_host);
    }
    if !matches!(ex.stage, Stage::Vertex | Stage::Pixel | Stage::Geometry | Stage::Mesh) {
        return Err(format!("direct: {:?} stage is not supported", ex.stage));
    }
    let insns = disassemble(&ex.isa);
    if !ex.isa.len().is_multiple_of(4)
        || insns.iter().any(|ins| !ins.is_complete())
        || !insns.iter().any(|ins| ins.mnemonic == "s_endpgm")
    {
        return Err("direct: incomplete raster instruction stream".into());
    }
    if ex.stage == Stage::Mesh {
        let bytes = direct::lower_mesh(ex, insns)?;
        return Ok(ShaderDxil { bytes, model: direct::MODEL });
    }
    let (insns, origins) = if ex.stage == Stage::Pixel {
        let mut code = insns;
        raster_spills::discard_dead_masks(&mut code, crate::meta::pixel_wave_size(&ex.fssm));
        let mut origins = None;
        while let Some((next, sites)) = raster_peel::peel(&code) {
            let sites = sites
                .into_iter()
                .map(|(at, old)| {
                    (
                        at,
                        origins
                            .as_ref()
                            .and_then(|prior: &BTreeMap<usize, usize>| prior.get(&old))
                            .copied()
                            .unwrap_or(old),
                    )
                })
                .collect();
            code = next;
            origins = Some(sites);
        }
        raster_layout::close_rotated_entries(&mut code);
        raster_layout::normalize_latches(&mut code);
        if let Some((mut next, sites)) = raster_layout::relocate(&code) {
            // Placing the blocks can split a conditional edge into a test and jump.
            raster_layout::normalize_latches(&mut next);
            let sites = sites
                .into_iter()
                .map(|(at, old)| (at, origins.as_ref().and_then(|prior| prior.get(&old)).copied().unwrap_or(old)))
                .collect();
            (next, Some(sites))
        } else {
            (code, origins)
        }
    } else {
        (insns, None)
    };
    let prepared = pipeline::prepare_stage(ex, insns, None, &mut false, true, origins.as_ref())?
        .ok_or("direct: unsupported raster preparation")?;
    let bytes = direct::lower_raster(&prepared.em)?;
    Ok(ShaderDxil { bytes, model: direct::MODEL })
}
