//! Stand-in for the retired direct DXIL backend (`retired/direct`).
//!
//! Translations go RDNA 2 → HLSL → DXC. The backend that wrote DXIL straight
//! from the prepared program is kept, unbuilt, behind the `direct-dxil`
//! feature. Without it every direct lowering is refused with
//! [`DIRECT_RETIRED`], so callers keep their HLSL exactly as they do for an
//! unported program.
use super::{DIRECT_RETIRED, Emitter};
use crate::ShaderExtract;
use crate::rdna2::Insn;

/// The shader model the direct backend wrote; only reached alongside an error.
pub(in crate::hlsl) const MODEL: (u32, u32) = (6, 6);

pub(in crate::hlsl) fn lower(_em: &Emitter) -> Result<Vec<u8>, String> {
    Err(DIRECT_RETIRED.into())
}

pub(in crate::hlsl) fn lower_raster(_em: &Emitter) -> Result<Vec<u8>, String> {
    Err(DIRECT_RETIRED.into())
}

pub(in crate::hlsl) fn lower_mesh(_ex: &ShaderExtract, _insns: Vec<Insn>) -> Result<Vec<u8>, String> {
    Err(DIRECT_RETIRED.into())
}

/// Never called in this build: its callers check [`super::direct_enabled`]
/// first, so no empty container is produced without the backend.
pub(in crate::hlsl) fn empty(_threads: [u32; 3]) -> Vec<u8> {
    Vec::new()
}
