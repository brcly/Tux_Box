//! Input registers and binding metadata consumed by the gameplay HLSL emitter.

/// The depth block may run ordinary early tests speculatively. Only an explicit
/// DEPTH_BEFORE_SHADER request allows those tests to suppress pixel UAV writes.
pub(crate) fn pixel_depth_before_shader(fssm: &[u8]) -> bool {
    // Colour-only early-Z, with optional KILL_ENABLE and EXEC_ON_NOOP.
    pixel_depth_control(fssm).is_some_and(|bits| bits & !0x440 == 0x1010)
}

fn pixel_depth_control(fssm: &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(*pixel_descriptor(fssm)?.get(0x18c..)?.first_chunk()?))
}

/// FSSM 1.1 pixel descriptor flags. Bit 5 distinguishes the narrow EXEC ABI.
pub(crate) fn pixel_wave_size(fssm: &[u8]) -> Option<u8> {
    let flag = pixel_descriptor(fssm)?.get(0x14)?;
    Some(if flag & 0x20 != 0 { 32 } else { 64 })
}

pub(crate) fn pixel_wave32(fssm: &[u8]) -> bool {
    pixel_wave_size(fssm) == Some(32)
}

fn pixel_descriptor(fssm: &[u8]) -> Option<&[u8]> {
    if fssm.get(..8)? != b"FSSM\x01\x01\0\0" {
        return None;
    }
    let image = fssm.get(16..)?;
    if u64::from_le_bytes(*image.first_chunk()?) != 6 {
        return None;
    }
    let offset = u64::from_le_bytes(*image.get(0x30..)?.first_chunk()?);
    image.get(usize::try_from(offset).ok()?..)
}

/// The PS configuration in FSSM 1.1 carries SPI_PS_INPUT_ENA at 0x248.
/// RDNA2 packs the front-face and ancillary words after the barycentrics,
/// line stipple and position components, skipping disabled inputs.
#[derive(Clone, Copy)]
pub(crate) enum PixelSystemInput {
    FrontFace = 12,
    Ancillary = 13,
}

pub(crate) fn pixel_system_vgpr(fssm: &[u8], input: PixelSystemInput) -> Option<usize> {
    let enabled = ps_input_enable(fssm)?;
    let bit = input as usize;
    (enabled & (1 << bit) != 0).then(|| packed_pixel_vgpr(enabled, bit))
}

pub(crate) fn ps_input_enable(fssm: &[u8]) -> Option<u32> {
    if fssm.get(..8)? != b"FSSM\x01\x01\0\0" {
        return None;
    }
    let enabled = u32::from_le_bytes(*fssm.get(0x248..)?.first_chunk()?);
    (enabled >> 16 == 0).then_some(enabled)
}

fn packed_pixel_vgpr(enabled: u32, bit: usize) -> usize {
    const WIDTHS: [usize; 13] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1];
    WIDTHS[..bit].iter().enumerate().filter(|(i, _)| enabled & (1 << i) != 0).map(|(_, width)| width).sum()
}

/// The VGPRs the input enable fills: how many the barycentrics take (`v0` up),
/// and how many all enabled inputs take.
pub(crate) fn pixel_input_vgprs(fssm: &[u8]) -> Option<(usize, usize)> {
    let enabled = ps_input_enable(fssm)?;
    Some((packed_pixel_vgpr(enabled, 7), packed_pixel_vgpr(enabled, 13)))
}

/// Position components follow the enabled barycentric/stipple registers.
/// A disabled component occupies no VGPR, including when W follows X/Y or Z.
pub(crate) fn position_vgprs(fssm: &[u8], read: u8) -> Option<[Option<usize>; 4]> {
    let enabled = ps_input_enable(fssm)?;
    if read == 0 || (enabled >> 8) & 15 != u32::from(read) {
        return None;
    }
    Some(std::array::from_fn(|i| (read & (1 << i) != 0).then(|| packed_pixel_vgpr(enabled, 8 + i))))
}

/// The VGPR of each position component the input enable turns on, whatever the
/// signature says the program reads. `None` without an input enable.
pub(crate) fn enabled_position_vgprs(fssm: &[u8]) -> Option<[Option<usize>; 4]> {
    let enabled = ps_input_enable(fssm)?;
    Some(std::array::from_fn(|i| (enabled >> (8 + i) & 1 != 0).then(|| packed_pixel_vgpr(enabled, 8 + i))))
}

#[cfg(test)]
#[path = "tests/meta/pixel_inputs.rs"]
mod pixel_inputs;

pub use tuxbox_dxbc::{SigElement, has_packing_mismatch, parse_signature, pixel_input_order};

pub use crate::psv::{
    GsInfo, MeshInfo, PsvResource, parse_compute_threads, parse_mesh_info, parse_psv0, parse_psv0_gs,
};

pub use crate::rootsig::{RootParam, RootParamKind, RootRange, RootSig, parse_rts0};
