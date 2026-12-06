//! Operand dependencies of pure full-word vector operations. Uniformity
//! follows the numeric lowering already ported, including implicit accumulators.
use super::{Enc, Insn, Opnd};

/// These operations define a whole VGPR from the listed inputs alone.
pub(super) fn sources(ins: &Insn) -> Option<impl Iterator<Item = &Opnd> + Clone> {
    if ins.aux.sdwa.is_some() || !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) {
        return None;
    }
    let count = match ins.mnemonic.as_str() {
        "v_mov_b32" | "v_cvt_f32_f16" | "v_cvt_f32_u32" | "v_cvt_u32_f32" | "v_cvt_f32_i32" | "v_cvt_i32_f32"
        | "v_rcp_iflag_f32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => 1,
        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_min_f32" | "v_max_f32"
        | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32"
        | "v_sub_nc_u32" | "v_max_u32" | "v_mul_hi_i32" | "v_fmac_f32" | "v_pack_b32_f16" => 2,
        "v_fma_f32" | "v_med3_u32" | "v_med3_f32" | "v_or3_b32" | "v_xor3_b32" | "v_add3_u32" | "v_cvt_pk_u8_f32"
        | "v_bfe_i32" => 3,
        _ if (super::super::float::ported(&ins.mnemonic)
            && !matches!(ins.mnemonic.as_str(), "v_fma_mixlo_f16" | "v_fma_mixhi_f16")
            || super::super::vector::ported(&ins.mnemonic)
                && ins.mnemonic != "v_cndmask_b32"
                && !ins.mnemonic.contains("_co_")) =>
        {
            ins.src.len()
        }
        _ => return None,
    };
    let accumulator = matches!(
        ins.mnemonic.as_str(),
        "v_fmac_f32"
            | "v_mac_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_legacy_f32"
            | "v_cvt_f16_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
    )
    .then(|| ins.dst.first())
    .flatten();
    Some(ins.src.get(..count)?.iter().chain(accumulator))
}
