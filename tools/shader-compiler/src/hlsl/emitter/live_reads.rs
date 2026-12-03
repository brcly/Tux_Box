//! Registers an instruction reads or writes that its decoded operand lists do
//! not show, for the entry-live analysis (`Emitter::live_in`).
//!
//! The decoder lists a destination as written and nothing else. Several
//! instructions also read it: an accumulator adds to it, a write of part of the
//! register keeps the rest, and a comparison against an immediate names the
//! register it compares as its destination. A register read this way before
//! anything writes it holds a launch value, which the translation only
//! provides for registers it knows are live.
use super::*;

/// Whether the SDWA or DPP control word of `ins` is SDWA (source 0 field 249).
fn sdwa(ins: &Insn) -> bool {
    matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) && ins.aux.sdwa.is_some() && ins.raw[0] & 0x1ff == 0xf9
}

/// Whether `ins` is a DPP16 form (source 0 field 250).
fn dpp16(ins: &Insn) -> bool {
    matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) && ins.aux.sdwa.is_some() && ins.raw[0] & 0x1ff == 0xfa
}

/// The destination registers `ins` reads before writing them.
pub(in crate::hlsl) fn destination_reads(ins: &Insn) -> Vec<Opnd> {
    let Some(&d) = ins.dst.first() else { return Vec::new() };
    let m = ins.mnemonic.as_str();
    let pair = || vec![d, hi(&d)];
    match m {
        // Accumulators: the destination is the addend.
        "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
        | "v_dot2c_f32_f16" | "v_dot4c_i32_i8" => return vec![d],
        // One lane, or one half, of the destination changes.
        "v_writelane_b32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" | "v_interp_p2_f16" => return vec![d],
        // The second interpolation step adds to the first's partial result.
        "v_interp_p2_f32" => return vec![d],
        // Both registers are read and written.
        "v_swap_b32" => return vec![d],
        // A conditional move keeps the destination when SCC is clear, and a
        // bit set or a constant multiply-add changes it in place.
        "s_cmov_b32" | "s_cmovk_i32" | "s_bitset0_b32" | "s_bitset1_b32" | "s_addk_i32" | "s_mulk_i32" => {
            return vec![d];
        }
        "s_cmov_b64" | "s_bitset0_b64" | "s_bitset1_b64" => return pair(),
        _ => {}
    }
    // A comparison against an immediate names the register it compares.
    if m.starts_with("s_cmpk_") {
        return vec![d];
    }
    // The 16-bit integer forms of `int16` write one half and keep the other.
    if super::super::int16::handles(m) && !m.starts_with("v_pk_") && ins.enc == Enc::Vop3 {
        return vec![d];
    }
    // The compact reciprocal writes the low half (`emit_vec`).
    if m == "v_rcp_f16" && ins.enc == Enc::Vop1 && ins.aux.sdwa.is_none() {
        return vec![d];
    }
    // SDWA with UNUSED_PRESERVE keeps the bytes outside the selected field.
    if sdwa(ins) && ins.enc != Enc::Vopc {
        let sd = ins.aux.sdwa.unwrap_or(0);
        if (sd >> 8) & 7 != 6 && (sd >> 11) & 3 == 2 {
            return vec![d];
        }
    }
    // DPP16 without BOUND_CTRL leaves a lane whose source lane is inactive alone.
    if dpp16(ins) && ins.enc != Enc::Vopc && ins.raw.get(1).is_some_and(|w| w & (1 << 19) == 0) {
        return vec![d];
    }
    // A D16 load fills one half of each register.
    if m.contains("_d16") && !m.contains("store") && matches!(ins.enc, Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Flat) {
        return vec![d];
    }
    // A D16 image load of an odd number of components fills half of its last register.
    if ins.enc == Enc::Mimg
        && ins.raw.get(1).is_some_and(|w| w >> 31 != 0)
        && !m.contains("store")
        && !m.contains("atomic")
        && image_data_registers(ins) > 0
        && (ins.aux.mask & 0xf).count_ones() % 2 == 1
        && let Opnd::Vgpr(n) = d
    {
        return vec![Opnd::Vgpr(n + image_data_registers(ins) - 1)];
    }
    Vec::new()
}

/// The register `ins` writes when its decoded destination names another.
/// `v_readlane_b32` and `v_readfirstlane_b32` write the scalar register whose
/// number the vector destination field holds. `None` when the decoded
/// destination is right. `Some(None)` when `ins` writes no register.
pub(in crate::hlsl) fn written_instead(ins: &Insn) -> Option<Option<Opnd>> {
    let m = ins.mnemonic.as_str();
    if matches!(m, "v_readlane_b32" | "v_readfirstlane_b32")
        && let Some(Opnd::Vgpr(n)) = ins.dst.first()
    {
        return Some(Some(Opnd::Sgpr(*n)));
    }
    m.starts_with("s_cmpk_").then_some(None)
}

#[cfg(test)]
#[path = "../../tests/hlsl/live_reads.rs"]
mod tests;
