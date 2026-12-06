//! Numeric raster operands and full-word ALU results.
use super::*;

pub(super) fn scalar_word_alu(ins: &Insn) -> bool {
    matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk)
        && matches!(
            ins.mnemonic.as_str(),
            "s_mov_b32"
                | "s_movk_i32"
                | "s_cselect_b32"
                | "s_brev_b32"
                | "s_bitset0_b32"
                | "s_bitset1_b32"
                | "s_lshl_b32"
                | "s_lshr_b32"
                | "s_ashr_i32"
                | "s_bfe_i32"
                | "s_bfe_u32"
                | "s_bfm_b32"
                | "s_addk_i32"
                | "s_mulk_i32"
                | "s_sub_i32"
                | "s_ff1_i32_b32"
                | "s_bcnt1_i32_b32"
                | "s_bcnt1_i32_b64"
                | "s_min_u32"
                | "s_max_u32"
                | "s_max_i32"
                | "s_min_i32"
                | "s_add_i32"
                | "s_add_u32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_mul_i32"
                | "s_mul_hi_u32"
        )
}

pub(super) fn vector_pair(ins: &Insn) -> bool {
    matches!(ins.enc, Enc::Vop3) && matches!(ins.mnemonic.as_str(), "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64")
}

/// A carry writes a lane mask in addition to its primary VGPR result. The
/// compact encoding's implicit VCC is just as observable as VOP3B's SDST.
pub(super) fn carry_mask(ins: &Insn) -> Option<Opnd> {
    if !matches!(
        ins.mnemonic.as_str(),
        "v_add_co_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32"
    ) {
        return None;
    }
    if ins.enc == Enc::Vop2 {
        return Some(Opnd::VccLo);
    }
    if ins.enc != Enc::Vop3 {
        return None;
    }
    match (ins.raw[0] >> 8) & 127 {
        n @ 0..=105 => Some(Opnd::Sgpr(u8::try_from(n).expect("SGPR destination"))),
        106 => Some(Opnd::VccLo),
        _ => None,
    }
}

pub(super) fn writes_vcc(ins: &Insn) -> bool {
    !ins.mnemonic.starts_with("v_cmpx_")
        && (ins.dst.iter().any(|dst| matches!(dst, Opnd::VccLo | Opnd::VccHi))
            || carry_mask(ins) == Some(Opnd::VccLo)
            || crate::rdna2::clobbers_scalar(ins, 106)
            || crate::rdna2::clobbers_scalar(ins, 107))
}

pub(super) fn carry_writes(ins: &Insn, narrow: bool) -> Vec<Reg> {
    match carry_mask(ins) {
        Some(Opnd::Sgpr(base)) => (base..base + if narrow { 1 } else { 2 }).map(Reg::S).collect(),
        Some(Opnd::VccLo) => vec![Reg::VccLo, Reg::VccHi],
        _ => Vec::new(),
    }
}

/// SDWA VOPC consumes its explicitly selected words. DPP also occupies an
/// extra encoding word, but requires separate cross-lane semantics.
pub(super) fn sdwa_comparison(ins: &Insn) -> bool {
    ins.enc == Enc::Vopc
        && ins.raw[0] & 0x1ff == 249
        && ins.aux.sdwa.is_some()
        && ["_u32", "_i32", "_f32"].iter().any(|suffix| ins.mnemonic.ends_with(suffix))
}

/// A fresh low-half conversion cannot define the untouched upper bits.
pub(super) fn result_kind(ins: &Insn, defined: &BTreeMap<Reg, Defined>) -> Defined {
    if ins.mnemonic == "v_mov_b32"
        && ins.aux.sdwa.is_none()
        && let Some(Opnd::Vgpr(src)) = ins.src.first()
        && defined.get(&Reg::V(*src)) == Some(&Defined::LowHalf)
    {
        return Defined::LowHalf;
    }
    if ins.mnemonic != "v_cvt_f16_f32" {
        return Defined::Word;
    }
    let Some(Opnd::Vgpr(dst)) = ins.dst.first() else { return Defined::Word };
    if matches!(defined.get(&Reg::V(*dst)), Some(Defined::Word | Defined::WaveUniform)) {
        return Defined::Word;
    }
    if let Some(sd) = ins.aux.sdwa {
        if (sd >> 8) & 7 == 6 || (sd >> 11) & 3 != 2 {
            return Defined::Word;
        }
        if (sd >> 8) & 7 == 5 && defined.get(&Reg::V(*dst)) == Some(&Defined::LowHalf) {
            return Defined::Word;
        }
    }
    Defined::LowHalf
}

impl Lowering<'_, '_> {
    /// A half predicate reads only its selected half; a 64-bit predicate
    /// consumes both physical words, including the high word of a zero test.
    pub(super) fn raster_compare_operands(&self, ins: &Insn, defined: &BTreeMap<Reg, Defined>) -> Result<(), String> {
        for src in &ins.src[..2] {
            let low_half = ins.mnemonic.ends_with("_f16")
                && ins.aux.sdwa.is_none()
                && (ins.enc != Enc::Vop3 || ins.raw[0] & 0x7800 == 0)
                && matches!(src, Opnd::Vgpr(n) if defined.get(&Reg::V(*n)) == Some(&Defined::LowHalf));
            if !low_half {
                self.check_raster_operand(src, defined)?;
            }
            if ins.mnemonic.ends_with("64") {
                match *src {
                    Opnd::Vgpr(n @ 0..=254) => self.check_raster_operand(&Opnd::Vgpr(n + 1), defined)?,
                    Opnd::Sgpr(n @ 0..=104) => self.check_raster_operand(&Opnd::Sgpr(n + 1), defined)?,
                    Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => {}
                    Opnd::Sgpr(_)
                    | Opnd::Vgpr(_)
                    | Opnd::VccLo
                    | Opnd::VccHi
                    | Opnd::ExecLo
                    | Opnd::ExecHi
                    | Opnd::M0
                    | Opnd::Scc
                    | Opnd::Null
                    | Opnd::Raw(_)
                    | Opnd::Temp(_) => {
                        return Err("direct: undefined pixel compare register pair".into());
                    }
                }
            }
        }
        Ok(())
    }

    /// The two full-word scratch registers have no launch value. The SDST bits
    /// in a literal hardware write do not name a scalar destination register.
    pub(super) fn raster_scratch(
        &mut self,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        if ins.mnemonic == "s_setreg_imm32_b32" && ins.aux.imm == 0x881 && ins.raw.get(1) == Some(&0) {
            // A reset after RTZ must update the modeled field too. This also
            // handles the default-mode write accepted by the mesh frontend.
            self.instruction(self.current, block)?;
            return Ok(true);
        }
        let scratch = match ins.raw[0] & 0xffff {
            0xf814 => Reg::Hw(1),
            0xf815 => Reg::Hw(2),
            _ => return Ok(false),
        };
        let dst = match (ins.mnemonic.as_str(), ins.dst.as_slice()) {
            ("s_setreg_imm32_b32", _) => scratch,
            ("s_getreg_b32", [Opnd::Sgpr(dst)]) => {
                if !defined.contains_key(&scratch) {
                    return Err("direct: read of uninitialized raster scratch register".into());
                }
                Reg::S(*dst)
            }
            _ => return Ok(false),
        };
        self.instruction(self.current, block)?;
        defined.insert(dst, Defined::Word);
        Ok(true)
    }

    /// Region lowerings use the same partial-word and pair definitions as
    /// the main instruction loop. A low-half write never defines its high bits.
    pub(super) fn raster_alu_initialized(
        &mut self,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<Reg, String> {
        let kind = result_kind(ins, defined);
        let reg = self.raster_alu(block, ins, defined)?;
        defined.insert(reg, kind);
        if vector_pair(ins)
            && let Reg::V(n) = reg
        {
            defined.insert(Reg::V(n + 1), Defined::Word);
        }
        Ok(reg)
    }

    pub(super) fn raster_alu(
        &mut self,
        block: usize,
        ins: &Insn,
        initialized: &BTreeMap<Reg, Defined>,
    ) -> Result<Reg, String> {
        let m = ins.mnemonic.as_str();
        let float = matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) && crate::hlsl::direct::float::ported(m);
        let compare = matches!(ins.enc, Enc::Vopc | Enc::Vop3)
            && ins.dst == [Opnd::VccLo]
            && m.starts_with("v_cmp_")
            && ["32", "_f16", "_u64", "_i64"].iter().any(|suffix| m.ends_with(suffix));
        let ordinary = vector_pair(ins)
            || scalar_word_alu(ins)
            || matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
                && matches!(
                    m,
                    "v_mov_b32"
                        | "v_cvt_pk_u8_f32"
                        | "v_bfe_i32"
                        | "v_cndmask_b32"
                        | "v_pack_b32_f16"
                        | "v_and_or_b32"
                        | "v_bfe_u32"
                        | "v_bfi_b32"
                        | "v_bcnt_u32_b32"
                        | "v_mul_lo_u32"
                        | "v_mul_u32_u24"
                        | "v_mad_u32_u24"
                        | "v_med3_u32"
                        | "v_med3_i32"
                        | "v_or3_b32"
                        | "v_xor3_b32"
                        | "v_alignbit_b32"
                        | "v_perm_b32"
                        | "v_mul_hi_i32"
                        | "v_mul_hi_u32"
                        | "v_add3_u32"
                        | "v_max3_i32"
                        | "v_lshl_add_u32"
                        | "v_add_lshl_u32"
                        | "v_xad_u32"
                        | "v_xor_b32"
                        | "v_not_b32"
                        | "v_bfrev_b32"
                        | "v_ffbl_b32"
                        | "v_ffbh_u32"
                        | "v_ffbh_i32"
                        | "v_and_b32"
                        | "v_or_b32"
                        | "v_max_u32"
                        | "v_min_u32"
                        | "v_min_i32"
                        | "v_max_i32"
                        | "v_lshl_or_b32"
                        | "v_lshlrev_b32"
                        | "v_ashrrev_i32"
                        | "v_lshrrev_b32"
                        | "v_add_nc_u32"
                        | "v_sub_nc_u32"
                        | "v_subrev_nc_u32"
                        | "v_add_co_u32"
                        | "v_sub_co_u32"
                        | "v_subrev_co_u32"
                        | "v_add_co_ci_u32"
                        | "v_sub_co_ci_u32"
                        | "v_subrev_co_ci_u32"
                );
        // A full destination needs no old bits from the VGPR. The shared
        // SDWA lowering selects the source half before interpreting its bits.
        let word_conversion = matches!(m, "v_cvt_f32_u32" | "v_cvt_f32_f16")
            && ins.aux.sdwa.is_some_and(|sd| {
                let modifiers = sd & 0x0038_e000;
                (sd >> 8) & 7 == 6
                    && matches!((sd >> 16) & 7, 4 | 5)
                    && (modifiers == 0
                        || m == "v_cvt_f32_u32" && modifiers == 0x4000
                        || m == "v_cvt_f32_f16" && modifiers & !0xc000 == 0)
            });
        // These integer operations and byte conversions take ordinary word
        // operands. SDWA selects their source byte or half before evaluation.
        // A full-word destination never consumes an uninitialized old value.
        let full_word_sdwa = matches!(
            m,
            "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_cvt_f32_ubyte0"
                | "v_cvt_f32_ubyte1"
                | "v_cvt_f32_ubyte2"
                | "v_cvt_f32_ubyte3"
        ) && ins.aux.sdwa.is_some_and(|sd| (sd >> 8) & 7 == 6 && sd & 0x3838_e000 == 0);
        // Pack a converted half into the low or high 16 bits. SDWA applies the
        // source select and destination insert; the conversion itself is the
        // ordinary `v_cvt_f16_f32` path.
        let half_pack = m == "v_cvt_f16_f32"
            && ins.aux.sdwa.is_some_and(|sd| matches!((sd >> 8) & 7, 4..=6) && (sd >> 16) & 7 == 6);
        if !(float || compare || ordinary)
            || ins.aux.sdwa.is_some()
                && !(word_conversion || full_word_sdwa || half_pack || compare && sdwa_comparison(ins))
        {
            return Err(format!("direct: raster instruction {m} at {:#x}", ins.offset));
        }
        // Accumulators and writes to part of a VGPR also consume the previous destination.
        if matches!(
            m,
            "s_addk_i32"
                | "s_mulk_i32"
                | "v_fmac_f32"
                | "v_mac_f32"
                | "v_fmac_legacy_f32"
                | "v_mac_legacy_f32"
                | "v_cvt_f16_f32"
                | "v_fma_mixlo_f16"
                | "v_fma_mixhi_f16"
        ) {
            // A mesh half conversion may write a VGPR that has no launch value.
            // The IR reads zero for those bits; a later full write replaces them.
            let mesh_fresh_half = m == "v_cvt_f16_f32"
                && self.em.ex.stage == crate::Stage::Mesh
                && !initialized.contains_key(&self.reg(&ins.dst[0])?);
            let pixel_half = m == "v_cvt_f16_f32"
                && self.em.ex.stage == crate::Stage::Pixel
                && ins.aux.sdwa.is_none_or(|sd| {
                    (sd >> 8) & 7 != 5
                        || (sd >> 11) & 3 != 2
                        || self.reg(&ins.dst[0]).ok().and_then(|r| initialized.get(&r)) == Some(&Defined::LowHalf)
                });
            if !(mesh_fresh_half || pixel_half) {
                self.check_raster_operand(&ins.dst[0], initialized)?;
            }
        }
        // VOP3 encodes three source fields even for promoted unary and binary ops.
        let count = if compare
            || vector_pair(ins)
            || matches!(m, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32")
            || matches!(
                m,
                "v_pack_b32_f16" | "v_mul_lo_u32" | "v_mul_hi_u32" | "v_mul_hi_i32" | "v_ldexp_f32" | "v_bcnt_u32_b32"
            ) {
            2
        } else if ins.enc == Enc::Vop3 {
            crate::hlsl::rewrite::vop3_sources(ins.op)
        } else {
            ins.src.len()
        };
        let sources = ins.src.get(..count).ok_or("direct: missing raster ALU operand")?;
        let vcc_predicate = initialized.contains_key(&Reg::VccLo)
            && (self.em.ex.stage != Stage::Pixel || initialized.get(&Reg::VccLo) == Some(&Defined::Word));
        if compare {
            self.raster_compare_operands(ins, initialized)?;
        }
        for (i, src) in sources.iter().enumerate().filter(|_| !compare) {
            let carry = matches!(m, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32");
            if (m == "v_cndmask_b32" || carry) && *src == Opnd::VccLo && vcc_predicate {
                continue;
            }
            if let Opnd::Vgpr(r) = src
                && initialized.get(&Reg::V(*r)) == Some(&Defined::LowHalf)
            {
                let low = match m {
                    "v_mov_b32" => ins.aux.sdwa.is_none(),
                    "v_cvt_f32_f16" => {
                        i == 0
                            && ins.aux.sdwa.map_or_else(
                                || ins.enc != Enc::Vop3 || ins.raw[0] & 0x0800 == 0,
                                |sd| (sd >> 16) & 7 == 4,
                            )
                    }
                    "v_pack_b32_f16" => ins.raw[0] & (1 << (11 + i)) == 0,
                    "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                        crate::hlsl::direct::mix::half_source_high(ins, i) == Some(false)
                    }
                    _ => false,
                };
                if low {
                    continue;
                }
            }
            self.check_raster_operand(src, initialized)?;
        }
        if ins.mnemonic == "v_cndmask_b32"
            && (!vcc_predicate || ins.enc == Enc::Vop3 && ins.src.get(2) != Some(&Opnd::VccLo))
        {
            return Err(format!("direct: undefined raster predicate at {:#x}", ins.offset));
        }
        if vector_pair(ins) {
            let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else {
                return Err("direct: pixel pair shift needs a vector destination".into());
            };
            dst.checked_add(1).ok_or("direct: pixel pair shift destination overflows v255")?;
            match ins.src[1] {
                Opnd::Vgpr(n @ 0..=254) => self.check_raster_operand(&Opnd::Vgpr(n + 1), initialized)?,
                Opnd::Sgpr(n @ 0..=104) => self.check_raster_operand(&Opnd::Sgpr(n + 1), initialized)?,
                Opnd::ConstInt(_) | Opnd::Literal(_) => {}
                Opnd::Vgpr(_)
                | Opnd::Sgpr(_)
                | Opnd::ConstF32(_)
                | Opnd::VccLo
                | Opnd::VccHi
                | Opnd::ExecLo
                | Opnd::ExecHi
                | Opnd::M0
                | Opnd::Scc
                | Opnd::Null
                | Opnd::Raw(_)
                | Opnd::Temp(_) => {
                    return Err("direct: pixel pair shift needs both source words".into());
                }
            }
        }
        let numeric_vcc = matches!(ins.dst.as_slice(), [Opnd::VccLo | Opnd::VccHi])
            && scalar_word_alu(ins)
            && self.em.ex.stage == Stage::Pixel;
        if !(matches!(ins.dst.as_slice(), [Opnd::Vgpr(_) | Opnd::Sgpr(_)]) || compare || numeric_vcc) {
            return Err(format!("direct: unsupported raster register write for {m} at {:#x}", ins.offset));
        }
        self.instruction(self.current, block)?;
        self.reg(&ins.dst[0])
    }
}
