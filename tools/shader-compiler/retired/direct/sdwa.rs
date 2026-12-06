//! SDWA: an instruction on selected bytes or words of its sources, its result
//! placed in a selected byte or word of the destination (`emit_sdwa`). The
//! selected sources become temporaries, the instruction is lowered as usual,
//! and its result is packed into the destination.
use super::Lowering;
use super::ir::Reg;
use crate::rdna2::{Enc, Insn, Opnd};
use tuxbox_dxil::module::BinOp;

/// f32 operations whose SDWA form takes float source and output modifiers.
fn float_alu(m: &str) -> bool {
    matches!(
        m,
        "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_min_f32"
            | "v_max_f32"
            | "v_fract_f32"
            | "v_trunc_f32"
            | "v_ceil_f32"
            | "v_rndne_f32"
            | "v_floor_f32"
            | "v_cvt_f32_f16"
    ) || half_alu(m)
}

/// The half-float arithmetic `half.rs` lowers whose SDWA form `emit_sdwa` takes.
fn half_alu(m: &str) -> bool {
    // The fused forms are translated before SDWA selection and would ignore it.
    super::half::ported(m)
        && !m.starts_with("v_pk_")
        && !matches!(m, "v_fma_f16" | "v_fmac_f16" | "v_fmaak_f16" | "v_fmamk_f16")
        // Their SDWA destination differs (`half_round_or_conversion`).
        && !crate::hlsl::half_round_or_conversion(m)
}

/// Integer-to-float conversions: output modifiers, integer source rules.
fn int_to_float(m: &str) -> bool {
    matches!(
        m,
        "v_cvt_f32_i32"
            | "v_cvt_f32_u32"
            | "v_cvt_off_f32_i4"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
    )
}

impl Lowering<'_, '_> {
    /// A fresh temporary register for this lowering.
    pub(super) fn temporary(&mut self) -> Opnd {
        self.temps += 1;
        Opnd::Temp(u16::MAX - self.temps)
    }

    /// An SDWA instruction with control word `sd`.
    pub(super) fn sdwa(&mut self, ins: &Insn, block: usize, sd: u32) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let is_cmp = ins.enc == Enc::Vopc;
        let half_compare = is_cmp && m.ends_with("_f16") && !m.contains("_class_");
        if (m.contains("_f16") && !matches!(m, "v_cvt_f32_f16" | "v_cvt_f16_f32") && !half_alu(m) && !half_compare)
            || m.contains("_co_")
            || crate::hlsl::clamped_product24(ins)
            || m.starts_with("v_readfirstlane")
        {
            return Err(format!("direct: SDWA {m} not ported"));
        }
        let d = ins.dst.first().copied().ok_or("direct: SDWA without a destination")?;
        let dst_sel = if is_cmp { 6 } else { (sd >> 8) & 7 };
        if dst_sel == 7 {
            return Err("direct: SDWA destination select 7 is reserved".into());
        }
        let mut c = ins.clone();
        c.aux.sdwa = None;
        // `v_cvt_f16_f32` takes float source and output modifiers too.
        let float_sources = float_alu(m) || m == "v_cvt_f16_f32";
        let applies_output = float_sources || int_to_float(m);
        if !is_cmp && sd & 0xe000 != 0 && !applies_output {
            return Err("direct: SDWA clamp or output modifier on this operation".into());
        }
        if applies_output {
            c.enc = Enc::Vop3;
            c.aux.imm = i64::from((sd >> 13) & 1);
            c.aux.imm2 = i64::from((sd >> 14) & 3);
        }
        if sd & 0x3030_0000 != 0 {
            if !(float_sources || (is_cmp && (m.ends_with("_f32") || m.ends_with("_f16"))))
                || (m.contains("_class_") && sd & 0x3000_0000 != 0)
            {
                return Err("direct: SDWA neg/abs for this operand type".into());
            }
            for (i, shift) in [(0, 16), (1, 24)] {
                c.aux.mask |= u8::try_from((sd >> (shift + 5)) & 1).expect("a bit") << i;
                c.aux.mask |= u8::try_from((sd >> (shift + 4)) & 1).expect("a bit") << (i + 3);
            }
        }
        for (i, shift) in [(0usize, 16u32), (1usize, 24u32)] {
            if i >= c.src.len() {
                continue;
            }
            let sel = (sd >> shift) & 7;
            let sext = (sd >> (shift + 3)) & 1 != 0;
            if sel == 6 {
                continue;
            }
            let mut x = self.read(block, &c.src[i])?;
            if (m == "v_cvt_f32_f16" || half_alu(m) || half_compare) && matches!(c.src[i], Opnd::ConstF32(_)) {
                // The inline constant ROM supplies binary16 before byte/word selection.
                x = self.f16_bits(block, x, false);
            }
            let (bits, lsb) = match sel {
                0..=3 => (8u32, sel * 8),
                4 | 5 => (16, (sel - 4) * 16),
                _ => return Err(format!("direct: SDWA select {sel} is reserved")),
            };
            let e = if sext {
                let up = self.dx.i32(32 - bits - lsb);
                let down = self.dx.i32(32 - bits);
                let x = self.bin(block, BinOp::Shl, x, up);
                self.bin(block, BinOp::AShr, x, down)
            } else {
                let (shift, mask) = (self.dx.i32(lsb), self.dx.i32((1u32 << bits) - 1));
                let x = self.bin(block, BinOp::LShr, x, shift);
                self.bin(block, BinOp::And, x, mask)
            };
            let t = self.temporary();
            self.write_scalar(block, &t, e)?;
            c.src[i] = t;
        }
        if dst_sel == 6 && m != "v_cvt_f16_f32" {
            return self.vector(&c, block);
        }
        // A partial destination: the result in a temporary, then placed.
        let t = self.temporary();
        let zero = self.dx.i32(0);
        self.write_scalar(block, &t, zero)?;
        c.dst = vec![t];
        let block = self.vector(&c, block)?;
        let Opnd::Temp(n) = t else { unreachable!("a temporary") };
        let result = self.body.read(Reg::Temp(n), block);
        if dst_sel == 6 {
            // SDWA DWORD writes the entire zero-extended 16-bit result.
            self.write_vector(block, &d, result)?;
            return Ok(block);
        }
        let (bits, lsb) = if dst_sel <= 3 { (8u32, dst_sel * 8) } else { (16, (dst_sel - 4) * 16) };
        let mask = (1u32 << bits) - 1;
        let m_v = self.dx.i32(mask);
        let val = self.bin(block, BinOp::And, result, m_v);
        let e = match (sd >> 11) & 3 {
            0 => {
                let s = self.dx.i32(lsb);
                self.bin(block, BinOp::Shl, val, s)
            }
            1 => {
                let (up, down) = (self.dx.i32(32 - bits), self.dx.i32(32 - bits - lsb));
                let x = self.bin(block, BinOp::Shl, val, up);
                self.bin(block, BinOp::AShr, x, down)
            }
            2 => {
                let old = self.read(block, &d)?;
                let keep = self.dx.i32(!(mask << lsb));
                let kept = self.bin(block, BinOp::And, old, keep);
                let s = self.dx.i32(lsb);
                let placed = self.bin(block, BinOp::Shl, val, s);
                self.bin(block, BinOp::Or, kept, placed)
            }
            _ => return Err("direct: SDWA DST_UNUSED 3 is reserved".into()),
        };
        self.write_vector(block, &d, e)?;
        Ok(block)
    }
}
