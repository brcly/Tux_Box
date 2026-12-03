//! Binary16 conversions as the HLSL's helpers compute them on bits
//! (`tb_mode_half`, `tb_half_output`, `tb_f16_cvt`).
use super::Lowering;
use crate::rdna2::{Enc, Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Predicate, Value};

/// The f16 arithmetic `half_arithmetic` lowers, by mnemonic.
pub(super) fn ported(m: &str) -> bool {
    matches!(
        m,
        "v_add_f16"
            | "v_sub_f16"
            | "v_subrev_f16"
            | "v_mul_f16"
            | "v_max_f16"
            | "v_min_f16"
            | "v_rcp_f16"
            | "v_sqrt_f16"
            | "v_rsq_f16"
            | "v_exp_f16"
            | "v_log_f16"
            | "v_pk_add_f16"
            | "v_pk_mul_f16"
            | "v_pk_min_f16"
            | "v_pk_max_f16"
            | "v_pk_fma_f16"
            | "v_pk_fmac_f16"
            | "v_fma_f16"
            | "v_fmac_f16"
            | "v_fmaak_f16"
            | "v_fmamk_f16"
    ) || matches!(m, "v_sin_f16" | "v_cos_f16")
        || crate::hlsl::half_unary_op(m).is_some()
        || crate::hlsl::integer_to_half(m)
}

impl Lowering<'_, '_> {
    /// `f16tof32` of the low 16 bits of `bits`.
    pub(super) fn half_to_f32(&mut self, block: usize, bits: Value) -> Value {
        let mask = self.dx.i32(0xffff);
        let low = self.bin(block, BinOp::And, bits, mask);
        let (f32, i32) = (self.dx.t.f32, self.dx.t.i32);
        let f = self.dx.op("dx.op.legacyF16ToF32", f32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 131, &[low]);
        self.body.push(block, call, Some(f32))
    }

    /// Half-float arithmetic as the HLSL writes it: sources widened to f32
    /// (`h16`; an inline float is its binary16 value), computed in f32, and
    /// rounded to binary16 in the low half (`tb_f16_rne`); packed forms do so
    /// for each half (`emit_packed_f16`).
    pub(super) fn half_arithmetic(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let d = ins.dst.first().copied().ok_or("direct: vector instruction without a destination")?;
        if m.starts_with("v_pk_") {
            return self.packed_half(ins, block, d);
        }
        if matches!(m, "v_fma_f16" | "v_fmac_f16" | "v_fmaak_f16" | "v_fmamk_f16") {
            return self.fused_half(ins, block, d);
        }
        if matches!(m, "v_sin_f16" | "v_cos_f16") {
            if ins.enc == Enc::Vop3 && (ins.aux.mask != 0 || ins.aux.imm != 0 || ins.aux.imm2 != 0) {
                return Err("direct: half trigonometric modifiers not ported".into());
            }
            let bits = if let Opnd::ConstF32(v) = ins.src[0] {
                let b = self.dx.i32(v.to_bits());
                self.f16_bits(block, b, false)
            } else {
                self.read(block, &ins.src[0])?
            };
            let bits = self.flush16(block, bits, 6);
            let low = self.trig_half(block, bits, m == "v_cos_f16");
            let low = self.flush16(block, low, 7);
            let old = self.read(block, &d)?;
            let upper = self.dx.i32(0xffff_0000);
            let kept = self.bin(block, BinOp::And, old, upper);
            let value = self.bin(block, BinOp::Or, kept, low);
            self.write_vector(block, &d, value)?;
            return Ok(block);
        }
        if crate::hlsl::half_unary_op(m).is_some() || crate::hlsl::integer_to_half(m) {
            if ins.enc == Enc::Vop3 && ins.raw.first().is_some_and(|w| w >> 26 == 0x35 && w & 0x7800 != 0) {
                return Err("direct: 16-bit operand select not ported".into());
            }
            return self.half_unary(ins, block, d);
        }
        if ins.enc == Enc::Vop3 && ins.raw.first().is_some_and(|w| w >> 26 == 0x35 && w & 0x7800 != 0) {
            return Err("direct: 16-bit operand select not ported".into());
        }
        let unary = matches!(m, "v_rcp_f16" | "v_sqrt_f16" | "v_rsq_f16" | "v_log_f16" | "v_exp_f16");
        let a = if unary {
            // Apply the half input-denormal mode before widening to a normal f32.
            let raw = self.half_source_bits(block, ins, 0)?;
            let input = self.flush16(block, raw, 6);
            self.half_to_f32(block, input)
        } else {
            self.half_operand(block, ins, 0)?
        };
        let e = match m {
            "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16" | "v_min_f16" => {
                let b = self.half_operand(block, ins, 1)?;
                match m {
                    "v_add_f16" => self.fast(block, BinOp::Add, a, b),
                    "v_sub_f16" => self.fast(block, BinOp::Sub, a, b),
                    "v_subrev_f16" => self.fast(block, BinOp::Sub, b, a),
                    "v_mul_f16" => self.fast(block, BinOp::Mul, a, b),
                    "v_max_f16" => self.binary(block, 35, a, b),
                    _ => self.binary(block, 36, a, b),
                }
            }
            "v_rcp_f16" => {
                let one = self.fconst(0x3f80_0000);
                self.fast(block, BinOp::SDiv, one, a)
            }
            "v_sqrt_f16" => self.unary(block, 24, a),
            "v_rsq_f16" => self.unary(block, 25, a),
            "v_log_f16" => self.log_f32(block, a),
            _ => self.exp_f32(block, a, true),
        };
        let bits = self.fres(block, ins, e);
        let mut value = self.f16_bits(block, bits, false);
        if unary {
            value = self.flush16(block, value, 7);
            // A NaN source comes back as it is (quieted under MODE.IEEE), measured.
            let source = self.half_source_bits(block, ins, 0)?;
            value = self.card_nan16(block, value, &[source], false);
        }
        // The compact forms keep the destination's high half (measured).
        if unary && ins.enc == Enc::Vop1 && matches!(d, Opnd::Vgpr(_)) {
            let old = self.read(block, &d)?;
            let upper = self.dx.i32(0xffff_0000);
            let kept = self.bin(block, BinOp::And, old, upper);
            value = self.bin(block, BinOp::Or, kept, value);
        }
        self.write_vector(block, &d, value)?;
        Ok(block)
    }

    /// `emit_half_unary`: floor, ceil, trunc, rndne and fract of a half
    /// (`tb_unary_f16`), or a 16-bit integer to half; the result replaces the
    /// destination's low half.
    fn half_unary(&mut self, ins: &Insn, block: usize, d: Opnd) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let mode = self.mode(block, 0xc0);
        let has_mode = self.em.regs.contains("tb_fp_mode");
        let mut bits = if let Some(op) = crate::hlsl::half_unary_op(m) {
            if let Opnd::ConstF32(value) = ins.src[0] {
                let mut value = crate::hlsl::inline_half_value(value);
                if ins.enc == Enc::Vop3 {
                    if ins.aux.mask & 1 != 0 {
                        value = value.abs();
                    }
                    if ins.aux.mask & 8 != 0 {
                        value = -value;
                    }
                }
                let x = self.fconst(value.to_bits());
                self.finite_unary_half(block, x, mode, op)
            } else {
                let mut bits = self.read(block, &ins.src[0])?;
                if ins.enc == Enc::Vop3 {
                    if ins.aux.mask & 1 != 0 {
                        let k = self.dx.i32(0x7fff);
                        bits = self.bin(block, BinOp::And, bits, k);
                    }
                    if ins.aux.mask & 8 != 0 {
                        let k = self.dx.i32(0x8000);
                        bits = self.bin(block, BinOp::Xor, bits, k);
                    }
                }
                self.unary_half(block, bits, mode, op)
            }
        } else {
            let raw = if let Opnd::ConstF32(v) = ins.src[0] {
                let b = self.dx.i32(v.to_bits());
                self.f16_bits(block, b, false)
            } else {
                self.read(block, &ins.src[0])?
            };
            let integer = if m == "v_cvt_f16_i16" {
                let sixteen = self.dx.i32(16);
                let up = self.bin(block, BinOp::Shl, raw, sixteen);
                let x = self.bin(block, BinOp::AShr, up, sixteen);
                self.cast_to_float(block, x, true)
            } else {
                let mask = self.dx.i32(0xffff);
                let x = self.bin(block, BinOp::And, raw, mask);
                self.cast_to_float(block, x, false)
            };
            let fbits = self.as_bits(block, integer);
            if has_mode { self.mode_half(block, fbits, mode) } else { self.f16_bits(block, fbits, false) }
        };
        if ins.enc == Enc::Vop3 && (ins.aux.imm2 != 0 || ins.aux.imm != 0) {
            let scale = [1.0f32, 2.0, 4.0, 0.5][usize::try_from(ins.aux.imm2).map_err(|_| "direct: OMOD")?];
            bits = self.half_output(block, bits, mode, scale, ins.aux.imm != 0);
        }
        let old = self.read(block, &d)?;
        let upper = self.dx.i32(0xffff_0000);
        let kept = self.bin(block, BinOp::And, old, upper);
        let value = self.bin(block, BinOp::Or, kept, bits);
        self.write_vector(block, &d, value)?;
        Ok(block)
    }

    /// `tb_trig_f16`: sine or cosine of a half in turns, reduced to the first
    /// quarter turn before it becomes radians.
    fn trig_half(&mut self, block: usize, bits: Value, cosine: bool) -> Value {
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (k7fff, k7c00, zero) = (k(self, 0x7fff), k(self, 0x7c00), k(self, 0));
        let magnitude = self.bin(block, BinOp::And, bits, k7fff);
        let x = self.half_to_f32(block, magnitude);
        // Reduce turns before evaluating in f32. Host sine intrinsics differ
        // enough near a half rounding boundary to select the other half.
        let wave = self.trig_f32(block, x, !cosine);
        let wave = self.as_bits(block, wave);
        let mut result = self.f16_bits(block, wave, false);
        // Exhaustive gfx1036 and reference-model sweeps found these magnitudes
        // one half ULP above correctly rounded sin/cos. Both input signs share
        // the correction (see rdna2_float.SINE_F16_MISSES).
        let midpoints: &[u32] =
            if cosine { &[0x33ee, 0x3409] } else { &[0x10d4, 0x1220, 0x12fb, 0x16c3, 0x1880, 0x1986, 0x37f7] };
        let mut bump = self.dx.int(self.dx.t.i1, 0);
        for &input in midpoints {
            let input = self.dx.i32(input);
            let matches = self.compare(block, Predicate::Eq, magnitude, input);
            bump = self.either(block, bump, matches);
        }
        let bump = self.zext(block, bump);
        result = self.bin(block, BinOp::Add, result, bump);
        let k8000 = k(self, 0x8000);
        let sign = self.bin(block, BinOp::And, bits, k8000);
        let finite = if cosine {
            result
        } else {
            let flipped = self.bin(block, BinOp::Xor, result, sign);
            let nonzero = self.bin(block, BinOp::And, result, k7fff);
            let exactly_zero = self.compare(block, Predicate::Eq, nonzero, zero);
            self.select(block, exactly_zero, zero, flipped)
        };
        // Zero, infinity and NaN.
        let one = k(self, 0x3c00);
        let at_zero = if cosine { one } else { sign };
        let is_zero = self.compare(block, Predicate::Eq, magnitude, zero);
        let v = self.select(block, is_zero, at_zero, finite);
        let fe00 = k(self, 0xfe00);
        let is_inf = self.compare(block, Predicate::Eq, magnitude, k7c00);
        let v = self.select(block, is_inf, fe00, v);
        // A NaN comes back as it is, quieted only under MODE.IEEE (measured).
        let mode = self.mode(block, 0xc0);
        let (ffff, k200) = (k(self, 0xffff), k(self, 0x200));
        let ieee_bit = k(self, 0x200);
        let ieee = self.bin(block, BinOp::And, mode, ieee_bit);
        let ieee = self.compare(block, Predicate::Ne, ieee, zero);
        let k200 = self.select(block, ieee, k200, zero);
        let low = self.bin(block, BinOp::And, bits, ffff);
        let quiet = self.bin(block, BinOp::Or, low, k200);
        let is_nan = self.compare(block, Predicate::Ugt, magnitude, k7c00);
        self.select(block, is_nan, quiet, v)
    }

    /// `tb_unary_f16`: NaNs keep their payload (quieted under IEEE mode), an
    /// infinity passes (fract gives NaN), a denormal flushes without the
    /// FP16 denormal mode.
    fn unary_half(&mut self, block: usize, bits: Value, mode: Value, op: u8) -> Value {
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let mask = k(self, 0xffff);
        let bits = self.bin(block, BinOp::And, bits, mask);
        let k7fff = k(self, 0x7fff);
        let magnitude = self.bin(block, BinOp::And, bits, k7fff);
        let (inf, zero) = (k(self, 0x7c00), k(self, 0));
        let k400 = k(self, 0x400);
        let tiny = self.compare(block, Predicate::Ult, magnitude, k400);
        let k40 = k(self, 0x40);
        let keep = self.bin(block, BinOp::And, mode, k40);
        let flush = self.compare(block, Predicate::Eq, keep, zero);
        let flushed = self.both(block, tiny, flush);
        let k8000 = k(self, 0x8000);
        let sign = self.bin(block, BinOp::And, bits, k8000);
        let finite_bits = self.select(block, flushed, sign, bits);
        let x = self.half_to_f32(block, finite_bits);
        let finite = self.finite_unary_half(block, x, mode, op);
        let k200 = k(self, 0x200);
        let quiet = self.bin(block, BinOp::And, mode, k200);
        let nan_bits = self.bin(block, BinOp::Or, bits, quiet);
        let infinite_bits = if op == 4 { k(self, 0xfe00) } else { bits };
        let is_inf = self.compare(block, Predicate::Eq, magnitude, inf);
        let v = self.select(block, is_inf, infinite_bits, finite);
        let is_nan = self.compare(block, Predicate::Ugt, magnitude, inf);
        self.select(block, is_nan, nan_bits, v)
    }

    /// `tb_finite_unary_f16`.
    fn finite_unary_half(&mut self, block: usize, x: Value, mode: Value, op: u8) -> Value {
        if op < 4 {
            let opcode = [27, 28, 29, 26][usize::from(op)];
            let r = self.unary(block, opcode, x);
            let bits = self.as_bits(block, r);
            return self.f16_bits(block, bits, false);
        }
        // fract: x - floor(x), exact, bounded below 1 in half.
        let floor = self.unary(block, 27, x);
        let f32 = self.dx.t.f32;
        let fraction = self.body.push(block, tuxbox_dxil::module::Instruction::Binary(BinOp::Sub, x, floor), Some(f32));
        self.body.precise(fraction);
        let bits = self.as_bits(block, fraction);
        let half = self.mode_half(block, bits, mode);
        let (one, below) = (self.dx.i32(0x3c00), self.dx.i32(0x3bff));
        let is_one = self.compare(block, Predicate::Eq, half, one);
        self.select(block, is_one, below, half)
    }

    /// The fused half forms, rounded once (`tb_fma_half`): `v_fma_f16` with
    /// its operand selects and result half (`emit_fma_f16`), the accumulating
    /// and literal forms on low halves.
    fn fused_half(&mut self, ins: &Insn, block: usize, d: Opnd) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let value = match m {
            "v_fma_f16" => {
                let sel = (ins.raw[0] >> 11) & 15;
                let mut sources = Vec::new();
                for i in 0..3 {
                    if sel & (1 << i) == 0 {
                        sources.push(self.half_operand(block, ins, i)?);
                        continue;
                    }
                    // An inline constant's upper half is zero.
                    let mut x = if matches!(ins.src[i], Opnd::ConstF32(_)) {
                        self.fconst(0)
                    } else {
                        let bits = self.read(block, &ins.src[i])?;
                        let sixteen = self.dx.i32(16);
                        let high = self.bin(block, BinOp::LShr, bits, sixteen);
                        self.half_to_f32(block, high)
                    };
                    if ins.aux.mask & (1 << i) != 0 {
                        x = self.unary(block, 6, x);
                    }
                    if ins.aux.mask & (8 << i) != 0 {
                        x = self.negate(block, x);
                    }
                    sources.push(x);
                }
                let e = self.fma_half(block, sources[0], sources[1], sources[2]);
                let bits = self.fres(block, ins, e);
                let result = self.f16_bits(block, bits, false);
                let old = self.read(block, &d)?;
                if sel & 8 == 0 {
                    let upper = self.dx.i32(0xffff_0000);
                    let kept = self.bin(block, BinOp::And, old, upper);
                    self.bin(block, BinOp::Or, kept, result)
                } else {
                    let (low, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
                    let kept = self.bin(block, BinOp::And, old, low);
                    let placed = self.bin(block, BinOp::Shl, result, sixteen);
                    self.bin(block, BinOp::Or, kept, placed)
                }
            }
            _ => {
                let (a, b) = (self.half_operand(block, ins, 0)?, self.half_operand(block, ins, 1)?);
                let e = match m {
                    "v_fmac_f16" => {
                        let acc = self.read(block, &d)?;
                        let acc = self.half_to_f32(block, acc);
                        self.fma_half(block, a, b, acc)
                    }
                    _ => {
                        let literal = ins.raw.last().copied().unwrap_or(0) & 0xffff;
                        let bits = self.dx.i32(literal);
                        let k = self.half_to_f32(block, bits);
                        if m == "v_fmaak_f16" { self.fma_half(block, a, b, k) } else { self.fma_half(block, a, k, b) }
                    }
                };
                let bits = self.fres(block, ins, e);
                self.f16_bits(block, bits, false)
            }
        };
        self.write_vector(block, &d, value)?;
        Ok(block)
    }

    /// Low binary16 operand with VOP3 abs and neg applied to its sign bit.
    fn half_source_bits(&mut self, block: usize, ins: &Insn, i: usize) -> Result<Value, String> {
        let o = ins.src.get(i).ok_or("direct: missing half source")?;
        let raw = if let Opnd::ConstF32(value) = o {
            let bits = self.dx.i32(crate::hlsl::inline_half_value(*value).to_bits());
            self.f16_bits(block, bits, false)
        } else {
            self.read(block, o)?
        };
        let absolute = ins.enc == Enc::Vop3 && ins.aux.mask & (1 << i) != 0;
        let mask = self.dx.i32(if absolute { 0x7fff } else { 0xffff });
        let bits = self.bin(block, BinOp::And, raw, mask);
        if ins.enc == Enc::Vop3 && ins.aux.mask & (8 << i) != 0 {
            let sign = self.dx.i32(0x8000);
            Ok(self.bin(block, BinOp::Xor, bits, sign))
        } else {
            Ok(bits)
        }
    }

    /// Source `i` widened as `h16` does, with VOP3 abs and neg.
    fn half_operand(&mut self, block: usize, ins: &Insn, i: usize) -> Result<Value, String> {
        let o = ins.src.get(i).ok_or("direct: missing half source")?;
        let mut x = if let Opnd::ConstF32(v) = *o {
            self.fconst(crate::hlsl::inline_half_value(v).to_bits())
        } else {
            let bits = self.read(block, o)?;
            self.half_to_f32(block, bits)
        };
        if ins.enc == Enc::Vop3 {
            if (ins.aux.mask >> i) & 1 != 0 {
                x = self.unary(block, 6, x);
            }
            if (ins.aux.mask >> (3 + i)) & 1 != 0 {
                x = self.negate(block, x);
            }
        }
        Ok(x)
    }

    /// `tb_fma_half`: `a * b + addend` in f32 with the sum's last bit moved
    /// toward the residual the rounding lost, so the later rounding to half
    /// lands on the side a fused operation would. Exact (`precise`) arithmetic.
    pub(super) fn fma_half(&mut self, block: usize, a: Value, b: Value, addend: Value) -> Value {
        let f32 = self.dx.t.f32;
        let exact = |l: &mut Self, op: BinOp, x: Value, y: Value| {
            let value = l.body.push(block, tuxbox_dxil::module::Instruction::Binary(op, x, y), Some(f32));
            l.body.precise(value);
            value
        };
        let p = exact(self, BinOp::Mul, a, b);
        let sum = exact(self, BinOp::Add, p, addend);
        let bits = self.as_bits(block, sum);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (magnitude, infinity, one, zero) = (k(self, 0x7fff_ffff), k(self, 0x7f80_0000), k(self, 1), k(self, 0));
        let m = self.bin(block, BinOp::And, bits, magnitude);
        let finite = self.compare(block, Predicate::Ult, m, infinity);
        let low = self.bin(block, BinOp::And, bits, one);
        let even = self.compare(block, Predicate::Eq, low, zero);
        let adjust = self.both(block, finite, even);
        let (pa, aa) = (self.unary(block, 6, p), self.unary(block, 6, addend));
        let larger = self.compare(block, Predicate::FOge, pa, aa);
        let back = exact(self, BinOp::Sub, sum, p);
        let from_p = exact(self, BinOp::Sub, addend, back);
        let back = exact(self, BinOp::Sub, sum, addend);
        let from_addend = exact(self, BinOp::Sub, p, back);
        let residual = self.select_float(block, larger, from_p, from_addend);
        self.body.precise(residual);
        // The tests of the residual are outside the precise variables.
        let fzero = self.fconst(0);
        let lost = self.fcompare(block, Predicate::FUne, residual, fzero);
        let up = self.fcompare(block, Predicate::FOgt, residual, fzero);
        let positive = self.fcompare(block, Predicate::FOgt, sum, fzero);
        let same = self.compare(block, Predicate::Eq, up, positive);
        let all = k(self, u32::MAX);
        let step = self.select(block, same, one, all);
        let stepped = self.bin(block, BinOp::Add, bits, step);
        let apply = self.both(block, adjust, lost);
        let result = self.select(block, apply, stepped, bits);
        self.as_float(block, result)
    }

    /// The packed f16 add, multiply, min, max and fused multiply-adds, each
    /// half alone. `v_pk_fmac_f16` (VOP2) adds into its destination and has
    /// no source selection or negation; the VOP3P forms do.
    fn packed_half(&mut self, ins: &Insn, block: usize, d: Opnd) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let accumulate = m == "v_pk_fmac_f16";
        let (w0, w1) = if accumulate { (0, 0) } else { (ins.raw[0], ins.raw.get(1).copied().unwrap_or(0)) };
        let sel = if accumulate { [0, 7] } else { [(w0 >> 11) & 7, ((w1 >> 27) & 3) | (((w0 >> 14) & 1) << 2)] };
        let neg = [(w1 >> 29) & 7, (w0 >> 8) & 7];
        let count = if m == "v_pk_fma_f16" { 3 } else { 2 };
        let zero = self.dx.i32(0);
        let mut sources = [zero; 3];
        let operands = ins.src.get(..count).ok_or("direct: missing packed source")?;
        for (word, o) in sources.iter_mut().zip(operands) {
            *word = if let Opnd::ConstF32(v) = *o {
                let bits = self.dx.i32(v.to_bits());
                self.f16_bits(block, bits, false)
            } else {
                self.read(block, o)?
            };
        }
        // The addend of the accumulating form is the destination, third.
        if accumulate {
            sources[2] = self.read(block, &d)?;
        }
        let fused = matches!(m, "v_pk_fma_f16" | "v_pk_fmac_f16");
        let mut halves = [zero; 2];
        for h in 0..2 {
            let mut halves_in = [zero; 3];
            let arity = if fused { 3 } else { 2 };
            for (i, &x) in sources[..arity].iter().enumerate() {
                let mut x = if (sel[h] >> i) & 1 != 0 {
                    let sixteen = self.dx.i32(16);
                    self.bin(block, BinOp::LShr, x, sixteen)
                } else {
                    x
                };
                // Negation on the half's sign bit, a NaN's included.
                let low = self.dx.i32(0xffff);
                x = self.bin(block, BinOp::And, x, low);
                if (neg[h] >> i) & 1 != 0 {
                    let k = self.dx.i32(0x8000);
                    x = self.bin(block, BinOp::Xor, x, k);
                }
                halves_in[i] = self.flush16(block, x, 6);
            }
            if fused {
                let mode = self.mode(block, 0xc0);
                let inputs = halves_in.map(|x| self.widen_half_word(block, x));
                halves[h] = self.fused_half_result(block, inputs, mode, false, w0 & 0x8000 != 0);
                continue;
            }
            let v = [halves_in[0], halves_in[1]].map(|x| self.half_to_f32(block, x));
            let mut e = match m {
                "v_pk_add_f16" => self.fast(block, BinOp::Add, v[0], v[1]),
                "v_pk_mul_f16" => self.fast(block, BinOp::Mul, v[0], v[1]),
                "v_pk_min_f16" => self.binary(block, 36, v[0], v[1]),
                _ => self.binary(block, 35, v[0], v[1]),
            };
            if w0 & (1 << 15) != 0 {
                e = self.unary(block, super::float::op::SATURATE, e);
            }
            let bits = self.as_bits(block, e);
            let mut half = self.f16_bits(block, bits, false);
            half = self.flush16(block, half, 7);
            // The card's NaN for the arithmetic forms; min and max have their own.
            if !matches!(m, "v_pk_min_f16" | "v_pk_max_f16") {
                half = self.card_nan16(block, half, &halves_in[..2], false);
            }
            halves[h] = half;
        }
        let sixteen = self.dx.i32(16);
        let high = self.bin(block, BinOp::Shl, halves[1], sixteen);
        let value = self.bin(block, BinOp::Or, halves[0], high);
        self.write_vector(block, &d, value)?;
        Ok(block)
    }
    /// `tb_mode_half`: f32 bits to binary16 under MODE: input denormals
    /// flushed unless kept, FP16_OVFL saturation, directed rounding, output
    /// denormals flushed unless kept.
    pub(super) fn mode_half(&mut self, block: usize, bits: Value, mode: Value) -> Value {
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (c7fff_ffff, c16, c8000, zero) = (k(self, 0x7fff_ffff), k(self, 16), k(self, 0x8000), k(self, 0));
        let magnitude = self.bin(block, BinOp::And, bits, c7fff_ffff);
        let top = self.bin(block, BinOp::LShr, bits, c16);
        let sign = self.bin(block, BinOp::And, top, c8000);
        let (two, three) = (k(self, 2), k(self, 3));
        let rounding = self.bin(block, BinOp::LShr, mode, two);
        let rounding = self.bin(block, BinOp::And, rounding, three);
        let directed = self.compare(block, Predicate::Ne, rounding, zero);
        let nearest = self.f16_bits(block, bits, false);
        let toward = self.f16_bits(block, bits, true);
        let mut h = self.select(block, directed, toward, nearest);
        let negative = self.compare(block, Predicate::Slt, bits, zero);
        let one = k(self, 1);
        let away_code = self.select(block, negative, two, one);
        let away = self.compare(block, Predicate::Eq, rounding, away_code);
        let inf = k(self, 0x7f80_0000);
        let finite = self.compare(block, Predicate::Ult, magnitude, inf);
        let c7fff = k(self, 0x7fff);
        let hm = self.bin(block, BinOp::And, h, c7fff);
        let back = self.half_to_float_bits(block, hm);
        let short = self.compare(block, Predicate::Ult, back, magnitude);
        let bump = self.both(block, away, finite);
        let bump = self.both(block, bump, short);
        let step = self.zext(block, bump);
        h = self.bin(block, BinOp::Add, h, step);
        let hm = self.bin(block, BinOp::And, h, c7fff);
        let c400 = k(self, 0x400);
        let tiny = self.compare(block, Predicate::Ult, hm, c400);
        let c80 = k(self, 0x80);
        let keep_out = self.bin(block, BinOp::And, mode, c80);
        let flush_out = self.compare(block, Predicate::Eq, keep_out, zero);
        let flush = self.both(block, tiny, flush_out);
        let signed = self.bin(block, BinOp::And, h, c8000);
        let mut r = self.select(block, flush, signed, h);
        // FP16_OVFL: finite overflow saturates, true infinities stay.
        let ovfl = k(self, 0x80_0000);
        let ovfl = self.bin(block, BinOp::And, mode, ovfl);
        let ovfl = self.compare(block, Predicate::Ne, ovfl, zero);
        let limit = k(self, 0x477f_e000);
        let over = self.compare(block, Predicate::Ugt, magnitude, limit);
        let saturate = self.both(block, ovfl, over);
        let saturate = self.both(block, saturate, finite);
        let c7bff = k(self, 0x7bff);
        let largest = self.bin(block, BinOp::Or, sign, c7bff);
        r = self.select(block, saturate, largest, r);
        // An input denormal is flushed unless MODE keeps input denormals.
        let min_normal = k(self, 0x80_0000);
        let denormal = self.compare(block, Predicate::Ult, magnitude, min_normal);
        let c10 = k(self, 0x10);
        let keep_in = self.bin(block, BinOp::And, mode, c10);
        let flush_in = self.compare(block, Predicate::Eq, keep_in, zero);
        let flushed = self.both(block, denormal, flush_in);
        self.select(block, flushed, sign, r)
    }

    /// `tb_half_output`: VOP3 OMOD and clamp on a binary16 result.
    pub(super) fn half_output(&mut self, block: usize, bits: Value, mode: Value, scale: f32, clamp: bool) -> Value {
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (c7fff, c7c00, zero) = (k(self, 0x7fff), k(self, 0x7c00), k(self, 0));
        let magnitude = self.bin(block, BinOp::And, bits, c7fff);
        let mut r = bits;
        if scale != 1.0 {
            // OMOD is off with output denormals or IEEE mode.
            let c280 = k(self, 0x280);
            let off = self.bin(block, BinOp::And, mode, c280);
            let on = self.compare(block, Predicate::Eq, off, zero);
            let is_zero = self.compare(block, Predicate::Eq, magnitude, zero);
            let widened = self.half_to_float_bits(block, bits);
            let widened = self.select(block, is_zero, zero, widened);
            let x = self.as_float(block, widened);
            let s = self.fconst(scale.to_bits());
            let scaled = self.fast_mul(block, x, s);
            let scaled = self.as_bits(block, scaled);
            let rounded = self.mode_half(block, scaled, mode);
            r = self.select(block, on, rounded, r);
        }
        if clamp {
            let c8000 = k(self, 0x8000);
            let negative = self.bin(block, BinOp::And, r, c8000);
            let negative = self.compare(block, Predicate::Ne, negative, zero);
            let one = k(self, 0x3c00);
            let low = self.compare(block, Predicate::Ult, r, one);
            let capped = self.select(block, low, r, one);
            r = self.select(block, negative, zero, capped);
        }
        // A NaN keeps its payload; CLAMP clears it only in DX10 mode.
        let nan = self.compare(block, Predicate::Ugt, magnitude, c7c00);
        let nan_result = if clamp {
            let c100 = k(self, 0x100);
            let dx10 = self.bin(block, BinOp::And, mode, c100);
            let dx10 = self.compare(block, Predicate::Ne, dx10, zero);
            self.select(block, dx10, zero, bits)
        } else {
            bits
        };
        self.select(block, nan, nan_result, r)
    }

    /// `tb_f16_cvt(x, rtz)` on `x`'s bits: the binary16 bits, rounded to
    /// nearest even or toward zero, with the guest's NaN payload rule.
    pub(super) fn f16_bits(&mut self, block: usize, u: Value, rtz: bool) -> Value {
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let b = |l: &mut Self, op: BinOp, x: Value, y: Value| l.bin(block, op, x, y);
        let flag = |l: &mut Self, c: Value| l.zext(block, c);
        let all_or_none = |l: &mut Self, c: Value| {
            let z = l.dx.i32(0);
            let one = l.zext(block, c);
            l.bin(block, BinOp::Sub, z, one)
        };
        let (c16, c13, c8000, c7fff) = (k(self, 16), k(self, 13), k(self, 0x8000), k(self, 0x7fff_ffff));
        let sh16 = b(self, BinOp::LShr, u, c16);
        let s = b(self, BinOp::And, sh16, c8000);
        let a = b(self, BinOp::And, u, c7fff);
        let nearest = k(self, u32::from(!rtz));
        let (c1c000, c1fff, c1000, one) = (k(self, 0x1c000), k(self, 0x1fff), k(self, 0x1000), k(self, 1));
        let a13 = b(self, BinOp::LShr, a, c13);
        let mut r = b(self, BinOp::Sub, a13, c1c000);
        let rem = b(self, BinOp::And, a, c1fff);
        let over = self.compare(block, Predicate::Ugt, rem, c1000);
        let over = flag(self, over);
        let tie = self.compare(block, Predicate::Eq, rem, c1000);
        let tie = flag(self, tie);
        let odd = b(self, BinOp::And, r, one);
        let tie = b(self, BinOp::And, tie, odd);
        let up = b(self, BinOp::Or, over, tie);
        let up = b(self, BinOp::And, nearest, up);
        r = b(self, BinOp::Add, r, up);
        let (c126, c23, c31, c7fffff, c800000) =
            (k(self, 126), k(self, 23), k(self, 31), k(self, 0x7f_ffff), k(self, 0x80_0000));
        let e = b(self, BinOp::LShr, a, c23);
        let sh = b(self, BinOp::Sub, c126, e);
        let sh = b(self, BinOp::And, sh, c31);
        let mant = b(self, BinOp::And, a, c7fffff);
        let mant = b(self, BinOp::Or, mant, c800000);
        let mut q = self.masked_shift_f(block, BinOp::LShr, mant, sh);
        let unit = self.masked_shift_f(block, BinOp::Shl, one, sh);
        let unit = b(self, BinOp::Sub, unit, one);
        let lost = b(self, BinOp::And, mant, unit);
        let sh1 = b(self, BinOp::Sub, sh, one);
        let sh1 = b(self, BinOp::And, sh1, c31);
        let half = self.masked_shift_f(block, BinOp::Shl, one, sh1);
        let over = self.compare(block, Predicate::Ugt, lost, half);
        let over = flag(self, over);
        let tie = self.compare(block, Predicate::Eq, lost, half);
        let tie = flag(self, tie);
        let odd = b(self, BinOp::And, q, one);
        let tie = b(self, BinOp::And, tie, odd);
        let up = b(self, BinOp::Or, over, tie);
        let up = b(self, BinOp::And, nearest, up);
        q = b(self, BinOp::Add, q, up);
        let mut value = b(self, BinOp::Or, s, q);
        // value ^= (value ^ x) & mask, for each range in turn.
        let blend = |l: &mut Self, value: Value, x: Value, cond: Value| {
            let m = all_or_none(l, cond);
            let d = l.bin(block, BinOp::Xor, value, x);
            let d = l.bin(block, BinOp::And, d, m);
            l.bin(block, BinOp::Xor, value, d)
        };
        let c = k(self, 0x3300_0000);
        let tiny = self.compare(block, Predicate::Ult, a, c);
        value = blend(self, value, s, tiny);
        let c = k(self, 0x3880_0000);
        let normal = self.compare(block, Predicate::Uge, a, c);
        let sr = b(self, BinOp::Or, s, r);
        value = blend(self, value, sr, normal);
        let big = k(self, 0x7c00 - u32::from(rtz));
        let sbig = b(self, BinOp::Or, s, big);
        let limit = k(self, 0x477f_f000 - 0x1000 * u32::from(rtz));
        let huge = self.compare(block, Predicate::Uge, a, limit);
        value = blend(self, value, sbig, huge);
        let (c7c00, c7f800000) = (k(self, 0x7c00), k(self, 0x7f80_0000));
        let sinf = b(self, BinOp::Or, s, c7c00);
        let inf = self.compare(block, Predicate::Eq, a, c7f800000);
        value = blend(self, value, sinf, inf);
        let (c7e00, c3ff) = (k(self, 0x7e00), k(self, 0x3ff));
        let payload = b(self, BinOp::And, a13, c3ff);
        let snan = b(self, BinOp::Or, s, c7e00);
        let snan = b(self, BinOp::Or, snan, payload);
        let nan = self.compare(block, Predicate::Ugt, a, c7f800000);
        blend(self, value, snan, nan)
    }

    fn masked_shift_f(&mut self, block: usize, op: BinOp, value: Value, amount: Value) -> Value {
        let mask = self.dx.i32(31);
        let amount = self.bin(block, BinOp::And, amount, mask);
        self.bin(block, op, value, amount)
    }
}
