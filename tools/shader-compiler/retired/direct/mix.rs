//! The mixed-precision multiply-adds, `v_fma_mix_f32`, `v_fma_mixlo_f16` and
//! `v_fma_mixhi_f16`, and the card's NaN rule for results the host would
//! choose otherwise. Measured on an RDNA 2 card
//! (`tools/native_rdna2/check_direct.py`, `rdna2_float.nan_result`).
use super::Lowering;
use super::arithmetic::Format;
use crate::rdna2::Insn;
use tuxbox_dxil::module::{BinOp, Predicate, Value};

/// Bits 11..13 select the half in a narrow source. OP_SEL_HI selects its width.
pub(super) fn half_source_high(ins: &Insn, index: usize) -> Option<bool> {
    let (first, second) = (ins.raw[0], ins.raw[1]);
    let narrow = ((second >> 27) & 3) | (((first >> 14) & 1) << 2);
    (narrow & (1 << index) != 0).then_some(first & (1 << (11 + index)) != 0)
}

impl Lowering<'_, '_> {
    /// Whether the f32 `bits` are a NaN, as an `i1`.
    pub(super) fn is_nan_bits(&mut self, block: usize, bits: Value) -> Value {
        let (mask, infinity) = (self.dx.i32(0x7fff_ffff), self.dx.i32(0x7f80_0000));
        let magnitude = self.bin(block, BinOp::And, bits, mask);
        self.compare(block, Predicate::Ugt, magnitude, infinity)
    }

    /// The card's word where an f32 operation's result is a NaN or the
    /// operation is invalid (`nan_result`). With MODE.IEEE clear the first
    /// NaN source comes back as it is; with it set, quieted. An invalid
    /// operation gives the negative quiet NaN 0xffc00000, and in a fused
    /// multiply-add 0 * infinity is invalid even beside a NaN addend
    /// (`fused`, the first two sources, a denormal reading as zero where MODE
    /// flushes f32 sources).
    pub(super) fn card_nan(&mut self, block: usize, out: Value, sources: &[Value], fused: bool) -> Value {
        let mode = self.mode(block, 0xc0);
        let zero = self.dx.i32(0);
        let ieee_bit = self.dx.i32(0x200);
        let ieee = self.bin(block, BinOp::And, mode, ieee_bit);
        let ieee = self.compare(block, Predicate::Ne, ieee, zero);
        // The first NaN source, chosen last to first.
        let i1 = self.dx.t.i1;
        let mut any = self.dx.int(i1, 0);
        let mut first = zero;
        for &s in sources.iter().rev() {
            let nan = self.is_nan_bits(block, s);
            first = self.select(block, nan, s, first);
            any = self.either(block, any, nan);
        }
        let quiet_bit = self.dx.i32(0x0040_0000);
        let quieted = self.bin(block, BinOp::Or, first, quiet_bit);
        let kept = self.select(block, ieee, quieted, first);
        let invalid = self.dx.i32(0xffc0_0000);
        let out_nan = self.is_nan_bits(block, out);
        let mut r = self.select(block, out_nan, invalid, out);
        r = self.select(block, any, kept, r);
        if fused && sources.len() >= 2 {
            let keep_bit = self.dx.i32(0x10);
            let keep = self.bin(block, BinOp::And, mode, keep_bit);
            let keep = self.compare(block, Predicate::Ne, keep, zero);
            let mut classes = Vec::new();
            for &s in &sources[..2] {
                let (mask, infinity, exponent) =
                    (self.dx.i32(0x7fff_ffff), self.dx.i32(0x7f80_0000), self.dx.i32(0x7f80_0000));
                let magnitude = self.bin(block, BinOp::And, s, mask);
                let exact_zero = self.compare(block, Predicate::Eq, magnitude, zero);
                let e = self.bin(block, BinOp::And, s, exponent);
                let denormal = self.compare(block, Predicate::Eq, e, zero);
                let flush = self.logic_xor_true(block, keep);
                let flushed = self.both(block, denormal, flush);
                let is_zero = self.either(block, exact_zero, flushed);
                let is_inf = self.compare(block, Predicate::Eq, magnitude, infinity);
                classes.push((is_zero, is_inf));
            }
            let a = self.both(block, classes[0].0, classes[1].1);
            let b = self.both(block, classes[0].1, classes[1].0);
            let late = self.either(block, a, b);
            r = self.select(block, late, invalid, r);
        }
        r
    }

    /// `card_nan` for f16 results of f16 sources (low 16 bits each): the first
    /// NaN source as it is (quieted with MODE.IEEE), 0xfe00 for an invalid
    /// operation, 0 * infinity invalid in a fused one even beside a NaN addend
    /// (a denormal reading as zero where MODE bit 6 flushes f16 sources).
    pub(super) fn card_nan16(&mut self, block: usize, out: Value, sources: &[Value], fused: bool) -> Value {
        let mode = self.mode(block, 0xc0);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (zero, mask, infinity) = (k(self, 0), k(self, 0x7fff), k(self, 0x7c00));
        let ieee_bit = k(self, 0x200);
        let ieee = self.bin(block, BinOp::And, mode, ieee_bit);
        let ieee = self.compare(block, Predicate::Ne, ieee, zero);
        let is_nan = |l: &mut Self, x: Value| {
            let m = l.bin(block, BinOp::And, x, mask);
            l.compare(block, Predicate::Ugt, m, infinity)
        };
        let i1 = self.dx.t.i1;
        let mut any = self.dx.int(i1, 0);
        let mut first = zero;
        for &s in sources.iter().rev() {
            let nan = is_nan(self, s);
            first = self.select(block, nan, s, first);
            any = self.either(block, any, nan);
        }
        let quiet = k(self, 0x200);
        let quieted = self.bin(block, BinOp::Or, first, quiet);
        let kept = self.select(block, ieee, quieted, first);
        let invalid = k(self, 0xfe00);
        let out_nan = is_nan(self, out);
        let mut r = self.select(block, out_nan, invalid, out);
        r = self.select(block, any, kept, r);
        if fused && sources.len() >= 2 {
            let keep_bit = k(self, 0x40);
            let keep = self.bin(block, BinOp::And, mode, keep_bit);
            let keep = self.compare(block, Predicate::Ne, keep, zero);
            let flush = self.logic_xor_true(block, keep);
            let mut classes = Vec::new();
            for &s in &sources[..2] {
                let magnitude = self.bin(block, BinOp::And, s, mask);
                let exact_zero = self.compare(block, Predicate::Eq, magnitude, zero);
                let e = self.bin(block, BinOp::And, s, infinity);
                let denormal = self.compare(block, Predicate::Eq, e, zero);
                let flushed = self.both(block, denormal, flush);
                let is_zero = self.either(block, exact_zero, flushed);
                let is_inf = self.compare(block, Predicate::Eq, magnitude, infinity);
                classes.push((is_zero, is_inf));
            }
            let a = self.both(block, classes[0].0, classes[1].1);
            let b = self.both(block, classes[0].1, classes[1].0);
            let late = self.either(block, a, b);
            r = self.select(block, late, invalid, r);
        }
        r
    }

    /// An f16 (low 16 bits) as its signed zero where it is a denormal and MODE
    /// bit `bit` (6 for sources, 7 for results) is clear.
    pub(super) fn flush16(&mut self, block: usize, x: Value, bit: u32) -> Value {
        let mode = self.mode(block, 0xc0);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (zero, exponent, sign, keep_bit) = (k(self, 0), k(self, 0x7c00), k(self, 0x8000), k(self, 1 << bit));
        let keep = self.bin(block, BinOp::And, mode, keep_bit);
        let flush = self.compare(block, Predicate::Eq, keep, zero);
        let e = self.bin(block, BinOp::And, x, exponent);
        let denormal = self.compare(block, Predicate::Eq, e, zero);
        let flush = self.both(block, denormal, flush);
        let signed_zero = self.bin(block, BinOp::And, x, sign);
        self.select(block, flush, signed_zero, x)
    }

    /// `v_ldexp_f32`: S0 scaled exactly by 2^S1 (S1 a signed integer, past
    /// +-400 every source over- or underflows alike), flushed and rounded as
    /// MODE says (`rdna2_float.approx`, measured): a zero, infinity or NaN
    /// comes back as it is (a NaN quieted under MODE.IEEE); a result past the
    /// largest finite rounds to infinity or the largest finite magnitude;
    /// denormal results use the same rounding direction before output flushing.
    pub(super) fn ldexp(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        if ins.enc == crate::rdna2::Enc::Vop3 && (ins.aux.imm != 0 || ins.aux.imm2 != 0) {
            return Err("direct: v_ldexp_f32 clamp or output modifier not ported".into());
        }
        let x = self.fm(block, ins, 0)?;
        let bits = self.as_bits(block, x);
        let shift = self.read(block, &ins.src[1])?;
        let mode = self.mode(block, 0xc0);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (zero, sign_mask, magnitude_mask, exponent_mask) =
            (k(self, 0), k(self, 0x8000_0000), k(self, 0x7fff_ffff), k(self, 0x7f80_0000));
        let sign = self.bin(block, BinOp::And, bits, sign_mask);
        let magnitude = self.bin(block, BinOp::And, bits, magnitude_mask);
        let biased = self.bin(block, BinOp::And, bits, exponent_mask);
        let keep_in_bit = k(self, 0x10);
        let keep_in = self.bin(block, BinOp::And, mode, keep_in_bit);
        let keep_in = self.compare(block, Predicate::Ne, keep_in, zero);
        let keep_out_bit = k(self, 0x20);
        let keep_out = self.bin(block, BinOp::And, mode, keep_out_bit);
        let keep_out = self.compare(block, Predicate::Ne, keep_out, zero);
        // The significand with its leading one at bit 23 and its exponent.
        let c23 = k(self, 23);
        let e = self.bin(block, BinOp::LShr, biased, c23);
        let denormal = self.compare(block, Predicate::Eq, e, zero);
        let fraction_mask = k(self, 0x7f_ffff);
        let fraction = self.bin(block, BinOp::And, bits, fraction_mask);
        let implicit = k(self, 0x80_0000);
        let normal_sig = self.bin(block, BinOp::Or, fraction, implicit);
        let lead = self.first_bit_high(block, fraction);
        let up = self.bin(block, BinOp::Sub, c23, lead);
        let c31 = k(self, 31);
        let up = self.bin(block, BinOp::And, up, c31);
        let denormal_sig = self.bin(block, BinOp::Shl, fraction, up);
        let one = k(self, 1);
        let denormal_e = self.bin(block, BinOp::Sub, one, up);
        let sig = self.select(block, denormal, denormal_sig, normal_sig);
        let e = self.select(block, denormal, denormal_e, e);
        // The scaled exponent, the shift clamped to +-400.
        let (low, high) = (k(self, (-400i32).cast_unsigned()), k(self, 400));
        let below = self.compare(block, Predicate::Slt, shift, low);
        let s = self.select(block, below, low, shift);
        let above = self.compare(block, Predicate::Sgt, s, high);
        let s = self.select(block, above, high, s);
        let e2 = self.bin(block, BinOp::Add, e, s);
        // A normal result.
        let field = self.bin(block, BinOp::Shl, e2, c23);
        let kept = self.bin(block, BinOp::And, sig, fraction_mask);
        let normal = self.bin(block, BinOp::Or, field, kept);
        let normal = self.bin(block, BinOp::Or, sign, normal);
        // MODE[1:0]: nearest-even, toward +infinity, toward -infinity, toward zero.
        let two = k(self, 2);
        let mask = k(self, 3);
        let rounding = self.bin(block, BinOp::And, mode, mask);
        let nearest = self.compare(block, Predicate::Eq, rounding, zero);
        let positive = self.compare(block, Predicate::Eq, sign, zero);
        let away_mode = self.select(block, positive, one, two);
        let away = self.compare(block, Predicate::Eq, rounding, away_mode);
        let to_inf = self.either(block, nearest, away);
        let max_e = k(self, 255);
        let over = self.compare(block, Predicate::Sge, e2, max_e);
        let infinity = self.bin(block, BinOp::Or, sign, exponent_mask);
        let largest = self.bin(block, BinOp::Sub, infinity, one);
        let overflow = self.select(block, to_inf, infinity, largest);
        let r = self.select(block, over, overflow, normal);
        // Below the normal range: a zero of its sign, or a denormal rounded in the active f32 mode.
        let tiny = self.compare(block, Predicate::Slt, e2, one);
        let drop = self.bin(block, BinOp::Sub, one, e2);
        let c25 = k(self, 25);
        let far = self.compare(block, Predicate::Ugt, drop, c25);
        let drop_c = self.select(block, far, c25, drop);
        let kept_sig = self.bin(block, BinOp::LShr, sig, drop_c);
        let unit = self.bin(block, BinOp::Shl, one, drop_c);
        let lost_mask = self.bin(block, BinOp::Sub, unit, one);
        let lost = self.bin(block, BinOp::And, sig, lost_mask);
        let half_shift = self.bin(block, BinOp::Sub, drop_c, one);
        let half_shift = self.bin(block, BinOp::And, half_shift, c31);
        let half = self.bin(block, BinOp::Shl, one, half_shift);
        let over_half = self.compare(block, Predicate::Ugt, lost, half);
        let at_half = self.compare(block, Predicate::Eq, lost, half);
        let odd = self.bin(block, BinOp::And, kept_sig, one);
        let odd = self.compare(block, Predicate::Ne, odd, zero);
        let tie_up = self.both(block, at_half, odd);
        let round_up = self.either(block, over_half, tie_up);
        let inexact = self.compare(block, Predicate::Ne, lost, zero);
        let directed_up = self.both(block, away, inexact);
        let increment = self.select(block, nearest, round_up, directed_up);
        let bump = self.zext(block, increment);
        let rounded = self.bin(block, BinOp::Add, kept_sig, bump);
        let denormal_out = self.bin(block, BinOp::Or, sign, rounded);
        let small = self.select(block, keep_out, denormal_out, sign);
        let r = self.select(block, tiny, small, r);
        // Zero (a flushed denormal included), infinity and NaN come back as they are.
        let flushed = self.select(block, keep_in, bits, sign);
        let source = self.select(block, denormal, flushed, bits);
        let empty = self.compare(block, Predicate::Eq, magnitude, zero);
        let flush_in = self.logic_xor_true(block, keep_in);
        let gone = self.both(block, denormal, flush_in);
        let gone = self.either(block, gone, empty);
        let r = self.select(block, gone, source, r);
        let special = self.compare(block, Predicate::Eq, biased, exponent_mask);
        let quieted = self.card_nan(block, bits, &[bits], false);
        let r = self.select(block, special, quieted, r);
        let d = ins.dst[0];
        self.write_vector(block, &d, r)?;
        Ok(block)
    }

    /// `!x` of an `i1`.
    pub(super) fn logic_xor_true(&mut self, block: usize, x: Value) -> Value {
        let i1 = self.dx.t.i1;
        let yes = self.dx.int(i1, 1);
        self.logic_xor(block, x, yes)
    }

    /// Widen an already flushed half without letting the host quiet a signaling NaN.
    pub(super) fn widen_half_word(&mut self, block: usize, half: Value) -> Value {
        let widened = self.half_to_float_bits(block, half);
        let mask = self.dx.i32(0x7fff);
        let magnitude = self.bin(block, BinOp::And, half, mask);
        let inf16 = self.dx.i32(0x7c00);
        let nan = self.compare(block, Predicate::Ugt, magnitude, inf16);
        let sign = self.dx.i32(0x8000);
        let sign = self.bin(block, BinOp::And, half, sign);
        let n16 = self.dx.i32(16);
        let sign = self.bin(block, BinOp::Shl, sign, n16);
        let fraction = self.dx.i32(0x03ff);
        let payload = self.bin(block, BinOp::And, half, fraction);
        let n13 = self.dx.i32(13);
        let payload = self.bin(block, BinOp::Shl, payload, n13);
        let inf = self.dx.i32(0x7f80_0000);
        let nan_bits = self.bin(block, BinOp::Or, sign, inf);
        let nan_bits = self.bin(block, BinOp::Or, nan_bits, payload);
        self.select(block, nan, nan_bits, widened)
    }

    /// Finite results have been rounded directly to binary16. Narrow any
    /// exceptional binary32 result after the card has chosen the NaN source.
    pub(super) fn fused_half_result(
        &mut self,
        block: usize,
        inputs: [Value; 3],
        mode: Value,
        mixed: bool,
        clamp: bool,
    ) -> Value {
        let r = self.fused_product(block, inputs, mode, Format::Half);
        let mask = self.dx.i32(0x7fff_ffff);
        let mag = self.bin(block, BinOp::And, r, mask);
        let inf = self.dx.i32(0x7f80_0000);
        let special = self.compare(block, Predicate::Uge, mag, inf);
        let nan = self.compare(block, Predicate::Ugt, mag, inf);
        let n16 = self.dx.i32(16);
        let high = self.bin(block, BinOp::LShr, r, n16);
        let sign_bit = self.dx.i32(0x8000);
        let sign = self.bin(block, BinOp::And, high, sign_bit);
        let n13 = self.dx.i32(13);
        let shifted = self.bin(block, BinOp::LShr, r, n13);
        let fraction = self.dx.i32(0x03ff);
        let payload = self.bin(block, BinOp::And, shifted, fraction);
        let inf16 = self.dx.i32(0x7c00);
        let signed_inf = self.bin(block, BinOp::Or, sign, inf16);
        let mut encoded = self.bin(block, BinOp::Or, signed_inf, payload);
        if mixed {
            let quiet = self.dx.i32(0x0200);
            let quieted = self.bin(block, BinOp::Or, encoded, quiet);
            encoded = self.select(block, nan, quieted, encoded);
        }
        let half = self.select(block, special, encoded, r);
        if !clamp {
            return half;
        }
        let zero = self.dx.i32(0);
        let negative = self.compare(block, Predicate::Uge, half, sign_bit);
        let one = self.dx.i32(0x3c00);
        let limited = self.pick(block, Predicate::Ult, half, one);
        let limited = self.select(block, negative, zero, limited);
        let dx10 = self.mode_flag(block, mode, 0x100);
        let nan_value = self.select(block, dx10, zero, half);
        self.select(block, nan, nan_value, limited)
    }

    /// A mixed FMA selects each operand as f32 or as one half of a register.
    /// The destination receives one f32 or a single rounded f16.
    pub(super) fn fma_mix(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (w0, w1) = (ins.raw[0], ins.raw.get(1).copied().unwrap_or(0));
        let (neg, abs) = ((w1 >> 29) & 7, (w0 >> 8) & 7);
        let mode = self.mode(block, 0xc0);
        let mut bits = [self.dx.i32(0); 3];
        for (i, source) in bits.iter_mut().enumerate() {
            let o = ins.src.get(i).ok_or("direct: fma_mix source missing")?;
            let mut b = if let Some(high) = half_source_high(ins, i) {
                if let crate::rdna2::Opnd::ConstF32(value) = o {
                    if high {
                        return Err("direct: high-half selection on inline float".into());
                    }
                    self.dx.i32(crate::hlsl::inline_half_value(*value).to_bits())
                } else {
                    let x = self.read(block, o)?;
                    let mut half = if high {
                        let sixteen = self.dx.i32(16);
                        self.bin(block, BinOp::LShr, x, sixteen)
                    } else {
                        x
                    };
                    let low = self.dx.i32(0xffff);
                    half = self.bin(block, BinOp::And, half, low);
                    half = self.flush16(block, half, 6);
                    self.widen_half_word(block, half)
                }
            } else {
                self.read(block, o)?
            };
            if (abs >> i) & 1 != 0 {
                let k = self.dx.i32(0x7fff_ffff);
                b = self.bin(block, BinOp::And, b, k);
            }
            if (neg >> i) & 1 != 0 {
                let k = self.dx.i32(0x8000_0000);
                b = self.bin(block, BinOp::Xor, b, k);
            }
            *source = self.flush_word32(block, b, mode, 0x10);
        }
        let d = ins.dst[0];
        let r = if m == "v_fma_mix_f32" {
            let r = self.fused_product(block, bits, mode, Format::Single);
            if w0 & 0x8000 != 0 { self.clamp_word32(block, r, mode) } else { r }
        } else {
            let half = self.fused_half_result(block, bits, mode, true, w0 & 0x8000 != 0);
            let old = self.read(block, &d)?;
            if m == "v_fma_mixlo_f16" {
                let keep = self.dx.i32(0xffff_0000);
                let kept = self.bin(block, BinOp::And, old, keep);
                self.bin(block, BinOp::Or, kept, half)
            } else {
                let (keep, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
                let kept = self.bin(block, BinOp::And, old, keep);
                let up = self.bin(block, BinOp::Shl, half, sixteen);
                self.bin(block, BinOp::Or, kept, up)
            }
        };
        self.write_vector(block, &d, r)?;
        Ok(block)
    }
}
