//! Binary32 arithmetic with the console's rounding and denormal controls.
use super::Lowering;
use crate::rdna2::Insn;
use tuxbox_dxil::module::{BinOp, Predicate, Value};

const SIGN: u32 = 0x8000_0000;
const MAG: u32 = 0x7fff_ffff;
const INF: u32 = 0x7f80_0000;
const HIDDEN: u32 = 1 << 23;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Single,
    Half,
}

impl Format {
    pub(super) fn fraction_bits(self) -> u32 {
        match self {
            Self::Single => 23,
            Self::Half => 10,
        }
    }

    pub(super) fn max_exponent(self) -> u32 {
        match self {
            Self::Single => 255,
            Self::Half => 31,
        }
    }
}

impl Lowering<'_, '_> {
    pub(super) fn mode_flag(&mut self, block: usize, mode: Value, flag: u32) -> Value {
        let bit = self.dx.i32(flag);
        let value = self.bin(block, BinOp::And, mode, bit);
        let zero = self.dx.i32(0);
        self.compare(block, Predicate::Ne, value, zero)
    }

    pub(super) fn flush_word32(&mut self, block: usize, bits: Value, mode: Value, flag: u32) -> Value {
        let keep = self.mode_flag(block, mode, flag);
        let exp_mask = self.dx.i32(INF);
        let exp = self.bin(block, BinOp::And, bits, exp_mask);
        let zero = self.dx.i32(0);
        let normal = self.compare(block, Predicate::Ne, exp, zero);
        let preserve = self.either(block, normal, keep);
        let sign_mask = self.dx.i32(SIGN);
        let sign = self.bin(block, BinOp::And, bits, sign_mask);
        self.select(block, preserve, bits, sign)
    }

    pub(super) fn clamp_word32(&mut self, block: usize, bits: Value, mode: Value) -> Value {
        let zero = self.dx.i32(0);
        let one = self.dx.i32(1.0f32.to_bits());
        let limit = self.pick(block, Predicate::Ult, bits, one);
        let negative = self.compare(block, Predicate::Slt, bits, zero);
        let finite = self.select(block, negative, zero, limit);
        let nan = self.is_nan_bits(block, bits);
        let dx10 = self.mode_flag(block, mode, 0x100);
        let payload = self.select(block, dx10, zero, bits);
        self.select(block, nan, payload, finite)
    }

    /// The effective biased exponent (one for subnormals) and a 24-bit significand.
    pub(super) fn parts32(&mut self, block: usize, mag: Value) -> (Value, Value) {
        let shift = self.dx.i32(23);
        let exp = self.bin(block, BinOp::LShr, mag, shift);
        let mask = self.dx.i32(HIDDEN - 1);
        let fraction = self.bin(block, BinOp::And, mag, mask);
        let hidden = self.dx.i32(HIDDEN);
        let normal_sig = self.bin(block, BinOp::Or, fraction, hidden);
        let zero = self.dx.i32(0);
        let sub = self.compare(block, Predicate::Eq, exp, zero);
        let one = self.dx.i32(1);
        (self.select(block, sub, one, exp), self.select(block, sub, fraction, normal_sig))
    }

    pub(super) fn rounds_away32(&mut self, block: usize, sign: Value, rounding: Value) -> Value {
        let (zero, one, two) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(2));
        let positive = self.compare(block, Predicate::Eq, sign, zero);
        let direction = self.select(block, positive, one, two);
        self.compare(block, Predicate::Eq, rounding, direction)
    }

    /// Pack a finite result with three extra low bits (guard, round, sticky).
    /// The exponent uses the destination bias and is at least one.
    pub(super) fn pack_finite(
        &mut self,
        block: usize,
        sig: Value,
        exp: Value,
        sign: Value,
        mode: Value,
        format: Format,
    ) -> Value {
        let (zero, one, three) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(3));
        let rounding = self.bin(block, BinOp::And, mode, three);
        let nearest = self.compare(block, Predicate::Eq, rounding, zero);
        let away = self.rounds_away32(block, sign, rounding);
        let seven = self.dx.i32(7);
        let lost = self.bin(block, BinOp::And, sig, seven);
        let kept = self.bin(block, BinOp::LShr, sig, three);
        let odd = self.bin(block, BinOp::And, kept, one);
        let threshold = self.dx.i32(4);
        let threshold = self.bin(block, BinOp::Sub, threshold, odd);
        let nearest_up = self.compare(block, Predicate::Ugt, lost, threshold);
        let inexact = self.compare(block, Predicate::Ne, lost, zero);
        let directed_up = self.both(block, away, inexact);
        let nearest_up = self.zext(block, nearest_up);
        let directed_up = self.zext(block, directed_up);
        let increment = self.select(block, nearest, nearest_up, directed_up);
        let rounded = self.bin(block, BinOp::Add, kept, increment);
        let field = self.bin(block, BinOp::Sub, exp, one);
        let shift = self.dx.i32(format.fraction_bits());
        let field = self.bin(block, BinOp::Shl, field, shift);
        let magnitude = self.bin(block, BinOp::Add, field, rounded);
        let to_inf = self.either(block, away, nearest);
        let infinity = format.max_exponent() << format.fraction_bits();
        let inf = self.dx.i32(infinity);
        let largest = self.dx.i32(infinity - 1);
        // For half results the caller aligns MODE[3:2] to [1:0].
        // FP16_OVFL (original bit 23) saturates a finite overflow. True
        // infinities are handled separately from this finite rounding path.
        let limit = if format == Format::Half {
            let saturate = self.mode_flag(block, mode, 1 << (23 - 2));
            let ieee_limit = self.select(block, to_inf, inf, largest);
            self.select(block, saturate, largest, ieee_limit)
        } else {
            self.select(block, to_inf, inf, largest)
        };
        let top = self.dx.i32(format.max_exponent());
        let over_exp = self.compare(block, Predicate::Sge, exp, top);
        let carry = self.compare(block, Predicate::Uge, magnitude, inf);
        let overflow = self.either(block, over_exp, carry);
        let magnitude = self.select(block, overflow, limit, magnitude);
        self.bin(block, BinOp::Or, sign, magnitude)
    }

    /// Shift a 27-bit significand right and preserve any discarded one bit.
    pub(super) fn align32(&mut self, block: usize, sig: Value, distance: Value) -> Value {
        let cap = self.dx.i32(31);
        let shift = self.pick(block, Predicate::Ult, distance, cap);
        let kept = self.bin(block, BinOp::LShr, sig, shift);
        let restored = self.bin(block, BinOp::Shl, kept, shift);
        let lost = self.compare(block, Predicate::Ne, restored, sig);
        let sticky = self.zext(block, lost);
        self.bin(block, BinOp::Or, kept, sticky)
    }

    fn add_finite32(&mut self, block: usize, a: Value, b: Value, mode: Value) -> Value {
        let (mask, sign_mask) = (self.dx.i32(MAG), self.dx.i32(SIGN));
        let ax = self.bin(block, BinOp::And, a, mask);
        let bx = self.bin(block, BinOp::And, b, mask);
        let first = self.compare(block, Predicate::Uge, ax, bx);
        let big = self.select(block, first, ax, bx);
        let small = self.select(block, first, bx, ax);
        let signed_big = self.select(block, first, a, b);
        let sign = self.bin(block, BinOp::And, signed_big, sign_mask);
        let (exp, hi) = self.parts32(block, big);
        let (lo_exp, lo) = self.parts32(block, small);
        let three = self.dx.i32(3);
        let hi = self.bin(block, BinOp::Shl, hi, three);
        let lo = self.bin(block, BinOp::Shl, lo, three);
        let distance = self.bin(block, BinOp::Sub, exp, lo_exp);
        let lo = self.align32(block, lo, distance);
        let signs = self.bin(block, BinOp::Xor, a, b);
        let zero = self.dx.i32(0);
        let opposite = self.compare(block, Predicate::Slt, signs, zero);
        let difference = self.bin(block, BinOp::Sub, hi, lo);
        let sum = self.bin(block, BinOp::Add, hi, lo);
        let sig = self.select(block, opposite, difference, sum);
        let carry_bit = self.dx.i32(1 << 27);
        let carry = self.compare(block, Predicate::Uge, sig, carry_bit);
        let one = self.dx.i32(1);
        let half = self.align32(block, sig, one);
        let sig = self.select(block, carry, half, sig);
        let carry = self.zext(block, carry);
        let exp = self.bin(block, BinOp::Add, exp, carry);
        let lead = self.first_bit_high(block, sig);
        let target = self.dx.i32(26);
        let shift = self.bin(block, BinOp::Sub, target, lead);
        let room = self.bin(block, BinOp::Sub, exp, one);
        let shift = self.pick(block, Predicate::Ult, shift, room);
        let sig = self.bin(block, BinOp::Shl, sig, shift);
        let exp = self.bin(block, BinOp::Sub, exp, shift);
        let packed = self.pack_finite(block, sig, exp, sign, mode, Format::Single);
        let packed = self.flush_word32(block, packed, mode, 0x20);
        let empty = self.compare(block, Predicate::Eq, sig, zero);
        let rounding = self.bin(block, BinOp::And, mode, three);
        let down_code = self.dx.i32(2);
        let down = self.compare(block, Predicate::Eq, rounding, down_code);
        let cancellation = self.select(block, down, sign_mask, zero);
        let signed_zero = self.select(block, opposite, cancellation, sign);
        self.select(block, empty, signed_zero, packed)
    }

    pub(super) fn sum_words32(&mut self, block: usize, a: Value, b: Value, sources: [Value; 2], mode: Value) -> Value {
        let result = if self.known(mode).is_some_and(|m| m & 0x33 == 0) {
            // Nearest-even, flush both ways: native fadd handles the finite values.
            let (x, y) = (self.as_float(block, a), self.as_float(block, b));
            let sum = self.exact(block, BinOp::Add, x, y);
            let bits = self.as_bits(block, sum);
            self.flush_word32(block, bits, mode, 0x20)
        } else {
            let finite = self.add_finite32(block, a, b, mode);
            let (mask, inf) = (self.dx.i32(MAG), self.dx.i32(INF));
            let ax = self.bin(block, BinOp::And, a, mask);
            let bx = self.bin(block, BinOp::And, b, mask);
            let a_inf = self.compare(block, Predicate::Eq, ax, inf);
            let b_inf = self.compare(block, Predicate::Eq, bx, inf);
            let sum = self.select(block, a_inf, a, finite);
            let sum = self.select(block, b_inf, b, sum);
            let both_inf = self.both(block, a_inf, b_inf);
            let different = self.compare(block, Predicate::Ne, a, b);
            let invalid = self.both(block, both_inf, different);
            let nan = self.dx.i32(0xffc0_0000);
            self.select(block, invalid, nan, sum)
        };
        self.card_nan(block, result, &sources, false)
    }

    pub(super) fn add32(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let mode = self.mode(block, 0xc0);
        let source = |l: &mut Self, i| -> Result<Value, String> {
            let v = l.fm(block, ins, i)?;
            let bits = l.as_bits(block, v);
            Ok(l.flush_word32(block, bits, mode, 0x10))
        };
        let mut a = source(self, 0)?;
        let mut b = source(self, 1)?;
        if ins.mnemonic == "v_subrev_f32" {
            std::mem::swap(&mut a, &mut b);
        }
        if ins.mnemonic != "v_add_f32" {
            let sign = self.dx.i32(SIGN);
            b = self.bin(block, BinOp::Xor, b, sign);
        }
        // The first encoded NaN wins, including in reverse subtraction.
        let sources = if ins.mnemonic == "v_subrev_f32" { [b, a] } else { [a, b] };
        let result = self.sum_words32(block, a, b, sources, mode);
        let result = self.as_float(block, result);
        let bits = self.fres(block, ins, result);
        self.write_vector(block, &ins.dst[0], bits)?;
        Ok(block)
    }
}
