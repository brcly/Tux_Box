//! Keep the full 48-bit binary32 product until the fused addend has been
//! accumulated. Two i32 words suffice even for near-total cancellation.
use super::Lowering;
use super::arithmetic::Format;
use crate::rdna2::Insn;
use tuxbox_dxil::module::{Attr, BinOp, Cast, Instruction, Predicate, Type, Value};

struct Term {
    words: [Value; 2],
    exponent: Value,
    sign: Value,
}

impl Lowering<'_, '_> {
    fn left_words(&mut self, block: usize, [lo, hi]: [Value; 2], shift: Value) -> [Value; 2] {
        let (zero, mask, width) = (self.dx.i32(0), self.dx.i32(31), self.dx.i32(32));
        let n = self.bin(block, BinOp::And, shift, mask);
        let low = self.bin(block, BinOp::Shl, lo, n);
        let back = self.bin(block, BinOp::Sub, width, n);
        let back = self.bin(block, BinOp::And, back, mask);
        let carry = self.bin(block, BinOp::LShr, lo, back);
        let high = self.bin(block, BinOp::Shl, hi, n);
        let joined = self.bin(block, BinOp::Or, high, carry);
        let none = self.compare(block, Predicate::Eq, n, zero);
        let joined = self.select(block, none, hi, joined);
        let far = self.compare(block, Predicate::Uge, shift, width);
        [self.select(block, far, zero, low), self.select(block, far, low, joined)]
    }

    /// Normalize to `top`, adjusting the exponent for the position at which
    /// the original value had its binary point. Zero sorts below every finite term.
    fn normalized_term(
        &mut self,
        block: usize,
        words: [Value; 2],
        exp: Value,
        point: u32,
        top: u32,
        sign: Value,
    ) -> Term {
        let [lo, hi] = words;
        let (zero, width) = (self.dx.i32(0), self.dx.i32(32));
        let low = self.first_bit_high(block, lo);
        let high = self.first_bit_high(block, hi);
        let high = self.bin(block, BinOp::Add, high, width);
        let in_low = self.compare(block, Predicate::Eq, hi, zero);
        let lead = self.select(block, in_low, low, high);
        let point = self.dx.i32(point);
        let diff = self.bin(block, BinOp::Sub, lead, point);
        let exponent = self.bin(block, BinOp::Add, exp, diff);
        let absent = self.dx.i32((-1024i32).cast_unsigned());
        let empty = self.compare(block, Predicate::Slt, lead, zero);
        let exponent = self.select(block, empty, absent, exponent);
        let top = self.dx.i32(top);
        let shift = self.bin(block, BinOp::Sub, top, lead);
        Term { words: self.left_words(block, words, shift), exponent, sign }
    }

    fn align_words(&mut self, block: usize, [lo, hi]: [Value; 2], distance: Value) -> [Value; 2] {
        let (zero, one, mask, width, cap) =
            (self.dx.i32(0), self.dx.i32(1), self.dx.i32(31), self.dx.i32(32), self.dx.i32(63));
        // The leading bit is 62, so shifting by 63 already discards everything.
        let n = self.pick(block, Predicate::Ult, cap, distance);
        let [low, high] = self.shr64(block, lo, hi, n, false);
        let far = self.compare(block, Predicate::Uge, n, width);
        let k = self.bin(block, BinOp::And, n, mask);
        let unit = self.bin(block, BinOp::Shl, one, k);
        let mask = self.bin(block, BinOp::Sub, unit, one);
        let last = self.select(block, far, hi, lo);
        let last = self.bin(block, BinOp::And, last, mask);
        let first = self.select(block, far, lo, zero);
        let lost = self.bin(block, BinOp::Or, first, last);
        let sticky = self.compare(block, Predicate::Ne, lost, zero);
        let sticky = self.zext(block, sticky);
        [self.bin(block, BinOp::Or, low, sticky), high]
    }

    fn accumulate_terms(&mut self, block: usize, p: Term, c: Term, mode: Value) -> Term {
        let exp_gt = self.compare(block, Predicate::Sgt, p.exponent, c.exponent);
        let exp_eq = self.compare(block, Predicate::Eq, p.exponent, c.exponent);
        let hi_gt = self.compare(block, Predicate::Ugt, p.words[1], c.words[1]);
        let hi_eq = self.compare(block, Predicate::Eq, p.words[1], c.words[1]);
        let lo_ge = self.compare(block, Predicate::Uge, p.words[0], c.words[0]);
        let within = self.both(block, hi_eq, lo_ge);
        let ge = self.either(block, hi_gt, within);
        let tie = self.both(block, exp_eq, ge);
        let first = self.either(block, exp_gt, tie);
        let bigger = self.select(block, first, p.exponent, c.exponent);
        let smaller = self.select(block, first, c.exponent, p.exponent);
        let distance = self.bin(block, BinOp::Sub, bigger, smaller);
        let [lo, hi] = [0, 1].map(|i| self.select(block, first, p.words[i], c.words[i]));
        let small = [0, 1].map(|i| self.select(block, first, c.words[i], p.words[i]));
        let [sl, sh] = self.align_words(block, small, distance);
        let opposite = self.compare(block, Predicate::Ne, p.sign, c.sign);
        let sub = self.bin(block, BinOp::Sub, lo, sl);
        let borrow = self.compare(block, Predicate::Ult, lo, sl);
        let sum = self.bin(block, BinOp::Add, lo, sl);
        let carry = self.compare(block, Predicate::Ult, sum, lo);
        let borrow = self.zext(block, borrow);
        let carry = self.zext(block, carry);
        let sub_hi = self.bin(block, BinOp::Sub, hi, sh);
        let sub_hi = self.bin(block, BinOp::Sub, sub_hi, borrow);
        let sum_hi = self.bin(block, BinOp::Add, hi, sh);
        let sum_hi = self.bin(block, BinOp::Add, sum_hi, carry);
        let words = [self.select(block, opposite, sub, sum), self.select(block, opposite, sub_hi, sum_hi)];
        let zero = self.dx.i32(0);
        let any = self.bin(block, BinOp::Or, words[0], words[1]);
        let empty = self.compare(block, Predicate::Eq, any, zero);
        let cancel = self.both(block, opposite, empty);
        let sign = self.select(block, first, p.sign, c.sign);
        let three = self.dx.i32(3);
        let rounding = self.bin(block, BinOp::And, mode, three);
        let two = self.dx.i32(2);
        let down = self.compare(block, Predicate::Eq, rounding, two);
        let sign_bit = self.dx.i32(0x8000_0000);
        let zero_sign = self.select(block, down, sign_bit, zero);
        let sign = self.select(block, cancel, zero_sign, sign);
        self.normalized_term(block, words, bigger, 62, 63, sign)
    }

    // MODE is shifted for half results so bits 1:0 and bit 5 always
    // describe the destination rounding direction and denormal control.
    fn finish_product(&mut self, block: usize, term: Term, mode: Value, format: Format) -> Value {
        let [lo, hi] = term.words;
        let fraction = format.fraction_bits();
        let drop = 31 - fraction - 3;
        let zero = self.dx.i32(0);
        let one = self.dx.i32(1);
        let shift = self.dx.i32(drop);
        let mask = self.dx.i32((1 << drop) - 1);
        let kept = self.bin(block, BinOp::LShr, hi, shift);
        let (exponent, sign) = match format {
            Format::Single => (term.exponent, term.sign),
            Format::Half => {
                let bias_delta = self.dx.i32(127 - 15);
                let sixteen = self.dx.i32(16);
                (
                    self.bin(block, BinOp::Sub, term.exponent, bias_delta),
                    self.bin(block, BinOp::LShr, term.sign, sixteen),
                )
            }
        };
        let bottom = self.bin(block, BinOp::And, hi, mask);
        let bottom = self.bin(block, BinOp::Or, bottom, lo);
        let lost = self.compare(block, Predicate::Ne, bottom, zero);
        let lost = self.zext(block, lost);
        let sig = self.bin(block, BinOp::Or, kept, lost);
        let exp = self.pick(block, Predicate::Sgt, exponent, one);
        let distance = self.bin(block, BinOp::Sub, exp, exponent);
        let aligned = self.align32(block, sig, distance);
        let packed = self.pack_finite(block, aligned, exp, sign, mode, format);
        // With output flushing the card tests tininess after rounding to the destination precision in
        // an unbounded exponent range. At the normal boundary
        // this differs from rounding to the coarser subnormal quantum first.
        let keep_out = self.mode_flag(block, mode, 0x20);
        let tiny = self.compare(block, Predicate::Slt, exponent, one);
        let flush_out = self.logic_xor_true(block, keep_out);
        let flush = self.both(block, flush_out, tiny);
        let three = self.dx.i32(3);
        let rounding = self.bin(block, BinOp::And, mode, three);
        let nearest = self.compare(block, Predicate::Eq, rounding, zero);
        let away = self.rounds_away32(block, sign, rounding);
        let halfway = self.dx.i32((1 << (fraction + 4)) - 4);
        let last = self.dx.i32((1 << (fraction + 4)) - 8);
        let round_near = self.compare(block, Predicate::Uge, sig, halfway);
        let round_up = self.compare(block, Predicate::Ugt, sig, last);
        let near = self.both(block, nearest, round_near);
        let directed = self.both(block, away, round_up);
        let carry = self.either(block, near, directed);
        let edge = self.compare(block, Predicate::Eq, exponent, zero);
        let survives = self.both(block, edge, carry);
        let minimum = self.dx.i32(1 << fraction);
        let magnitude = self.select(block, survives, minimum, zero);
        let flushed = self.bin(block, BinOp::Or, magnitude, sign);
        self.select(block, flush, flushed, packed)
    }

    fn product_term(&mut self, block: usize, a: Value, b: Value, top: u32) -> Term {
        let mask = self.dx.i32(0x7fff_ffff);
        let ax = self.bin(block, BinOp::And, a, mask);
        let bx = self.bin(block, BinOp::And, b, mask);
        let sign_bit = self.dx.i32(0x8000_0000);
        let signs = self.bin(block, BinOp::Xor, a, b);
        let sign = self.bin(block, BinOp::And, signs, sign_bit);
        let (ae, av) = self.parts32(block, ax);
        let (be, bv) = self.parts32(block, bx);
        let e = self.bin(block, BinOp::Add, ae, be);
        let bias = self.dx.i32(127);
        let e = self.bin(block, BinOp::Sub, e, bias);
        let words = [self.bin(block, BinOp::Mul, av, bv), self.mul_hi(block, av, bv, false)];
        self.normalized_term(block, words, e, 46, top, sign)
    }

    // For a binary32 FMA the product is exact in binary64. Recover the low
    // part of the addition with TwoSum so a rounded binary64 midpoint
    // can still be rounded directly to the guest format.
    fn wide_fma32(&mut self, block: usize, args: [Value; 3]) -> Value {
        let double = self.dx.m.ty(Type::Double);
        let word = self.dx.t.i32;
        let [a, b, c] = args.map(|v| {
            let x = self.as_float(block, v);
            self.body.push(block, Instruction::Cast(Cast::FpExt, x, double), Some(double))
        });
        let mut op = |op, a, b| self.body.push(block, Instruction::Binary(op, a, b), Some(double));
        let product = op(BinOp::Mul, a, b);
        let sum = op(BinOp::Add, product, c);
        // Knuth TwoSum gives sum + err equal to the exact result for finite inputs.
        // Products of two finite f32s fit in the binary64 exponent and significand.
        let z = op(BinOp::Sub, sum, product);
        let v = op(BinOp::Sub, sum, z);
        let p_err = op(BinOp::Sub, product, v);
        let c_err = op(BinOp::Sub, c, z);
        let err = op(BinOp::Add, p_err, c_err);
        self.body.precise(err);
        let pair = self.dx.m.ty(Type::Struct(Some("dx.types.splitdouble".into()), vec![word, word]));
        let split = self.dx.op("dx.op.splitDouble.f64", pair, &[double], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(split, 102, &[sum]);
        let words = self.body.push(block, call, Some(pair));
        let [lo, hi] = [0, 1].map(|i| self.body.push(block, Instruction::ExtractValue(words, vec![i]), Some(word)));
        let zero = self.dx.i32(0);
        let zero_f = self.fconst(0);
        let zero_d = self.body.push(block, Instruction::Cast(Cast::FpExt, zero_f, double), Some(double));
        let flag = self.dx.t.i1;
        let positive = self.body.push(block, Instruction::Compare(Predicate::FOgt, err, zero_d), Some(flag));
        let negative = self.body.push(block, Instruction::Compare(Predicate::FOlt, err, zero_d), Some(flag));
        let exact = self.body.push(block, Instruction::Compare(Predicate::FOeq, err, zero_d), Some(flag));
        let neg = self.compare(block, Predicate::Slt, hi, zero);
        let away = self.body.push(block, Instruction::Select(neg, negative, positive), Some(flag));
        // Keep the high 23 fraction bits. At an exact binary64 midpoint the
        // residual decides which way to round, or parity decides an exact tie.
        let mask = self.dx.i32(0xfffff);
        let top = self.bin(block, BinOp::And, hi, mask);
        let k3 = self.dx.i32(3);
        let top = self.bin(block, BinOp::Shl, top, k3);
        let k29 = self.dx.i32(29);
        let bottom = self.bin(block, BinOp::LShr, lo, k29);
        let fraction = self.bin(block, BinOp::Or, top, bottom);
        let odd = self.low_bit(block, fraction, true);
        let odd_tie = self.both(block, exact, odd);
        let tie_up = self.either(block, odd_tie, away);
        let mask = self.dx.i32(0x1fffffff);
        let tail = self.bin(block, BinOp::And, lo, mask);
        let half = self.dx.i32(1 << 28);
        let tie = self.compare(block, Predicate::Eq, tail, half);
        let greater = self.compare(block, Predicate::Ugt, tail, half);
        let tie = self.both(block, tie, tie_up);
        let up = self.either(block, tie, greater);
        let up = self.zext(block, up);
        let frac = self.bin(block, BinOp::Add, fraction, up);
        let abs = self.dx.i32(0x7fffffff);
        let mag = self.bin(block, BinOp::And, hi, abs);
        let k20 = self.dx.i32(20);
        let exp = self.bin(block, BinOp::LShr, mag, k20);
        // 1023 - 127 converts the biased exponent. At guest exponent zero,
        // only a rounding carry into the smallest normal survives flushing.
        let bias = self.dx.i32(896);
        let field = self.bin(block, BinOp::Sub, exp, bias);
        let k23 = self.dx.i32(23);
        let field = self.bin(block, BinOp::Shl, field, k23);
        let normal = self.bin(block, BinOp::Add, field, frac);
        let normal_exp = self.compare(block, Predicate::Ugt, exp, bias);
        let boundary = self.compare(block, Predicate::Eq, exp, bias);
        let min = self.dx.i32(1 << 23);
        let carry = self.compare(block, Predicate::Eq, frac, min);
        let survives = self.both(block, boundary, carry);
        let tiny = self.select(block, survives, min, zero);
        let bits = self.select(block, normal_exp, normal, tiny);
        let max = self.dx.i32(1150);
        let overflow = self.compare(block, Predicate::Ugt, exp, max);
        let inf = self.dx.i32(0x7f800000);
        let bits = self.select(block, overflow, inf, bits);
        let sign = self.dx.i32(0x80000000);
        let sign = self.bin(block, BinOp::And, hi, sign);
        let bits = self.bin(block, BinOp::Or, sign, bits);
        let unordered = self.body.push(block, Instruction::Compare(Predicate::FUno, sum, sum), Some(flag));
        let invalid = self.dx.i32(0xffc00000);
        let bits = self.select(block, unordered, invalid, bits);
        self.card_nan(block, bits, &args, true)
    }

    /// Inputs have already undergone source selection, sign modifiers and source flushing.
    pub(super) fn fused_product(&mut self, block: usize, [a, b, c]: [Value; 3], mode: Value, format: Format) -> Value {
        if self.em.is_cs
            && format == Format::Single
            && crate::hlsl::float64_arith::host_f64()
            && self.known(mode).is_some_and(|m| m & 0x33 == 0)
        {
            return self.wide_fma32(block, [a, b, c]);
        }
        let (zero, mask, sign_bit, infinity) =
            (self.dx.i32(0), self.dx.i32(0x7fff_ffff), self.dx.i32(0x8000_0000), self.dx.i32(0x7f80_0000));
        let product = self.product_term(block, a, b, 62);
        let sign = product.sign;
        let cx = self.bin(block, BinOp::And, c, mask);
        let (ce, cv) = self.parts32(block, cx);
        let cs = self.bin(block, BinOp::And, c, sign_bit);
        let addend = self.normalized_term(block, [cv, zero], ce, 23, 62, cs);
        let dest_mode = if format == Format::Half {
            let two = self.dx.i32(2);
            self.bin(block, BinOp::LShr, mode, two)
        } else {
            mode
        };
        let sum = self.accumulate_terms(block, product, addend, dest_mode);
        let finite = self.finish_product(block, sum, dest_mode, format);
        let ax = self.bin(block, BinOp::And, a, mask);
        let bx = self.bin(block, BinOp::And, b, mask);
        let ai = self.compare(block, Predicate::Eq, ax, infinity);
        let bi = self.compare(block, Predicate::Eq, bx, infinity);
        let infinite = self.either(block, ai, bi);
        let inf = self.bin(block, BinOp::Or, sign, infinity);
        let r = self.select(block, infinite, inf, finite);
        let ci = self.compare(block, Predicate::Eq, cx, infinity);
        let r = self.select(block, ci, c, r);
        let both_inf = self.both(block, infinite, ci);
        let opposite = self.compare(block, Predicate::Ne, sign, cs);
        let cancel = self.both(block, both_inf, opposite);
        let invalid = self.dx.i32(0xffc0_0000);
        let r = self.select(block, cancel, invalid, r);
        // Specials still carry their binary32 encoding, including the source
        // NaN payload. The half caller narrows only these exceptional values.
        self.card_nan(block, r, &[a, b, c], true)
    }

    pub(super) fn product32(&mut self, block: usize, a: Value, b: Value, addend: Option<Value>, mode: Value) -> Value {
        if let Some(c) = addend {
            return self.fused_product(block, [a, b, c], mode, Format::Single);
        }
        let (zero, mask, infinity) = (self.dx.i32(0), self.dx.i32(0x7fff_ffff), self.dx.i32(0x7f80_0000));
        if self.known(mode).is_some_and(|m| m & 0x33 == 0) {
            let (x, y) = (self.as_float(block, a), self.as_float(block, b));
            let p = self.exact(block, BinOp::Mul, x, y);
            let bits = self.as_bits(block, p);
            let bits = self.flush_word32(block, bits, mode, 0x20);
            return self.card_nan(block, bits, &[a, b], false);
        }
        let product = self.product_term(block, a, b, 63);
        let inf = self.bin(block, BinOp::Or, product.sign, infinity);
        let finite = self.finish_product(block, product, mode, Format::Single);
        let ax = self.bin(block, BinOp::And, a, mask);
        let bx = self.bin(block, BinOp::And, b, mask);
        let ai = self.compare(block, Predicate::Eq, ax, infinity);
        let bi = self.compare(block, Predicate::Eq, bx, infinity);
        let infinite = self.either(block, ai, bi);
        let invalid = self.dx.i32(0xffc0_0000);
        let r = self.select(block, infinite, inf, finite);
        let az = self.compare(block, Predicate::Eq, ax, zero);
        let bz = self.compare(block, Predicate::Eq, bx, zero);
        let empty = self.either(block, az, bz);
        let bad = self.both(block, infinite, empty);
        let r = self.select(block, bad, invalid, r);
        self.card_nan(block, r, &[a, b], false)
    }

    pub(super) fn product_instruction32(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let name = ins.mnemonic.as_str();
        let mode = self.mode(block, 0xc0);
        let legacy_fused = matches!(name, "v_fma_legacy_f32" | "v_fmac_legacy_f32");
        let mode = if legacy_fused {
            // These two GFX10.3 instructions always flush f32 inputs and results.
            let keep = self.dx.i32(!0x30);
            self.bin(block, BinOp::And, mode, keep)
        } else {
            mode
        };
        let source = |l: &mut Self, i| -> Result<Value, String> {
            let x = l.fm(block, ins, i)?;
            let x = l.as_bits(block, x);
            Ok(l.flush_word32(block, x, mode, 0x10))
        };
        let mut a = source(self, 0)?;
        let mut b = source(self, 1)?;
        let mut skip = None;
        if legacy_fused || name == "v_mul_legacy_f32" {
            let mask = self.dx.i32(0x7fff_ffff);
            let ax = self.bin(block, BinOp::And, a, mask);
            let bx = self.bin(block, BinOp::And, b, mask);
            let zero = self.dx.i32(0);
            let az = self.compare(block, Predicate::Eq, ax, zero);
            let bz = self.compare(block, Predicate::Eq, bx, zero);
            let empty = self.either(block, az, bz);
            let one = self.dx.i32(1.0f32.to_bits());
            a = self.select(block, empty, zero, a);
            b = self.select(block, empty, one, b);
            if !legacy_fused {
                skip = Some(empty);
            }
        }
        let acc = match name {
            "v_fma_f32" | "v_fma_legacy_f32" => Some(source(self, 2)?),
            "v_fmac_f32" | "v_fmac_legacy_f32" => {
                let old = self.read(block, &ins.dst[0])?;
                Some(self.flush_word32(block, old, mode, 0x10))
            }
            "v_fmaak_f32" | "v_fmamk_f32" => {
                let literal = self.dx.i32(*ins.raw.last().ok_or("direct: missing FMA literal")?);
                let mut literal = self.flush_word32(block, literal, mode, 0x10);
                if name == "v_fmamk_f32" {
                    std::mem::swap(&mut b, &mut literal);
                }
                Some(literal)
            }
            _ => None,
        };
        let mut bits = self.product32(block, a, b, acc, mode);
        if let Some(empty) = skip {
            let zero = self.dx.i32(0);
            bits = self.select(block, empty, zero, bits);
        }
        let value = self.as_float(block, bits);
        let result = self.fres_mode(block, ins, value, mode);
        self.write_vector(block, &ins.dst[0], result)?;
        Ok(block)
    }
}
