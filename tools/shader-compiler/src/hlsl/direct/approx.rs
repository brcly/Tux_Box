//! The instructions RDNA 2 specifies only to a precision bound: `v_rcp_f32`,
//! `v_rsq_f32`, `v_sqrt_f32`, `v_log_f32`, `v_exp_f32`, `v_sin_f32` and
//! `v_cos_f32`. A host's own intrinsics can miss that bound (measured: on an
//! NVIDIA card thousands of words beyond it), so each is computed here to
//! within one unit of the exact result, as the card's are (`tools/native_rdna2/
//! check_direct.py --family approx`, `rdna2_float.within`). Sine and cosine are
//! held to the card's absolute bound of 2^-22, with the exact value's sign.
//!
//! Special values follow the card: these forms flush f32 denormal sources and
//! results whatever MODE says (`v_sin_f32` excepted, which follows MODE bit 4),
//! a NaN source comes back as it is (`card_nan`), and an invalid operation gives
//! 0xffc00000. The refinements use multiply-adds the drivers fuse, and plain
//! IEEE operations, never fast ones, so that no host can reassociate them.
use super::Lowering;
use super::float::op;
use tuxbox_dxil::module::{BinOp, Cast, Instruction, Predicate, Value};

/// 1/ln 2 in two parts, the second the f32 rounding error of the first.
const LOG2E_HI: f64 = std::f64::consts::LOG2_E;
/// Taylor coefficients of 2^f, ln2^k / k!, for k = 1 to 8.
const EXP2: [f64; 8] = [
    std::f64::consts::LN_2,
    0.240_226_506_959_100_7,
    0.055_504_108_664_821_58,
    0.009_618_129_107_628_477,
    0.001_333_355_814_642_844_3,
    0.000_154_035_303_933_816_06,
    1.525_273_380_405_984e-5,
    1.321_548_679_014_430_7e-6,
];
/// sin(2 pi t) and cos(2 pi t) as polynomials in t: the odd and even Taylor
/// coefficients (2 pi)^k / k! with their signs, for |t| <= 1/8.
const SIN: [f64; 6] = [
    std::f64::consts::TAU,
    -41.341_702_240_399_755,
    81.605_249_276_075_04,
    -76.705_859_753_061_36,
    42.058_693_944_897_65,
    -15.094_642_576_822_991,
];
const COS: [f64; 6] = [
    1.0,
    -19.739_208_802_178_716,
    64.939_394_022_668_3,
    -85.456_817_206_693_71,
    60.244_641_371_876_66,
    -26.426_256_783_374_39,
];

impl Lowering<'_, '_> {
    fn f(&mut self, value: f64) -> Value {
        #[allow(clippy::cast_possible_truncation)]
        let x = value as f32;
        self.fconst(x.to_bits())
    }

    /// An IEEE operation without fast-math flags, not marked `precise`, so
    /// that a multiply-add feeding it may still be fused.
    fn ieee(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        let f32 = self.dx.t.f32;
        self.body.push(block, Instruction::Binary(op, a, b), Some(f32))
    }

    fn fma(&mut self, block: usize, a: Value, b: Value, c: Value) -> Value {
        self.tertiary(block, op::FMAD, a, b, c)
    }

    fn neg(&mut self, block: usize, x: Value) -> Value {
        let bits = self.as_bits(block, x);
        let sign = self.dx.i32(0x8000_0000);
        let flipped = self.bin(block, BinOp::Xor, bits, sign);
        self.as_float(block, flipped)
    }

    /// The biased exponent field of an f32.
    fn exponent_field(&mut self, block: usize, x: Value) -> Value {
        let bits = self.as_bits(block, x);
        let (c23, cff) = (self.dx.i32(23), self.dx.i32(0xff));
        let e = self.bin(block, BinOp::LShr, bits, c23);
        self.bin(block, BinOp::And, e, cff)
    }

    /// Whether `x` is a normal finite f32.
    fn normal(&mut self, block: usize, x: Value) -> Value {
        let e = self.exponent_field(block, x);
        let (one, max) = (self.dx.i32(1), self.dx.i32(254));
        let low = self.bin(block, BinOp::Sub, e, one);
        let span = self.bin(block, BinOp::Sub, max, one);
        self.compare(block, Predicate::Ule, low, span)
    }

    /// `x` with a denormal read as a zero of its sign.
    fn flushed(&mut self, block: usize, x: Value) -> Value {
        let e = self.exponent_field(block, x);
        let zero = self.dx.i32(0);
        let tiny = self.compare(block, Predicate::Eq, e, zero);
        let bits = self.as_bits(block, x);
        let sign = self.dx.i32(0x8000_0000);
        let signed = self.bin(block, BinOp::And, bits, sign);
        let signed = self.as_float(block, signed);
        self.select_float(block, tiny, signed, x)
    }

    /// The card's NaN for a one-source form, and denormal results flushed.
    fn finish(&mut self, block: usize, r: Value, source: Value) -> Value {
        let r = self.flushed(block, r);
        let (bits, src) = (self.as_bits(block, r), self.as_bits(block, source));
        let fixed = self.card_nan(block, bits, &[src], false);
        self.as_float(block, fixed)
    }

    /// `v_rcp_f32`: the host's reciprocal and one Newton step.
    pub(super) fn rcp_f32(&mut self, block: usize, a: Value) -> Value {
        let a = self.flushed(block, a);
        let one = self.f(1.0);
        let r0 = self.fast(block, BinOp::SDiv, one, a);
        let minus_a = self.neg(block, a);
        let e = self.fma(block, minus_a, r0, one);
        let r1 = self.fma(block, r0, e, r0);
        let ok = self.normal(block, r0);
        let r = self.select_float(block, ok, r1, r0);
        self.finish(block, r, a)
    }

    /// `v_sqrt_f32`: the host's root and one Newton step on its residual.
    pub(super) fn sqrt_f32(&mut self, block: usize, a: Value) -> Value {
        let a = self.flushed(block, a);
        let s0 = self.unary(block, op::SQRT, a);
        let minus = self.neg(block, s0);
        let residual = self.fma(block, minus, s0, a);
        let half = self.f(0.5);
        let step = self.fast(block, BinOp::SDiv, half, s0);
        let s1 = self.fma(block, residual, step, s0);
        let (ok_a, ok_s) = (self.normal(block, a), self.normal(block, s0));
        let ok = self.both(block, ok_a, ok_s);
        let r = self.select_float(block, ok, s1, s0);
        self.finish(block, r, a)
    }

    /// `v_rsq_f32`: the host's reciprocal root and one Newton step.
    pub(super) fn rsq_f32(&mut self, block: usize, a: Value) -> Value {
        let a = self.flushed(block, a);
        let y0 = self.unary(block, op::RSQRT, a);
        let q = self.ieee(block, BinOp::Mul, a, y0);
        let minus_q = self.neg(block, q);
        let one = self.f(1.0);
        let e = self.fma(block, minus_q, y0, one);
        let half = self.f(0.5);
        let hy = self.ieee(block, BinOp::Mul, y0, half);
        let y1 = self.fma(block, hy, e, y0);
        let (ok_a, ok_y) = (self.normal(block, a), self.normal(block, y0));
        let ok = self.both(block, ok_a, ok_y);
        let r = self.select_float(block, ok, y1, y0);
        self.finish(block, r, a)
    }

    /// `v_log_f32`: log2 of a normal source as e + log2(m), m in [sqrt 1/2,
    /// sqrt 2), log(m) = 2 atanh((m - 1) / (m + 1)) with the quotient's error
    /// carried, times 1/ln 2 in two parts, summed with the error kept.
    pub(super) fn log_f32(&mut self, block: usize, a: Value) -> Value {
        let a = self.flushed(block, a);
        let bits = self.as_bits(block, a);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        // The exponent and the significand, folded about sqrt 2.
        let e = self.exponent_field(block, a);
        let fraction_mask = k(self, 0x007f_ffff);
        let fraction = self.bin(block, BinOp::And, bits, fraction_mask);
        let one_bits = k(self, 0x3f80_0000);
        let m_bits = self.bin(block, BinOp::Or, fraction, one_bits);
        let root2 = k(self, 0x3fb5_04f3);
        let high = self.compare(block, Predicate::Ugt, m_bits, root2);
        let half_bits = k(self, 0x3f00_0000);
        let folded = self.bin(block, BinOp::Or, fraction, half_bits);
        let m_bits = self.select(block, high, folded, m_bits);
        let m = self.as_float(block, m_bits);
        let bias = k(self, 127);
        let unbiased = self.bin(block, BinOp::Sub, e, bias);
        let one = k(self, 1);
        let bumped = self.bin(block, BinOp::Add, unbiased, one);
        let n = self.select(block, high, bumped, unbiased);
        let f32 = self.dx.t.f32;
        let n = self.body.push(block, Instruction::Cast(tuxbox_dxil::module::Cast::SiToFp, n, f32), Some(f32));
        // f = m - 1 exactly; den = 2 + f with its rounding error; s = f / den with its error.
        let (one_f, two) = (self.f(1.0), self.f(2.0));
        let f = self.ieee(block, BinOp::Sub, m, one_f);
        let den = self.ieee(block, BinOp::Add, two, f);
        let back = self.ieee(block, BinOp::Sub, den, two);
        let den_lo = self.ieee(block, BinOp::Sub, f, back);
        let s = self.ieee(block, BinOp::SDiv, f, den);
        let minus_s = self.neg(block, s);
        let residual = self.fma(block, minus_s, den, f);
        let s_den_lo = self.ieee(block, BinOp::Mul, s, den_lo);
        let residual = self.ieee(block, BinOp::Sub, residual, s_den_lo);
        let s_lo = self.ieee(block, BinOp::SDiv, residual, den);
        // log(m) = 2s + 2 s_lo + 2 s^3 (1/3 + s^2 (1/5 + s^2 (1/7 + s^2 (1/9 + s^2 / 11)))).
        let s2 = self.ieee(block, BinOp::Mul, s, s);
        let mut p = self.f(1.0 / 11.0);
        for c in [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0] {
            let c = self.f(c);
            p = self.fma(block, p, s2, c);
        }
        let s3 = self.ieee(block, BinOp::Mul, s2, s);
        let two_s3 = self.ieee(block, BinOp::Mul, s3, two);
        let tail = self.ieee(block, BinOp::Mul, two_s3, p);
        let two_s = self.ieee(block, BinOp::Mul, s, two);
        let two_s_lo = self.ieee(block, BinOp::Mul, s_lo, two);
        let lo = self.ieee(block, BinOp::Add, two_s_lo, tail);
        // Times 1/ln 2: the high product with its exact error, then the rest.
        let c_hi = self.f(LOG2E_HI);
        #[allow(clippy::cast_possible_truncation)]
        let c_lo = self.f(LOG2E_HI - f64::from(LOG2E_HI as f32));
        let hi = self.ieee(block, BinOp::Mul, two_s, c_hi);
        let minus_hi = self.neg(block, hi);
        let hi_err = self.fma(block, two_s, c_hi, minus_hi);
        let a1 = self.ieee(block, BinOp::Mul, two_s, c_lo);
        let a2 = self.ieee(block, BinOp::Mul, lo, c_hi);
        let rest = self.ieee(block, BinOp::Add, a1, a2);
        let rest = self.ieee(block, BinOp::Add, hi_err, rest);
        // n + hi + rest, the first sum's error kept (|n| >= |hi| where n is not 0).
        let sum = self.ieee(block, BinOp::Add, n, hi);
        let gone = self.ieee(block, BinOp::Sub, n, sum);
        let carry = self.ieee(block, BinOp::Add, gone, hi);
        let small = self.ieee(block, BinOp::Add, carry, rest);
        let r = self.ieee(block, BinOp::Add, sum, small);
        // Zero, negative, infinite and NaN sources.
        let host = self.unary(block, op::LOG, a);
        let ok = self.normal(block, a);
        let zero = k(self, 0);
        let positive = self.compare(block, Predicate::Sgt, bits, zero);
        let ok = self.both(block, ok, positive);
        let r = self.select_float(block, ok, r, host);
        let minus_inf = self.fconst(0xff80_0000);
        let magnitude_mask = k(self, 0x7fff_ffff);
        let magnitude = self.bin(block, BinOp::And, bits, magnitude_mask);
        let is_zero = self.compare(block, Predicate::Eq, magnitude, zero);
        let r = self.select_float(block, is_zero, minus_inf, r);
        let nan = self.fconst(0xffc0_0000);
        let negative = self.compare(block, Predicate::Slt, bits, zero);
        let not_zero = self.logic_xor_true(block, is_zero);
        let invalid = self.both(block, negative, not_zero);
        let r = self.select_float(block, invalid, nan, r);
        self.finish(block, r, a)
    }

    /// `v_exp_f32`: 2^x as 2^n 2^f, n = round(x), f = x - n exactly, 2^f by
    /// its Taylor polynomial with the leading term kept apart, scaled by 2^n
    /// in two exact steps.
    pub(super) fn exp_f32(&mut self, block: usize, a: Value, narrow_to_half: bool) -> Value {
        let a = self.flushed(block, a);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        // Past these every result is an infinity or a flushed zero.
        let (top, bottom) = (self.f(129.0), self.f(-151.0));
        let above = self.compare(block, Predicate::FOge, a, top);
        let below = self.compare(block, Predicate::FOle, a, bottom);
        let clamped_high = self.select_float(block, above, top, a);
        let x = self.select_float(block, below, bottom, clamped_high);
        let n = self.unary(block, op::ROUND_NE, x);
        let f = self.ieee(block, BinOp::Sub, x, n);
        // q = c2 + f (c3 + ... c8); t = f (c1_lo + f q); y = f c1_hi + t; p = 1 + y.
        let mut q = self.f(EXP2[7]);
        for &c in EXP2[1..7].iter().rev() {
            let c = self.f(c);
            q = self.fma(block, q, f, c);
        }
        let c1_hi = self.f(EXP2[0]);
        #[allow(clippy::cast_possible_truncation)]
        let c1_lo = self.f(EXP2[0] - f64::from(EXP2[0] as f32));
        let inner = self.fma(block, f, q, c1_lo);
        let t = self.ieee(block, BinOp::Mul, f, inner);
        let y = self.fma(block, f, c1_hi, t);
        let one = self.f(1.0);
        // With a half destination, retain the direction of the rounding error
        // at a midpoint. The power-of-two scaling below preserves it.
        let p = if narrow_to_half { self.fma_half(block, one, one, y) } else { self.ieee(block, BinOp::Add, one, y) };
        // 2^n in two factors, each a representable power of two.
        let i32 = self.dx.t.i32;
        let n_int = self.body.push(block, Instruction::Cast(tuxbox_dxil::module::Cast::FpToSi, n, i32), Some(i32));
        let one_i = k(self, 1);
        let n1 = self.bin(block, BinOp::AShr, n_int, one_i);
        let n2 = self.bin(block, BinOp::Sub, n_int, n1);
        let (bias, c23) = (k(self, 127), k(self, 23));
        let mut r = p;
        for part in [n1, n2] {
            let e = self.bin(block, BinOp::Add, part, bias);
            let e = self.bin(block, BinOp::Shl, e, c23);
            let scale = self.as_float(block, e);
            r = self.ieee(block, BinOp::Mul, r, scale);
        }
        // Infinite and NaN sources.
        let host = self.unary(block, op::EXP, a);
        let finite = self.normal(block, a);
        let bits = self.as_bits(block, a);
        let magnitude_mask = k(self, 0x7fff_ffff);
        let magnitude = self.bin(block, BinOp::And, bits, magnitude_mask);
        let zero = k(self, 0);
        let is_zero = self.compare(block, Predicate::Eq, magnitude, zero);
        let ok = self.either(block, finite, is_zero);
        let r = self.select_float(block, ok, r, host);
        self.finish(block, r, a)
    }

    /// A subnormal angle is an integer number of 2^-149 turns. In those units
    /// sin(2πx) rounds like 2πx. Scale before doing arithmetic so host FTZ
    /// cannot erase the input, then apply the GPU's separate input/output flags.
    pub(super) fn sine_tiny_input(&mut self, block: usize, a: Value, ordinary: Value) -> Value {
        let bits = self.as_bits(block, a);
        let fraction_mask = self.dx.i32(0x007f_ffff);
        let fraction = self.bin(block, BinOp::And, bits, fraction_mask);
        let units = self.cast(block, Cast::UiToFp, fraction, true);
        let tau = self.f(SIN[0]);
        let product = self.ieee(block, BinOp::Mul, units, tau);
        let rounded = self.unary(block, op::ROUND_NE, product);
        let subnormal = self.cast(block, Cast::FpToUi, rounded, false);
        let min_normal = self.f(8388608.0);
        let normal = self.compare(block, Predicate::FOge, product, min_normal);
        let product_bits = self.as_bits(block, product);
        let scale = self.dx.i32(149 << 23);
        let scaled = self.bin(block, BinOp::Sub, product_bits, scale);
        let magnitude = self.select(block, normal, scaled, subnormal);
        let mode = self.mode(block, 0xc0);
        let zero = self.dx.i32(0);
        let keep_in = self.dx.i32(0x10);
        let keep_out = self.dx.i32(0x20);
        let input = self.bin(block, BinOp::And, mode, keep_in);
        let output = self.bin(block, BinOp::And, mode, keep_out);
        let input = self.compare(block, Predicate::Ne, input, zero);
        let output = self.compare(block, Predicate::Ne, output, zero);
        let is_normal = self.compare(block, Predicate::Ugt, magnitude, fraction_mask);
        let output = self.either(block, output, is_normal);
        let keep = self.both(block, input, output);
        let magnitude = self.select(block, keep, magnitude, zero);
        let sign_mask = self.dx.i32(0x8000_0000);
        let sign = self.bin(block, BinOp::And, bits, sign_mask);
        let signed = self.bin(block, BinOp::Or, sign, magnitude);
        let value = self.as_float(block, signed);
        let exp_mask = self.dx.i32(0x7f80_0000);
        let exp = self.bin(block, BinOp::And, bits, exp_mask);
        let tiny = self.compare(block, Predicate::Eq, exp, zero);
        self.select_float(block, tiny, value, ordinary)
    }

    /// sin(2 pi t) for |t| <= 1/8.
    fn sin_poly(&mut self, block: usize, t: Value) -> Value {
        let t2 = self.ieee(block, BinOp::Mul, t, t);
        let mut p = self.f(SIN[5]);
        for &c in SIN[1..5].iter().rev() {
            let c = self.f(c);
            p = self.fma(block, p, t2, c);
        }
        let t3 = self.ieee(block, BinOp::Mul, t2, t);
        let lead = self.f(SIN[0]);
        let first = self.ieee(block, BinOp::Mul, t, lead);
        self.fma(block, t3, p, first)
    }

    /// cos(2 pi t) for |t| <= 1/8.
    fn cos_poly(&mut self, block: usize, t: Value) -> Value {
        let t2 = self.ieee(block, BinOp::Mul, t, t);
        let mut p = self.f(COS[5]);
        for &c in COS[1..5].iter().rev() {
            let c = self.f(c);
            p = self.fma(block, p, t2, c);
        }
        let one = self.f(1.0);
        self.fma(block, t2, p, one)
    }

    /// `v_sin_f32` (`sine`) and `v_cos_f32` of an angle in turns: whole turns
    /// off exactly, then the octant, each part of a quarter turn by the sine
    /// or cosine polynomial, so that the card's exact values come out exact.
    pub(super) fn trig_f32(&mut self, block: usize, a: Value, sine: bool) -> Value {
        let turns = self.unary(block, op::ROUND_NE, a);
        let t = self.ieee(block, BinOp::Sub, a, turns);
        let magnitude = self.unary(block, op::FABS, t);
        let (quarter, half, eighth) = (self.f(0.25), self.f(0.5), self.f(0.125));
        // Past a quarter turn, the mirror image: sin keeps its sign, cos changes it.
        let past = self.compare(block, Predicate::FOgt, magnitude, quarter);
        let mirrored = self.ieee(block, BinOp::Sub, half, magnitude);
        let u = self.select_float(block, past, mirrored, magnitude);
        let near = self.compare(block, Predicate::FOle, u, eighth);
        let rest = self.ieee(block, BinOp::Sub, quarter, u);
        let (direct, other) = if sine {
            (self.sin_poly(block, u), self.cos_poly(block, rest))
        } else {
            (self.cos_poly(block, u), self.sin_poly(block, rest))
        };
        let v = self.select_float(block, near, direct, other);
        let r = if sine {
            // The sign of t.
            let tb = self.as_bits(block, t);
            let sign = self.dx.i32(0x8000_0000);
            let s = self.bin(block, BinOp::And, tb, sign);
            let vb = self.as_bits(block, v);
            let signed = self.bin(block, BinOp::Or, vb, s);
            // At either exact half turn the card returns +0, even when
            // round-to-nearest reduced a positive angle to a negative half.
            let half_turn = self.compare(block, Predicate::FOeq, magnitude, half);
            let zero = self.f(0.0);
            let signed = self.as_float(block, signed);
            self.select_float(block, half_turn, zero, signed)
        } else {
            let negated = self.neg(block, v);
            self.select_float(block, past, negated, v)
        };
        // An infinite source is invalid; a NaN comes back as it is.
        let (rb, ab) = (self.as_bits(block, r), self.as_bits(block, a));
        let fixed = self.card_nan(block, rb, &[ab], false);
        let fixed = self.as_float(block, fixed);
        if sine { fixed } else { self.flushed(block, fixed) }
    }
}
