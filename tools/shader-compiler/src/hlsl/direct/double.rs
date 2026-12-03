//! The f64 instructions of compute programs (`float64_arith`, `float64`):
//! `v_add_f64` and `v_cvt_f32_f64`, bit for bit what `tb_f64_add` and
//! `tb_f64_to_f32` give under MODE. A register pair becomes one 64-bit
//! integer, which DXIL has, where the HLSL keeps it in `uint2` and `uint4`.
//! A host with doubles adds natively where MODE rounds as it does
//! (`tb_f64_add_native`, `float64_arith::with_host_f64`).
//!
//! The soft add keeps each significand 10 bits up a 64-bit word and jams
//! the bits an alignment shifts out into the lowest bit. The guard bit and
//! everything below it then decide the rounding as the HLSL's 128 bits do:
//! a shift that loses bits leaves the larger operand's leading bit where it
//! was, give or take one.
use super::Lowering;
use crate::hlsl::float64_arith::{host_f64, native_add_mode};
use crate::rdna2::{Enc, Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Cast, Instruction, Predicate, Type, Value};

/// The sign bit, a NaN's quiet bit, the fraction field, the smallest normal,
/// the infinity pattern and the invalid result.
const SIGN: u64 = 1 << 63;
const QUIET: u64 = 1 << 51;
const FRACTION: u64 = (1 << 52) - 1;
const MIN_NORMAL: u64 = 1 << 52;
const INFINITY: u64 = 0x7ff0_0000_0000_0000;
const INVALID: u64 = 0xfff8_0000_0000_0000;

/// Whether the direct path lowers f64 instruction `m`.
pub(super) fn ported(m: &str) -> bool {
    matches!(m, "v_add_f64" | "v_cvt_f32_f64")
}

/// One unpacked f64 operand (`tb_f64_unpack`, without normalising a
/// denormal): the value is `significand * 2^(exponent - 52)`.
struct Unpacked {
    sign: Value,
    significand: Value,
    exponent: Value,
    nan: Value,
    infinite: Value,
    zero: Value,
}

impl Lowering<'_, '_> {
    /// `v_add_f64` (`lower_f64_arith`) and `v_cvt_f32_f64` (`lower_f64`).
    pub(super) fn double(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let Some(Opnd::Vgpr(dst)) = ins.dst.first().copied() else {
            return Err(format!("direct: {m} destination not ported"));
        };
        if !matches!(ins.enc, Enc::Vop1 | Enc::Vop3) || ins.aux.sdwa.is_some() || !ins.is_complete() {
            return Err(format!("direct: {m} encoding not ported"));
        }
        let mode = self.mode(block, 0xc0);
        if m == "v_cvt_f32_f64" {
            // A VGPR pair or an even SGPR pair, without modifiers.
            let plain =
                ins.enc == Enc::Vop1 || (ins.raw.len() == 2 && ins.raw[0] & 0xff00 == 0 && ins.raw[1] >> 27 == 0);
            let source = ins.src.first().copied();
            if !plain || !matches!(source, Some(Opnd::Vgpr(0..=254)) | Some(Opnd::Sgpr(0..=104))) {
                return Err("direct: v_cvt_f32_f64 operand or modifiers not ported".into());
            }
            if matches!(source, Some(Opnd::Sgpr(n)) if n % 2 != 0) {
                return Err("direct: v_cvt_f32_f64 from an odd SGPR not ported".into());
            }
            let x = self.f64_source(block, &ins.src[0], false, false)?;
            let value = self.f64_to_f32(block, x, mode);
            self.write_vector(block, &Opnd::Vgpr(dst), value)?;
            return Ok(block);
        }
        let high = dst.checked_add(1).ok_or("direct: VGPR pair past v255")?;
        let (abs, neg) = if ins.enc == Enc::Vop3 { (ins.aux.mask & 7, (ins.aux.mask >> 3) & 7) } else { (0, 0) };
        if ins.enc == Enc::Vop3 && (ins.aux.imm != 0 || crate::rdna2::low_word(ins.aux.imm2) != 0) {
            return Err("direct: v_add_f64 clamp or output modifier not ported".into());
        }
        let a = self.f64_source(block, &ins.src[0], abs & 1 != 0, neg & 1 != 0)?;
        let b = self.f64_source(block, &ins.src[1], abs & 2 != 0, neg & 2 != 0)?;
        let sum = if host_f64() && native_add_mode(&self.em.insns) {
            self.native_add(block, a, b, mode)
        } else {
            self.soft_add(block, a, b, mode)
        };
        let (low, upper) = self.halves(block, sum);
        self.write_vector(block, &Opnd::Vgpr(dst), low)?;
        self.write_vector(block, &Opnd::Vgpr(high), upper)?;
        Ok(block)
    }

    /// An f64 source as one 64-bit integer (`read_f64_src`): a literal is
    /// the high word, an inline float its f64 bits.
    fn f64_source(&mut self, block: usize, o: &Opnd, abs: bool, neg: bool) -> Result<Value, String> {
        let (low, mut high) = match *o {
            Opnd::Literal(bits) => (self.dx.i32(0), self.dx.i32(bits)),
            Opnd::Vgpr(u8::MAX) => return Err("direct: VGPR pair past v255".into()),
            Opnd::Sgpr(_)
            | Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => self.pair64(block, o, false)?,
        };
        if abs {
            let k = self.dx.i32(0x7fff_ffff);
            high = self.bin(block, BinOp::And, high, k);
        }
        if neg {
            let k = self.dx.i32(0x8000_0000);
            high = self.bin(block, BinOp::Xor, high, k);
        }
        Ok(self.wide(block, low, high))
    }

    fn k64(&mut self, value: u64) -> Value {
        let i64 = self.dx.t.i64;
        self.dx.int(i64, value.cast_signed())
    }

    fn b64(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        self.dx.uses_int64();
        let i64 = self.dx.t.i64;
        self.body.push(block, Instruction::Binary(op, a, b), Some(i64))
    }

    fn c64(&mut self, block: usize, predicate: Predicate, a: Value, b: Value) -> Value {
        let i1 = self.dx.t.i1;
        self.body.push(block, Instruction::Compare(predicate, a, b), Some(i1))
    }

    fn s64(&mut self, block: usize, condition: Value, yes: Value, no: Value) -> Value {
        match self.known(condition) {
            Some(1) => return yes,
            Some(0) => return no,
            _ if yes == no => return yes,
            _ => {}
        }
        let i64 = self.dx.t.i64;
        self.body.push(block, Instruction::Select(condition, yes, no), Some(i64))
    }

    fn widen(&mut self, block: usize, x: Value) -> Value {
        let i64 = self.dx.t.i64;
        self.body.push(block, Instruction::Cast(Cast::ZExt, x, i64), Some(i64))
    }

    fn narrow64(&mut self, block: usize, x: Value) -> Value {
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::Cast(Cast::Trunc, x, i32), Some(i32))
    }

    /// Two words as one 64-bit integer.
    pub(super) fn wide(&mut self, block: usize, low: Value, high: Value) -> Value {
        let (low, high) = (self.widen(block, low), self.widen(block, high));
        let k32 = self.k64(32);
        let high = self.b64(block, BinOp::Shl, high, k32);
        self.b64(block, BinOp::Or, high, low)
    }

    /// A 64-bit integer's two words.
    fn halves(&mut self, block: usize, x: Value) -> (Value, Value) {
        let low = self.narrow64(block, x);
        let k32 = self.k64(32);
        let high = self.b64(block, BinOp::LShr, x, k32);
        (low, self.narrow64(block, high))
    }

    /// `x & mask != 0`.
    fn any64(&mut self, block: usize, x: Value, mask: u64) -> Value {
        let (k, zero) = (self.k64(mask), self.k64(0));
        let bits = self.b64(block, BinOp::And, x, k);
        self.c64(block, Predicate::Ne, bits, zero)
    }

    /// `x >> s` with the bits shifted out jammed into the lowest bit, for
    /// `s` in 0..=63 (`tb_u128_shr_sticky`).
    fn shr_sticky(&mut self, block: usize, x: Value, s: Value) -> Value {
        let (one, zero) = (self.k64(1), self.k64(0));
        let top = self.b64(block, BinOp::Shl, one, s);
        let mask = self.b64(block, BinOp::Sub, top, one);
        let lost = self.b64(block, BinOp::And, x, mask);
        let sticky = self.c64(block, Predicate::Ne, lost, zero);
        let sticky = self.s64(block, sticky, one, zero);
        let kept = self.b64(block, BinOp::LShr, x, s);
        self.b64(block, BinOp::Or, kept, sticky)
    }

    /// A 32-bit shift as a 64-bit amount, at most 63; a negative one, in a
    /// lane whose result is not chosen, is 63 too.
    fn amount(&mut self, block: usize, x: Value) -> Value {
        let k63 = self.dx.i32(63);
        let far = self.compare(block, Predicate::Ugt, x, k63);
        let x = self.select(block, far, k63, x);
        self.widen(block, x)
    }

    /// The position of `x`'s highest set bit, -1 for 0.
    fn lead64(&mut self, block: usize, x: Value) -> Value {
        let (low, high) = self.halves(block, x);
        let (in_low, in_high) = (self.first_bit_high(block, low), self.first_bit_high(block, high));
        let k32 = self.dx.i32(32);
        let up = self.bin(block, BinOp::Add, in_high, k32);
        let zero = self.dx.i32(0);
        let upper = self.compare(block, Predicate::Ne, high, zero);
        self.select(block, upper, up, in_low)
    }

    fn unpack(&mut self, block: usize, x: Value, flush_in: Value) -> Unpacked {
        let sign_mask = self.k64(SIGN);
        let sign = self.b64(block, BinOp::And, x, sign_mask);
        let k52 = self.k64(52);
        let shifted = self.b64(block, BinOp::LShr, x, k52);
        let biased = self.narrow64(block, shifted);
        let k7ff = self.dx.i32(0x7ff);
        let biased = self.bin(block, BinOp::And, biased, k7ff);
        let fraction_mask = self.k64(FRACTION);
        let fraction = self.b64(block, BinOp::And, x, fraction_mask);
        let zero64 = self.k64(0);
        let empty = self.c64(block, Predicate::Eq, fraction, zero64);
        let top = self.compare(block, Predicate::Eq, biased, k7ff);
        let full = self.logic_not(block, empty);
        let nan = self.both(block, top, full);
        let infinite = self.both(block, top, empty);
        let zero = self.dx.i32(0);
        let denormal = self.compare(block, Predicate::Eq, biased, zero);
        let gone = self.either(block, empty, flush_in);
        let zero = self.both(block, denormal, gone);
        let implicit = self.k64(MIN_NORMAL);
        let normal = self.b64(block, BinOp::Or, fraction, implicit);
        let significand = self.s64(block, denormal, fraction, normal);
        let one = self.dx.i32(1);
        let at_least_one = self.select(block, denormal, one, biased);
        let bias = self.dx.i32(1023);
        let exponent = self.bin(block, BinOp::Sub, at_least_one, bias);
        Unpacked { sign, significand, exponent, nan, infinite, zero }
    }

    /// `!x` of an `i1`.
    fn logic_not(&mut self, block: usize, x: Value) -> Value {
        let i1 = self.dx.t.i1;
        let yes = self.dx.int(i1, 1);
        self.logic_xor(block, x, yes)
    }

    /// `tb_f64_qnan`: a NaN operand, quieted under MODE.IEEE.
    fn quieted(&mut self, block: usize, x: Value, ieee: Value) -> Value {
        let quiet = self.k64(QUIET);
        let set = self.b64(block, BinOp::Or, x, quiet);
        self.s64(block, ieee, set, x)
    }

    /// `tb_f64_out`: a denormal flushed to its sign unless MODE keeps f64
    /// output denormals.
    fn denormal_out(&mut self, block: usize, x: Value, keep_out: Value) -> Value {
        let exponent = self.any64(block, x, INFINITY);
        let kept = self.either(block, exponent, keep_out);
        let sign = self.k64(SIGN);
        let signed = self.b64(block, BinOp::And, x, sign);
        self.s64(block, kept, x, signed)
    }

    /// MODE's flags for f64: round mode, input and output denormals, IEEE.
    fn f64_mode(&mut self, block: usize, mode: Value) -> (Value, Value, Value, Value) {
        let (two, three, zero) = (self.dx.i32(2), self.dx.i32(3), self.dx.i32(0));
        let shifted = self.bin(block, BinOp::LShr, mode, two);
        let rmode = self.bin(block, BinOp::And, shifted, three);
        let bit = |l: &mut Self, mask: u32| {
            let k = l.dx.i32(mask);
            let v = l.bin(block, BinOp::And, mode, k);
            l.compare(block, Predicate::Ne, v, zero)
        };
        let keep_in = bit(self, 0x40);
        let flush_in = self.logic_not(block, keep_in);
        let keep_out = bit(self, 0x80);
        let ieee = bit(self, 0x200);
        (rmode, flush_in, keep_out, ieee)
    }

    /// `tb_f64_add`.
    fn soft_add(&mut self, block: usize, a: Value, b: Value, mode: Value) -> Value {
        let (rmode, flush_in, keep_out, ieee) = self.f64_mode(block, mode);
        let x = self.unpack(block, a, flush_in);
        let y = self.unpack(block, b, flush_in);
        let general = self.add_finite(block, &x, &y, rmode, keep_out);
        // The special operands, from the last rule tb_f64_add checks to the first.
        let mut r = general;
        let out_a = self.denormal_out(block, a, keep_out);
        r = self.s64(block, y.zero, out_a, r);
        let out_b = self.denormal_out(block, b, keep_out);
        r = self.s64(block, x.zero, out_b, r);
        let same_sign = self.c64(block, Predicate::Eq, x.sign, y.sign);
        let rounding_zero = self.signed_zero(block, rmode);
        let both_zero_value = self.s64(block, same_sign, x.sign, rounding_zero);
        let both_zero = self.both(block, x.zero, y.zero);
        r = self.s64(block, both_zero, both_zero_value, r);
        r = self.s64(block, y.infinite, b, r);
        r = self.s64(block, x.infinite, a, r);
        let invalid = self.k64(INVALID);
        let infinities = self.s64(block, same_sign, a, invalid);
        let both_infinite = self.both(block, x.infinite, y.infinite);
        r = self.s64(block, both_infinite, infinities, r);
        let quiet_b = self.quieted(block, b, ieee);
        r = self.s64(block, y.nan, quiet_b, r);
        let quiet_a = self.quieted(block, a, ieee);
        self.s64(block, x.nan, quiet_a, r)
    }

    /// An exact zero's sign: negative only when rounding toward -inf.
    fn signed_zero(&mut self, block: usize, rmode: Value) -> Value {
        let two = self.dx.i32(2);
        let down = self.compare(block, Predicate::Eq, rmode, two);
        let (negative, positive) = (self.k64(SIGN), self.k64(0));
        self.s64(block, down, negative, positive)
    }

    /// `tb_f64_add_sub_128` and `tb_f64_norm128` of two finite nonzero
    /// operands.
    fn add_finite(&mut self, block: usize, x: &Unpacked, y: &Unpacked, rmode: Value, keep_out: Value) -> Value {
        let ten = self.k64(10);
        let ma = self.b64(block, BinOp::Shl, x.significand, ten);
        let mb = self.b64(block, BinOp::Shl, y.significand, ten);
        let a_first = self.compare(block, Predicate::Sge, x.exponent, y.exponent);
        let high_exponent = self.select(block, a_first, x.exponent, y.exponent);
        let low_exponent = self.select(block, a_first, y.exponent, x.exponent);
        let big = self.s64(block, a_first, ma, mb);
        let small = self.s64(block, a_first, mb, ma);
        let big_sign = self.s64(block, a_first, x.sign, y.sign);
        let small_sign = self.s64(block, a_first, y.sign, x.sign);
        let distance = self.bin(block, BinOp::Sub, high_exponent, low_exponent);
        let distance = self.amount(block, distance);
        let small = self.shr_sticky(block, small, distance);
        let same = self.c64(block, Predicate::Eq, big_sign, small_sign);
        let sum = self.b64(block, BinOp::Add, big, small);
        let big_ahead = self.c64(block, Predicate::Uge, big, small);
        let forward = self.b64(block, BinOp::Sub, big, small);
        let backward = self.b64(block, BinOp::Sub, small, big);
        let difference = self.s64(block, big_ahead, forward, backward);
        let magnitude = self.s64(block, same, sum, difference);
        let difference_sign = self.s64(block, big_ahead, big_sign, small_sign);
        let sign = self.s64(block, same, big_sign, difference_sign);
        let rounded = self.norm64(block, sign, high_exponent, magnitude, rmode, keep_out);
        let zero64 = self.k64(0);
        let cancelled = self.c64(block, Predicate::Eq, magnitude, zero64);
        let zero = self.signed_zero(block, rmode);
        self.s64(block, cancelled, zero, rounded)
    }

    /// `tb_f64_norm128`: `m * 2^(exponent - 62)` rounded once under MODE,
    /// for a nonzero `m`.
    fn norm64(&mut self, block: usize, sign: Value, exponent: Value, m: Value, rmode: Value, keep_out: Value) -> Value {
        let lead = self.lead64(block, m);
        let k62 = self.dx.i32(62);
        let above = self.bin(block, BinOp::Sub, lead, k62);
        let e = self.bin(block, BinOp::Add, exponent, above);
        // The leading bit to bit 63.
        let k63 = self.dx.i32(63);
        let up = self.bin(block, BinOp::Sub, k63, lead);
        let up = self.bin(block, BinOp::And, up, k63);
        let up = self.widen(block, up);
        let n = self.b64(block, BinOp::Shl, m, up);
        let zero64 = self.k64(0);
        let negative = self.c64(block, Predicate::Ne, sign, zero64);
        let (zero, one, two) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(2));
        let nearest = self.compare(block, Predicate::Eq, rmode, zero);
        let toward_plus = self.compare(block, Predicate::Eq, rmode, one);
        let toward_minus = self.compare(block, Predicate::Eq, rmode, two);
        let positive = self.logic_not(block, negative);
        let plus = self.both(block, toward_plus, positive);
        let minus = self.both(block, toward_minus, negative);
        let away = self.either(block, plus, minus);
        // Below the normal range: flushed, or shifted to the denormal exponent.
        let min_exponent = self.dx.i32((-1022i32).cast_unsigned());
        let tiny = self.compare(block, Predicate::Slt, e, min_exponent);
        let flushed = self.tiny_flushed(block, n, e, sign, nearest, away);
        let below = self.bin(block, BinOp::Sub, min_exponent, e);
        let below = self.amount(block, below);
        let denormal = self.shr_sticky(block, n, below);
        let n = self.s64(block, tiny, denormal, n);
        let e = self.select(block, tiny, min_exponent, e);
        let k11 = self.k64(11);
        let top = self.b64(block, BinOp::LShr, n, k11);
        let guard = self.any64(block, n, 0x400);
        let sticky = self.any64(block, n, 0x3ff);
        let odd = self.any64(block, top, 1);
        let tie_break = self.either(block, sticky, odd);
        let nearest_up = self.both(block, guard, tie_break);
        let inexact = self.either(block, guard, sticky);
        let directed_up = self.both(block, away, inexact);
        let round_up = self.s64_bit(block, nearest, nearest_up, directed_up);
        let one64 = self.k64(1);
        let bump = self.s64(block, round_up, one64, zero64);
        let top = self.b64(block, BinOp::Add, top, bump);
        let carry_limit = self.k64(1 << 53);
        let carried = self.c64(block, Predicate::Eq, top, carry_limit);
        let halved = self.b64(block, BinOp::LShr, top, one64);
        let top = self.s64(block, carried, halved, top);
        let raised = self.bin(block, BinOp::Add, e, one);
        let e = self.select(block, carried, raised, e);
        // Overflow, a denormal result, or the packed normal.
        let max_exponent = self.dx.i32(1023);
        let overflow = self.compare(block, Predicate::Sgt, e, max_exponent);
        let to_infinity = self.either(block, nearest, away);
        let (infinity, largest) = (self.k64(INFINITY), self.k64(INFINITY - 1));
        let huge = self.s64(block, to_infinity, infinity, largest);
        let huge = self.b64(block, BinOp::Or, sign, huge);
        let implicit = self.any64(block, top, MIN_NORMAL);
        let biased = self.bin(block, BinOp::Add, e, max_exponent);
        let biased = self.widen(block, biased);
        let k52 = self.k64(52);
        let field = self.b64(block, BinOp::Shl, biased, k52);
        let fraction_mask = self.k64(FRACTION);
        let fraction = self.b64(block, BinOp::And, top, fraction_mask);
        let packed = self.b64(block, BinOp::Or, field, fraction);
        let at_minimum = self.compare(block, Predicate::Eq, e, min_exponent);
        let no_implicit = self.logic_not(block, implicit);
        let subnormal = self.both(block, at_minimum, no_implicit);
        let packed = self.s64(block, subnormal, top, packed);
        let packed = self.b64(block, BinOp::Or, sign, packed);
        let r = self.s64(block, overflow, huge, packed);
        let flush = self.logic_not(block, keep_out);
        let flushing = self.both(block, tiny, flush);
        self.s64(block, flushing, flushed, r)
    }

    /// `c ? a : b` on `i1`s.
    fn s64_bit(&mut self, block: usize, c: Value, a: Value, b: Value) -> Value {
        match self.known(c) {
            Some(1) => return a,
            Some(0) => return b,
            _ => {}
        }
        let i1 = self.dx.t.i1;
        self.body.push(block, Instruction::Select(c, a, b), Some(i1))
    }

    /// A result below 2^-1022 with output denormals off: a signed zero, or
    /// the smallest normal when it rounds up to it at full precision
    /// (tininess after rounding).
    fn tiny_flushed(&mut self, block: usize, n: Value, e: Value, sign: Value, nearest: Value, away: Value) -> Value {
        let k11 = self.k64(11);
        let top = self.b64(block, BinOp::LShr, n, k11);
        let ones = self.k64((1 << 53) - 1);
        let full = self.c64(block, Predicate::Eq, top, ones);
        let guard = self.any64(block, n, 0x400);
        let sticky = self.any64(block, n, 0x3ff);
        let inexact = self.either(block, guard, sticky);
        let directed = self.both(block, away, inexact);
        let up = self.s64_bit(block, nearest, guard, directed);
        let just_below = self.dx.i32((-1023i32).cast_unsigned());
        let edge = self.compare(block, Predicate::Eq, e, just_below);
        let edge = self.both(block, edge, full);
        let survives = self.both(block, edge, up);
        let minimum = self.k64(MIN_NORMAL);
        let smallest = self.b64(block, BinOp::Or, sign, minimum);
        self.s64(block, survives, smallest, sign)
    }

    /// `tb_f64_add_native`: the host's add, with the card's NaN results.
    fn native_add(&mut self, block: usize, a: Value, b: Value, mode: Value) -> Value {
        let (.., ieee) = self.f64_mode(block, mode);
        let (i32, double) = (self.dx.t.i32, self.dx.m.ty(Type::Double));
        let make = self.dx.op("dx.op.makeDouble.f64", double, &[i32, i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let mut operands = Vec::new();
        for x in [a, b] {
            let (low, high) = self.halves(block, x);
            let call = self.dx.call(make, 101, &[low, high]);
            operands.push(self.body.push(block, call, Some(double)));
        }
        let sum = self.body.push(block, Instruction::Binary(BinOp::Add, operands[0], operands[1]), Some(double));
        self.body.precise(sum);
        let pair = self.dx.m.ty(Type::Struct(Some("dx.types.splitdouble".into()), vec![i32, i32]));
        let split = self.dx.op("dx.op.splitDouble.f64", pair, &[double], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(split, 102, &[sum]);
        let words = self.body.push(block, call, Some(pair));
        let low = self.body.push(block, Instruction::ExtractValue(words, vec![0]), Some(i32));
        let high = self.body.push(block, Instruction::ExtractValue(words, vec![1]), Some(i32));
        self.dx.uses_doubles();
        let mut r = self.wide(block, low, high);
        let magnitude_mask = self.k64(!SIGN);
        let infinity = self.k64(INFINITY);
        let ma = self.b64(block, BinOp::And, a, magnitude_mask);
        let mb = self.b64(block, BinOp::And, b, magnitude_mask);
        let na = self.c64(block, Predicate::Ugt, ma, infinity);
        let nb = self.c64(block, Predicate::Ugt, mb, infinity);
        let ia = self.c64(block, Predicate::Eq, ma, infinity);
        let ib = self.c64(block, Predicate::Eq, mb, infinity);
        let differ = self.c64(block, Predicate::Ne, a, b);
        let both = self.both(block, ia, ib);
        let opposed = self.both(block, both, differ);
        let invalid = self.k64(INVALID);
        r = self.s64(block, opposed, invalid, r);
        let quiet_b = self.quieted(block, b, ieee);
        r = self.s64(block, nb, quiet_b, r);
        let quiet_a = self.quieted(block, a, ieee);
        self.s64(block, na, quiet_a, r)
    }

    /// `tb_round_up`: whether dropping the low `s` bits (1..=63) of the
    /// magnitude `x` rounds it up under f32 round mode `rmode`.
    fn drops_up(&mut self, block: usize, x: Value, s: Value, rmode: Value, negative: Value) -> Value {
        let (one, zero64) = (self.k64(1), self.k64(0));
        let top = self.b64(block, BinOp::Shl, one, s);
        let mask = self.b64(block, BinOp::Sub, top, one);
        let lost = self.b64(block, BinOp::And, x, mask);
        let below = self.b64(block, BinOp::Sub, s, one);
        let half = self.b64(block, BinOp::Shl, one, below);
        let kept = self.b64(block, BinOp::LShr, x, s);
        let odd = self.any64(block, kept, 1);
        let over = self.c64(block, Predicate::Ugt, lost, half);
        let tie = self.c64(block, Predicate::Eq, lost, half);
        let even_up = self.both(block, tie, odd);
        let nearest_up = self.either(block, over, even_up);
        let (zero, one32, three) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(3));
        let plus = self.compare(block, Predicate::Eq, rmode, one32);
        let directed_up = self.logic_xor(block, plus, negative);
        let nearest = self.compare(block, Predicate::Eq, rmode, zero);
        let up = self.s64_bit(block, nearest, nearest_up, directed_up);
        let nonzero = self.c64(block, Predicate::Ne, lost, zero64);
        let truncating = self.compare(block, Predicate::Eq, rmode, three);
        let rounding = self.logic_not(block, truncating);
        let rounding = self.both(block, nonzero, rounding);
        self.both(block, rounding, up)
    }

    /// `tb_f64_to_f32`.
    fn f64_to_f32(&mut self, block: usize, x: Value, mode: Value) -> Value {
        let (_, high) = self.halves(block, x);
        let sign_bit = self.dx.i32(0x8000_0000);
        let sign = self.bin(block, BinOp::And, high, sign_bit);
        let zero = self.dx.i32(0);
        let negative = self.compare(block, Predicate::Ne, sign, zero);
        let (k20, k7ff) = (self.dx.i32(20), self.dx.i32(0x7ff));
        let shifted = self.bin(block, BinOp::LShr, high, k20);
        let biased = self.bin(block, BinOp::And, shifted, k7ff);
        let fraction_mask = self.k64(FRACTION);
        let fraction = self.b64(block, BinOp::And, x, fraction_mask);
        let zero64 = self.k64(0);
        let empty = self.c64(block, Predicate::Eq, fraction, zero64);
        let three = self.dx.i32(3);
        let rmode = self.bin(block, BinOp::And, mode, three);
        let k = |l: &mut Self, mask: u32| {
            let k = l.dx.i32(mask);
            let v = l.bin(block, BinOp::And, mode, k);
            l.compare(block, Predicate::Eq, v, zero)
        };
        let flush_in = k(self, 0x40);
        let flush_out = k(self, 0x20);
        let one = self.dx.i32(1);
        let plus = self.compare(block, Predicate::Eq, rmode, one);
        let two = self.dx.i32(2);
        let minus = self.compare(block, Predicate::Eq, rmode, two);
        let nearest = self.compare(block, Predicate::Eq, rmode, zero);
        let positive = self.logic_not(block, negative);
        let plus = self.both(block, plus, positive);
        let minus = self.both(block, minus, negative);
        let away = self.either(block, plus, minus);
        let to_infinity = self.either(block, nearest, away);
        let denormal = self.compare(block, Predicate::Eq, biased, zero);
        let implicit = self.k64(MIN_NORMAL);
        let normal = self.b64(block, BinOp::Or, fraction, implicit);
        let s = self.s64(block, denormal, fraction, normal);
        let at_least_one = self.select(block, denormal, one, biased);
        let bias = self.dx.i32(1023);
        let e = self.bin(block, BinOp::Sub, at_least_one, bias);
        // In the f32 normal range.
        let k29 = self.k64(29);
        let kept = self.b64(block, BinOp::LShr, s, k29);
        let kept = self.narrow64(block, kept);
        let up = self.drops_up(block, s, k29, rmode, negative);
        let bump = self.zext(block, up);
        let kept = self.bin(block, BinOp::Add, kept, bump);
        let limit = self.dx.i32(0x100_0000);
        let carried = self.compare(block, Predicate::Uge, kept, limit);
        let halved = self.bin(block, BinOp::LShr, kept, one);
        let kept_final = self.select(block, carried, halved, kept);
        let raised = self.bin(block, BinOp::Add, e, one);
        let e_final = self.select(block, carried, raised, e);
        let k127 = self.dx.i32(127);
        let overflow = self.compare(block, Predicate::Sgt, e_final, k127);
        let (infinity, largest) = (self.dx.i32(0x7f80_0000), self.dx.i32(0x7f7f_ffff));
        let huge = self.select(block, to_infinity, infinity, largest);
        let huge = self.bin(block, BinOp::Or, sign, huge);
        let biased32 = self.bin(block, BinOp::Add, e_final, k127);
        let k23 = self.dx.i32(23);
        let field = self.bin(block, BinOp::Shl, biased32, k23);
        let k7fffff = self.dx.i32(0x7f_ffff);
        let mantissa = self.bin(block, BinOp::And, kept_final, k7fffff);
        let packed = self.bin(block, BinOp::Or, field, mantissa);
        let packed = self.bin(block, BinOp::Or, sign, packed);
        let in_range = self.select(block, overflow, huge, packed);
        // Below it: flushed (tininess after rounding), or an f32 denormal.
        let just_below = self.dx.i32((-127i32).cast_unsigned());
        let edge = self.compare(block, Predicate::Eq, e, just_below);
        let not_denormal = self.logic_not(block, denormal);
        let edge = self.both(block, edge, not_denormal);
        let edge = self.both(block, edge, up);
        let full = self.dx.i32(0xff_ffff);
        let unrounded = self.b64(block, BinOp::LShr, s, k29);
        let unrounded = self.narrow64(block, unrounded);
        let all_ones = self.compare(block, Predicate::Eq, unrounded, full);
        let carry = self.both(block, edge, all_ones);
        let smallest = self.dx.i32(0x80_0000);
        let survivor = self.select(block, carry, smallest, zero);
        let flushed = self.bin(block, BinOp::Or, sign, survivor);
        let k97 = self.dx.i32((-97i32).cast_unsigned());
        let shift = self.bin(block, BinOp::Sub, k97, e);
        let shift = self.amount(block, shift);
        let small = self.b64(block, BinOp::LShr, s, shift);
        let small = self.narrow64(block, small);
        let up_small = self.drops_up(block, s, shift, rmode, negative);
        let bump_small = self.zext(block, up_small);
        let small = self.bin(block, BinOp::Add, small, bump_small);
        let small = self.bin(block, BinOp::Or, sign, small);
        let below_value = self.select(block, flush_out, flushed, small);
        let k126 = self.dx.i32((-126i32).cast_unsigned());
        let normal_range = self.compare(block, Predicate::Sge, e, k126);
        let finite = self.select(block, normal_range, in_range, below_value);
        // Zero, infinity and NaN.
        let gone = self.either(block, empty, flush_in);
        let is_zero = self.both(block, denormal, gone);
        let finite = self.select(block, is_zero, sign, finite);
        let nan_bits = self.b64(block, BinOp::LShr, fraction, k29);
        let nan_bits = self.narrow64(block, nan_bits);
        let quiet = self.dx.i32(0x7fc0_0000);
        let nan_bits = self.bin(block, BinOp::Or, quiet, nan_bits);
        let special = self.select(block, empty, infinity, nan_bits);
        let special = self.bin(block, BinOp::Or, sign, special);
        let top = self.compare(block, Predicate::Eq, biased, k7ff);
        self.select(block, top, special, finite)
    }
}
