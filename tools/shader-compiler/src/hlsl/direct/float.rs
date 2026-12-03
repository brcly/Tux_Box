//! Vector f32 instructions. Core arithmetic uses RDNA2 MODE for rounding,
//! denormals and NaN handling. The approximate instructions have separate
//! bounds checked against the native GPU.
use super::Lowering;
use super::ir::Reg;
use crate::hlsl::{Emitter, const_f32_bits};
use crate::rdna2::{Enc, Insn};
use tuxbox_dxil::module::{Attr, BinOp, Cast, Constant, Instruction, Predicate, Value};

/// The f32 operations ported, by mnemonic.
pub(super) fn ported(m: &str) -> bool {
    matches!(
        m,
        "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_min_f32"
            | "v_max_f32"
            | "v_fmac_f32"
            | "v_fmamk_f32"
            | "v_fmaak_f32"
            | "v_mac_f32"
            | "v_madmk_f32"
            | "v_madak_f32"
            | "v_fma_f32"
            | "v_mad_f32"
            | "v_min3_f32"
            | "v_max3_f32"
            | "v_cvt_f32_i32"
            | "v_cvt_f32_u32"
            | "v_cvt_off_f32_i4"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
            | "v_fract_f32"
            | "v_trunc_f32"
            | "v_ceil_f32"
            | "v_rndne_f32"
            | "v_floor_f32"
            | "v_exp_f32"
            | "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_sin_f32"
            | "v_cos_f32"
            | "v_cvt_u32_f32"
            | "v_cvt_i32_f32"
            | "v_cvt_flr_i32_f32"
            | "v_cvt_f32_f16"
            | "v_cvt_f16_f32"
            | "v_cubema_f32"
            | "v_cubesc_f32"
            | "v_cubetc_f32"
            | "v_cubeid_f32"
            | "v_fma_mix_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_med3_f32"
            | "v_log_f32"
            | "v_ldexp_f32"
            | "v_mul_legacy_f32"
            | "v_fma_legacy_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_legacy_f32"
            | "v_mad_legacy_f32"
    )
}

/// DXIL opcodes of the float intrinsics the HLSL calls.
pub(super) mod op {
    pub(in crate::hlsl::direct) const FABS: u32 = 6;
    pub(in crate::hlsl::direct) const SATURATE: u32 = 7;
    pub(in crate::hlsl::direct) const EXP: u32 = 21;
    pub(in crate::hlsl::direct) const LOG: u32 = 23;
    pub(in crate::hlsl::direct) const SQRT: u32 = 24;
    pub(in crate::hlsl::direct) const RSQRT: u32 = 25;
    pub(in crate::hlsl::direct) const ROUND_NE: u32 = 26;
    pub(in crate::hlsl::direct) const ROUND_NI: u32 = 27;
    pub(in crate::hlsl::direct) const ROUND_PI: u32 = 28;
    pub(in crate::hlsl::direct) const ROUND_Z: u32 = 29;
    pub(in crate::hlsl::direct) const FMAX: u32 = 35;
    pub(in crate::hlsl::direct) const FMIN: u32 = 36;
    pub(in crate::hlsl::direct) const FMAD: u32 = 46;
}

impl Lowering<'_, '_> {
    /// An f32 constant by its bits.
    pub(super) fn fconst(&mut self, bits: u32) -> Value {
        let f32 = self.dx.t.f32;
        Value::Constant(self.dx.m.constant(Constant::Float(f32, u64::from(bits))))
    }

    /// The bits of an f32 constant, if `value` is one.
    fn known_float(&self, value: Value) -> Option<u32> {
        let Value::Constant(c) = value else { return None };
        let Constant::Float(ty, bits) = self.dx.m.constant_of(c) else { return None };
        if *ty == self.dx.t.f32 { u32::try_from(*bits).ok() } else { None }
    }

    /// `asfloat`.
    pub(super) fn as_float(&mut self, block: usize, bits: Value) -> Value {
        if let Some(x) = self.known(bits) {
            return self.fconst(x);
        }
        let f32 = self.dx.t.f32;
        self.body.push(block, Instruction::Cast(Cast::BitCast, bits, f32), Some(f32))
    }

    /// `asuint`.
    pub(super) fn as_bits(&mut self, block: usize, value: Value) -> Value {
        if let Some(x) = self.known_float(value) {
            return self.dx.i32(x);
        }
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::Cast(Cast::BitCast, value, i32), Some(i32))
    }

    /// A float operation with DXC's fast-math flags.
    pub(super) fn fast(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        let f32 = self.dx.t.f32;
        self.body.push(block, Instruction::FastBinary(op, a, b), Some(f32))
    }

    /// A float operation in `precise` code: what it depends on loses its
    /// fast-math flags too (`ir::Body::precise`).
    pub(super) fn exact(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        let f32 = self.dx.t.f32;
        let value = self.body.push(block, Instruction::Binary(op, a, b), Some(f32));
        self.body.precise(value);
        value
    }

    /// A float compare with DXC's fast-math flags.
    pub(super) fn fcompare(&mut self, block: usize, predicate: Predicate, a: Value, b: Value) -> Value {
        let i1 = self.dx.t.i1;
        self.body.push(block, Instruction::FastCompare(predicate, a, b), Some(i1))
    }

    pub(super) fn cast(&mut self, block: usize, op: Cast, value: Value, to_float: bool) -> Value {
        let ty = if to_float { self.dx.t.f32 } else { self.dx.t.i32 };
        self.body.push(block, Instruction::Cast(op, value, ty), Some(ty))
    }

    /// `dx.op.unary.f32` `opcode` of `x`.
    pub(super) fn unary(&mut self, block: usize, opcode: u32, x: Value) -> Value {
        let f32 = self.dx.t.f32;
        let f = self.dx.op("dx.op.unary.f32", f32, &[f32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, opcode, &[x]);
        self.body.push(block, call, Some(f32))
    }

    pub(super) fn binary(&mut self, block: usize, opcode: u32, a: Value, b: Value) -> Value {
        let f32 = self.dx.t.f32;
        let f = self.dx.op("dx.op.binary.f32", f32, &[f32, f32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, opcode, &[a, b]);
        self.body.push(block, call, Some(f32))
    }

    pub(super) fn tertiary(&mut self, block: usize, opcode: u32, a: Value, b: Value, c: Value) -> Value {
        let f32 = self.dx.t.f32;
        let f = self.dx.op("dx.op.tertiary.f32", f32, &[f32, f32, f32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, opcode, &[a, b, c]);
        self.body.push(block, call, Some(f32))
    }

    /// `-x`, as DXC writes it.
    pub(super) fn negate(&mut self, block: usize, x: Value) -> Value {
        let zero = self.fconst(0x8000_0000);
        self.fast(block, BinOp::Sub, zero, x)
    }

    /// Source `i` as a float with VOP3 abs and neg applied (`fm`). On the card
    /// they are operations on the sign bit, a NaN's included, so they are
    /// made on the bits: a float negation could be folded into the operation
    /// it feeds, which changes a NaN result.
    pub(super) fn fm(&mut self, block: usize, ins: &Insn, i: usize) -> Result<Value, String> {
        if let Some(bits) = Emitter::const_fm_bits(ins, i) {
            return Ok(self.fconst(bits));
        }
        let o = ins.src.get(i).ok_or("direct: missing float source")?;
        let mut bits = match const_f32_bits(o) {
            Some(bits) => self.dx.i32(bits),
            None => self.read(block, o)?,
        };
        let mask = if ins.enc == Enc::Vop3 { ins.aux.mask } else { 0 };
        if mask & (1 << i) != 0 {
            let k = self.dx.i32(0x7fff_ffff);
            bits = self.bin(block, BinOp::And, bits, k);
        }
        if mask & (8 << i) != 0 {
            let k = self.dx.i32(0x8000_0000);
            bits = self.bin(block, BinOp::Xor, bits, k);
        }
        Ok(self.as_float(block, bits))
    }

    /// Source 0's low half as an f32, with VOP3 abs and neg (`h16`): an inline
    /// float is its binary16 value.
    fn half_source(&mut self, block: usize, ins: &Insn) -> Result<Value, String> {
        if ins.enc == Enc::Vop3 && ins.raw.first().is_some_and(|w| w >> 26 == 0x35 && w & 0x7800 != 0) {
            return Err("direct: 16-bit operand select not ported".into());
        }
        let o = &ins.src[0];
        let (abs, neg) = (ins.enc == Enc::Vop3 && ins.aux.mask & 1 != 0, ins.enc == Enc::Vop3 && ins.aux.mask & 8 != 0);
        if let crate::rdna2::Opnd::ConstF32(v) = o {
            let mut bits = crate::hlsl::inline_half_value(*v).to_bits();
            bits = if abs { bits & 0x7fff_ffff } else { bits };
            return Ok(self.fconst(if neg { bits ^ 0x8000_0000 } else { bits }));
        }
        // abs and neg on the half's sign bit, a NaN's included (see `fm`).
        let bits = self.read(block, o)?;
        let mask = self.dx.i32(if abs { 0x7fff } else { 0xffff });
        let mut low = self.bin(block, BinOp::And, bits, mask);
        if neg {
            let k = self.dx.i32(0x8000);
            low = self.bin(block, BinOp::Xor, low, k);
        }
        let (f32, i32) = (self.dx.t.f32, self.dx.t.i32);
        let f = self.dx.op("dx.op.legacyF16ToF32", f32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 131, &[low]);
        Ok(self.body.push(block, call, Some(f32)))
    }

    /// The result's bits after VOP3 OMOD and clamp (`fres`).
    pub(super) fn fres(&mut self, block: usize, ins: &Insn, e: Value) -> Value {
        if ins.enc != Enc::Vop3 || (ins.aux.imm2 == 0 && ins.aux.imm == 0) {
            return self.as_bits(block, e);
        }
        let mode = self.mode(block, 0xc0);
        self.fres_mode(block, ins, e, mode)
    }

    pub(super) fn fres_mode(&mut self, block: usize, ins: &Insn, mut e: Value, mode: Value) -> Value {
        if ins.enc == Enc::Vop3 {
            e = match ins.aux.imm2 {
                1 => self.omod(block, e, 1, mode),
                2 => self.omod(block, e, 2, mode),
                3 => self.omod(block, e, -1, mode),
                _ => e,
            };
            if ins.aux.imm != 0 {
                let bits = self.as_bits(block, e);
                return self.clamp_word32(block, bits, mode);
            }
        }
        self.as_bits(block, e)
    }

    /// OMOD: `x` scaled by `2^k` through its exponent bits, as the card does
    /// it (`tools/native_rdna2/rdna2_float.scaled`, measured): a zero or
    /// denormal result becomes +0, a result scaled below the normal range
    /// flushes to its signed zero, and MODE bit 5 (f32 denormal results) or
    /// IEEE turns OMOD off.
    fn omod(&mut self, block: usize, x: Value, k: i32, mode: Value) -> Value {
        let b = self.as_bits(block, x);
        let (c23, c255, sign_mask) = (self.dx.i32(23), self.dx.i32(0xff), self.dx.i32(0x8000_0000));
        let e = self.bin(block, BinOp::LShr, b, c23);
        let e = self.bin(block, BinOp::And, e, c255);
        let sign = self.bin(block, BinOp::And, b, sign_mask);
        let kv = self.dx.i32(k.cast_unsigned());
        let n = self.bin(block, BinOp::Add, e, kv);
        let zero = self.dx.i32(0);
        // Last match wins, in reverse of the helper's early returns.
        let keep = self.dx.i32(0x807f_ffff);
        let kept = self.bin(block, BinOp::And, b, keep);
        let placed = self.bin(block, BinOp::Shl, n, c23);
        let mut r = self.bin(block, BinOp::Or, kept, placed);
        let inf = self.dx.i32(0x7f80_0000);
        let big = self.dx.i32(255);
        let over = self.compare(block, Predicate::Sge, n, big);
        let infinity = self.bin(block, BinOp::Or, sign, inf);
        let three = self.dx.i32(3);
        let rounding = self.bin(block, BinOp::And, mode, three);
        let nearest = self.compare(block, Predicate::Eq, rounding, zero);
        let away = self.rounds_away32(block, sign, rounding);
        let to_inf = self.either(block, nearest, away);
        let one = self.dx.i32(1);
        let largest = self.bin(block, BinOp::Sub, infinity, one);
        let overflow = self.select(block, to_inf, infinity, largest);
        r = self.select(block, over, overflow, r);
        let under = self.compare(block, Predicate::Sle, n, zero);
        r = self.select(block, under, sign, r);
        let e_zero = self.compare(block, Predicate::Eq, e, zero);
        r = self.select(block, e_zero, zero, r);
        let special = self.compare(block, Predicate::Eq, e, c255);
        r = self.select(block, special, b, r);
        let off_bits = self.dx.i32(0x220);
        let off = self.bin(block, BinOp::And, mode, off_bits);
        let off = self.compare(block, Predicate::Ne, off, zero);
        r = self.select(block, off, b, r);
        self.as_float(block, r)
    }

    /// MODE as the HLSL reads it for f32 helpers: the register when the
    /// program has one, else `fallback` (the HLSL writes `0xc0u` or `0u`).
    pub(super) fn mode(&mut self, block: usize, fallback: u32) -> Value {
        if self.em.regs.contains("tb_fp_mode") { self.body.read(Reg::Hw(0), block) } else { self.dx.i32(fallback) }
    }

    /// `tb_integer_to_f32`: an integer converted under MODE's rounding.
    fn integer_to_f32(&mut self, block: usize, bits: Value, signed: bool) -> Value {
        let zero = self.dx.i32(0);
        let negative = if signed {
            self.compare(block, Predicate::Slt, bits, zero)
        } else {
            let i1 = self.dx.t.i1;
            self.dx.int(i1, 0)
        };
        let minus = self.bin(block, BinOp::Sub, zero, bits);
        let magnitude = self.select(block, negative, minus, bits);
        let mode = self.mode(block, 0xc0);
        let three = self.dx.i32(3);
        let rounding = self.bin(block, BinOp::And, mode, three);
        // Nearest, or exactly representable.
        let float = self.cast(block, Cast::UiToFp, magnitude, true);
        let bits = self.as_bits(block, float);
        let sign = self.dx.i32(0x8000_0000);
        let sign = self.select(block, negative, sign, zero);
        let simple = self.bin(block, BinOp::Or, bits, sign);
        let simple = self.as_float(block, simple);
        // Directed rounding of a wider magnitude.
        let high = self.first_bit_high(block, magnitude);
        let twenty_three = self.dx.i32(23);
        let shift = self.bin(block, BinOp::Sub, high, twenty_three);
        let one = self.dx.i32(1);
        let top = self.masked(block, BinOp::Shl, one, shift);
        let discarded = self.bin(block, BinOp::Sub, top, one);
        let all = self.dx.i32(u32::MAX);
        let kept_mask = self.bin(block, BinOp::Xor, discarded, all);
        let kept = self.bin(block, BinOp::And, magnitude, kept_mask);
        let kept = self.cast(block, Cast::UiToFp, kept, true);
        let result = self.as_bits(block, kept);
        let lost = self.bin(block, BinOp::And, magnitude, discarded);
        let inexact = self.compare(block, Predicate::Ne, lost, zero);
        let (two, sign) = (self.dx.i32(2), self.dx.i32(0x8000_0000));
        let away = self.select(block, negative, two, one);
        let away = self.compare(block, Predicate::Eq, rounding, away);
        let up = self.both(block, inexact, away);
        let step = self.zext(block, up);
        let result = self.bin(block, BinOp::Add, result, step);
        let signed_bits = self.select(block, negative, sign, zero);
        let result = self.bin(block, BinOp::Or, result, signed_bits);
        let directed = self.as_float(block, result);
        let nearest = self.compare(block, Predicate::Eq, rounding, zero);
        let limit = self.dx.i32(0x0100_0000);
        let small = self.compare(block, Predicate::Ule, magnitude, limit);
        let plain = self.either(block, nearest, small);
        self.select_float(block, plain, simple, directed)
    }

    /// `value op (amount & 31)`, as DXC masks a shift.
    fn masked(&mut self, block: usize, op: BinOp, value: Value, amount: Value) -> Value {
        let mask = self.dx.i32(31);
        let amount = self.bin(block, BinOp::And, amount, mask);
        self.bin(block, op, value, amount)
    }

    /// HLSL `firstbithigh` of a `uint`: the bit number from the bottom, -1 for 0.
    pub(super) fn first_bit_high(&mut self, block: usize, value: Value) -> Value {
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.unaryBits.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 33, &[value]);
        let from_top = self.body.push(block, call, Some(i32));
        let thirty_one = self.dx.i32(31);
        let bit = self.bin(block, BinOp::Sub, thirty_one, from_top);
        let all = self.dx.i32(u32::MAX);
        let none = self.compare(block, Predicate::Eq, from_top, all);
        self.select(block, none, all, bit)
    }

    /// `condition ? yes : no` on floats.
    pub(super) fn select_float(&mut self, block: usize, condition: Value, yes: Value, no: Value) -> Value {
        match self.known(condition) {
            Some(1) => return yes,
            Some(0) => return no,
            _ if yes == no => return yes,
            _ => {}
        }
        let f32 = self.dx.t.f32;
        self.body.push(block, Instruction::Select(condition, yes, no), Some(f32))
    }

    /// Whether `bits` is a NaN (`tb_nan_bits`).
    fn nan_bits(&mut self, block: usize, bits: Value) -> Value {
        let (mask, inf) = (self.dx.i32(0x7fff_ffff), self.dx.i32(0x7f80_0000));
        let magnitude = self.bin(block, BinOp::And, bits, mask);
        self.compare(block, Predicate::Ugt, magnitude, inf)
    }

    /// `tb_cvt_u32_f32`: saturating, NaN to 0.
    fn cvt_u32(&mut self, block: usize, x: Value) -> Value {
        let zero_f = self.fconst(0);
        let positive = self.fcompare(block, Predicate::FOgt, x, zero_f);
        let bits = self.as_bits(block, x);
        let nan = self.nan_bits(block, bits);
        let i1 = self.dx.t.i1;
        let yes = self.dx.int(i1, 1);
        let number = self.logic_xor(block, nan, yes);
        let ok = self.both(block, positive, number);
        let limit = self.fconst(0x4f80_0000);
        let big = self.fcompare(block, Predicate::FOge, x, limit);
        let converted = self.cast(block, Cast::FpToUi, x, false);
        let all = self.dx.i32(u32::MAX);
        let zero = self.dx.i32(0);
        let saturated = self.select(block, big, all, converted);
        self.select(block, ok, saturated, zero)
    }

    pub(super) fn logic_xor(&mut self, block: usize, a: Value, b: Value) -> Value {
        let i1 = self.dx.t.i1;
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.dx.int(i1, i64::from((x ^ y) & 1));
        }
        self.body.push(block, Instruction::Binary(BinOp::Xor, a, b), Some(i1))
    }

    /// `tb_cvt_i32_f32`: saturating, NaN to 0.
    fn cvt_i32(&mut self, block: usize, x: Value) -> Value {
        let converted = self.cast(block, Cast::FpToSi, x, false);
        let low = self.fconst(0xcf00_0000);
        let below = self.fcompare(block, Predicate::FOle, x, low);
        let min = self.dx.i32(0x8000_0000);
        let r = self.select(block, below, min, converted);
        let high = self.fconst(0x4f00_0000);
        let above = self.fcompare(block, Predicate::FOge, x, high);
        let max = self.dx.i32(0x7fff_ffff);
        let r = self.select(block, above, max, r);
        let bits = self.as_bits(block, x);
        let nan = self.nan_bits(block, bits);
        let zero = self.dx.i32(0);
        self.select(block, nan, zero, r)
    }

    /// Round sub-unit values by their encoding so a host flush cannot erase
    /// the distinction between a negative subnormal and negative zero.
    fn integral_word32(&mut self, block: usize, bits: Value, opcode: u32) -> Value {
        let zero = self.dx.i32(0);
        let mask = self.dx.i32(0x7fff_ffff);
        let mag = self.bin(block, BinOp::And, bits, mask);
        let sign = self.bin(block, BinOp::Xor, bits, mag);
        let one = self.dx.i32(0x3f80_0000);
        let unit = match opcode {
            op::ROUND_NI => self.compare(block, Predicate::Slt, bits, zero),
            op::ROUND_PI => self.compare(block, Predicate::Sgt, bits, zero),
            op::ROUND_NE => {
                let half = self.dx.i32(0x3f00_0000);
                self.compare(block, Predicate::Ugt, mag, half)
            }
            _ => self.dx.int(self.dx.t.i1, 0),
        };
        let unit = self.select(block, unit, one, zero);
        let nonzero = self.compare(block, Predicate::Ne, mag, zero);
        let small = self.select(block, nonzero, unit, zero);
        let small = self.bin(block, BinOp::Or, sign, small);
        let x = self.as_float(block, bits);
        let normal = self.unary(block, opcode, x);
        let normal = self.as_bits(block, normal);
        let subunit = self.compare(block, Predicate::Ult, mag, one);
        let result = self.select(block, subunit, small, normal);
        self.card_nan(block, result, &[bits], false)
    }

    fn fract(&mut self, block: usize, x: Value) -> Value {
        let mode = self.mode(block, 0xc0);
        let bits = self.as_bits(block, x);
        let bits = self.flush_word32(block, bits, mode, 0x10);
        let floor = self.integral_word32(block, bits, op::ROUND_NI);
        let sign = self.dx.i32(0x8000_0000);
        let negative_floor = self.bin(block, BinOp::Xor, floor, sign);
        let sum = self.sum_words32(block, bits, negative_floor, [bits, negative_floor], mode);
        let mask = self.dx.i32(0x7fff_ffff);
        let magnitude = self.bin(block, BinOp::And, sum, mask);
        let zero = self.dx.i32(0);
        let empty = self.compare(block, Predicate::Eq, magnitude, zero);
        let sum = self.select(block, empty, zero, sum);
        let one = self.dx.i32(0x3f80_0000);
        let below = self.dx.i32(0x3f7f_ffff);
        let at_one = self.compare(block, Predicate::Eq, sum, one);
        let result = self.select(block, at_one, below, sum);
        self.as_float(block, result)
    }

    fn extreme_word32(&mut self, block: usize, a: Value, b: Value, max: bool, mode: Value) -> Value {
        let (a, b) = (self.flush_word32(block, a, mode, 0x10), self.flush_word32(block, b, mode, 0x10));
        let shift = self.dx.i32(31);
        let sign = self.dx.i32(0x8000_0000);
        let [ak, bk] = [a, b].map(|bits| {
            let neg = self.bin(block, BinOp::AShr, bits, shift);
            let mask = self.bin(block, BinOp::Or, neg, sign);
            self.bin(block, BinOp::Xor, bits, mask)
        });
        let take_a = self.compare(block, if max { Predicate::Ugt } else { Predicate::Ult }, ak, bk);
        let mut r = self.select(block, take_a, a, b);
        let an = self.is_nan_bits(block, a);
        let bn = self.is_nan_bits(block, b);
        r = self.select(block, an, b, r);
        r = self.select(block, bn, a, r);
        let ieee = self.mode_flag(block, mode, 0x200);
        let quiet = self.dx.i32(0x0040_0000);
        let zero = self.dx.i32(0);
        for (bits, nan) in [(b, bn), (a, an)] {
            let q = self.bin(block, BinOp::And, bits, quiet);
            let signaling = self.compare(block, Predicate::Eq, q, zero);
            let signaling = self.both(block, signaling, nan);
            let wins = self.both(block, signaling, ieee);
            let quieted = self.bin(block, BinOp::Or, bits, quiet);
            r = self.select(block, wins, quieted, r);
        }
        r
    }

    /// `float(x)` of an integer, signed or not.
    pub(super) fn cast_to_float(&mut self, block: usize, x: Value, signed: bool) -> Value {
        self.cast(block, if signed { Cast::SiToFp } else { Cast::UiToFp }, x, true)
    }

    /// `a * b` with DXC's fast-math flags.
    pub(super) fn fast_mul(&mut self, block: usize, a: Value, b: Value) -> Value {
        self.fast(block, BinOp::Mul, a, b)
    }

    /// HLSL `max` of two floats (DXIL `FMax`).
    pub(super) fn float_max(&mut self, block: usize, a: Value, b: Value) -> Value {
        self.binary(block, op::FMAX, a, b)
    }

    /// `asuint(f16tof32(x))`: the low half of `x` as binary16.
    pub(super) fn half_to_float_bits(&mut self, block: usize, x: Value) -> Value {
        let (f32, i32) = (self.dx.t.f32, self.dx.t.i32);
        let f = self.dx.op("dx.op.legacyF16ToF32", f32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 131, &[x]);
        let v = self.body.push(block, call, Some(f32));
        self.as_bits(block, v)
    }

    /// The float combine of a reduction step on two words (`emit_dpp_reduce`).
    pub(super) fn float_reduce(&mut self, block: usize, m: &str, partner: Value, acc: Value) -> Value {
        if m == "v_add_f16" {
            // Rounded to half precision once, the upper 16 bits cleared.
            let mask = self.dx.i32(0xffff);
            let p = self.bin(block, BinOp::And, partner, mask);
            let a = self.bin(block, BinOp::And, acc, mask);
            let p = self.half_to_float_bits(block, p);
            let a = self.half_to_float_bits(block, a);
            let (p, a) = (self.as_float(block, p), self.as_float(block, a));
            let sum = self.fast(block, BinOp::Add, p, a);
            let bits = self.as_bits(block, sum);
            return self.f16_bits(block, bits, false);
        }
        let mode = self.mode(block, 0xc0);
        if m == "v_add_f32" {
            let p = self.flush_word32(block, partner, mode, 0x10);
            let a = self.flush_word32(block, acc, mode, 0x10);
            self.sum_words32(block, p, a, [p, a], mode)
        } else {
            self.extreme_word32(block, partner, acc, m == "v_max_f32", mode)
        }
    }

    /// The cube-map helpers (`tb_cubema`, `tb_cubesc`, `tb_cubetc`, `tb_cubeid`):
    /// the major axis doubled, the face's S and T, the face number.
    fn cube(&mut self, block: usize, m: &str, x: Value, y: Value, z: Value) -> Value {
        let (ax, ay, az) =
            (self.unary(block, op::FABS, x), self.unary(block, op::FABS, y), self.unary(block, op::FABS, z));
        let z_over_x = self.fcompare(block, Predicate::FOge, az, ax);
        let z_over_y = self.fcompare(block, Predicate::FOge, az, ay);
        let z_major = self.both(block, z_over_x, z_over_y);
        let y_major = self.fcompare(block, Predicate::FOge, ay, ax);
        let zero = self.fconst(0);
        let negative = |l: &mut Self, v: Value| l.fcompare(block, Predicate::FOlt, v, zero);
        match m {
            "v_cubema_f32" => {
                let two = self.fconst(0x4000_0000);
                let (dx, dy, dz) =
                    (self.fast_mul(block, two, x), self.fast_mul(block, two, y), self.fast_mul(block, two, z));
                let r = self.select_float(block, y_major, dy, dx);
                self.select_float(block, z_major, dz, r)
            }
            "v_cubesc_f32" => {
                let (nx, nz) = (self.negate(block, x), self.negate(block, z));
                let z_neg = negative(self, z);
                let on_z = self.select_float(block, z_neg, nx, x);
                let x_neg = negative(self, x);
                let on_x = self.select_float(block, x_neg, z, nz);
                let r = self.select_float(block, y_major, x, on_x);
                self.select_float(block, z_major, on_z, r)
            }
            "v_cubetc_f32" => {
                let (ny, nz) = (self.negate(block, y), self.negate(block, z));
                let y_neg = negative(self, y);
                let on_y = self.select_float(block, y_neg, nz, z);
                let r = self.select_float(block, y_major, on_y, ny);
                self.select_float(block, z_major, ny, r)
            }
            _ => {
                let face = |l: &mut Self, v: u32| l.fconst((v as f32).to_bits());
                let (f5, f4, f3, f2, f1, f0) =
                    (face(self, 5), face(self, 4), face(self, 3), face(self, 2), face(self, 1), face(self, 0));
                let z_neg = negative(self, z);
                let on_z = self.select_float(block, z_neg, f5, f4);
                let y_neg = negative(self, y);
                let on_y = self.select_float(block, y_neg, f3, f2);
                let x_neg = negative(self, x);
                let on_x = self.select_float(block, x_neg, f1, f0);
                let r = self.select_float(block, y_major, on_y, on_x);
                self.select_float(block, z_major, on_z, r)
            }
        }
    }

    /// `a - b` with DXC's fast-math flags.
    pub(super) fn fast_sub(&mut self, block: usize, a: Value, b: Value) -> Value {
        self.fast(block, BinOp::Sub, a, b)
    }

    /// HLSL `round` (`Round_ne`).
    pub(super) fn round_ne(&mut self, block: usize, x: Value) -> Value {
        self.unary(block, op::ROUND_NE, x)
    }

    /// HLSL `ceil` (`Round_pi`).
    pub(super) fn round_pi(&mut self, block: usize, x: Value) -> Value {
        self.unary(block, op::ROUND_PI, x)
    }

    /// `(int)x`.
    pub(super) fn emit_fp_to_si(&mut self, block: usize, x: Value) -> Value {
        self.cast(block, Cast::FpToSi, x, false)
    }

    /// `-x`, as DXC writes it.
    pub(super) fn negate_float(&mut self, block: usize, x: Value) -> Value {
        self.negate(block, x)
    }

    /// `tb_isnan`.
    fn is_nan(&mut self, block: usize, x: Value) -> Value {
        let bits = self.as_bits(block, x);
        self.nan_bits(block, bits)
    }

    /// `tb_min` / `tb_max`: the other operand when one is NaN.
    fn min_max(&mut self, block: usize, a: Value, b: Value, max: bool) -> Value {
        let p = if max { Predicate::FOgt } else { Predicate::FOlt };
        let first = self.fcompare(block, p, a, b);
        let r = self.select_float(block, first, a, b);
        let b_nan = self.is_nan(block, b);
        let r = self.select_float(block, b_nan, a, r);
        let a_nan = self.is_nan(block, a);
        self.select_float(block, a_nan, b, r)
    }

    /// `tb_med3`: the median, or the minimum when any operand is NaN.
    fn median3(&mut self, block: usize, a: Value, b: Value, c: Value) -> Value {
        let ab = self.min_max(block, a, b, true);
        let mx = self.min_max(block, ab, c, true);
        let bc = self.min_max(block, b, c, true);
        let ac = self.min_max(block, a, c, true);
        let ab2 = self.min_max(block, a, b, true);
        let is_b = self.fcompare(block, Predicate::FOeq, mx, b);
        let r = self.select_float(block, is_b, ac, ab2);
        let is_a = self.fcompare(block, Predicate::FOeq, mx, a);
        let r = self.select_float(block, is_a, bc, r);
        let low = self.min_max(block, a, b, false);
        let low = self.min_max(block, low, c, false);
        let (na, nb, nc) = (self.is_nan(block, a), self.is_nan(block, b), self.is_nan(block, c));
        let any = self.either(block, na, nb);
        let any = self.either(block, any, nc);
        self.select_float(block, any, low, r)
    }

    /// `v_cmp_*_f32` and `v_cmpx_*_f32` (`compare_float` and
    /// `tb_float_relation` with a zero low word): the relation of the bits,
    /// denormals flushed unless MODE keeps them.
    pub(super) fn float_relation(&mut self, block: usize, ins: &Insn) -> Result<Value, String> {
        let i1 = self.dx.t.i1;
        if ins.mnemonic.contains("_class_") {
            return self.compare_class(block, ins);
        }
        // Binary16 predicates straddle two opcode blocks (`compare_float`).
        let half = ins.mnemonic.ends_with("_f16");
        let (sign, infinity, min_normal, input_mode) = if half {
            (0x8000u32, 0x7c00u32, 0x0400u32, 0x40u32)
        } else {
            (0x8000_0000, 0x7f80_0000, 0x0080_0000, 0x10)
        };
        let pred = if half { (ins.op & 7) | ((ins.op >> 2) & 8) } else { ins.op & 15 };
        if half && ins.enc == Enc::Vop3 && ins.raw.first().is_some_and(|w| w >> 26 == 0x35 && w & 0x7800 != 0) {
            return Err("direct: 16-bit operand select not ported".into());
        }
        if pred == 0 {
            return Ok(self.dx.int(i1, 0));
        }
        if pred == 15 {
            return Ok(self.dx.int(i1, 1));
        }
        let mask = if ins.enc == Enc::Vop3 { ins.aux.mask } else { 0 };
        let source = |l: &mut Self, i: usize| -> Result<Value, String> {
            let mut bits = l.read(block, &ins.src[i])?;
            if half && matches!(ins.src[i], crate::rdna2::Opnd::ConstF32(_)) {
                bits = l.f16_bits(block, bits, false);
            }
            if mask & (1 << i) != 0 {
                let k = l.dx.i32(sign - 1);
                bits = l.bin(block, BinOp::And, bits, k);
            }
            if mask & (8 << i) != 0 {
                let k = l.dx.i32(sign);
                bits = l.bin(block, BinOp::Xor, bits, k);
            }
            Ok(bits)
        };
        let a = source(self, 0)?;
        let b = source(self, 1)?;
        let mode = self.mode(block, 0xc0);
        let (low, inf, min_normal, zero) =
            (self.dx.i32(sign - 1), self.dx.i32(infinity), self.dx.i32(min_normal), self.dx.i32(0));
        let mut ax = self.bin(block, BinOp::And, a, low);
        let mut bx = self.bin(block, BinOp::And, b, low);
        let a_nan = self.compare(block, Predicate::Ugt, ax, inf);
        let b_nan = self.compare(block, Predicate::Ugt, bx, inf);
        let unordered = self.either(block, a_nan, b_nan);
        let input = self.dx.i32(input_mode);
        let keep = self.bin(block, BinOp::And, mode, input);
        let flush = self.compare(block, Predicate::Eq, keep, zero);
        for x in [&mut ax, &mut bx] {
            let small = self.compare(block, Predicate::Ult, *x, min_normal);
            let gone = self.both(block, flush, small);
            *x = self.select(block, gone, zero, *x);
        }
        let sign_bit = self.dx.i32(sign);
        let sa = self.bin(block, BinOp::And, a, sign_bit);
        let neg_a = self.compare(block, Predicate::Ne, sa, zero);
        let sb = self.bin(block, BinOp::And, b, sign_bit);
        let neg_b = self.compare(block, Predicate::Ne, sb, zero);
        let differ = self.logic_xor(block, neg_a, neg_b);
        let both_bits = self.bin(block, BinOp::Or, ax, bx);
        let zeros = self.compare(block, Predicate::Eq, both_bits, zero);
        let same_bits = self.compare(block, Predicate::Eq, ax, bx);
        let yes = self.dx.int(i1, 1);
        let same = self.logic_xor(block, differ, yes);
        let alike = self.both(block, same, same_bits);
        let equal = self.either(block, zeros, alike);
        let below = self.compare(block, Predicate::Ult, ax, bx);
        let by_sign = self.both(block, differ, neg_a);
        let flipped = self.logic_xor(block, below, neg_a);
        let by_size = self.both(block, same, flipped);
        let less = self.either(block, by_sign, by_size);
        let (one, two, four, eight) = (self.dx.i32(1), self.dx.i32(2), self.dx.i32(4), self.dx.i32(8));
        let ordered = self.select(block, less, one, four);
        let ordered = self.select(block, equal, two, ordered);
        let relation = self.select(block, unordered, eight, ordered);
        let p = self.dx.i32(pred);
        let hit = self.bin(block, BinOp::And, relation, p);
        Ok(self.compare(block, Predicate::Ne, hit, zero))
    }

    /// `a * b` with DX9 rules: 0 when either is 0, even against infinity or
    /// NaN (`mull_expr`, `tb_mull`, `tb_mullc`).
    fn legacy_product(&mut self, block: usize, ins: &Insn) -> Result<Value, String> {
        let constant = |i| Emitter::const_fm_bits(ins, i).map(f32::from_bits);
        let (ca, cb) = (constant(0), constant(1));
        if ca.is_some_and(|v| v == 0.0) || cb.is_some_and(|v| v == 0.0) {
            return Ok(self.fconst(0));
        }
        let (a, b) = (self.fm(block, ins, 0)?, self.fm(block, ins, 1)?);
        let a_nz = ca.is_some_and(|v| v.is_finite() && v != 0.0);
        let b_nz = cb.is_some_and(|v| v.is_finite() && v != 0.0);
        let zero = self.fconst(0);
        let is_zero = |l: &mut Self, x| l.fcompare(block, Predicate::FOeq, x, zero);
        Ok(match (a_nz, b_nz) {
            (true, true) => self.fast(block, BinOp::Mul, a, b),
            (false, true) | (true, false) => {
                let (x, c) = if a_nz { (b, a) } else { (a, b) };
                let z = is_zero(self, x);
                let p = self.fast(block, BinOp::Mul, x, c);
                self.select_float(block, z, zero, p)
            }
            (false, false) => {
                let za = is_zero(self, a);
                let zb = is_zero(self, b);
                let z = self.either(block, za, zb);
                let p = self.fast(block, BinOp::Mul, a, b);
                self.select_float(block, z, zero, p)
            }
        })
    }

    /// `v_cmp_class_f32` (`tb_cmp_class` on source 0's bits with its VOP3
    /// sign modifiers): whether its class is one source 1 selects.
    fn compare_class(&mut self, block: usize, ins: &Insn) -> Result<Value, String> {
        let mut b = self.read(block, &ins.src[0])?;
        let mask = if ins.enc == Enc::Vop3 { ins.aux.mask } else { 0 };
        if mask & 1 != 0 {
            let k = self.dx.i32(0x7fff_ffff);
            b = self.bin(block, BinOp::And, b, k);
        }
        if mask & 8 != 0 {
            let k = self.dx.i32(0x8000_0000);
            b = self.bin(block, BinOp::Xor, b, k);
        }
        let classes = self.read(block, &ins.src[1])?;
        let (c23, c255, fraction, quiet, zero) =
            (self.dx.i32(23), self.dx.i32(255), self.dx.i32(0x007f_ffff), self.dx.i32(0x0040_0000), self.dx.i32(0));
        let e = self.bin(block, BinOp::LShr, b, c23);
        let e = self.bin(block, BinOp::And, e, c255);
        let m = self.bin(block, BinOp::And, b, fraction);
        let neg = self.compare(block, Predicate::Slt, b, zero);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (c1, c0, c2, c9, c5, c6, c4, c7, c3, c8) = (
            k(self, 1),
            k(self, 0),
            k(self, 2),
            k(self, 9),
            k(self, 5),
            k(self, 6),
            k(self, 4),
            k(self, 7),
            k(self, 3),
            k(self, 8),
        );
        // Special exponent: NaN (quiet 1, signalling 0) or infinity (-2, +9).
        let m_zero = self.compare(block, Predicate::Eq, m, zero);
        let q = self.bin(block, BinOp::And, m, quiet);
        let q_set = self.compare(block, Predicate::Ne, q, zero);
        let nan = self.select(block, q_set, c1, c0);
        let inf = self.select(block, neg, c2, c9);
        let special = self.select(block, m_zero, inf, nan);
        // Zero exponent: zero (-5, +6) or denormal (-4, +7).
        let zero_class = self.select(block, neg, c5, c6);
        let denormal = self.select(block, neg, c4, c7);
        let small = self.select(block, m_zero, zero_class, denormal);
        let normal = self.select(block, neg, c3, c8);
        let e_max = self.compare(block, Predicate::Eq, e, c255);
        let e_zero = self.compare(block, Predicate::Eq, e, zero);
        let c = self.select(block, e_zero, small, normal);
        let c = self.select(block, e_max, special, c);
        let bit = self.bin(block, BinOp::LShr, classes, c);
        let bit = self.bin(block, BinOp::And, bit, c1);
        Ok(self.compare(block, Predicate::Ne, bit, zero))
    }

    /// Vector f32 arithmetic and conversions.
    pub(super) fn vector_float(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let d = ins.dst[0];
        let k = self.fconst(ins.raw.last().copied().unwrap_or(0));
        let a_bits = self.read(block, &ins.src[0])?;
        if matches!(m, "v_add_f32" | "v_sub_f32" | "v_subrev_f32") {
            return self.add32(ins, block);
        }
        if matches!(
            m,
            "v_mul_f32"
                | "v_mul_legacy_f32"
                | "v_fma_legacy_f32"
                | "v_fmac_legacy_f32"
                | "v_fma_f32"
                | "v_fmac_f32"
                | "v_fmaak_f32"
                | "v_fmamk_f32"
        ) {
            return self.product_instruction32(ins, block);
        }
        if m.starts_with("v_fma_mix") {
            return self.fma_mix(ins, block);
        }
        if m == "v_ldexp_f32" {
            return self.ldexp(ins, block);
        }
        if m.ends_with("_legacy_f32") {
            let product = self.legacy_product(block, ins)?;
            let e = match m {
                "v_mad_legacy_f32" => {
                    let c = self.fm(block, ins, 2)?;
                    self.fast(block, BinOp::Add, product, c)
                }
                _ => {
                    let bits = self.read(block, &d)?;
                    let acc = self.as_float(block, bits);
                    self.fast(block, BinOp::Add, product, acc)
                }
            };
            let r = self.fres(block, ins, e);
            self.write_vector(block, &d, r)?;
            return Ok(block);
        }
        let fa = |l: &mut Self| l.fm(block, ins, 0);
        let fb = |l: &mut Self| l.fm(block, ins, 1);
        let fc = |l: &mut Self| l.fm(block, ins, 2);
        let e = match m {
            "v_min_f32" | "v_max_f32" => {
                let (a, b) = (fa(self)?, fb(self)?);
                let (a, b) = (self.as_bits(block, a), self.as_bits(block, b));
                let mode = self.mode(block, 0xc0);
                let r = self.extreme_word32(block, a, b, m == "v_max_f32", mode);
                self.as_float(block, r)
            }
            "v_mac_f32" | "v_madmk_f32" | "v_madak_f32" | "v_mad_f32" => {
                let a = fa(self)?;
                let (x, y) = match m {
                    "v_mac_f32" => {
                        let acc = self.read(block, &d)?;
                        (fb(self)?, self.as_float(block, acc))
                    }
                    "v_madmk_f32" => (k, fb(self)?),
                    "v_madak_f32" => (fb(self)?, k),
                    _ => (fb(self)?, fc(self)?),
                };
                let p = self.fast(block, BinOp::Mul, a, x);
                self.fast(block, BinOp::Add, p, y)
            }
            "v_min3_f32" | "v_max3_f32" => {
                let (a, b, c) = (fa(self)?, fb(self)?, fc(self)?);
                let opcode = if m == "v_min3_f32" { op::FMIN } else { op::FMAX };
                let x = self.binary(block, opcode, a, b);
                self.binary(block, opcode, x, c)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" if self.em.regs.contains("tb_fp_mode") => {
                self.integer_to_f32(block, a_bits, m == "v_cvt_f32_i32")
            }
            "v_cvt_f32_i32" => self.cast(block, Cast::SiToFp, a_bits, true),
            "v_cvt_f32_u32" => self.cast(block, Cast::UiToFp, a_bits, true),
            "v_cvt_off_f32_i4" => {
                let n = self.dx.i32(28);
                let up = self.bin(block, BinOp::Shl, a_bits, n);
                let v = self.bin(block, BinOp::AShr, up, n);
                let v = self.cast(block, Cast::SiToFp, v, true);
                let sixteenth = self.fconst(0x3d80_0000);
                self.fast(block, BinOp::Mul, v, sixteenth)
            }
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let byte = u32::from(m.as_bytes()[m.len() - 1] - b'0');
                let shift = self.dx.i32(8 * byte);
                let v = self.bin(block, BinOp::LShr, a_bits, shift);
                let mask = self.dx.i32(0xff);
                let v = self.bin(block, BinOp::And, v, mask);
                self.cast(block, Cast::UiToFp, v, true)
            }
            "v_fract_f32" => {
                let a = fa(self)?;
                self.fract(block, a)
            }
            "v_cvt_f32_f16" => self.half_source(block, ins)?,
            "v_cubema_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubeid_f32" => {
                let (x, y, z) = (fa(self)?, fb(self)?, fc(self)?);
                self.cube(block, m, x, y, z)
            }
            "v_med3_f32" => {
                let (a, b, c) = (fa(self)?, fb(self)?, fc(self)?);
                self.median3(block, a, b, c)
            }
            // The approximate forms, each within the card's bound (`approx`).
            "v_log_f32" => {
                let a = fa(self)?;
                self.log_f32(block, a)
            }
            "v_exp_f32" => {
                let a = fa(self)?;
                self.exp_f32(block, a, false)
            }
            "v_rsq_f32" => {
                let a = fa(self)?;
                self.rsq_f32(block, a)
            }
            "v_sqrt_f32" => {
                let a = fa(self)?;
                self.sqrt_f32(block, a)
            }
            "v_trunc_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_floor_f32" => {
                let opcode = match m {
                    "v_trunc_f32" => op::ROUND_Z,
                    "v_ceil_f32" => op::ROUND_PI,
                    "v_rndne_f32" => op::ROUND_NE,
                    _ => op::ROUND_NI,
                };
                let a = fa(self)?;
                let bits = self.as_bits(block, a);
                let mode = self.mode(block, 0xc0);
                let bits = self.flush_word32(block, bits, mode, 0x10);
                let r = self.integral_word32(block, bits, opcode);
                self.as_float(block, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                let a = fa(self)?;
                self.rcp_f32(block, a)
            }
            "v_sin_f32" | "v_cos_f32" => {
                // The angle is in turns: whole turns go first.
                let a = fa(self)?;
                let r = self.trig_f32(block, a, m == "v_sin_f32");
                if m == "v_cos_f32" { r } else { self.sine_tiny_input(block, a, r) }
            }
            "v_cvt_f16_f32" => {
                // The low half: `tb_f16_rne` of the source's bits, or under MODE or
                // output modifiers `tb_mode_half` and `tb_half_output`.
                if ins.enc == Enc::Vop3 && ins.raw.first().is_some_and(|w| w >> 26 == 0x35 && w & 0x7800 != 0) {
                    return Err("direct: 16-bit operand select not ported".into());
                }
                let modified = ins.enc == Enc::Vop3 && (ins.aux.imm != 0 || ins.aux.imm2 != 0);
                let has_mode = self.em.regs.contains("tb_fp_mode");
                let source = self.source_bits(block, ins, a_bits, 0);
                let mut half = if modified || has_mode {
                    let mode = self.mode(block, 0xc0);
                    self.mode_half(block, source, mode)
                } else {
                    self.f16_bits(block, source, false)
                };
                if modified {
                    let mode = self.mode(block, 0xc0);
                    let scale = [1.0f32, 2.0, 4.0, 0.5][usize::try_from(ins.aux.imm2).map_err(|_| "direct: OMOD")?];
                    half = self.half_output(block, half, mode, scale, ins.aux.imm != 0);
                }
                let old = self.read(block, &d)?;
                let high = self.dx.i32(0xffff_0000);
                let kept = self.bin(block, BinOp::And, old, high);
                let r = self.bin(block, BinOp::Or, kept, half);
                self.write_vector(block, &d, r)?;
                return Ok(block);
            }
            "v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_cvt_flr_i32_f32" => {
                let mut a = fa(self)?;
                if m == "v_cvt_flr_i32_f32" {
                    a = self.unary(block, op::ROUND_NI, a);
                }
                let r = if m == "v_cvt_u32_f32" { self.cvt_u32(block, a) } else { self.cvt_i32(block, a) };
                self.write_vector(block, &d, r)?;
                return Ok(block);
            }
            _ => return Err(format!("direct: {m} not ported")),
        };
        let r = self.fres(block, ins, e);
        self.write_vector(block, &d, r)?;
        Ok(block)
    }
}
