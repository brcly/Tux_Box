//! Vector integer instructions, each with the meaning its HLSL has
//! (`emitter/vector.rs`, `emitter/vector_wide.rs`): one lane's value, written
//! only while the lane is in EXEC; lane masks (VCC, compare results, carries)
//! hold this lane's bit.
use super::Lowering;
use super::ir::Reg;
use crate::hlsl::hi;
use crate::rdna2::{Enc, Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Predicate, Value};

/// The integer operations ported, by mnemonic.
pub(super) fn ported(m: &str) -> bool {
    m.starts_with("v_cmp_")
        || m.starts_with("v_cmpx_")
        || matches!(
            m,
            "v_mov_b32"
                | "v_cndmask_b32"
                | "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_xnor_b32"
                | "v_not_b32"
                | "v_lshrrev_b32"
                | "v_lshlrev_b32"
                | "v_ashrrev_i32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_min_u32"
                | "v_max_u32"
                | "v_min_i32"
                | "v_max_i32"
                | "v_mul_lo_u32"
                | "v_bfe_u32"
                | "v_bfi_b32"
                | "v_bfm_b32"
                | "v_bcnt_u32_b32"
                | "v_bfrev_b32"
                | "v_perm_b32"
                | "v_ffbl_b32"
                | "v_ffbh_u32"
                | "v_ffbh_i32"
                | "v_mul_hi_u32"
                | "v_mul_hi_i32"
                | "v_mul_hi_u32_u24"
                | "v_mul_hi_i32_i24"
                | "v_mul_u32_u24"
                | "v_mul_i32_i24"
                | "v_mad_u32_u24"
                | "v_mad_i32_i24"
                | "v_alignbit_b32"
                | "v_alignbyte_b32"
                | "v_lshl_add_u32"
                | "v_add_lshl_u32"
                | "v_add3_u32"
                | "v_lshl_or_b32"
                | "v_and_or_b32"
                | "v_or3_b32"
                | "v_xor3_b32"
                | "v_xad_u32"
                | "v_min3_u32"
                | "v_max3_u32"
                | "v_med3_u32"
                | "v_min3_i32"
                | "v_max3_i32"
                | "v_med3_i32"
                | "v_add_co_u32"
                | "v_sub_co_u32"
                | "v_subrev_co_u32"
                | "v_add_co_ci_u32"
                | "v_sub_co_ci_u32"
                | "v_subrev_co_ci_u32"
        )
}

impl Lowering<'_, '_> {
    pub(super) fn write_vector(&mut self, block: usize, o: &Opnd, value: Value) -> Result<(), String> {
        let reg = self.reg(o)?;
        if self.unmasked_pixel_output {
            self.body.write(reg, block, value);
            return Ok(());
        }
        let old = self.body.read(reg, block);
        let active = self.active(block);
        let kept = self.select(block, active, value, old);
        self.body.write(reg, block, kept);
        Ok(())
    }

    /// `a` or `b` by `predicate`: min and max.
    pub(super) fn pick(&mut self, block: usize, predicate: Predicate, a: Value, b: Value) -> Value {
        let first = self.compare(block, predicate, a, b);
        self.select(block, first, a, b)
    }

    /// The median of three under `less` (`max(min(a, b), min(max(a, b), c))`).
    fn median(&mut self, block: usize, less: Predicate, greater: Predicate, a: Value, b: Value, c: Value) -> Value {
        let low = self.pick(block, less, a, b);
        let high = self.pick(block, greater, a, b);
        let capped = self.pick(block, less, high, c);
        self.pick(block, greater, low, capped)
    }

    /// `bits` with a VOP3 source's float modifiers applied to its bits
    /// (`select_source`).
    pub(super) fn source_bits(&mut self, block: usize, ins: &Insn, bits: Value, source: u8) -> Value {
        if ins.enc != Enc::Vop3 {
            return bits;
        }
        let mut bits = bits;
        if ins.aux.mask & (1 << source) != 0 {
            let k = self.dx.i32(0x7fff_ffff);
            bits = self.bin(block, BinOp::And, bits, k);
        }
        if ins.aux.mask & (8 << source) != 0 {
            let k = self.dx.i32(0x8000_0000);
            bits = self.bin(block, BinOp::Xor, bits, k);
        }
        bits
    }

    /// Whether a lane mask's bit for this lane is set, as an `i1`.
    fn lane_bit(&mut self, block: usize, mask: Value) -> Value {
        self.has_lane(block, mask)
    }

    /// A lane mask of the lanes in EXEC for which `condition` holds, as the
    /// HLSL writes it: this lane's bit, or in the wave32 resolve mode the
    /// wave's ballot.
    fn lane_mask(&mut self, block: usize, condition: Value) -> Value {
        let active = self.active(block);
        let both = self.both(block, active, condition);
        if self.lane_bit.is_some() {
            return self.ballot(block, both)[0];
        }
        self.zext(block, both)
    }

    /// Write a lane mask the way the HLSL does: this lane's bit in the low
    /// word, and zero in the high word unless the mask is one word wide.
    fn write_mask(&mut self, block: usize, d: &Opnd, low: Value) -> Result<(), String> {
        self.write_scalar(block, d, low)?;
        if self.em.one_word_vector_mask() {
            return Ok(());
        }
        let high = hi(d);
        if (high == Opnd::VccHi && !self.em.vcc_hi_read) || matches!(high, Opnd::Null | Opnd::ConstInt(_)) {
            return Ok(());
        }
        let zero = self.dx.i32(0);
        self.write_scalar(block, &high, zero)
    }

    /// Vector integer instructions.
    pub(super) fn vector(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        if let Some(sd) = ins.aux.sdwa {
            return self.sdwa(ins, block, sd);
        }
        if matches!(m, "v_permlane16_b32" | "v_permlanex16_b32") && ins.op < 0x7f00 {
            return self.permlane16(ins, block);
        }
        if ins.enc == Enc::Vop2 && ins.op == crate::hlsl::wave_sum::DPP_REDUCE {
            return self.reduction_step(ins, block);
        }
        if ins.enc == Enc::Vop3 && ins.op == crate::hlsl::wave_sum::READ_LANE {
            return self.scan_lane_read(ins, block);
        }
        if m == "tb_row_scan_add32" {
            return self.row_scan(ins, block);
        }
        if ins.op == crate::hlsl::rewrite::OP_WAVE_SUM_U64 && ins.enc == Enc::Vop3 {
            return self.wave_sum_u64(ins, block);
        }
        if crate::hlsl::lockstep::for_lane_reads() && matches!(ins.src.first(), Some(Opnd::Raw(233 | 250))) {
            return self.lockstep_lane_move(ins, block);
        }
        if ins.op >= 0x7f00 && !crate::hlsl::rewrite::is_quad_exchange(ins) {
            return Err(format!("direct: {m} as a rewritten lane operation not ported"));
        }
        if crate::hlsl::rewrite::is_quad_exchange(ins) {
            // Under whole-wave dispatch the wave runs each block together, so the
            // lane move reads in place.
            if !self.em.whole_wave_dispatch {
                return Err(format!("direct: {m} as a quad exchange not ported"));
            }
            let value = self.exchange_read(ins, block)?;
            return self.exchange_write(ins, block, value);
        }
        if m == "v_msad_u8" || crate::hlsl::quad_sad::handles(m) {
            return self.byte_sad(ins, block);
        }
        if super::half::ported(m) {
            return self.half_arithmetic(ins, block);
        }
        if super::narrow::ported(m) {
            return self.narrow(ins, block);
        }
        if super::double::ported(m) {
            return self.double(ins, block);
        }
        if !(ported(m) || super::float::ported(m)) {
            return Err(format!("direct: {m} not ported"));
        }
        let (s, d) = (&ins.src, ins.dst.first().copied().ok_or("direct: vector instruction without a destination")?);
        if m.starts_with("v_cmp") {
            return self.vector_compare(ins, block);
        }
        if m.contains("_co_") {
            return self.carry(ins, block);
        }
        if super::float::ported(m) {
            return self.vector_float(ins, block);
        }
        let a = self.read(block, &s[0])?;
        let b = match s.get(1) {
            Some(o) => self.read(block, o)?,
            None => self.dx.i32(0),
        };
        let c = match s.get(2) {
            Some(o) => self.read(block, o)?,
            None => self.dx.i32(0),
        };
        let all = self.dx.i32(u32::MAX);
        let thirty_one = self.dx.i32(31);
        let vop3 = ins.enc == Enc::Vop3;
        let e = match m {
            "v_mov_b32" => a,
            "v_cndmask_b32" => {
                let mask = if vop3 { c } else { self.body.read(Reg::VccLo, block) };
                let set = self.lane_bit(block, mask);
                let yes = self.source_bits(block, ins, b, 1);
                let no = self.source_bits(block, ins, a, 0);
                self.select(block, set, yes, no)
            }
            "v_and_b32" => {
                // Under lockstep a counted mask is the wave's ballot (`lockstep::word`).
                let a = self.lockstep_word(self.current, block, &s[0], false).unwrap_or(a);
                self.bin(block, BinOp::And, a, b)
            }
            "v_or_b32" => self.bin(block, BinOp::Or, a, b),
            "v_xor_b32" => self.bin(block, BinOp::Xor, a, b),
            "v_xnor_b32" => {
                let x = self.bin(block, BinOp::Xor, a, b);
                self.bin(block, BinOp::Xor, x, all)
            }
            "v_not_b32" => self.bin(block, BinOp::Xor, a, all),
            "v_lshrrev_b32" => self.masked_shift(block, BinOp::LShr, b, a),
            "v_lshlrev_b32" => self.masked_shift(block, BinOp::Shl, b, a),
            "v_ashrrev_i32" => self.masked_shift(block, BinOp::AShr, b, a),
            // Unsigned VOP3 clamp limits the operand before the operation can wrap.
            "v_add_nc_u32" if vop3 && ins.aux.imm != 0 => {
                let room = self.bin(block, BinOp::Xor, b, all);
                let x = self.pick(block, Predicate::Ult, a, room);
                self.bin(block, BinOp::Add, x, b)
            }
            "v_sub_nc_u32" if vop3 && ins.aux.imm != 0 => {
                let x = self.pick(block, Predicate::Ugt, a, b);
                self.bin(block, BinOp::Sub, x, b)
            }
            "v_subrev_nc_u32" if vop3 && ins.aux.imm != 0 => {
                let x = self.pick(block, Predicate::Ugt, b, a);
                self.bin(block, BinOp::Sub, x, a)
            }
            "v_add_nc_u32" => self.bin(block, BinOp::Add, a, b),
            "v_sub_nc_u32" => self.bin(block, BinOp::Sub, a, b),
            "v_subrev_nc_u32" => self.bin(block, BinOp::Sub, b, a),
            "v_min_u32" => self.pick(block, Predicate::Ult, a, b),
            "v_max_u32" => self.pick(block, Predicate::Ugt, a, b),
            "v_min_i32" => self.pick(block, Predicate::Slt, a, b),
            "v_max_i32" => self.pick(block, Predicate::Sgt, a, b),
            "v_mul_lo_u32" => self.bin(block, BinOp::Mul, a, b),
            "v_bfe_u32" => {
                let shifted = self.masked_shift(block, BinOp::LShr, a, b);
                let one = self.dx.i32(1);
                let width = self.masked_shift(block, BinOp::Shl, one, c);
                let mask = self.bin(block, BinOp::Sub, width, one);
                self.bin(block, BinOp::And, shifted, mask)
            }
            "v_bfi_b32" => {
                let kept = self.bin(block, BinOp::And, a, b);
                let na = self.bin(block, BinOp::Xor, a, all);
                let other = self.bin(block, BinOp::And, na, c);
                self.bin(block, BinOp::Or, kept, other)
            }
            "v_bfm_b32" => {
                let one = self.dx.i32(1);
                let width = self.masked_shift(block, BinOp::Shl, one, a);
                let mask = self.bin(block, BinOp::Sub, width, one);
                self.masked_shift(block, BinOp::Shl, mask, b)
            }
            "v_bfrev_b32" => self.reverse_bits(block, a),
            // Find-first-bit: -1 when no bit is set.
            "v_ffbl_b32" => self.first_bit_low(block, a),
            "v_ffbh_u32" | "v_ffbh_i32" => {
                // ffbh_i32 counts the leading bits equal to the sign: the
                // first set bit of `a ^ (a >> 31)` (arithmetic).
                let x = if m == "v_ffbh_i32" {
                    let thirty_one = self.dx.i32(31);
                    let sign = self.bin(block, BinOp::AShr, a, thirty_one);
                    self.bin(block, BinOp::Xor, a, sign)
                } else {
                    a
                };
                let zero = self.dx.i32(0);
                let thirty_one = self.dx.i32(31);
                let high = self.first_bit_high(block, x);
                let from_top = self.bin(block, BinOp::Sub, thirty_one, high);
                let none = self.compare(block, Predicate::Eq, x, zero);
                self.select(block, none, all, from_top)
            }
            "v_perm_b32" => {
                let mut r = self.dx.i32(0);
                for byte in 0..4u32 {
                    let (shift, mask) = (self.dx.i32(8 * byte), self.dx.i32(0xff));
                    let sel = self.bin(block, BinOp::LShr, c, shift);
                    let sel = self.bin(block, BinOp::And, sel, mask);
                    let v = self.perm_byte(block, a, b, sel);
                    let v = self.bin(block, BinOp::Shl, v, shift);
                    r = self.bin(block, BinOp::Or, r, v);
                }
                r
            }
            "v_mul_hi_u32" => self.mul_hi(block, a, b, false),
            "v_mul_hi_i32" => self.mul_hi(block, a, b, true),
            "v_mul_hi_u32_u24" => {
                let low = self.dx.i32(0x00ff_ffff);
                let x = self.bin(block, BinOp::And, a, low);
                let y = self.bin(block, BinOp::And, b, low);
                self.mul_hi(block, x, y, false)
            }
            "v_mul_hi_i32_i24" => {
                let eight = self.dx.i32(8);
                let xs = self.bin(block, BinOp::Shl, a, eight);
                let x = self.bin(block, BinOp::AShr, xs, eight);
                let ys = self.bin(block, BinOp::Shl, b, eight);
                let y = self.bin(block, BinOp::AShr, ys, eight);
                self.mul_hi(block, x, y, true)
            }
            _ if crate::hlsl::clamped_product24(ins) => return Err(format!("direct: clamped {m} not ported")),
            "v_mul_u32_u24" | "v_mad_u32_u24" => {
                let low = self.dx.i32(0x00ff_ffff);
                let x = self.bin(block, BinOp::And, a, low);
                let y = self.bin(block, BinOp::And, b, low);
                let p = self.bin(block, BinOp::Mul, x, y);
                if m == "v_mad_u32_u24" { self.bin(block, BinOp::Add, p, c) } else { p }
            }
            "v_mul_i32_i24" | "v_mad_i32_i24" => {
                let eight = self.dx.i32(8);
                let xs = self.bin(block, BinOp::Shl, a, eight);
                let x = self.bin(block, BinOp::AShr, xs, eight);
                let ys = self.bin(block, BinOp::Shl, b, eight);
                let y = self.bin(block, BinOp::AShr, ys, eight);
                let p = self.bin(block, BinOp::Mul, x, y);
                if m == "v_mad_i32_i24" { self.bin(block, BinOp::Add, p, c) } else { p }
            }
            "v_bcnt_u32_b32" => {
                let count = self.countbits(block, a);
                self.bin(block, BinOp::Add, count, b)
            }
            "v_alignbit_b32" => {
                let amount = self.bin(block, BinOp::And, c, thirty_one);
                self.funnel(block, a, b, amount)
            }
            "v_alignbyte_b32" => {
                let (three, eight) = (self.dx.i32(3), self.dx.i32(8));
                let bytes = self.bin(block, BinOp::And, c, three);
                let amount = self.bin(block, BinOp::Mul, bytes, eight);
                self.funnel(block, a, b, amount)
            }
            "v_lshl_add_u32" => {
                let x = self.masked_shift(block, BinOp::Shl, a, b);
                self.bin(block, BinOp::Add, x, c)
            }
            "v_add_lshl_u32" => {
                let x = self.bin(block, BinOp::Add, a, b);
                self.masked_shift(block, BinOp::Shl, x, c)
            }
            "v_add3_u32" => {
                let x = self.bin(block, BinOp::Add, a, b);
                self.bin(block, BinOp::Add, x, c)
            }
            "v_lshl_or_b32" => {
                let x = self.masked_shift(block, BinOp::Shl, a, b);
                self.bin(block, BinOp::Or, x, c)
            }
            "v_and_or_b32" => {
                let x = self.bin(block, BinOp::And, a, b);
                self.bin(block, BinOp::Or, x, c)
            }
            "v_or3_b32" => {
                let x = self.bin(block, BinOp::Or, a, b);
                self.bin(block, BinOp::Or, x, c)
            }
            "v_xor3_b32" => {
                let x = self.bin(block, BinOp::Xor, a, b);
                self.bin(block, BinOp::Xor, x, c)
            }
            "v_xad_u32" => {
                let x = self.bin(block, BinOp::Xor, a, b);
                self.bin(block, BinOp::Add, x, c)
            }
            "v_min3_u32" | "v_min3_i32" => {
                let p = if m.ends_with("u32") { Predicate::Ult } else { Predicate::Slt };
                let x = self.pick(block, p, a, b);
                self.pick(block, p, x, c)
            }
            "v_max3_u32" | "v_max3_i32" => {
                let p = if m.ends_with("u32") { Predicate::Ugt } else { Predicate::Sgt };
                let x = self.pick(block, p, a, b);
                self.pick(block, p, x, c)
            }
            "v_med3_u32" => self.median(block, Predicate::Ult, Predicate::Ugt, a, b, c),
            "v_med3_i32" => self.median(block, Predicate::Slt, Predicate::Sgt, a, b, c),
            _ => return Err(format!("direct: {m} not ported")),
        };
        self.write_vector(block, &d, e)?;
        Ok(block)
    }

    /// `value op (amount & 31)`, as HLSL shifts (DXC masks the amount).
    pub(super) fn masked_shift(&mut self, block: usize, op: BinOp, value: Value, amount: Value) -> Value {
        let mask = self.dx.i32(31);
        let amount = self.bin(block, BinOp::And, amount, mask);
        self.bin(block, op, value, amount)
    }

    /// The low word of `{high:low} >> amount`, `amount` in 0..32: `low` when
    /// it is 0, as `v_alignbit_b32` and `v_alignbyte_b32` are written.
    fn funnel(&mut self, block: usize, high: Value, low: Value, amount: Value) -> Value {
        let thirty_two = self.dx.i32(32);
        let down = self.masked_shift(block, BinOp::LShr, low, amount);
        let back = self.bin(block, BinOp::Sub, thirty_two, amount);
        let up = self.masked_shift(block, BinOp::Shl, high, back);
        let joined = self.bin(block, BinOp::Or, down, up);
        let zero = self.dx.i32(0);
        let none = self.compare(block, Predicate::Eq, amount, zero);
        self.select(block, none, low, joined)
    }

    /// The high word of `a * b` (`tb_mulhi_u32`, by 16-bit limbs), or of the
    /// signed product (`tb_mulhi_i32`).
    pub(super) fn mul_hi(&mut self, block: usize, a: Value, b: Value, signed: bool) -> Value {
        let (low, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
        let a0 = self.bin(block, BinOp::And, a, low);
        let a1 = self.bin(block, BinOp::LShr, a, sixteen);
        let b0 = self.bin(block, BinOp::And, b, low);
        let b1 = self.bin(block, BinOp::LShr, b, sixteen);
        let p00 = self.bin(block, BinOp::Mul, a0, b0);
        let p01 = self.bin(block, BinOp::Mul, a0, b1);
        let p10 = self.bin(block, BinOp::Mul, a1, b0);
        let p11 = self.bin(block, BinOp::Mul, a1, b1);
        let m0 = self.bin(block, BinOp::LShr, p00, sixteen);
        let m1 = self.bin(block, BinOp::And, p01, low);
        let m2 = self.bin(block, BinOp::And, p10, low);
        let mid = self.bin(block, BinOp::Add, m0, m1);
        let mid = self.bin(block, BinOp::Add, mid, m2);
        let h1 = self.bin(block, BinOp::LShr, p01, sixteen);
        let h2 = self.bin(block, BinOp::LShr, p10, sixteen);
        let carry = self.bin(block, BinOp::LShr, mid, sixteen);
        let h = self.bin(block, BinOp::Add, p11, h1);
        let h = self.bin(block, BinOp::Add, h, h2);
        let mut h = self.bin(block, BinOp::Add, h, carry);
        if signed {
            let zero = self.dx.i32(0);
            let a_neg = self.compare(block, Predicate::Slt, a, zero);
            let less = self.bin(block, BinOp::Sub, h, b);
            h = self.select(block, a_neg, less, h);
            let b_neg = self.compare(block, Predicate::Slt, b, zero);
            let less = self.bin(block, BinOp::Sub, h, a);
            h = self.select(block, b_neg, less, h);
        }
        h
    }

    /// `tb_perm_byte`: byte `sel` of `{hi:lo}`, a sign fill, 0 or 0xff.
    fn perm_byte(&mut self, block: usize, hi: Value, lo: Value, sel: Value) -> Value {
        let eight = self.dx.i32(8);
        let (mask, zero, full) = (self.dx.i32(0xff), self.dx.i32(0), self.dx.i32(0xff));
        let sign = |l: &mut Self, v: Value, bit: u32| {
            let s = l.dx.i32(bit);
            let b = l.bin(block, BinOp::LShr, v, s);
            let one = l.dx.i32(1);
            let b = l.bin(block, BinOp::And, b, one);
            l.bin(block, BinOp::Mul, b, mask)
        };
        // sel < 8: a byte of lo (0-3) or hi (4-7).
        let four = self.dx.i32(4);
        let in_hi = self.compare(block, Predicate::Uge, sel, four);
        let hi_index = self.bin(block, BinOp::Sub, sel, four);
        let hi_shift = self.bin(block, BinOp::Mul, hi_index, eight);
        let hi_byte = self.masked_shift(block, BinOp::LShr, hi, hi_shift);
        let hi_byte = self.bin(block, BinOp::And, hi_byte, mask);
        let lo_shift = self.bin(block, BinOp::Mul, sel, eight);
        let lo_byte = self.masked_shift(block, BinOp::LShr, lo, lo_shift);
        let lo_byte = self.bin(block, BinOp::And, lo_byte, mask);
        let mut r = self.select(block, in_hi, hi_byte, lo_byte);
        for (value, fill) in [(8u32, (lo, 15u32)), (9, (lo, 31)), (10, (hi, 15)), (11, (hi, 31))] {
            let at = self.dx.i32(value);
            let here = self.compare(block, Predicate::Eq, sel, at);
            let f = sign(self, fill.0, fill.1);
            r = self.select(block, here, f, r);
        }
        let twelve = self.dx.i32(12);
        let is_zero = self.compare(block, Predicate::Eq, sel, twelve);
        r = self.select(block, is_zero, zero, r);
        let thirteen = self.dx.i32(13);
        let over = self.compare(block, Predicate::Uge, sel, thirteen);
        self.select(block, over, full, r)
    }

    /// `reversebits` (DXIL `Bfrev`).
    pub(super) fn reverse_bits(&mut self, block: usize, value: Value) -> Value {
        if let Some(x) = self.known(value) {
            return self.dx.i32(x.reverse_bits());
        }
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.unary.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 30, &[value]);
        self.body.push(block, call, Some(i32))
    }

    /// The set bits of `value` (`countbits`, DXIL `Countbits`).
    pub(super) fn countbits(&mut self, block: usize, value: Value) -> Value {
        if let Some(x) = self.known(value) {
            return self.dx.i32(x.count_ones());
        }
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.unaryBits.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 31, &[value]);
        self.body.push(block, call, Some(i32))
    }

    /// `v_cmp_*` and `v_cmpx_*` on 32-bit integers (`emit_compare`): the
    /// result is this lane's bit, cleared outside EXEC; CMPX writes only EXEC.
    /// A 64-bit operand's two words (`compare_pair`): a literal extends by
    /// the compare's signedness, an inline float is its f64 bits.
    pub(super) fn pair64(&mut self, block: usize, o: &Opnd, signed: bool) -> Result<(Value, Value), String> {
        let constant = match *o {
            Opnd::Literal(bits) => {
                Some(if signed { i64::from(bits.cast_signed()).cast_unsigned() } else { u64::from(bits) })
            }
            Opnd::ConstF32(value) => {
                Some(if value.to_bits() == 0x3e22_f983 { 0x3fc4_5f30_6dc9_c882 } else { f64::from(value).to_bits() })
            }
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
            | Opnd::Raw(_)
            | Opnd::Temp(_) => None,
        };
        if let Some(bits) = constant {
            return Ok((self.dx.i32((bits & 0xffff_ffff) as u32), self.dx.i32((bits >> 32) as u32)));
        }
        let high = match *o {
            Opnd::Vgpr(n) => Opnd::Vgpr(n.checked_add(1).ok_or("direct: VGPR pair past v255")?),
            Opnd::Sgpr(0..=104) | Opnd::ExecLo | Opnd::VccLo | Opnd::ConstInt(_) | Opnd::Null => hi(o),
            Opnd::Sgpr(_)
            | Opnd::VccHi
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => return Err("direct: unsupported 64-bit operand pair".into()),
        };
        Ok((self.read(block, o)?, self.read(block, &high)?))
    }

    /// `compare_int64`: the relation of two 64-bit integers by their words.
    fn int64_relation(&mut self, block: usize, ins: &Insn) -> Result<Value, String> {
        let signed = ins.mnemonic.ends_with("_i64");
        let (a, ah) = self.pair64(block, &ins.src[0], signed)?;
        if ins.aux.mask != 0 {
            return Err("direct: 64-bit integer compare modifiers".into());
        }
        let (b, bh) = self.pair64(block, &ins.src[1], signed)?;
        let i1 = self.dx.t.i1;
        Ok(match ins.op & 7 {
            0 => self.dx.int(i1, 0),
            7 => self.dx.int(i1, 1),
            p @ (2 | 5) => {
                let high = self.bin(block, BinOp::Xor, ah, bh);
                let low = self.bin(block, BinOp::Xor, a, b);
                let either = self.bin(block, BinOp::Or, high, low);
                let zero = self.dx.i32(0);
                self.compare(block, if p == 2 { Predicate::Eq } else { Predicate::Ne }, either, zero)
            }
            p => {
                let (high, low) = match (p, signed) {
                    (1, false) => (Predicate::Ult, Predicate::Ult),
                    (1, true) => (Predicate::Slt, Predicate::Ult),
                    (3, false) => (Predicate::Ult, Predicate::Ule),
                    (3, true) => (Predicate::Slt, Predicate::Ule),
                    (4, false) => (Predicate::Ugt, Predicate::Ugt),
                    (4, true) => (Predicate::Sgt, Predicate::Ugt),
                    (_, false) => (Predicate::Ugt, Predicate::Uge),
                    (_, true) => (Predicate::Sgt, Predicate::Uge),
                };
                let above = self.compare(block, high, ah, bh);
                let same = self.compare(block, Predicate::Eq, ah, bh);
                let below = self.compare(block, low, a, b);
                let tie = self.both(block, same, below);
                self.either(block, above, tie)
            }
        })
    }

    fn vector_compare(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (s, d) = (&ins.src, ins.dst[0]);
        if (m.ends_with("_u16") || m.ends_with("_i16"))
            && (s.iter().any(|o| matches!(o, Opnd::ConstF32(_)))
                || (ins.enc == Enc::Vop3 && ins.raw.first().is_some_and(|w| w >> 26 == 0x35 && w & 0x7800 != 0)))
        {
            return Err(format!("direct: {m} with an inline float or operand select not ported"));
        }
        let int64 = !m.contains("_class_") && (m.ends_with("_u64") || m.ends_with("_i64"));
        let (a, b) =
            if int64 { (self.dx.i32(0), self.dx.i32(0)) } else { (self.read(block, &s[0])?, self.read(block, &s[1])?) };
        let condition = if int64 {
            self.int64_relation(block, ins)?
        } else if (m.contains("_class_") && !m.ends_with("_f32")) || m.ends_with("_f64") || m.ends_with("64") {
            return Err(format!("direct: {m} not ported"));
        } else if m.ends_with("_f32") || m.ends_with("_f16") {
            self.float_relation(block, ins)?
        } else {
            self.int_compare(block, &m.replace("v_cmpx_", "v_cmp_"), a, b)?
        };
        let bit = self.lane_mask(block, condition);
        if m.starts_with("v_cmpx_") {
            self.body.write(Reg::ExecLo, block, bit);
            if self.em.exec_hi_read && !self.em.one_word_vector_mask() {
                let zero = self.dx.i32(0);
                self.body.write(Reg::ExecHi, block, zero);
            }
            return Ok(block);
        }
        self.write_mask(block, &d, bit)?;
        Ok(block)
    }

    /// Add and subtract with carry (`v_add_co_*`, `v_sub_co_*`, ...): VOP2
    /// takes and gives the carry in VCC, VOP3B in the registers it names.
    fn carry(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (s, d) = (&ins.src, ins.dst[0]);
        let vop3 = ins.enc == Enc::Vop3;
        let cout = if vop3 {
            match (ins.raw[0] >> 8) & 0x7f {
                c @ 0..=105 => Opnd::Sgpr(u8::try_from(c).expect("0..=105")),
                106 => Opnd::VccLo,
                125 if ins.raw[1] >> 27 == 0 => Opnd::Null,
                c => return Err(format!("direct: carry-out register code {c} not ported")),
            }
        } else {
            Opnd::VccLo
        };
        let one = self.dx.i32(1);
        let carry_in = if m.contains("_ci_") {
            let mask = if vop3 { self.read(block, &s[2])? } else { self.body.read(Reg::VccLo, block) };
            if self.lane_bit.is_some() {
                let set = self.lane_bit(block, mask);
                self.zext(block, set)
            } else {
                self.bin(block, BinOp::And, mask, one)
            }
        } else {
            self.dx.i32(0)
        };
        let (mut a, mut b) = (self.read(block, &s[0])?, self.read(block, &s[1])?);
        if m.starts_with("v_subrev") {
            core::mem::swap(&mut a, &mut b);
        }
        let add = m.starts_with("v_add");
        let (mut result, out) = if add {
            let first = self.bin(block, BinOp::Add, a, b);
            let result = self.bin(block, BinOp::Add, first, carry_in);
            let wrapped = self.compare(block, Predicate::Ult, first, a);
            let again = self.compare(block, Predicate::Ult, result, first);
            (result, self.either(block, wrapped, again))
        } else {
            let first = self.bin(block, BinOp::Sub, a, b);
            let result = self.bin(block, BinOp::Sub, first, carry_in);
            let borrowed = self.compare(block, Predicate::Ugt, b, a);
            let again = self.compare(block, Predicate::Ugt, carry_in, first);
            (result, self.either(block, borrowed, again))
        };
        if vop3 && ins.raw[0] & 0x8000 != 0 {
            // Clamp the vector result only; SDST reports the original carry or borrow.
            let limit = self.dx.i32(if add { u32::MAX } else { 0 });
            result = self.select(block, out, limit, result);
        }
        self.write_vector(block, &d, result)?;
        if cout == Opnd::Null {
            return Ok(block);
        }
        let bit = self.lane_mask(block, out);
        self.write_mask(block, &cout, bit)?;
        Ok(block)
    }
}
