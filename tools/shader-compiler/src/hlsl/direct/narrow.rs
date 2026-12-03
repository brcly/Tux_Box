//! Vector integer forms on halves and register pairs, with the meaning their
//! HLSL has: the 16-bit operations (`int16`), the 64-bit shifts
//! (`emit_shift64`), the signed field extract, the half and byte packs,
//! `v_swap_b32`, and `ds_swizzle_b32` in the wave32 resolve mode.
use super::Lowering;
use crate::hlsl::int16;
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Cast, Instruction, Predicate, Value};

/// The forms this file lowers, by mnemonic.
pub(super) fn ported(m: &str) -> bool {
    int16::handles(m)
        || matches!(
            m,
            "v_lshlrev_b64"
                | "v_lshrrev_b64"
                | "v_ashrrev_i64"
                | "v_bfe_i32"
                | "v_swap_b32"
                | "v_pack_b32_f16"
                | "v_cvt_pk_u8_f32"
        )
}

/// The second register of a 64-bit operand, as `emit_shift64` names it.
fn pair_high(o: &Opnd) -> Opnd {
    if let Opnd::Vgpr(n) = o { Opnd::Vgpr(n + 1) } else { crate::hlsl::hi(o) }
}

impl Lowering<'_, '_> {
    /// One of the forms `ported` names.
    pub(super) fn narrow(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let d = ins.dst.first().copied().ok_or("direct: vector instruction without a destination")?;
        let s = &ins.src;
        match m {
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => self.shift64(ins, block),
            "v_swap_b32" => {
                // Both registers are read before either is written.
                let (x, y) = (self.read(block, &d)?, self.read(block, &s[0])?);
                self.write_vector(block, &d, y)?;
                self.write_vector(block, &s[0], x)?;
                Ok(block)
            }
            "v_bfe_i32" => {
                let (a, b, c) = (self.read(block, &s[0])?, self.read(block, &s[1])?, self.read(block, &s[2])?);
                let k31 = self.dx.i32(31);
                let offset = self.bin(block, BinOp::And, b, k31);
                let width = self.bin(block, BinOp::And, c, k31);
                let value = self.signed_field(block, a, offset, width);
                self.write_vector(block, &d, value)?;
                Ok(block)
            }
            "v_pack_b32_f16" => {
                let (w0, w1) = (ins.raw[0], ins.raw[1]);
                if w0 & 0x8700 != 0 || w1 >> 27 != 0 {
                    return Err("direct: packed 16-bit modifiers not ported".into());
                }
                let low = self.pack_half(block, &s[0], (w0 >> 11) & 1)?;
                let high = self.pack_half(block, &s[1], (w0 >> 12) & 1)?;
                let sixteen = self.dx.i32(16);
                let high = self.bin(block, BinOp::Shl, high, sixteen);
                let value = self.bin(block, BinOp::Or, low, high);
                self.write_vector(block, &d, value)?;
                Ok(block)
            }
            "v_cvt_pk_u8_f32" => self.pack_byte(ins, block),
            _ => self.int16(ins, block),
        }
    }

    /// `tb_bfe_i32` once the offset and width are taken: the sign-extended
    /// field, 0 for width 0, the arithmetic shift when it reaches bit 31.
    pub(super) fn signed_field(&mut self, block: usize, a: Value, offset: Value, width: Value) -> Value {
        let (zero, k32, k31) = (self.dx.i32(0), self.dx.i32(32), self.dx.i32(31));
        let end = self.bin(block, BinOp::Add, offset, width);
        let whole = self.compare(block, Predicate::Uge, end, k32);
        let shifted = self.masked_shift(block, BinOp::AShr, a, offset);
        let left = self.bin(block, BinOp::Sub, k32, end);
        let left = self.bin(block, BinOp::And, left, k31);
        let up = self.bin(block, BinOp::Shl, a, left);
        let right = self.bin(block, BinOp::Sub, k32, width);
        let right = self.bin(block, BinOp::And, right, k31);
        let field = self.bin(block, BinOp::AShr, up, right);
        let value = self.select(block, whole, shifted, field);
        let empty = self.compare(block, Predicate::Eq, width, zero);
        self.select(block, empty, zero, value)
    }

    /// `emit_shift64`: the pair shifted by the amount's low six bits.
    fn shift64(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let d = ins.dst[0];
        let (lo, hi) = (self.read(block, &ins.src[1])?, self.read(block, &pair_high(&ins.src[1]))?);
        let amount = self.read(block, &ins.src[0])?;
        let (k63, k31, k32, zero) = (self.dx.i32(63), self.dx.i32(31), self.dx.i32(32), self.dx.i32(0));
        let n = self.bin(block, BinOp::And, amount, k63);
        let k = self.bin(block, BinOp::And, n, k31);
        let r = self.bin(block, BinOp::Sub, k32, k);
        let r = self.bin(block, BinOp::And, r, k31);
        let none = self.compare(block, Predicate::Eq, n, zero);
        let far = self.compare(block, Predicate::Uge, n, k32);
        let (low, high) = match m {
            "v_lshlrev_b64" => {
                let moved = self.bin(block, BinOp::Shl, lo, k);
                let low = self.select(block, far, zero, moved);
                let up = self.bin(block, BinOp::Shl, hi, k);
                let carried = self.bin(block, BinOp::LShr, lo, r);
                let near = self.bin(block, BinOp::Or, up, carried);
                let high = self.select(block, far, moved, near);
                (low, self.select(block, none, hi, high))
            }
            _ => {
                let arithmetic = m == "v_ashrrev_i64";
                let op = if arithmetic { BinOp::AShr } else { BinOp::LShr };
                let moved = self.bin(block, op, hi, k);
                let down = self.bin(block, BinOp::LShr, lo, k);
                let carried = self.bin(block, BinOp::Shl, hi, r);
                let near = self.bin(block, BinOp::Or, down, carried);
                let low = self.select(block, far, moved, near);
                let low = self.select(block, none, lo, low);
                let beyond = if arithmetic { self.bin(block, BinOp::AShr, hi, k31) } else { zero };
                (low, self.select(block, far, beyond, moved))
            }
        };
        self.write_vector(block, &d, low)?;
        self.write_vector(block, &pair_high(&d), high)?;
        Ok(block)
    }

    /// One half of a `v_pack_b32_f16` source: an inline float converts to
    /// binary16 (`f32tof16`), a register gives its selected half.
    fn pack_half(&mut self, block: usize, o: &Opnd, select: u32) -> Result<Value, String> {
        if let Opnd::ConstF32(value) = *o {
            if select != 0 {
                return Err("direct: high-half selection on an inline float".into());
            }
            let (i32, f32) = (self.dx.t.i32, self.dx.t.f32);
            let f = self.dx.op("dx.op.legacyF32ToF16", i32, &[f32], &[Attr::NoUnwind, Attr::ReadNone]);
            let x = self.fconst(value.to_bits());
            let call = self.dx.call(f, 130, &[x]);
            return Ok(self.body.push(block, call, Some(i32)));
        }
        let v = self.read(block, o)?;
        Ok(self.half_of(block, v, select))
    }

    /// `int16::half`: the low half, or the high half when `select` is set.
    fn half_of(&mut self, block: usize, v: Value, select: u32) -> Value {
        if select == 0 {
            let mask = self.dx.i32(0xffff);
            self.bin(block, BinOp::And, v, mask)
        } else {
            let sixteen = self.dx.i32(16);
            self.bin(block, BinOp::LShr, v, sixteen)
        }
    }

    /// `v_cvt_pk_u8_f32`: source 0 rounded to a byte (`tb_round_u8`), placed
    /// in source 2 at the byte source 1 names.
    fn pack_byte(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        if ins.aux.mask & !9 != 0 || ins.raw[0] & 0xf800 != 0 || ins.aux.imm2 != 0 {
            return Err("direct: byte-pack modifiers not ported".into());
        }
        let x = self.fm(block, ins, 0)?;
        let mode = self.mode(block, 0);
        let byte = self.round_u8(block, x, mode);
        let (place, into) = (self.read(block, &ins.src[1])?, self.read(block, &ins.src[2])?);
        let (three, eight, ff) = (self.dx.i32(3), self.dx.i32(8), self.dx.i32(255));
        let index = self.bin(block, BinOp::And, place, three);
        let shift = self.bin(block, BinOp::Mul, index, eight);
        let field = self.bin(block, BinOp::Shl, ff, shift);
        let all = self.dx.i32(u32::MAX);
        let keep = self.bin(block, BinOp::Xor, field, all);
        let kept = self.bin(block, BinOp::And, into, keep);
        let placed = self.bin(block, BinOp::Shl, byte, shift);
        let value = self.bin(block, BinOp::Or, kept, placed);
        self.write_vector(block, &ins.dst[0], value)?;
        Ok(block)
    }

    /// `tb_round_u8(value, mode)`.
    fn round_u8(&mut self, block: usize, x: Value, mode: Value) -> Value {
        let bits = self.as_bits(block, x);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (zero, one, three) = (k(self, 0), k(self, 1), k(self, 3));
        let rounding = self.bin(block, BinOp::And, mode, three);
        // Positive normal values below 255.
        let i32 = self.dx.t.i32;
        let nearest = self.round_ne(block, x);
        let nearest = self.body.push(block, Instruction::Cast(Cast::FpToUi, nearest, i32), Some(i32));
        let up = self.round_pi(block, x);
        let up = self.body.push(block, Instruction::Cast(Cast::FpToUi, up, i32), Some(i32));
        let toward = self.body.push(block, Instruction::Cast(Cast::FpToUi, x, i32), Some(i32));
        let is_up = self.compare(block, Predicate::Eq, rounding, one);
        let mut value = self.select(block, is_up, up, toward);
        let is_nearest = self.compare(block, Predicate::Eq, rounding, zero);
        value = self.select(block, is_nearest, nearest, value);
        // Subnormals: host arithmetic may flush them before ceil sees them.
        let (c10, normal) = (k(self, 0x10), k(self, 0x80_0000));
        let keep = self.bin(block, BinOp::And, mode, c10);
        let keep = self.compare(block, Predicate::Ne, keep, zero);
        let nonzero = self.compare(block, Predicate::Ne, bits, zero);
        let tiny_up = self.both(block, nonzero, keep);
        let tiny_up = self.both(block, tiny_up, is_up);
        let tiny = self.zext(block, tiny_up);
        let subnormal = self.compare(block, Predicate::Ult, bits, normal);
        value = self.select(block, subnormal, tiny, value);
        let (c255, top) = (k(self, 255), k(self, 255f32.to_bits()));
        let big = self.compare(block, Predicate::Uge, bits, top);
        value = self.select(block, big, c255, value);
        let inf = k(self, 0x7f80_0000);
        let negative = self.compare(block, Predicate::Ugt, bits, inf);
        self.select(block, negative, zero, value)
    }

    /// The VOP3 16-bit integer forms (`int16::expression`): accepted only
    /// where the HLSL accepts them.
    fn int16(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        if int16::expression(ins).map_err(|e| format!("direct: {e}"))?.is_none() {
            return Err(format!("direct: {m} in this encoding not ported"));
        }
        let packed = ins.op >= 0x400;
        let (w0, w1) = (ins.raw[0], ins.raw[1]);
        let low = self.half_result(ins, block, w0 >> 11)?;
        let (mask, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
        let value = if packed {
            let high = self.half_result(ins, block, ((w1 >> 27) & 3) | (((w0 >> 14) & 1) << 2))?;
            let low = self.bin(block, BinOp::And, low, mask);
            let high = self.bin(block, BinOp::Shl, high, sixteen);
            self.bin(block, BinOp::Or, low, high)
        } else {
            let old = self.read(block, &ins.dst[0])?;
            if w0 & (1 << 14) != 0 {
                let kept = self.bin(block, BinOp::And, old, mask);
                let placed = self.bin(block, BinOp::Shl, low, sixteen);
                self.bin(block, BinOp::Or, kept, placed)
            } else {
                let upper = self.dx.i32(0xffff_0000);
                let kept = self.bin(block, BinOp::And, old, upper);
                let placed = self.bin(block, BinOp::And, low, mask);
                self.bin(block, BinOp::Or, kept, placed)
            }
        };
        self.write_vector(block, &ins.dst[0], value)?;
        Ok(block)
    }

    /// One half's result of a 16-bit form, its sources' halves chosen by `selectors`.
    fn half_result(&mut self, ins: &Insn, block: usize, selectors: u32) -> Result<Value, String> {
        let m = ins.mnemonic.as_str();
        let operand = |l: &mut Self, k: usize| -> Result<Value, String> {
            let v = l.read(block, &ins.src[k])?;
            Ok(l.half_of(block, v, (selectors >> k) & 1))
        };
        let signed = |l: &mut Self, x: Value| {
            let sixteen = l.dx.i32(16);
            let up = l.bin(block, BinOp::Shl, x, sixteen);
            l.bin(block, BinOp::AShr, up, sixteen)
        };
        let (a, b) = (operand(self, 0)?, operand(self, 1)?);
        let three = ins.src.len() > 2
            && matches!(
                m,
                "v_mad_u16"
                    | "v_mad_i16"
                    | "v_pk_mad_i16"
                    | "v_pk_mad_u16"
                    | "v_min3_u16"
                    | "v_max3_u16"
                    | "v_med3_u16"
                    | "v_min3_i16"
                    | "v_max3_i16"
                    | "v_med3_i16"
            );
        let c = if three { Some(operand(self, 2)?) } else { None };
        let clamped = ins.raw[0] & 0x8000 != 0;
        let signed_op = m.ends_with("_i16") && !matches!(m, "v_add_nc_i16" | "v_sub_nc_i16");
        let (sa, sb, sc) = if signed_op || (clamped && matches!(m, "v_pk_add_i16" | "v_pk_sub_i16" | "v_pk_mad_i16")) {
            (signed(self, a), signed(self, b), c.map(|c| signed(self, c)))
        } else {
            (a, b, c)
        };
        let fifteen = self.dx.i32(15);
        let shift = self.bin(block, BinOp::And, a, fifteen);
        let product_add = |l: &mut Self, x: Value, y: Value, z: Option<Value>| -> Result<Value, String> {
            let p = l.bin(block, BinOp::Mul, x, y);
            Ok(l.bin(block, BinOp::Add, p, z.ok_or("direct: multiply-add without an addend")?))
        };
        if clamped {
            if matches!(m, "v_pk_add_i16" | "v_pk_sub_i16" | "v_pk_mad_i16") {
                let value = match m {
                    "v_pk_add_i16" => self.bin(block, BinOp::Add, sa, sb),
                    "v_pk_sub_i16" => self.bin(block, BinOp::Sub, sa, sb),
                    _ => product_add(self, sa, sb, sc)?,
                };
                // The signed clamp, on sign-biased values.
                let bias = self.dx.i32(0x8000_0000);
                let biased = self.bin(block, BinOp::Xor, value, bias);
                let (lowest, highest) = (self.dx.i32(0x7fff_8000), self.dx.i32(0x8000_7fff));
                let raised = self.pick(block, Predicate::Ugt, biased, lowest);
                let limited = self.pick(block, Predicate::Ult, raised, highest);
                return Ok(self.bin(block, BinOp::Xor, limited, bias));
            }
            let value = match m {
                "v_pk_add_u16" => self.bin(block, BinOp::Add, a, b),
                "v_pk_sub_u16" => {
                    let larger = self.pick(block, Predicate::Ugt, a, b);
                    self.bin(block, BinOp::Sub, larger, b)
                }
                "v_pk_mul_lo_u16" => self.bin(block, BinOp::Mul, a, b),
                "v_pk_mad_u16" => product_add(self, a, b, c)?,
                _ => return Err(format!("direct: clamped {m} not ported")),
            };
            let most = self.dx.i32(65535);
            return Ok(self.pick(block, Predicate::Ult, value, most));
        }
        Ok(match m {
            "v_add_nc_u16" | "v_add_nc_i16" | "v_pk_add_u16" | "v_pk_add_i16" => self.bin(block, BinOp::Add, a, b),
            "v_sub_nc_u16" | "v_sub_nc_i16" | "v_pk_sub_i16" | "v_pk_sub_u16" => self.bin(block, BinOp::Sub, a, b),
            "v_mul_lo_u16" | "v_pk_mul_lo_u16" => self.bin(block, BinOp::Mul, a, b),
            "v_mad_u16" | "v_mad_i16" | "v_pk_mad_i16" | "v_pk_mad_u16" => product_add(self, a, b, c)?,
            "v_max_u16" | "v_pk_max_u16" => self.pick(block, Predicate::Ugt, a, b),
            "v_min_u16" | "v_pk_min_u16" => self.pick(block, Predicate::Ult, a, b),
            "v_lshlrev_b16" | "v_pk_lshlrev_b16" => self.bin(block, BinOp::Shl, b, shift),
            "v_lshrrev_b16" | "v_pk_lshrrev_b16" => self.bin(block, BinOp::LShr, b, shift),
            "v_ashrrev_i16" | "v_pk_ashrrev_i16" => {
                let sb = signed(self, b);
                self.bin(block, BinOp::AShr, sb, shift)
            }
            "v_max_i16" | "v_pk_max_i16" => self.pick(block, Predicate::Sgt, sa, sb),
            "v_min_i16" | "v_pk_min_i16" => self.pick(block, Predicate::Slt, sa, sb),
            "v_min3_u16" | "v_max3_u16" | "v_med3_u16" | "v_min3_i16" | "v_max3_i16" | "v_med3_i16" => {
                let sc = sc.ok_or("direct: three-source form without a third source")?;
                let (less, more) =
                    if signed_op { (Predicate::Slt, Predicate::Sgt) } else { (Predicate::Ult, Predicate::Ugt) };
                match &m[2..6] {
                    "min3" => {
                        let ab = self.pick(block, less, sa, sb);
                        self.pick(block, less, ab, sc)
                    }
                    "max3" => {
                        let ab = self.pick(block, more, sa, sb);
                        self.pick(block, more, ab, sc)
                    }
                    _ => {
                        let low = self.pick(block, less, sa, sb);
                        let high = self.pick(block, more, sa, sb);
                        let capped = self.pick(block, less, high, sc);
                        self.pick(block, more, low, capped)
                    }
                }
            }
            _ => return Err(format!("direct: {m} not ported")),
        })
    }

    /// `ds_swizzle_b32` in the wave32 resolve mode: the partner lane's source,
    /// 0 from a lane outside EXEC.
    pub(super) fn swizzle(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        if !self.em.resolve_wave32 {
            return Err("direct: ds_swizzle_b32 outside the wave32 resolve mode not ported".into());
        }
        let off = crate::rdna2::low_word(ins.aux.imm);
        if ins.raw[0] & (1 << 17) != 0 || (off & 0x8000 != 0 && off & 0xff00 != 0x8000) {
            return Err("direct: this swizzle mode not ported".into());
        }
        let lane = self.lane_index(block);
        let partner = if off & 0x8000 != 0 {
            // Quad mode: each lane of a quad picks by two bits of the pattern.
            let (three, two) = (self.dx.i32(3), self.dx.i32(2));
            let quad = self.bin(block, BinOp::And, lane, three);
            let start = self.dx.i32(!3);
            let base = self.bin(block, BinOp::And, lane, start);
            let at = self.bin(block, BinOp::Mul, quad, two);
            let pattern = self.dx.i32(off & 255);
            let pick = self.bin(block, BinOp::LShr, pattern, at);
            let pick = self.bin(block, BinOp::And, pick, three);
            self.bin(block, BinOp::Or, base, pick)
        } else {
            let (and, or, xor) = (self.dx.i32(off & 31), self.dx.i32((off >> 5) & 31), self.dx.i32((off >> 10) & 31));
            let kept = self.bin(block, BinOp::And, lane, and);
            let set = self.bin(block, BinOp::Or, kept, or);
            self.bin(block, BinOp::Xor, set, xor)
        };
        let source = self.read(block, &ins.src[0])?;
        let active = self.active(block);
        let zero = self.dx.i32(0);
        let offered = self.select(block, active, source, zero);
        let value = self.read_lane(block, offered, partner);
        let d = ins.dst.first().copied().ok_or("direct: swizzle without a destination")?;
        self.write_vector(block, &d, value)?;
        Ok(block)
    }
}
