//! Scalar ALU instructions, each with the meaning its HLSL has
//! (`emitter/scalar.rs`): 32-bit wrapping results, SCC set as the HLSL sets
//! it, 64-bit bitwise operations pairwise.
use super::Lowering;
use super::ir::Reg;
use crate::hlsl::{hi, modeled_hwreg_mask};
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{BinOp, Predicate, Value};

impl Lowering<'_, '_> {
    /// SCC from an `i1`.
    fn set_scc(&mut self, block: usize, condition: Value) {
        let flag = self.zext(block, condition);
        self.body.write(Reg::Scc, block, flag);
    }

    /// SCC is set when `value` is not zero.
    fn scc_nonzero(&mut self, block: usize, value: Value) {
        let zero = self.dx.i32(0);
        let nonzero = self.compare(block, Predicate::Ne, value, zero);
        self.set_scc(block, nonzero);
    }

    /// The bitwise operation `op` (`and`, `andn2`, ...) of two words.
    fn bitwise(&mut self, block: usize, op: &str, a: Value, b: Value) -> Option<Value> {
        let all = self.dx.i32(u32::MAX);
        let not = |l: &mut Self, v: Value| l.bin(block, BinOp::Xor, v, all);
        Some(match op {
            "and" => self.bin(block, BinOp::And, a, b),
            "or" => self.bin(block, BinOp::Or, a, b),
            "xor" => self.bin(block, BinOp::Xor, a, b),
            "andn2" => {
                let nb = not(self, b);
                self.bin(block, BinOp::And, a, nb)
            }
            "orn2" => {
                let nb = not(self, b);
                self.bin(block, BinOp::Or, a, nb)
            }
            "nand" => {
                let v = self.bin(block, BinOp::And, a, b);
                not(self, v)
            }
            "nor" => {
                let v = self.bin(block, BinOp::Or, a, b);
                not(self, v)
            }
            "xnor" => {
                let v = self.bin(block, BinOp::Xor, a, b);
                not(self, v)
            }
            _ => return None,
        })
    }

    /// `(1 << width) - 1`, all ones from 32 bits up (`low_mask`).
    fn low_mask(&mut self, block: usize, width: Value) -> Value {
        let one = self.dx.i32(1);
        let shifted = self.shift(block, BinOp::Shl, one, width);
        let mask = self.bin(block, BinOp::Sub, shifted, one);
        let limit = self.dx.i32(32);
        let wide = self.compare(block, Predicate::Uge, width, limit);
        let all = self.dx.i32(u32::MAX);
        self.select(block, wide, all, mask)
    }

    /// `(a >> (b & 31)) & low_mask((b >> 16) & 127)`, the field `s_bfe_u32` takes.
    fn field(&mut self, block: usize, a: Value, b: Value) -> Value {
        let (five, sixteen, seven) = (self.dx.i32(31), self.dx.i32(16), self.dx.i32(127));
        let offset = self.bin(block, BinOp::And, b, five);
        let shifted = self.bin(block, BinOp::LShr, a, offset);
        let width = self.bin(block, BinOp::LShr, b, sixteen);
        let width = self.bin(block, BinOp::And, width, seven);
        let mask = self.low_mask(block, width);
        self.bin(block, BinOp::And, shifted, mask)
    }

    /// A shift by the low five bits of `b`, as the HLSL masks it.
    fn shift(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        let mask = self.dx.i32(31);
        let amount = self.bin(block, BinOp::And, b, mask);
        self.bin(block, op, a, amount)
    }

    /// `tb_shr64`: `{hi:lo} >> (n & 63)`, arithmetic when `signed`.
    pub(super) fn shr64(&mut self, block: usize, lo: Value, hi: Value, n: Value, signed: bool) -> [Value; 2] {
        let (sixty_three, thirty_one, thirty_two, zero) =
            (self.dx.i32(63), self.dx.i32(31), self.dx.i32(32), self.dx.i32(0));
        let n = self.bin(block, BinOp::And, n, sixty_three);
        let fill = if signed { self.bin(block, BinOp::AShr, hi, thirty_one) } else { zero };
        let k = self.bin(block, BinOp::And, n, thirty_one);
        let upper = self.shift(block, if signed { BinOp::AShr } else { BinOp::LShr }, hi, k);
        let down = self.shift(block, BinOp::LShr, lo, k);
        let back = self.bin(block, BinOp::Sub, thirty_two, k);
        let carried = self.shift(block, BinOp::Shl, hi, back);
        let joined = self.bin(block, BinOp::Or, down, carried);
        let wide = self.compare(block, Predicate::Uge, n, thirty_two);
        let low = self.select(block, wide, upper, joined);
        let high = self.select(block, wide, fill, upper);
        let none = self.compare(block, Predicate::Eq, n, zero);
        [self.select(block, none, lo, low), self.select(block, none, hi, high)]
    }

    /// `tb_field64`: the bit field of `{hi:lo}` that `control` names
    /// (offset in bits 0-5, width in bits 16-22), sign-extended when `signed`.
    fn field64(&mut self, block: usize, lo: Value, hi: Value, control: Value, signed: bool) -> [Value; 2] {
        let (sixty_three, sixteen, mask7, sixty_four) =
            (self.dx.i32(63), self.dx.i32(16), self.dx.i32(127), self.dx.i32(64));
        let (zero, one, thirty_two, all) = (self.dx.i32(0), self.dx.i32(1), self.dx.i32(32), self.dx.i32(u32::MAX));
        let offset = self.bin(block, BinOp::And, control, sixty_three);
        let width = self.bin(block, BinOp::LShr, control, sixteen);
        let width = self.bin(block, BinOp::And, width, mask7);
        let room = self.bin(block, BinOp::Sub, sixty_four, offset);
        let narrower = self.compare(block, Predicate::Ult, width, room);
        let width = self.select(block, narrower, width, room);
        let [vx, vy] = self.shr64(block, lo, hi, offset, false);
        let empty = self.compare(block, Predicate::Eq, width, zero);
        let top = self.bin(block, BinOp::Sub, width, one);
        let bit = self.select(block, empty, zero, top);
        let fill = if signed {
            let in_low = self.compare(block, Predicate::Ult, bit, thirty_two);
            let word = self.select(block, in_low, vx, vy);
            let sign = self.shift(block, BinOp::LShr, word, bit);
            let sign = self.bin(block, BinOp::And, sign, one);
            let set = self.compare(block, Predicate::Ne, sign, zero);
            self.select(block, set, all, zero)
        } else {
            zero
        };
        let full_low = self.compare(block, Predicate::Uge, width, thirty_two);
        let low_bits = self.shift(block, BinOp::Shl, one, width);
        let low_bits = self.bin(block, BinOp::Sub, low_bits, one);
        let mask_x = self.select(block, full_low, all, low_bits);
        let high_width = self.bin(block, BinOp::Sub, width, thirty_two);
        let high_bits = self.shift(block, BinOp::Shl, one, high_width);
        let high_bits = self.bin(block, BinOp::Sub, high_bits, one);
        let small = self.compare(block, Predicate::Ule, width, thirty_two);
        let mask_y = self.select(block, small, zero, high_bits);
        let full = self.compare(block, Predicate::Eq, width, sixty_four);
        let mask_y = self.select(block, full, all, mask_y);
        let pick = |l: &mut Self, v: Value, mask: Value| {
            let kept = l.bin(block, BinOp::And, v, mask);
            let not = l.bin(block, BinOp::Xor, mask, all);
            let filled = l.bin(block, BinOp::And, fill, not);
            let r = l.bin(block, BinOp::Or, kept, filled);
            l.select(block, empty, zero, r)
        };
        [pick(self, vx, mask_x), pick(self, vy, mask_y)]
    }

    /// Two-source scalar instructions.
    pub(super) fn sop2(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (s, d) = (&ins.src, ins.dst[0]);
        let a = self.read(block, &s[0])?;
        let b = self.read(block, &s[1])?;
        let op = m.trim_start_matches("s_").trim_end_matches("_b32").trim_end_matches("_b64");
        if let Some(low) = self.bitwise(block, op, a, b) {
            if m.ends_with("_b64") {
                let ah = self.read(block, &hi(&s[0]))?;
                let bh = self.read(block, &hi(&s[1]))?;
                let high = self.bitwise(block, op, ah, bh).ok_or("direct: 64-bit bitwise without its high half")?;
                let either = self.bin(block, BinOp::Or, low, high);
                self.write_scalar(block, &d, low)?;
                self.write_scalar(block, &hi(&d), high)?;
                self.scc_nonzero(block, either);
            } else {
                self.write_scalar(block, &d, low)?;
                self.scc_nonzero(block, low);
            }
            return Ok(block);
        }
        if matches!(m, "s_lshr_b64" | "s_ashr_i64" | "s_bfe_u64" | "s_bfe_i64") {
            let ah = self.read(block, &hi(&s[0]))?;
            let signed = m.ends_with("i64");
            let [low, high] = if m.starts_with("s_bfe") {
                self.field64(block, a, ah, b, signed)
            } else {
                self.shr64(block, a, ah, b, signed)
            };
            let either = self.bin(block, BinOp::Or, low, high);
            self.scc_nonzero(block, either);
            self.write_scalar(block, &d, low)?;
            self.write_scalar(block, &hi(&d), high)?;
            return Ok(block);
        }
        if m == "s_lshl_b64" {
            let ah = self.read(block, &hi(&s[0]))?;
            let (sixty_three, thirty_one, thirty_two, zero) =
                (self.dx.i32(63), self.dx.i32(31), self.dx.i32(32), self.dx.i32(0));
            let n = self.bin(block, BinOp::And, b, sixty_three);
            let k = self.bin(block, BinOp::And, b, thirty_one);
            let wide = self.compare(block, Predicate::Uge, n, thirty_two);
            let shifted = self.shift(block, BinOp::Shl, a, k);
            let low = self.select(block, wide, zero, shifted);
            let past = self.bin(block, BinOp::Sub, n, thirty_two);
            let from_low = self.shift(block, BinOp::Shl, a, past);
            let up = self.shift(block, BinOp::Shl, ah, k);
            let back = self.bin(block, BinOp::Sub, thirty_two, k);
            let carried = self.shift(block, BinOp::LShr, a, back);
            let joined = self.bin(block, BinOp::Or, up, carried);
            let high = self.select(block, wide, from_low, joined);
            let none = self.compare(block, Predicate::Eq, n, zero);
            let high = self.select(block, none, ah, high);
            let either = self.bin(block, BinOp::Or, low, high);
            self.scc_nonzero(block, either);
            self.write_scalar(block, &d, low)?;
            self.write_scalar(block, &hi(&d), high)?;
            return Ok(block);
        }
        if m == "s_cselect_b64" {
            let ah = self.read(block, &hi(&s[0]))?;
            let bh = self.read(block, &hi(&s[1]))?;
            let set = self.scc_set(block);
            let low = self.select(block, set, a, b);
            let high = self.select(block, set, ah, bh);
            self.write_scalar(block, &d, low)?;
            self.write_scalar(block, &hi(&d), high)?;
            return Ok(block);
        }
        let scc = self.body.read(Reg::Scc, block);
        let one = self.dx.i32(1);
        let carry_in = self.bin(block, BinOp::And, scc, one);
        let result = match m {
            "s_add_u32" | "s_add_i32" => self.bin(block, BinOp::Add, a, b),
            "s_sub_u32" | "s_sub_i32" => self.bin(block, BinOp::Sub, a, b),
            "s_addc_u32" => {
                let sum = self.bin(block, BinOp::Add, a, b);
                self.bin(block, BinOp::Add, sum, carry_in)
            }
            "s_subb_u32" => {
                let diff = self.bin(block, BinOp::Sub, a, b);
                self.bin(block, BinOp::Sub, diff, carry_in)
            }
            "s_mul_i32" => self.bin(block, BinOp::Mul, a, b),
            "s_mul_hi_u32" => self.mul_hi(block, a, b, false),
            "s_mul_hi_i32" => self.mul_hi(block, a, b, true),
            "s_lshl_b32" => self.shift(block, BinOp::Shl, a, b),
            "s_lshr_b32" => self.shift(block, BinOp::LShr, a, b),
            "s_ashr_i32" => self.shift(block, BinOp::AShr, a, b),
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let predicate = match m {
                    "s_min_u32" => Predicate::Ult,
                    "s_max_u32" => Predicate::Ugt,
                    "s_min_i32" => Predicate::Slt,
                    _ => Predicate::Sgt,
                };
                let first = self.compare(block, predicate, a, b);
                self.select(block, first, a, b)
            }
            "s_cselect_b32" => {
                let zero = self.dx.i32(0);
                let set = self.compare(block, Predicate::Ne, scc, zero);
                self.select(block, set, a, b)
            }
            "s_bfe_u32" => self.field(block, a, b),
            "s_bfe_i32" => {
                let (k31, sixteen, k127) = (self.dx.i32(31), self.dx.i32(16), self.dx.i32(127));
                let offset = self.bin(block, BinOp::And, b, k31);
                let width = self.bin(block, BinOp::LShr, b, sixteen);
                let width = self.bin(block, BinOp::And, width, k127);
                self.signed_field(block, a, offset, width)
            }
            "s_bfm_b32" => {
                let width = self.shift(block, BinOp::Shl, one, a);
                let mask = self.bin(block, BinOp::Sub, width, one);
                self.shift(block, BinOp::Shl, mask, b)
            }
            "s_pack_ll_b32_b16" => {
                let (low, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
                let lo = self.bin(block, BinOp::And, a, low);
                let up = self.bin(block, BinOp::Shl, b, sixteen);
                self.bin(block, BinOp::Or, lo, up)
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let n = u32::from(m.as_bytes()[6] - b'0');
                let amount = self.dx.i32(n);
                let shifted = self.bin(block, BinOp::Shl, a, amount);
                self.bin(block, BinOp::Add, shifted, b)
            }
            _ => return Err(format!("direct: {m} not ported")),
        };
        // SCC from the original sources, which SDST may alias.
        let zero = self.dx.i32(0);
        let flag = match m {
            "s_add_i32" => Some(self.signed_overflow(block, a, b, result)),
            "s_sub_i32" => {
                let x = self.bin(block, BinOp::Xor, a, b);
                let y = self.bin(block, BinOp::Xor, a, result);
                let both = self.bin(block, BinOp::And, x, y);
                let thirty_one = self.dx.i32(31);
                let sign = self.bin(block, BinOp::LShr, both, thirty_one);
                Some(self.compare(block, Predicate::Ne, sign, zero))
            }
            "s_add_u32" => Some(self.compare(block, Predicate::Ult, result, a)),
            "s_sub_u32" => Some(self.compare(block, Predicate::Ugt, b, a)),
            "s_addc_u32" => {
                let sum = self.bin(block, BinOp::Add, a, b);
                let first = self.compare(block, Predicate::Ult, sum, a);
                let second = self.compare(block, Predicate::Ult, result, sum);
                Some(self.either(block, first, second))
            }
            "s_subb_u32" => {
                let diff = self.bin(block, BinOp::Sub, a, b);
                let first = self.compare(block, Predicate::Ugt, b, a);
                let second = self.compare(block, Predicate::Ugt, carry_in, diff);
                Some(self.either(block, first, second))
            }
            "s_min_i32" => Some(self.compare(block, Predicate::Slt, a, b)),
            "s_max_i32" => Some(self.compare(block, Predicate::Sgt, a, b)),
            "s_min_u32" => Some(self.compare(block, Predicate::Ult, a, b)),
            "s_max_u32" => Some(self.compare(block, Predicate::Ugt, a, b)),
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_bfe_u32" | "s_bfe_i32" => {
                Some(self.compare(block, Predicate::Ne, result, zero))
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let n = u32::from(m.as_bytes()[6] - b'0');
                Some(self.shift_add_carry(block, a, b, result, n))
            }
            _ => None,
        };
        if let Some(flag) = flag {
            self.set_scc(block, flag);
        }
        self.write_scalar(block, &d, result)?;
        Ok(block)
    }

    /// Whether `a + b = sum` overflowed as signed: the sources agree in sign and
    /// the sum does not (`signed_add_overflow`).
    fn signed_overflow(&mut self, block: usize, a: Value, b: Value, sum: Value) -> Value {
        let all = self.dx.i32(u32::MAX);
        let same = self.bin(block, BinOp::Xor, a, b);
        let same = self.bin(block, BinOp::Xor, same, all);
        let changed = self.bin(block, BinOp::Xor, a, sum);
        let both = self.bin(block, BinOp::And, same, changed);
        let zero = self.dx.i32(0);
        self.compare(block, Predicate::Slt, both, zero)
    }

    /// The carry of `(a << n) + b` taken whole: bits shifted past bit 31, or a
    /// wrapped addition (`shift_add_carry`).
    fn shift_add_carry(&mut self, block: usize, a: Value, b: Value, sum: Value, n: u32) -> Value {
        let back = self.dx.i32(32 - n);
        let lost = self.bin(block, BinOp::LShr, a, back);
        let zero = self.dx.i32(0);
        let shifted_out = self.compare(block, Predicate::Ne, lost, zero);
        let wrapped = self.compare(block, Predicate::Ult, sum, b);
        self.either(block, shifted_out, wrapped)
    }

    /// One-source scalar instructions.
    pub(super) fn sop1(&mut self, i: usize, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (s, d) = (&ins.src, ins.dst[0]);
        if m.contains("_saveexec_") || m.contains("_wrexec_") {
            return self.saveexec(ins, block);
        }
        if m == "s_getpc_b64" {
            // The next instruction's address, relative to the program start.
            let pc = u32::try_from(ins.offset).map_err(|_| "direct: program over 4 GiB")? + 4;
            let (low, zero) = (self.dx.i32(pc), self.dx.i32(0));
            self.write_scalar(block, &d, low)?;
            self.write_scalar(block, &hi(&d), zero)?;
            return Ok(block);
        }
        if s.is_empty() {
            return Err(format!("direct: {m} not ported"));
        }
        let a = self.read(block, &s[0])?;
        match m {
            "s_mov_b32" => self.write_scalar(block, &d, a)?,
            "s_mov_b64" | "s_not_b64" | "s_cmov_b64" => {
                let ah = self.read(block, &hi(&s[0]))?;
                let all = self.dx.i32(u32::MAX);
                let (lo, up) = match m {
                    "s_not_b64" => (self.bin(block, BinOp::Xor, a, all), self.bin(block, BinOp::Xor, ah, all)),
                    "s_cmov_b64" => {
                        let set = self.scc_set(block);
                        let (old, old_hi) = (self.read(block, &d)?, self.read(block, &hi(&d))?);
                        (self.select(block, set, a, old), self.select(block, set, ah, old_hi))
                    }
                    _ => (a, ah),
                };
                if m == "s_not_b64" {
                    let either = self.bin(block, BinOp::Or, lo, up);
                    self.scc_nonzero(block, either);
                }
                self.write_scalar(block, &d, lo)?;
                self.write_scalar(block, &hi(&d), up)?;
            }
            "s_not_b32" => {
                let all = self.dx.i32(u32::MAX);
                let v = self.bin(block, BinOp::Xor, a, all);
                self.write_scalar(block, &d, v)?;
                self.scc_nonzero(block, v);
            }
            "s_cmov_b32" => {
                let set = self.scc_set(block);
                let old = self.read(block, &d)?;
                let v = self.select(block, set, a, old);
                self.write_scalar(block, &d, v)?;
            }
            "s_wqm_b32" | "s_wqm_b64" => return self.whole_quad(ins, block),
            "tb_resolve_readlane" => {
                // The ray resolve's lane read (`ray_resolve::READ_LANE`).
                let lane = self.read(block, &s[1])?;
                let mask = self.dx.i32(31);
                let lane = self.bin(block, BinOp::And, lane, mask);
                let v = self.read_lane(block, a, lane);
                self.write_scalar(block, &d, v)?;
            }
            "s_ff1_i32_b32" => {
                let a = self.counted_word(i, block, &s[0], false).unwrap_or(a);
                let v = self.first_bit_low(block, a);
                self.write_scalar(block, &d, v)?;
            }
            "s_ff0_i32_b32" => {
                let all = self.dx.i32(u32::MAX);
                let na = self.bin(block, BinOp::Xor, a, all);
                let v = self.first_bit_low(block, na);
                self.write_scalar(block, &d, v)?;
            }
            "s_ff1_i32_b64" | "s_ff0_i32_b64" => {
                let all = self.dx.i32(u32::MAX);
                let ballot_high = if m == "s_ff1_i32_b64" { self.counted_word(i, block, &s[0], true) } else { None };
                let mut ah = match ballot_high {
                    Some(word) => word,
                    None => self.read(block, &hi(&s[0]))?,
                };
                let mut lo =
                    if m == "s_ff1_i32_b64" { self.counted_word(i, block, &s[0], false).unwrap_or(a) } else { a };
                if m == "s_ff0_i32_b64" {
                    lo = self.bin(block, BinOp::Xor, lo, all);
                    ah = self.bin(block, BinOp::Xor, ah, all);
                }
                let zero = self.dx.i32(0);
                let low_bit = self.first_bit_low(block, lo);
                let high_bit = self.first_bit_low(block, ah);
                let thirty_two = self.dx.i32(32);
                let high_bit = self.bin(block, BinOp::Add, thirty_two, high_bit);
                let high_set = self.compare(block, Predicate::Ne, ah, zero);
                let v = self.select(block, high_set, high_bit, all);
                let low_set = self.compare(block, Predicate::Ne, lo, zero);
                let v = self.select(block, low_set, low_bit, v);
                self.write_scalar(block, &d, v)?;
            }
            "s_flbit_i32_b32" => {
                let (zero, all, thirty_one) = (self.dx.i32(0), self.dx.i32(u32::MAX), self.dx.i32(31));
                let high = self.first_bit_high(block, a);
                let from_top = self.bin(block, BinOp::Sub, thirty_one, high);
                let none = self.compare(block, Predicate::Eq, a, zero);
                let v = self.select(block, none, all, from_top);
                self.write_scalar(block, &d, v)?;
            }
            "s_flbit_i32_b64" => {
                let ah = self.read(block, &hi(&s[0]))?;
                let (zero, all) = (self.dx.i32(0), self.dx.i32(u32::MAX));
                let (thirty_one, sixty_three) = (self.dx.i32(31), self.dx.i32(63));
                let hb = self.first_bit_high(block, ah);
                let in_high = self.bin(block, BinOp::Sub, thirty_one, hb);
                let lb = self.first_bit_high(block, a);
                let in_low = self.bin(block, BinOp::Sub, sixty_three, lb);
                let low_set = self.compare(block, Predicate::Ne, a, zero);
                let v = self.select(block, low_set, in_low, all);
                let high_set = self.compare(block, Predicate::Ne, ah, zero);
                let v = self.select(block, high_set, in_high, v);
                self.write_scalar(block, &d, v)?;
            }
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => {
                let a = self.counted_word(i, block, &s[0], false).unwrap_or(a);
                let mut v = self.countbits(block, a);
                if m.ends_with("_b64") {
                    let ah = match self.counted_word(i, block, &s[0], true) {
                        Some(word) => word,
                        None => self.read(block, &hi(&s[0]))?,
                    };
                    let high = self.countbits(block, ah);
                    v = self.bin(block, BinOp::Add, v, high);
                }
                self.write_scalar(block, &d, v)?;
                self.scc_nonzero(block, v);
            }
            "s_abs_i32" => {
                let zero = self.dx.i32(0);
                let negative = self.compare(block, Predicate::Slt, a, zero);
                let minus = self.bin(block, BinOp::Sub, zero, a);
                let v = self.select(block, negative, minus, a);
                self.write_scalar(block, &d, v)?;
                self.scc_nonzero(block, v);
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let one = self.dx.i32(1);
                let bit = self.shift(block, BinOp::Shl, one, a);
                let cur = self.read(block, &d)?;
                let v = if m == "s_bitset1_b32" {
                    self.bin(block, BinOp::Or, cur, bit)
                } else {
                    let all = self.dx.i32(u32::MAX);
                    let clear = self.bin(block, BinOp::Xor, bit, all);
                    self.bin(block, BinOp::And, cur, clear)
                };
                self.write_scalar(block, &d, v)?;
            }
            "s_brev_b32" => {
                let v = self.reverse_bits(block, a);
                self.write_scalar(block, &d, v)?;
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let n = self.dx.i32(if m.ends_with("i8") { 24 } else { 16 });
                let up = self.bin(block, BinOp::Shl, a, n);
                let v = self.bin(block, BinOp::AShr, up, n);
                self.write_scalar(block, &d, v)?;
            }
            _ => return Err(format!("direct: {m} not ported")),
        }
        Ok(block)
    }

    /// `s_wqm_*`: each quad's nibble set when any of its bits is. A lane's
    /// own EXEC bit takes the wave's ballot first (`emit_sop1`).
    fn whole_quad(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let em = self.em;
        if em.quad_coverage || em.straight_pixel_quad.is_some() {
            return Err("direct: pixel-quad s_wqm not ported".into());
        }
        let (s, d) = (&ins.src, ins.dst[0]);
        let wide = ins.mnemonic.ends_with("_b64");
        let zero = self.dx.i32(0);
        let a = self.read(block, &s[0])?;
        let (low, high) = if s[0] == Opnd::ExecLo && crate::hlsl::lone_lane::on() {
            let one = self.dx.i32(1);
            (self.bin(block, BinOp::And, a, one), zero)
        } else if s[0] == Opnd::ExecLo && self.lane_bit.is_none() {
            let active = self.active(block);
            let words = self.ballot4(block, active);
            let lane = self.lane_index(block);
            let five = self.dx.i32(5);
            let which = self.bin(block, BinOp::LShr, lane, five);
            let mut word = words[0];
            for (k, &w) in (1u32..).zip(&words[1..]) {
                let at = self.dx.i32(k);
                let here = self.compare(block, Predicate::Eq, which, at);
                word = self.select(block, here, w, word);
            }
            let quad = self.dx.i32(28);
            let shift = self.bin(block, BinOp::And, lane, quad);
            let nibble = self.bin(block, BinOp::LShr, word, shift);
            let fifteen = self.dx.i32(15);
            let nibble = self.bin(block, BinOp::And, nibble, fifteen);
            let on = self.compare(block, Predicate::Ne, nibble, zero);
            let low = self.zext(block, on);
            let mut any = self.dx.int(self.dx.t.i1, 0);
            for w in words {
                let set = self.compare(block, Predicate::Ne, w, zero);
                any = self.either(block, any, set);
            }
            self.set_scc(block, any);
            self.write_scalar(block, &d, low)?;
            if wide {
                self.write_scalar(block, &hi(&d), zero)?;
            }
            return Ok(block);
        } else {
            let high = if wide { self.read(block, &hi(&s[0]))? } else { zero };
            (self.expand_quads(block, a), if wide { self.expand_quads(block, high) } else { zero })
        };
        let either = self.bin(block, BinOp::Or, low, high);
        self.scc_nonzero(block, either);
        self.write_scalar(block, &d, low)?;
        if wide {
            self.write_scalar(block, &hi(&d), high)?;
        }
        Ok(block)
    }

    /// `((w | w >> 1 | w >> 2 | w >> 3) & 0x11111111) * 15`.
    fn expand_quads(&mut self, block: usize, w: Value) -> Value {
        let mut any = w;
        for k in 1..4 {
            let amount = self.dx.i32(k);
            let shifted = self.bin(block, BinOp::LShr, w, amount);
            any = self.bin(block, BinOp::Or, any, shifted);
        }
        let (ones, fifteen) = (self.dx.i32(0x1111_1111), self.dx.i32(15));
        let ones = self.bin(block, BinOp::And, any, ones);
        self.bin(block, BinOp::Mul, ones, fifteen)
    }

    /// `s_<op>_saveexec_*` and `s_<op>_wrexec_*`: EXEC becomes the source
    /// combined with EXEC, the destination gets the old EXEC (or the new one),
    /// SCC says whether any of it is left.
    fn saveexec(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let (s, d) = (&ins.src, ins.dst[0]);
        let wide = m.ends_with("_b64");
        let op = m.split('_').nth(1).ok_or("direct: unnamed saveexec")?;
        let combine = |l: &mut Self, src: Value, exec: Value| -> Result<Value, String> {
            let all = l.dx.i32(u32::MAX);
            let not = |l: &mut Self, v| l.bin(block, BinOp::Xor, v, all);
            Ok(match op {
                "and" | "or" | "xor" | "nand" | "andn2" | "orn2" | "nor" | "xnor" => {
                    l.bitwise(block, op, src, exec).expect("a bitwise operation")
                }
                "andn1" => {
                    let ns = not(l, src);
                    l.bin(block, BinOp::And, ns, exec)
                }
                "orn1" => {
                    let ns = not(l, src);
                    l.bin(block, BinOp::Or, ns, exec)
                }
                _ => return Err(format!("direct: {m} not ported")),
            })
        };
        let exec = self.body.read(Reg::ExecLo, block);
        let src = self.read(block, &s[0])?;
        let low = combine(self, src, exec)?;
        let (exec_hi, high) = if wide {
            let eh = self.body.read(Reg::ExecHi, block);
            let sh = self.read(block, &hi(&s[0]))?;
            (eh, Some(combine(self, sh, eh)?))
        } else {
            (self.dx.i32(0), None)
        };
        let write = m.contains("_wrexec_");
        self.write_scalar(block, &d, if write { low } else { exec })?;
        if let Some(high) = high {
            self.write_scalar(block, &hi(&d), if write { high } else { exec_hi })?;
            self.body.write(Reg::ExecHi, block, high);
        }
        self.body.write(Reg::ExecLo, block, low);
        let mask = match high {
            Some(high) => self.bin(block, BinOp::Or, low, high),
            None => low,
        };
        self.scc_nonzero(block, mask);
        Ok(block)
    }

    /// Whether SCC is set, as an `i1`.
    fn scc_set(&mut self, block: usize) -> Value {
        let scc = self.body.read(Reg::Scc, block);
        let zero = self.dx.i32(0);
        self.compare(block, Predicate::Ne, scc, zero)
    }

    /// Scalar instructions with a 16-bit immediate.
    pub(super) fn sopk(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let d = ins.dst[0];
        let imm = self.dx.i32(crate::rdna2::low_word(ins.aux.imm));
        match m {
            "s_movk_i32" => self.write_scalar(block, &d, imm)?,
            "s_cmovk_i32" => {
                let set = self.scc_set(block);
                let old = self.read(block, &d)?;
                let v = self.select(block, set, imm, old);
                self.write_scalar(block, &d, v)?;
            }
            "s_addk_i32" => {
                let a = self.read(block, &d)?;
                let sum = self.bin(block, BinOp::Add, a, imm);
                let flag = self.signed_overflow(block, a, imm, sum);
                self.set_scc(block, flag);
                self.write_scalar(block, &d, sum)?;
            }
            "s_mulk_i32" => {
                let a = self.read(block, &d)?;
                let v = self.bin(block, BinOp::Mul, a, imm);
                self.write_scalar(block, &d, v)?;
            }
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_getreg_b32" => return self.hwreg(ins, block),
            "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" => {}
            _ if m.starts_with("s_cmpk_") => {
                let a = self.read(block, &d)?;
                let compare = m.replace("s_cmpk_", "s_cmp_");
                let k = Opnd::ConstInt(ins.aux.imm);
                let b = self.read(block, &k)?;
                let flag = self.int_compare(block, &compare, a, b)?;
                self.set_scc(block, flag);
            }
            _ => return Err(format!("direct: {m} not ported")),
        }
        Ok(block)
    }

    /// `s_setreg*` and `s_getreg_b32` on MODE (register 1) or the flat scratch
    /// words, the parts the HLSL models (`tb_fp_mode`, `tb_flat_scratch*`);
    /// other fields keep no state.
    fn hwreg(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let word = ins.raw[0];
        let mask = modeled_hwreg_mask(word);
        if mask == 0 {
            if m == "s_getreg_b32" {
                return Err("direct: s_getreg_b32 of an unmodeled register".into());
            }
            return Ok(block);
        }
        let (id, shift, width) = (word & 63, (word >> 6) & 31, ((word >> 11) & 31) + 1);
        if shift + width > 32 {
            return Err("direct: hardware register field exceeds word".into());
        }
        let reg = Reg::Hw(if id == 1 { 0 } else { 1 + (id & 1) as u8 });
        let old = self.body.read(reg, block);
        let masked = self.dx.i32(mask);
        let amount = self.dx.i32(shift);
        if m == "s_getreg_b32" {
            if mask != u32::MAX >> (32 - width) {
                return Err("direct: unmodeled MODE read field".into());
            }
            let field = self.bin(block, BinOp::LShr, old, amount);
            let field = self.bin(block, BinOp::And, field, masked);
            self.write_scalar(block, &ins.dst[0], field)?;
            return Ok(block);
        }
        let value = if m == "s_setreg_imm32_b32" {
            self.dx.i32(*ins.raw.get(1).ok_or("direct: missing hardware-register literal")?)
        } else {
            self.read(block, &ins.dst[0])?
        };
        let keep = self.dx.i32(!(mask << shift));
        let kept = self.bin(block, BinOp::And, old, keep);
        let field = self.bin(block, BinOp::And, value, masked);
        let field = self.bin(block, BinOp::Shl, field, amount);
        let new = self.bin(block, BinOp::Or, kept, field);
        self.body.write(reg, block, new);
        Ok(block)
    }

    /// Scalar compares into SCC.
    pub(super) fn sopc(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let s = &ins.src;
        let a = self.read(block, &s[0])?;
        let b = self.read(block, &s[1])?;
        let flag = match m {
            "s_bitcmp0_b32" | "s_bitcmp1_b32" => {
                let bit = self.shift(block, BinOp::LShr, a, b);
                let one = self.dx.i32(1);
                let bit = self.bin(block, BinOp::And, bit, one);
                let zero = self.dx.i32(0);
                let p = if m == "s_bitcmp1_b32" { Predicate::Ne } else { Predicate::Eq };
                self.compare(block, p, bit, zero)
            }
            "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                let ah = self.read(block, &hi(&s[0]))?;
                let bh = self.read(block, &hi(&s[1]))?;
                let p = if m == "s_cmp_eq_u64" { Predicate::Eq } else { Predicate::Ne };
                let low = self.compare(block, p, a, b);
                let high = self.compare(block, p, ah, bh);
                if m == "s_cmp_eq_u64" { self.both(block, low, high) } else { self.either(block, low, high) }
            }
            _ => self.int_compare(block, m, a, b)?,
        };
        self.set_scc(block, flag);
        Ok(block)
    }

    /// `s_cmp_<cc>_<ty>` and `v_cmp_<cc>_<ty>` on 32-bit integers (`int_compare`).
    pub(super) fn int_compare(&mut self, block: usize, m: &str, a: Value, b: Value) -> Result<Value, String> {
        let mut parts = m.rsplit('_');
        let ty = parts.next().unwrap_or("");
        let cc = parts.next().unwrap_or("");
        let signed = match ty {
            "i32" | "i16" => true,
            "u32" | "u16" => false,
            _ => return Err(format!("direct: {m} not ported")),
        };
        // A 16-bit compare takes each source's low half, sign-extended when signed.
        let (a, b) = if ty.ends_with("16") {
            let narrow = |l: &mut Self, x: Value| {
                if signed {
                    let sixteen = l.dx.i32(16);
                    let up = l.bin(block, BinOp::Shl, x, sixteen);
                    l.bin(block, BinOp::AShr, up, sixteen)
                } else {
                    let mask = l.dx.i32(0xffff);
                    l.bin(block, BinOp::And, x, mask)
                }
            };
            (narrow(self, a), narrow(self, b))
        } else {
            (a, b)
        };
        let i1 = self.dx.t.i1;
        let predicate = match (cc, signed) {
            ("f", _) => return Ok(self.dx.int(i1, 0)),
            ("tru" | "t", _) => return Ok(self.dx.int(i1, 1)),
            ("eq", _) => Predicate::Eq,
            ("lg" | "ne", _) => Predicate::Ne,
            ("lt", true) => Predicate::Slt,
            ("le", true) => Predicate::Sle,
            ("gt", true) => Predicate::Sgt,
            ("ge", true) => Predicate::Sge,
            ("lt", false) => Predicate::Ult,
            ("le", false) => Predicate::Ule,
            ("gt", false) => Predicate::Ugt,
            ("ge", false) => Predicate::Uge,
            _ => return Err(format!("direct: {m} not ported")),
        };
        Ok(self.compare(block, predicate, a, b))
    }
}
