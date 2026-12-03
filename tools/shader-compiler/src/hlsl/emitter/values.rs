//! Source modifiers, results and comparisons.
use super::*;

impl<'a> Emitter<'a> {
    /// Constant float operand bits with VOP3 abs/neg modifiers folded in.
    pub(in crate::hlsl) fn const_fm_bits(ins: &Insn, i: usize) -> Option<u32> {
        let mut bits = const_f32_bits(ins.src.get(i)?)?;
        if ins.enc == Enc::Vop3 {
            if ins.aux.mask & (1 << i) != 0 {
                bits &= 0x7fff_ffff;
            }
            if ins.aux.mask & (8 << i) != 0 {
                bits ^= 0x8000_0000;
            }
        }
        Some(bits)
    }

    /// Float source with VOP3 abs/neg modifiers applied.
    pub(in crate::hlsl) fn fm(&self, ins: &Insn, i: usize) -> Result<String, String> {
        if let Some(bits) = Self::const_fm_bits(ins, i) {
            return Ok(f32_literal(bits));
        }
        let mask = if ins.enc == Enc::Vop3 { ins.aux.mask } else { 0 };
        Ok(Self::float_source(f(&ins.src[i])?, mask, i))
    }

    pub(in crate::hlsl) fn select_source(ins: &Insn, mut bits: String, source: u8) -> String {
        if ins.enc == Enc::Vop3 {
            if ins.aux.mask & (1 << source) != 0 {
                bits = format!("({bits} & 0x7fffffffu)");
            }
            if ins.aux.mask & (8 << source) != 0 {
                bits = format!("({bits} ^ 0x80000000u)");
            }
        }
        bits
    }

    pub(in crate::hlsl) fn float_source(mut expr: String, mask: u8, i: usize) -> String {
        if mask & (1 << i) != 0 {
            expr = format!("abs({expr})");
        }
        if mask & (8 << i) != 0 {
            expr = format!("(-{expr})");
        }
        expr
    }

    pub(in crate::hlsl) fn float_result(ins: &Insn, mut e: String) -> String {
        if ins.enc == Enc::Vop3 {
            // OMOD scales the rounded result by a power of two. `tb_omod` adjusts
            // the exponent, so the scale can't move into a product and lose an
            // overflow to infinity.
            e = match ins.aux.imm2 {
                1 => format!("tb_omod({e}, 1)"),
                2 => format!("tb_omod({e}, 2)"),
                3 => format!("tb_omod({e}, -1)"),
                _ => e,
            };
            if ins.aux.imm != 0 {
                e = format!("saturate({e})");
            }
        }
        e
    }

    /// An f32 add, subtract or multiply of a register with 0, -0, 1 or -1: the other
    /// source and the `tb_f32_by_constant` form that gives the card's result. Compilers
    /// fold these. DXC's fast math turns `0 - x` into `-x` and `x * 0` into 0; LLVM
    /// turns `x + -0` and `x * 1` into `x` even under `precise`, as IEEE allows with
    /// denormals kept; and RADV loses the sign of a zero even from a `precise` DXIL
    /// result. The card flushes a denormal source to a zero of its sign, passes a
    /// NaN's bits on, and gives NaN for an infinity times 0 (`check_basic_alu_gpu.py`).
    pub(in crate::hlsl) fn constant_operation(ins: &Insn, mnemonic: &str) -> Option<(usize, u32)> {
        let constant = |i: usize| Self::const_fm_bits(ins, i);
        // Forms: 0 x, 1 x + 0, 2 -x, 3 0 - x, 4 x * -1, 5 x * 0, 6 x * -0.
        let added = |bits| match bits {
            0x8000_0000 => Some(0),
            0 => Some(1),
            _ => None,
        };
        let subtracted = |bits| match bits {
            0 => Some(0),
            0x8000_0000 => Some(1),
            _ => None,
        };
        let subtracted_from = |bits| match bits {
            0x8000_0000 => Some(2),
            0 => Some(3),
            _ => None,
        };
        let difference = |minuend: usize| {
            let subtrahend = 1 - minuend;
            constant(subtrahend)
                .and_then(subtracted)
                .map(|form| (minuend, form))
                .or_else(|| constant(minuend).and_then(subtracted_from).map(|form| (subtrahend, form)))
        };
        match mnemonic {
            "v_add_f32" => (0..2).find_map(|i| constant(1 - i).and_then(added).map(|form| (i, form))),
            "v_sub_f32" => difference(0),
            "v_subrev_f32" => difference(1),
            "v_mul_f32" => (0..2).find_map(|i| {
                let form = match constant(1 - i)? {
                    0x3f80_0000 => 0,
                    0xbf80_0000 => 4,
                    0 => 5,
                    0x8000_0000 => 6,
                    _ => return None,
                };
                Some((i, form))
            }),
            _ => None,
        }
    }

    pub(in crate::hlsl) fn fres(&self, ins: &Insn, e: String) -> String {
        format!("asuint({})", Self::float_result(ins, e))
    }

    pub(in crate::hlsl) fn pair_high(&mut self, operand: &Opnd) -> Result<String, String> {
        let high = match operand {
            Opnd::Vgpr(n) => Opnd::Vgpr(n.checked_add(1).ok_or("VGPR pair overflows")?),
            Opnd::Sgpr(0..=104) | Opnd::ExecLo | Opnd::VccLo | Opnd::ConstInt(_) | Opnd::Null => hi(operand),
            Opnd::Sgpr(_)
            | Opnd::VccHi
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => return Err("unsupported 64-bit operand pair".into()),
        };
        self.touch(&high);
        self.numeric_input(&high)
    }

    pub(in crate::hlsl) fn numeric_input(&self, operand: &Opnd) -> Result<String, String> {
        match self.exec_snapshots.word(self.cur_idx, operand) {
            Some(word) => Ok(word),
            None => r(operand),
        }
    }

    pub(in crate::hlsl) fn int_compare(&self, m: &str, a: &Opnd, b: &Opnd) -> Result<String, String> {
        let mut parts = m.rsplit('_');
        let ty = parts.next().unwrap_or("");
        let cc = parts.next().unwrap_or("");
        let (x, y) = match ty {
            "i16" | "u16" => {
                let half = |o: &Opnd| -> Result<String, String> {
                    if matches!(o, Opnd::ConstF32(_)) {
                        return Err("inline float constant in a 16-bit integer compare".into());
                    }
                    let bits = self.numeric_input(o)?;
                    Ok(if ty == "i16" { format!("(asint({bits} << 16) >> 16)") } else { format!("({bits} & 0xffffu)") })
                };
                (half(a)?, half(b)?)
            }
            "i32" => (format!("asint({})", self.numeric_input(a)?), format!("asint({})", self.numeric_input(b)?)),
            "u32" => (self.numeric_input(a)?, self.numeric_input(b)?),
            other => return Err(format!("compare type {other} unsupported")),
        };
        Ok(match cc {
            "f" => "false".into(),
            "lt" => format!("({x} < {y})"),
            "eq" => format!("({x} == {y})"),
            "le" => format!("({x} <= {y})"),
            "gt" => format!("({x} > {y})"),
            "lg" | "ne" => format!("({x} != {y})"),
            "ge" => format!("({x} >= {y})"),
            "tru" | "t" => "true".into(),
            other => return Err(format!("compare cond {other} unsupported")),
        })
    }
}
