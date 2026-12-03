//! Floating-point comparisons and 64-bit integer register pairs. Bit operations keep these usable on SM5
//! hardware and preserve both NaN classes without host FP64 arithmetic.
use super::{Emitter, Insn, Opnd, r};

pub(super) const FLOAT_HELPERS: &str = r#"
// Computed without branches: a program inlines this hundreds of times, and
// each branch adds blocks for DXC to analyse.
uint tb_float_relation(uint2 a, uint2 b, uint sign, uint infinity, uint minNormal, bool keepDenormals) {
    uint ax = a.y & (sign-1u), bx = b.y & (sign-1u);
    uint unordered = uint(ax > infinity) | (uint(ax == infinity) & uint(a.x != 0u)) |
        uint(bx > infinity) | (uint(bx == infinity) & uint(b.x != 0u));
    // All ones keeps an operand; zero flushes a denormal.
    uint flush = uint(!keepDenormals);
    uint keepA = (flush & uint(ax < minNormal)) - 1u, keepB = (flush & uint(bx < minNormal)) - 1u;
    a.x &= keepA; ax &= keepA; b.x &= keepB; bx &= keepB;
    uint negA = uint((a.y & sign) != 0u), negB = uint((b.y & sign) != 0u);
    uint same = uint(negA == negB);
    uint equal = uint((ax | a.x | bx | b.x) == 0u) | (same & uint(ax == bx) & uint(a.x == b.x));
    uint below = uint(ax < bx) | (uint(ax == bx) & uint(a.x < b.x));
    // Unlike signs order by A's sign; like signs by magnitude, reversed below zero.
    uint less = ((same ^ 1u) & negA) | (same & (below ^ negA));
    uint ordered = equal * 2u + (equal ^ 1u) * (4u - 3u * less);
    return unordered * 8u + (unordered ^ 1u) * ordered;
}
bool tb_class_f64(uint2 bits, uint mask) {
    // Fold payload bits below bit 32 into the least significant fraction
    // bit. The quiet bit, exponent, sign and test for zero are preserved.
    return tb_cmp_class(bits.y | uint(bits.x != 0u), mask, 20u, 2047u);
}
"#;

pub(super) fn sign_modifiers(mut bits: String, sign: u32, absolute: bool, negate: bool) -> String {
    if absolute {
        bits = format!("({bits} & {:#x}u)", sign - 1);
    }
    if negate {
        bits = format!("({bits} ^ {sign:#x}u)");
    }
    bits
}

impl Emitter<'_> {
    pub(in crate::hlsl) fn compare_pair(&mut self, operand: &Opnd, ty: &str) -> Result<(String, String), String> {
        let constant = match *operand {
            Opnd::Literal(bits) => Some(match ty {
                "f64" => u64::from(bits) << 32,
                "i64" => i64::from(bits.cast_signed()).cast_unsigned(),
                _ => u64::from(bits),
            }),
            // RDNA2 ISA table 20 defines the double-precision ROM entry for
            // 1/(2*pi) independently of the rounded single-precision value.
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
            return Ok((format!("{:#x}u", (bits & 0xffff_ffff) as u32), format!("{:#x}u", bits >> 32)));
        }
        Ok((self.numeric_input(operand)?, self.pair_high(operand)?))
    }

    pub(super) fn compare_float(&mut self, ins: &Insn, mask: u8) -> Result<String, String> {
        let (sign, infinity, min_normal, input_mode) = if ins.mnemonic.ends_with("_f64") {
            (0x8000_0000, 0x7ff0_0000, 0x0010_0000, 0x40)
        } else if ins.mnemonic.ends_with("_f32") {
            (0x8000_0000, 0x7f80_0000, 0x0080_0000, 0x10)
        } else {
            (0x8000, 0x7c00, 0x0400, 0x40)
        };
        let mut source = |i: usize| -> Result<String, String> {
            let operand = &ins.src[i];
            let (low, high) = if ins.mnemonic.ends_with("_f64") {
                self.compare_pair(operand, "f64")?
            } else if sign == 0x8000 && matches!(operand, Opnd::ConstF32(_)) {
                ("0u".into(), format!("tb_f16_rne(asfloat({}))", r(operand)?))
            } else {
                ("0u".into(), r(operand)?)
            };
            let high = sign_modifiers(high, sign, mask & (1 << i) != 0, mask & (8 << i) != 0);
            Ok(format!("uint2({low}, {high})"))
        };
        // Binary16 predicates straddle two opcode blocks. The upper block
        // complements each ordered predicate and includes the unordered case.
        let pred = if sign == 0x8000 { (ins.op & 7) | ((ins.op >> 2) & 8) } else { ins.op & 15 };
        if !ins.mnemonic.contains("_class_") {
            if pred == 0 {
                return Ok("false".into());
            }
            if pred == 15 {
                return Ok("true".into());
            }
        }
        let a = source(0)?;
        if ins.mnemonic.contains("_class_") {
            // Classification uses the original bits even in flush-to-zero modes.
            let classes = r(&ins.src[1])?;
            return Ok(if ins.mnemonic.ends_with("_f64") {
                format!("tb_class_f64({a}, {classes})")
            } else {
                let (fraction, exponent) = if sign == 0x8000 { (10, 31) } else { (23, 255) };
                format!("tb_cmp_class(({a}).y, {classes}, {fraction}u, {exponent}u)")
            });
        }
        let b = source(1)?;
        let mode = if self.regs.contains("tb_fp_mode") { "tb_fp_mode" } else { "0xc0u" };
        // See above: `pred` already computed before `source(0)`.
        Ok(format!(
            "((tb_float_relation({a}, {b}, {sign:#x}u, {infinity:#x}u, {min_normal:#x}u, ({mode} & {input_mode:#x}u) != 0u) & {pred}u) != 0u)"
        ))
    }

    pub(super) fn compare_int64(&mut self, ins: &Insn, mask: u8) -> Result<String, String> {
        let ty = if ins.mnemonic.ends_with("_i64") { "i64" } else { "u64" };
        let (a, ah) = self.compare_pair(&ins.src[0], ty)?;
        if mask != 0 {
            return Err("unsupported 64-bit integer compare modifiers".into());
        }
        let (b, bh) = self.compare_pair(&ins.src[1], ty)?;
        let (high_a, high_b) =
            if ty == "i64" { (format!("asint({ah})"), format!("asint({bh})")) } else { (ah.clone(), bh.clone()) };
        Ok(match ins.op & 7 {
            0 => "false".into(),
            7 => "true".into(),
            2 => format!("((({ah} ^ {bh}) | ({a} ^ {b})) == 0u)"),
            5 => format!("((({ah} ^ {bh}) | ({a} ^ {b})) != 0u)"),
            pred => {
                let (high, low) = match pred {
                    1 => ("<", "<"),
                    3 => ("<", "<="),
                    4 => (">", ">"),
                    6 => (">", ">="),
                    _ => unreachable!(),
                };
                format!("or({high_a} {high} {high_b}, and({ah} == {bh}, {a} {low} {b}))")
            }
        })
    }
}

#[cfg(test)]
#[path = "../tests/hlsl/compare.rs"]
mod tests;
