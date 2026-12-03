//! Compares, sub-dword operands, and integer operations wider than a register.
use super::*;

impl<'a> Emitter<'a> {
    /// 64-bit shifts.
    pub(in crate::hlsl) fn emit_shift64(&mut self, m: &str, s: &[Opnd], d: Opnd) -> Result<(), String> {
        // 64-bit vector shifts: value and result are register pairs (lo, hi).
        let pair_hi = |o: &Opnd| match o {
            Opnd::Vgpr(n) => Opnd::Vgpr(n + 1),
            other @ (Opnd::Sgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_)) => hi(other),
        };
        self.touch(&pair_hi(&s[1]));
        let (lo, hi_e) = (r(&s[1])?, r(&pair_hi(&s[1]))?);
        let t = self.tmp;
        self.tmp += 1;
        let (rl, rh) = if let Some(k) = const_u32(&s[0]) {
            let sh = k & 63;
            if sh == 0 {
                (lo, hi_e)
            } else {
                match m {
                    "v_lshlrev_b64" => {
                        if sh == 32 {
                            ("0u".into(), lo)
                        } else if sh > 32 {
                            ("0u".into(), format!("({lo} << {}u)", sh - 32))
                        } else {
                            (format!("({lo} << {sh}u)"), format!("(({hi_e} << {sh}u) | ({lo} >> {}u))", 32 - sh))
                        }
                    }
                    "v_lshrrev_b64" => {
                        if sh == 32 {
                            (hi_e, "0u".into())
                        } else if sh > 32 {
                            (format!("({hi_e} >> {}u)", sh - 32), "0u".into())
                        } else {
                            (format!("(({lo} >> {sh}u) | ({hi_e} << {}u))", 32 - sh), format!("({hi_e} >> {sh}u)"))
                        }
                    }
                    _ => {
                        if sh == 32 {
                            (hi_e.clone(), format!("asuint(asint({hi_e}) >> 31)"))
                        } else if sh > 32 {
                            (format!("asuint(asint({hi_e}) >> {}u)", sh - 32), format!("asuint(asint({hi_e}) >> 31)"))
                        } else {
                            (
                                format!("(({lo} >> {sh}u) | ({hi_e} << {}u))", 32 - sh),
                                format!("asuint(asint({hi_e}) >> {sh}u)"),
                            )
                        }
                    }
                }
            }
        } else {
            self.line(&format!(
                "uint t{t}n = ({}) & 63u; uint t{t}k = t{t}n & 31u; uint t{t}r = (32u - t{t}k) & 31u;",
                r(&s[0])?
            ));
            match m {
                "v_lshlrev_b64" => (
                    format!("select(t{t}n >= 32u, 0u, {lo} << t{t}k)"),
                    format!(
                        "select(t{t}n == 0u, {hi_e}, select(t{t}n >= 32u, {lo} << t{t}k, ({hi_e} << t{t}k) | ({lo} >> t{t}r)))"
                    ),
                ),
                "v_lshrrev_b64" => (
                    format!(
                        "select(t{t}n == 0u, {lo}, select(t{t}n >= 32u, {hi_e} >> t{t}k, ({lo} >> t{t}k) | ({hi_e} << t{t}r)))"
                    ),
                    format!("select(t{t}n >= 32u, 0u, {hi_e} >> t{t}k)"),
                ),
                _ => (
                    format!(
                        "select(t{t}n == 0u, {lo}, select(t{t}n >= 32u, asuint(asint({hi_e}) >> t{t}k), ({lo} >> t{t}k) | ({hi_e} << t{t}r)))"
                    ),
                    format!("select(t{t}n >= 32u, asuint(asint({hi_e}) >> 31), asuint(asint({hi_e}) >> t{t}k))"),
                ),
            }
        };
        self.line(&format!("uint t{t}l = {rl}; uint t{t}h = {rh};"));
        self.wv(&d, &format!("t{t}l"))?;
        let dh = pair_hi(&d);
        self.touch(&dh);
        self.wv(&dh, &format!("t{t}h"))
    }

    /// Vector compares into a lane mask.
    pub(in crate::hlsl) fn emit_compare(&mut self, m: &str, s: &[Opnd], d: Opnd, ins: &Insn) -> Result<(), String> {
        let mask = ins.aux.mask;
        let c = if m.ends_with("_i64") || m.ends_with("_u64") {
            self.compare_int64(ins, mask)?
        } else if m.ends_with("_f64") || m.ends_with("_f32") || m.ends_with("_f16") {
            self.compare_float(ins, mask)?
        } else {
            self.int_compare(m, &s[0], &s[1])?
        };
        if self.resolve_wave32 {
            let vote = format!("WaveActiveBallot((exec_lo & tb_lane_bit) != 0u && {c}).x");
            return self.ws(if m.starts_with("v_cmpx_") { &Opnd::ExecLo } else { &d }, &vote);
        }
        if m.starts_with("v_cmpx_") {
            if self.exec_hi_read && !self.one_word_vector_mask() {
                self.line(&format!("exec_lo = ((exec_lo & 1u) & uint({c})); exec_hi = 0u;"));
            } else {
                self.line(&format!("exec_lo = ((exec_lo & 1u) & uint({c}));"));
            }
            return Ok(());
        }
        if self.packed.as_ref().is_some_and(|p| p.ballots.contains(&self.cur_idx)) {
            let t = self.tmp;
            self.tmp += 1;
            self.line(&format!("uint4 t{t}ballot = WaveActiveBallot(((exec_lo & 1u) != 0u) && {c});"));
            self.ws(&d, &format!("t{t}ballot.x"))?;
            return self.ws(&hi(&d), &format!("t{t}ballot.y"));
        }
        self.ws(&d, &format!("((exec_lo & 1u) & uint({c}))"))?;
        if self.one_word_vector_mask() {
            return Ok(());
        } // The next SGPR can hold an independent mask.
        let dh = hi(&d);
        if matches!(dh, Opnd::VccHi) && !self.vcc_hi_read {
            return Ok(());
        }
        if !matches!(dh, Opnd::Null | Opnd::ConstInt(_)) {
            self.touch(&dh);
            self.ws(&dh, "0u")?;
        }
        Ok(())
    }

    /// Operations on bytes and halves of registers.
    pub(in crate::hlsl) fn emit_sdwa(
        &mut self,
        m: &str,
        d: Opnd,
        ins: &Insn,
        sd: u32,
        half_binary: bool,
        unary_op: Option<u8>,
        half_int_src: bool,
        half_int_result: bool,
    ) -> Result<(), String> {
        // SDWA: operate on a selected byte/word of each source. Materialise the selected
        // values into temporaries, then translate the instruction as usual.
        let is_cmp = ins.enc == Enc::Vopc;
        let dst_sel = if is_cmp { 6 } else { (sd >> 8) & 7 };
        if dst_sel == 7 {
            return Err("SDWA destination select 7 is reserved".into());
        }
        let mut c = ins.clone();
        c.aux.sdwa = None;
        if clamped_product24(ins) {
            if sd & 0xc000 != 0 || (sd >> 11) & 3 == 3 {
                return Err("unsupported SDWA destination control for 24-bit multiply".into());
            }
            c.aux.imm = 1; // Saturate the full result before packing the destination.
        }
        // Reuse VOP3 floating modifiers after source selection and before destination packing.
        let half_alu = half_binary
            || half_int_result
            || unary_op.is_some()
            || matches!(m, "v_rcp_f16" | "v_sqrt_f16" | "v_rsq_f16" | "v_exp_f16" | "v_log_f16" | "v_cvt_f32_f16");
        let float_alu = half_alu
            || matches!(
                m,
                "v_add_f32"
                    | "v_sub_f32"
                    | "v_subrev_f32"
                    | "v_mul_f32"
                    | "v_mul_legacy_f32"
                    | "v_min_f32"
                    | "v_max_f32"
                    | "v_fract_f32"
                    | "v_trunc_f32"
                    | "v_ceil_f32"
                    | "v_rndne_f32"
                    | "v_floor_f32"
            );
        // Integer conversions accept floating output modifiers but keep integer source rules.
        let int_to_float = matches!(
            m,
            "v_cvt_f32_i32"
                | "v_cvt_f32_u32"
                | "v_cvt_off_f32_i4"
                | "v_cvt_f32_ubyte0"
                | "v_cvt_f32_ubyte1"
                | "v_cvt_f32_ubyte2"
                | "v_cvt_f32_ubyte3"
        );
        let float_source_modifiers = float_alu || m == "v_cvt_f16_f32";
        let applies_output = float_source_modifiers || int_to_float || half_int_src;
        if !is_cmp && sd & 0xe000 != 0 && !applies_output && !clamped_product24(ins) {
            return Err("unsupported SDWA clamp or output modifier".into());
        }
        if applies_output {
            c.enc = Enc::Vop3;
            c.aux.imm = i64::from((sd >> 13) & 1);
            c.aux.imm2 = i64::from((sd >> 14) & 3);
        }
        if sd & 0x3030_0000 != 0 {
            if !(float_source_modifiers || (is_cmp && (m.ends_with("_f16") || m.ends_with("_f32"))))
                || (m.contains("_class_") && sd & 0x3000_0000 != 0)
            {
                return Err("unsupported SDWA neg/abs for this operand type".into());
            }
            // SDWAB Table 89: convert the independent source fields into the
            // same ABS[1:0], NEG[4:3] mask consumed by the VOP3 comparator.
            for (i, shift) in [(0, 16), (1, 24)] {
                c.aux.mask |= (((sd >> (shift + 5)) & 1) as u8) << i;
                c.aux.mask |= (((sd >> (shift + 4)) & 1) as u8) << (i + 3);
            }
        }
        for (i, shift) in [(0usize, 16u32), (1usize, 24u32)] {
            if i >= c.src.len() {
                continue;
            }
            let sel = (sd >> shift) & 7;
            let sext = (sd >> (shift + 3)) & 1 != 0;
            if sel == 6 {
                continue;
            }
            let mut x = r(&c.src[i])?;
            let half_constant =
                half_int_src || ((is_cmp || half_alu) && m.ends_with("_f16") && (i == 0 || !m.contains("_class_")));
            if half_constant && matches!(c.src[i], Opnd::ConstF32(_)) {
                // The inline constant ROM supplies binary16 before byte/word selection.
                x = format!("tb_f16_rne(asfloat({x}))");
            }
            let (bits, lsb) = match sel {
                0..=3 => (8u32, sel * 8),
                4 | 5 => (16, (sel - 4) * 16),
                _ => return Err(format!("SDWA select {sel} is reserved")),
            };
            let e = if sext {
                format!("asuint(asint({x} << {}) >> {})", 32 - bits - lsb, 32 - bits)
            } else {
                format!("(({x} >> {lsb}) & {:#x}u)", (1u32 << bits) - 1)
            };
            let t = self.tmp;
            self.tmp += 1;
            self.line(&format!("uint tb_s{t} = {e};"));
            c.src[i] = Opnd::Temp(u16::try_from(t).expect("a temporary index"));
        }
        if dst_sel == 6 && !half_round_or_conversion(m) && m != "v_cvt_f16_f32" {
            return self.emit_vec(&c);
        }
        // Partial destination: compute into a temporary, then place the selected
        // byte/word into the register. DST_UNUSED (bits 12:11): 0 = pad with zeros,
        // 1 = sign-extend upwards, 2 = keep the other bits of the destination.
        let t = self.tmp;
        self.tmp += 1;
        self.line(&format!("uint tb_s{t} = 0u;"));
        c.dst = vec![Opnd::Temp(u16::try_from(t).expect("a temporary index"))];
        self.emit_vec(&c)?;
        if dst_sel == 6 {
            // SDWA DWORD writes the entire zero-extended 16-bit result.
            return self.wv(&d, &format!("tb_s{t}"));
        }
        let (bits, lsb) = if dst_sel <= 3 { (8u32, dst_sel * 8) } else { (16, (dst_sel - 4) * 16) };
        let mask = (1u32 << bits) - 1;
        let val = format!("(tb_s{t} & {mask:#x}u)");
        let e = match (sd >> 11) & 3 {
            0 => format!("({val} << {lsb})"),
            1 => format!("asuint(asint({val} << {}) >> {})", 32 - bits, 32 - bits - lsb),
            2 => {
                self.touch(&d);
                format!("((({}) & {:#x}u) | ({val} << {lsb}))", r(&d)?, !(mask << lsb))
            }
            _ => return Err("SDWA DST_UNUSED 3 is reserved".into()),
        };
        self.wv(&d, &e)
    }

    /// Multiply two words and add a 64-bit value.
    pub(in crate::hlsl) fn emit_mad64(&mut self, m: &str, s: &[Opnd], d: Opnd, ins: &Insn) -> Result<(), String> {
        let signed = m == "v_mad_i64_i32";
        let Opnd::Vgpr(low) = d else {
            return Err("expected VGPR pair".into());
        };
        let high = Opnd::Vgpr(low.checked_add(1).ok_or("VGPR pair overflows")?);
        // LLVM writes the carry to the null register when it is unused.
        let cout = match (ins.raw[0] >> 8) & 127 {
            n @ 0..=104 => Opnd::Sgpr(u8::try_from(n).expect("0..=104")),
            106 => Opnd::VccLo,
            125 => Opnd::Null,
            _ => return Err("unsupported multiply-add carry destination".into()),
        };
        if ins.raw[0] & 0x8000 != 0 || ins.raw[1] >> 27 != 0 {
            return Err("unsupported multiply-add modifiers".into());
        }
        let (a, b, c, ch) = (r(&s[0])?, r(&s[1])?, r(&s[2])?, self.pair_high(&s[2])?);
        let t = self.tmp;
        self.tmp += 1;
        // The low product word is the same for signed and unsigned inputs;
        // the signed high word comes from the signed 32x32 product.
        if signed {
            self.line(&format!("uint t{t}phi = tb_mulhi_i32({a}, {b}); uint t{t}lo = {a} * {b} + {c};"));
            self.line(&format!("uint t{t}hi = t{t}phi + {ch} + uint(t{t}lo < {c});"));
            self.line(&format!("uint t{t}co = (((t{t}phi ^ t{t}hi) & ({ch} ^ t{t}hi)) >> 31);"));
        } else {
            self.line(&format!("uint t{t}lo = {a} * {b} + {c}; uint t{t}sum = tb_mulhi_u32({a}, {b}) + {ch};"));
            self.line(&format!(
                "uint t{t}hi = t{t}sum + uint(t{t}lo < {c}); uint t{t}co = uint(t{t}sum < {ch} || t{t}hi < t{t}sum);"
            ));
        }
        self.wv(&d, &format!("t{t}lo"))?;
        self.touch(&high);
        self.wv(&high, &format!("t{t}hi"))?;
        if cout == Opnd::Null {
            return Ok(());
        }
        if self.resolve_wave32 {
            return self.ws(&cout, &format!("WaveActiveBallot((exec_lo & tb_lane_bit) != 0u && t{t}co != 0u).x"));
        }
        self.ws(&cout, &format!("(exec_lo & 1u) * t{t}co"))?;
        if self.one_word_vector_mask() {
            return Ok(());
        }
        let ch = hi(&cout);
        if matches!(ch, Opnd::VccHi) && !self.vcc_hi_read {
            return Ok(());
        }
        self.ws(&ch, "0u")
    }

    /// Packed 2x f16/i16/u16, 4x i8/u8, and 8x i4/u4 dot products with accumulate.
    pub(in crate::hlsl) fn emit_dot(&mut self, m: &str, s: &[Opnd], d: Opnd, ins: &Insn) -> Result<(), String> {
        if m == "v_dot2c_f32_f16" {
            if ins.enc != Enc::Vop2 || ins.aux.sdwa.is_some() {
                return Err("unsupported float16 dot product encoding".into());
            }
            self.touch(&d);
            return self.wv(&d, &format!("tb_dot2_f16({}, {}, {})", r(&s[0])?, r(&s[1])?, r(&d)?));
        }
        let compact = ins.enc == Enc::Vop2 && ins.aux.sdwa.is_none();
        let (w0, w1) = (ins.raw[0], ins.raw.get(1).copied().unwrap_or(0));
        let clamp = !compact && (w0 & 0x8000 != 0);
        let opsel = if compact { 0 } else { (w0 >> 11) & 7 };
        let opsel_hi = if compact { 3 } else { ((w1 >> 27) & 3) | (((w0 >> 14) & 1) << 2) };
        let neg_lo = if compact { 0 } else { (w1 >> 29) & 7 };
        let neg_hi = if compact { 0 } else { (w0 >> 8) & 7 };
        if m == "v_dot2_f32_f16" {
            // Native RDNA2 execution (tools/native_rdna2/check_translated.py): op_sel and
            // op_sel_hi pick each product's halves, neg_lo and neg_hi negate them, and on the
            // f32 S2 neg_hi takes the absolute value before neg_lo negates. Clamp changes
            // nothing. The modified words go to the exact helper.
            let pack = |expr: &str, i: u32| -> String {
                let half = |hi: u32, neg: u32| {
                    let h = if hi != 0 { format!("(({expr}) >> 16)") } else { format!("(({expr}) & 0xffffu)") };
                    if neg != 0 { format!("({h} ^ 0x8000u)") } else { h }
                };
                let lo = half((opsel >> i) & 1, (neg_lo >> i) & 1);
                let hi = half((opsel_hi >> i) & 1, (neg_hi >> i) & 1);
                format!("({lo} | ({hi} << 16))")
            };
            let (a, b, c) = (r(&s[0])?, r(&s[1])?, r(&s[2])?);
            let value = if neg_lo == 0 && neg_hi == 0 && (opsel & 3) == 0 && (opsel_hi & 3) == 3 {
                format!("tb_dot2_f16({a}, {b}, {c})")
            } else {
                let mut acc = c;
                if (neg_hi >> 2) & 1 != 0 {
                    acc = format!("({acc} & 0x7fffffffu)");
                }
                if (neg_lo >> 2) & 1 != 0 {
                    acc = format!("({acc} ^ 0x80000000u)");
                }
                format!("tb_dot2_f16({}, {}, {acc})", pack(&a, 0), pack(&b, 1))
            };
            return self.wv(&d, &value);
        }
        if neg_lo != 0 || neg_hi != 0 {
            return Err("unsupported integer dot product modifiers".into());
        }
        let select_halves = |expr: String, i: usize| -> String {
            match ((opsel >> i) & 1, (opsel_hi >> i) & 1) {
                (0, 1) => expr,
                (1, 0) => format!("(({expr} >> 16u) | ({expr} << 16u))"),
                (0, 0) => format!("(({expr} & 65535u) * 0x10001u)"),
                _ => format!("(({expr} >> 16u) * 0x10001u)"),
            }
        };
        let lhs = select_halves(r(&s[0])?, 0);
        let rhs = select_halves(r(&s[1])?, 1);
        let acc = r(if compact { &d } else { &s[2] })?;
        if compact {
            self.touch(&d);
        }
        let value = match m {
            "v_dot4_i32_i8" | "v_dot4c_i32_i8" => {
                if clamp {
                    format!("tb_dot4_i8_sat({lhs}, {rhs}, {acc})")
                } else if self.fspx_wave.is_some() {
                    format!("asuint(dot4add_i8packed({lhs}, {rhs}, asint({acc})))")
                } else {
                    format!("tb_dot4_i8({lhs}, {rhs}, {acc})")
                }
            }
            "v_dot2_i32_i16" => format!("tb_dot2_i16({lhs}, {rhs}, {acc}, {clamp})"),
            "v_dot2_u32_u16" => format!("tb_dot2_u16({lhs}, {rhs}, {acc}, {clamp})"),
            "v_dot4_u32_u8" => format!("tb_dot4_u8({lhs}, {rhs}, {acc}, {clamp})"),
            "v_dot8_i32_i4" => format!("tb_dot8_i4({lhs}, {rhs}, {acc}, {clamp})"),
            _ => format!("tb_dot8_u4({lhs}, {rhs}, {acc}, {clamp})"),
        };
        self.wv(&d, &value)
    }
}

#[cfg(test)]
#[path = "../../tests/hlsl/sdwa.rs"]
mod tests;
