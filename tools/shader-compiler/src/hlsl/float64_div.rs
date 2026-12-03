//! RDNA 2 floating-point division helpers (`v_div_scale_*`, `v_div_fmas_*`,
//! `v_div_fixup_*`) and `v_trig_preop_f64`.
use super::float64_arith::{read_f64_src, write_f64_dst};
use super::{Emitter, Enc, Insn, Opnd, hi, name, r};

pub(super) const HELPERS: &str = r#"
// x * 2^k, rounded to nearest even. Infinity, NaN and zero are unchanged.
uint tb_f32_scale(uint x, int k) {
    uint sign = x & 0x80000000u, e = (x >> 23) & 0xffu, m = x & 0x7fffffu;
    if (e == 0xffu || (x & 0x7fffffffu) == 0u) return x;
    // Biased exponent E of the 24-bit significand sig.
    int E = int(e);
    uint sig = m | 0x800000u;
    if (e == 0u) {
        uint p = firstbithigh(m);
        sig = m << (23u - p);
        E = int(p) - 22;
    }
    E += k;
    if (E >= 255) return sign | 0x7f800000u;
    if (E >= 1) return sign | (uint(E) << 23) | (sig & 0x7fffffu);
    uint sh = uint(1 - E);
    if (sh > 24u) return sign;
    uint q = sig >> sh, rem = sig & ((1u << sh) - 1u), half = 1u << (sh - 1u);
    return sign | (q + ((rem > half || (rem == half && (q & 1u) != 0u)) ? 1u : 0u));
}
uint tb_f32_denorm(uint x, bool keep) { return keep || (x & 0x7f800000u) != 0u ? x : x & 0x80000000u; }
// V_DIV_SCALE as native RDNA2 execution measured it under every MODE value
// (tools/native_rdna2/check_translated.py): MODE's denormal bits flush the
// sources and the result, and the tests compare the raw exponent fields, a
// denormal's being 0. A zero S1 or S2 gives NaN, with VCC still from the
// exponents. Past an exponent difference of 96 (f32) or 768 (f64) either
// way the quotient counts as out of range; an S1 exponent of 253 (2045) or
// more, as one whose reciprocal is denormal; and an S2 exponent of 24 (53) or
// less, as one that could lose bits. The scale is 2^64 (2^128).
uint tb_div_scale_f32(uint s0, uint s1, uint s2, uint mode, out uint vccBit) {
    bool keepIn = (mode & 0x10u) != 0u;
    s0 = tb_f32_denorm(s0, keepIn); s1 = tb_f32_denorm(s1, keepIn); s2 = tb_f32_denorm(s2, keepIn);
    int e1 = int((s1 >> 23) & 0xffu), e2 = int((s2 >> 23) & 0xffu), d = e2 - e1;
    vccBit = 0u;
    if ((s1 & 0x7fffffffu) == 0u || (s2 & 0x7fffffffu) == 0u) {
        vccBit = abs(d) >= 96 ? 1u : 0u;
        return 0xffc00000u;
    }
    uint r = s0;
    if (d >= 96) {
        vccBit = 1u;
        if (s0 == s1) r = tb_f32_scale(s0, 64);
    } else if (e1 == 0) {
        r = tb_f32_scale(s0, 64);
    } else if (e1 >= 253 && d <= -96) {
        vccBit = 1u;
        if (s0 == s1) r = tb_f32_scale(s0, -64);
    } else if (e1 >= 253) {
        r = tb_f32_scale(s0, -64);
    } else if (d <= -96) {
        vccBit = 1u;
        if (s0 == s2) r = tb_f32_scale(s0, 64);
    } else if (e2 <= 24) {
        r = tb_f32_scale(s0, 64);
    }
    return tb_f32_denorm(r, (mode & 0x20u) != 0u);
}
uint2 tb_div_scale_f64(uint2 s0, uint2 s1, uint2 s2, uint mode, out uint vccBit) {
    s0 = tb_f64_flush(s0, mode); s1 = tb_f64_flush(s1, mode); s2 = tb_f64_flush(s2, mode);
    int e1 = int((s1.y >> 20) & 0x7ffu), e2 = int((s2.y >> 20) & 0x7ffu), d = e2 - e1;
    vccBit = 0u;
    if (((s1.y & 0x7fffffffu) | s1.x) == 0u || ((s2.y & 0x7fffffffu) | s2.x) == 0u) {
        vccBit = abs(d) >= 768 ? 1u : 0u;
        return uint2(0u, 0xfff80000u);
    }
    // tb_f64_ldexp under MODE 0xc0 rounds to nearest even and keeps denormals.
    uint2 r = s0;
    if (d >= 768) {
        vccBit = 1u;
        if (all(s0 == s1)) r = tb_f64_ldexp(s0, 128, 0xc0u);
    } else if (e1 == 0) {
        r = tb_f64_ldexp(s0, 128, 0xc0u);
    } else if (e1 >= 2045 && d <= -768) {
        vccBit = 1u;
        if (all(s0 == s1)) r = tb_f64_ldexp(s0, -128, 0xc0u);
    } else if (e1 >= 2045) {
        r = tb_f64_ldexp(s0, -128, 0xc0u);
    } else if (d <= -768) {
        vccBit = 1u;
        if (all(s0 == s2)) r = tb_f64_ldexp(s0, 128, 0xc0u);
    } else if (e2 <= 53) {
        r = tb_f64_ldexp(s0, 128, 0xc0u);
    }
    return tb_f64_out(r, mode);
}
// V_DIV_FIXUP as native RDNA2 execution measured it under every MODE value:
// MODE's input denormal bit flushes S1 and S2, never S0. A signaling NaN
// source passes through unchanged unless MODE.IEEE is set. A quotient past
// the range of S2 / S1 (an exponent difference of -151, or -1076 for f64,
// or less) underflows; an infinite or NaN S0 overflows. Both round by MODE.
// Otherwise the result is S0 with the quotient's sign.
uint tb_div_fixup_f32(uint s0, uint s1, uint s2, uint mode) {
    bool keepIn = (mode & 0x10u) != 0u;
    s1 = tb_f32_denorm(s1, keepIn); s2 = tb_f32_denorm(s2, keepIn);
    uint sign = (s1 ^ s2) & 0x80000000u;
    uint e1 = (s1 >> 23) & 0xffu, m1 = s1 & 0x7fffffu;
    uint e2 = (s2 >> 23) & 0xffu, m2 = s2 & 0x7fffffu;
    bool n1 = e1 == 0xffu && m1 != 0u, n2 = e2 == 0xffu && m2 != 0u;
    uint quiet = (mode & 0x200u) != 0u ? 0x400000u : 0u;
    if (n2) return s2 | quiet;
    if (n1) return s1 | quiet;
    bool z1 = (s1 & 0x7fffffffu) == 0u, z2 = (s2 & 0x7fffffffu) == 0u;
    bool i1 = e1 == 0xffu && m1 == 0u, i2 = e2 == 0xffu && m2 == 0u;
    if ((z1 && z2) || (i1 && i2)) return 0xffc00000u;
    if (z1 || i2) return sign | 0x7f800000u;
    if (i1 || z2) return sign;
    uint rmode = mode & 3u;
    bool away = (rmode == 1u && sign == 0u) || (rmode == 2u && sign != 0u);
    if (int(e2) - int(e1) <= -151) return sign | (away && (mode & 0x20u) != 0u ? 1u : 0u);
    if (((s0 >> 23) & 0xffu) == 0xffu) return sign | (rmode == 0u || away ? 0x7f800000u : 0x7f7fffffu);
    return sign | (s0 & 0x7fffffffu);
}
// The f16 form has no underflow test.
uint tb_div_fixup_f16(uint s0, uint s1, uint s2, uint mode) {
    if ((mode & 0x40u) == 0u) {
        if ((s1 & 0x7c00u) == 0u) s1 &= 0x8000u;
        if ((s2 & 0x7c00u) == 0u) s2 &= 0x8000u;
    }
    uint sign = (s1 ^ s2) & 0x8000u;
    uint a1 = s1 & 0x7fffu, a2 = s2 & 0x7fffu;
    uint quiet = (mode & 0x200u) != 0u ? 0x200u : 0u;
    if (a2 > 0x7c00u) return s2 | quiet;
    if (a1 > 0x7c00u) return s1 | quiet;
    if ((a1 == 0u && a2 == 0u) || (a1 == 0x7c00u && a2 == 0x7c00u)) return 0xfe00u;
    if (a1 == 0u || a2 == 0x7c00u) return sign | 0x7c00u;
    if (a1 == 0x7c00u || a2 == 0u) return sign;
    uint rmode = (mode >> 2) & 3u;
    bool away = (rmode == 1u && sign == 0u) || (rmode == 2u && sign != 0u);
    if ((s0 & 0x7c00u) == 0x7c00u) return sign | (rmode == 0u || away ? 0x7c00u : 0x7bffu);
    return sign | (s0 & 0x7fffu);
}
uint2 tb_div_fixup_f64(uint2 s0, uint2 s1, uint2 s2, uint mode) {
    s1 = tb_f64_flush(s1, mode); s2 = tb_f64_flush(s2, mode);
    uint sign = (s1.y ^ s2.y) & 0x80000000u;
    uint e1 = (s1.y >> 20) & 0x7ffu, m1 = (s1.y & 0xfffffu) | s1.x;
    uint e2 = (s2.y >> 20) & 0x7ffu, m2 = (s2.y & 0xfffffu) | s2.x;
    if (e2 == 0x7ffu && m2 != 0u) return tb_f64_qnan(s2, mode);
    if (e1 == 0x7ffu && m1 != 0u) return tb_f64_qnan(s1, mode);
    bool z1 = ((s1.y & 0x7fffffffu) | s1.x) == 0u, z2 = ((s2.y & 0x7fffffffu) | s2.x) == 0u;
    bool i1 = e1 == 0x7ffu && m1 == 0u, i2 = e2 == 0x7ffu && m2 == 0u;
    if ((z1 && z2) || (i1 && i2)) return uint2(0u, 0xfff80000u);
    if (z1 || i2) return uint2(0u, sign | 0x7ff00000u);
    if (i1 || z2) return uint2(0u, sign);
    uint rmode = (mode >> 2) & 3u;
    bool away = (rmode == 1u && sign == 0u) || (rmode == 2u && sign != 0u);
    if (int(e2) - int(e1) <= -1076) return uint2(away && (mode & 0x80u) != 0u ? 1u : 0u, sign);
    if ((s0.y & 0x7ff00000u) == 0x7ff00000u) {
        return rmode == 0u || away ? uint2(0u, sign | 0x7ff00000u) : uint2(0xffffffffu, sign | 0x7fefffffu);
    }
    return uint2(s0.x, sign | (s0.y & 0x7fffffffu));
}
// The exact a * b + c times 2^k, rounded once, keeping denormal sources.
uint tb_f32_fma_scaled(uint a, uint b, uint c, int k, uint mode) {
    uint sa = a & 0x80000000u, sb = b & 0x80000000u, sc = c & 0x80000000u, sp = sa ^ sb;
    uint ea = (a >> 23) & 0xffu, eb = (b >> 23) & 0xffu, ec = (c >> 23) & 0xffu;
    uint ma = a & 0x7fffffu, mb = b & 0x7fffffu, mc = c & 0x7fffffu;
    bool na = ea == 0xffu && ma != 0u, nb = eb == 0xffu && mb != 0u, nc = ec == 0xffu && mc != 0u;
    bool ia = ea == 0xffu && ma == 0u, ib = eb == 0xffu && mb == 0u, ic = ec == 0xffu && mc == 0u;
    bool za = (a & 0x7fffffffu) == 0u, zb = (b & 0x7fffffffu) == 0u, zc = (c & 0x7fffffffu) == 0u;
    uint quiet = (mode & 0x200u) != 0u ? 0x400000u : 0u;
    if (na) return a | quiet;
    if (nb) return b | quiet;
    if ((ia && zb) || (za && ib)) return 0xffc00000u;
    if (nc) return c | quiet;
    bool ip = ia || ib;
    if (ip && ic) return sp == sc ? sp | 0x7f800000u : 0xffc00000u;
    if (ip) return sp | 0x7f800000u;
    if (ic) return c;
    if ((za || zb) && zc) return sp == sc ? sp : ((mode & 3u) == 2u ? 0x80000000u : 0u);
    // Each value is sig * 2^(max(e, 1) - 150); place the significands below bit 125.
    uint4 addend = tb_u128_shl(uint4(ec == 0u ? mc : mc | 0x800000u, 0u, 0u, 0u), 100u);
    int expC = int(max(ec, 1u)) - 150 + 24 + k;
    if (za || zb) return tb_f32_norm128(sc, expC, addend, mode);
    uint4 prod = tb_u128_shl(tb_u64_mul128(uint2(ea == 0u ? ma : ma | 0x800000u, 0u),
                                           uint2(eb == 0u ? mb : mb | 0x800000u, 0u)), 76u);
    int expP = int(max(ea, 1u)) + int(max(eb, 1u)) - 300 + 48 + k;
    if (zc) return tb_f32_norm128(sp, expP, prod, mode);
    int maxE = max(expP, expC);
    if (expP < maxE) prod = tb_u128_shr_sticky(prod, uint(maxE - expP));
    if (expC < maxE) addend = tb_u128_shr_sticky(addend, uint(maxE - expC));
    if (sp == sc) return tb_f32_norm128(sp, maxE, tb_u128_add(prod, addend), mode);
    if (tb_u128_lt(prod, addend)) return tb_f32_norm128(sc, maxE, tb_u128_sub(addend, prod), mode);
    if (tb_u128_lt(addend, prod)) return tb_f32_norm128(sp, maxE, tb_u128_sub(prod, addend), mode);
    return (mode & 3u) == 2u ? 0x80000000u : 0u;
}
// With VCC set the result is scaled by 2^64 (f32) or 2^128 (f64) when |S2| is
// at least 2.0, else by 2^-64 or 2^-128, before the one rounding. Both forms
// keep denormal sources whatever MODE says.
uint tb_div_fmas_f32(uint s0, uint s1, uint s2, bool vccSet, uint mode) {
    int k = vccSet ? (((s2 >> 23) & 0xffu) >= 128u ? 64 : -64) : 0;
    return tb_f32_fma_scaled(s0, s1, s2, k, mode);
}
uint2 tb_div_fmas_f64(uint2 s0, uint2 s1, uint2 s2, bool vccSet, uint mode) {
    int k = vccSet ? (((s2.y >> 20) & 0x7ffu) >= 1024u ? 128 : -128) : 0;
    return tb_f64_fma_scaled(s0, s1, s2, k, mode | 0x40u);
}
// The card holds 1,184 bits of 2/pi: native execution of every segment past
// them reads zeros (tools/native_rdna2/check_translated.py).
static const uint tb_two_over_pi[37] = {
    0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u, 0xdb629599u, 0x3c439041u,
    0xfe5163abu, 0xdebbc561u, 0xb7246e3au, 0x424dd2e0u, 0x06492eeau, 0x09d1921cu,
    0xfe1deb1cu, 0xb129a73eu, 0xe88235f5u, 0x2ebb4484u, 0xe99c7026u, 0xb45f7e41u,
    0x3991d639u, 0x835339f4u, 0x9c845f8bu, 0xbdf9283bu, 0x1ff897ffu, 0xde05980fu,
    0xef2f118bu, 0x5a0a6d1fu, 0x6d367ecfu, 0x27cb09b7u, 0x4f463f66u, 0x9e5fea2du,
    0x7527bac7u, 0xebe5f17bu, 0x3d0739f7u, 0x8a5292eau, 0x6bfb5fb1u, 0x1f8d5d08u,
    0x56033046u
};
uint tb_2pi_word(uint idx) { return idx < 37u ? tb_two_over_pi[idx] : 0u; }
// The result is rounded to nearest; a denormal result is flushed unless MODE allows f64 output denormals.
uint2 tb_trig_preop_f64(uint2 s0, uint s1, uint mode) {
    uint e0 = (s0.y >> 20) & 0x7ffu;
    uint shift = (s1 & 31u) * 53u;
    if (e0 > 1077u) shift += e0 - 1077u;
    uint w = shift >> 5, b = shift & 31u;
    uint w0 = tb_2pi_word(w), w1 = tb_2pi_word(w + 1u), w2 = tb_2pi_word(w + 2u);
    uint hi32 = b == 0u ? w0 : ((w0 << b) | (w1 >> (32u - b)));
    uint lo32 = b == 0u ? w1 : ((w1 << b) | (w2 >> (32u - b)));
    uint2 r53 = uint2((hi32 << 21) | (lo32 >> 11), hi32 >> 11);
    int scale = -53 - int(shift) + (e0 >= 1968u ? 128 : 0);
    return tb_f64_norm128(0u, 52 + scale, tb_u128_shl(uint4(r53.x, r53.y, 0u, 0u), 72u), 0x40u | (mode & 0x80u));
}
"#;

pub(in crate::hlsl) fn handles(m: &str) -> bool {
    matches!(
        m,
        "v_div_scale_f32"
            | "v_div_scale_f64"
            | "v_div_fmas_f32"
            | "v_div_fmas_f64"
            | "v_div_fixup_f16"
            | "v_div_fixup_f32"
            | "v_div_fixup_f64"
            | "v_trig_preop_f64"
    )
}

pub(in crate::hlsl) fn pair_sources(m: &str) -> usize {
    match m {
        "v_trig_preop_f64" => 1,
        "v_div_scale_f64" | "v_div_fmas_f64" | "v_div_fixup_f64" => 3,
        _ => 0,
    }
}

pub(in crate::hlsl) fn pair_result(m: &str) -> bool {
    matches!(m, "v_div_scale_f64" | "v_div_fmas_f64" | "v_div_fixup_f64" | "v_trig_preop_f64")
}

fn mod_f32(expr: &str, abs: bool, neg: bool) -> String {
    let mut e = if abs { format!("asuint(abs(asfloat({expr})))") } else { expr.to_string() };
    if neg {
        e = format!("({e} ^ 0x80000000u)");
    }
    e
}

impl Emitter<'_> {
    pub(super) fn lower_f64_div(&mut self, ins: &Insn) -> Result<bool, String> {
        let m = ins.mnemonic.as_str();
        if !handles(m) {
            return Ok(false);
        }
        if ins.enc != Enc::Vop3 || ins.aux.sdwa.is_some() {
            return Err(format!("unsupported encoding for {m}"));
        }
        let Some(Opnd::Vgpr(dst)) = ins.dst.first().copied() else {
            return Err("unsupported division destination".into());
        };
        let mode = if self.regs.contains("tb_fp_mode") { "tb_fp_mode" } else { "0xc0u" };

        if matches!(m, "v_div_scale_f32" | "v_div_scale_f64") {
            let cout = match (ins.raw[0] >> 8) & 127 {
                n @ 0..=104 => Opnd::Sgpr(u8::try_from(n).expect("0..=104")),
                106 => Opnd::VccLo,
                125 => Opnd::Null,
                _ => return Err("unsupported div_scale carry destination".into()),
            };
            let neg_mask = (ins.aux.mask >> 3) & 7;
            let t = self.tmp;
            self.tmp += 1;
            self.line(&format!("uint t{t}v = 0u;"));
            if m == "v_div_scale_f64" {
                let s0 = read_f64_src(self, &ins.src[0], false, neg_mask & 1 != 0)?;
                let s1 = read_f64_src(self, &ins.src[1], false, neg_mask & 2 != 0)?;
                let s2 = read_f64_src(self, &ins.src[2], false, neg_mask & 4 != 0)?;
                write_f64_dst(self, dst, &format!("tb_div_scale_f64({s0}, {s1}, {s2}, {mode}, t{t}v)"))?;
            } else {
                let s0 = mod_f32(&r(&ins.src[0])?, false, neg_mask & 1 != 0);
                let s1 = mod_f32(&r(&ins.src[1])?, false, neg_mask & 2 != 0);
                let s2 = mod_f32(&r(&ins.src[2])?, false, neg_mask & 4 != 0);
                self.wv(&Opnd::Vgpr(dst), &format!("tb_div_scale_f32({s0}, {s1}, {s2}, {mode}, t{t}v)"))?;
            }
            if cout == Opnd::Null {
                return Ok(true);
            }
            self.touch(&cout);
            if self.resolve_wave32 {
                self.ws(&cout, &format!("WaveActiveBallot((exec_lo & tb_lane_bit) != 0u && t{t}v != 0u).x"))?;
                return Ok(true);
            }
            self.ws(&cout, &format!("((exec_lo & 1u) != 0u) ? t{t}v : 0u"))?;
            if !self.one_word_vector_mask() {
                let ch = hi(&cout);
                self.touch(&ch);
                self.ws(&ch, "0u")?;
            }
            return Ok(true);
        }

        let (abs_mask, neg_mask, clamp) = (ins.aux.mask & 7, (ins.aux.mask >> 3) & 7, ins.aux.imm != 0);
        let opsel = (ins.raw[0] >> 11) & 0xf;
        match m {
            "v_trig_preop_f64" => {
                let s0 = read_f64_src(self, &ins.src[0], abs_mask & 1 != 0, neg_mask & 1 != 0)?;
                let s1 = r(&ins.src[1])?;
                let mut expr = format!("tb_trig_preop_f64({s0}, {s1}, {mode})");
                if clamp || ins.aux.imm2 != 0 {
                    expr = format!("tb_f64_mod({expr}, {}, {}u)", if clamp { "true" } else { "false" }, ins.aux.imm2);
                }
                write_f64_dst(self, dst, &expr)?;
            }
            "v_div_fmas_f64" | "v_div_fixup_f64" => {
                let s0 = read_f64_src(self, &ins.src[0], abs_mask & 1 != 0, neg_mask & 1 != 0)?;
                let s1 = read_f64_src(self, &ins.src[1], abs_mask & 2 != 0, neg_mask & 2 != 0)?;
                let s2 = read_f64_src(self, &ins.src[2], abs_mask & 4 != 0, neg_mask & 4 != 0)?;
                let mut expr = if m == "v_div_fmas_f64" {
                    let vcc =
                        if self.resolve_wave32 { "((vcc_lo & tb_lane_bit) != 0u)" } else { "((vcc_lo & 1u) != 0u)" };
                    format!("tb_div_fmas_f64({s0}, {s1}, {s2}, {vcc}, {mode})")
                } else {
                    format!("tb_div_fixup_f64({s0}, {s1}, {s2}, {mode})")
                };
                if clamp || ins.aux.imm2 != 0 {
                    expr = format!("tb_f64_mod({expr}, {}, {}u)", if clamp { "true" } else { "false" }, ins.aux.imm2);
                }
                write_f64_dst(self, dst, &expr)?;
            }
            "v_div_fmas_f32" | "v_div_fixup_f32" => {
                let s0 = mod_f32(&r(&ins.src[0])?, abs_mask & 1 != 0, neg_mask & 1 != 0);
                let s1 = mod_f32(&r(&ins.src[1])?, abs_mask & 2 != 0, neg_mask & 2 != 0);
                let s2 = mod_f32(&r(&ins.src[2])?, abs_mask & 4 != 0, neg_mask & 4 != 0);
                let mut expr = if m == "v_div_fmas_f32" {
                    let vcc =
                        if self.resolve_wave32 { "((vcc_lo & tb_lane_bit) != 0u)" } else { "((vcc_lo & 1u) != 0u)" };
                    format!("tb_div_fmas_f32({s0}, {s1}, {s2}, {vcc}, {mode})")
                } else {
                    format!("tb_div_fixup_f32({s0}, {s1}, {s2}, {mode})")
                };
                if ins.aux.imm2 != 0 {
                    let k = match ins.aux.imm2 {
                        1 => 1,
                        2 => 2,
                        _ => -1,
                    };
                    expr = format!("asuint(tb_omod(asfloat({expr}), {k}))");
                }
                if clamp {
                    expr = format!("asuint(saturate(asfloat({expr})))");
                }
                self.wv(&Opnd::Vgpr(dst), &expr)?;
            }
            "v_div_fixup_f16" => {
                let half_arg = |i: usize| -> Result<String, String> {
                    let mut h = if (opsel >> i) & 1 != 0 {
                        format!("(({}) >> 16)", r(&ins.src[i])?)
                    } else {
                        format!("(({}) & 0xffffu)", r(&ins.src[i])?)
                    };
                    if (abs_mask >> i) & 1 != 0 {
                        h = format!("({h} & 0x7fffu)");
                    }
                    if (neg_mask >> i) & 1 != 0 {
                        h = format!("({h} ^ 0x8000u)");
                    }
                    Ok(h)
                };
                let (s0, s1, s2) = (half_arg(0)?, half_arg(1)?, half_arg(2)?);
                let mut res = format!("tb_div_fixup_f16({s0}, {s1}, {s2}, {mode})");
                if clamp {
                    res = format!("tb_f16_rne(saturate(f16tof32({res})))");
                }
                let dst_op = Opnd::Vgpr(dst);
                let d_name = name(&dst_op)?;
                self.touch(&dst_op);
                let out = if opsel & 8 != 0 {
                    format!("(({d_name} & 0xffffu) | ({res} << 16))")
                } else {
                    format!("(({d_name} & 0xffff0000u) | {res})")
                };
                self.wv(&dst_op, &out)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
