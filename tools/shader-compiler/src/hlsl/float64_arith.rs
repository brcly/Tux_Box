//! Pure `uint2` soft-FP64 arithmetic: add, mul, fma, rcp, sqrt, rsq.
//! All operations use integer bit manipulation (`uint2` and `uint4`) so SM 6.0
//! targets without hardware double-precision compile and run identically.
//! A host with IEEE-754 doubles may add natively where MODE allows ([`with_host_f64`]).
use super::{Emitter, Enc, Insn, Opnd, modeled_hwreg_mask};
use std::cell::Cell;

thread_local!(static HOST_F64: Cell<bool> = const { Cell::new(false) });

/// Translate for a host whose shaders run double-precision arithmetic, as D3D12's
/// `DoublePrecisionFloatShaderOps` reports. D3D12 requires those doubles to round
/// to nearest even and keep denormals, so `v_add_f64` is a native `double` add
/// wherever the program's MODE does the same (`native_add_mode`). Without this,
/// every f64 operation stays in integer arithmetic, which any host runs.
pub fn with_host_f64<T>(run: impl FnOnce() -> T) -> T {
    HOST_F64.with(|c| c.set(true));
    let result = run();
    HOST_F64.with(|c| c.set(false));
    result
}

/// MODE's f64 round mode (bits 3:2) and f64 denormal controls (bits 7:6).
const F64_ROUND_AND_DENORMALS: u32 = 0xcc;
/// Round to nearest even with f64 denormals kept: the MODE a translation starts with.
const IEEE_F64: u32 = 0xc0;

/// Whether every MODE the program's f64 adds can run under rounds f64 to nearest even
/// and keeps f64 denormals in and out, as the host's IEEE-754 double add does. MODE
/// starts so; each write must be an immediate that leaves those four bits as they are.
/// A register written to them could hold anything. Writes are taken in any order, so
/// the answer holds wherever control flow goes. MODE.IEEE (bit 9) only changes NaN
/// results, which `tb_f64_add_native` takes from the soft rules.
pub(in crate::hlsl) fn native_add_mode(insns: &[Insn]) -> bool {
    const HW_REG_MODE: u32 = 1;
    insns.iter().all(|ins| {
        let Some(&word) = ins.raw.first() else { return true };
        let (field, value) = match (ins.enc, ins.op) {
            // s_round_mode sets MODE[3:0], s_denorm_mode MODE[7:4].
            (Enc::Sopp, 0x24) => (0xf, word & 0xf),
            (Enc::Sopp, 0x25) => (0xf0, (word & 0xf) << 4),
            // s_setreg_b32 and s_setreg_imm32_b32; s_getreg_b32 only reads.
            (Enc::Sopk, 0x13 | 0x15) if word & 63 == HW_REG_MODE => {
                let shift = (word >> 6) & 31;
                let field = modeled_hwreg_mask(word) << shift;
                if field & F64_ROUND_AND_DENORMALS == 0 {
                    return true;
                }
                let Some(&literal) = ins.raw.get(1).filter(|_| ins.op == 0x15) else { return false };
                (field, literal << shift)
            }
            _ => return true,
        };
        let bits = field & F64_ROUND_AND_DENORMALS;
        value & bits == IEEE_F64 & bits
    })
}

pub(in crate::hlsl) fn host_f64() -> bool {
    HOST_F64.with(Cell::get)
}

/// The host's IEEE-754 add. Its bits are the card's except for a NaN, whose bits the
/// host does not fix: a NaN source and infinities of opposite sign follow `tb_f64_add`.
pub(super) const NATIVE_ADD: &str = r#"
uint2 tb_f64_add_native(uint2 a, uint2 b, uint mode) {
    precise double sum = asdouble(a.x, a.y) + asdouble(b.x, b.y);
    uint2 r;
    asuint(sum, r.x, r.y);
    uint ha = a.y & 0x7fffffffu, hb = b.y & 0x7fffffffu;
    bool na = ha > 0x7ff00000u || (ha == 0x7ff00000u && a.x != 0u);
    bool nb = hb > 0x7ff00000u || (hb == 0x7ff00000u && b.x != 0u);
    bool opposed = ha == 0x7ff00000u && hb == 0x7ff00000u && (a.x | b.x) == 0u && a.y != b.y;
    r = opposed ? uint2(0u, 0xfff80000u) : r;
    r = nb ? tb_f64_qnan(b, mode) : r;
    return na ? tb_f64_qnan(a, mode) : r;
}
"#;

pub(super) const HELPERS: &str = r#"
uint tb_u128_lead(uint4 x) {
    if (x.w != 0u) return 96u + firstbithigh(x.w);
    if (x.z != 0u) return 64u + firstbithigh(x.z);
    if (x.y != 0u) return 32u + firstbithigh(x.y);
    return firstbithigh(x.x);
}
uint4 tb_u128_shl(uint4 v, uint s) {
    if (s == 0u) return v;
    if (s >= 128u) return uint4(0u, 0u, 0u, 0u);
    if (s >= 96u) return uint4(0u, 0u, 0u, v.x << (s - 96u));
    if (s >= 64u) {
        uint k = s - 64u;
        return uint4(0u, 0u, v.x << k, k == 0u ? v.y : ((v.y << k) | (v.x >> (32u - k))));
    }
    if (s >= 32u) {
        uint k = s - 32u;
        if (k == 0u) return uint4(0u, v.x, v.y, v.z);
        return uint4(0u, v.x << k, (v.y << k) | (v.x >> (32u - k)), (v.z << k) | (v.y >> (32u - k)));
    }
    return uint4(
        v.x << s,
        (v.y << s) | (v.x >> (32u - s)),
        (v.z << s) | (v.y >> (32u - s)),
        (v.w << s) | (v.z >> (32u - s))
    );
}
uint4 tb_u128_shr_sticky(uint4 v, uint s) {
    if (s == 0u) return v;
    if (s >= 128u) return ((v.x | v.y | v.z | v.w) != 0u) ? uint4(1u, 0u, 0u, 0u) : uint4(0u, 0u, 0u, 0u);
    uint4 r4 = uint4(0u, 0u, 0u, 0u);
    uint st = 0u;
    if (s >= 96u) {
        uint k = s - 96u;
        st = v.x | v.y | v.z | (k == 0u ? 0u : (v.w & ((1u << k) - 1u)));
        r4 = uint4(v.w >> k, 0u, 0u, 0u);
    } else if (s >= 64u) {
        uint k = s - 64u;
        st = v.x | v.y | (k == 0u ? 0u : (v.z & ((1u << k) - 1u)));
        r4 = k == 0u
            ? uint4(v.z, v.w, 0u, 0u)
            : uint4((v.z >> k) | (v.w << (32u - k)), v.w >> k, 0u, 0u);
    } else if (s >= 32u) {
        uint k = s - 32u;
        st = v.x | (k == 0u ? 0u : (v.y & ((1u << k) - 1u)));
        r4 = k == 0u
            ? uint4(v.y, v.z, v.w, 0u)
            : uint4((v.y >> k) | (v.z << (32u - k)), (v.z >> k) | (v.w << (32u - k)), v.w >> k, 0u);
    } else {
        st = v.x & ((1u << s) - 1u);
        r4 = uint4((v.x >> s) | (v.y << (32u - s)), (v.y >> s) | (v.z << (32u - s)), (v.z >> s) | (v.w << (32u - s)), v.w >> s);
    }
    if (st != 0u) r4.x |= 1u;
    return r4;
}
bool tb_u128_lt(uint4 a, uint4 b) {
    if (a.w != b.w) return a.w < b.w;
    if (a.z != b.z) return a.z < b.z;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
}
uint4 tb_u128_add(uint4 a, uint4 b) {
    uint x = a.x + b.x, cx = x < a.x ? 1u : 0u;
    uint y0 = a.y + b.y, y = y0 + cx, cy = (y0 < a.y || y < y0) ? 1u : 0u;
    uint z0 = a.z + b.z, z = z0 + cy, cz = (z0 < a.z || z < z0) ? 1u : 0u;
    return uint4(x, y, z, a.w + b.w + cz);
}
uint4 tb_u128_sub(uint4 a, uint4 b) {
    uint x = a.x - b.x, bx = a.x < b.x ? 1u : 0u;
    uint t1 = a.y - b.y, y = t1 - bx, by = (a.y < b.y || t1 < bx) ? 1u : 0u;
    uint t2 = a.z - b.z, z = t2 - by, bz = (a.z < b.z || t2 < by) ? 1u : 0u;
    return uint4(x, y, z, a.w - b.w - bz);
}
uint4 tb_u64_mul128(uint2 a, uint2 b) {
    uint p00l = a.x * b.x, p00h = tb_mulhi_u32(a.x, b.x);
    uint p01l = a.x * b.y, p01h = tb_mulhi_u32(a.x, b.y);
    uint p10l = a.y * b.x, p10h = tb_mulhi_u32(a.y, b.x);
    uint p11l = a.y * b.y, p11h = tb_mulhi_u32(a.y, b.y);
    uint t1 = p00h + p01l, c1 = t1 < p00h ? 1u : 0u;
    uint w1 = t1 + p10l; c1 += w1 < t1 ? 1u : 0u;
    uint t2 = p01h + c1, c2 = t2 < p01h ? 1u : 0u;
    uint u2 = t2 + p10h; c2 += u2 < t2 ? 1u : 0u;
    uint w2 = u2 + p11l; c2 += w2 < u2 ? 1u : 0u;
    return uint4(p00l, w1, w2, p11h + c2);
}
uint2 tb_f64_norm128(uint sign, int exp, uint4 m, uint mode) {
    uint rmode = (mode >> 2) & 3u;
    if ((m.x | m.y | m.z | m.w) == 0u) return uint2(0u, rmode == 2u ? 0x80000000u : 0u);
    uint lead = tb_u128_lead(m);
    int E = exp + int(lead) - 124;
    if (lead < 116u) m = tb_u128_shl(m, 116u - lead);
    else if (lead > 116u) m = tb_u128_shr_sticky(m, lead - 116u);
    if (E < -1022) {
        if ((mode & 0x80u) == 0u) {
            // Tininess is detected after rounding: a value just below 2^-1022 that rounds up to it is kept.
            bool g0 = (m.y >> 31) != 0u, st0 = ((m.y & 0x7fffffffu) | m.x) != 0u;
            bool up0 = rmode == 0u ? g0 : ((rmode == 1u && sign == 0u) || (rmode == 2u && sign != 0u)) && (g0 || st0);
            if (E == -1023 && m.z == 0xffffffffu && (m.w & 0x1fffffu) == 0x1fffffu && up0) return uint2(0u, sign | 0x100000u);
            // Flushed to a signed zero under every round mode.
            return uint2(0u, sign);
        }
        uint sub = uint(-1022 - E);
        m = sub > 56u ? uint4(1u, 0u, 0u, 0u) : tb_u128_shr_sticky(m, sub);
        E = -1022;
    }
    uint2 top = uint2(m.z, m.w);
    bool g = (m.y >> 31) != 0u;
    bool st = ((m.y & 0x7fffffffu) | m.x) != 0u;
    bool up = false;
    if (rmode == 0u) up = g && (st || (top.x & 1u) != 0u);
    else if (rmode == 1u) up = (sign == 0u) && (g || st);
    else if (rmode == 2u) up = (sign != 0u) && (g || st);
    if (up) {
        top = uint2(top.x + 1u, top.y + (top.x == 0xffffffffu ? 1u : 0u));
        if ((top.y & 0x200000u) != 0u) {
            top = tb_u64_shr(top, 1u);
            E += 1;
        }
    }
    if (E > 1023) return tb_overflow_inf(rmode, sign != 0u) ? uint2(0u, sign | 0x7ff00000u) : uint2(0xffffffffu, sign | 0x7fefffffu);
    if (E == -1022 && (top.y & 0x100000u) == 0u) return uint2(top.x, sign | top.y);
    return uint2(top.x, sign | (uint(E + 1023) << 20) | (top.y & 0xfffffu));
}
// m * 2^(exp - 124) rounded once to f32 by MODE's f32 round mode. With f32
// output denormals off, a result below 2^-126 after rounding is a signed zero.
uint tb_f32_norm128(uint sign, int exp, uint4 m, uint mode) {
    uint rmode = mode & 3u;
    if ((m.x | m.y | m.z | m.w) == 0u) return rmode == 2u ? 0x80000000u : 0u;
    uint lead = tb_u128_lead(m);
    int E = exp + int(lead) - 124;
    m = tb_u128_shl(m, 127u - lead);
    bool away = (rmode == 1u && sign == 0u) || (rmode == 2u && sign != 0u);
    if (E < -126) {
        if ((mode & 0x20u) == 0u) {
            bool g0 = (m.w & 0x80u) != 0u, st0 = (m.w & 0x7fu) != 0u || (m.z | m.y | m.x) != 0u;
            bool up0 = rmode == 0u ? g0 : away && (g0 || st0);
            return E == -127 && (m.w >> 8) == 0xffffffu && up0 ? sign | 0x800000u : sign;
        }
        m = tb_u128_shr_sticky(m, uint(min(-126 - E, 40)));
        E = -126;
    }
    uint sig = m.w >> 8;
    bool g = (m.w & 0x80u) != 0u, st = (m.w & 0x7fu) != 0u || (m.z | m.y | m.x) != 0u;
    if (rmode == 0u ? g && (st || (sig & 1u) != 0u) : away && (g || st)) {
        sig += 1u;
        if (sig == 0x1000000u) {
            sig = 0x800000u;
            E += 1;
        }
    }
    if (E > 127) return tb_overflow_inf(rmode, sign != 0u) ? sign | 0x7f800000u : sign | 0x7f7fffffu;
    if ((sig & 0x800000u) == 0u) return sign | sig;
    return sign | (uint(E + 127) << 23) | (sig & 0x7fffffu);
}
void tb_f64_unpack(uint2 x, uint mode, out uint sign, out int exp, out uint2 sig, out bool isNaN, out bool isInf, out bool isZero) {
    sign = x.y & 0x80000000u;
    uint e = (x.y >> 20) & 0x7ffu;
    uint2 f = uint2(x.x, x.y & 0xfffffu);
    isNaN = e == 0x7ffu && (f.x | f.y) != 0u;
    isInf = e == 0x7ffu && (f.x | f.y) == 0u;
    isZero = (e == 0u && ((f.x | f.y) == 0u || (mode & 0x40u) == 0u));
    // Two scalars merge at the end: late inlining leaves a vector merge in vector form.
    uint low = 0u, high = 0u;
    exp = 0;
    if (!(isNaN || isInf || isZero)) {
        if (e == 0u) {
            uint p = tb_u64_lead(f);
            uint2 s = tb_u64_shl(f, 52u - p);
            low = s.x; high = s.y;
            exp = int(p) - 1074;
        } else {
            low = f.x; high = f.y | 0x100000u;
            exp = int(e) - 1023;
        }
    }
    sig = uint2(low, high);
}
// A denormal result is flushed to a signed zero unless MODE allows f64 output denormals.
uint2 tb_f64_out(uint2 x, uint mode) {
    return (x.y & 0x7ff00000u) == 0u && (mode & 0x80u) == 0u ? uint2(0u, x.y & 0x80000000u) : x;
}
uint2 tb_f64_qnan(uint2 x, uint mode) { return (mode & 0x200u) != 0u ? uint2(x.x, x.y | 0x80000u) : x; }
uint2 tb_f64_add_sub_128(uint sa, int ea, uint4 ma, uint sc, int ec, uint4 mc, uint mode) {
    int maxE = max(ea, ec);
    if (ea < maxE) ma = tb_u128_shr_sticky(ma, uint(maxE - ea));
    if (ec < maxE) mc = tb_u128_shr_sticky(mc, uint(maxE - ec));
    if (sa == sc) return tb_f64_norm128(sa, maxE, tb_u128_add(ma, mc), mode);
    if (tb_u128_lt(ma, mc)) return tb_f64_norm128(sc, maxE, tb_u128_sub(mc, ma), mode);
    if (tb_u128_lt(mc, ma)) return tb_f64_norm128(sa, maxE, tb_u128_sub(ma, mc), mode);
    return uint2(0u, ((mode >> 2) & 3u) == 2u ? 0x80000000u : 0u);
}
uint2 tb_f64_add(uint2 a, uint2 b, uint mode) {
    uint sa, sb; int ea, eb; uint2 sigA, sigB; bool na, nb, ia, ib, za, zb;
    tb_f64_unpack(a, mode, sa, ea, sigA, na, ia, za);
    tb_f64_unpack(b, mode, sb, eb, sigB, nb, ib, zb);
    if (na) return tb_f64_qnan(a, mode);
    if (nb) return tb_f64_qnan(b, mode);
    if (ia && ib) return sa == sb ? a : uint2(0u, 0xfff80000u);
    if (ia) return a;
    if (ib) return b;
    if (za && zb) return uint2(0u, (sa == sb ? sa : (((mode >> 2) & 3u) == 2u ? 0x80000000u : 0u)));
    if (za) return tb_f64_out(b, mode);
    if (zb) return tb_f64_out(a, mode);
    return tb_f64_add_sub_128(sa, ea, tb_u128_shl(uint4(sigA.x, sigA.y, 0u, 0u), 72u),
                               sb, eb, tb_u128_shl(uint4(sigB.x, sigB.y, 0u, 0u), 72u), mode);
}
uint2 tb_f64_mul(uint2 a, uint2 b, uint mode) {
    uint sa, sb; int ea, eb; uint2 sigA, sigB; bool na, nb, ia, ib, za, zb;
    tb_f64_unpack(a, mode, sa, ea, sigA, na, ia, za);
    tb_f64_unpack(b, mode, sb, eb, sigB, nb, ib, zb);
    uint sign = sa ^ sb;
    if (na) return tb_f64_qnan(a, mode);
    if (nb) return tb_f64_qnan(b, mode);
    if ((ia && zb) || (za && ib)) return uint2(0u, 0xfff80000u);
    if (ia || ib) return uint2(0u, sign | 0x7ff00000u);
    if (za || zb) return uint2(0u, sign);
    return tb_f64_norm128(sign, ea + eb, tb_u128_shl(tb_u64_mul128(sigA, sigB), 20u), mode);
}
// The exact a * b + c times 2^k, rounded once. V_DIV_FMAS_F64 scales this way.
uint2 tb_f64_fma_scaled(uint2 a, uint2 b, uint2 c, int k, uint mode) {
    uint sa, sb, sc; int ea, eb, ec; uint2 sigA, sigB, sigC; bool na, nb, nc, ia, ib, ic, za, zb, zc;
    tb_f64_unpack(a, mode, sa, ea, sigA, na, ia, za);
    tb_f64_unpack(b, mode, sb, eb, sigB, nb, ib, zb);
    tb_f64_unpack(c, mode, sc, ec, sigC, nc, ic, zc);
    uint sp = sa ^ sb;
    if (na) return tb_f64_qnan(a, mode);
    if (nb) return tb_f64_qnan(b, mode);
    // Zero times infinity is invalid even when S2 is a NaN.
    if ((ia && zb) || (za && ib)) return uint2(0u, 0xfff80000u);
    if (nc) return tb_f64_qnan(c, mode);
    bool ip = ia || ib;
    if (ip && ic) return sp == sc ? uint2(0u, sp | 0x7ff00000u) : uint2(0u, 0xfff80000u);
    if (ip) return uint2(0u, sp | 0x7ff00000u);
    if (ic) return c;
    if ((za || zb) && zc) return uint2(0u, (sp == sc ? sp : (((mode >> 2) & 3u) == 2u ? 0x80000000u : 0u)));
    uint4 addend = tb_u128_shl(uint4(sigC.x, sigC.y, 0u, 0u), 72u);
    if (za || zb) return k == 0 ? tb_f64_out(c, mode) : tb_f64_norm128(sc, ec + k, addend, mode);
    uint4 prod = tb_u128_shl(tb_u64_mul128(sigA, sigB), 20u);
    if (zc) return tb_f64_norm128(sp, ea + eb + k, prod, mode);
    return tb_f64_add_sub_128(sp, ea + eb + k, prod, sc, ec + k, addend, mode);
}
uint2 tb_f64_fma(uint2 a, uint2 b, uint2 c, uint mode) { return tb_f64_fma_scaled(a, b, c, 0, mode); }
// v_rcp_f64, v_sqrt_f64 and v_rsq_f64 approximate on the card, which ignores MODE's rounding
// field for them: an overflow is an infinity under every round mode (tools/native_rdna2). The
// helpers round to nearest; the card's own result lies within 2^-23 of theirs.
uint2 tb_f64_rcp(uint2 x, uint mode) {
    mode &= ~0xcu;
    uint sign; int ex; uint2 sig; bool nx, ix, zx;
    tb_f64_unpack(x, mode, sign, ex, sig, nx, ix, zx);
    if (nx) return tb_f64_qnan(x, mode);
    if (ix) return uint2(0u, sign);
    if (zx) return uint2(0u, sign | 0x7ff00000u);
    uint2 num = uint2(0u, 0x100000u);
    int outE = -ex;
    if (tb_u64_less(num, sig)) { num = tb_u64_shl(num, 1u); outE -= 1; }
    uint2 q = uint2(0u, 0u);
    for (uint i = 0u; i < 54u; ++i) {
        q = tb_u64_shl(q, 1u);
        if (!tb_u64_less(num, sig)) { num = tb_u64_sub(num, sig); q.x |= 1u; }
        num = tb_u64_shl(num, 1u);
    }
    uint4 mag = tb_u128_shl(uint4(q.x, q.y, 0u, 0u), 71u);
    if ((num.x | num.y) != 0u) mag.x |= 1u;
    return tb_f64_norm128(sign, outE, mag, mode);
}
uint2 tb_f64_sqrt_bits(uint2 x, uint mode) {
    mode &= ~0xcu;
    uint sign; int ex; uint2 sig; bool nx, ix, zx;
    tb_f64_unpack(x, mode, sign, ex, sig, nx, ix, zx);
    if (nx) return tb_f64_qnan(x, mode);
    if (zx) return uint2(0u, sign);
    if (sign != 0u) return uint2(0u, 0xfff80000u);
    if (ix) return x;
    if ((ex & 1) != 0) { sig = tb_u64_shl(sig, 1u); ex -= 1; }
    int outE = ex >> 1;
    // Scale 53/54-bit sig to pair of 54-bit iterations: place bit 52 at pair bit 106 -> shift 54.
    // Feed 2 bits per iteration for 54 iterations (bits 107..0).
    uint2 rem = uint2(0u, 0u), root = uint2(0u, 0u);
    for (uint i = 0u; i < 54u; ++i) {
        uint top2 = 0u;
        if (i < 27u) {
            uint sh = 52u - i * 2u;
            top2 = tb_u64_shr(sig, sh).x & 3u;
        }
        rem = tb_u64_shl(rem, 2u);
        rem.x |= top2;
        uint2 test = tb_u64_shl(root, 2u);
        test.x |= 1u;
        root = tb_u64_shl(root, 1u);
        if (!tb_u64_less(rem, test)) {
            rem = tb_u64_sub(rem, test);
            root.x |= 1u;
        }
    }
    uint4 mag = tb_u128_shl(uint4(root.x, root.y, 0u, 0u), 71u);
    if ((rem.x | rem.y) != 0u) mag.x |= 1u;
    return tb_f64_norm128(0u, outE, mag, mode);
}
uint2 tb_f64_rsq(uint2 x, uint mode) {
    uint sign; int ex; uint2 sig; bool nx, ix, zx;
    tb_f64_unpack(x, mode, sign, ex, sig, nx, ix, zx);
    if (nx) return tb_f64_qnan(x, mode);
    if (zx) return uint2(0u, sign | 0x7ff00000u);
    if (sign != 0u) return uint2(0u, 0xfff80000u);
    if (ix) return uint2(0u, 0u);
    return tb_f64_rcp(tb_f64_sqrt_bits(x, mode), mode);
}
uint2 tb_f64_mod(uint2 x, bool doClamp, uint omod) {
    if (omod != 0u) {
        uint e = (x.y >> 20) & 0x7ffu;
        if (e != 0x7ffu && ((x.y & 0x7fffffffu) | x.x) != 0u) {
            int k = omod == 1u ? 1 : (omod == 2u ? 2 : -1);
            x = tb_f64_ldexp(x, k, 0xc0u);
        }
    }
    if (doClamp) {
        uint e = (x.y >> 20) & 0x7ffu;
        bool nan = e == 0x7ffu && ((x.y & 0xfffffu) | x.x) != 0u;
        if (nan || (x.y & 0x80000000u) != 0u) return uint2(0u, 0u);
        if (e >= 1023u) return uint2(0u, 0x3ff00000u);
    }
    return x;
}
"#;

pub(in crate::hlsl) fn handles(m: &str) -> bool {
    matches!(m, "v_add_f64" | "v_mul_f64" | "v_fma_f64" | "v_rcp_f64" | "v_sqrt_f64" | "v_rsq_f64")
}

pub(in crate::hlsl) fn pair_sources(m: &str) -> usize {
    match m {
        "v_rcp_f64" | "v_sqrt_f64" | "v_rsq_f64" => 1,
        "v_add_f64" | "v_mul_f64" => 2,
        "v_fma_f64" => 3,
        _ => 0,
    }
}

pub(in crate::hlsl) fn pair_result(m: &str) -> bool {
    handles(m)
}

/// Read an `f64` operand (`uint2`) and apply optional VOP3 `abs` and `neg`.
pub(super) fn read_f64_src(em: &mut Emitter<'_>, op: &Opnd, abs: bool, neg: bool) -> Result<String, String> {
    if let Opnd::Vgpr(v) = *op
        && v == u8::MAX
    {
        return Err("VGPR pair overflows".into());
    }
    let (lo, hi) = em.compare_pair(op, "f64")?;
    let mut hi_e = hi;
    if abs {
        hi_e = format!("({hi_e} & 0x7fffffffu)");
    }
    if neg {
        hi_e = format!("({hi_e} ^ 0x80000000u)");
    }
    Ok(format!("uint2({lo}, {hi_e})"))
}

/// Write a `uint2` expression into `dst` (low) and `dst + 1` (high).
pub(super) fn write_f64_dst(em: &mut Emitter<'_>, dst: u8, expr: &str) -> Result<(), String> {
    let high = dst.checked_add(1).ok_or("VGPR pair overflows")?;
    let t = em.tmp;
    em.tmp += 1;
    em.line(&format!("uint2 t{t}f64 = {expr};"));
    em.wv(&Opnd::Vgpr(dst), &format!("t{t}f64.x"))?;
    let hi_op = Opnd::Vgpr(high);
    em.touch(&hi_op);
    em.wv(&hi_op, &format!("t{t}f64.y"))
}

impl Emitter<'_> {
    pub(super) fn lower_f64_arith(&mut self, ins: &Insn) -> Result<bool, String> {
        if super::float64_div::handles(&ins.mnemonic) {
            return self.lower_f64_div(ins);
        }
        let m = ins.mnemonic.as_str();
        if !handles(m) {
            return Ok(false);
        }
        if !matches!(ins.enc, Enc::Vop1 | Enc::Vop3) || ins.aux.sdwa.is_some() {
            return Err("unsupported f64 arithmetic encoding".into());
        }
        let Some(Opnd::Vgpr(dst)) = ins.dst.first().copied() else {
            return Err("unsupported f64 destination".into());
        };
        let arity = pair_sources(m);
        let (abs_mask, neg_mask, clamp, omod) = if ins.enc == Enc::Vop3 {
            (ins.aux.mask & 7, (ins.aux.mask >> 3) & 7, ins.aux.imm != 0, crate::rdna2::low_word(ins.aux.imm2))
        } else {
            (0, 0, false, 0)
        };
        let mut args = Vec::with_capacity(arity);
        for i in 0..arity {
            let op = ins.src.get(i).ok_or("missing f64 operand")?;
            args.push(read_f64_src(self, op, (abs_mask >> i) & 1 != 0, (neg_mask >> i) & 1 != 0)?);
        }
        let mode = if self.regs.contains("tb_fp_mode") { "tb_fp_mode" } else { "0xc0u" };
        let core = match m {
            "v_add_f64" if host_f64() && native_add_mode(&self.insns) => {
                format!("tb_f64_add_native({}, {}, {mode})", args[0], args[1])
            }
            "v_add_f64" => format!("tb_f64_add({}, {}, {mode})", args[0], args[1]),
            "v_mul_f64" => format!("tb_f64_mul({}, {}, {mode})", args[0], args[1]),
            "v_fma_f64" => format!("tb_f64_fma({}, {}, {}, {mode})", args[0], args[1], args[2]),
            "v_rcp_f64" => format!("tb_f64_rcp({}, {mode})", args[0]),
            "v_sqrt_f64" => format!("tb_f64_sqrt_bits({}, {mode})", args[0]),
            _ => format!("tb_f64_rsq({}, {mode})", args[0]),
        };
        let expr = if clamp || omod != 0 {
            format!("tb_f64_mod({core}, {}, {omod}u)", if clamp { "true" } else { "false" })
        } else {
            core
        };
        write_f64_dst(self, dst, &expr)?;
        Ok(true)
    }
}
