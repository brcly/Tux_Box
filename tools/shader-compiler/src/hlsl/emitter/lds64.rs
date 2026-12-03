//! 64-bit group shared memory atomic operations (`tb_lds64`).
use super::*;

/// Whether `mnemonic` uses native 64-bit LDS atomics.
pub(in crate::hlsl) fn is_lds64_atomic(m: &str) -> bool {
    matches!(
        m,
        "ds_add_u64"
            | "ds_add_rtn_u64"
            | "ds_sub_u64"
            | "ds_sub_rtn_u64"
            | "ds_rsub_u64"
            | "ds_rsub_rtn_u64"
            | "ds_inc_u64"
            | "ds_inc_rtn_u64"
            | "ds_dec_u64"
            | "ds_dec_rtn_u64"
            | "ds_min_i64"
            | "ds_min_rtn_i64"
            | "ds_max_i64"
            | "ds_max_rtn_i64"
            | "ds_min_u64"
            | "ds_min_rtn_u64"
            | "ds_max_u64"
            | "ds_max_rtn_u64"
            | "ds_and_b64"
            | "ds_and_rtn_b64"
            | "ds_or_b64"
            | "ds_or_rtn_b64"
            | "ds_xor_b64"
            | "ds_xor_rtn_b64"
            | "ds_mskor_b64"
            | "ds_mskor_rtn_b64"
            | "ds_wrxchg_rtn_b64"
            | "ds_wrxchg2_rtn_b64"
            | "ds_wrxchg2st64_rtn_b64"
            | "ds_cmpst_b64"
            | "ds_cmpst_rtn_b64"
            | "ds_cmpst_f64"
            | "ds_cmpst_rtn_f64"
            | "ds_min_f64"
            | "ds_min_rtn_f64"
            | "ds_max_f64"
            | "ds_max_rtn_f64"
            | "ds_condxchg32_rtn_b64"
    )
}

/// Bitwise IEEE-754 double ordering helpers for 64-bit LDS atomics.
pub(in crate::hlsl) const HELPERS: &str = r#"bool tb_f64_isnan(uint64_t x) { return (x & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL; }
bool tb_f64_eq(uint64_t a, uint64_t b) { return !tb_f64_isnan(a) && !tb_f64_isnan(b) && (a == b || ((a | b) << 1) == 0ULL); }
bool tb_f64_lt(uint64_t a, uint64_t b) {
    bool sa = (a >> 63) != 0ULL, sb = (b >> 63) != 0ULL;
    if (sa != sb) return sa && (((a | b) << 1) != 0ULL);
    return sa ? (a > b) : (a < b);
}
uint64_t tb_f64_min(uint64_t a, uint64_t b) {
    if (tb_f64_isnan(a)) return b;
    if (tb_f64_isnan(b)) return a;
    if ((a | b) == 0x8000000000000000ULL) return 0x8000000000000000ULL;
    return tb_f64_lt(a, b) ? a : b;
}
uint64_t tb_f64_max(uint64_t a, uint64_t b) {
    if (tb_f64_isnan(a)) return b;
    if (tb_f64_isnan(b)) return a;
    if ((a | b) == 0x8000000000000000ULL) return 0ULL;
    return tb_f64_lt(b, a) ? a : b;
}
"#;

impl<'a> Emitter<'a> {
    fn read_vgpr_u64(&mut self, op: &Opnd) -> Result<String, String> {
        let Opnd::Vgpr(v) = *op else { return Err("expected VGPR pair".into()) };
        let lo = Opnd::Vgpr(v);
        let hi_op = Opnd::Vgpr(v.checked_add(1).ok_or("LDS VGPR pair overflows")?);
        self.touch(&lo);
        self.touch(&hi_op);
        Ok(format!("((((uint64_t){}) << 32) | (uint64_t){})", r(&hi_op)?, r(&lo)?))
    }

    fn write_vgpr_u64(&mut self, base: u8, expr: &str) -> Result<(), String> {
        let hi_reg = Opnd::Vgpr(base.checked_add(1).ok_or("LDS VGPR pair overflows")?);
        self.wv(&Opnd::Vgpr(base), &format!("uint({expr} & 0xffffffffULL)"))?;
        self.wv(&hi_reg, &format!("uint({expr} >> 32)"))
    }

    /// Emit 64-bit LDS atomics and conditional exchanges.
    pub(in crate::hlsl) fn emit_ds64(&mut self, ins: &Insn) -> Result<(), String> {
        self.uses_lds = true;
        let m = ins.mnemonic.as_str();
        let s = &ins.src;
        let d = ins.dst.first().copied();
        let rtn = m.contains("_rtn");
        let off = crate::rdna2::low_word(ins.aux.imm);
        let addr = r(&s[0])?;
        let t = self.tmp;
        self.tmp += 1;

        if matches!(m, "ds_wrxchg2_rtn_b64" | "ds_wrxchg2st64_rtn_b64") {
            let stride = if m.contains("st64") { 512u32 } else { 8 };
            let off0 = (off & 0xff) * stride;
            let off1 = ((off >> 8) & 0xff) * stride;
            let d0 = self.read_vgpr_u64(&s[1])?;
            let d1 = self.read_vgpr_u64(&s[2])?;
            let Opnd::Vgpr(vd) = d.ok_or("no dst")? else { return Err("bad vdst".into()) };
            self.line(&format!("uint t{t}a = {addr}; uint64_t t{t}d0 = {d0}; uint64_t t{t}d1 = {d1}; uint64_t t{t}r0 = 0ULL; uint64_t t{t}r1 = 0ULL;"));
            self.line(&format!("if (exec_lo & 1u) {{ uint t{t}q0 = (t{t}a + {off0:#x}u) >> 3; if (t{t}q0 < (TB_LDS_WORDS / 2u)) InterlockedExchange(tb_lds64[t{t}q0], t{t}d0, t{t}r0); uint t{t}q1 = (t{t}a + {off1:#x}u) >> 3; if (t{t}q1 < (TB_LDS_WORDS / 2u)) InterlockedExchange(tb_lds64[t{t}q1], t{t}d1, t{t}r1); }}"));
            self.write_vgpr_u64(vd, &format!("t{t}r0"))?;
            let vd2 = vd.checked_add(2).ok_or("LDS VGPR quad overflows")?;
            return self.write_vgpr_u64(vd2, &format!("t{t}r1"));
        }

        let op = m.replace("_rtn", "");
        let d0 = self.read_vgpr_u64(&s[1])?;
        self.line(&format!(
            "uint64_t t{t} = 0ULL; uint64_t t{t}d0 = {d0}; uint t{t}q = ({addr} + {:#x}u) >> 3;",
            off & 0xffff
        ));

        if matches!(op.as_str(), "ds_mskor_b64" | "ds_cmpst_b64" | "ds_cmpst_f64") {
            let d1 = self.read_vgpr_u64(&s[2])?;
            self.line(&format!("uint64_t t{t}d1 = {d1};"));
        }

        let body = match op.as_str() {
            "ds_add_u64" => format!("InterlockedAdd(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_sub_u64" => format!("InterlockedAdd(tb_lds64[t{t}q], 0ULL - t{t}d0, t{t});"),
            "ds_min_u64" => format!("InterlockedMin(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_max_u64" => format!("InterlockedMax(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_and_b64" => format!("InterlockedAnd(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_or_b64" => format!("InterlockedOr(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_xor_b64" => format!("InterlockedXor(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_wrxchg_b64" => format!("InterlockedExchange(tb_lds64[t{t}q], t{t}d0, t{t});"),
            "ds_cmpst_b64" => format!("InterlockedCompareExchange(tb_lds64[t{t}q], t{t}d0, t{t}d1, t{t});"),
            _ => {
                let next_expr = match op.as_str() {
                    "ds_rsub_u64" => format!("(t{t}d0 - t{t}s)"),
                    "ds_inc_u64" => format!("(t{t}s >= t{t}d0 ? 0ULL : (t{t}s + 1ULL))"),
                    "ds_dec_u64" => format!("((t{t}s == 0ULL || t{t}s > t{t}d0) ? t{t}d0 : (t{t}s - 1ULL))"),
                    "ds_min_i64" => format!("((int64_t)t{t}s < (int64_t)t{t}d0 ? t{t}s : t{t}d0)"),
                    "ds_max_i64" => format!("((int64_t)t{t}s > (int64_t)t{t}d0 ? t{t}s : t{t}d0)"),
                    "ds_mskor_b64" => format!("((t{t}s & ~t{t}d0) | t{t}d1)"),
                    "ds_cmpst_f64" => format!("(tb_f64_eq(t{t}s, t{t}d0) ? t{t}d1 : t{t}s)"),
                    "ds_min_f64" => format!("tb_f64_min(t{t}s, t{t}d0)"),
                    "ds_max_f64" => format!("tb_f64_max(t{t}s, t{t}d0)"),
                    "ds_condxchg32_b64" => format!(
                        "((((t{t}d0 >> 31) & 1ULL) != 0ULL ? (t{t}d0 & 0xffffffffULL) : (t{t}s & 0xffffffffULL)) \
                         | (((t{t}d0 >> 63) != 0ULL) ? (t{t}d0 & 0xffffffff00000000ULL) : (t{t}s & 0xffffffff00000000ULL)))"
                    ),
                    other => return Err(format!("unsupported 64-bit LDS op {other}")),
                };
                format!(
                    "InterlockedOr(tb_lds64[t{t}q], 0ULL, t{t}); uint64_t t{t}s; [allow_uav_condition] do {{ t{t}s = t{t}; InterlockedCompareExchange(tb_lds64[t{t}q], t{t}s, {next_expr}, t{t}); }} while (t{t} != t{t}s);"
                )
            }
        };
        self.line(&format!("if ((exec_lo & 1u) && t{t}q < (TB_LDS_WORDS / 2u)) {{ {body} }}"));
        if rtn {
            let Opnd::Vgpr(vd) = d.ok_or("no dst")? else { return Err("bad vdst".into()) };
            self.write_vgpr_u64(vd, &format!("t{t}"))?;
        }
        Ok(())
    }
}
