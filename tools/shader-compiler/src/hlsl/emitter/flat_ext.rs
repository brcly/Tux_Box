//! Proven FLAT and GLOBAL memory loads, stores, and atomics.
use super::*;

pub(in crate::hlsl) fn is_flat_mem(m: &str) -> bool {
    m.starts_with("flat_load_")
        || m.starts_with("flat_store_")
        || m.starts_with("flat_atomic_")
        || matches!(m, "global_load_dword_addtid" | "global_store_dword_addtid" | "global_atomic_csub")
}

impl<'a> Emitter<'a> {
    /// Shared 32-bit buffer/flat atomic emitter.
    /// `op` is the suffix after `buffer_atomic_` / `flat_atomic_` / `global_atomic_`.
    pub(in crate::hlsl) fn emit_atomic32_target(
        &mut self,
        op: &str,
        receiver: &str,
        target: &str,
        vdata: Opnd,
        vdst: Option<Opnd>,
        glc: bool,
    ) -> Result<(), String> {
        let val = r(&vdata)?;
        self.touch(&vdata);
        let t = self.tmp;
        self.tmp += 1;
        self.line(&format!("uint t{t} = 0u; if (exec_lo & 1u) {{"));
        match op {
            "cmpswap" | "fcmpswap" => {
                let Opnd::Vgpr(v) = vdata else {
                    return Err("expected atomic VGPR pair".into());
                };
                let compare = Opnd::Vgpr(v.checked_add(1).ok_or("atomic register pair overflow")?);
                self.touch(&compare);
                let cmp = r(&compare)?;
                if op == "cmpswap" {
                    self.line(&format!("{receiver}InterlockedCompareExchange({target}, {cmp}, {val}, t{t});"));
                } else {
                    self.line(&format!(
                        "uint old{t}; {receiver}InterlockedOr({target}, 0u, t{t}); [allow_uav_condition] do {{ old{t} = t{t}; uint nxt{t} = (asfloat(old{t}) == asfloat({cmp})) ? {val} : old{t}; {receiver}InterlockedCompareExchange({target}, old{t}, nxt{t}, t{t}); }} while (t{t} != old{t});"
                    ));
                }
            }
            "inc" | "dec" | "smin" | "smax" | "csub" | "fmin" | "fmax" => {
                let old = format!("old{t}");
                let next = match op {
                    "inc" => format!("{old} >= {val} ? 0u : {old} + 1u"),
                    "dec" => format!("({old} == 0u || {old} > {val}) ? {val} : {old} - 1u"),
                    "smin" => format!("asuint(min(asint({old}), asint({val})))"),
                    "smax" => format!("asuint(max(asint({old}), asint({val})))"),
                    "csub" => format!("({old} < {val} ? 0u : ({old} - {val}))"),
                    "fmin" => format!("asuint(tb_min(asfloat({old}), asfloat({val})))"),
                    _ => format!("asuint(tb_max(asfloat({old}), asfloat({val})))"),
                };
                self.line(&format!(
                    "uint {old}; {receiver}InterlockedOr({target}, 0u, t{t}); [allow_uav_condition] do {{ {old} = t{t}; {receiver}InterlockedCompareExchange({target}, {old}, {next}, t{t}); }} while (t{t} != {old});"
                ));
            }
            _ => {
                let (func, arg) = match op {
                    "add" => ("InterlockedAdd", val),
                    "sub" => ("InterlockedAdd", format!("(0u - {val})")),
                    "umin" => ("InterlockedMin", val),
                    "umax" => ("InterlockedMax", val),
                    "and" => ("InterlockedAnd", val),
                    "or" => ("InterlockedOr", val),
                    "xor" => ("InterlockedXor", val),
                    "swap" => ("InterlockedExchange", val),
                    other => return Err(format!("{other} atomic unsupported")),
                };
                self.line(&format!("{receiver}{func}({target}, {arg}, t{t});"));
            }
        }
        self.line("}");
        if glc {
            let out = vdst.unwrap_or(vdata);
            self.wv(&out, &format!("t{t}"))?;
        }
        Ok(())
    }

    /// Lower proven FLAT/GLOBAL loads, stores, and atomics.
    pub(in crate::hlsl) fn emit_proven_flat(&mut self, idx: usize, ins: &Insn) -> Result<(), String> {
        let m = ins.mnemonic.as_str();
        let s = &ins.src;
        let d = ins.dst.first().copied();
        let res = self.res.get(&idx).and_then(|v| v.first()).copied();
        let Some(res) = res else {
            return Err("flat/global memory access has no proven buffer address".into());
        };
        let imm = crate::rdna2::low_word(ins.aux.imm);
        let base_addr = if matches!(s.get(2), Some(Opnd::Sgpr(_))) {
            self.touch(&s[2]);
            if m.ends_with("_addtid") {
                format!("({} + (WaveGetLaneIndex() * 4u) + {imm:#x}u)", r(&s[2])?)
            } else {
                format!("({} + {} + {imm:#x}u)", r(&s[2])?, r(&s[0])?)
            }
        } else if m.ends_with("_addtid") {
            format!("({} + (WaveGetLaneIndex() * 4u) + {imm:#x}u)", r(&s[0])?)
        } else {
            format!("({} + {imm:#x}u)", r(&s[0])?)
        };

        if m.contains("_atomic_") {
            let glc = ins.raw[0] & (1 << 16) != 0;
            if m.ends_with("_x2") {
                let Res::Raw(slot, true) = res else {
                    return Err("64-bit flat/global atomic requires a raw UAV buffer".into());
                };
                return self.emit_atomic64_raw(m, &format!("raw_ubuf{slot}."), &base_addr, s[1], d, glc);
            }
            let op = m.trim_start_matches("flat_atomic_").trim_start_matches("global_atomic_");
            let (receiver, target) = match res {
                Res::Raw(slot, true) => {
                    let t = self.tmp;
                    self.tmp += 1;
                    self.line(&format!("uint t{t}fa = ({base_addr}) & ~3u;"));
                    (format!("raw_ubuf{slot}."), format!("t{t}fa"))
                }
                Res::Buf(slot, true) => {
                    let nwords = self.sbuf_words((true, slot));
                    let t = self.tmp;
                    self.tmp += 1;
                    self.line(&format!("uint t{t}fw = ({base_addr}) >> 2;"));
                    (String::new(), format!("ubuf{slot}[t{t}fw / {nwords}u].w[t{t}fw % {nwords}u]"))
                }
                Res::HeapLoad(_)
                | Res::HeapBuffer(_)
                | Res::HeapRaw(_)
                | Res::HeapTexture(..)
                | Res::Cb(_)
                | Res::Tex(..)
                | Res::Samp(_)
                | Res::HeapSampler(_)
                | Res::HeapSamplerLoad(_)
                | Res::HeapSamplerDyn(_)
                | Res::Uav(..)
                | Res::Buf(..)
                | Res::Raw(..)
                | Res::TBuf(..)
                | Res::CbDyn(_)
                | Res::CodeTbl => return Err("flat/global atomic requires a proven UAV buffer".into()),
            };
            return self.emit_atomic32_target(op, &receiver, &target, s[1], d, glc);
        }

        if m.contains("_store_") {
            let vdata = s[1];
            match res {
                Res::Raw(slot, true) => {
                    let buf = format!("raw_ubuf{slot}");
                    if matches!(
                        m,
                        "flat_store_byte" | "flat_store_byte_d16_hi" | "flat_store_short" | "flat_store_short_d16_hi"
                    ) {
                        return self.emit_subword_raw(&buf, true, m, &base_addr, vdata);
                    }
                    let n: u8 = match m {
                        "flat_store_dwordx2" => 2,
                        "flat_store_dwordx3" => 3,
                        "flat_store_dwordx4" => 4,
                        _ => 1,
                    };
                    let Opnd::Vgpr(vd) = vdata else {
                        return Err("bad flat store data".into());
                    };
                    let t = self.tmp;
                    self.tmp += 1;
                    self.line(&format!("uint t{t}fa = ({base_addr}) & ~3u;"));
                    for k in 0..n {
                        let o = Opnd::Vgpr(vd.checked_add(k).ok_or("flat store VGPR overflow")?);
                        self.touch(&o);
                        self.line(&format!(
                            "if (exec_lo & 1u) {buf}.Store(t{t}fa + {}u, {});",
                            4 * u32::from(k),
                            r(&o)?
                        ));
                    }
                    return Ok(());
                }
                Res::Buf(slot, true) => {
                    let nwords = self.sbuf_words((true, slot));
                    let t = self.tmp;
                    self.tmp += 1;
                    self.line(&format!("uint t{t}fa = {base_addr};"));
                    if matches!(
                        m,
                        "flat_store_byte" | "flat_store_byte_d16_hi" | "flat_store_short" | "flat_store_short_d16_hi"
                    ) {
                        let bits = if m.contains("short") { 16u32 } else { 8 };
                        let mask = (1u32 << bits) - 1;
                        let align = if bits == 16 { 2u32 } else { 3 };
                        self.touch(&vdata);
                        let src = r(&vdata)?;
                        let val = if m.ends_with("_d16_hi") {
                            format!("(({src} >> 16) & {mask:#x}u)")
                        } else {
                            format!("({src} & {mask:#x}u)")
                        };
                        self.line(&format!(
                            "uint t{t}w = t{t}fa >> 2; uint t{t}sh = (t{t}fa & {align}u) * 8u; if (exec_lo & 1u) {{ uint t{t}o, t{t}s = 0u; InterlockedOr(ubuf{slot}[t{t}w / {nwords}u].w[t{t}w % {nwords}u], 0u, t{t}s); [allow_uav_condition] do {{ t{t}o = t{t}s; uint t{t}n = (t{t}o & ~({mask:#x}u << t{t}sh)) | ({val} << t{t}sh); InterlockedCompareExchange(ubuf{slot}[t{t}w / {nwords}u].w[t{t}w % {nwords}u], t{t}o, t{t}n, t{t}s); }} while (t{t}s != t{t}o); }}"
                        ));
                        return Ok(());
                    }
                    let n: u32 = match m {
                        "flat_store_dwordx2" => 2,
                        "flat_store_dwordx3" => 3,
                        "flat_store_dwordx4" => 4,
                        _ => 1,
                    };
                    let Opnd::Vgpr(vd) = vdata else { return Err("bad flat store data".into()) };
                    self.line(&format!("uint t{t}w = t{t}fa >> 2;"));
                    for k in 0..n {
                        let o = Opnd::Vgpr(
                            u8::try_from(k).ok().and_then(|k| vd.checked_add(k)).ok_or("flat store VGPR overflow")?,
                        );
                        self.touch(&o);
                        self.line(&format!("if (exec_lo & 1u) ubuf{slot}[(t{t}w + {k}u) / {nwords}u].w[(t{t}w + {k}u) % {nwords}u] = {};", r(&o)?));
                    }
                    return Ok(());
                }
                Res::HeapLoad(_)
                | Res::HeapBuffer(_)
                | Res::HeapRaw(_)
                | Res::HeapTexture(..)
                | Res::Cb(_)
                | Res::Tex(..)
                | Res::Samp(_)
                | Res::HeapSampler(_)
                | Res::HeapSamplerLoad(_)
                | Res::HeapSamplerDyn(_)
                | Res::Uav(..)
                | Res::Buf(..)
                | Res::Raw(..)
                | Res::TBuf(..)
                | Res::CbDyn(_)
                | Res::CodeTbl => return Err("flat/global store requires a proven UAV buffer".into()),
            }
        }

        // Load path (`flat_load_*`, `global_load_dword_addtid`).
        let dst = d.ok_or("bad flat load vdst")?;
        if matches!(
            m,
            "flat_load_dword"
                | "flat_load_dwordx2"
                | "flat_load_dwordx3"
                | "flat_load_dwordx4"
                | "global_load_dword_addtid"
        ) {
            let n: u32 = match m {
                "flat_load_dwordx2" => 2,
                "flat_load_dwordx3" => 3,
                "flat_load_dwordx4" => 4,
                _ => 1,
            };
            let Opnd::Vgpr(vd) = dst else { return Err("bad vdst".into()) };
            return self.pointer_words(
                idx,
                &base_addr,
                n,
                |k| Opnd::Vgpr(vd + u8::try_from(k).expect("at most 4 words")),
                false,
            );
        }
        match res {
            Res::Raw(slot, is_uav) => {
                let buf = if is_uav { format!("raw_ubuf{slot}") } else { format!("raw_sbuf{slot}") };
                self.emit_subword_raw(&buf, is_uav, m, &base_addr, dst)
            }
            Res::Buf(slot, is_uav) => {
                let bits = if m.contains("short") { 16u32 } else { 8 };
                let mask = (1u32 << bits) - 1;
                let align = if bits == 16 { 2u32 } else { 3 };
                let nm = if is_uav { "ubuf" } else { "sbuf" };
                let nwords = self.sbuf_words((is_uav, slot));
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!("uint t{t}a = {base_addr}; uint t{t}w = t{t}a >> 2; uint t{t}d = 0u; if (exec_lo & 1u) t{t}d = {nm}{slot}[t{t}w / {nwords}u].w[t{t}w % {nwords}u]; uint t{t}sh = (t{t}a & {align}u) * 8u;"));
                let mut field = format!("((t{t}d >> t{t}sh) & {mask:#x}u)");
                if m.contains("_sbyte") || m.contains("_sshort") {
                    field = format!("asuint(asint({field} << {}) >> {})", 32 - bits, 32 - bits);
                }
                if m.contains("_d16") {
                    self.touch(&dst);
                    let cur = r(&dst)?;
                    let f16 = format!("({field} & 0xffffu)");
                    let expr = if m.ends_with("_d16_hi") {
                        format!("(({cur} & 0xffffu) | ({f16} << 16))")
                    } else {
                        format!("(({cur} & 0xffff0000u) | {f16})")
                    };
                    return self.wv(&dst, &expr);
                }
                self.wv(&dst, &field)
            }
            Res::HeapLoad(_)
            | Res::HeapBuffer(_)
            | Res::HeapRaw(_)
            | Res::HeapTexture(..)
            | Res::Cb(_)
            | Res::Tex(..)
            | Res::Samp(_)
            | Res::HeapSampler(_)
            | Res::HeapSamplerLoad(_)
            | Res::HeapSamplerDyn(_)
            | Res::Uav(..)
            | Res::TBuf(..)
            | Res::CbDyn(_)
            | Res::CodeTbl => Err("flat/global load requires a proven buffer descriptor".into()),
        }
    }
}
