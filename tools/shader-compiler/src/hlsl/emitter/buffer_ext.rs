//! Extended buffer, MUBUF 64-bit atomic, subword/D16, and MTBUF store/D16 lowering.
use super::*;

impl<'a> Emitter<'a> {
    /// Emit a 64-bit atomic on a `RWByteAddressBuffer` (`receiver` = `"raw_ubuf{slot}."` etc.).
    pub(in crate::hlsl) fn emit_atomic64_raw(
        &mut self,
        m: &str,
        receiver: &str,
        addr: &str,
        vdata: Opnd,
        vdst: Option<Opnd>,
        glc: bool,
    ) -> Result<(), String> {
        self.uses_int64_atomics = true;
        let Opnd::Vgpr(vd) = vdata else {
            return Err("64-bit atomic expects VGPR data".into());
        };
        let hi_op = Opnd::Vgpr(vd.checked_add(1).ok_or("atomic VGPR pair overflow")?);
        self.touch(&vdata);
        self.touch(&hi_op);
        let val64 = format!("((((uint64_t){}) << 32) | (uint64_t){})", r(&hi_op)?, r(&vdata)?);
        let op = m
            .trim_start_matches("buffer_atomic_")
            .trim_start_matches("flat_atomic_")
            .trim_start_matches("global_atomic_")
            .trim_end_matches("_x2");
        let is_cmp = matches!(op, "cmpswap" | "fcmpswap");
        let cmp64 = if is_cmp {
            let c0 = Opnd::Vgpr(vd.checked_add(2).ok_or("atomic compare VGPR overflow")?);
            let c1 = Opnd::Vgpr(vd.checked_add(3).ok_or("atomic compare VGPR overflow")?);
            self.touch(&c0);
            self.touch(&c1);
            Some(format!("((((uint64_t){}) << 32) | (uint64_t){})", r(&c1)?, r(&c0)?))
        } else {
            None
        };
        let t = self.tmp;
        self.tmp += 1;
        self.line(&format!("uint64_t t{t} = 0ULL; uint64_t t{t}v = {val64}; uint t{t}a = ({addr}) & ~7u;"));
        if let Some(cmp) = cmp64 {
            self.line(&format!("uint64_t t{t}c = {cmp};"));
        }
        let body = match op {
            "add" => format!("{receiver}InterlockedAdd64(t{t}a, t{t}v, t{t});"),
            "sub" => format!("{receiver}InterlockedAdd64(t{t}a, 0ULL - t{t}v, t{t});"),
            "umin" => format!("{receiver}InterlockedMin64(t{t}a, t{t}v, t{t});"),
            "umax" => format!("{receiver}InterlockedMax64(t{t}a, t{t}v, t{t});"),
            "and" => format!("{receiver}InterlockedAnd64(t{t}a, t{t}v, t{t});"),
            "or" => format!("{receiver}InterlockedOr64(t{t}a, t{t}v, t{t});"),
            "xor" => format!("{receiver}InterlockedXor64(t{t}a, t{t}v, t{t});"),
            "swap" => format!("{receiver}InterlockedExchange64(t{t}a, t{t}v, t{t});"),
            "cmpswap" => format!("{receiver}InterlockedCompareExchange64(t{t}a, t{t}c, t{t}v, t{t});"),
            _ => {
                let next_expr = match op {
                    "smin" => format!("((int64_t)t{t}s < (int64_t)t{t}v ? t{t}s : t{t}v)"),
                    "smax" => format!("((int64_t)t{t}s > (int64_t)t{t}v ? t{t}s : t{t}v)"),
                    "inc" => format!("(t{t}s >= t{t}v ? 0ULL : (t{t}s + 1ULL))"),
                    "dec" => format!("((t{t}s == 0ULL || t{t}s > t{t}v) ? t{t}v : (t{t}s - 1ULL))"),
                    "fcmpswap" => format!("(tb_f64_eq(t{t}s, t{t}c) ? t{t}v : t{t}s)"),
                    "fmin" => format!("tb_f64_min(t{t}s, t{t}v)"),
                    "fmax" => format!("tb_f64_max(t{t}s, t{t}v)"),
                    other => return Err(format!("unsupported 64-bit atomic {other}")),
                };
                format!(
                    "{receiver}InterlockedOr64(t{t}a, 0ULL, t{t}); uint64_t t{t}s; [allow_uav_condition] do {{ t{t}s = t{t}; {receiver}InterlockedCompareExchange64(t{t}a, t{t}s, {next_expr}, t{t}); }} while (t{t} != t{t}s);"
                )
            }
        };
        self.line(&format!("if (exec_lo & 1u) {{ {body} }}"));
        if glc {
            let out = vdst.unwrap_or(vdata);
            let Opnd::Vgpr(ov) = out else { return Err("atomic 64-bit vdst must be VGPR".into()) };
            let out_hi = Opnd::Vgpr(ov.checked_add(1).ok_or("atomic VGPR pair overflow")?);
            self.wv(&out, &format!("uint(t{t} & 0xffffffffULL)"))?;
            self.wv(&out_hi, &format!("uint(t{t} >> 32)"))?;
        }
        Ok(())
    }

    /// Sub-word and `_d16` load/store on a `ByteAddressBuffer` / `RWByteAddressBuffer`.
    pub(in crate::hlsl) fn emit_subword_raw(
        &mut self,
        buffer: &str,
        is_uav: bool,
        m: &str,
        addr: &str,
        vdata: Opnd,
    ) -> Result<(), String> {
        let bits = if m.contains("short") { 16u32 } else { 8 };
        let mask = (1u32 << bits) - 1;
        let align = if bits == 16 { 2u32 } else { 3 };
        let d16 = m.contains("_d16");
        let hi_dst = m.ends_with("_d16_hi");
        let t = self.tmp;
        self.tmp += 1;
        self.line(&format!("uint t{t}a = {addr}; uint t{t}sh = (t{t}a & {align}u) * 8u; uint t{t}w = t{t}a & ~3u;"));
        if m.contains("_store_") {
            if !is_uav {
                return Err("subword raw store requires a UAV".into());
            }
            self.touch(&vdata);
            let src = r(&vdata)?;
            let val = if hi_dst { format!("(({src} >> 16) & {mask:#x}u)") } else { format!("({src} & {mask:#x}u)") };
            self.line(&format!(
                "if (exec_lo & 1u) {{ uint t{t}o, t{t}s = 0u; {buffer}.InterlockedOr(t{t}w, 0u, t{t}s); [allow_uav_condition] do {{ t{t}o = t{t}s; uint t{t}n = (t{t}o & ~({mask:#x}u << t{t}sh)) | ({val} << t{t}sh); {buffer}.InterlockedCompareExchange(t{t}w, t{t}o, t{t}n, t{t}s); }} while (t{t}s != t{t}o); }}"
            ));
            return Ok(());
        }
        self.line(&format!("uint t{t}d = 0u; if (exec_lo & 1u) t{t}d = {buffer}.Load(t{t}w);"));
        let mut field = format!("((t{t}d >> t{t}sh) & {mask:#x}u)");
        if m.contains("_sbyte") || m.contains("_sshort") {
            let sh = 32 - bits;
            field = format!("asuint(asint({field} << {sh}) >> {sh})");
        }
        if d16 {
            self.touch(&vdata);
            let cur = r(&vdata)?;
            let f16 = format!("({field} & 0xffffu)");
            let expr = if hi_dst {
                format!("(({cur} & 0xffffu) | ({f16} << 16))")
            } else {
                format!("(({cur} & 0xffff0000u) | {f16})")
            };
            return self.wv(&vdata, &expr);
        }
        self.wv(&vdata, &field)
    }

    /// Extended MTBUF (`tbuffer_load_format_d16_*`, `tbuffer_store_format*`).
    pub(in crate::hlsl) fn emit_mtbuf_ext(&mut self, idx: usize, ins: &Insn) -> Result<(), String> {
        let store = (4..=7).contains(&ins.op) || (12..=15).contains(&ins.op);
        let d16 = ins.op >= 8;
        let channels = (ins.op & 3) + 1;
        let buffer = match self.res.get(&idx).and_then(|v| v.first()).copied() {
            Some(Res::Raw(slot, true)) if store => format!("raw_ubuf{slot}"),
            Some(Res::Raw(slot, is_uav)) if !store => {
                if is_uav {
                    format!("raw_ubuf{slot}")
                } else {
                    format!("raw_sbuf{slot}")
                }
            }
            Some(Res::HeapRaw(src)) => self.bind_heap(if store { HeapView::RawRw } else { HeapView::Raw }, src),
            Some(Res::Raw(_, false)) => return Err("tbuffer_store_format to a read-only SRV".into()),
            _ => return Err("typed buffer access has no verified buffer descriptor".into()),
        };
        let [first, second] = ins.raw[..] else {
            return Err("invalid MTBUF encoding".into());
        };
        if ins.aux.mask != 1 || first & 0xc000 != 0 || second & 0x01c0_0000 != 0 || !self.zero_buffer_offset(ins) {
            return Err("unsupported typed buffer addressing or modifiers".into());
        }
        let [Opnd::Vgpr(base)] = ins.dst[..] else {
            return Err("invalid MTBUF destination".into());
        };
        let address = self.raw_address(ins)?;
        let dfmt = ins.aux.imm2;
        if !store {
            let t = self.tmp;
            self.tmp += 2;
            if dfmt == 69 {
                self.line(&format!("uint t{t} = 0u; uint t{} = 0u; if (exec_lo & 1u) {{ t{t} = {buffer}.Load({address}); t{} = {buffer}.Load({address} + 4u); }}", t + 1, t + 1));
            } else {
                self.line(&format!("uint t{t} = 0u; if (exec_lo & 1u) t{t} = {buffer}.Load({address});"));
            }
            let packed = format!("t{t}");
            let packed1 = format!("t{}", t + 1);
            let mut fvals = Vec::new();
            let mut uvals = Vec::new();
            let is_uint_fmt = matches!(dfmt, 20 | 27 | 60 | 69);
            for ch in 0..channels {
                let expr = match dfmt {
                    24 if ch < 2 => {
                        format!("asuint(max(-1.0f, float(asint({packed} << {}u) >> 16) / 32767.0f))", 16 - ch * 16)
                    }
                    24 => "0u".to_string(),
                    50 => {
                        let mx = if ch == 3 { 3 } else { 1023 };
                        format!("asuint(float(({packed} >> {}u) & {mx}u) / {mx}.0f)", ch * 10)
                    }
                    56 => format!("asuint(float(({packed} >> {}u) & 255u) / 255.0f)", ch * 8),
                    60 => format!("(({packed} >> {}u) & 255u)", ch * 8),
                    20 | 22 if ch == 0 => packed.clone(),
                    20 | 22 => {
                        (if ch == 3 { if dfmt == 22 { "asuint(1.0f)" } else { "1u" } } else { "0u" }).to_string()
                    }
                    13 if ch == 0 => format!("asuint(f16tof32({packed}))"),
                    13 => (if ch == 3 { "asuint(1.0f)" } else { "0u" }).to_string(),
                    69 => match ch {
                        0 => format!("({packed} & 65535u)"),
                        1 => format!("({packed} >> 16)"),
                        2 => format!("({packed1} & 65535u)"),
                        _ => format!("({packed1} >> 16)"),
                    },
                    23 | 27 | 29 if ch >= 2 => {
                        (if ch == 3 { if dfmt == 27 { "1u" } else { "asuint(1.0f)" } } else { "0u" }).to_string()
                    }
                    23 => format!("asuint(float(({packed} >> {}u) & 65535u) / 65535.0f)", ch * 16),
                    27 => format!("(({packed} >> {}u) & 65535u)", ch * 16),
                    29 => format!("asuint(f16tof32({packed} >> {}u))", ch * 16),
                    _ => return Err(format!("unsupported typed buffer format {dfmt}")),
                };
                if is_uint_fmt {
                    uvals.push(format!("({expr} & 0xffffu)"));
                } else {
                    fvals.push(format!("asfloat({expr})"));
                }
            }
            if is_uint_fmt {
                for (k, pair) in (0u8..).zip(uvals.chunks(2)) {
                    let e = pair.get(1).map_or(pair[0].clone(), |hi| format!("({} | ({hi} << 16))", pair[0]));
                    self.wv(&Opnd::Vgpr(base + k), &e)?;
                }
                return Ok(());
            }
            return self.write_d16(base, &fvals);
        }

        // Store path (`tbuffer_store_format*` and `tbuffer_store_format_d16_*`).
        let src_ch = |k: u32, em: &mut Emitter<'_>| -> Result<String, String> {
            if k >= channels {
                return Ok(if matches!(dfmt, 20 | 27 | 60 | 69) {
                    "0u".into()
                } else if k == 3 {
                    "0x3f800000u".into()
                } else {
                    "0u".into()
                });
            }
            if d16 {
                let reg = Opnd::Vgpr(
                    u8::try_from(k / 2).ok().and_then(|k| base.checked_add(k)).ok_or("MTBUF D16 source overflows")?,
                );
                em.touch(&reg);
                let half = format!("(({} >> {}u) & 0xffffu)", r(&reg)?, (k & 1) * 16);
                Ok(if matches!(dfmt, 20 | 27 | 60 | 69) { half } else { format!("asuint(f16tof32({half}))") })
            } else {
                let reg =
                    Opnd::Vgpr(u8::try_from(k).ok().and_then(|k| base.checked_add(k)).ok_or("MTBUF source overflows")?);
                em.touch(&reg);
                r(&reg)
            }
        };
        let c0 = src_ch(0, self)?;
        let c1 = src_ch(1, self)?;
        let c2 = src_ch(2, self)?;
        let c3 = src_ch(3, self)?;
        match dfmt {
            20 | 22 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, {c0});")),
            13 => {
                let h0 = format!("(tb_f16_rne(asfloat({c0})) & 0xffffu)");
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!("uint t{t}a = {address}; uint t{t}sh = (t{t}a & 2u) * 8u; if (exec_lo & 1u) {{ uint t{t}o, t{t}s = 0u; {buffer}.InterlockedOr(t{t}a & ~3u, 0u, t{t}s); [allow_uav_condition] do {{ t{t}o = t{t}s; {buffer}.InterlockedCompareExchange(t{t}a & ~3u, t{t}o, (t{t}o & ~(0xffffu << t{t}sh)) | ({h0} << t{t}sh), t{t}s); }} while (t{t}s != t{t}o); }}"));
            }
            27 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, ({c0} & 0xffffu) | (({c1} & 0xffffu) << 16));")),
            29 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, (tb_f16_rne(asfloat({c0})) & 0xffffu) | (tb_f16_rne(asfloat({c1})) << 16));")),
            23 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, uint(round(saturate(asfloat({c0})) * 65535.0f)) | (uint(round(saturate(asfloat({c1})) * 65535.0f)) << 16));")),
            24 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, (uint(int(round(clamp(asfloat({c0}), -1.0f, 1.0f) * 32767.0f))) & 0xffffu) | ((uint(int(round(clamp(asfloat({c1}), -1.0f, 1.0f) * 32767.0f))) & 0xffffu) << 16));")),
            50 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, uint(round(saturate(asfloat({c0})) * 1023.0f)) | (uint(round(saturate(asfloat({c1})) * 1023.0f)) << 10) | (uint(round(saturate(asfloat({c2})) * 1023.0f)) << 20) | (uint(round(saturate(asfloat({c3})) * 3.0f)) << 30));")),
            56 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, uint(round(saturate(asfloat({c0})) * 255.0f)) | (uint(round(saturate(asfloat({c1})) * 255.0f)) << 8) | (uint(round(saturate(asfloat({c2})) * 255.0f)) << 16) | (uint(round(saturate(asfloat({c3})) * 255.0f)) << 24));")),
            60 => self.line(&format!("if (exec_lo & 1u) {buffer}.Store({address}, ({c0} & 255u) | (({c1} & 255u) << 8) | (({c2} & 255u) << 16) | (({c3} & 255u) << 24));")),
            69 => {
                self.line(&format!("if (exec_lo & 1u) {{ {buffer}.Store({address}, ({c0} & 0xffffu) | (({c1} & 0xffffu) << 16)); {buffer}.Store({address} + 4u, ({c2} & 0xffffu) | (({c3} & 0xffffu) << 16)); }}"));
            }
            _ => return Err(format!("unsupported typed buffer store format {dfmt}")),
        }
        Ok(())
    }
}
