//! Group shared memory and the lane exchanges encoded with it.
use super::*;

impl<'a> Emitter<'a> {
    /// Whether LDS is the group's shared memory: in compute, and in mesh
    /// programs whose accesses `mesh_lds` checked.
    pub(in crate::hlsl) fn group_lds(&self) -> bool {
        self.is_cs || self.ex.stage == Stage::Mesh
    }

    /// A guest group barrier also orders waves reading and overwriting the same UAV.
    /// Compiler-inserted lane exchanges only touch LDS and keep their local fence.
    pub(in crate::hlsl) fn barrier_orders_uav(&self, idx: usize) -> bool {
        self.packed.as_ref().is_some_and(|p| p.device_sync_barriers.contains(&idx))
            || *self.in_place_buffer.get_or_init(|| {
                let mut reads = BTreeSet::new();
                let mut writes = BTreeSet::new();
                for (&i, resources) in &self.res {
                    let Some(Res::Buf(slot, true) | Res::Raw(slot, true) | Res::TBuf(slot, true)) = resources.first()
                    else {
                        continue;
                    };
                    let op = &self.insns[i].mnemonic;
                    if op.starts_with("buffer_load") {
                        reads.insert(*slot);
                    } else if op.starts_with("buffer_store") {
                        writes.insert(*slot);
                    }
                }
                !reads.is_disjoint(&writes)
            })
    }

    /// The words of group memory a compute program's own accesses need: the console's
    /// allocation, rounded up to a 128-dword granule (inferred: AMD's public compiler encodes
    /// `LDS_SIZE` in 512-byte units from GFX7 on). The console returns 0 for a read past
    /// the allocation and drops a write, as `tb_lds_load` and `tb_lds_store` do past
    /// `TB_LDS_WORDS`, so a larger array only costs occupancy: at the 8192-word default a
    /// 32-thread group holds 32 KiB, and an NVIDIA SM fits about seven such groups.
    /// `None` keeps the default: an unknown or empty allocation, or the 8x8 tile filter,
    /// whose exchange reuses the array at its own lane offsets.
    pub(in crate::hlsl) fn guest_lds_words(&self) -> Option<u32> {
        if self.ex.stage != Stage::Compute || self.lds_tile.is_some() {
            return None;
        }
        let bytes = tuxbox_dxbc::fssm::compute_lds_bytes(&self.ex.fssm).filter(|&bytes| bytes > 0)?;
        Some(bytes.div_ceil(512) * 128)
    }

    /// Group shared memory, ring buffer and lane exchange instructions.
    pub(in crate::hlsl) fn emit_ds(&mut self, idx: usize, ins: &Insn, is_ps: bool) -> Result<(), String> {
        let m = ins.mnemonic.as_str();
        let s = &ins.src;
        let d = ins.dst.first().cloned();
        // GDS (bit 17) addresses the global data share, not group shared memory.
        if ins.enc == Enc::Ds && ins.raw[0] & (1 << 17) != 0 {
            return Err("GDS is unsupported".into());
        }
        match ins.enc {
            Enc::Ds if m == "ds_nop" => Ok(()),
            Enc::Ds
                if !self.is_gs
                    && !self.is_cs
                    && self.ex.stage == Stage::Vertex
                    && matches!(m, "ds_write_b32" | "ds_write2_b32" | "ds_write_b64" | "ds_write2_b64") =>
            {
                // A vertex shader chained in front of a geometry shader hands its outputs over
                // through LDS instead of parameter exports: the vertex record is the output
                // registers back to back, 4 dwords each (observed in a55400ccab602283: dwords
                // 0..3 = TEXCOORD6.xyzw, 4..6 = TEXCOORD8.xyz, matching the output signature).
                // The address register is this vertex's record base and is not needed.
                let off = crate::rdna2::low_word(ins.aux.imm);
                let vg = |o: &Opnd, k: u8| match o {
                    Opnd::Vgpr(n) => Ok(Opnd::Vgpr(n + k)),
                    Opnd::Sgpr(_)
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
                    | Opnd::Temp(_) => Err("LDS output write with a non-VGPR source".to_string()),
                };
                // (byte offset, source register) per written dword.
                let writes: Vec<(u32, Opnd)> = match m {
                    "ds_write_b32" => vec![(off & 0xffff, s[1])],
                    "ds_write2_b32" => vec![((off & 0xff) * 4, s[1]), (((off >> 8) & 0xff) * 4, s[2])],
                    "ds_write_b64" => vec![(off & 0xffff, s[1]), ((off & 0xffff) + 4, vg(&s[1], 1)?)],
                    _ => vec![
                        ((off & 0xff) * 8, s[1]),
                        ((off & 0xff) * 8 + 4, vg(&s[1], 1)?),
                        (((off >> 8) & 0xff) * 8, s[2]),
                        (((off >> 8) & 0xff) * 8 + 4, vg(&s[2], 1)?),
                    ],
                };
                let osig = self.ex.output_sig.clone();
                for (byte, src) in writes {
                    let dw = (byte / 4) as usize;
                    // The record is indexed by output *register* (4 dwords each), system
                    // values included: in 008bccdcf9dcecf9 register 1 is SV_Position and is
                    // written at dwords 4..7.
                    let reg = u32::try_from(dw / 4).expect("an LDS register index");
                    let comp = dw % 4;
                    self.touch(&src);
                    let mut hit = false;
                    for (ei, e) in osig.iter().enumerate() {
                        if e.register == reg && (e.mask >> comp) & 1 != 0 {
                            let idx = (0..comp).filter(|c| (e.mask >> c) & 1 != 0).count();
                            let (ty, n) = sig_type(e);
                            let field = if n == 1 { format!("o.o{ei}") } else { format!("o.o{ei}.{}", XYZW[idx]) };
                            let val = if ty.starts_with("float") {
                                f(&src)?
                            } else if ty.starts_with("int") {
                                format!("asint({})", r(&src)?)
                            } else {
                                r(&src)?
                            };
                            self.line(&format!("if (exec_lo & 1u) {field} = {val};"));
                            hit = true;
                        }
                    }
                    if !hit {
                        self.line(&format!("// (LDS output dword {dw} has no output-signature component: ignored)"));
                    }
                }
                Ok(())
            }
            Enc::Ds if self.is_gs && matches!(m, "ds_read_b32" | "ds_read2_b32" | "ds_write_b32" | "ds_write2_b32") => {
                self.emit_gs_lds(ins)
            }
            Enc::Ds if self.group_lds() && lds64::is_lds64_atomic(m) => self.emit_ds64(ins),
            Enc::Ds
                if self.group_lds()
                    && matches!(
                        m,
                        "ds_read_b64"
                            | "ds_read_b96"
                            | "ds_read_b128"
                            | "ds_read2_b64"
                            | "ds_read2st64_b64"
                            | "ds_write_b64"
                            | "ds_write_b96"
                            | "ds_write_b128"
                            | "ds_write2_b64"
                            | "ds_write2st64_b64"
                    ) =>
            {
                self.uses_lds = true;
                let t = self.tmp;
                self.tmp += 1;
                // Snapshot the address before any destination word can overwrite its VGPR.
                self.line(&format!("uint t{t}addr = {};", r(&s[0])?));
                let offset = crate::rdna2::low_word(ins.aux.imm);
                let read = m.starts_with("ds_read");
                let paired = matches!(m, "ds_read2_b64" | "ds_read2st64_b64" | "ds_write2_b64" | "ds_write2st64_b64");
                let stride = if m.contains("st64") { 512 } else { 8 };
                let count = match m {
                    "ds_read_b64" | "ds_write_b64" => 2,
                    "ds_read_b96" | "ds_write_b96" => 3,
                    _ => 4,
                };
                for word in 0..count {
                    let (base, k) = if read {
                        (ins.dst[0], word)
                    } else if paired {
                        (s[1 + (word / 2) as usize], word % 2)
                    } else {
                        (s[1], word)
                    };
                    let Opnd::Vgpr(v) = base else { return Err("expected consecutive LDS VGPRs".into()) };
                    let reg = Opnd::Vgpr(v.checked_add(k).ok_or("LDS register span exceeds v255")?);
                    let byte = if paired {
                        ((offset >> (8 * (word / 2))) & 255) * stride + u32::from(word % 2) * 4
                    } else {
                        offset + u32::from(word) * 4
                    };
                    let at = format!("(t{t}addr + {byte}u)");
                    if read {
                        self.wv(&reg, &format!("tb_lds_load({at})"))?;
                    } else {
                        self.touch(&reg);
                        self.line(&format!("if (exec_lo & 1u) tb_lds_store({at}, {});", r(&reg)?));
                    }
                }
                Ok(())
            }
            Enc::Ds
                if self.group_lds()
                    && matches!(
                        m,
                        "ds_read_b32"
                            | "ds_read2_b32"
                            | "ds_read2st64_b32"
                            | "ds_write_b32"
                            | "ds_write2_b32"
                            | "ds_write2st64_b32"
                    ) =>
            {
                // Compute: LDS is the thread group's shared memory → an HLSL `groupshared`
                // array addressed by byte address / 4 (32 KiB, the D3D groupshared limit).
                self.uses_lds = true;
                let off = crate::rdna2::low_word(ins.aux.imm);
                // Two-address forms scale their 8-bit offsets by 4 bytes ("2") or by
                // 64 dwords = 256 bytes ("2st64"); express both in units of 4 bytes.
                let scale = if m.contains("st64") { 64 } else { 1 };
                let (off0, off1) = ((off & 0xff) * scale, ((off >> 8) & 0xff) * scale);
                let addr = r(&s[0])?;
                let at = |o: u32| format!("tb_lds_load({addr} + {o:#x}u)");
                let store = |o: u32, value: String| format!("tb_lds_store({addr} + {o:#x}u, {value});");
                let Some(Opnd::Vgpr(vd)) = d else { return Err("bad vdst".into()) };
                let t = self.tmp;
                self.tmp += 1;
                match m {
                    "ds_read_b32" => {
                        if self.wave_cull
                            && matches!(
                                self.ex.entry.as_deref(),
                                Some(
                                    "CullPerPageDrawCommandsCs"
                                        | "VirtualSmInvalidateInstancePagesCS"
                                        | "GenerateReflectionRaysCS"
                                )
                            )
                        {
                            self.line(&format!("uint t{t} = 0u; if (exec_lo & 1u) t{t} = {};", at(off & 0xffff)));
                        } else {
                            self.line(&format!("uint t{t} = {};", at(off & 0xffff)));
                        }
                        self.wv(&Opnd::Vgpr(vd), &format!("t{t}"))
                    }
                    "ds_read2_b32" | "ds_read2st64_b32" => {
                        if self.wave_cull
                            && matches!(
                                self.ex.entry.as_deref(),
                                Some(
                                    "CullPerPageDrawCommandsCs"
                                        | "VirtualSmInvalidateInstancePagesCS"
                                        | "GenerateReflectionRaysCS"
                                )
                            )
                        {
                            self.line(&format!(
                                "uint t{t}a = 0u, t{t}b = 0u; if (exec_lo & 1u) {{ t{t}a = {}; t{t}b = {}; }}",
                                at(off0 * 4),
                                at(off1 * 4)
                            ));
                        } else {
                            self.line(&format!("uint t{t}a = {}; uint t{t}b = {};", at(off0 * 4), at(off1 * 4)));
                        }
                        self.wv(&Opnd::Vgpr(vd), &format!("t{t}a"))?;
                        self.wv(&Opnd::Vgpr(vd + 1), &format!("t{t}b"))
                    }
                    "ds_write_b32" => {
                        self.line(&format!("if (exec_lo & 1u) {}", store(off & 0xffff, r(&s[1])?)));
                        Ok(())
                    }
                    _ => {
                        self.line(&format!(
                            "if (exec_lo & 1u) {{ {} {} }}",
                            store(off0 * 4, r(&s[1])?),
                            store(off1 * 4, r(&s[2])?)
                        ));
                        Ok(())
                    }
                }
            }
            Enc::Ds
                if self.group_lds()
                    && matches!(
                        m,
                        "ds_write_b16"
                            | "ds_write_b16_d16_hi"
                            | "ds_write_b8"
                            | "ds_write_b8_d16_hi"
                            | "ds_read_u16"
                            | "ds_read_i16"
                            | "ds_read_u8"
                            | "ds_read_i8"
                            | "ds_read_u16_d16"
                            | "ds_read_u16_d16_hi"
                            | "ds_read_u8_d16"
                            | "ds_read_u8_d16_hi"
                            | "ds_read_i8_d16"
                            | "ds_read_i8_d16_hi"
                    ) =>
            {
                // Sub-word accesses to group-shared memory: tb_lds is addressed in dwords, so
                // read-modify-write the containing dword.
                self.uses_lds = true;
                let off = crate::rdna2::low_word(ins.aux.imm) & 0xffff;
                let bits = if m.contains("_b16") || m.contains("_u16") || m.contains("_i16") { 16u32 } else { 8 };
                let mask = (1u32 << bits) - 1;
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!("uint t{t}a = ({}) + {off:#x}u; uint t{t}s = (t{t}a & 3u) * 8u;", r(&s[0])?));
                if m.starts_with("ds_write") {
                    let mut data = r(&s[1])?;
                    if m.ends_with("_d16_hi") {
                        data = format!("({data} >> 16)");
                    }
                    // Adjacent lanes can target different halves of the same word.
                    // A plain read-modify-write would lose one lane's update.
                    if self.uses_lds64 {
                        let idx_expr = format!("(t{t}a >> 2)");
                        let next_expr =
                            format!("((old32 & ~({mask:#x}u << t{t}s)) | ((({data}) & {mask:#x}u) << t{t}s))");
                        self.emit_lds32_cas(&idx_expr, &next_expr, None)?;
                    } else {
                        let word = format!("tb_lds[min(t{t}a >> 2, TB_LDS_WORDS - 1u)]");
                        self.line(&format!("if ((exec_lo & 1u) && (t{t}a >> 2) < TB_LDS_WORDS) {{ uint t{t}old; InterlockedOr({word}, 0u, t{t}old);"));
                        self.line(&format!("uint t{t}seen; [allow_uav_condition] do {{ t{t}seen = t{t}old;"));
                        self.line(&format!(
                            "uint t{t}new = (t{t}seen & ~({mask:#x}u << t{t}s)) | ((({data}) & {mask:#x}u) << t{t}s);"
                        ));
                        self.line(&format!("InterlockedCompareExchange({word}, t{t}seen, t{t}new, t{t}old); }} while (t{t}old != t{t}seen); }}"));
                    }
                    return Ok(());
                }
                let v = format!("((tb_lds_load(t{t}a) >> t{t}s) & {mask:#x}u)");
                let dst = d.ok_or("no dst")?;
                if m.contains("_d16") {
                    self.touch(&dst);
                }
                let e = match m {
                    "ds_read_u16_d16" | "ds_read_u8_d16" => format!("(({} & 0xffff0000u) | {v})", r(&dst)?),
                    "ds_read_u16_d16_hi" | "ds_read_u8_d16_hi" => format!("(({} & 0xffffu) | ({v} << 16))", r(&dst)?),
                    "ds_read_i8_d16" => {
                        format!("(({} & 0xffff0000u) | (asuint(asint({v} << 24) >> 24) & 0xffffu))", r(&dst)?)
                    }
                    "ds_read_i8_d16_hi" => {
                        format!("(({} & 0xffffu) | ((asuint(asint({v} << 24) >> 24) & 0xffffu) << 16))", r(&dst)?)
                    }
                    _ if m.contains("_i") => format!("asuint(asint({v} << {}) >> {})", 32 - bits, 32 - bits),
                    _ => v,
                };
                self.wv(&dst, &e)
            }
            Enc::Ds if self.group_lds() && matches!(m, "ds_read_addtid_b32" | "ds_write_addtid_b32") => {
                self.uses_lds = true;
                let off = crate::rdna2::low_word(ins.aux.imm) & 0xffff;
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!("uint t{t}a = (m0 & 0xffffu) + {off:#x}u + WaveGetLaneIndex() * 4u;"));
                if m == "ds_read_addtid_b32" {
                    let t_val = self.tmp;
                    self.tmp += 1;
                    self.line(&format!("uint t{t_val} = tb_lds_load(t{t}a);"));
                    return self.wv(&d.ok_or("no dst")?, &format!("t{t_val}"));
                }
                self.touch(&s[1]);
                self.line(&format!("if (exec_lo & 1u) tb_lds_store(t{t}a, {});", r(&s[1])?));
                Ok(())
            }
            Enc::Ds if self.group_lds() && matches!(m, "ds_append" | "ds_consume") => {
                self.uses_lds = true;
                let off = crate::rdna2::low_word(ins.aux.imm) & 0xffff;
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!("uint t{t}c = WaveActiveCountBits((exec_lo & 1u) != 0u); uint t{t}i = ((m0 & 0xffffu) + {off:#x}u) >> 2; uint t{t} = 0u;"));
                let delta = if m == "ds_append" { format!("t{t}c") } else { format!("(0u - t{t}c)") };
                if self.uses_lds64 {
                    self.line(&format!(
                        "if (t{t}i < TB_LDS_WORDS && WaveIsFirstLane()) {{ uint t{t}q = t{t}i >> 1; uint64_t t{t}sh = (uint64_t)((t{t}i & 1u) * 32u); uint64_t t{t}mk = (uint64_t)0xffffffffu << t{t}sh; uint64_t t{t}o, t{t}s; InterlockedOr(tb_lds64[t{t}q], 0ULL, t{t}o); [allow_uav_condition] do {{ t{t}s = t{t}o; uint old32 = ((t{t}i & 1u) != 0u) ? uint(t{t}s >> 32) : uint(t{t}s); uint next32 = old32 + {delta}; InterlockedCompareExchange(tb_lds64[t{t}q], t{t}s, (t{t}s & ~t{t}mk) | ((uint64_t)next32 << t{t}sh), t{t}o); }} while (t{t}o != t{t}s); t{t} = uint((t{t}s >> t{t}sh) & 0xffffffffULL); }}"
                    ));
                } else {
                    self.line(&format!(
                        "if (t{t}i < TB_LDS_WORDS && WaveIsFirstLane()) InterlockedAdd(tb_lds[t{t}i], {delta}, t{t});"
                    ));
                }
                self.line(&format!("t{t} = WaveReadLaneFirst(t{t});"));
                self.wv(&d.ok_or("no dst")?, &format!("t{t}"))
            }
            Enc::Ds if self.group_lds() && matches!(m, "ds_wrxchg2_rtn_b32" | "ds_wrxchg2st64_rtn_b32") => {
                self.uses_lds = true;
                let off = crate::rdna2::low_word(ins.aux.imm);
                let stride = if m.contains("st64") { 256u32 } else { 4 };
                let (off0, off1) = ((off & 0xff) * stride, ((off >> 8) & 0xff) * stride);
                let (addr, d0, d1) = (r(&s[0])?, r(&s[1])?, r(&s[2])?);
                let Opnd::Vgpr(vd) = d.ok_or("no dst")? else { return Err("bad vdst".into()) };
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!(
                    "uint t{t}a = {addr}; uint t{t}d0 = {d0}; uint t{t}d1 = {d1}; uint t{t}r0 = 0u; uint t{t}r1 = 0u;"
                ));
                self.emit_lds32_cas(
                    &format!("((t{t}a + {off0:#x}u) >> 2)"),
                    &format!("t{t}d0"),
                    Some(&format!("t{t}r0")),
                )?;
                self.emit_lds32_cas(
                    &format!("((t{t}a + {off1:#x}u) >> 2)"),
                    &format!("t{t}d1"),
                    Some(&format!("t{t}r1")),
                )?;
                self.wv(&Opnd::Vgpr(vd), &format!("t{t}r0"))?;
                self.wv(&Opnd::Vgpr(vd.checked_add(1).ok_or("LDS VGPR pair overflows")?), &format!("t{t}r1"))
            }
            Enc::Ds
                if self.group_lds()
                    && (matches!(m, "ds_wrxchg_rtn_b32" | "ds_wrap_rtn_b32")
                        || matches!(
                            m.replace("_rtn", "").as_str(),
                            "ds_add_u32"
                                | "ds_sub_u32"
                                | "ds_rsub_u32"
                                | "ds_inc_u32"
                                | "ds_dec_u32"
                                | "ds_min_i32"
                                | "ds_max_i32"
                                | "ds_min_u32"
                                | "ds_max_u32"
                                | "ds_and_b32"
                                | "ds_or_b32"
                                | "ds_xor_b32"
                                | "ds_mskor_b32"
                                | "ds_cmpst_b32"
                                | "ds_cmpst_f32"
                                | "ds_add_f32"
                                | "ds_min_f32"
                                | "ds_max_f32"
                        )) =>
            {
                // Atomic read-modify-write on group-shared memory (the `_rtn` forms also
                // return the old value) → the matching HLSL Interlocked* intrinsic.
                self.uses_lds = true;
                if m == "ds_wrxchg_rtn_b32"
                    && self.insns.iter().any(|op| op.enc == Enc::Sopp && Self::branch_cond(op.op).is_some())
                    && !super::super::lane_slots::private(self.lane_slots(), &self.insns, idx)
                {
                    return Err("LDS exchange with unverified branch convergence".into());
                }
                let operation = m.replace("_rtn", "");
                let off = crate::rdna2::low_word(ins.aux.imm) & 0xffff;
                let addr = r(&s[0])?;
                let data = r(&s[1])?;
                let two_data =
                    matches!(operation.as_str(), "ds_mskor_b32" | "ds_cmpst_b32" | "ds_cmpst_f32" | "ds_wrap_b32");
                let data1 = if two_data { Some(r(&s[2])?) } else { None };
                let t = self.tmp;
                self.tmp += 1;
                if !self.uses_lds64 {
                    let update = match operation.as_str() {
                        "ds_add_u32" => format!("InterlockedAdd(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_sub_u32" => format!("InterlockedAdd(tb_lds[t{t}i], (0u - {data}), t{t});"),
                        "ds_min_u32" => format!("InterlockedMin(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_max_u32" => format!("InterlockedMax(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_and_b32" => format!("InterlockedAnd(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_or_b32" => format!("InterlockedOr(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_xor_b32" => format!("InterlockedXor(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_wrxchg_b32" => format!("InterlockedExchange(tb_lds[t{t}i], {data}, t{t});"),
                        "ds_cmpst_b32" => format!(
                            "InterlockedCompareExchange(tb_lds[t{t}i], {data}, {}, t{t});",
                            data1.as_deref().ok_or("ds_cmpst_b32 without its second data operand")?
                        ),
                        other => {
                            let next = lds32_cas_next(other, &format!("t{t}seen"), &data, data1.as_deref())?;
                            format!(
                                "InterlockedOr(tb_lds[t{t}i], 0u, t{t}); uint t{t}seen; [allow_uav_condition] do {{ t{t}seen = t{t}; InterlockedCompareExchange(tb_lds[t{t}i], t{t}seen, {next}, t{t}); }} while (t{t} != t{t}seen);"
                            )
                        }
                    };
                    self.line(&format!("uint t{t} = 0u; uint t{t}i = ({addr} + {off:#x}u) >> 2; if ((exec_lo & 1u) && t{t}i < TB_LDS_WORDS) {{ {update} }}"));
                } else {
                    self.line(&format!("uint t{t} = 0u; uint t{t}i = ({addr} + {off:#x}u) >> 2;"));
                    let next = match operation.as_str() {
                        "ds_add_u32" => format!("(old32 + {data})"),
                        "ds_sub_u32" => format!("(old32 - {data})"),
                        "ds_min_u32" => format!("min(old32, {data})"),
                        "ds_max_u32" => format!("max(old32, {data})"),
                        "ds_and_b32" => format!("(old32 & {data})"),
                        "ds_or_b32" => format!("(old32 | {data})"),
                        "ds_xor_b32" => format!("(old32 ^ {data})"),
                        "ds_wrxchg_b32" => data,
                        "ds_cmpst_b32" => format!(
                            "(old32 == {data} ? {} : old32)",
                            data1.as_deref().ok_or("ds_cmpst_b32 without its second data operand")?
                        ),
                        other => lds32_cas_next(other, "old32", &data, data1.as_deref())?,
                    };
                    self.emit_lds32_cas(&format!("t{t}i"), &next, Some(&format!("t{t}")))?;
                }
                if m.contains("_rtn") {
                    self.wv(&d.ok_or("no dst")?, &format!("t{t}"))?;
                }
                Ok(())
            }
            Enc::Ds if m == "ds_permute_b32" => {
                if self.required_wave_size != Some(32) || ins.raw[0] & (1 << 17) != 0 {
                    return Err("forward permute requires a verified wave32 compute layout".into());
                }
                let t = self.tmp;
                self.tmp += 1;
                let (addr, data) = (r(&s[0])?, r(&s[1])?);
                let off = crate::rdna2::low_word(ins.aux.imm) & 0xffff;
                self.line(&format!("uint t{t}me = WaveGetLaneIndex(); uint t{t}dst = (({addr} + {off:#x}u) >> 2) & 31u; bool t{t}on = (exec_lo & 1u) != 0u; uint t{t}val = {data}; uint t{t} = 0u;"));
                // Every lane makes every read. Lane k does not enter the test of the lane it
                // sends to, so a read in there would name a lane that is not taking part.
                self.line(&format!("[unroll] for (uint t{t}k = 0u; t{t}k < 32u; ++t{t}k) {{ bool t{t}sends = WaveReadLaneAt(t{t}on, t{t}k); uint t{t}to = WaveReadLaneAt(t{t}dst, t{t}k); uint t{t}sent = WaveReadLaneAt(t{t}val, t{t}k); if (t{t}sends && t{t}to == t{t}me) t{t} = t{t}sent; }}"));
                self.wv(&d.ok_or("no permute destination")?, &format!("t{t}"))
            }
            Enc::Ds if m == "ds_bpermute_b32" => {
                // A console wave64 permutes within each 32-lane half (RDNA ISA, DS_BPERMUTE_B32;
                // Mesa's ACO emulates a whole-wave64 shuffle for this reason). A 64-lane host
                // wave of the guest's own lanes, as whole-mask ballots keep, holds both halves.
                let half = match self.required_wave_size {
                    Some(32) => "",
                    Some(64) if self.mask_ballots.as_ref().is_some_and(|b| b.width == 64) => {
                        "(WaveGetLaneIndex() & 32u) | "
                    }
                    _ => return Err("backward permute requires a verified wave32 compute layout".into()),
                };
                if ins.raw[0] & 0x3ff00 != 0 {
                    return Err("backward permute requires a verified wave32 compute layout".into());
                }
                let t = self.tmp;
                self.tmp += 1;
                let (addr, data) = (r(&s[0])?, r(&s[1])?);
                let lane = format!("(({addr} + {}u) >> 2) & 31u", ins.aux.imm);
                let lane = if half.is_empty() { lane } else { format!("{half}({lane})") };
                self.line(&format!("uint t{t} = WaveReadLaneAt(((exec_lo & 1u) != 0u) ? {data} : 0u, {lane});"));
                self.wv(&d.ok_or("no permute destination")?, &format!("t{t}"))
            }
            Enc::Ds if m == "ds_swizzle_b32" => {
                if self.resolve_wave32 {
                    let off = crate::rdna2::low_word(ins.aux.imm);
                    if ins.raw[0] & (1 << 17) != 0 || (off & 0x8000 != 0 && off & 0xff00 != 0x8000) {
                        return Err("unsupported resolve wave swizzle mode".into());
                    }
                    let lane = "WaveGetLaneIndex()";
                    let partner = if off & 0x8000 != 0 {
                        format!("({lane} & ~3u) | (({:#x}u >> (2u * ({lane} & 3u))) & 3u)", off & 255)
                    } else {
                        format!("(({lane} & {}u) | {}u) ^ {}u", off & 31, (off >> 5) & 31, (off >> 10) & 31)
                    };
                    let source = r(&s[0])?;
                    let t = self.tmp;
                    self.tmp += 1;
                    self.line(&format!(
                        "uint t{t} = WaveReadLaneAt((exec_lo & tb_lane_bit) != 0u ? {source} : 0u, {partner});"
                    ));
                    return self.wv(&d.ok_or("no swizzle destination")?, &format!("t{t}"));
                }
                if self.is_cs && self.packed.as_ref().is_some_and(|p| p.scan_width.is_some()) {
                    let off = crate::rdna2::low_word(ins.aux.imm);
                    if ins.raw[0] & (1 << 17) != 0 || off & 0x8000 != 0 {
                        return Err("unsupported compute swizzle mode".into());
                    }
                    let t = self.tmp;
                    self.tmp += 1;
                    // Bitmask mode rearranges lanes within each independent group of 32.
                    self.line(&format!("uint t{t}lane = WaveGetLaneIndex();"));
                    self.line(&format!(
                        "uint t{t}src = (t{t}lane & ~31u) | (((t{t}lane & {}u) | {}u) ^ {}u);",
                        off & 31,
                        (off >> 5) & 31,
                        (off >> 10) & 31
                    ));
                    self.line(&format!("uint t{t}value = WaveReadLaneAt({}, t{t}src);", r(&s[0])?));
                    return self.wv(&d.ok_or("no swizzle destination")?, &format!("t{t}value"));
                }
                if self.compute_swizzle {
                    if self.hoisted_swizzle != Some(idx) {
                        self.emit_compute_swizzle(idx, ins, &[])?;
                    }
                    return self.wv(&d.ok_or("no swizzle destination")?, &format!("swizzle{idx}"));
                }
                if !is_ps {
                    return Err("ds_swizzle outside a pixel shader".into());
                }
                let off = crate::rdna2::low_word(ins.aux.imm);
                if off & 0x8000 == 0 {
                    return Err("ds_swizzle without QDMode unsupported".into());
                }
                self.uses_quad = true;
                let src = r(&s[0])?;
                let t = self.tmp;
                self.tmp += 1;
                let dst = d.ok_or("no dst")?;
                let pattern = off & 255;
                let lane = pattern & 3;
                // A disabled source supplies zero. All four lanes participate
                // in the exchange, then the destination applies its own EXEC.
                self.line(&format!("uint t{t}src = select((exec_lo & 1u) != 0u, {src}, 0u);"));
                let src = format!("t{t}src");
                self.line("#if __SHADER_TARGET_MAJOR >= 6");
                if pattern == lane * 0x55 {
                    self.line(&format!("uint t{t}quad = QuadReadLaneAt({src}, {lane});"));
                    self.wv(&dst, &format!("t{t}quad"))?;
                } else {
                    self.line(&format!("uint4 t{t}quad = uint4(QuadReadLaneAt({src}, 0), QuadReadLaneAt({src}, 1), QuadReadLaneAt({src}, 2), QuadReadLaneAt({src}, 3));"));
                    self.wv(&dst, &format!("t{t}quad[({pattern:#x}u >> (tb_quad * 2u)) & 3u]"))?;
                }
                self.line("#else");
                self.line(&format!(
                    "float t{t} = asfloat({src}); uint t{t}s = ({:#x}u >> (tb_quad * 2u)) & 3u;",
                    off & 255
                ));
                self.wv(&dst, &format!("asuint(t{t} + ((float)(t{t}s & 1u) - (float)(tb_quad & 1u)) * ddx_fine(t{t}) + ((float)(t{t}s >> 1) - (float)(tb_quad >> 1)) * ddy_fine(t{t}))"))?;
                self.line("#endif");
                Ok(())
            }
            Enc::Sop2
            | Enc::Sopk
            | Enc::Sop1
            | Enc::Sopc
            | Enc::Sopp
            | Enc::Smem
            | Enc::Vop2
            | Enc::Vop1
            | Enc::Vopc
            | Enc::Vop3
            | Enc::Vinterp
            | Enc::Ds
            | Enc::Mubuf
            | Enc::Mtbuf
            | Enc::Mimg
            | Enc::Flat
            | Enc::Exp
            | Enc::Unknown => Err("unsupported encoding".into()),
        }
    }

    fn emit_lds32_cas(&mut self, idx_expr: &str, next_expr: &str, rtn_var: Option<&str>) -> Result<(), String> {
        let t = self.tmp;
        self.tmp += 1;
        let fallback = format!("t{t}old");
        let out = rtn_var.unwrap_or(&fallback);
        if !self.uses_lds64 {
            let decl = if rtn_var.is_none() { format!("uint {out} = 0u; ") } else { String::new() };
            self.line(&format!(
                "{decl}uint t{t}i = {idx_expr}; if ((exec_lo & 1u) && t{t}i < TB_LDS_WORDS) {{ InterlockedOr(tb_lds[t{t}i], 0u, {out}); uint old32; [allow_uav_condition] do {{ old32 = {out}; InterlockedCompareExchange(tb_lds[t{t}i], old32, {next_expr}, {out}); }} while ({out} != old32); }}"
            ));
        } else {
            let save = rtn_var.map_or(String::new(), |v| format!(" {v} = old32;"));
            self.line(&format!(
                "uint t{t}i = {idx_expr}; if ((exec_lo & 1u) && t{t}i < TB_LDS_WORDS) {{ uint t{t}q = t{t}i >> 1; uint64_t t{t}sh = (uint64_t)((t{t}i & 1u) * 32u); uint64_t t{t}mk = (uint64_t)0xffffffffu << t{t}sh; uint64_t t{t}o, t{t}s; InterlockedOr(tb_lds64[t{t}q], 0ULL, t{t}o); uint old32; [allow_uav_condition] do {{ t{t}s = t{t}o; old32 = ((t{t}i & 1u) != 0u) ? uint(t{t}s >> 32) : uint(t{t}s); uint64_t t{t}n = (t{t}s & ~t{t}mk) | ((uint64_t)({next_expr}) << t{t}sh); InterlockedCompareExchange(tb_lds64[t{t}q], t{t}s, t{t}n, t{t}o); }} while (t{t}o != t{t}s);{save} }}"
            ));
        }
        Ok(())
    }
}

fn lds32_cas_next(op: &str, old: &str, data: &str, data1: Option<&str>) -> Result<String, String> {
    Ok(match op {
        "ds_rsub_u32" => format!("({data} - {old})"),
        "ds_inc_u32" => format!("({old} >= {data} ? 0u : ({old} + 1u))"),
        "ds_dec_u32" => format!("(({old} == 0u || {old} > {data}) ? {data} : ({old} - 1u))"),
        "ds_min_i32" => format!("asuint(min(asint({old}), asint({data})))"),
        "ds_max_i32" => format!("asuint(max(asint({old}), asint({data})))"),
        "ds_mskor_b32" => format!("(({old} & ~{data}) | {})", data1.ok_or("missing ds_mskor DATA1")?),
        "ds_cmpst_f32" => {
            format!("(asfloat({old}) == asfloat({data}) ? {} : {old})", data1.ok_or("missing ds_cmpst DATA1")?)
        }
        "ds_add_f32" => format!("asuint(asfloat({old}) + asfloat({data}))"),
        "ds_min_f32" => format!("asuint(tb_min(asfloat({old}), asfloat({data})))"),
        "ds_max_f32" => format!("asuint(tb_max(asfloat({old}), asfloat({data})))"),
        "ds_wrap_b32" => {
            format!("({old} >= {data} ? ({old} - {data}) : ({old} + {}))", data1.ok_or("missing ds_wrap DATA1")?)
        }
        other => return Err(format!("unsupported 32-bit LDS op {other}")),
    })
}
