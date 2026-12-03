//! Scalar loads and flat loads.
use super::*;

impl<'a> Emitter<'a> {
    /// Scalar memory loads.
    pub(in crate::hlsl) fn emit_smem(&mut self, idx: usize, ins: &Insn) -> Result<(), String> {
        let s = &ins.src;
        let d = ins.dst.first().cloned();
        if ins.op <= 4 {
            if let Some(Res::HeapLoad(offset)) = self.res.get(&idx).and_then(|v| v.first()).copied() {
                let value = ssrc_name(u32::from(offset))?;
                self.regs.insert(value.clone());
                let dst = d.ok_or("missing direct descriptor destination")?;
                self.touch(&dst);
                if let Opnd::Sgpr(base) = dst {
                    if self.nonuniform_heap_loads.contains(&idx) {
                        self.nonuniform_heap_sgprs.insert(u16::from(base));
                    } else {
                        self.nonuniform_heap_sgprs.remove(&u16::from(base));
                    }
                }
                let byte_offset = if ins.aux.imm == 0 {
                    value
                } else {
                    format!("({value} + {:#x}u)", crate::rdna2::low_word(ins.aux.imm))
                };
                // An image descriptor's guest slot, kept beside the host index the
                // map gives it, for the heap write bitmap. Read before the
                // destination, which may be the offset register.
                if let (true, 3, Opnd::Sgpr(base)) = (self.heap_writes, ins.op, dst) {
                    self.heap_slot_regs.insert(u16::from(base));
                    self.line(&format!("tb_gslot_{base} = {byte_offset} >> 5;"));
                }
                // Word 1 of a buffer V# holds its stride in bits 16..29. With the
                // runtime's stride table it carries the slot's stride the same way,
                // so an IDXEN access can scale its index (`raw_address`). The slot
                // is read before the destination, which may be the offset register.
                if let (true, 2, Opnd::Sgpr(base @ 0..=104)) = (self.heap_strides, ins.op, dst) {
                    let slot = format!("t{}", self.tmp);
                    self.tmp += 1;
                    self.line(&format!("uint {slot} = {byte_offset} >> 5;"));
                    self.ws(&dst, &format!("tb_heap_index({slot})"))?;
                    let word1 = sreg_opnd(base + 1);
                    self.touch(&word1);
                    self.ws(&word1, &format!("((tb_heap_strides.Load(4u * {slot}) & 0x3fffu) << 16)"))?;
                    self.heap_strides_used = true;
                    return Ok(());
                }
                self.ws(&dst, &format!("tb_heap_index({byte_offset} >> 5)"))?;
                return Ok(());
            }
            if self.pointer_loads.contains_key(&idx) {
                let base = sreg_num(&d.ok_or("no dst")?).ok_or("bad dst")?;
                let soff = ins.raw.get(1).copied().unwrap_or(0) >> 25;
                let dynamic = if soff != 0x7d { format!(" + {}", ssrc_name(soff)?) } else { String::new() };
                if soff < 106 {
                    self.regs.insert(ssrc_name(soff)?);
                }
                let address = format!("{} + {:#x}u{dynamic}", r(&s[0])?, crate::rdna2::low_word(ins.aux.imm));
                return self.pointer_words(
                    idx,
                    &address,
                    1 << ins.op,
                    |k| sreg_opnd(base + u8::try_from(k).expect("a register offset under 256")),
                    true,
                );
            }
            if let Some(Res::HeapSamplerLoad(offset)) = self.res.get(&idx).and_then(|v| v.first()).copied() {
                let value = ssrc_name(u32::from(offset))?;
                self.regs.insert(value.clone());
                let dst = d.ok_or("missing sampler descriptor destination")?;
                self.touch(&dst);
                // The guest sampler-heap pointer is the heap start (as for the static
                // path), so the byte offset over 16 is the descriptor index.
                self.ws(&dst, &format!("({value} >> 4)"))?;
                return Ok(());
            }
            let chosen = !self.chosen_samplers.is_empty()
                && ins.op == 2
                && matches!(ins.src.first(), Some(Opnd::Sgpr(base)) if self.sampler_heap_base == Some(*base));
            if let Some(Opnd::Sgpr(dst)) = d.as_ref().filter(|_| chosen) {
                for (k, value) in [crate::rdna2::low_word(ins.aux.imm) / 16, 0, 0, 0].into_iter().enumerate() {
                    let dst = sreg_opnd(dst + u8::try_from(k).expect("a register offset under 256"));
                    self.touch(&dst);
                    self.ws(&dst, &format!("{value}u"))?;
                }
                return Ok(());
            }
            if let Some(Res::CodeTbl) = self.res.get(&idx).and_then(|v| v.first()) {
                // Constant table embedded in the code section: byte address = pointer
                // (relative to the start of the program) + immediate.
                let n = 1u32 << ins.op;
                let base = sreg_num(&d.ok_or("no dst")?).ok_or("bad dst")?;
                let ndw = ((self.ex.isa_data.len().saturating_sub(self.ex.isa.len())) / 4).max(1);
                let t = self.tmp;
                self.tmp += 1;
                if let Some(offset) = self.static_smem_offset(ins) {
                    self.line(&format!("uint t{t} = ({} + {offset:#x}u) >> 2;", r(&s[0])?));
                    for k in 0..n {
                        self.line(&format!(
                            "uint t{t}_{k} = tb_code[(t{t} + {k}u - {}u) % {ndw}u];",
                            self.ex.isa.len() / 4
                        ));
                    }
                } else {
                    let reg = self.dynamic_code_offset(idx).ok_or("unverified dynamic code-table offset")?;
                    let offset = Opnd::Sgpr(reg);
                    self.touch(&offset);
                    self.line(&format!(
                        "uint t{t} = ({} + {} + {:#x}u - {}u) >> 2;",
                        r(&s[0])?,
                        r(&offset)?,
                        ins.aux.imm,
                        self.ex.isa.len()
                    ));
                    for k in 0..n {
                        self.line(&format!("uint t{t}_{k} = tb_code[t{t} + {k}u];"));
                    }
                }
                for k in 0..n {
                    let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
                    self.touch(&dst);
                    self.ws(&dst, &format!("t{t}_{k}"))?;
                }
                return Ok(());
            }
            self.line("// (descriptor fetch from root table — resolved statically)");
            // A descriptor whose buffer is read through its own address gives that
            // address a zero base (`descriptor_address`).
            if let Some(&(dst, id)) = self.dsel_loads.get(&idx)
                && self.pointer_loads.values().any(|desc| *desc == id)
            {
                // A title scene's view holds the scene's offset in the
                // console-format buffer (`bvh_node`); any other buffer starts
                // at the view.
                let base = match self.pointer_views.get(&id) {
                    Some(Res::Raw(slot, false)) if slot & super::super::bvh_node::SCENE != 0 => {
                        self.bvh_heap = true;
                        [super::super::bvh_node::scene_base(*slot), "0u".to_string()]
                    }
                    _ => {
                        if let Ok(first) = u8::try_from(dst) {
                            self.field_reads.entry(idx).or_default().push(FieldRead::ZeroBase { first });
                        }
                        ["0u".to_string(), "0u".to_string()]
                    }
                };
                for (k, value) in base.iter().enumerate() {
                    let word = sreg_opnd(u8::try_from(usize::from(dst) + k).expect("a scalar register"));
                    self.touch(&word);
                    self.ws(&word, value)?;
                }
            }
            self.emit_texture_size(idx)?;
            self.emit_buffer_count(idx)?;
            return Ok(());
        }
        if matches!(ins.mnemonic.as_str(), "s_gl1_inv" | "s_dcache_inv") {
            if self.is_cs {
                self.line("DeviceMemoryBarrier();");
            }
            return Ok(());
        }
        if ins.mnemonic == "s_get_waveid_in_workgroup" {
            if !self.is_cs {
                return Err("s_get_waveid_in_workgroup outside a compute shader".into());
            }
            let [tx, ty_, _] = compute_group(self.ex);
            let dst = d.ok_or("no dst")?;
            self.touch(&dst);
            return self.ws(&dst, &format!("(((gtid.z * {ty_}u + gtid.y) * {tx}u + gtid.x) / WaveGetLaneCount())"));
        }
        if !(8..=12).contains(&ins.op) {
            return Err("unsupported scalar memory instruction".into());
        }
        let n = 1u32 << (ins.op - 8);
        let base = sreg_num(&d.ok_or("no dst")?).ok_or("bad dst")?;
        let soff = ins.raw.get(1).copied().unwrap_or(0) >> 25;
        // SOFFSET is not an operand of the decoded instruction. VCC and the other
        // special registers are always declared.
        if soff < 106 {
            self.regs.insert(ssrc_name(soff)?);
        }
        let slot = match self.res.get(&idx).and_then(|v| v.first()).copied() {
            Some(Res::HeapBuffer(src)) if self.pixel_heap && self.heap_strides => {
                // A pixel heap buffer is a CBV or a buffer SRV. The heap load put the
                // slot's stride from tb_heap_strides in word 1, as a V# holds it: 0 for
                // a CBV. The slot index is scalar, so the branch is uniform.
                let t = self.tmp;
                self.tmp += 1;
                let offset = if soff != 0x7d { format!(" + {}", ssrc_name(soff)?) } else { String::new() };
                let word1 = sreg_opnd(u8::try_from(src + 1).map_err(|_| "bad heap descriptor")?);
                self.touch(&word1);
                let stride = format!("(({} >> 16) & 0x3fffu)", r(&word1)?);
                let cb = self.bind_heap(HeapView::Constants, src);
                let raw = self.bind_heap(HeapView::Raw, src);
                self.line(&format!("uint tb_o{t} = ({}u{offset}) & ~3u;", crate::rdna2::low_word(ins.aux.imm)));
                for k in 0..n {
                    self.line(&format!("uint t{t}_{k};"));
                }
                self.line(&format!("if ({stride} == 0u) {{"));
                for k in 0..n {
                    self.line(&format!(
                        "    t{t}_{k} = {cb}.data[((tb_o{t} >> 2) + {k}u) >> 2][((tb_o{t} >> 2) + {k}u) & 3u];"
                    ));
                }
                self.line("} else {");
                for k in 0..n {
                    self.line(&format!("    t{t}_{k} = {raw}.Load(tb_o{t} + {}u);", 4 * k));
                }
                self.line("}");
                for k in 0..n {
                    let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
                    self.touch(&dst);
                    self.ws(&dst, &format!("t{t}_{k}"))?;
                }
                return Ok(());
            }
            Some(Res::HeapBuffer(src)) if self.compute_heap => {
                // A compute heap descriptor names a raw SRV (geometry and instance
                // data read by both scalar and vector loads), not a CBV.
                let t = self.tmp;
                self.tmp += 1;
                let offset = if soff != 0x7d { format!(" + {}", ssrc_name(soff)?) } else { String::new() };
                let buf = self.bind_heap(HeapView::Raw, src);
                self.line(&format!("uint tb_o{t} = ({}u{offset}) & ~3u;", crate::rdna2::low_word(ins.aux.imm)));
                for k in 0..n {
                    self.line(&format!("uint t{t}_{k} = {buf}.Load(tb_o{t} + {}u);", 4 * k));
                }
                for k in 0..n {
                    let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
                    self.touch(&dst);
                    self.ws(&dst, &format!("t{t}_{k}"))?;
                }
                return Ok(());
            }
            Some(Res::HeapBuffer(src)) => {
                let t = self.tmp;
                self.tmp += 1;
                let offset = if soff != 0x7d { format!(" + {}", ssrc_name(soff)?) } else { String::new() };
                let buf = self.bind_heap(HeapView::Constants, src);
                self.line(&format!("uint tb_o{t} = ({}u{offset}) >> 2;", crate::rdna2::low_word(ins.aux.imm)));
                for k in 0..n {
                    self.line(&format!("uint t{t}_{k} = {buf}.data[(tb_o{t}+{k}u) >> 2][(tb_o{t}+{k}u)&3u];"));
                }
                for k in 0..n {
                    let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
                    self.touch(&dst);
                    self.ws(&dst, &format!("t{t}_{k}"))?;
                }
                return Ok(());
            }
            Some(Res::Cb(s)) => s,
            Some(res @ (Res::Buf(slot, is_uav) | Res::Raw(slot, is_uav))) => {
                // Snapshot all words before replacing any overlapping destination SGPR.
                let raw = matches!(res, Res::Raw(..));
                let nm = if is_uav { "ubuf" } else { "sbuf" };
                let t = self.tmp;
                self.tmp += 1;
                if raw {
                    let dynamic = if soff != 0x7d { format!(" + {}", ssrc_name(soff)?) } else { String::new() };
                    self.line(&format!("uint t{t} = {:#x}u{dynamic};", crate::rdna2::low_word(ins.aux.imm)));
                    for k in 0..n {
                        self.line(&format!("uint t{t}_{k} = raw_{nm}{slot}.Load(t{t} + {}u);", 4 * k));
                    }
                } else {
                    let words = self.sbuf_words((is_uav, slot)).max(1);
                    let stride = words * 4;
                    if soff == 0x7d {
                        let base_off = crate::rdna2::low_word(ins.aux.imm);
                        for k in 0..n {
                            let off = base_off.wrapping_add(4 * k);
                            let e = off / stride;
                            let w = (off % stride) >> 2;
                            self.line(&format!("uint t{t}_{k} = {nm}{slot}[{e}u].w[{w}u];"));
                        }
                    } else if words.is_power_of_two() {
                        let so = ssrc_name(soff)?;
                        self.line(&format!("uint t{t} = ({:#x}u + {so}) >> 2;", crate::rdna2::low_word(ins.aux.imm)));
                        for k in 0..n {
                            let wi = if k == 0 { format!("t{t}") } else { format!("(t{t} + {k}u)") };
                            let load = if words == 1 {
                                format!("{nm}{slot}[{wi}].w[0]")
                            } else {
                                let sh = words.trailing_zeros();
                                let mask = words - 1;
                                format!("{nm}{slot}[{wi} >> {sh}u].w[{wi} & {mask:#x}u]")
                            };
                            self.line(&format!("uint t{t}_{k} = {load};"));
                        }
                    } else if n > 1 {
                        let so = ssrc_name(soff)?;
                        self.line(&format!("uint t{t} = {:#x}u + {so};", crate::rdna2::low_word(ins.aux.imm)));
                        self.line(&format!("uint t{t}e = t{t} / {stride}u, t{t}w = (t{t} - t{t}e * {stride}u) >> 2;"));
                        for k in 0..n {
                            if k == 0 {
                                self.line(&format!("uint t{t}_0 = {nm}{slot}[t{t}e].w[t{t}w];"));
                            } else if k < words {
                                self.line(&format!(
                                    "uint t{t}w{k} = t{t}w + {k}u; bool t{t}c{k} = t{t}w{k} >= {words}u; uint t{t}_{k} = {nm}{slot}[t{t}e + uint(t{t}c{k})].w[select(t{t}c{k}, t{t}w{k} - {words}u, t{t}w{k})];"
                                ));
                            } else {
                                self.line(&format!("uint t{t}_{k} = tb_sbw_{nm}{slot}(t{t} + {}u);", 4 * k));
                            }
                        }
                    } else {
                        let so = ssrc_name(soff)?;
                        self.line(&format!(
                            "uint t{t}_0 = tb_sbw_{nm}{slot}({:#x}u + {so});",
                            crate::rdna2::low_word(ins.aux.imm)
                        ));
                    }
                }
                for k in 0..n {
                    let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
                    self.touch(&dst);
                    self.ws(&dst, &format!("t{t}_{k}"))?;
                }
                return Ok(());
            }
            _ => return Err("unresolved constant buffer".into()),
        };
        if soff != 0x7d {
            // Dynamic byte offset = imm + SGPR[soffset].
            let so = ssrc_name(soff)?;
            let t = self.tmp;
            self.tmp += 1;
            self.line(&format!("uint t{t} = ({:#x}u + {so}) >> 2;", crate::rdna2::low_word(ins.aux.imm)));
            // Read all words before writing (the offset register may be a destination).
            for k in 0..n {
                self.line(&format!("uint t{t}_{k} = cb{slot}[((t{t} + {k}u) >> 2) & 4095u][(t{t} + {k}u) & 3u];"));
            }
            for k in 0..n {
                let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
                self.touch(&dst);
                self.ws(&dst, &format!("t{t}_{k}"))?;
            }
            return Ok(());
        }
        let w0 = crate::rdna2::low_word(ins.aux.imm) / 4;
        for k in 0..n {
            let w = w0 + k;
            let dst = sreg_opnd(base + u8::try_from(k).expect("a register offset under 256"));
            self.touch(&dst);
            self.ws(&dst, &format!("cb{slot}[{}].{}", w / 4, XYZW[(w % 4) as usize]))?;
        }
        Ok(())
    }

    /// `n` words read from the buffer of a load through a buffer's own address
    /// (`descriptor_address`), at the byte offset `address` computes.
    pub(in crate::hlsl) fn pointer_words(
        &mut self,
        idx: usize,
        address: &str,
        n: u32,
        dst: impl Fn(u32) -> Opnd,
        scalar: bool,
    ) -> Result<(), String> {
        let t = self.tmp;
        self.tmp += 1;
        // Inactive vector lanes can retain stale non-address values in their address
        // VGPR; mask their offset and guard the load before `wv` filters writeback so
        // unbounds-checked root SRVs (such as `tb_bvh_heap`) cannot fault.
        if scalar {
            self.line(&format!("uint t{t} = ({address}) & ~3u;"));
        } else {
            self.line(&format!("uint t{t} = (exec_lo & 1u) ? (({address}) & ~3u) : 0u;"));
        }
        let words: Vec<String> = match self.res.get(&idx).and_then(|v| v.first()).copied() {
            // Read-only raw views are title scenes: the address is an offset in
            // the console-format buffer.
            Some(Res::Raw(_, false)) => {
                self.bvh_heap = true;
                (0..n).map(|k| format!("{}.Load(t{t} + {}u)", super::super::bvh_node::HEAP, 4 * k)).collect()
            }
            Some(Res::Raw(slot, true)) => (0..n).map(|k| format!("raw_ubuf{slot}.Load(t{t} + {}u)", 4 * k)).collect(),
            Some(Res::Buf(slot, is_uav)) => {
                let nm = if is_uav { "ubuf" } else { "sbuf" };
                (0..n).map(|k| format!("tb_sbw_{nm}{slot}(t{t} + {}u)", 4 * k)).collect()
            }
            Some(Res::Cb(slot)) => (0..n)
                .map(|k| format!("cb{slot}[((t{t} >> 2) + {k}u) >> 2 & 4095u][((t{t} >> 2) + {k}u) & 3u]"))
                .collect(),
            other => return Err(format!("load through a buffer address resolved to {other:?}")),
        };
        // Read every word before writing: the address may be a destination.
        if scalar {
            for (k, word) in words.iter().enumerate() {
                self.line(&format!("uint t{t}_{k} = {word};"));
            }
        } else {
            for k in 0..words.len() {
                self.line(&format!("uint t{t}_{k} = 0u;"));
            }
            self.line("[branch] if (exec_lo & 1u) {");
            for (k, word) in words.iter().enumerate() {
                self.line(&format!("    t{t}_{k} = {word};"));
            }
            self.line("}");
        }
        for k in 0..n {
            let target = dst(k);
            if scalar {
                self.touch(&target);
                self.ws(&target, &format!("t{t}_{k}"))?;
            } else {
                self.wv(&target, &format!("t{t}_{k}"))?;
            }
        }
        Ok(())
    }

    /// Loads through a flat address.
    pub(in crate::hlsl) fn emit_flat(&mut self, idx: usize, ins: &Insn) -> Result<(), String> {
        let m = ins.mnemonic.as_str();
        let s = &ins.src;
        let d = ins.dst.first().cloned();
        // LDS (bit 13) sends the loaded data to group shared memory instead of registers.
        if ins.raw[0] & (1 << 13) != 0 {
            return Err("FLAT LDS (load to LDS) unsupported".into());
        }
        match ins.enc {
            Enc::Flat if self.pointer_loads.contains_key(&idx) && flat_ext::is_flat_mem(m) => {
                if ins.aux.mask == 1 {
                    return Err("scratch-memory access unsupported".into());
                }
                self.emit_proven_flat(idx, ins)
            }
            Enc::Flat if m == "flat_load_ushort" => {
                code_table::halfword(&self.insns, idx, self.ex.isa.len(), self.ex.isa_data.len())
                    .ok_or("halfword load does not address a proven PC-relative table")?;
                self.uses_code = true;
                let t = self.tmp;
                self.tmp += 1;
                let addr = r(&s[0])?;
                self.line(&format!("uint t{t} = {addr} - {}u;", self.ex.isa.len()));
                self.wv(
                    &d.ok_or("bad halfword destination")?,
                    &format!("(tb_code[t{t} >> 2] >> ((t{t} & 2u) * 8u)) & 0xffffu"),
                )
            }
            Enc::Flat if m.starts_with("flat_load_dword") && self.pointer_loads.contains_key(&idx) => {
                let n: u32 = match m {
                    "flat_load_dword" => 1,
                    "flat_load_dwordx2" => 2,
                    "flat_load_dwordx3" => 3,
                    _ => 4,
                };
                let Some(Opnd::Vgpr(vd)) = d else { return Err("bad vdst".into()) };
                let address = format!("{} + {:#x}u", r(&s[0])?, crate::rdna2::low_word(ins.aux.imm));
                self.pointer_words(
                    idx,
                    &address,
                    n,
                    |k| Opnd::Vgpr(vd + u8::try_from(k).expect("a register offset under 256")),
                    false,
                )
            }
            Enc::Flat if m.starts_with("flat_load_dword") => {
                // Per-lane load through a 64-bit address. Shaders use this for lookups in
                // constant tables embedded in their own code section (address derived from
                // `s_getpc_b64`), so it is only accepted when the program takes its PC.
                if ins.aux.mask == 1 {
                    return Err("scratch-memory load unsupported".into());
                }
                if !self.insns.iter().any(|i| i.mnemonic == "s_getpc_b64") {
                    return Err("global/flat load in a shader that never takes its PC".into());
                }
                self.uses_code = true;
                let n: u8 = match m {
                    "flat_load_dword" => 1,
                    "flat_load_dwordx2" => 2,
                    "flat_load_dwordx3" => 3,
                    _ => 4,
                };
                let extra = match &s[2] {
                    Opnd::Null => String::new(),
                    o @ (Opnd::Sgpr(_)
                    | Opnd::Vgpr(_)
                    | Opnd::VccLo
                    | Opnd::VccHi
                    | Opnd::ExecLo
                    | Opnd::ExecHi
                    | Opnd::M0
                    | Opnd::Scc
                    | Opnd::ConstInt(_)
                    | Opnd::ConstF32(_)
                    | Opnd::Literal(_)
                    | Opnd::Raw(_)
                    | Opnd::Temp(_)) => format!(" + {}", r(o)?),
                };
                let ndw = ((self.ex.isa_data.len().saturating_sub(self.ex.isa.len())) / 4).max(1);
                let Some(Opnd::Vgpr(vd)) = d else { return Err("bad vdst".into()) };
                let t = self.tmp;
                self.tmp += 1;
                self.line(&format!(
                    "uint t{t} = ({} + {:#x}u{extra}) >> 2;",
                    r(&s[0])?,
                    crate::rdna2::low_word(ins.aux.imm)
                ));
                for k in 0..n {
                    self.line(&format!(
                        "uint t{t}_{k} = tb_code[(t{t} + {k}u - {}u) % {ndw}u];",
                        self.ex.isa.len() / 4
                    ));
                }
                for k in 0..n {
                    self.wv(&Opnd::Vgpr(vd + k), &format!("t{t}_{k}"))?;
                }
                Ok(())
            }
            Enc::Flat if flat_ext::is_flat_mem(m) => {
                if ins.aux.mask == 1 {
                    return Err("scratch-memory access unsupported".into());
                }
                Err("flat/global memory access has no proven buffer address".into())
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
}
