//! Descriptor tracking through one block of instructions.
use super::*;

impl<'a> Emitter<'a> {
    /// The scene a native query's `s_and_b32` mask captured. `symbols` is the
    /// map from before address tracking rewrites the masked register.
    fn record_ray_query_scenes(&mut self, ins: &Insn, symbols: &HashMap<u16, Sym>) -> Result<(), String> {
        let Some(captures) = self.ray_query_captures.get(&ins.offset).cloned() else { return Ok(()) };
        for (scene, query) in captures {
            let candidates = self.desc_candidates(symbols.get(&u16::from(scene))).ok_or_else(|| {
                format!(
                    "ray query at {query:#x}: s{scene} is not a scene descriptor ({:?})",
                    symbols.get(&u16::from(scene))
                )
            })?;
            let [(table, offset)] = candidates[..] else {
                return Err(format!("ray query at {query:#x}: the scene is one of several descriptors"));
            };
            let index = ray_query::resolve_scene(self, table, offset, query)?;
            self.ray_query_scenes.insert(query, index);
        }
        Ok(())
    }

    /// Transfer function for one basic block (also records resources / reports errors).
    pub(in crate::hlsl) fn res_block(
        &mut self,
        insns: &[Insn],
        sym: &mut HashMap<u16, Sym>,
        written: &mut BTreeSet<u16>,
        range: std::ops::Range<usize>,
        track_heap_origin: bool,
    ) -> Result<(), String> {
        let dbg_reg = std::env::var("TB_DFDEBUG").ok().and_then(|v| v.parse::<u16>().ok());
        let mut dbg_prev: Option<Sym> = dbg_reg.and_then(|r| sym.get(&r).copied());
        let block_start = range.start;
        let inline_samplers = self.resource_heap_base.is_some()
            || (self.ex.root_sig.is_none() && self.ex.resources.iter().any(|r| r.res_type == 1))
            // Literal sampler words can name any static sampler with identical state.
            || self.ex.root_sig.as_ref().is_some_and(|r| !r.static_samplers.is_empty())
            || (self.ex.stage == Stage::Compute && self.ex.root_sig.as_ref().is_some_and(|r| !r.static_samplers.is_empty())
                && self.ex.resources.iter().filter(|r| r.res_type == 1).count() > 1);
        let block_end = range.end;
        for idx in range {
            if let Some(r) = dbg_reg {
                let cur = sym.get(&r).copied();
                if cur != dbg_prev && idx > 0 {
                    eprintln!(
                        "  s{r}: {dbg_prev:?} -> {cur:?} by {:#x} {}",
                        insns[idx - 1].offset,
                        insns[idx - 1].mnemonic
                    );
                }
                dbg_prev = cur;
            }
            let ins = &insns[idx];
            let heap_origin = track_heap_origin.then_some(idx);
            // Read reaching sources before invalidating every result word.
            // In-place copies/selects must see the old value, while multiword
            // image/buffer results must not leave stale offset proofs behind.
            let heap_value = heap_offsets::transfer(ins, sym, self.compute_heap, self.pixel_heap);
            // Judged before the instruction's own writes: a load may overwrite its SOFFSET.
            if self.pixel_heap {
                lane_reads::step(ins, sym, self.one_word_vector_mask());
            }
            // Dataflow key of a scalar location: SGPR number, or 1000+ for a lane-spill slot.
            let sg = |o: &Opnd| match o {
                Opnd::Sgpr(n) => Some(u16::from(*n)),
                Opnd::VccLo => Some(106),
                Opnd::VccHi => Some(107),
                Opnd::Temp(n) if *n >= LANE_TEMP_BASE => Some(1000 + (*n - LANE_TEMP_BASE)),
                Opnd::Vgpr(_)
                | Opnd::ExecLo
                | Opnd::ExecHi
                | Opnd::M0
                | Opnd::Scc
                | Opnd::Null
                | Opnd::ConstInt(_)
                | Opnd::ConstF32(_)
                | Opnd::Literal(_)
                | Opnd::Raw(_)
                | Opnd::Temp(_) => None,
            };
            self.step_texture_size(insns, idx, sym)?;
            self.note_buffer_count(insns, idx, sym);
            if self.mesh_bindings.is_some() && ins.mnemonic != "v_nop" {
                for (i, source) in ins.src.iter().enumerate() {
                    let Some(Sym::MeshRawAddress { word, .. }) = sg(source).and_then(|s| sym.get(&s)) else {
                        continue;
                    };
                    let allowed = ins.mnemonic == "s_mov_b32"
                        || (i == 2 && matches!(ins.mnemonic.as_str(), "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32"))
                        // VOP3 uses a spare SRC2 field for these binary operations.
                        || (ins.enc == Enc::Vop3 && i == 2 && *source == Opnd::Sgpr(0)
                            && (ins.mnemonic.starts_with("v_cmp") || matches!(ins.mnemonic.as_str(),
                                "v_sub_f32" | "v_subrev_f32" | "v_add_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_max_f32" | "v_min_f32"
                                | "v_fmac_f32"
                                | "v_mul_hi_u32" | "v_mul_lo_u32" | "v_mul_hi_i32" | "v_mul_u32_u24" | "v_ldexp_f32"
                                | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" | "v_and_b32" | "v_or_b32" | "v_xor_b32"
                                | "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" | "v_max_u32" | "v_min_u32" | "v_max_i32" | "v_min_i32"
                                | "v_bfm_b32" | "v_bcnt_u32_b32" | "v_cvt_pkrtz_f16_f32" | "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32")))
                        || (ins.mnemonic == "s_or_b32" && i == 0 && *word == 1
                            && ins.src.get(1) == Some(&Opnd::Literal(65536)))
                        || (ins.enc == Enc::Smem && ins.op >= 8 && i == 0 && *word == 0)
                        || (matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf) && i == 1 && *word == 0);
                    if !allowed {
                        return Err(format!("mesh root address used as shader data at {:#x}", ins.offset));
                    }
                }
            }
            if idx >= block_start + 3
                && ins.mnemonic == "s_or_b32"
                && let Some((base, slot)) = self.direct_raw_descriptor(&insns[idx - 3..=idx], written)
            {
                sym.insert(base, Sym::DirectRaw(slot));
                sym.remove(&(base + 1));
                written.insert(base + 1);
                continue;
            }
            // Address tracking below rewrites this mask's destination. The query
            // still needs the descriptor the source held before that.
            let query_symbols = self.ray_query_captures.contains_key(&ins.offset).then(|| sym.clone());
            // A word of one of several title scenes, joined from paths that load
            // different ones, is a word of the joined scene for the address steps.
            let scene_words: Vec<(u16, Sym)> = ins.src.iter().filter_map(sg).filter_map(|k| match sym.get(&k).copied() {
                Some(multi @ Sym::Multi { set, k: word @ (0 | 1) }) => {
                    let members = self.multi_sets.get(set as usize)?.clone();
                    members.iter().all(|&(table, off)| matches!(self.table_binding_space(table, off, 32),
                        Ok((Some(0), register, space)) if super::super::scarlett_rays::scene_index(self.ex, space, register).is_some()))
                        .then(|| {
                            let any = descriptor_address::ANY;
                            sym.insert(k, Sym::Address(if word == 0 { descriptor_address::Part::Low(any) } else { descriptor_address::Part::Word1(any) }));
                            (k, multi)
                        })
                }
                _ => None,
            }).collect();
            let stepped = descriptor_address::step(insns, block_start, idx, sym, written);
            for (k, multi) in scene_words {
                if matches!(sym.get(&k), Some(Sym::Address(_))) && !ins.dst.iter().filter_map(sg).any(|d| d == k) {
                    sym.insert(k, multi);
                }
            }
            match stepped {
                descriptor_address::Step::Address => {
                    if let Some(saved) = query_symbols.as_ref() {
                        self.record_ray_query_scenes(ins, saved)?;
                        if let Some(d) = ins.dst.first().and_then(sg) {
                            sym.remove(&d);
                            written.insert(d);
                        }
                    }
                    continue;
                }
                descriptor_address::Step::Data(desc) => {
                    self.pointer_data.insert(idx, desc);
                }
                descriptor_address::Step::Other => {
                    self.pointer_data.remove(&idx);
                }
            }
            match ins.enc {
                Enc::Sop1 | Enc::Sop2
                    if self.mesh_bindings.is_some()
                        && matches!(ins.mnemonic.as_str(), "s_bitset1_b32" | "s_or_b32")
                        && ins.src.get(if ins.mnemonic == "s_or_b32" { 1 } else { 0 })
                            == Some(&if ins.mnemonic == "s_or_b32" {
                                Opnd::Literal(65536)
                            } else {
                                Opnd::ConstInt(16)
                            }) =>
                {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        let source = if ins.mnemonic == "s_or_b32" { ins.src.first().and_then(sg) } else { Some(d) };
                        let high = source.and_then(|s| sym.get(&s)).copied();
                        sym.remove(&d);
                        if let Some(Sym::MeshRawAddress { register, word: 1 }) = high {
                            sym.insert(d, Sym::MeshRawAddress { register, word: 2 });
                        }
                        written.insert(d);
                    }
                }
                Enc::Sop2 if ins.mnemonic == "s_and_b32" && self.ray_query_captures.contains_key(&ins.offset) => {
                    // The masked address of a scene descriptor a native query replaced.
                    self.record_ray_query_scenes(ins, sym)?;
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        sym.remove(&d);
                        written.insert(d);
                    }
                }
                Enc::Sop2
                    if matches!(ins.mnemonic.as_str(), "s_xor_b32" | "s_or_b32" | "s_and_b32")
                        && ins.src.len() == 2
                        && ins.src.iter().any(|o| matches!(o, Opnd::ConstInt(_) | Opnd::Literal(_)))
                        && ins.src.iter().any(|o| {
                            matches!(sg(o).and_then(|s| sym.get(&s)), Some(Sym::HeapOffset | Sym::HeapSamplerOffset))
                        }) =>
                {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        let known = |o: &Opnd| sg(o).and_then(|s| sym.get(&s).copied());
                        let literal = |o: &Opnd| match o {
                            Opnd::ConstInt(v) => Some(crate::rdna2::low_word(*v)),
                            Opnd::Literal(v) => Some(*v),
                            Opnd::Sgpr(_)
                            | Opnd::Vgpr(_)
                            | Opnd::VccLo
                            | Opnd::VccHi
                            | Opnd::ExecLo
                            | Opnd::ExecHi
                            | Opnd::M0
                            | Opnd::Scc
                            | Opnd::Null
                            | Opnd::ConstF32(_)
                            | Opnd::Raw(_)
                            | Opnd::Temp(_) => None,
                        };
                        let result = [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
                            let kind = known(&ins.src[a])?;
                            let mask = match kind {
                                Sym::HeapOffset => 31,
                                Sym::HeapSamplerOffset => 15,
                                Sym::DirectRaw(_)
                                | Sym::MeshRawAddress { .. }
                                | Sym::SamplerOffset(_)
                                | Sym::HeapSampler(_)
                                | Sym::HeapDescriptor(..)
                                | Sym::HeapWord(..)
                                | Sym::HeapSamplerIndex(_)
                                | Sym::NoLaneRead
                                | Sym::InlineWord(_)
                                | Sym::Table(_)
                                | Sym::Desc { .. }
                                | Sym::Multi { .. }
                                | Sym::Code
                                | Sym::Size(_)
                                | Sym::Address(_)
                                | Sym::MaybeAddress(_) => return None,
                            };
                            let value = literal(&ins.src[b])?;
                            (ins.mnemonic == "s_and_b32" || value & mask == 0).then_some(kind)
                        });
                        // The ordinary scalar write invalidates all other facts.
                        sym.remove(&d);
                        written.insert(d);
                        if let Some(kind) = result {
                            sym.insert(d, kind);
                        }
                    }
                }
                Enc::Sop2
                    if self.resource_heap_base.is_some()
                        && ins.mnemonic == "s_lshl_b32"
                        && ins.src.get(1) == Some(&Opnd::ConstInt(5)) =>
                {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        sym.insert(d, Sym::HeapOffset);
                        written.insert(d);
                    }
                }
                Enc::Sop1
                    if inline_samplers
                        && ins.mnemonic == "s_brev_b32"
                        && matches!(ins.src.first(), Some(Opnd::ConstInt(_) | Opnd::Literal(_))) =>
                {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        let word = match ins.src[0] {
                            Opnd::ConstInt(v) => crate::rdna2::low_word(v),
                            Opnd::Literal(v) => v,
                            Opnd::Sgpr(_)
                            | Opnd::Vgpr(_)
                            | Opnd::VccLo
                            | Opnd::VccHi
                            | Opnd::ExecLo
                            | Opnd::ExecHi
                            | Opnd::M0
                            | Opnd::Scc
                            | Opnd::Null
                            | Opnd::ConstF32(_)
                            | Opnd::Raw(_)
                            | Opnd::Temp(_) => unreachable!(),
                        };
                        sym.insert(d, Sym::InlineWord(word.reverse_bits()));
                        written.insert(d);
                    }
                }
                Enc::Sopk if inline_samplers && ins.mnemonic == "s_movk_i32" => {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        sym.insert(d, Sym::InlineWord(crate::rdna2::low_word(ins.aux.imm)));
                        written.insert(d);
                    }
                }
                Enc::Sop2
                    if ins.mnemonic == "s_lshl_b32"
                        && ins.src.get(1) == Some(&Opnd::ConstInt(4))
                        && ins.src.first().and_then(sg).is_some() =>
                {
                    if let (Some(d), Some(source)) = (ins.dst.first().and_then(sg), ins.src.first().and_then(sg)) {
                        let entry = match sym.get(&source) {
                            Some(Sym::Table(t)) => Some(*t),
                            None if !written.contains(&source) => u8::try_from(source).ok(),
                            _ => None,
                        };
                        if let Some(index) = entry.and_then(|n| sampler_heap::index(self.ex, n)) {
                            sym.insert(d, Sym::SamplerOffset(index));
                        } else if self.pixel_heap {
                            sym.insert(d, Sym::HeapSamplerOffset);
                        } else {
                            sym.remove(&d);
                        }
                        written.insert(d);
                    }
                }
                Enc::Sop1 if ins.mnemonic == "s_mov_b32" => {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        if inline_samplers || self.mesh_bindings.is_some() {
                            let literal = match ins.src.first() {
                                Some(Opnd::ConstInt(i)) => Some(crate::rdna2::low_word(*i)),
                                Some(Opnd::Literal(v)) => Some(*v),
                                _ => None,
                            };
                            if let Some(v) = literal {
                                sym.insert(d, Sym::InlineWord(v));
                                written.insert(d);
                                continue;
                            }
                        }
                        match ins.src.first().and_then(sg).and_then(|s| sym.get(&s).cloned()) {
                            Some(v) => {
                                sym.insert(d, v);
                            }
                            None => {
                                // A never-written user SGPR copied before use is still a table pointer.
                                let s = ins.src.first().and_then(sg);
                                match s {
                                    Some(s) if !written.contains(&s) => {
                                        sym.insert(
                                            d,
                                            Sym::Table(
                                                u8::try_from(s).map_err(|_| "a table pointer outside the SGPRs")?,
                                            ),
                                        );
                                    }
                                    _ => {
                                        sym.remove(&d);
                                    }
                                }
                            }
                        }
                        written.insert(d);
                        if let Some(s) = ins.src.first().and_then(sg)
                            && matches!(sym.get(&d), Some(Sym::Desc { k: 0, .. }) | Some(Sym::Multi { k: 0, .. }))
                        {
                            self.dsel_moves.insert(idx, (d, s));
                        }
                    }
                }
                Enc::Sop1 if ins.mnemonic == "s_mov_b64" => {
                    // 64-bit moves copy descriptors two dwords at a time
                    // (`s_mov_b64 s44, s84` + `s_mov_b64 s46, s86` moves a 4-dword descriptor).
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        let s = ins.src.first().and_then(sg);
                        for k in 0..2u16 {
                            match s.and_then(|s| sym.get(&(s + k)).cloned()) {
                                Some(v) => {
                                    if k == 0 && matches!(v, Sym::Desc { k: 0, .. } | Sym::Multi { k: 0, .. }) {
                                        self.dsel_moves.insert(idx, (d, s.unwrap_or(d)));
                                    }
                                    sym.insert(d + k, v);
                                }
                                None => match s {
                                    // A never-written user SGPR is a root table pointer (see
                                    // s_mov_b32); a 64-bit copy carries it in the low half.
                                    Some(s) if k == 0 && !written.contains(&s) => {
                                        sym.insert(
                                            d,
                                            Sym::Table(
                                                u8::try_from(s).map_err(|_| "a table pointer outside the SGPRs")?,
                                            ),
                                        );
                                    }
                                    _ => {
                                        sym.remove(&(d + k));
                                    }
                                },
                            }
                            written.insert(d + k);
                        }
                    }
                }
                // s_setreg_* program a hardware mode register; the encoding's register
                // field is not an SGPR destination.
                Enc::Sopk if ins.mnemonic.starts_with("s_setreg") => {}
                // A code pointer taken through a VGPR: `v = index*4 + sCode` followed by
                // `v_readfirstlane sBase, v` and `s_load [sBase]` is a constant-table lookup
                // with a run-time index (ColorDeficiencyMain, cc45bda725a0f774). VGPRs are
                // tracked under keys 2000+ for exactly this.
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if heap_value.is_some() => {
                    if let (Some(Opnd::Vgpr(v)), Some(value)) = (ins.dst.first(), heap_value) {
                        sym.insert(2000 + u16::from(*v), value);
                    }
                }
                // A word of a heap descriptor copied to every active lane. The read that
                // `descriptor_broadcast` proved returns this copy brings it back.
                Enc::Vop1 if self.descriptor_copies.contains(&idx) => {
                    if let (Some(Opnd::Vgpr(v)), Some(source)) = (ins.dst.first(), ins.src.first().and_then(sg)) {
                        match sym.get(&source).copied().filter(|s| broadcast_word(*s)) {
                            Some(word) => sym.insert(2000 + u16::from(*v), word),
                            None => sym.remove(&(2000 + u16::from(*v))),
                        };
                    }
                }
                Enc::Vop2 | Enc::Vop3
                    if matches!(ins.mnemonic.as_str(), "v_add_co_u32" | "v_add_nc_u32")
                        && ins.src.iter().any(|o| sg(o).map(|s| sym.get(&s) == Some(&Sym::Code)).unwrap_or(false)) =>
                {
                    if let Some(Opnd::Vgpr(v)) = ins.dst.first() {
                        sym.insert(2000 + u16::from(*v), Sym::Code);
                    }
                }
                Enc::Vop1 if ins.mnemonic == "v_readfirstlane_b32" => {
                    let code = matches!(ins.src.first(), Some(Opnd::Vgpr(v)) if sym.get(&(2000 + u16::from(*v))) == Some(&Sym::Code));
                    let heap = match ins.src.first() {
                        Some(Opnd::Vgpr(v)) => sym
                            .get(&(2000 + u16::from(*v)))
                            .copied()
                            .filter(|s| matches!(s, Sym::HeapOffset | Sym::HeapSamplerOffset)),
                        _ => None,
                    };
                    let word = match ins.src.first() {
                        Some(Opnd::Vgpr(v)) if self.descriptor_reads.contains(&idx) => {
                            sym.get(&(2000 + u16::from(*v))).copied().filter(|s| broadcast_word(*s))
                        }
                        _ => None,
                    };
                    // Judged again on each visit: the last one sees the block's final state.
                    if heap.is_some() || matches!(word, Some(Sym::HeapDescriptor(..) | Sym::HeapSamplerIndex(_))) {
                        self.heap_index_reads.insert(idx);
                    } else {
                        self.heap_index_reads.remove(&idx);
                    }
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        if let Some(heap) = heap.or(word) {
                            // readfirstlane copies one lane's byte offset into an SGPR.
                            // Later uses index ResourceDescriptorHeap[sN]: the SGPR is
                            // uniform until something writes it, which rebinds the handle.
                            sym.insert(d, heap);
                        } else if code {
                            sym.insert(d, Sym::Code);
                        } else {
                            sym.remove(&d);
                        }
                        written.insert(d);
                    }
                }
                Enc::Sop1 if ins.mnemonic == "s_getpc_b64" => {
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        sym.insert(d, Sym::Code);
                        sym.remove(&(d + 1));
                        written.insert(d);
                        written.insert(d + 1);
                    }
                }
                Enc::Sop2 if matches!(ins.mnemonic.as_str(), "s_add_u32" | "s_add_i32") => {
                    // Pointer arithmetic keeps a code pointer a code pointer.
                    let is_code =
                        ins.src.iter().any(|o| sg(o).map(|s| sym.get(&s) == Some(&Sym::Code)).unwrap_or(false));
                    if let Some(d) = ins.dst.first().and_then(sg) {
                        if is_code {
                            sym.insert(d, Sym::Code);
                        } else {
                            sym.remove(&d);
                        }
                        written.insert(d);
                    }
                }
                Enc::Smem
                    if ins.op <= 4
                        && ins.src.first().and_then(sg).map(|b| sym.get(&b) == Some(&Sym::Code)).unwrap_or(false) =>
                {
                    // Read from an embedded constant table.
                    let n = 1u32 << ins.op;
                    let d = ins.dst.first().and_then(sg).ok_or("s_load: bad dst")?;
                    if self.static_smem_offset(ins).is_none() && self.dynamic_code_offset(idx).is_none() {
                        return Err(format!(
                            "s_load at {:#x}: code-table read with dynamic soffset unsupported",
                            ins.offset
                        ));
                    }
                    self.uses_code = true;
                    self.res.insert(idx, vec![Res::CodeTbl]);
                    for (_, r) in words(d, n) {
                        sym.remove(&r);
                        written.insert(r);
                    }
                }
                Enc::Smem
                    if ins.op <= 4
                        && ins.src.first().and_then(sg).and_then(|b| descriptor_address::pointer(sym, b)).is_some() =>
                {
                    let n = 1u32 << ins.op;
                    let b = ins.src.first().and_then(sg).ok_or("s_load: bad base")?;
                    let d = ins.dst.first().and_then(sg).ok_or("s_load: bad dst")?;
                    let desc = descriptor_address::pointer(sym, b).ok_or("s_load: bad base")?;
                    let buffer = self.pointer_buffer(desc)?;
                    self.res.insert(idx, vec![buffer]);
                    self.pointer_loads.insert(idx, desc);
                    // What a scene holds may be addresses in the same view.
                    for (_, r) in words(d, n) {
                        sym.insert(r, Sym::Address(descriptor_address::Part::Loaded(desc)));
                        written.insert(r);
                    }
                }
                Enc::Flat if flat_ext::is_flat_mem(&ins.mnemonic) => {
                    let desc = match (ins.src.get(2), ins.src.first()) {
                        (Some(Opnd::Sgpr(s)), _) => {
                            descriptor_address::pointer(sym, u16::from(*s)).or_else(|| match ins.src.first() {
                                Some(Opnd::Vgpr(v)) => descriptor_address::pointer(sym, 2000 + u16::from(*v)),
                                _ => None,
                            })
                        }
                        (_, Some(Opnd::Vgpr(v))) => descriptor_address::pointer(sym, 2000 + u16::from(*v)),
                        _ => None,
                    };
                    if let Some(desc) = desc {
                        let buffer = self.pointer_buffer(desc)?;
                        self.res.insert(idx, vec![buffer]);
                        self.pointer_loads.insert(idx, desc);
                        if ins.mnemonic.starts_with("flat_load_dword") {
                            let words = match ins.mnemonic.as_str() {
                                "flat_load_dword" => 1,
                                "flat_load_dwordx2" => 2,
                                "flat_load_dwordx3" => 3,
                                _ => 4,
                            };
                            if let Some(Opnd::Vgpr(v)) = ins.dst.first() {
                                for k in 0..words {
                                    sym.insert(
                                        2000 + u16::from(*v) + k,
                                        Sym::Address(descriptor_address::Part::Loaded(desc)),
                                    );
                                }
                            }
                        }
                    }
                }
                Enc::Smem if ins.op <= 4 => {
                    let n = 1u32 << ins.op;
                    let b = ins.src.first().and_then(sg).ok_or("s_load: bad base")?;
                    let d = ins.dst.first().and_then(sg).ok_or("s_load: bad dst")?;
                    let table = match sym.get(&b) {
                        Some(Sym::Table(t)) => *t,
                        None if !written.contains(&b) => {
                            u8::try_from(b).map_err(|_| "a table pointer outside the SGPRs")?
                        }
                        other => {
                            return Err(format!(
                                "s_load at {:#x}: base s{b} is not a root table pointer ({other:?})",
                                ins.offset
                            ));
                        }
                    };
                    // A root descriptor's address is not a table pointer: a load
                    // through it reads the buffer's own words, and treating it as
                    // a descriptor fetch would leave the destination unwritten.
                    if root_address_sgprs(self.ex).contains(&table) {
                        return Err(format!(
                            "s_load at {:#x}: base s{table} is a root descriptor address, not a table pointer",
                            ins.offset
                        ));
                    }
                    if (ins.raw.get(1).copied().unwrap_or(0) >> 25) != 0x7d {
                        let soff = (ins.raw[1] >> 25) as u16;
                        // A pixel wave includes helper lanes, which host wave intrinsics skip:
                        // an index read from one lane is not the guest's there.
                        // In compute the heap pointer itself is verified (the one FSSM class-5
                        // user record), so any descriptor-sized load from it at a run-time
                        // SOFFSET is a heap fetch, however the byte offset was computed.
                        // Nothing in the program tells a constant buffer from a raw buffer
                        // in the heap. The runtime's stride table (t1, space32766) does: it
                        // holds 0 for a CBV and the view's stride for a buffer SRV or UAV.
                        // The index must not come from a lane, so the branch on it is uniform.
                        let pixel_buffer = self.pixel_heap && n == 4 && self.resource_heap_base == Some(table);
                        if pixel_buffer && !(soff < 106 && lane_reads::clean(sym, soff)) {
                            return Err(format!(
                                "s_load at {:#x}: heap buffer in a pixel shader at a lane's index",
                                ins.offset
                            ));
                        }
                        if pixel_buffer && !self.heap_strides {
                            return Err(format!(
                                "s_load at {:#x}: heap buffer in a pixel shader needs the console descriptor stride",
                                ins.offset
                            ));
                        }
                        let heap_offset = sym.get(&soff) == Some(&Sym::HeapOffset)
                            || pixel_buffer
                            || (self.compute_heap && !self.pixel_heap && soff < 106 && written.contains(&soff));
                        if self.resource_heap_base == Some(table)
                            && matches!(n, 4 | 8)
                            && (ins.aux.imm == 0
                                || (ins.aux.imm >= 0
                                    && ins.aux.imm % 32 == 0
                                    && sym.get(&soff) == Some(&Sym::HeapOffset)))
                            && heap_offset
                        {
                            for (k, r) in (0u8..).zip(d..d + u16::try_from(n).expect("at most 16 words")) {
                                sym.insert(r, Sym::HeapWord(k, heap_origin));
                                written.insert(r);
                            }
                            sym.insert(d, Sym::HeapDescriptor(n, heap_origin));
                            self.res.insert(idx, vec![Res::HeapLoad(soff)]);
                            if self.compute_heap
                                && self.has_bvh_test
                                && n == 4
                                && d <= 102
                                && descriptor_address::heap_page(&insns[idx + 1..block_end], d)
                            {
                                use descriptor_address::Part;
                                let origin =
                                    descriptor_address::heap_origin(idx).ok_or("scene fetch index overflow")?;
                                self.heap_scene_loads.insert(idx);
                                sym.insert(d, Sym::Address(Part::Low(origin)));
                                sym.insert(d + 1, Sym::Address(Part::Word1(origin)));
                            }
                            continue;
                        }
                        // A sampler picked at run time from the directly indexed compute sampler
                        // heap (CS_RaytracingResolve: per-material index << 4, then a waterfall).
                        // Statically resolved sampler offsets keep their own path below.
                        if self.sampler_heap_base == Some(table)
                            && n == 4
                            && ins.aux.imm == 0
                            && soff < 106
                            && written.contains(&soff)
                            && (!self.pixel_heap || sym.get(&soff) == Some(&Sym::HeapSamplerOffset))
                            && !matches!(sym.get(&soff), Some(Sym::SamplerOffset(_)))
                        {
                            for k in 0..4u8 {
                                sym.insert(d + u16::from(k), Sym::HeapWord(k, heap_origin));
                                written.insert(d + u16::from(k));
                            }
                            sym.insert(d, Sym::HeapSamplerIndex(heap_origin));
                            self.res.insert(idx, vec![Res::HeapSamplerLoad(soff)]);
                            continue;
                        }
                        if let Some(Sym::SamplerOffset(index)) = sym.get(&soff).copied() {
                            // Four dwords per sampler, on the heap pointer following
                            // s8 (table) and its immediately following root constants.
                            if u32::from(table) == 9 + index.count && n == 4 && ins.aux.imm == 0 {
                                for k in 0..4 {
                                    sym.remove(&(d + k));
                                    written.insert(d + k);
                                }
                                self.root_sampler_loads.insert(idx, (table, index));
                                sym.insert(d, Sym::HeapSampler(index));
                                continue;
                            }
                        }
                        // Preserve heap-specific lowering above. Only fold an ordinary
                        // descriptor-table offset when every reaching path proves its value.
                    }
                    let Some(off) = self.static_smem_offset(ins) else {
                        if let Some((reg, imm, candidates)) = self.bounded_cbv_offsets(idx, table, b, d) {
                            let set = match self.multi_sets.iter().position(|v| *v == candidates) {
                                Some(set) => set,
                                None => {
                                    self.multi_sets.push(candidates);
                                    self.multi_sets.len() - 1
                                }
                            };
                            let set = u16::try_from(set).map_err(|_| "too many descriptor sets")?;
                            for (k, r) in words(d, n) {
                                sym.insert(r, Sym::Multi { set, k });
                                written.insert(r);
                            }
                            self.dsel_runtime.insert(idx, (d, table, reg, imm));
                            continue;
                        }
                        return Err(format!("s_load at {:#x}: dynamic soffset unsupported", ins.offset));
                    };
                    if self.mesh_bindings.as_ref().is_some_and(|mesh| {
                        self.sampler_heap_base != Some(table)
                            && (!matches!(n, 4 | 8) || !mesh.tables.contains_key(&(table, off)))
                    }) {
                        return Err(format!("unverified mesh descriptor load at {:#x}", ins.offset));
                    }
                    for (k, r) in words(d, n) {
                        sym.insert(r, Sym::Desc { table, off, k });
                        self.dsel_loads.insert(idx, (d, (u32::from(table) << 24) | off));
                        written.insert(r);
                    }
                }
                Enc::Smem if matches!(ins.mnemonic.as_str(), "s_gl1_inv" | "s_dcache_inv") => {}
                Enc::Smem if ins.mnemonic == "s_get_waveid_in_workgroup" => {
                    if let Some(d) = ins.dst.first().and_then(sreg_num).map(u16::from) {
                        sym.remove(&d);
                        written.insert(d);
                    }
                }
                // Only the loads read a descriptor. Scratch loads, cache controls,
                // timers and probes share the encoding.
                Enc::Smem if !(8..=12).contains(&ins.op) => {
                    return Err(format!("unsupported scalar memory instruction at {:#x}", ins.offset));
                }
                Enc::Smem => {
                    let n = 1u32 << (ins.op - 8);
                    let b = ins.src.first().and_then(sg).ok_or("s_buffer_load: bad base")?;
                    let d = ins.dst.first().and_then(sreg_num).map(u16::from).ok_or("s_buffer_load: bad dst")?;
                    if let Some(raw) = self.mesh_raw_descriptor(sym, b)? {
                        self.res.insert(idx, vec![raw]);
                        for (_, k) in words(d, n) {
                            sym.remove(&k);
                            written.insert(k);
                        }
                        continue;
                    }
                    if heap_descriptor(sym, b, 4) {
                        self.res.insert(idx, vec![Res::HeapBuffer(b)]);
                        for (_, k) in words(d, n) {
                            sym.remove(&k);
                            written.insert(k);
                        }
                        continue;
                    }
                    if let Some(Sym::DirectRaw(slot)) = sym.get(&b) {
                        self.res.insert(idx, vec![Res::Raw(*slot, false)]);
                        for (_, k) in words(d, n) {
                            sym.remove(&k);
                            written.insert(k);
                        }
                        continue;
                    }
                    // A V# built inline from a root descriptor's GPU address (FSSM class 0x100
                    // row at that user SGPR, e.g. VS_LinearDepth's s[11:12]) reads the raw SRV
                    // that PSV declares at the row's register.
                    if let Some(Sym::Table(t)) = sym.get(&b).copied()
                        && let Some(raw) = self.root_raw_srv(t)
                    {
                        self.res.insert(idx, vec![raw]);
                        for (_, k) in words(d, n) {
                            sym.remove(&k);
                            written.insert(k);
                        }
                        continue;
                    }
                    // CBV descriptors sit on a 32-byte stride (cb1 is loaded from table offset
                    // 0x20 in MainOnePassPointLightPS).
                    let cands = self.desc_candidates(sym.get(&b)).ok_or_else(|| {
                        format!(
                            "s_buffer_load at {:#x}: base s{b} is not a buffer descriptor ({:?})",
                            ins.offset,
                            sym.get(&b)
                        )
                    })?;
                    // A dynamic SOFFSET register indexes the buffer at run time: size the
                    // cbuffer declaration to the D3D12 maximum (64 KiB = 4096 vec4).
                    let dynamic = (ins.raw.get(1).copied().unwrap_or(0) >> 25) != 0x7d;
                    let end = if dynamic { 4096 * 4 } else { crate::rdna2::low_word(ins.aux.imm) / 4 + n };
                    let mut out: Vec<(u32, Res)> = Vec::new();
                    // A scalar load reads whatever buffer the descriptor names. From the CBV
                    // table that is a constant buffer; from the SRV / UAV table it is a
                    // (structured) buffer addressed by byte offset, e.g. the sky-light
                    // spherical-harmonics buffer read by ReflectionEnvironmentSkyLighting.
                    // Only the unambiguous case is handled; with several candidate
                    // descriptors the load is still treated as a constant buffer (debt).
                    for (table, off) in &cands {
                        let (kind, slot) = self.table_binding(*table, *off, 32)?;
                        let buffer_kind = kind.filter(|k| *k <= 1 && cands.len() == 1);
                        if let Some(k) = buffer_kind {
                            if let Some(raw) = self.raw_binding(slot, k == 1) {
                                out.push(((u32::from(*table) << 24) | off, raw));
                                continue;
                            }
                            let key = (k == 1, slot);
                            let e = self.sbuf.entry(key).or_insert(0);
                            *e = (*e).max(4);
                            self.sbuf_flat.insert(key);
                            out.push(((u32::from(*table) << 24) | off, Res::Buf(slot, k == 1)));
                            continue;
                        }
                        let e = self.cb_size.entry(slot).or_insert(0);
                        *e = (*e).max(end);
                        out.push(((u32::from(*table) << 24) | off, Res::Cb(slot)));
                    }
                    self.res.insert(idx, vec![out[0].1]);
                    if out.len() > 1 {
                        self.bsel.insert(idx, (b, out));
                    }
                    for (_, r) in words(d, n) {
                        sym.remove(&r);
                        written.insert(r);
                    }
                }
                Enc::Mtbuf => {
                    let rs = ins.src.get(1).and_then(sg).ok_or("mtbuf: bad srsrc")?;
                    if self.compute_heap && heap_descriptor(sym, rs, 4) {
                        self.res.insert(idx, vec![Res::HeapRaw(rs)]);
                        continue;
                    }
                    let root_raw = match sym.get(&rs).copied() {
                        Some(Sym::Table(t)) if self.mesh_bindings.is_none() => self.root_raw_srv(t),
                        _ => None,
                    };
                    let raw = match root_raw {
                        Some(raw) => raw,
                        None => match self.mesh_raw_descriptor(sym, rs)? {
                            Some(raw) => raw,
                            None => {
                                if let Some(cands) = self.desc_candidates(sym.get(&rs)) {
                                    self.mubuf_res(ins, cands[0].1, cands[0].0)?
                                } else {
                                    return Err("typed buffer load requires a verified linear root SRV".into());
                                }
                            }
                        },
                    };
                    self.res.insert(idx, vec![raw]);
                }
                // buffer_gl0_inv / buffer_gl1_inv (MUBUF 0x71 / 0x72) have no resource operands.
                Enc::Mubuf if ins.op == 0x71 || ins.op == 0x72 => {}
                Enc::Mubuf => {
                    // The address operands have been read. A buffer load replaces
                    // its result even when it overlaps the VGPR address tuple.
                    if ins.mnemonic.starts_with("buffer_load")
                        && let Some(Opnd::Vgpr(v)) = ins.dst.first()
                    {
                        for word in 0..heap_offsets::result_words(ins) {
                            let key = 2000 + u16::from(*v) + word;
                            if matches!(sym.get(&key), Some(Sym::Address(_) | Sym::MaybeAddress(_))) {
                                sym.remove(&key);
                            }
                        }
                    }
                    let rs = ins.src.get(1).and_then(sg).ok_or("mubuf: bad srsrc")?;
                    // Never retain a provisional proof from another CFG visit.
                    self.raw_byte_index.remove(&ins.offset);
                    if let Some(raw) = self.mesh_raw_descriptor(sym, rs)? {
                        self.raw_byte_index.insert(ins.offset);
                        self.res.insert(idx, vec![raw]);
                        continue;
                    }
                    if let Some(Sym::DirectRaw(slot)) = sym.get(&rs) {
                        if raw_index::local_byte_descriptor(&insns[block_start..idx], rs) {
                            self.raw_byte_index.insert(ins.offset);
                        }
                        self.res.insert(idx, vec![Res::Raw(*slot, false)]);
                        continue;
                    }
                    if self.compute_heap && heap_descriptor(sym, rs, 4) {
                        self.res.insert(idx, vec![Res::HeapRaw(rs)]);
                        continue;
                    }
                    if let Some(Sym::Table(t)) = sym.get(&rs).copied()
                        && let Some(raw) = self.root_raw_srv(t)
                    {
                        self.raw_byte_index.insert(ins.offset);
                        self.res.insert(idx, vec![raw]);
                        continue;
                    }
                    let cands = self.desc_candidates(sym.get(&rs)).ok_or_else(|| {
                        format!("mubuf at {:#x}: s{rs} not a buffer descriptor ({:?})", ins.offset, sym.get(&rs))
                    })?;
                    let mut out: Vec<(u32, Res)> = Vec::new();
                    for (table, off) in &cands {
                        out.push(((u32::from(*table) << 24) | off, self.mubuf_res(ins, *off, *table)?));
                    }
                    if out.iter().all(|(_, resource)| matches!(resource, Res::Raw(..))) {
                        self.raw_byte_index.insert(ins.offset);
                    }
                    self.res.insert(idx, vec![out[0].1]);
                    if out.len() > 1 {
                        self.bsel.insert(idx, (rs, out));
                    }
                }
                Enc::Mimg if matches!(ins.op, 230 | 231) => {
                    // A console node test reads the scene view its resource's base
                    // came from (`bvh_node`).
                    let rsrc = ins.src.last().and_then(sg).ok_or("bvh: bad resource")?;
                    let node = (ins.op == 231).then(|| ins.src.first()).flatten().and_then(|o| match o {
                        Opnd::Vgpr(v) => Some(2000 + u16::from(*v)),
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
                        | Opnd::Temp(_) => None,
                    });
                    let desc = descriptor_address::view(sym, rsrc, node).ok_or_else(|| {
                        format!(
                            "raw BVH node intersection at {:#x}: resource base s{rsrc} is not a scene address ({:?})",
                            ins.offset,
                            sym.get(&rsrc)
                        )
                    })?;
                    let buffer = self.pointer_buffer(desc)?;
                    self.res.insert(idx, vec![buffer]);
                    self.pointer_loads.insert(idx, desc);
                    if let Some(Opnd::Vgpr(v)) = ins.dst.first() {
                        for k in 0..4 {
                            sym.insert(2000 + u16::from(*v) + k, Sym::Address(descriptor_address::Part::Loaded(desc)));
                        }
                    }
                }
                Enc::Mimg => {
                    let n = ins.src.len();
                    let rs = ins.src.get(n - 2).and_then(sg).ok_or("mimg: bad srsrc")?;
                    let ss = ins.src.get(n - 1).and_then(sg).ok_or("mimg: bad ssamp")?;
                    let dim = crate::rdna2::low_word(ins.aux.imm);
                    let mut tex_res: Vec<(u32, Res)> = Vec::new();
                    if heap_descriptor(sym, rs, 8) {
                        let load = self.compute_heap
                            && matches!(ins.mnemonic.as_str(), "image_load" | "image_load_mip")
                            && matches!(dim, 0 | 1 | 2 | 4 | 5);
                        // The heap does not name a view's component type. Sampling needs a
                        // float view; a texel load does not (see `heap_load_ty`).
                        let cube = self.compute_heap && dim == 3;
                        let size = self.compute_heap && matches!(dim, 0..=5) && ins.mnemonic == "image_get_resinfo";
                        // A level query takes the coordinates within a slice, so a 2D
                        // array is queried like the 2D view of one of its slices.
                        let lod = self.pixel_heap && matches!(dim, 1 | 5) && ins.mnemonic == "image_get_lod";
                        // Heap image stores infer float, uint, or sint from the producing instructions.
                        let store = matches!(ins.mnemonic.as_str(), "image_store" | "image_store_mip")
                            && matches!(dim, 0 | 1 | 2 | 4 | 5)
                            && self.compute_heap
                            && matches!(self.ex.stage, Stage::Compute | Stage::Pixel);
                        // 32-bit image atomics on a UAV in the heap: a scalar uint view.
                        let atomic = heap_image_atomic(&ins.mnemonic)
                            && matches!(dim, 0 | 1 | 2 | 4 | 5)
                            && self.compute_heap
                            && matches!(self.ex.stage, Stage::Compute | Stage::Pixel);
                        // Sampling and gathers: 2D and 2D arrays always; the other dimensions
                        // and every gather variant when the heap is lowered directly.
                        let sampled = (ins.mnemonic.starts_with("image_sample")
                            && (matches!(dim, 1 | 5) || cube || (self.compute_heap && matches!(dim, 0 | 2 | 4))))
                            || (matches!(ins.mnemonic.as_str(), "image_gather4_lz" | "image_gather4_lz_o")
                                && (matches!(dim, 1 | 5) || cube))
                            || (ins.mnemonic.starts_with("image_gather4") && self.compute_heap && matches!(dim, 1 | 5));
                        if !load && !store && !atomic && !lod && !size && !sampled {
                            return Err(format!(
                                "unsupported direct heap texture operation {} dim {dim}",
                                ins.mnemonic
                            ));
                        }
                        tex_res.push((0, Res::HeapTexture(rs, dim)));
                    } else {
                        let tex_c = self.desc_candidates(sym.get(&rs)).ok_or_else(|| {
                            format!("mimg at {:#x}: s{rs} not an image descriptor ({:?})", ins.offset, sym.get(&rs))
                        })?;
                        for (ttable, off) in &tex_c {
                            let (kind, tslot) = self.table_binding(*ttable, *off, 32)?;
                            let is_uav = kind == Some(1);
                            if is_uav && ins.mnemonic.starts_with("image_atomic_") {
                                self.uav_uint.insert(tslot);
                            }
                            let map = if is_uav { &mut self.uav } else { &mut self.tex };
                            if let Some(prev) = map.insert(tslot, dim)
                                && prev != dim
                            {
                                return Err(format!("image slot {tslot} used with two dimensions"));
                            }
                            tex_res.push((
                                (u32::from(*ttable) << 24) | off,
                                if is_uav { Res::Uav(tslot, dim) } else { Res::Tex(tslot, dim) },
                            ));
                        }
                    }
                    let mut samp_res: Vec<(u32, Res)> = Vec::new();
                    if ins.mnemonic.starts_with("image_sample")
                        || ins.mnemonic.starts_with("image_gather")
                        || ins.mnemonic == "image_get_lod"
                    {
                        if let Some(candidates) = self.desc_candidates(sym.get(&ss)) {
                            for (table, offset) in candidates {
                                if Some(table) == self.sampler_heap_base {
                                    // Static index into the sampler descriptor heap.
                                    if offset % 16 != 0 {
                                        return Err("unaligned sampler heap offset".into());
                                    }
                                    self.uses_heap_sampler = true;
                                    self.heap_sampler_slots.insert(offset / 16);
                                    samp_res.push(((u32::from(table) << 24) | offset, Res::Samp(offset / 16)));
                                    continue;
                                }
                                let (_, slot) = self.table_binding(table, offset, 16)?;
                                self.table_samplers.insert(slot);
                                samp_res.push(((u32::from(table) << 24) | offset, Res::Samp(slot)));
                            }
                        } else if self.chosen_samplers.contains(&idx)
                            || matches!(sym.get(&ss), Some(Sym::HeapSamplerIndex(_))) && heap_words(sym, ss, 4)
                        {
                            self.uses_heap_sampler = true;
                            samp_res.push((0, Res::HeapSamplerDyn(ss)));
                        } else if let Some(Sym::HeapSampler(index)) = sym.get(&ss) {
                            self.uses_heap_sampler = true;
                            samp_res.push((0, Res::HeapSampler(*index)));
                        } else if let Some((slot, space)) = if let Some(&slot) = self.private_samplers.get(&ins.offset)
                        {
                            Some((slot, 32765))
                        } else if inline_samplers {
                            let word = |n| match sym.get(&(ss + n)) {
                                Some(Sym::InlineWord(w)) => Some(*w),
                                _ => None,
                            };
                            let words = (|| Some([word(0)?, word(1)?, word(2)?, word(3)?]))().or_else(|| {
                                (self.ex.stage == Stage::Compute)
                                    .then(|| {
                                        u8::try_from(ss).ok().and_then(|ss| {
                                            sampler_heap::guarded_words(insns, idx, ss, compute_group(self.ex))
                                        })
                                    })
                                    .flatten()
                            });
                            words
                                .and_then(|w| sampler_heap::inline_sampler(self.ex, w, ins.op & 8 != 0))
                                .or_else(|| self.static_sampler())
                        } else {
                            self.static_sampler()
                        } {
                            // One register number used again in another space (the app's s6 in
                            // space 1 and a recovered private s6 in space 32765) gets a name of its
                            // own, as table_binding does; declarations map it back (register_of).
                            let free = (0..16)
                                .map(|n| slot + n * SPACE_ALIAS)
                                .find(|name| self.binding_spaces.get(&(3, *name)).is_none_or(|&used| used == space));
                            let Some(name) = free.filter(|_| slot < SPACE_ALIAS) else {
                                return Err(format!("static sampler s{slot} overlaps another space"));
                            };
                            self.binding_spaces.insert((3, name), space);
                            self.table_samplers.insert(name);
                            samp_res.push((0, Res::Samp(name)));
                        } else {
                            let words: Vec<_> = (0..4)
                                .map(|n| match sym.get(&(ss + n)) {
                                    Some(Sym::InlineWord(w)) => format!("{w:#x}"),
                                    other => format!("{other:?}"),
                                })
                                .collect();
                            return Err(format!(
                                "mimg at {:#x}: s{ss} not a sampler descriptor ({:?}) words [{}]",
                                ins.offset,
                                sym.get(&ss),
                                words.join(", ")
                            ));
                        }
                        for &(_, sampler) in &samp_res {
                            let Res::Samp(sslot) = sampler else { continue };
                            // Depth-compare variants (opcode bit 3) need a comparison sampler.
                            if ins.op & 8 != 0 {
                                self.samp_cmp.insert(sslot);
                            } else {
                                self.samp.insert(sslot);
                            }
                        }
                    }
                    let mut v = vec![tex_res[0].1];
                    if let Some(s) = samp_res.first() {
                        v.push(s.1);
                    }
                    if tex_res.len() > 1 || samp_res.len() > 1 {
                        self.msel.insert(idx, MSel { tex_reg: rs, samp_reg: ss, tex: tex_res, samp: samp_res });
                    }
                    self.res.insert(idx, v);
                }
                Enc::Vop1 if ins.mnemonic == "v_nop" => {}

                Enc::Sop2
                | Enc::Sopk
                | Enc::Sop1
                | Enc::Sopc
                | Enc::Sopp
                | Enc::Vop2
                | Enc::Vop1
                | Enc::Vopc
                | Enc::Vop3
                | Enc::Vinterp
                | Enc::Ds
                | Enc::Flat
                | Enc::Exp
                | Enc::Unknown => {
                    for d in &ins.dst {
                        if let Opnd::Vgpr(v) = d {
                            sym.remove(&(2000 + u16::from(*v)));
                            if float64::pair_result(&ins.mnemonic) {
                                sym.remove(&(2001 + u16::from(*v)));
                            }
                        }
                        if let Some(n) = sg(d) {
                            sym.remove(&n);
                            written.insert(n);
                            if wide_bit_result(&ins.mnemonic) {
                                sym.remove(&(n + 1));
                                written.insert(n + 1);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// A descriptor word a proven waterfall copy carries to its read: one fetched at a
/// run-time heap index, or one loaded from a table at a known offset. The read is
/// a word of the same descriptor only if every copy reaching it held that word.
fn broadcast_word(s: Sym) -> bool {
    heap_origins::tracked(s) || matches!(s, Sym::Desc { .. })
}

/// The registers `d..d + n` an `n`-word load writes, each with its word index.
fn words(d: u16, n: u32) -> impl Iterator<Item = (u32, u16)> {
    (0..n).zip(d..)
}
