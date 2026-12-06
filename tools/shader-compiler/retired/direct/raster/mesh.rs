//! NGG allocation and exports become one mesh output allocation per workgroup.
//! A logical 64-lane guest wave takes its lane numbers from the group index.
use super::*;
use crate::ShaderExtract;
use crate::hlsl::{mesh_exports, mesh_launch};
use tuxbox_dxil::raster::Mesh;

pub(in crate::hlsl) fn lower_mesh(ex: &ShaderExtract, insns: Vec<Insn>) -> Result<Vec<u8>, String> {
    let info = ex.mesh_info.ok_or("direct: missing mesh launch information")?;
    if info.vertices != 128
        || info.primitives != 128
        || info.threads != [128, 1, 1]
        || info.topology != 2
        || info.payload != 0
        || info.shared_bytes != 0
        || !ex.input_sig.is_empty()
        || !ex.primitive_sig.is_empty()
        || ex.output_sig.iter().filter(|e| e.sysval == 1).count() != 1
        || ex.output_sig.iter().any(|e| !matches!(e.sysval, 0..=2) || !matches!(e.comp_type, 1..=3 | 6))
    {
        return Err("direct: unsupported mesh launch or output interface".into());
    }
    let exports = mesh_exports::recognize(&insns, info.vertices, crate::hlsl::mesh::clip_mask(ex)?)?;
    if !exports.primitive_exports.is_empty() {
        return Err("direct: unexpected mesh primitive attribute".into());
    }
    mesh_launch::validate(&insns[..exports.start], 7, exports.lane_index)?;
    let mut outputs = elements(&ex.output_sig, Stage::Mesh, false, &ex.flat_outputs)?;
    let (max_vertices, use_cull) = crate::hlsl::mesh::output_limits(ex, info.vertices)?;
    for e in &mut outputs {
        e.used = (1 << e.columns) - 1;
    }
    let cull = Element {
        name: "SV_CullPrimitive".into(),
        index: 0,
        system: 25,
        semantic: 30,
        component: 1,
        register: u8::MAX,
        first: 0,
        columns: 1,
        interpolation: 1,
        used: 1,
    };
    let mut raster = Raster {
        stage: StageKind::Mesh,
        geometry: None,
        mesh: Some(Mesh {
            vertices: u16::try_from(max_vertices).expect("mesh launch limit"),
            primitives: info.primitives,
            threads: info.threads,
            shared_bytes: 8,
            outputs: if use_cull { vec![cull] } else { vec![] },
        }),
        early_depth: false,
        inputs: vec![],
        outputs,
        dependencies: vec![],
    };
    let export_pc = insns[exports.start].pc();
    let mut em = Emitter::new(ex, insns);
    em.insns.truncate(exports.start);
    let heap = crate::hlsl::mesh_heap_base(ex);
    if !ex.resources.is_empty() || heap.is_some() {
        let layout = crate::hlsl::mesh_bindings::host_layout(ex)?;
        if let Some(base) = heap {
            if !(8..=104).contains(&base) || layout.takes_sgpr(base) {
                return Err("direct: invalid mesh resource heap argument".into());
            }
            if ex.root_sig.as_ref().is_some_and(|root| {
                root.params.iter().any(|p| {
                    matches!(p.kind, crate::meta::RootParamKind::Descriptor { kind: 3, register: 0 | 1, space: 32766 })
                        && !matches!(p.visibility, 0 | 7)
                })
            }) {
                return Err("direct: mesh heap table is hidden from the mesh stage".into());
            }
            em.resource_heap_base = Some(base);
            em.compute_heap = true;
        }
        if let Some(base) = crate::hlsl::mesh_sampler_heap_base(ex) {
            em.sampler_heap_base = Some(base);
        }
        em.mesh_bindings = Some(layout);
        em.resolve_resources().map_err(|reason| format!("direct: unresolved mesh resource ({reason})"))?;
        em.resolve_structured_strides();
        em.prepare_field_reads();
    }
    em.reflected_lds_words = Some(if em.insns.iter().any(|op| op.mnemonic == "ds_swizzle_b32") { 138 } else { 10 });
    let sites = BTreeSet::new();
    let mut l = Lowering::new(&em, false, false, false, &sites)?;
    let (void, word) = (l.dx.t.void, l.dx.t.i32);
    let ty = l.dx.m.ty(Type::Function(void, vec![]));
    let main = l.dx.m.function("main", ty, &[]);
    let one = l.dx.i32(1);
    let zero = l.dx.i32(0);
    l.body.set_initial(Reg::ExecLo, one);
    l.body.set_initial(Reg::Hw(0), l.dx.i32(0xc0));
    l.body.seal(0);
    let tid = l.dx.op("dx.op.flattenedThreadIdInGroup.i32", word, &[], &[Attr::NoUnwind, Attr::ReadNone]);
    let call = l.dx.call(tid, 96, &[]);
    let lane = l.body.push(0, call, Some(word));
    l.mesh_lane = Some(lane);
    let group = l.dx.op("dx.op.groupId.i32", word, &[word], &[Attr::NoUnwind, Attr::ReadNone]);
    let call = l.dx.call(group, 94, &[zero]);
    let group = l.body.push(0, call, Some(word));
    let six = l.dx.i32(6);
    let shift = l.dx.i32(24);
    let seven = l.dx.i32(7);
    let wave = l.bin(0, BinOp::LShr, lane, six);
    let packed_wave = l.bin(0, BinOp::Shl, wave, shift);
    let packed_group = l.bin(0, BinOp::Shl, group, seven);
    l.body.write(Reg::S(3), 0, packed_wave);
    l.body.write(Reg::V(5), 0, packed_group);
    let mut defined = BTreeMap::from([(Reg::S(3), Defined::Word), (Reg::V(5), Defined::WaveUniform)]);
    if let Some(base) = em.resource_heap_base {
        defined.insert(Reg::S(base), Defined::HeapTable);
        defined.insert(Reg::S(base + 1), Defined::MeshHeapUpper);
    }
    if let Some(mesh) = &em.mesh_bindings {
        for &root in mesh.raw.keys() {
            defined.insert(Reg::S(root), Defined::RawAddress(root, 0));
            defined.insert(Reg::S(root + 1), Defined::RawAddress(root, 1));
        }
        for &(table, _) in mesh.tables.keys() {
            defined.insert(Reg::S(table), Defined::Table(table));
        }
        for (&base, &(register, space, count)) in &mesh.constants {
            let handle = l.handle(dx::Resource { kind: dx::Kind::Constants(count * 4), register, space });
            let row = l.constant_row(0, handle, zero);
            for k in 0..count {
                let reg = Reg::S(base + u8::try_from(k).expect("at most four root words"));
                let value = l.row_word(0, row, k);
                l.body.write(reg, 0, value);
                defined.insert(reg, Defined::Word);
            }
        }
    }
    if let Some(base) = em.sampler_heap_base {
        defined.insert(Reg::S(base), Defined::Table(base));
        if let Some(high) = base.checked_add(1) {
            l.body.write(Reg::S(high), 0, zero);
            defined.insert(Reg::S(high), Defined::Word);
        }
    }
    resources::entry(&mut l, &mut defined)?;
    let mut state = branch::State {
        defined,
        quad: None,
        bary_overwritten: false,
        discard: None,
        packs: HashMap::new(),
        mesh_count: None,
        mesh_in_region: false,
    };
    let mut forward = branch::Forward::default();
    let mut block = 0;
    let waterfall_own = crate::hlsl::mesh_min_waterfall::waterfall_reads(&em.insns);
    let waterfall_skip = crate::hlsl::mesh_min_waterfall::waterfall_skip(&em.insns);
    let latches = mesh_loop::latches(&em.insns);
    let mut active_loop = None;
    let mut guarded_first_lane = None;
    let mut uniform_values = BTreeMap::new();
    let mut instructions = em.insns.iter().enumerate();
    while let Some((i, ins)) = instructions.next() {
        l.current = i;
        // A shadow belongs to one straight-line EXEC region. Joins, loops and
        // mask changes require a fresh proof for the lanes that now execute.
        if forward.next() == Some(i)
            || latches.contains_key(&i)
            || ins.mnemonic.starts_with("s_cbranch_")
            || ins.mnemonic == "s_branch"
            || ins.mnemonic.starts_with("v_cmpx_")
            || ins.dst.contains(&Opnd::ExecLo)
        {
            uniform_values.clear();
        }
        if forward.next() == Some(i) {
            block = forward.enter(&mut l, block, &mut state)?;
        }
        if waterfall_skip.contains(&i) {
            uniform_values.clear();
            continue;
        }
        if let Some((latch, header)) = active_loop
            && i == latch
        {
            if forward.next().is_some_and(|next| next < i) {
                return Err(format!("direct: mesh loop latch inside an open branch at {:#x}", ins.offset));
            }
            block = mesh_loop::latch(&mut l, block, header, ins, &state.defined)?;
            active_loop = None;
            continue;
        }
        if let Some(&latch) = latches.get(&i)
            && active_loop.is_none()
            && forward.next().is_none_or(|next| next > latch)
            && mesh_loop::allowed(&em.insns, i, latch, &latches)
        {
            block = mesh_loop::header(&mut l, block, &mut state.defined, &em.insns[i..=latch]);
            active_loop = Some((latch, block));
        }
        if ins.mnemonic == "s_cbranch_execz" {
            let target = if ins.pc() + 4 + 4 * ins.aux.imm == export_pc {
                em.insns.len()
            } else {
                branch::target(&em.insns, ins)?
            };
            if target <= i {
                return Err(format!("direct: backward mesh branch at {:#x}", ins.offset));
            }
            if l.full_mesh_wave(block) || state.mesh_in_region {
                continue;
            }
            let count = state.mesh_count.ok_or_else(|| {
                format!("direct: mesh empty-EXEC branch needs a vertex-count mask at {:#x}", ins.offset)
            })?;
            l.check_raster_operand(&Opnd::Sgpr(count), &state.defined)?;
            let count = l.body.read(Reg::S(count), block);
            let nonempty = mesh_mask::wave_nonempty(&mut l, block, lane, count);
            let (scope, inside) = branch::Scope::guard(&mut l, block, &state, target, nonempty);
            state.mesh_in_region = true;
            forward.add(scope);
            block = inside;
            continue;
        }
        if ins.mnemonic == "s_branch" || branch::conditional(ins) {
            let target = if ins.pc() + 4 + 4 * ins.aux.imm == export_pc {
                em.insns.len()
            } else {
                branch::target(&em.insns, ins)?
            };
            if target <= i {
                return Err(format!("direct: backward mesh branch at {:#x}", ins.offset));
            }
            if ins.mnemonic == "s_branch" {
                forward.add(branch::Scope::jump(&mut l, block, &state, target));
                forward.ended();
                let next = forward.next().expect("added mesh edge");
                if next > i + 1 {
                    instructions.nth(next - i - 2);
                }
            } else {
                let (scope, inside) = branch::Scope::begin(&mut l, block, &state, target)?;
                forward.add(scope);
                block = inside;
            }
            continue;
        }
        let uniform_value = mesh_uniform::value(&mut l, block, ins, &state.defined, &uniform_values)?;
        if let Some(Opnd::Vgpr(dst)) = ins.dst.first() {
            let width = u32::from(crate::hlsl::heap_offsets::result_words(ins).max(1));
            for r in u32::from(*dst)..u32::from(*dst) + width {
                if let Ok(r) = u8::try_from(r) {
                    uniform_values.remove(&r);
                }
            }
        }
        if branch::invalidates_condition(ins) {
            state.defined.remove(&Reg::Scc);
        }
        if ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_") && ins.mnemonic.ends_with("32") {
            let mut word = |op: &Opnd| {
                if let Opnd::Sgpr(n) = *op
                    && matches!(state.defined.get(&Reg::S(n)), Some(Defined::VertexExec(_)))
                {
                    // A constant EXEC bit describes the entire saved word.
                    let bit = l.body.read(Reg::S(n), block);
                    return match l.known(bit) {
                        Some(1) => Ok(l.dx.i32(u32::MAX)),
                        Some(0) => Ok(l.dx.i32(0)),
                        _ => Err(format!("direct: mesh comparison needs a uniform saved EXEC at {:#x}", ins.offset)),
                    };
                }
                l.check_raster_operand(op, &state.defined)?;
                l.read(block, op)
            };
            let a = word(&ins.src[0])?;
            let b = word(&ins.src[1])?;
            let yes = l.int_compare(block, &ins.mnemonic, a, b)?;
            let flag = l.zext(block, yes);
            l.body.write(Reg::Scc, block, flag);
            state.defined.insert(Reg::Scc, Defined::Word);
            continue;
        }
        if ins.enc == Enc::Sopk && ins.mnemonic.starts_with("s_cmpk_") && ins.mnemonic.ends_with("32") {
            l.check_raster_operand(&ins.dst[0], &state.defined)?;
            l.instruction(i, block)?;
            state.defined.insert(Reg::Scc, Defined::Word);
            continue;
        }
        if resources::lower(&mut l, block, ins, &mut state.defined, None)? {
            continue;
        }
        if l.raster_scratch(block, ins, &mut state.defined)? {
            continue;
        }
        if l.mesh_wave_mask(&mut block, ins, &mut state.defined)? {
            continue;
        }
        if ins.mnemonic == "ds_swizzle_b32" {
            l.check_raster_operand(&ins.src[0], &state.defined)?;
            block = l.mesh_swizzle(ins, block, lane)?;
            state.defined.insert(l.reg(&ins.dst[0])?, Defined::Word);
            continue;
        }
        if let Some(count) = mesh_mask::vertex_count_cmpx(ins, &exports.lane_index, &state.defined) {
            if !l.full_mesh_wave(block) {
                return Err(format!("direct: nested mesh vertex-count mask at {:#x}", ins.offset));
            }
            l.check_raster_operand(&Opnd::Sgpr(count), &state.defined)?;
            l.check_raster_operand(&exports.lane_index, &state.defined)?;
            l.instruction(i, block)?;
            // Nonempty vertex-count masks always contain lane zero. Exchange its
            // value while every wave is here, before the branch skips empty waves.
            if forward.next().is_none()
                && active_loop.is_none()
                && let [skip, read, ..] = &em.insns[i + 1..]
                && skip.mnemonic == "s_cbranch_execz"
                && skip.aux.imm > 0
                && read.mnemonic == "v_readfirstlane_b32"
                && let [Opnd::Vgpr(src)] = read.src.as_slice()
                && state.defined.get(&Reg::V(*src)) == Some(&Defined::Word)
            {
                let value = l.body.read(Reg::V(*src), block);
                let (next, broadcast) = l.mesh_read_lane(block, lane, value, zero)?;
                block = next;
                guarded_first_lane = Some((i + 2, broadcast));
            }
            state.mesh_count = Some(count);
            continue;
        }
        if ins.mnemonic.starts_with("v_cmpx_")
            && (state.mesh_count.is_some() || state.mesh_in_region || l.full_mesh_wave(block))
        {
            let word = ["_f32", "_u32", "_i32"].iter().any(|suffix| ins.mnemonic.ends_with(suffix))
                && !ins.mnemonic.contains("_class_");
            let vop3 = ins.enc == Enc::Vop3 && ins.aux.sdwa.is_none() && word;
            let sdwa = ins.aux.sdwa.is_some() && word;
            if !kill::supported_comparison(ins) && !vop3 && !sdwa {
                return Err(format!("direct: nested mesh {} at {:#x}", ins.mnemonic, ins.offset));
            }
            for src in ins.src.iter().take(2) {
                l.check_raster_operand(src, &state.defined)?;
            }
            l.instruction(i, block)?;
            state.mesh_in_region = true;
            continue;
        }
        if ins.mnemonic.starts_with("v_cmp_")
            && (ins.mnemonic.ends_with("32") || ins.mnemonic.ends_with("_f16") && !ins.mnemonic.contains("_class_"))
            && matches!(ins.enc, Enc::Vopc | Enc::Vop3)
        {
            let dest = ins.dst.first().copied();
            let pair = match dest {
                Some(Opnd::VccLo) => Some(None),
                Some(Opnd::Sgpr(n @ 0..=104)) if n.is_multiple_of(2) => Some(Some(n)),
                _ => None,
            };
            if let Some(pair) = pair {
                let [a, b, ..] = ins.src.as_slice() else {
                    return Err(format!("direct: mesh {} needs two sources at {:#x}", ins.mnemonic, ins.offset));
                };
                l.check_raster_operand(a, &state.defined)?;
                l.check_raster_operand(b, &state.defined)?;
                l.instruction(i, block)?;
                let uniform = [a, b].into_iter().all(|op| wave_select::uniform_source(op, &state.defined));
                state.defined.insert(l.reg(&ins.dst[0])?, Defined::VertexPredicate { word: 0, uniform });
                if let Some(n) = pair {
                    state.defined.insert(Reg::S(n + 1), Defined::VertexPredicate { word: 1, uniform });
                } else {
                    state.defined.remove(&Reg::VccHi);
                }
                continue;
            }
        }
        let mesh_count = state.mesh_count;
        let defined = &mut state.defined;
        let mesh_count_slot = &mut state.mesh_count;
        let mesh_in_region = &mut state.mesh_in_region;
        let reg = match (ins.mnemonic.as_str(), ins.dst.as_slice(), ins.src.as_slice()) {
            ("s_nop" | "v_nop" | "s_waitcnt" | "s_inst_prefetch", _, _) => continue,
            ("s_mov_b32", [Opnd::Null], _) => continue,
            ("s_mov_b64", [Opnd::ExecLo], [Opnd::ConstInt(-1)]) => continue,
            ("s_mov_b64", [Opnd::Sgpr(dst @ 0..=104)], [Opnd::ExecLo]) if dst.is_multiple_of(2) => {
                if mesh_count.is_none() && !l.full_mesh_wave(block) && !*mesh_in_region {
                    return Err(format!("direct: mesh EXEC save needs a known wave mask at {:#x}", ins.offset));
                }
                let bit = l.body.read(Reg::ExecLo, block);
                for k in 0..2u8 {
                    let r = *dst + k;
                    l.body.write(Reg::S(r), block, bit);
                    defined.insert(Reg::S(r), Defined::VertexExec(k));
                }
                continue;
            }
            ("s_mov_b64", [Opnd::VccLo], [Opnd::Sgpr(src @ 0..=104)]) if src.is_multiple_of(2) => {
                let Some(uniform) = super::wave_select::selected_pair(defined, *src) else {
                    return Err(format!("direct: raster instruction s_mov_b64 at {:#x}", ins.offset));
                };
                let bit = l.body.read(Reg::S(*src), block);
                l.body.write(Reg::VccLo, block, bit);
                defined.insert(Reg::VccLo, Defined::VertexPredicate { word: 0, uniform });
                defined.remove(&Reg::VccHi);
                continue;
            }
            ("s_mov_b64", [Opnd::Sgpr(dst @ 0..=104)], [Opnd::Sgpr(src @ 0..=104)])
                if dst.is_multiple_of(2) && src.is_multiple_of(2) =>
            {
                let tags = match (defined.get(&Reg::S(*src)).copied(), defined.get(&Reg::S(src + 1)).copied()) {
                    (Some(Defined::VertexExec(0)), Some(Defined::VertexExec(1))) => {
                        Some([Defined::VertexExec(0), Defined::VertexExec(1)])
                    }
                    (
                        Some(Defined::VertexPredicate { word: 0, uniform }),
                        Some(Defined::VertexPredicate { word: 1, uniform: high }),
                    ) if uniform == high => Some([
                        Defined::VertexPredicate { word: 0, uniform },
                        Defined::VertexPredicate { word: 1, uniform },
                    ]),
                    (Some(Defined::Word), Some(Defined::Word)) => Some([Defined::Word, Defined::Word]),
                    _ => None,
                };
                let Some(tags) = tags else {
                    return Err(format!("direct: raster instruction s_mov_b64 at {:#x}", ins.offset));
                };
                for k in 0..2u8 {
                    let value = l.body.read(Reg::S(*src + k), block);
                    l.body.write(Reg::S(*dst + k), block, value);
                    defined.insert(Reg::S(*dst + k), tags[usize::from(k)]);
                }
                continue;
            }
            ("s_mov_b64", [Opnd::ExecLo], [Opnd::Sgpr(src @ 0..=104)]) if src.is_multiple_of(2) => {
                if ![*src, src + 1].into_iter().enumerate().all(|(k, r)| {
                    defined.get(&Reg::S(r)) == Some(&Defined::VertexExec(u8::try_from(k).expect("two mask words")))
                }) {
                    return Err("direct: mesh EXEC restore needs a saved wave mask".into());
                }
                let bit = l.body.read(Reg::S(*src), block);
                l.body.write(Reg::ExecLo, block, bit);
                if l.known(bit) == Some(1) {
                    *mesh_count_slot = None;
                    *mesh_in_region = false;
                }
                continue;
            }
            (
                op @ ("s_and_saveexec_b64" | "s_or_saveexec_b64" | "s_xor_saveexec_b64" | "s_andn2_saveexec_b64"),
                [Opnd::Sgpr(dst @ 0..=104)],
                [src],
            ) if dst.is_multiple_of(2) => {
                let mask = if *src == Opnd::VccLo
                    && matches!(defined.get(&Reg::VccLo), Some(Defined::VertexPredicate { word: 0, .. }))
                {
                    l.body.read(Reg::VccLo, block)
                } else if let Opnd::Sgpr(n) = *src
                    && wave_select::selected_pair(defined, n).is_some()
                {
                    l.body.read(Reg::S(n), block)
                } else if *src == Opnd::ConstInt(-1) {
                    one
                } else {
                    return Err(format!("direct: mesh SAVEEXEC needs a wave mask at {:#x}", ins.offset));
                };
                let exec = l.body.read(Reg::ExecLo, block);
                for k in 0..2u8 {
                    let r = *dst + k;
                    l.body.write(Reg::S(r), block, exec);
                    defined.insert(Reg::S(r), Defined::VertexExec(k));
                }
                let bit = if op.starts_with("s_or_") {
                    l.bin(block, BinOp::Or, exec, mask)
                } else if op.starts_with("s_xor_") {
                    l.bin(block, BinOp::Xor, exec, mask)
                } else if op.contains("andn2") {
                    let not_mask = l.bin(block, BinOp::Xor, mask, one);
                    l.bin(block, BinOp::And, exec, not_mask)
                } else {
                    l.bin(block, BinOp::And, exec, mask)
                };
                l.body.write(Reg::ExecLo, block, bit);
                if l.known(bit) == Some(1) {
                    *mesh_count_slot = None;
                    *mesh_in_region = false;
                }
                continue;
            }
            ("s_and_b64", [Opnd::ExecLo], [Opnd::Sgpr(a @ 0..=104), Opnd::Sgpr(b @ 0..=104)])
                if a.is_multiple_of(2) && b.is_multiple_of(2) =>
            {
                if super::wave_select::selected_pair(defined, *a).is_none()
                    || super::wave_select::selected_pair(defined, *b).is_none()
                {
                    return Err(format!("direct: mesh EXEC and needs two wave masks at {:#x}", ins.offset));
                }
                let left = l.body.read(Reg::S(*a), block);
                let right = l.body.read(Reg::S(*b), block);
                let bit = l.bin(block, BinOp::And, left, right);
                l.body.write(Reg::ExecLo, block, bit);
                continue;
            }
            ("s_andn2_b64", [Opnd::ExecLo], [Opnd::Sgpr(src @ 0..=104), Opnd::ExecLo]) if src.is_multiple_of(2) => {
                if ![*src, src + 1].into_iter().enumerate().all(|(k, r)| {
                    defined.get(&Reg::S(r)) == Some(&Defined::VertexExec(u8::try_from(k).expect("two mask words")))
                }) {
                    return Err(format!("direct: mesh EXEC complement needs a saved wave mask at {:#x}", ins.offset));
                }
                let saved = l.body.read(Reg::S(*src), block);
                let exec = l.body.read(Reg::ExecLo, block);
                let not_exec = l.bin(block, BinOp::Xor, exec, one);
                let bit = l.bin(block, BinOp::And, saved, not_exec);
                l.body.write(Reg::ExecLo, block, bit);
                continue;
            }
            ("s_andn2_wrexec_b64", [Opnd::Sgpr(dst @ 0..=104)], [Opnd::Sgpr(src @ 0..=104)])
                if dst.is_multiple_of(2) && src.is_multiple_of(2) =>
            {
                if ![*src, src + 1].into_iter().enumerate().all(|(k, r)| {
                    defined.get(&Reg::S(r)) == Some(&Defined::VertexExec(u8::try_from(k).expect("two mask words")))
                }) {
                    return Err(format!("direct: mesh WREXEC needs a saved wave mask at {:#x}", ins.offset));
                }
                let saved = l.body.read(Reg::S(*src), block);
                let exec = l.body.read(Reg::ExecLo, block);
                let not_exec = l.bin(block, BinOp::Xor, exec, one);
                let bit = l.bin(block, BinOp::And, saved, not_exec);
                for k in 0..2u8 {
                    let r = *dst + k;
                    l.body.write(Reg::S(r), block, bit);
                    defined.insert(Reg::S(r), Defined::VertexExec(k));
                }
                l.body.write(Reg::ExecLo, block, bit);
                continue;
            }
            ("v_readfirstlane_b32", [Opnd::Sgpr(dst)], [Opnd::Vgpr(src)])
                if matches!(defined.get(&Reg::V(*src)), Some(Defined::WaveUniform | Defined::Word)) =>
            {
                let mut value = l.body.read(Reg::V(*src), block);
                if let Some(&uniform) = uniform_values.get(src) {
                    value = uniform;
                } else if let Some((_, broadcast)) = guarded_first_lane.take_if(|(at, _)| *at == i) {
                    value = broadcast;
                } else if defined.get(&Reg::V(*src)) != Some(&Defined::WaveUniform) && !waterfall_own.contains(&i) {
                    if forward.next().is_some() || active_loop.is_some() || !l.full_mesh_wave(block) {
                        return Err(format!(
                            "direct: varying mesh v_readfirstlane_b32 needs a converged full wave at {:#x}",
                            ins.offset
                        ));
                    }
                    let (next, broadcast) = l.mesh_read_lane(block, lane, value, zero)?;
                    block = next;
                    value = broadcast;
                }
                l.body.write(Reg::S(*dst), block, value);
                Reg::S(*dst)
            }
            ("v_readfirstlane_b32", _, _) => {
                return Err(format!(
                    "direct: mesh v_readfirstlane_b32 needs a wave-uniform source at {:#x}",
                    ins.offset
                ));
            }
            ("v_writelane_b32", [Opnd::Vgpr(dst)], [src, index, ..]) if ins.aux.sdwa.is_none() => {
                l.check_raster_operand(index, defined)?;
                let value = l.read(block, src)?;
                let want = l.read(block, index)?;
                let mask = l.dx.i32(63);
                let me = l.bin(block, BinOp::And, lane, mask);
                let here = l.compare(block, Predicate::Eq, me, want);
                let old = l.body.read(Reg::V(*dst), block);
                let new = l.select(block, here, value, old);
                l.body.write(Reg::V(*dst), block, new);
                Reg::V(*dst)
            }
            // The destination field of a lane read numbers a scalar register.
            ("v_readlane_b32", [Opnd::Vgpr(dst @ 0..=105)], [Opnd::Vgpr(src), index, ..]) if ins.aux.sdwa.is_none() => {
                l.check_raster_operand(&Opnd::Vgpr(*src), defined)?;
                l.check_raster_operand(index, defined)?;
                let value = l.body.read(Reg::V(*src), block);
                let picked = if defined.get(&Reg::V(*src)) == Some(&Defined::WaveUniform) {
                    value
                } else {
                    if forward.next().is_some() || active_loop.is_some() || !wave_select::uniform_source(index, defined)
                    {
                        return Err(format!(
                            "direct: varying mesh v_readlane_b32 needs a converged group and uniform index at {:#x}",
                            ins.offset
                        ));
                    }
                    let want = l.read(block, index)?;
                    let (next, broadcast) = l.mesh_read_lane(block, lane, value, want)?;
                    block = next;
                    broadcast
                };
                l.body.write(Reg::S(*dst), block, picked);
                Reg::S(*dst)
            }
            (op @ ("s_bcnt1_i32_b32" | "s_bcnt1_i32_b64"), [Opnd::Sgpr(dst)], [src]) => {
                let mask_src = match *src {
                    Opnd::VccLo => match defined.get(&Reg::VccLo) {
                        Some(&Defined::VertexPredicate { word: 0, .. }) => Some((Reg::VccLo, 0u8)),
                        _ => None,
                    },
                    Opnd::Sgpr(n) => match defined.get(&Reg::S(n)) {
                        Some(&Defined::VertexPredicate { word, .. }) => Some((Reg::S(n), word)),
                        Some(&Defined::VertexExec(word)) => Some((Reg::S(n), word)),
                        _ => None,
                    },
                    Opnd::Vgpr(_)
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
                };
                if let Some((reg, word)) = mask_src {
                    if op.ends_with("_b64")
                        && let Opnd::Sgpr(n) = *src
                        && super::wave_select::selected_pair(defined, n).is_none()
                    {
                        return Err(format!("direct: mesh popcount needs a wave mask pair at {:#x}", ins.offset));
                    }
                    let mut bit = l.body.read(reg, block);
                    if op.ends_with("_b32") {
                        let mask = l.dx.i32(63);
                        let thirty_two = l.dx.i32(32);
                        let zero = l.dx.i32(0);
                        let in_wave = l.bin(block, BinOp::And, lane, mask);
                        let low = l.compare(block, Predicate::Ult, in_wave, thirty_two);
                        let high = l.compare(block, Predicate::Uge, in_wave, thirty_two);
                        let keep = if word == 0 { low } else { high };
                        bit = l.select(block, keep, bit, zero);
                    }
                    let (next, count) = l.mesh_wave_count(block, lane, bit)?;
                    block = next;
                    l.body.write(Reg::S(*dst), block, count);
                    let zero = l.dx.i32(0);
                    let scc = l.compare(block, Predicate::Ne, count, zero);
                    let scc = l.zext(block, scc);
                    l.body.write(Reg::Scc, block, scc);
                    defined.insert(Reg::Scc, Defined::Word);
                    Reg::S(*dst)
                } else {
                    l.check_raster_operand(src, defined)?;
                    if op.ends_with("_b64")
                        && let Opnd::Sgpr(n) = *src
                    {
                        l.check_raster_operand(&Opnd::Sgpr(n + 1), defined)?;
                    }
                    l.instruction(i, block)?;
                    defined.insert(Reg::Scc, Defined::Word);
                    Reg::S(*dst)
                }
            }
            (
                op @ ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32"),
                [dst @ Opnd::Vgpr(_)],
                [Opnd::ConstInt(-1), base, ..],
            ) if ins.aux.sdwa.is_none() && ins.aux.imm == 0 && ins.aux.imm2 == 0 && ins.aux.mask == 0 => {
                l.check_raster_operand(base, defined)?;
                let mask = l.dx.i32(63);
                let half = l.dx.i32(32);
                let index = l.bin(block, BinOp::And, lane, mask);
                let below = l.compare(block, Predicate::Ult, index, half);
                let low = l.select(block, below, index, half);
                let count = if op == "v_mbcnt_hi_u32_b32" { l.bin(block, BinOp::Sub, index, low) } else { low };
                let base = l.read(block, base)?;
                let result = l.bin(block, BinOp::Add, base, count);
                let reg = l.reg(dst)?;
                l.body.write(reg, block, result);
                reg
            }
            // Two scalar words of the guest's unsigned division and clamp
            // idioms. The SCC they set stays undefined for later branches.
            ("s_not_b32" | "s_min_u32", [dst @ Opnd::Sgpr(_)], sources) => {
                for src in sources {
                    l.check_raster_operand(src, defined)?;
                }
                l.instruction(i, block)?;
                l.reg(dst)?
            }
            ("s_cselect_b32", _, _) if !defined.contains_key(&Reg::Scc) => {
                return Err("direct: unsupported mesh scalar select".into());
            }
            _ => l.raster_alu(block, ins, defined)?,
        };
        if let (Some(value), [Opnd::Vgpr(dst)]) = (uniform_value, ins.dst.as_slice()) {
            uniform_values.insert(*dst, value);
        }
        let uniform = l.mesh_uniform_write(block, ins, defined);
        defined.insert(reg, if uniform { Defined::WaveUniform } else { Defined::Word });
        if branch::invalidates_condition(ins)
            && !matches!(ins.mnemonic.as_str(), "s_not_b32" | "s_min_u32" | "s_min_i32")
        {
            defined.insert(Reg::Scc, Defined::Word);
        }
    }
    // Converge all paths before the workgroup-wide output allocation and barrier.
    if forward.next() == Some(em.insns.len()) {
        l.current = em.insns.len();
        block = forward.enter(&mut l, block, &mut state)?;
        l.current -= 1;
    }
    let defined = state.defined;
    for op in [&exports.vertices, &exports.primitives, &exports.connectivity] {
        l.check_raster_operand(op, &defined)?;
    }
    let vertices = l.read(block, &exports.vertices)?;
    let primitives = l.read(block, &exports.primitives)?;
    let connection = l.read(block, &exports.connectivity)?;
    let params = crate::hlsl::params::outputs(ex, &ex.output_sig);
    let mut attributes = Vec::new();
    for e in &raster.outputs {
        let param = (e.semantic == 0)
            .then(|| {
                params
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.channel(u32::from(e.register), usize::from(e.first)).is_some())
            })
            .flatten();
        let target = match e.semantic {
            3 => 12,
            6 => 13,
            _ => 32 + i64::try_from(param.ok_or("direct: missing mesh parameter")?.0).expect("mesh output register"),
        };
        let exp = exports.vertex_exports.iter().find(|op| op.aux.imm == target).ok_or("direct: missing mesh output")?;
        if exp.aux.imm2 & 1 != 0 {
            return Err("direct: unsupported packed mesh export".into());
        }
        let mut values = Vec::new();
        for col in e.first..e.first + e.columns {
            let (channel, half) = match param {
                Some((_, layout)) => layout
                    .channel(u32::from(e.register), usize::from(col))
                    .ok_or("direct: missing mesh parameter channel")?,
                None => (usize::from(col), None),
            };
            if exp.aux.mask & (1 << channel) == 0 {
                return Err("direct: missing mesh output component".into());
            }
            let op = &exp.src[channel];
            if *op == exports.guarded_connectivity {
                return Err("direct: mesh output reads guarded connectivity".into());
            }
            l.check_raster_operand(op, &defined)?;
            let mut value = l.read(block, op)?;
            if let Some(high) = half {
                if high {
                    let shift = l.dx.i32(16);
                    value = l.bin(block, BinOp::LShr, value, shift);
                }
                value = l.half_to_float_bits(block, value);
            }
            if e.semantic == 3 {
                l.body.precise(value);
            }
            values.push(value);
        }
        attributes.push(values);
    }
    let mesh = raster.mesh.as_ref().expect("mesh launch");
    let block = write_mesh(
        &mut l,
        block,
        lane,
        mesh,
        &raster.outputs,
        LaneOutputs { vertices, primitives, connection, attributes },
    )?;
    l.body.push(block, Instruction::Return(None), None);
    if l.lds.is_some() {
        // PSV always reserves 8 bytes; the first-lane broadcast adds four words.
        if let Some(mesh) = raster.mesh.as_mut() {
            mesh.shared_bytes = 8 + 4 * l.em.reflected_lds_words.unwrap_or(0);
        }
    }
    ir::define(&mut l.dx, main, l.body);
    Ok(l.dx.finish_raster(main, raster))
}

struct LaneOutputs {
    vertices: Value,
    primitives: Value,
    connection: Value,
    attributes: Vec<Vec<Value>>,
}

fn write_mesh(
    l: &mut Lowering,
    block: usize,
    lane: Value,
    mesh: &Mesh,
    outputs: &[Element],
    values: LaneOutputs,
) -> Result<usize, String> {
    let LaneOutputs { vertices, primitives, connection, attributes } = values;
    let (void, word, byte, float) = (l.dx.t.void, l.dx.t.i32, l.dx.t.i8, l.dx.t.f32);
    let zero = l.dx.i32(0);
    let counts = ["tb_vertices", "tb_primitives"].map(|name| Value::Global(l.dx.m.global_var(name, word, 3)));
    let first = l.compare(block, Predicate::Eq, lane, zero);
    let block = l.when(block, first, |l, b| {
        for (pointer, value) in counts.into_iter().zip([vertices, primitives]) {
            l.body.push(b, Instruction::Store(pointer, value, 3), None);
        }
        Ok(b)
    })?;
    l.barrier(block);
    let [group_vertices, group_primitives] =
        counts.map(|at| l.body.push(block, Instruction::Load(word, at, 3), Some(word)));
    let valid = [(group_vertices, mesh.vertices), (group_primitives, mesh.primitives)].map(|(n, limit)| {
        let max = l.dx.i32(u32::from(limit));
        let nonzero = l.compare(block, Predicate::Ne, n, zero);
        let fits = l.compare(block, Predicate::Ule, n, max);
        l.both(block, nonzero, fits)
    });
    let valid = l.both(block, valid[0], valid[1]);
    let group_vertices = l.select(block, valid, group_vertices, zero);
    let group_primitives = l.select(block, valid, group_primitives, zero);
    let allocate = l.dx.op("dx.op.setMeshOutputCounts", void, &[word, word], &[Attr::NoUnwind]);
    let call = l.dx.call(allocate, 168, &[group_vertices, group_primitives]);
    l.body.push(block, call, None);
    let emit = l.compare(block, Predicate::Ult, lane, group_primitives);
    let block = l.when(block, emit, |l, b| {
        let mask = l.dx.i32(1023);
        let mut cull = l.compare(b, Predicate::Slt, connection, zero);
        let indices = [0, 10, 20].map(|shift| {
            let shift = l.dx.i32(shift);
            let bits = l.bin(b, BinOp::LShr, connection, shift);
            let index = l.bin(b, BinOp::And, bits, mask);
            for limit in [vertices, group_vertices] {
                let invalid = l.compare(b, Predicate::Uge, index, limit);
                cull = l.either(b, cull, invalid);
            }
            index
        });
        let [first, second, third] = indices.map(|i| l.select(b, cull, zero, i));
        let emit = l.dx.op("dx.op.emitIndices", void, &[word, word, word, word], &[Attr::NoUnwind]);
        let call = l.dx.call(emit, 169, &[lane, first, second, third]);
        l.body.push(b, call, None);
        if !mesh.outputs.is_empty() {
            let at = l.dx.int(byte, 0);
            let flag = l.zext(b, cull);
            let store =
                l.dx.op("dx.op.storePrimitiveOutput.i32", void, &[word, word, byte, word, word], &[Attr::NoUnwind]);
            let call = l.dx.call(store, 172, &[zero, zero, at, flag, lane]);
            l.body.push(b, call, None);
        }
        Ok(b)
    })?;
    let emit = l.compare(block, Predicate::Ult, lane, group_vertices);
    l.when(block, emit, |l, b| {
        for (row, (e, values)) in (0..).zip(outputs.iter().zip(attributes)) {
            let (name, ty) = if e.component == 3 {
                ("dx.op.storeVertexOutput.f32", float)
            } else {
                ("dx.op.storeVertexOutput.i32", word)
            };
            let store = l.dx.op(name, void, &[word, word, byte, ty, word], &[Attr::NoUnwind]);
            let row = l.dx.i32(row);
            for (col, bits) in (0..).zip(values) {
                let at = l.dx.int(byte, col);
                let value = if e.component == 3 { l.as_float(b, bits) } else { bits };
                let call = l.dx.call(store, 171, &[row, zero, at, value, lane]);
                l.body.push(b, call, None);
            }
        }
        Ok(b)
    })
}
