//! Creating an emitter.
use super::*;

impl<'a> Emitter<'a> {
    pub(in crate::hlsl) fn one_word_vector_mask(&self) -> bool {
        // In a declared wave32 pixel program, a VALU compare leaves VCC_HI
        // available as numeric storage. Reading it is not evidence of wave64.
        self.ex.stage == Stage::Pixel && crate::meta::pixel_wave32(&self.ex.fssm)
            || self.wave32_compare_masks
            || self.single_wave32
            || self.resolve_wave32
            || self.packed.as_ref().is_some_and(|p| p.abi == RootAbi::RegisterWave32)
    }

    pub(in crate::hlsl) fn new(ex: &'a ShaderExtract, insns: Vec<Insn>) -> Self {
        let has_mode = touches_fp_mode(&insns);
        // A wave64 VALU mask occupies an even-aligned SGPR pair. An odd
        // VOP3 comparison destination proves one-word masks throughout the
        // guest program, including comparisons that target even registers. So
        // does a program that only ever handles its masks as 32 bits.
        let wave32_compare_masks = operand_fields::one_word_masks(&insns)
            || insns.iter().any(|ins| {
                ins.enc == Enc::Vop3
                    && ins.mnemonic.starts_with("v_cmp_")
                    && matches!(ins.dst.as_slice(), [Opnd::Sgpr(n)] if n & 1 != 0)
            });
        let exec_hi_read = insns.iter().any(|ins| {
            ins.src.contains(&Opnd::ExecHi)
                || ins.dst.contains(&Opnd::ExecHi)
                || ((ins.mnemonic.contains("64") || ins.mnemonic.contains("mbcnt_hi"))
                    && (ins.src.contains(&Opnd::ExecLo) || ins.dst.contains(&Opnd::ExecLo)))
                || matches!(ins.mnemonic.as_str(), "s_subvector_loop_begin" | "s_subvector_loop_end")
        });
        let vcc_hi_read = insns.iter().any(|ins| {
            ins.src.contains(&Opnd::VccHi)
                || ins.dst.contains(&Opnd::VccHi)
                || ((ins.mnemonic.contains("64")
                    || ins.mnemonic.contains("mbcnt_hi")
                    || ins.mnemonic.contains("dwordx"))
                    && (ins.src.contains(&Opnd::VccLo) || ins.dst.contains(&Opnd::VccLo)))
        });
        let ps_attrs = params::inputs(ex, &insns);
        let uses_lds64 = insns.iter().any(|i| emitter::lds64::is_lds64_atomic(&i.mnemonic));
        let emit_isa_comments = insns.len() <= 1500 || std::env::var_os("TB_ISA_COMMENTS").is_some();
        // Mesh pipeline requests carry the native root, including private
        // parameters reserved for its pixel shader.
        let paging_visible = |visibility| match ex.stage {
            Stage::Mesh => matches!(visibility, 0 | 7),
            Stage::Amplification => matches!(visibility, 0 | 6),
            Stage::Pixel
            | Stage::Vertex
            | Stage::Geometry
            | Stage::Hull
            | Stage::Domain
            | Stage::Compute
            | Stage::Unknown(_) => true,
        };
        Emitter {
            lds_tile: lds_tile::LdsTile::recognize(ex, &insns),
            packed: None,
            loop_depth: 0,
            field_reads: BTreeMap::new(),
            accepted_swizzle_loops: BTreeSet::new(),
            descriptor_copies: BTreeSet::new(),
            descriptor_reads: BTreeSet::new(),
            pointer_loads: BTreeMap::new(),
            pointer_data: BTreeMap::new(),
            pointer_views: BTreeMap::new(),
            bvh_heap: false,
            has_bvh_test: insns.iter().any(|i| i.enc == Enc::Mimg && matches!(i.op, 230 | 231)),
            heap_scene_loads: BTreeSet::new(),
            lane_slot_facts: std::cell::OnceCell::new(),
            heap_index_reads: BTreeSet::new(),
            waterfall_lane_reads: BTreeSet::new(),
            nonuniform_heap_loads: BTreeSet::new(),
            nonuniform_heap_sgprs: BTreeSet::new(),
            in_accepted_swizzle_loop_stack: Vec::new(),
            ex,
            insns,
            res: HashMap::new(),
            cb_size: BTreeMap::new(),
            in_place_buffer: Default::default(),
            zero_buffer_offsets: Default::default(),
            ordinary_bit_sites: Default::default(),
            smem_constants: Default::default(),
            tex: BTreeMap::new(),
            samp: BTreeSet::new(),
            samp_cmp: BTreeSet::new(),
            uav: BTreeMap::new(),
            sbuf: BTreeMap::new(),
            reflected_strides: BTreeSet::new(),
            persistent_queue: false,
            uav_barriers: Default::default(),
            raw: BTreeSet::new(),
            raw_byte_index: BTreeSet::new(),
            tbuf: BTreeSet::new(),
            tbuf_uint: BTreeSet::new(),
            tbuf_ty: BTreeMap::new(),
            bound_store: None,
            img_ty: BTreeMap::new(),
            uses_heap_sampler: false,
            resource_heap_base: sampler_heap::resource_base(ex)
                .or_else(|| compute_heap_base(ex))
                .or_else(|| pixel_heap_base(ex, 5)),
            compute_heap: sampler_heap::resource_base(ex).is_none()
                && (compute_heap_base(ex).is_some() || pixel_heap_base(ex, 5).is_some()),
            sampler_heap_base: compute_heap_base(ex)
                .and_then(|_| compute_user_sgpr(ex, 6))
                .or_else(|| compute_sampler_heap_base(ex))
                .or_else(|| pixel_heap_base(ex, 6)),
            pixel_heap: pixel_heap_base(ex, 5).is_some() || pixel_heap_base(ex, 6).is_some(),
            table_samplers: BTreeSet::new(),
            heap_load_ty: HashMap::new(),
            pixel_float_texel_loads: BTreeSet::new(),
            heap_store_ty: HashMap::new(),
            heap_sampler_slots: BTreeSet::new(),
            heap_map: ex.root_sig.as_ref().is_some_and(|root| {
                root.params.iter().filter(|p| paging_visible(p.visibility)).any(|p| {
                    matches!(p.kind, crate::meta::RootParamKind::Descriptor { kind: 3, register: 0, space: 32766 })
                })
            }),
            heap_strides: assume_heap_strides()
                || ex.root_sig.as_ref().is_some_and(|root| {
                    root.params.iter().filter(|p| paging_visible(p.visibility)).any(|p| {
                        matches!(p.kind, crate::meta::RootParamKind::Descriptor { kind: 3, register: 1, space: 32766 })
                    })
                }),
            heap_strides_used: false,
            heap_writes: ex.root_sig.as_ref().is_some_and(|root| {
                root.params.iter().filter(|p| paging_visible(p.visibility)).any(|p| {
                    matches!(
                        p.kind,
                        crate::meta::RootParamKind::Descriptor {
                            kind: 4,
                            register: tuxbox_dxbc::heap_writes::REGISTER,
                            space: tuxbox_dxbc::heap_writes::SPACE
                        }
                    )
                })
            }),
            loop_report: (ex.stage == Stage::Compute
                && ex.root_sig.as_ref().is_some_and(|root| {
                    root.params.iter().any(|p| {
                        matches!(
                            p.kind,
                            crate::meta::RootParamKind::Descriptor {
                                kind: 4,
                                register: tuxbox_dxbc::loop_report::REGISTER,
                                space: tuxbox_dxbc::loop_report::SPACE
                            }
                        )
                    })
                }))
            .then(crate::loop_report::base),
            heap_slot_regs: BTreeSet::new(),
            heap_writes_used: false,
            heap_reads_used: false,
            private_samplers: ex
                .root_sig
                .as_ref()
                .filter(|r| {
                    matches!(ex.stage, Stage::Compute | Stage::Pixel)
                // Literal samplers in heap-indexing compute shaders are recovered the same
                // way; samplers read from the sampler heap stay unresolved and fail.
                && ex.required_features.is_some_and(|flags| flags & (1 << 26) == 0 || ex.stage == Stage::Compute)
                && r.static_samplers.iter().any(|s| s[11] == 32765)
                })
                .and_then(|r| {
                    // Strict first; programs mixing literal and table/heap samplers recover their
                    // literal sites only (the runtime's validated_private does the same).
                    let visibility = if ex.stage == Stage::Pixel { 5 } else { 0 };
                    let recovered = tuxbox_dxbc::inline_sampler::sites(&ex.isa, visibility)
                        .or_else(|| tuxbox_dxbc::inline_sampler::literal_sites(&ex.isa, visibility))?;
                    let private: Vec<[u32; 13]> =
                        r.static_samplers.iter().filter(|s| s[11] == 32765).copied().collect();
                    (recovered.descriptors == private).then_some(recovered.sites)
                })
                // A root-sig program whose literal sampler states the root does
                // not hold take the private registers the runtime appends
                // (space 32765); the states the root holds are matched as usual.
                .or_else(|| sampler_heap::missing_private_samplers(ex))
                // Root-less programs that declare several samplers: the literal words cannot
                // be matched to the title's registers here, so use the private slots that
                // inline_sampler::sites derives from the ISA alone (space 32765). The runtime
                // appends the same descriptors to the host root signature.
                .or_else(|| {
                    ((ex.root_sig.is_none()
                    && ex.resources.iter().filter(|r| r.res_type == 1).count() > 1)
                    // A root with no static samplers: the runtime recovers the private ones
                    // (compute_table.rs, inline_sampler::private) from the same sites.
                    || (matches!(ex.stage, Stage::Compute | Stage::Pixel)
                        && ex.root_sig.as_ref().is_some_and(|r| r.static_samplers.is_empty())
                        && ex.resources.iter().any(|r| r.res_type == 1)))
                    .then(|| {
                        let visibility = if ex.stage == Stage::Pixel { 5 } else { 0 };
                        if ex.root_sig.is_none() {
                            tuxbox_dxbc::inline_sampler::literal_sites(&ex.isa, visibility)
                        } else {
                            tuxbox_dxbc::inline_sampler::sites(&ex.isa, visibility)
                                .or_else(|| tuxbox_dxbc::inline_sampler::literal_sites(&ex.isa, visibility))
                        }
                    })
                    .flatten()
                    .map(|recovered| recovered.sites)
                })
                .unwrap_or_default(),
            binding_spaces: BTreeMap::new(),
            mesh_bindings: None,
            compute_derivatives: false,
            epilog_pack: HashMap::new(),
            epilog_exp: HashMap::new(),
            cur_idx: 0,
            sbuf_flat: BTreeSet::new(),
            is_cs: ex.stage == Stage::Compute,
            is_gs: ex.stage == Stage::Geometry,
            uses_lds: false,
            uses_lds64,
            uses_int64_atomics: false,
            uses_code: false,
            vreg_array: false,
            sreg_array: false,
            multi_sets: Vec::new(),
            uav_uint: BTreeSet::new(),
            wide_visibility_uavs: BTreeSet::new(),
            micropoly_vote: None,
            view_cull: None,
            required_wave_size: None,
            reduction_execz_guards: BTreeSet::new(),
            lockstep: None,
            wave_bounded_latches: BTreeSet::new(),
            portable_wave64: false,
            msel: HashMap::new(),
            bsel: HashMap::new(),
            root_sampler_loads: HashMap::new(),
            dsel_loads: HashMap::new(),
            size_reads: BTreeSet::new(),
            count_reads: BTreeMap::new(),
            dsel_runtime: HashMap::new(),
            dsel_moves: HashMap::new(),
            live: Vec::new(),
            unsupplied: Vec::new(),
            uses_quad: false,
            compute_swizzle: false,
            vote_defs: BTreeSet::new(),
            vote_uses: BTreeMap::new(),
            mask_ballots: None,
            exec_snapshots: Default::default(),
            reflected_lds_words: None,
            hoisted_swizzle: None,
            indexed_lane: false,
            indexed_lane_wave32: false,
            single_wave32: false,
            resolve_wave32: false,
            paired: false,
            workgroup_wave: false,
            wave32_compare_masks,
            exec_hi_read,
            vcc_hi_read,
            emit_isa_comments,
            light_grid: false,
            page_waves: false,
            wave_cull: false,
            own_lane_reads: BTreeSet::new(),
            chosen_samplers: BTreeSet::new(),
            loop_ranges: Vec::new(),
            fspx_wave: None,
            hair_multisample: false,
            hoist_wave_exchanges: false,
            hoisted_votes: BTreeSet::new(),
            group_votes: false,
            ray_queries: BTreeMap::new(),
            ray_query_captures: BTreeMap::new(),
            ray_query_scenes: BTreeMap::new(),
            ray_query_attrs: BTreeMap::new(),
            regs: if has_mode { BTreeSet::from(["tb_fp_mode".into()]) } else { BTreeSet::new() },
            body: String::new(),
            heap_locals: BTreeSet::new(),
            heap_bound: BTreeSet::new(),
            tmp: 0,
            // PS attribute slot k = the k-th input *register* that carries an interpolant and is
            // read. A register counts as read if any element packed into it is read — including
            // a system value sharing it (observed: PARTICLE_RANDOM unread + SV_IsFrontFace read
            // in the same register still occupies an attribute slot; d26fd88ff8712f9e).
            pulled_attrs: BTreeSet::new(),
            pixel_wave: false,
            pixel_host_wave: false,
            straight_pixel_quad: None,
            quad_coverage: false,
            dispatched: false,
            whole_wave_dispatch: false,
            pixel_sum: false,
            flat_attrs: BTreeSet::new(),
            ps_in_interp: InputInterp::default(),
            out_interp: InputInterp::default(),
            ps_attrs,
            out_params: params::outputs(ex, &ex.output_sig),
        }
    }
}
