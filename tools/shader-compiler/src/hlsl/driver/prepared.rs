//! State shared by stage analysis and the two output writers.
use super::*;

pub(super) struct PreparedStage<'a> {
    pub(super) em: Emitter<'a>,
    pub(super) profile: &'static str,
    pub(super) portable_compute_group: Option<[u32; 3]>,
    pub(super) probe: Option<radiance_probe::Probe>,
    pub(super) has_ray_walk: bool,
    pub(super) shared_mask: bool,
    pub(super) hair_cluster_export: bool,
    pub(super) hair_cluster: bool,
    pub(super) instance_cull: bool,
    pub(super) post_cull: bool,
    pub(super) hzb_cull: bool,
    pub(super) particle_sort: bool,
    pub(super) material_classify: bool,
}

impl PreparedStage<'_> {
    pub(super) fn lower(&self) -> Result<Vec<u8>, String> {
        // These programs append additional instructions or declarations during emission.
        if self.hair_cluster_export
            || self.hair_cluster
            || self.instance_cull
            || self.post_cull
            || self.hzb_cull
            || self.particle_sort
            || self.shared_mask
            || self.material_classify
            || self.em.group_votes
            || self.probe.is_some()
        {
            return Err("direct: recognized program with added code not ported".into());
        }
        direct::lower(&self.em)
    }

    pub(super) fn emit(
        self,
        output_order: &[String],
        stencil_target: Option<u32>,
        lane_read_failed: &mut bool,
    ) -> Result<Translated, String> {
        let direct = optional_direct(|| self.lower());
        let Self {
            mut em,
            profile,
            portable_compute_group,
            probe,
            has_ray_walk,
            shared_mask,
            hair_cluster_export,
            hair_cluster,
            instance_cull,
            post_cull,
            hzb_cull,
            particle_sort,
            material_classify,
        } = self;
        let ex = em.ex;
        let is_ps = ex.stage == Stage::Pixel;
        let (light_grid, page_waves, wave_cull, fspx_wave) = (em.light_grid, em.page_waves, em.wave_cull, em.fspx_wave);
        let (view_cull, required_wave_size) = (em.view_cull, em.required_wave_size);
        let probe_trace = probe.is_some() || has_ray_walk;
        em.emit_body(is_ps).inspect_err(|e| {
            if e.starts_with("indexed lane read ")
                || e.starts_with("wave32 lane read ")
                || e.starts_with("group lane read ")
            {
                *lane_read_failed = true;
            }
        })?;
        crate::hlsl::note_direct(&direct);
        // Each guarded VGPR write would otherwise be its own branch. The region
        // closes before anything other than pure register arithmetic, and pure
        // speculable writes inside the region become `select()`s so DXC and
        // dxil-spirv see a flat CFG without branch diamonds.
        em.body = exec_group::predicate(&exec_group::group(&em.body));
        if hair_cluster_export {
            em.body.insert_str(0, "    uint4 hair_record = 0;\n");
            em.body.push_str(hair_cluster_export::EPILOGUE);
        }
        if hair_cluster {
            em.body.insert_str(
                0,
                "    uint4 hair_record = 0;
",
            );
            em.body.push_str(hair_cluster::EPILOGUE);
        }
        if instance_cull {
            em.body.insert_str(0, "    bool cull_candidate = false; uint4 cull_record = 0;\n");
            em.body.push_str(instance_cull::EPILOGUE);
        }
        if post_cull {
            em.body.insert_str(0, "    bool cull_candidate = false; uint4 cull_record = 0;\n");
            em.body.push_str(instance_cull_post::APPEND);
        }
        if hzb_cull {
            em.body.insert_str(0, "    bool cull_candidate = false, hidden = false; uint4 cull_record = 0; uint hidden_id = 0; const uint hidden_view = 0u;\n");
            em.body.push_str(instance_cull_hzb::HIDDEN_APPEND);
            em.body.push_str(instance_cull::EPILOGUE);
        }
        if particle_sort {
            em.body.push_str(particle_sort::EPILOGUE);
        }
        let mut hlsl = em.finish(is_ps, output_order, stencil_target)?;
        if hzb_cull {
            hlsl.insert_str(0, &instance_cull::queue_declarations(3));
            hlsl.insert_str(0, instance_cull_hzb::HIDDEN_DECLARATIONS);
        }
        if light_grid {
            hlsl.insert_str(0, light_grid::DECLARATIONS);
        }
        if em.group_votes {
            hlsl.insert_str(0, group_loops::GROUP_ANY);
        }
        if em.portable_wave64 {
            hlsl.insert_str(0, &wave_sum::portable_declarations(compute_group(ex)));
        }
        if shared_mask {
            hlsl.insert_str(0, &page_waves::ballot_declarations(compute_group(ex).into_iter().product()));
        }
        if page_waves || wave_cull {
            if fspx_wave == Some(32) {
                hlsl.insert_str(0, fspx_wave::WAVE32);
            } else {
                let branchless = wave_cull && wave_cull::needs_branchless_ballots(ex);
                let lds = groupshared_bytes(&hlsl).map(|n| n + if post_cull { 12 } else { 0 });
                hlsl.insert_str(0, &page_waves::declarations(compute_group(ex), branchless, lds));
            }
        }
        if has_ray_walk || !em.ray_queries.is_empty() {
            let d = scarlett_rays::declarations(&hlsl);
            hlsl.insert_str(0, &d);
        }
        {
            let d = super::bvh_node::declarations(&hlsl);
            hlsl.insert_str(0, &d);
        }
        if let Some(probe) = probe {
            hlsl.insert_str(0, radiance_probe::DECLARATIONS);
            hlsl.insert_str(0, &loop_guard::define(ex.stage));
            use radiance_probe::Probe::{FarField, Reflection, ReflectionFar, ScreenGather, ScreenGatherFar};
            if matches!(probe, ReflectionFar | Reflection | ScreenGather | ScreenGatherFar) {
                hlsl.insert_str(0, "#define TB_SCREEN_GATHER 1\n");
            }
            if matches!(probe, ReflectionFar | FarField | ScreenGatherFar) {
                hlsl.insert_str(0, "#define TB_PROBE_FAR_FIELD 1\n");
            }
        }
        if particle_sort {
            hlsl.insert_str(0, particle_sort::DECLARATIONS);
        }
        if hair_cluster {
            hlsl.insert_str(0, hair_cluster::DECLARATIONS);
        }
        if hair_cluster_export {
            hlsl.insert_str(0, hair_cluster_export::DECLARATIONS);
        }
        if instance_cull {
            hlsl.insert_str(0, &instance_cull::queue_declarations(1));
        }
        if post_cull {
            hlsl.insert_str(0, "groupshared uint cull_mask[2], cull_base;\n");
        }
        if let Some(program) = view_cull {
            hlsl.insert_str(0, &program.declarations());
        }
        if material_classify {
            hlsl.insert_str(0, ps09_classify::DECLARATIONS);
        }
        hlsl.insert_str(0, &em.unsupplied_line());
        hlsl.insert_str(0, &sampler_heap::unresolved_inputs(ex, em.packed.is_some(), &em.live));
        hlsl.insert_str(0, &format!("// entry-live registers (read before written): {}\n", em.live.join(" ")));
        if em.is_cs && em.compute_derivatives {
            em.check_derivative_wave_layout()?;
        }
        // ps_5_0 forces UAV slots to start after the render-target outputs (FXC X4509);
        // SM5.1 has no such rule, and D3D12 accepts SM5.1 bytecode.
        // Every quad lowering emits `QuadReadAcross*`, which needs SM6. Keep `pixel_wave`
        // here: it is what admits a non-straight pixel prefix to that lowering. A host-wave
        // reduction needs the SM6 wave intrinsics too.
        let quad_lowering = em.pixel_heap || em.straight_pixel_quad.is_some() || em.pixel_wave || em.pixel_host_wave;
        let profile = if em.compute_derivatives || em.resolve_wave32 {
            "cs_6_6"
        } else if (em.compute_heap || em.uses_heap_sampler) && !is_ps {
            "cs_6_6"
        } else if em.uses_heap_sampler || em.resource_heap_base.is_some() || quad_lowering {
            "ps_6_6"
        } else if probe_trace || em.mask_ballots.is_some() || !em.ray_queries.is_empty() {
            "cs_6_5"
        } else if is_ps && !em.uav.is_empty() {
            "ps_5_1"
        } else {
            profile
        };
        Ok(Translated {
            hlsl,
            entry: "main",
            profile,
            needs_barycentrics: !em.pulled_attrs.is_empty(),
            packed_dot_product: fspx_wave.is_some(),
            typed_int64_atomics: !em.wide_visibility_uavs.is_empty()
                || em.uses_lds64
                || em.uses_int64_atomics
                || em.packed.as_ref().is_some_and(|p| !p.wide_images.is_empty()),
            required_wave_size: if em.portable_wave64 { None } else { required_wave_size },
            portable_compute_group: portable_compute_group
                .or((light_grid || em.portable_wave64).then(|| compute_group(ex))),
            ps_input_interp: std::mem::take(&mut em.ps_in_interp),
            direct,
        })
    }
}
