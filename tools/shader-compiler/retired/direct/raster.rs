//! Straight-line raster stages. Input registers come from the stage ABI;
//! exports and input dependencies populate the host program's signatures.
mod alu;
mod branch;
mod geometry;
mod half_interp;
mod kill;
mod mask_equal;
mod mask_flow;
mod mesh;
mod mode_flow;
mod outputs;
pub(in crate::hlsl) use mesh::lower_mesh;
mod mesh_loop;
mod mesh_mask;
mod mesh_uniform;
mod mesh_views;
mod quad;
mod resource_region;
mod resources;
mod uniform;
mod vertex;
mod vertex_region;
mod wave_select;
use uniform::sources as uniform_alu_sources;

use super::*;
use crate::hlsl::{params::Param, sig_lookup};
use crate::meta::SigElement;
use crate::rdna2::Insn;
use std::collections::HashMap;
use tuxbox_dxil::{
    container::Kind as StageKind,
    raster::{Element, Raster, scalar_count},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Defined {
    Geometry(geometry::Origin),
    Export(vertex::MergedValue),
    Word,
    LowHalf,
    HeapTable,
    MeshHeapUpper,
    HeapDescriptor(u8),
    HeapBufferWord(u8),
    HeapSamplerWord(u8, u8),
    DynamicSamplerWord(u8, u8),
    RootSamplerWord(crate::hlsl::sampler_heap::DirectSampler, u8),
    PrimitiveMask,
    Table(u8),
    RawAddress(u8, u8),
    WaveUniform,
    VertexPredicate { word: u8, uniform: bool },
    VertexExec(u8),
    Descriptor(u8),
    BufferCount,
}

/// No later instruction in this suffix can observe another invocation's VGPR,
/// change EXEC or leave the path before its terminal exports.
fn lane_local_tail(code: &[Insn]) -> usize {
    let local = |ins: &Insn| {
        matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "s_endpgm")
            || matches!(ins.enc, Enc::Exp | Enc::Vinterp)
            || matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
                && matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
                && ins.aux.sdwa.is_none()
                && ins.src.iter().all(|op| {
                    matches!(
                        op,
                        Opnd::Sgpr(_) | Opnd::Vgpr(_) | Opnd::Literal(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_)
                    )
                })
                && (super::float::ported(&ins.mnemonic)
                    || matches!(ins.mnemonic.as_str(), "v_mov_b32" | "v_cvt_pkrtz_f16_f32"))
    };
    code.iter().rposition(|ins| !local(ins)).map_or(0, |last| {
        // The final sample still consumes its original coordinates. Only its
        // destination writes can ignore helpers when every later use is local.
        if code[last].enc == Enc::Mimg && code[last].mnemonic.starts_with("image_sample") { last } else { last + 1 }
    })
}

/// One final VM export supplies the same valid-pixel mask for every output.
/// No later mask write or branch may give different targets different coverage.
fn terminal_exports(code: &[Insn], start: usize) -> bool {
    let Some(length) = code[start..].iter().position(|op| op.mnemonic == "s_endpgm") else { return false };
    let tail = &code[start..start + length + 1];
    lane_local_tail(tail) == 0
        && tail.iter().rev().find(|op| op.enc == Enc::Exp).is_some_and(|op| op.raw[0] & 0x1800 == 0x1800)
}

fn elements(sig: &[SigElement], stage: Stage, input: bool, flat: &[u32]) -> Result<Vec<Element>, String> {
    let mut out = Vec::new();
    let mut occupied = [0u8; 32];
    let mut modes = [None; 32];
    for e in sig {
        if stage == Stage::Pixel && !input && e.register == u32::MAX && e.index == 0 && e.mask == 1 {
            let semantic = match (e.sysval, e.comp_type) {
                (65, 3) => 17,
                (68, 3) => 18,
                (67, 3) => 19,
                (69, 1) => 20,
                _ => return Err(format!("direct: unsupported unallocated pixel output {}", e.name)),
            };
            if out.iter().any(|prior: &Element| prior.semantic == semantic || (prior.is_depth() && semantic != 20)) {
                return Err("direct: duplicate pixel depth or stencil output".into());
            }
            out.push(Element {
                name: e.name.clone(),
                index: 0,
                system: e.sysval,
                semantic,
                component: u8::try_from(e.comp_type).expect("checked scalar type"),
                register: u8::MAX,
                first: 0,
                columns: 1,
                interpolation: 0,
                used: 0,
            });
            continue;
        }
        let register =
            u8::try_from(e.register).ok().filter(|r| *r < 32).ok_or("direct: raster register outside 0..32")?;
        let first = u8::try_from(e.mask.trailing_zeros()).expect("u8 width");
        let columns = u8::try_from(e.mask.count_ones()).expect("u8 width");
        if e.mask == 0
            || e.mask > 15
            || (e.mask >> first) != (1 << columns) - 1
            || occupied[usize::from(register)] & e.mask != 0
        {
            return Err("direct: invalid or overlapping raster components".into());
        }
        occupied[usize::from(register)] |= e.mask;
        // A flat half uses one full guest parameter channel. Both stages
        // transport its bits in a float varying and the consumer selects the half.
        let half = e.comp_type == 6
            && e.sysval == 0
            && (!flat.contains(&e.register)
                || matches!((stage, input), (Stage::Vertex | Stage::Mesh, false) | (Stage::Pixel, true)));
        if !matches!(e.comp_type, 1..=3) && !half {
            return Err("direct: unsupported raster component type".into());
        }
        let component = if half { 3 } else { u8::try_from(e.comp_type).expect("32-bit component") };
        let (semantic, mode) = match (stage, input, e.sysval) {
            (Stage::Vertex, true, 0) if matches!(e.comp_type, 1..=3) => (0, 0),
            (Stage::Vertex, true, 6 | 8) if e.mask == 1 && e.comp_type == 1 && e.index == 0 => {
                (if e.sysval == 6 { 1 } else { 2 }, 0)
            }
            (Stage::Geometry, _, 1) | (Stage::Vertex | Stage::Mesh, false, 1) | (Stage::Pixel, true, 1)
                if e.mask == 15 && e.comp_type == 3 && e.index == 0 =>
            {
                (3, 4)
            }
            (Stage::Geometry, _, 0) | (Stage::Vertex | Stage::Mesh, false, 0) | (Stage::Pixel, true, 0) => {
                (0, if component != 3 || flat.contains(&e.register) { 1 } else { 2 })
            }
            (Stage::Mesh, false, 2) if e.comp_type == 3 && e.index == 0 => (6, 2),
            (Stage::Pixel, true, 2 | 3) if e.comp_type == 3 && e.index < 2 => (if e.sysval == 2 { 6 } else { 7 }, 2),
            (Stage::Pixel, true, 9) if e.comp_type == 1 && columns == 1 && e.index == 0 => (13, 1),
            (Stage::Pixel, false, 64) if e.index == e.register && e.index < 8 && first == 0 => (16, 0),
            _ => return Err(format!("direct: unsupported raster semantic {}", e.name)),
        };
        let row_mode = &mut modes[usize::from(register)];
        if row_mode.replace(mode).is_some_and(|other| other != mode) {
            return Err("direct: incompatible interpolation modes in one raster register".into());
        }
        out.push(Element {
            name: e.name.clone(),
            index: e.index,
            system: e.sysval,
            semantic,
            component,
            register,
            first,
            columns,
            interpolation: mode,
            used: 0,
        });
    }
    Ok(out)
}

/// Merged stages exchange four words per signature register, including system values.
fn record_field(elements: &[Element], word: u32) -> Option<(usize, u8)> {
    let channel = (word % 4) as u8;
    elements.iter().enumerate().find_map(|(row, e)| {
        (word / 4 == u32::from(e.register) && (e.first..e.first + e.columns).contains(&channel))
            .then(|| (row, channel - e.first))
    })
}

pub(in crate::hlsl) fn lower_raster(em: &Emitter) -> Result<Vec<u8>, String> {
    let ex = em.ex;
    if !ex.has_output_sig {
        return Err("direct: missing raster output signature".into());
    }
    let mut inputs = elements(&ex.input_sig, ex.stage, true, &ex.flat_inputs)?;
    if ex.stage == Stage::Geometry {
        return geometry::lower(em, inputs, elements(&ex.output_sig, ex.stage, false, &ex.flat_outputs)?);
    }
    let bary_row = half_interp::prepare(em, &mut inputs)?;
    let outputs = elements(&ex.output_sig, ex.stage, false, &ex.flat_outputs)?;
    if outputs.iter().any(|e| matches!(e.semantic, 18 | 19)) {
        for (input, guest) in inputs.iter_mut().zip(&ex.input_sig).filter(|(input, _)| input.semantic == 3) {
            if guest.interpolation != Some(5) {
                return Err("direct: conservative depth needs a verified centroid position".into());
            }
            input.interpolation = 5;
        }
    }
    let input_count = scalar_count(&inputs);
    let mut raster = Raster {
        stage: if ex.stage == Stage::Vertex { StageKind::Vertex } else { StageKind::Pixel },
        geometry: None,
        mesh: None,
        early_depth: ex.stage == Stage::Pixel && crate::meta::pixel_depth_before_shader(&ex.fssm),
        inputs,
        outputs,
        dependencies: vec![0; input_count],
    };
    let sites = BTreeSet::new();
    let mut l = Lowering::new(em, false, false, false, &sites)?;
    let void = l.dx.t.void;
    let ty = l.dx.m.ty(Type::Function(void, vec![]));
    let main = l.dx.m.function("main", ty, &[]);
    if ex.stage == Stage::Pixel && raster.outputs.is_empty() && crate::constant_pixel::discards_all_samples(&ex.isa) {
        let discard = l.dx.op("dx.op.discard", void, &[l.dx.t.i1], &[Attr::NoUnwind]);
        let yes = l.dx.int(l.dx.t.i1, 1);
        let call = l.dx.call(discard, 82, &[yes]);
        l.body.push(0, call, None);
        l.body.push(0, Instruction::Return(None), None);
        ir::define(&mut l.dx, main, l.body);
        return Ok(l.dx.finish_raster(main, raster));
    }
    let one = l.dx.i32(1);
    l.body.set_initial(Reg::ExecLo, one);
    let mode = l.dx.i32(0xc0);
    l.body.set_initial(Reg::Hw(0), mode);
    l.body.seal(0);
    let mut loads = HashMap::new();
    let mut bary_loads = HashMap::new();
    let weights = bary_row
        .map(|row| [1, 2].map(|col| l.raster_input(0, row, col, &raster.inputs[usize::from(row)], &mut bary_loads)));
    let mut bary_use = 0;
    let mut initialized = BTreeMap::new();
    let merged = ex.stage == Stage::Vertex && crate::hlsl::merged_raster(ex);
    let mut returned = false;
    for (row, e) in (0u8..).zip(&raster.inputs) {
        let slots = match e.semantic {
            1 => [Some(if merged { 5 } else { 0 }), None, None, None],
            2 => [Some(if merged { 8 } else { 3 }), None, None, None],
            3 => crate::meta::enabled_position_vgprs(&ex.fssm).unwrap_or([None; 4]),
            13 if ex.ps09_pixel_inputs.is_none() => {
                [crate::meta::pixel_system_vgpr(&ex.fssm, crate::meta::PixelSystemInput::FrontFace), None, None, None]
            }
            _ => [None; 4],
        };
        for (col, slot) in (0u8..).zip(slots) {
            if let Some(slot) = slot {
                let reg = Reg::V(u8::try_from(slot).map_err(|_| "direct: pixel input register overflow")?);
                let v = l.raster_input(0, row, col, e, &mut loads);
                let v = if e.semantic == 13 {
                    let zero = l.dx.i32(0);
                    let front = l.compare(0, Predicate::Ne, v, zero);
                    let mask = l.dx.i32(u32::MAX);
                    l.select(0, front, mask, zero)
                } else {
                    v
                };
                initialized.insert(reg, Defined::Word);
                l.body.set_initial(reg, v);
            }
        }
    }
    resources::entry(&mut l, &mut initialized)?;
    if merged {
        vertex::entry(&mut initialized)?;
    }
    let quad = quad::QuadExec::new(&mut l, &initialized);
    let mut state = branch::State {
        defined: initialized,
        quad,
        bary_overwritten: false,
        discard: None,
        packs: HashMap::new(),
        mesh_count: None,
        mesh_in_region: false,
    };
    let latches = if state.quad.is_some() { quad::loops::latches(&em.insns) } else { BTreeMap::new() };
    let mut driver_guard = None;
    let mut active_loops: Vec<quad::loops::Frame> = Vec::new();
    let mut predicated: Vec<resource_region::Frame> = Vec::new();
    let mut nested_kill: Option<quad::GuardedKill> = None;
    let mut vertex_guard: Option<branch::Scope> = None;
    let mut forward = branch::Forward::default();
    let first = if em.insns.iter().any(|op| branch::conditional(op) || op.mnemonic == "s_branch")
        || em.insns.iter().any(|op| resources::buffer_atomic(op) || resources::image_update(op))
        || ex.stage == Stage::Vertex && em.insns.iter().any(|op| op.mnemonic == "buffer_store_dword")
        || em.insns.iter().any(|op| op.mnemonic == "s_cbranch_execz")
            && em
                .insns
                .iter()
                .any(|op| matches!(op.enc, Enc::Mimg | Enc::Mubuf) || op.enc == Enc::Smem && (8..=12).contains(&op.op))
    {
        let first = l.body.add_block();
        l.body.add_edge(0, first);
        l.body.seal(first);
        first
    } else {
        0
    };
    let mut block = first;
    let mut input_use = 0;
    let mut partials = BTreeMap::new();
    let export_tail = if ex.stage == Stage::Pixel { lane_local_tail(&em.insns) } else { em.insns.len() };
    let mut instructions = em.insns.iter().enumerate();
    while let Some((i, ins)) = instructions.next() {
        l.current = i;
        if let Some(q) = &mut state.quad {
            q.forget_partial_definitions(&state.defined);
        }
        if nested_kill.as_ref().is_some_and(|region| region.inner == i) {
            let region = nested_kill.take().expect("guarded kill");
            let target = region.target;
            let (next, killed) = region.finish(&mut l, block, &mut state)?;
            input_use |= l.body.input_mask(killed, &loads);
            bary_use |= l.body.input_mask(killed, &bary_loads);
            block = next;
            instructions.nth(target - i - 2);
            continue;
        }
        if !predicated.is_empty()
            && let Some(start) = forward.join_start(i)
        {
            if !partials.is_empty() {
                return Err("direct: pending interpolation crosses a uniform join".into());
            }
            block = resource_region::before_uniform_join(&mut l, block, &mut state, &mut predicated, start)?;
            block = forward.enter(&mut l, block, &mut state)?;
        }
        if let Some((next, condition)) = resource_region::advance(&mut l, block, &mut state, &mut predicated)? {
            if let Some(condition) = condition {
                if !partials.is_empty() {
                    return Err("direct: pending interpolation crosses a guarded resource access".into());
                }
                input_use |= l.body.input_mask(condition, &loads);
                bary_use |= l.body.input_mask(condition, &bary_loads);
            }
            block = next;
            continue;
        }
        if vertex_guard.as_ref().is_some_and(|guard| guard.target == i) {
            block = vertex_guard.take().expect("vertex store guard").close_resource_arm(&mut l, block, &mut state)?;
            let one = l.dx.i32(1);
            l.body.write(Reg::ExecLo, block, one);
            continue;
        }
        if let Some(next) = forward.next() {
            if next < i || next == i && !partials.is_empty() {
                return Err("direct: branch target inside a raster instruction sequence".into());
            }
            if next == i {
                block = forward.enter(&mut l, block, &mut state)?;
            }
        }
        if let Some(frame) = active_loops.pop_if(|frame| frame.latch == i) {
            let (exit, repeat) = frame.finish(&mut l, block, &mut state)?;
            block = exit;
            input_use |= l.body.input_mask(repeat, &loads);
            bary_use |= l.body.input_mask(repeat, &bary_loads);
            continue;
        }
        if let Some(&latch) = latches.get(&i)
            && active_loops.last().is_none_or(|frame| latch < frame.latch)
            && partials.is_empty()
            && predicated.last().is_none_or(|frame| frame.region.target > latch)
            && nested_kill.is_none()
            && forward.next().is_none_or(|next| next > latch)
            && let Some(frame) = quad::loops::begin(
                &mut l,
                block,
                latch,
                &mut state,
                driver_guard.filter(|(at, _)| *at == block).map(|(_, bit)| bit),
                active_loops.last().map_or(&[], |frame| frame.stable_samples.as_slice()),
            )
        {
            block = frame.header;
            active_loops.push(frame);
        }
        // The rest of this path can only compute lane-local values and export.
        // Helpers cannot contribute to a covered lane or become covered again.
        l.unmasked_pixel_output =
            i >= export_tail && forward.next().is_none() && state.quad.as_ref().is_some_and(quad::QuadExec::can_export);
        if (kill::supported_comparison(ins) || ins.mnemonic.starts_with("s_and_saveexec_"))
            && let Some(q) = &mut state.quad
        {
            q.remember_full_exec(&state.defined);
            if l.body.quad_masks.contains_key(&q.coverage()) {
                q.remember_definitions(&state.defined);
            }
        }
        if branch::invalidates_condition(ins) {
            state.defined.remove(&Reg::Scc);
            if let Some(q) = &mut state.quad {
                q.clear_condition();
            }
        }
        // A pure VGPR write with no active lanes changes neither the register
        // nor a pending interpolation pair. Scalar instructions still run.
        if matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
            && state.quad.as_ref().is_some_and(|q| q.coverage() == l.dx.i32(0))
            && uniform_alu_sources(ins).is_some()
        {
            continue;
        }
        if !partials.is_empty()
            && ins.enc != Enc::Vinterp
            && !matches!(ins.mnemonic.as_str(), "v_nop" | "v_interp_p1ll_f16" | "v_interp_p2_f16")
        {
            // A pending P2 needs its partial, the original J weight, and the same active lanes.
            // Independent scalar and vector instructions can be scheduled between P1 and P2.
            let width = crate::hlsl::heap_offsets::result_words(ins).max(1);
            let overlaps = ins.dst.iter().any(|dst| {
                let Opnd::Vgpr(v) = dst else { return false };
                (u16::from(*v)..u16::from(*v) + width)
                    .any(|r| r == 1 || u8::try_from(r).is_ok_and(|r| partials.contains_key(&r)))
            });
            if overlaps
                || ins.dst.contains(&Opnd::ExecLo)
                || ins.mnemonic.starts_with("v_cmpx_")
                || ins.mnemonic.starts_with("v_interp")
                || ins.enc == Enc::Exp
            {
                return Err("direct: outstanding interpolation partial crosses a conflicting write or export".into());
            }
        }
        if merged {
            if let Some(dst) = crate::hlsl::merged_wave_mask(&em.insns[i..], Stage::Vertex)
                && state.defined.get(&Reg::S(3)) == Some(&Defined::Export(vertex::MergedValue::WaveInfo))
                && em.insns[..i].iter().all(|op| matches!(op.mnemonic.as_str(), "v_nop" | "s_nop" | "s_inst_prefetch"))
            {
                state.defined.remove(&Reg::S(dst));
                state.defined.remove(&Reg::Scc);
                instructions.nth(2);
                continue;
            }
            if ins.mnemonic == "s_setpc_b64" {
                vertex::finish(&l, ins, &state.defined)?;
                returned = true;
                break;
            }
            if vertex::merged_instruction(&mut l, block, ins, &raster.outputs, &mut state.defined)? {
                continue;
            }
        }
        if ins.mnemonic == "s_swappc_b64" {
            vertex::fetch(&mut l, block, &raster.inputs, &mut loads, &mut state.defined)?;
            continue;
        }
        if ins.mnemonic == "s_mov_b32" && ins.dst == [Opnd::Null] {
            continue;
        }
        if ins.mnemonic == "s_endpgm" {
            if !partials.is_empty() {
                return Err("direct: incomplete raster interpolation at return".into());
            }
            let Some(target) = forward.next() else { break };
            let (used, bary) = l.raster_return(block, &mut raster, &state, &loads, &bary_loads)?;
            input_use |= used;
            bary_use |= bary;
            forward.ended();
            if target > i + 1 {
                instructions.nth(target - i - 2);
            }
            continue;
        }
        if ins.mnemonic == "s_setreg_imm32_b32" && l.raster_scratch(block, ins, &mut state.defined)? {
            continue;
        }
        if ins.mnemonic == "s_setreg_imm32_b32" && ins.raw[0] & 0xffff == 0x0881 {
            l.instruction(i, block)?;
            continue;
        }
        if ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_") {
            for src in &ins.src {
                l.check_raster_operand(src, &state.defined)?;
                if ins.mnemonic.ends_with("64") {
                    if !matches!(src, Opnd::ConstInt(_) | Opnd::Sgpr(0..=104))
                        || matches!(src, Opnd::Sgpr(n) if n % 2 != 0)
                    {
                        return Err("direct: wide scalar comparison needs a numeric pair or inline integer".into());
                    }
                    l.check_raster_operand(&crate::hlsl::hi(src), &state.defined)?;
                }
            }
            l.sopc(ins, block)?;
            state.defined.insert(Reg::Scc, Defined::Word);
            continue;
        }
        if ins.enc == Enc::Sopk && ins.mnemonic.starts_with("s_cmpk_") && ins.mnemonic.ends_with("32") {
            l.check_raster_operand(&ins.dst[0], &state.defined)?;
            l.instruction(i, block)?;
            state.defined.insert(Reg::Scc, Defined::Word);
            continue;
        }
        if matches!(ins.mnemonic.as_str(), "s_cselect_b32" | "s_cselect_b64") && !state.defined.contains_key(&Reg::Scc)
        {
            return Err("direct: scalar select needs a defined uniform SCC".into());
        }
        if let Some(frame) = active_loops.last().filter(|frame| frame.changing_exec)
            && (kill::supported_comparison(ins) || ins.mnemonic.starts_with("s_and_saveexec_"))
        {
            let q = state.quad.as_mut().expect("pixel loop");
            // The two arms partition this trip's entry mask. Keep the
            // incoming vector versions for lanes taking the complement.
            let mut limit = frame.latch - 1;
            if let Some(next) = forward.next() {
                limit = limit.min(next.saturating_sub(1));
            }
            if let Some(parent) = predicated.last() {
                let end = parent.region.skip.map_or(parent.region.target, |skip| skip.end);
                limit = limit.min(end.saturating_sub(1));
            }
            if let Some(region) =
                q.predicated(&mut l, block, &mut state.defined, quad::RegionMode::LoopArms, Some(limit))?
            {
                resource_region::push(&mut predicated, region, forward.next(), false)?;
                continue;
            }
            if q.loop_selection(&mut l, block, ins, &mut state.defined)? {
                continue;
            }
        }
        if ex.stage == Stage::Vertex
            && !merged
            && vertex_guard.is_none()
            && vertex::uniform_instruction(&mut l, block, ins, &mut state.defined)?
        {
            continue;
        }
        if ins.mnemonic == "s_branch" {
            if !partials.is_empty() {
                return Err("direct: pending interpolation crosses a jump".into());
            }
            let target = branch::target(&em.insns, ins)?;
            if target <= i {
                return Err(format!("direct: backward raster jump at {:#x}", ins.offset));
            }
            forward.add(branch::Scope::jump(&mut l, block, &state, target));
            forward.ended();
            let next = forward.next().expect("added forward edge");
            if next > i + 1 {
                instructions.nth(next - i - 2);
            }
            continue;
        }
        if ins.mnemonic == "s_cbranch_execz" && ins.aux.imm > 0 && state.quad.as_ref().is_some_and(|q| !q.nonempty()) {
            let target = branch::target(&em.insns, ins)?;
            if active_loops.last().is_none_or(|frame| target <= frame.latch)
                && state.quad.as_ref().expect("pixel mask").bounded_region(&mut l, block, i + 1, target)
            {
                let active = state.quad.as_ref().expect("pixel loop guard").quad_active(&mut l, block);
                input_use |= l.body.input_mask(active, &loads);
                bary_use |= l.body.input_mask(active, &bary_loads);
                let (scope, inside) = branch::Scope::guard_quads(&mut l, block, &state, target, active);
                forward.add(scope);
                block = inside;
                continue;
            }
        }
        // The all-dead edge terminated before we reached this instruction.
        if ins.mnemonic == "s_cbranch_execz" && state.quad.as_ref().is_some_and(quad::QuadExec::nonempty) {
            branch::target(&em.insns, ins)?;
            continue;
        }
        if branch::conditional(ins) {
            if !partials.is_empty() {
                return Err("direct: pending interpolation crosses a scalar branch".into());
            }
            let target = branch::target(&em.insns, ins)?;
            let loop_head = active_loops
                .last()
                .filter(|frame| {
                    quad::loops::retirement_join(&em.insns, frame.latch, target, crate::meta::pixel_wave32(&ex.fssm))
                })
                .map(|frame| frame.start);
            if let Some((active, driver)) =
                state.quad.as_ref().and_then(|q| q.driver_guard(&mut l, block, target, loop_head))
            {
                input_use |= l.body.input_mask(active, &loads);
                bary_use |= l.body.input_mask(active, &bary_loads);
                let (scope, inside) = branch::Scope::guard_driver(&mut l, block, &state, target, active, loop_head);
                driver_guard = Some((inside, driver));
                forward.add(scope);
                block = inside;
                continue;
            }
            if let Some(end) = state
                .quad
                .as_mut()
                .and_then(|q| q.equivalent_vcc_arm(&mut l, block, &mut state.defined, forward.next()))
            {
                state.bary_overwritten |=
                    em.insns[i + 1..end].iter().any(|op| matches!(op.dst.as_slice(), [Opnd::Vgpr(0 | 1)]));
                instructions.nth(end - i - 2);
                continue;
            }
            let target = branch::target(&em.insns, ins)?;
            let guarded = state.quad.as_ref().is_some_and(|q| {
                predicated.iter().any(|frame| frame.guarded_exec == Some(q.coverage()))
                    || forward.guards_exec(q.coverage())
                    || active_loops.last().is_some_and(|frame| frame.guards_exec(i))
            });
            let (mut scope, inside) = branch::Scope::begin_guarded(&mut l, block, &state, target, guarded)?;
            forward.recover_words(&l, &mut state, &mut scope, inside);
            forward.add(scope);
            block = inside;
            continue;
        }
        if ex.stage == Stage::Vertex
            && !merged
            && ins.mnemonic.starts_with("v_cmpx_")
            && let Some(end) = vertex::store_guard(&l, &state.defined)
        {
            if forward.next().is_some_and(|other| other <= end) {
                return Err("direct: vertex store arm crosses a branch target".into());
            }
            let mask = kill::compare(&mut l, block, ins, &state.defined)?;
            let zero = l.dx.i32(0);
            let active = l.compare(block, Predicate::Ne, mask, zero);
            input_use |= l.body.input_mask(active, &loads);
            state.defined.remove(&Reg::VccLo);
            state.defined.remove(&Reg::VccHi);
            let (guard, inside) = branch::Scope::guard(&mut l, block, &state, end, active);
            vertex_guard = Some(guard);
            block = inside;
            let one = l.dx.i32(1);
            l.body.write(Reg::ExecLo, block, one);
            instructions.next();
            continue;
        }
        if ex.stage == Stage::Vertex
            && !merged
            && vertex_guard.is_none()
            && let Some((end, join, condition)) =
                vertex::vector_arms(&mut l, block, &mut state.defined, forward.next())?
        {
            input_use |= l.body.input_mask(condition, &loads);
            block = join;
            instructions.nth(end - i - 1);
            continue;
        }
        if ex.stage == Stage::Vertex
            && !merged
            && vertex_guard.is_none()
            && let Some((end, join, conditions)) =
                vertex_region::lower(&mut l, block, &mut state.defined, forward.next())?
        {
            for condition in conditions {
                input_use |= l.body.input_mask(condition, &loads);
            }
            state.bary_overwritten |=
                em.insns[i..end].iter().any(|op| matches!(op.dst.as_slice(), [Opnd::Vgpr(0 | 1)]));
            block = join;
            instructions.nth(end - i - 1);
            continue;
        }
        let save_exec = matches!(ins.mnemonic.as_str(), "s_and_saveexec_b32" | "s_and_saveexec_b64");
        if save_exec || ins.mnemonic.starts_with("v_cmpx_") {
            let q = state
                .quad
                .as_mut()
                .ok_or_else(|| format!("direct: unsupported {:?} EXEC region at {:#x}", ex.stage, ins.offset))?;
            let region = q.predicated(&mut l, block, &mut state.defined, quad::RegionMode::Fixed, forward.next())?;
            // A uniform edge can enter the parent before its restore. In that
            // case the nested selection must join with the incoming EXEC at
            // that edge, so track its mask through the normal CFG instead.
            let shared = region.is_none()
                && predicated.last().is_some_and(|frame| {
                    frame.region.alternate.is_none() && forward.next().is_none_or(|next| frame.region.target <= next)
                });
            let region = if shared {
                q.narrow_chain(
                    &mut l,
                    block,
                    &mut state.defined,
                    predicated.last().expect("parent region").region.target,
                )?
            } else {
                region
            };
            if let Some(region) = region {
                resource_region::push(&mut predicated, region, forward.next(), shared)?;
                continue;
            }
            if partials.is_empty()
                && predicated.is_empty()
                && let Some((end, selected)) =
                    match q.selection_chain(&mut l, block, &mut state.defined, &mut state.packs, forward.next())? {
                        Some(result) => Some(result),
                        None => q.lane_region(&mut l, block, &mut state.defined, &mut state.packs, forward.next())?,
                    }
            {
                input_use |= l.body.input_mask(selected, &loads);
                bary_use |= l.body.input_mask(selected, &bary_loads);
                state.bary_overwritten |=
                    em.insns[i..end].iter().any(|op| matches!(op.dst.as_slice(), [Opnd::Vgpr(0 | 1)]));
                instructions.nth(end - i - 1);
                continue;
            }
            if partials.is_empty()
                && predicated.is_empty()
                && nested_kill.is_none()
                && let Some((region, inside, active)) =
                    quad::GuardedKill::begin(&mut l, block, &mut state, forward.next())?
            {
                nested_kill = Some(region);
                block = inside;
                input_use |= l.body.input_mask(active, &loads);
                bary_use |= l.body.input_mask(active, &bary_loads);
                instructions.next();
                continue;
            }
            let q = state.quad.as_mut().expect("pixel EXEC");
            if save_exec
                && partials.is_empty()
                && predicated.is_empty()
                && nested_kill.is_none()
                && let Some((end, next, killed)) =
                    match q.subset_kill(&mut l, block, &mut state.defined, forward.next())? {
                        Some(found) => Some(found),
                        None => q.uniform_subset_kill(&mut l, block, &mut state.defined, forward.next())?,
                    }
            {
                state.bary_overwritten |=
                    em.insns[i..=end].iter().any(|op| matches!(op.dst.as_slice(), [Opnd::Vgpr(0 | 1)]));
                block = next;
                state.discard = Some(state.discard.map_or(killed, |prior| l.either(block, prior, killed)));
                state.defined.remove(&Reg::Scc);
                input_use |= l.body.input_mask(killed, &loads);
                bary_use |= l.body.input_mask(killed, &bary_loads);
                instructions.nth(end - i - 1);
                continue;
            }
            if partials.is_empty()
                && let Some(region) =
                    q.predicated(&mut l, block, &mut state.defined, quad::RegionMode::General, forward.next())?
            {
                resource_region::push(&mut predicated, region, forward.next(), false)?;
                continue;
            }
            if partials.is_empty() && q.bounded_selection(&mut l, block, &mut state.defined)? {
                continue;
            }
            if let Some(next) = forward.next().filter(|&next| next <= i + 2) {
                return Err(format!(
                    "direct: pixel kill at {:#x} crosses the scalar branch target at {:#x}",
                    ins.offset, em.insns[next].offset
                ));
            }
            if partials.is_empty()
                && predicated.is_empty()
                && nested_kill.is_none()
                && active_loops.is_empty()
                && kill::empty_guard_live(&l, i).is_some()
            {
                // Subtracting an empty selection is an identity. Other branches
                // can enter the subtraction with their own selected lanes.
                q.loop_selection(&mut l, block, ins, &mut state.defined)?;
                instructions.nth(1);
                continue;
            }
            let killed = if state.discard.is_none()
                && forward.next().is_none_or(|next| next > i + 3)
                && let Some(killed) = kill::lower(&mut l, block, q, &mut state.defined)?
            {
                instructions.nth(2);
                killed
            } else {
                let (killed, wave_test) = kill::guarded(&mut l, block, q, &mut state.defined)?;
                state.discard =
                    Some(if let Some(prior) = state.discard { l.either(block, prior, killed) } else { killed });
                block = branch::surviving_wave(&mut l, block, wave_test);
                instructions.nth(1);
                killed
            };
            state.defined.remove(&Reg::Scc);
            input_use |= l.body.input_mask(killed, &loads);
            bary_use |= l.body.input_mask(killed, &bary_loads);
            continue;
        }
        if let Some(q) = &mut state.quad
            && let Some((killed, alive)) = kill::mask_guarded(&mut l, block, q, &mut state.defined)?
        {
            state.discard = Some(state.discard.map_or(killed, |prior| l.either(block, prior, killed)));
            input_use |= l.body.input_mask(killed, &loads);
            bary_use |= l.body.input_mask(killed, &bary_loads);
            block = branch::surviving_wave(&mut l, block, alive);
            instructions.next();
            continue;
        }
        if let Some(frame) = active_loops.last().filter(|frame| frame.lane_read == Some(i)) {
            state.quad.as_mut().expect("pixel waterfall").waterfall_lane_read(
                &mut l,
                block,
                ins,
                frame.grouped_waterfall(),
                &mut state.defined,
            )?;
            continue;
        }
        if let Some(quad) = &mut state.quad
            && (quad.first_lane(
                &mut l,
                block,
                ins,
                &mut state.defined,
                predicated.iter().any(|frame| frame.guard.is_some()) || forward.guards_exec(quad.coverage()),
            )? || quad.instruction(&mut l, block, ins, &mut state.defined, &mut state.packs)?)
        {
            state.bary_overwritten |= matches!(ins.dst.as_slice(), [Opnd::Vgpr(0 | 1)]);
            continue;
        }
        if ins.mnemonic == "s_getreg_b32" && l.raster_scratch(block, ins, &mut state.defined)? {
            continue;
        }
        if ins.mnemonic == "s_mov_b64"
            && let [Opnd::Sgpr(dst)] = ins.dst.as_slice()
        {
            let [src] = ins.src.as_slice() else { return Err("direct: malformed scalar pair move".into()) };
            if *dst > 104 || dst % 2 != 0 || !matches!(src, Opnd::Sgpr(0..=104) | Opnd::ConstInt(0..=64)) {
                return Err("direct: unsupported raster pair move".into());
            }
            l.check_raster_operand(src, &state.defined)?;
            l.check_raster_operand(&crate::hlsl::hi(src), &state.defined)?;
            l.instruction(i, block)?;
            state.defined.insert(Reg::S(*dst), Defined::Word);
            state.defined.insert(Reg::S(*dst + 1), Defined::Word);
            if let Some(q) = &mut state.quad {
                q.clobber(*dst, 2);
            }
            continue;
        }
        if vertex_guard.is_some() && ins.mnemonic == "buffer_store_dword" {
            let (next, dependencies) = resources::structured_write(&mut l, block, ins, &state.defined)?;
            for value in dependencies {
                input_use |= l.body.input_mask(value, &loads);
            }
            block = next;
            continue;
        }
        if resources::image_update(ins) {
            if !state
                .quad
                .as_ref()
                .is_some_and(|q| q.covered() || resources::texture_atomic(ins) && q.covered_mask(&mut l))
                && !predicated.iter().any(|frame| frame.region.covered())
            {
                return Err("direct: raster texture stores need a mask restricted to covered pixels".into());
            }
            let (next, dependencies) = if resources::texture_atomic(ins) {
                resources::texture_atomic_update(&mut l, block, ins, &state.defined)?
            } else {
                resources::texture_write(&mut l, block, ins, &state.defined)?
            };
            for value in dependencies {
                input_use |= l.body.input_mask(value, &loads);
                bary_use |= l.body.input_mask(value, &bary_loads);
            }
            block = next;
            continue;
        }
        if ex.stage == Stage::Pixel && ins.mnemonic == "buffer_store_format_xyzw" {
            if !state.quad.as_ref().is_some_and(|q| q.covered_mask(&mut l))
                && !predicated.iter().any(|frame| frame.region.covered())
            {
                return Err("direct: pixel typed store needs covered lanes".into());
            }
            let (next, dependencies) = resources::typed_store(&mut l, block, ins, &state.defined)?;
            for value in dependencies {
                input_use |= l.body.input_mask(value, &loads);
                bary_use |= l.body.input_mask(value, &bary_loads);
            }
            block = next;
            continue;
        }
        if resources::buffer_atomic(ins) {
            if ex.stage != Stage::Pixel
                || !(predicated.iter().any(|frame| frame.region.covered())
                    || state.quad.as_ref().is_some_and(|q| q.covered_mask(&mut l)))
            {
                return Err("direct: raster UAV updates need a mask restricted to covered pixels".into());
            }
            let (next, dependencies) = resources::structured_write(&mut l, block, ins, &state.defined)?;
            for value in dependencies {
                input_use |= l.body.input_mask(value, &loads);
                bary_use |= l.body.input_mask(value, &bary_loads);
            }
            block = next;
            continue;
        }
        if resources::lower(&mut l, block, ins, &mut state.defined, state.quad.as_mut())? {
            if matches!(ins.dst.first(), Some(Opnd::Vgpr(0 | 1))) {
                state.bary_overwritten = true;
            }
            continue;
        }
        if crate::hlsl::is_quad_exchange(ins) || ins.mnemonic == "ds_swizzle_b32" {
            state.quad.as_mut().ok_or("direct: raster quad exchange needs whole-quad mode")?.exchange(
                &mut l,
                block,
                ins,
                &mut state.defined,
            )?;
            state.bary_overwritten |= matches!(ins.dst.as_slice(), [Opnd::Vgpr(0 | 1)]);
            continue;
        }
        if ins.mnemonic == "v_interp_p1ll_f16" || ins.enc == Enc::Vinterp && ins.op == 0 {
            let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { return Err("direct: malformed interpolation".into()) };
            if state.bary_overwritten || *dst == 1 || partials.insert(*dst, i).is_some() {
                return Err("direct: raster interpolation needs an unmodified perspective-center pair".into());
            }
            state.defined.remove(&Reg::V(*dst));
            state.bary_overwritten |= *dst == 0;
            continue;
        }
        if ins.mnemonic == "v_interp_p2_f16" {
            let Some(Opnd::Vgpr(partial)) = ins.src.get(2) else { return Err("direct: missing half partial".into()) };
            let p1 = partials.remove(partial).ok_or("direct: missing half interpolation P1")?;
            let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else {
                return Err("direct: malformed half interpolation".into());
            };
            if partials.contains_key(dst) || *dst == 1 && !partials.is_empty() {
                return Err("direct: half interpolation overwrites an outstanding partial or weight".into());
            }
            l.interpolate_half(
                block,
                &em.insns[p1],
                ins,
                weights.ok_or("direct: missing raster weights")?,
                &raster.inputs,
                &mut state.defined,
            )?;
            state.bary_overwritten |= *dst <= 1;
            continue;
        }
        if ins.enc == Enc::Vinterp {
            let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { return Err("direct: malformed interpolation".into()) };
            if ins.op == 2 && ins.raw[0] & 255 == 2 {
                if partials.contains_key(dst) || *dst == 1 && !partials.is_empty() {
                    return Err("direct: flat parameter overwrites a pending interpolation".into());
                }
                let attr = usize::try_from(ins.aux.imm).map_err(|_| "direct: invalid raster attribute")?;
                let Some(Param::Full(row)) = em.ps_attrs.get(attr) else {
                    return Err("direct: unresolved flat parameter".into());
                };
                let channel = usize::try_from(ins.aux.imm2).map_err(|_| "direct: invalid raster channel")?;
                let (id, field) = sig_lookup(&ex.input_sig, *row, channel).ok_or("direct: missing flat parameter")?;
                let e = &raster.inputs[id];
                if ex.stage != Stage::Pixel
                    || e.interpolation != 1
                    || !em.flat_attrs.contains(&attr)
                    || em.pulled_attrs.contains(&attr)
                {
                    return Err("direct: flat parameter requires a constant input".into());
                }
                let value = l.raster_input(
                    block,
                    u8::try_from(id).expect("signature ID"),
                    u8::try_from(field).expect("component"),
                    e,
                    &mut loads,
                );
                l.write_vector(block, &ins.dst[0], value)?;
                state.defined.insert(Reg::V(*dst), Defined::Word);
            } else {
                let p1 = partials.remove(dst).ok_or("direct: raster interpolation needs a perspective-center pair")?;
                let reg = l.interpolate(block, &em.insns[p1], ins, &raster.inputs, &mut loads)?;
                state.defined.insert(reg, Defined::Word);
            }
            state.bary_overwritten |= *dst <= 1;
            continue;
        }
        if ex.stage == Stage::Pixel
            && let Some(&id) = em.epilog_pack.get(&i)
        {
            // Keep the original 32-bit values for a recognized per-format MRT epilogue.
            let [a, b] = ins.src.as_slice() else { return Err("direct: malformed export pack".into()) };
            if ins.enc != Enc::Vop2 || ins.aux.sdwa.is_some() {
                return Err("direct: unsupported export pack encoding".into());
            }
            l.check_raster_operand(a, &state.defined)?;
            l.check_raster_operand(b, &state.defined)?;
            state.packs.insert(id, [l.read(block, a)?, l.read(block, b)?]);
            let reg = l.reg(&ins.dst[0])?;
            state.bary_overwritten |= matches!(reg, Reg::V(0 | 1));
            state.defined.remove(&reg);
            continue;
        }
        if ins.mnemonic == "v_cvt_pkrtz_f16_f32" && ins.enc == Enc::Vop2 && ins.aux.sdwa.is_none() {
            let [a, b] = ins.src.as_slice() else { return Err("direct: malformed half pack".into()) };
            l.check_raster_operand(a, &state.defined)?;
            l.check_raster_operand(b, &state.defined)?;
            let (a, b) = (l.read(block, a)?, l.read(block, b)?);
            let lo = l.f16_bits(block, a, true);
            let hi = l.f16_bits(block, b, true);
            let shift = l.dx.i32(16);
            let hi = l.bin(block, BinOp::Shl, hi, shift);
            let value = l.bin(block, BinOp::Or, lo, hi);
            let reg = l.reg(&ins.dst[0])?;
            l.write_vector(block, &ins.dst[0], value)?;
            state.defined.insert(reg, Defined::Word);
            state.bary_overwritten |= matches!(reg, Reg::V(0 | 1));
            continue;
        }
        if ins.enc == Enc::Exp {
            if state.quad.as_ref().is_some_and(|q| !q.can_export()) {
                if !terminal_exports(&em.insns, i) || state.defined.keys().any(|reg| matches!(reg, Reg::Output(..))) {
                    return Err("direct: raster export with a conditional pixel mask".into());
                }
                let killed = state.quad.as_mut().expect("pixel mask").terminal_coverage(&mut l, block)?;
                input_use |= l.body.input_mask(killed, &loads);
                bary_use |= l.body.input_mask(killed, &bary_loads);
                state.discard = Some(state.discard.map_or(killed, |prior| l.either(block, prior, killed)));
            }
            let target = ins.aux.imm;
            if ex.stage == Stage::Pixel && target == 9 && ins.aux.mask == 0 {
                continue;
            }
            if ex.stage == Stage::Vertex && (32..64).contains(&target) {
                l.export_parameter(block, ins, &raster.outputs, &mut state.defined)?;
                continue;
            }
            if ex.stage == Stage::Pixel && target == 8 {
                if ins.aux.imm2 & 1 != 0 || ins.aux.mask == 0 || ins.aux.mask & !3 != 0 {
                    return Err("direct: unsupported raster depth/stencil export mask".into());
                }
                for channel in 0..2 {
                    if ins.aux.mask & (1 << channel) == 0 {
                        continue;
                    }
                    let row = raster
                        .outputs
                        .iter()
                        .position(|e| if channel == 0 { e.is_depth() } else { e.semantic == 20 })
                        .ok_or("direct: missing depth/stencil signature output")?;
                    let src = ins.src.get(channel).ok_or("direct: missing depth/stencil export value")?;
                    l.check_raster_operand(src, &state.defined)?;
                    let value = l.read(block, src)?;
                    l.capture_output(block, row, 0, value, &mut state.defined);
                }
                continue;
            }
            let row = match (ex.stage, target) {
                // The guest numbers color exports by declaration, even when the host target slots have gaps.
                (Stage::Pixel, 0..=7) => raster
                    .outputs
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.semantic == 16)
                    .nth(usize::try_from(target).expect("MRT index in 0..8"))
                    .map(|(row, _)| row),
                (Stage::Vertex, 12) => raster.outputs.iter().position(|e| e.semantic == 3),
                _ => None,
            }
            .ok_or_else(|| format!("direct: unmapped raster export {target}"))?;
            for col in 0..usize::from(raster.outputs[row].columns) {
                if ins.aux.imm2 & 1 != 0 {
                    let &(lo, hi) = em.epilog_exp.get(&i).ok_or("direct: unresolved compressed raster export")?;
                    let enabled = ins.aux.mask & ((1 << col) | (1 << (col / 2 * 2))) != 0;
                    let v = if enabled {
                        let pack = if col < 2 { lo } else { hi };
                        state.packs.get(&pack).ok_or("direct: missing export pack")?[col % 2]
                    } else {
                        l.dx.i32(0)
                    };
                    l.capture_output(block, row, col, v, &mut state.defined);
                } else if ins.aux.mask & (1 << col) != 0 {
                    let src = ins.src.get(col).ok_or("direct: incomplete raster export")?;
                    l.check_raster_operand(src, &state.defined)?;
                    let value = l.read(block, src)?;
                    l.capture_output(block, row, col, value, &mut state.defined);
                }
            }
            continue;
        }
        if matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop" | "s_inst_prefetch") {
            continue;
        }
        if let Some(q) = &mut state.quad
            && q.covered_alu(&mut l, block, ins, &mut state.defined)?
        {
            state.bary_overwritten |= matches!(ins.dst.as_slice(), [Opnd::Vgpr(0 | 1)]);
            continue;
        }
        let prior_scc = l.body.read(Reg::Scc, block);
        let result_kind = alu::result_kind(ins, &state.defined);
        let reg = if let Some(q) = &mut state.quad
            && let Some(reg) = q.uniform_alu(&mut l, block, ins, &state.defined)?
        {
            reg
        } else {
            l.raster_alu(block, ins, &state.defined)?
        };
        state.bary_overwritten |= matches!(reg, Reg::V(0 | 1));
        let numeric_mask = reg == Reg::VccLo && alu::scalar_word_alu(ins);
        state.defined.insert(reg, if numeric_mask { Defined::WaveUniform } else { result_kind });
        if alu::vector_pair(ins)
            && let Reg::V(n) = reg
        {
            state.defined.insert(Reg::V(n + 1), Defined::Word);
        }
        if reg == Reg::VccLo && !numeric_mask && !em.one_word_vector_mask() {
            state.defined.remove(&Reg::VccHi);
        }
        let current_scc = l.body.read(Reg::Scc, block);
        if !l.body.same_value(prior_scc, current_scc) {
            state.defined.insert(Reg::Scc, Defined::Word);
        }
        if matches!(reg, Reg::S(_))
            && let Some(frame) = predicated.last_mut()
            && frame.region.skip.is_none()
        {
            // An unskipped scalar move reaches both vector arms, even when EXEC is empty.
            frame.region.defined.insert(reg, Defined::Word);
        }
    }
    if merged && !returned {
        return Err("direct: merged vertex did not return to its geometry stage".into());
    }
    if !partials.is_empty() {
        return Err("direct: incomplete raster interpolation".into());
    }
    let (used, bary) = l.raster_return(block, &mut raster, &state, &loads, &bary_loads)?;
    input_use |= used;
    bary_use |= bary;
    for e in &mut raster.inputs {
        if !e.allocated() {
            e.used = u8::try_from(bary_use).expect("barycentric component mask");
            continue;
        }
        e.used =
            u8::try_from((input_use >> (e.register * 4 + e.first)) & ((1 << e.columns) - 1)).expect("component mask");
    }
    if first != 0 {
        l.body.push(0, Instruction::Branch(first.try_into().expect("raster block")), None);
    }
    ir::define(&mut l.dx, main, l.body);
    Ok(l.dx.finish_raster(main, raster))
}

#[cfg(test)]
#[path = "../../src/tests/hlsl/raster_tail.rs"]
mod tail_tests;
