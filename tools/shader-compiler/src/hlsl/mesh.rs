//! Translate the Scarlett NGG mesh ABI. The program computes one logical
//! invocation per vertex/primitive, then asks the geometry engine to allocate
//! export space. A desktop workgroup can service several such logical lanes.
use super::mesh_lds;
use super::{
    Emitter, InputInterp, Param, Translated, disassemble, distinct_regs, mesh_bindings, mesh_exports,
    mesh_min_waterfall, params, r, semantic, sig_type,
};
use crate::{
    ShaderExtract,
    meta::SigElement,
    rdna2::{Enc, Insn, Opnd},
};
use mesh_min_waterfall::waterfall_reads;
use std::{collections::BTreeSet, fmt::Write};

/// A mesh shader may write at most 32 KiB of vertex and primitive output. DXC
/// charges four bytes for each component of a signature element, for the
/// declared vertices and primitives each rounded up to a multiple of 32.
const MESH_OUTPUT_BYTES: usize = 32768;
const MESH_PRIMITIVES: usize = 128;
const MESH_OUTPUT_GRANULE: usize = 32;

/// The most vertices a group may declare for this many components of vertex
/// output and of primitive output, capped at the launch's vertex count. A group
/// with more vertices than this is dropped whole, so a smaller count than DXC
/// allows leaves holes in a mesh. Zero means no vertex fits.
fn mesh_vertex_budget(vertex_components: usize, primitive_components: usize, launch: usize) -> usize {
    let room = MESH_OUTPUT_BYTES.saturating_sub(MESH_PRIMITIVES * 4 * primitive_components);
    let granule_bytes = MESH_OUTPUT_GRANULE * 4 * vertex_components.max(1);
    (room / granule_bytes * MESH_OUTPUT_GRANULE).min(launch)
}

fn components(sig: &[SigElement]) -> usize {
    sig.iter().map(|e| e.mask.count_ones() as usize).sum()
}

pub(super) fn translate(
    ex: &ShaderExtract,
    interpolation: Option<&InputInterp>,
    output_order: &[String],
) -> Result<Translated, String> {
    let info = ex.mesh_info.ok_or("missing mesh PSV runtime information")?;
    if !matches!(info.vertices, 128 | 256)
        || info.threads != [u32::from(info.vertices), 1, 1]
        || info.primitives != 128
        || info.topology != 2
        || !mesh_lds::fits(info.vertices, info.shared_bytes)
        || info.payload != 0
    {
        return Err(format!("unsupported mesh launch or output configuration: {info:?}"));
    }
    if ex.output_sig.iter().filter(|e| e.sysval == 1 && e.comp_type == 3 && e.mask == 15).count() != 1
        || !ex.input_sig.is_empty()
    {
        return Err("mesh stage requires a full position and no incoming vertex signature".into());
    }
    let mut clip = ex.output_sig.iter().filter(|e| e.sysval == 2);
    let clip_mask = match (clip.next(), clip.next()) {
        (None, None) => None,
        (Some(e), None)
            if e.name.eq_ignore_ascii_case("SV_ClipDistance")
                && e.index == 0
                && e.comp_type == 3
                && (1..=15).contains(&e.mask) =>
        {
            Some(e.mask)
        }
        _ => return Err("unsupported mesh clip-distance signature".into()),
    };
    let mut body = disassemble(&ex.isa);
    let exports = mesh_exports::recognize(&body, info.vertices, clip_mask)?;
    let has_primitive_attributes = ex.primitive_sig.iter().any(|element| element.sysval == 0);
    let has_attribute_exports = !exports.primitive_exports.is_empty();
    if has_primitive_attributes != has_attribute_exports {
        return Err("mesh primitive attribute exports do not match PSG1".into());
    }
    // The export sequence also reads registers.
    let program = body.clone();
    body.truncate(exports.start);
    if body.iter().any(|op| op.mnemonic == "v_writelane_b32") {
        super::lower_lane_spills(&mut body, false, false)?;
    }
    let group_shift = if info.vertices == 128 { 7 } else { 8 };
    validate_launch(&body, group_shift, exports.lane_index)?;
    let root = ex.root_sig.as_ref().ok_or("mesh root signature missing")?;
    let bindings = if info.vertices == 128 {
        Some(mesh_bindings::read(ex).ok_or("unverified mesh shader bindings")?)
    } else {
        for (parameter, range_type) in [(9, 0), (10, 2)] {
            if !root.params.get(parameter).is_some_and(|p| {
                p.visibility == 7
                    && matches!(&p.kind, crate::meta::RootParamKind::Table(ranges)
                    if ranges.len() == 1 && ranges[0].range_type == range_type && ranges[0].space == 0)
            }) {
                return Err("unrecognized mesh SRV/CBV root-table layout".into());
            }
        }
        None
    };
    let lds = info.shared_bytes != 0;
    let mut own_reads = waterfall_reads(&body);
    own_reads.extend(mesh_min_waterfall::lower(&mut body));
    let mut chosen_samplers = BTreeSet::new();
    if let Some(base) = super::mesh_sampler_heap_base(ex) {
        for (reads, image) in sampler_waterfalls(&body, base) {
            own_reads.extend(reads);
            chosen_samplers.insert(image);
        }
    }
    // Every invocation of a 128-vertex shader evaluates exactly once. Votes
    // can rendezvous across both logical waves at forward branch boundaries.
    let wave_control = info.vertices == 128
        && (body.iter().any(|op| matches!(op.mnemonic.as_str(), "s_cbranch_vccz" | "s_cbranch_vccnz"))
            || validate_lane_ops(&body, &own_reads, false, true, lds).is_err_and(|e| e.starts_with("mesh broadcast")));
    // A swizzle exchanges values inside blocks of 32 lanes. Each of the 128
    // threads is one lane, so they can meet at barriers as compute groups do.
    let swizzles = info.vertices == 128 && body.iter().any(|op| op.mnemonic == "ds_swizzle_b32");
    if swizzles {
        for &(head, back) in &loops(&body) {
            if body[head..=back].iter().any(|op| op.mnemonic == "ds_swizzle_b32") {
                return Err("mesh swizzle inside a loop".into());
            }
        }
    }
    validate_lane_ops(&body, &own_reads, wave_control, swizzles, lds)?;
    if lds {
        mesh_lds::validate(&body)?;
    }
    let mut em = Emitter::new(ex, body);
    em.reflected_lds_words = lds.then_some(info.shared_bytes / 4);
    em.compute_swizzle = swizzles;
    // An index waterfall moves through a local array kept in registers (`v_movrels_b32`).
    em.vreg_array = em.insns.iter().any(|i| i.mnemonic.starts_with("v_movrel") || i.mnemonic == "v_swaprel_b32");
    em.sreg_array = em.insns.iter().any(|i| i.mnemonic.starts_with("s_movrel"));
    em.chosen_samplers = chosen_samplers;
    for op in em.insns.iter().flat_map(|ins| ins.dst.iter().chain(&ins.src)) {
        if let Opnd::Temp(n @ super::LANE_TEMP_BASE..) = op {
            em.regs.insert(format!("tb_s{n}"));
        }
    }
    em.wave_cull = wave_control;
    em.own_lane_reads = own_reads;
    em.loop_ranges = loops(&em.insns);
    em.hoist_wave_exchanges = wave_control;
    // Class 5 is the resource-heap base. It is not one of the table, raw, or
    // constant SGPRs `MeshLayout` already accepts.
    let heap = super::mesh_heap_base(ex);
    let samplers = super::mesh_sampler_heap_base(ex);
    let live = em.read_live_in();
    // The decoder exposes an unused third operand (s0) on two-input VOP3 instructions.
    if let Some(reg) = live.iter().find(|reg| {
        // The launch state fills v0..v8; a higher register is simply not set yet.
        let unset = reg.strip_prefix('v').and_then(|n| n.parse::<u16>().ok()).is_some_and(|n| n > 8);
        // User data ends at s39; any later register only holds what the program put there.
        let unset = unset || reg.strip_prefix('s').and_then(|n| n.parse::<u16>().ok()).is_some_and(|n| n >= 40);
        if unset || matches!(reg.as_str(), "s0" | "s3" | "v5") {
            return false;
        }
        // A 16-bit result can keep launch bits that no reader takes.
        if reg
            .strip_prefix('v')
            .and_then(|n| n.parse::<u8>().ok())
            .is_some_and(|n| kept_half_unread(&program, n, &exports))
        {
            return false;
        }
        match &bindings {
            Some(mesh) => {
                let sgpr = reg.strip_prefix('s').and_then(|n| n.parse::<u8>().ok());
                !sgpr.is_some_and(|sgpr| mesh.takes_sgpr(sgpr) || heap == Some(sgpr) || samplers == Some(sgpr))
            }
            None => !matches!(reg.as_str(), "s25" | "s26"),
        }
    }) {
        return Err(format!("unsupported mesh launch register {reg}"));
    }
    if let Some(sgpr) = heap.filter(|sgpr| {
        bindings.as_ref().is_some_and(|mesh| !mesh.takes_sgpr(*sgpr))
            && live.iter().any(|reg| reg == &format!("s{sgpr}"))
    }) {
        em.resource_heap_base = Some(sgpr);
        em.compute_heap = true;
    }
    em.mesh_bindings = bindings;
    em.resolve_resources()?;
    em.resolve_structured_strides();
    if let Some(mesh) = &em.mesh_bindings {
        for &(slot, space, count) in mesh.constants.values() {
            if em.binding_spaces.insert((2, slot), space).is_some_and(|prior| prior != space) {
                return Err(format!("mesh constant b{slot} is used in multiple spaces"));
            }
            em.cb_size.insert(slot, count);
        }
    }
    em.emit_body(false)?;
    em.touch(&exports.vertices);
    em.touch(&exports.primitives);
    em.touch(&exports.connectivity);
    let key = r(&exports.connectivity)?;
    let verts = r(&exports.vertices)?;
    let prims = r(&exports.primitives)?;
    em.line(&format!("result.counts = uint2({verts}, {prims});"));
    em.line(&format!("uint conn = {key};"));
    em.line("result.indices = uint3(conn, conn >> 10, conn >> 20) & 1023u;");
    em.line(&format!("uint checkedConn = any(result.indices >= {verts}) ? 0x80000000u : conn;"));
    em.line("result.dropPrimitive = (checkedConn >> 31) != 0;");
    let vertex_regs = params::outputs(ex, &ex.output_sig);
    let prim_regs: Vec<_> =
        distinct_regs(ex.primitive_sig.iter().filter(|e| e.sysval == 0)).into_iter().map(Param::Full).collect();
    // NGG reserves at least PARAM0 for per-vertex outputs. In a position-only
    // program there is no vertex PARAM instruction; its first primitive is PARAM1.
    let first_primitive = 32 + i64::try_from(vertex_regs.len().max(1)).expect("a few registers");
    write_exports(&mut em, "primitive", &ex.primitive_sig, &exports.primitive_exports, &prim_regs, first_primitive)?;
    // The bounds check can also change a register read by the vertex exports.
    em.touch(&exports.connectivity_without_primitive);
    em.touch(&exports.guarded_connectivity);
    let guarded = r(&exports.guarded_connectivity)?;
    let unguarded = r(&exports.connectivity_without_primitive)?;
    em.line(&format!("{guarded} = lane < {prims} ? checkedConn : {unguarded};"));
    write_exports(&mut em, "vertex", &ex.output_sig, &exports.vertex_exports, &vertex_regs, 32)?;
    // A dropped primitive is also degenerate, so its cull flag can go where the outputs
    // would exceed the 32 KiB a mesh shader may write.
    let elements = ex.output_sig.len() + ex.primitive_sig.len() + 1;
    let cull = elements * 16 * usize::from(info.vertices.max(128)) <= 32768;
    let primitives = cull || !ex.primitive_sig.is_empty();
    // Groups with more vertices than this are dropped by the size guard below.
    let primitive_components = components(&ex.primitive_sig) + usize::from(cull);
    let max_vertices = mesh_vertex_budget(components(&ex.output_sig), primitive_components, usize::from(info.vertices));
    if max_vertices == 0 {
        return Err("mesh vertex outputs exceed the 32 KiB output limit".into());
    }
    let mut h = em.resource_decls()?;
    if wave_control {
        let lds = super::groupshared_bytes(&h)
            .map(|n| n + 8 + if em.group_votes { 4 } else { 0 } + if swizzles { 512 } else { 0 });
        h.push_str(&super::page_waves::declarations([128, 1, 1], false, lds));
    }
    if em.group_votes {
        h.push_str(super::group_loops::GROUP_ANY);
    }
    if swizzles {
        h.push_str("#define TB_SWIZZLE_WORDS 128u\ngroupshared uint tb_swizzle[TB_SWIZZLE_WORDS];\nuint tb_swizzle_read(uint i) { return i < TB_SWIZZLE_WORDS ? tb_swizzle[i] : 0u; }\n");
    }
    em.push_helpers(&mut h);
    signature(&mut h, "Vertex", &ex.output_sig, &ex.flat_outputs, interpolation, output_order)?;
    signature(&mut h, "Primitive", &ex.primitive_sig, &[], None, output_order)?;
    if !cull {
        h = h.replace("    bool cull : SV_CullPrimitive;\n", "");
    }
    let _ = writeln!(
        h,
        "struct MeshLane {{ uint2 counts; Vertex vertex; {}uint3 indices; bool dropPrimitive; }};",
        if primitives { "Primitive primitive; " } else { "" }
    );
    h.push_str("MeshLane evaluate(uint lane, uint group) {\n");
    if wave_control {
        h.push_str("    uint tb_wave_tid = lane;\n    tb_page_init(tb_wave_tid);\n");
    }
    if swizzles {
        h.push_str("    uint tb_lane = lane;\n");
    }
    h.push_str("    MeshLane result = (MeshLane)0;\n    uint exec_lo = 1u, exec_hi = 0u, vcc_lo = 0u, vcc_hi = 0u, scc = 0u, m0 = 0u, nul = 0u;\n");
    for register in ["s3", "v5"] {
        em.regs.insert(register.into());
    }
    let _ = writeln!(h, "{}", em.reg_decls());
    let _ = writeln!(h, "    s3 = (lane >> 6) << 24; v5 = group << {group_shift};");
    if let Some(mesh) = &em.mesh_bindings {
        for (&base, &(slot, _, count)) in &mesh.constants {
            for (offset, channel) in super::XYZW.iter().take(count as usize).enumerate() {
                let reg = format!("s{}", usize::from(base) + offset);
                if em.regs.contains(&reg) {
                    let _ = writeln!(h, "    {reg} = cb{slot}[0].{channel};");
                }
            }
        }
    }
    h.push_str(&em.heap_handle_decls());
    em.heap_sampler_locals(&mut h);
    h.push_str(&super::exec_group::select_writes(&em.body));
    h.push_str("    return result;\n}\n");
    h.push_str(
        r#"
groupshared uint2 counts;
[outputtopology("triangle")]
[numthreads(128, 1, 1)]
"#,
    );
    // Workaround, cause unknown: on an RTX 5090 (driver 620.70.10) some waves of a
    // program that votes can get wrong register values while the compiler can
    // recognise `lane >> 5`, one value for each 32 lanes that share a wave. A
    // dispatch dimension is at most 65535, so what hides it here is zero.
    let (index, opaque) =
        if wave_control { ("tb_index", "    uint lane = tb_index ^ (group.x >> 16u);\n") } else { ("lane", "") };
    let _ = writeln!(h, "void main(uint {index} : SV_GroupIndex, uint3 group : SV_GroupID,");
    let _ = writeln!(
        h,
        "          out vertices Vertex vertices[{}], out indices uint3 triangles[128]{}) {{",
        max_vertices,
        if primitives { ",\n\n          out primitives Primitive attributes[128]" } else { "" }
    );
    h.push_str(opaque);
    h.push_str(
        r#"    MeshLane first = evaluate(lane, group.x);
    if (lane == 0) counts = first.counts;
    GroupMemoryBarrierWithGroupSync();
    uint2 sizes = counts;
"#,
    );
    if max_vertices < usize::from(info.vertices) {
        let _ = writeln!(h, "    // Over {max_vertices} vertices, a group's output is over 32 KiB: it is dropped.");
    }
    let _ = writeln!(h, "    if (any(sizes == 0) || any(sizes > uint2({},128))) sizes = 0;", max_vertices);
    h.push_str(
        r#"
    SetMeshOutputCounts(sizes.x, sizes.y);
    if (lane < sizes.y) {
        // Output counts are group-wide, while evaluate can use wave-local counts.
        first.dropPrimitive = first.dropPrimitive || any(first.indices >= sizes.x);
        triangles[lane] = first.dropPrimitive ? uint3(0,0,0) : first.indices;
        //PRIMITIVE
    }
    if (lane < sizes.x) vertices[lane] = first.vertex;
"#,
    );
    if max_vertices > 128 {
        h.push_str("    if (lane + 128 < sizes.x) vertices[lane + 128] = evaluate(lane + 128, group.x).vertex;\n");
    }
    let mut store = String::new();
    if cull {
        store.push_str("first.primitive.cull = first.dropPrimitive;\n        ");
    }
    if primitives {
        store.push_str("attributes[lane] = first.primitive;");
    }
    h = h.replace("//PRIMITIVE", &store);
    h.push_str("}\n");
    Ok(Translated {
        hlsl: h,
        entry: "main",
        profile: if em.compute_heap { "ms_6_6" } else { "ms_6_5" },
        needs_barycentrics: false,
        packed_dot_product: false,
        typed_int64_atomics: false,
        required_wave_size: None,
        portable_compute_group: None,
        ps_input_interp: InputInterp::default(),
        direct: Err("direct: not attempted on this path".into()),
    })
}

// Check that the packed launch registers become SV_GroupID.x and the logical
// 0..255 group index. `mesh_launch` knows the literal chains the console
// compiler emits and, failing those, replays the prologue to see whether other
// instructions compute the same two values.
fn validate_launch(body: &[Insn], group_shift: i64, lane_index: Opnd) -> Result<(), String> {
    super::mesh_launch::validate(body, group_shift, lane_index)
}

/// Whether launch register `v{reg}` is live only through the upper half that a
/// VOP1 `v_cvt_f16_f32` keeps. RDNA2 16-bit results write bits 15:0 and leave
/// 31:16, so `live_in` counts the write as a read of the launch value. The
/// translation starts those bits at zero, which is faithful when no result takes
/// them. In the recorded programs the register is v6, v7 or v8.
///
/// The proof covers the whole program, export sequence included. It follows
/// `live_in`'s program order: EXEC saves and restores pair up in that order, and
/// each branch is checked against it.
/// - The 16-bit write sits in the block the vertex-count guard opens:
///   `s_mov_b64 s[n:n+1], exec`, then `v_cmpx_gt_u32 count, lane` with the
///   `count` and `lane` registers the export sequence tests, then
///   `s_cbranch_execz` to `s_mov_b64 exec, s[n:n+1]`. The guard is the last EXEC
///   change before the write, and neither register changes after it. Up to the
///   export sequence EXEC only narrows or returns to a value saved since the
///   block opened, and inside the block to one saved after the guard. No branch
///   crosses the guard or the write except the guard's own, taken when no lane is
///   active. So every lane that reads the register in the block has executed the
///   write. After the block nothing touches the register before the vertex
///   exports, which test the same count against the same lane.
/// - Every later reader takes bits 15:0 only, until a full 32-bit write that no
///   path leaves early or enters from later code. No register range (loads,
///   stores, 64-bit and DPP operands) may hold the register without naming it.
fn kept_half_unread(insns: &[Insn], reg: u8, exports: &mesh_exports::MeshExports) -> bool {
    let this = Opnd::Vgpr(reg);
    let half_write = |op: &Insn| {
        op.mnemonic == "v_cvt_f16_f32" && op.enc == Enc::Vop1 && op.aux.sdwa.is_none() && !op.src.contains(&this)
    };
    // VOP3 OPSEL bits 11 and 12 pick the high half of source 0 and 1.
    let low_half_read = |op: &Insn| {
        let high = |i: usize| op.enc == Enc::Vop3 && op.raw[0] >> (11 + i) & 1 != 0;
        op.aux.sdwa.is_none()
            && matches!(op.enc, Enc::Vop1 | Enc::Vop3)
            && op.src.iter().enumerate().all(|(i, src)| {
                *src != this
                    || match op.mnemonic.as_str() {
                        "v_cvt_f32_f16" => i == 0 && !high(i),
                        "v_pack_b32_f16" => op.enc == Enc::Vop3 && i < 2 && !high(i),
                        _ => false,
                    }
            })
    };
    // A full write of a 32-bit result: no partial, accumulating, lane or 64-bit forms.
    let full_write = |op: &Insn| {
        let m = op.mnemonic.as_str();
        matches!(op.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
            && op.aux.sdwa.is_none()
            && (m == "v_cvt_f32_f16"
                || m == "v_pack_b32_f16"
                || !["16", "64", "mac", "lane", "movrel"].iter().any(|s| m.contains(s)))
    };
    // A register range that may include `reg` without naming it, or an operand
    // the decoder leaves raw (such as a DPP source).
    let covers = |op: &Insn| {
        let m = op.mnemonic.as_str();
        if op.src.iter().any(|o| matches!(o, Opnd::Raw(_))) {
            return true;
        }
        if matches!(op.enc, Enc::Mubuf | Enc::Mtbuf)
            && (m.starts_with("buffer_load_") || m.starts_with("tbuffer_load_"))
        {
            // VDATA holds the loaded dwords (one more with TFE, bit 55); VADDR is one
            // register, or an index and an offset with IDXEN and OFFEN (bits 13 and 12).
            let words = Emitter::mubuf_dwords(m)
                .or_else(|| m.split('_').next_back().map(|s| u32::try_from(s.len()).expect("a short list")));
            let words = words.unwrap_or(16) + u32::from(op.raw.get(1).is_some_and(|w| w >> 23 & 1 != 0));
            let addresses = 1 + u8::from(op.raw[0] >> 12 & 3 == 3);
            let inside = |base: u8, count: u32| reg > base && u32::from(reg - base) < count;
            return op.dst.iter().any(|o| matches!(o, Opnd::Vgpr(b) if inside(*b, words)))
                || matches!(op.src.first(), Some(Opnd::Vgpr(a)) if inside(*a, u32::from(addresses)));
        }
        let wide = !matches!(op.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc | Enc::Exp)
            || ["64", "movrel"].iter().any(|s| m.contains(s));
        wide && op.src.iter().chain(&op.dst).any(|o| matches!(o, Opnd::Vgpr(b) if *b < reg && reg - b < 16))
    };
    // Whether `op` may write `target`, by name or within a wider destination. The
    // decoder gives V_NOP an operand it does not write, and names the register an
    // S_CMPK compare reads as its destination.
    let writes = |op: &Insn, target: Opnd| {
        let m = op.mnemonic.as_str();
        let lane_read = m == "v_readlane_b32";
        m != "v_nop"
            && !m.starts_with("s_cmpk_")
            && op.dst.iter().any(|dst| {
                // V_READLANE_B32 names its scalar destination as a vector register.
                let dst = match *dst {
                    Opnd::Vgpr(n) if lane_read => Opnd::Sgpr(n),
                    dst @ (Opnd::Sgpr(_)
                    | Opnd::Vgpr(_)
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
                    | Opnd::Temp(_)) => dst,
                };
                let width: u16 = match (op.enc, dst) {
                    // The dwords an SMEM load writes, as `live_in` counts them.
                    (Enc::Smem, _) => 1 << (op.op & 7),
                    (Enc::Sop1 | Enc::Sop2 | Enc::Sopk, _) | (Enc::Vop1 | Enc::Vop2 | Enc::Vop3, Opnd::Vgpr(_)) => {
                        1 + u16::from(m.contains("64"))
                    }
                    _ if lane_read || m == "v_readfirstlane_b32" => 1,
                    // A wave64 lane mask.
                    (Enc::Vopc | Enc::Vop3, _) => 2,
                    // A destination this check does not size.
                    _ => 16,
                };
                match (dst, target) {
                    (Opnd::Sgpr(b), Opnd::Sgpr(n)) | (Opnd::Vgpr(b), Opnd::Vgpr(n)) => {
                        n >= b && u16::from(n - b) < width
                    }
                    _ => false,
                }
            })
    };
    let target = |op: &Insn| {
        (op.enc == Enc::Sopp && op.mnemonic.contains("branch"))
            .then(|| (op.offset + 4).checked_add_signed(isize::try_from(op.aux.imm * 4).expect("64-bit isize")))
    };
    let exec = |op: &Insn| {
        op.dst.iter().any(|d| matches!(d, Opnd::ExecLo | Opnd::ExecHi))
            || ["v_cmpx", "saveexec", "wrexec"].iter().any(|s| op.mnemonic.contains(s))
    };
    // V_READLANE_B32 names its scalar destination as a vector register.
    let write = |op: &Insn| op.dst.first() == Some(&this) && op.mnemonic != "v_readlane_b32";
    let touches = |op: &Insn| op.src.contains(&this) || write(op);
    if insns.iter().any(|op| matches!(op.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64")) {
        return false;
    }
    let Some(first) = insns.iter().position(|op| op.mnemonic != "v_nop" && touches(op)) else {
        return false;
    };
    if !half_write(&insns[first]) || insns[..first].iter().any(covers) {
        return false;
    }
    let Some(guard) = insns[..first].iter().rposition(exec) else {
        return false;
    };
    let (count, lane) = (exports.vertices, exports.lane_index);
    let test = &insns[guard];
    // The pair of SGPRs a `s_mov_b64 s[n:n+1], exec` before `at` saved and nothing
    // rewrote since, with the index of the save.
    let saved = |at: usize, pair: Opnd| {
        let Opnd::Sgpr(n) = pair else { return None };
        let high = Opnd::Sgpr(n.checked_add(1)?);
        let save = insns[..at].iter().rposition(|op| writes(op, pair) || writes(op, high))?;
        let op = &insns[save];
        (op.mnemonic == "s_mov_b64" && op.dst[..] == [pair] && op.src[..] == [Opnd::ExecLo]).then_some(save)
    };
    let restore = |op: &Insn| match (op.mnemonic.as_str(), &op.dst[..], &op.src[..]) {
        ("s_mov_b64", [Opnd::ExecLo], &[pair]) => Some(pair),
        _ => None,
    };
    // The guard's branch skips to the restore that closes its block. The save that
    // opens the block is the only EXEC change before the guard that matters: the
    // guard narrows what it saved.
    let Some(Some(end)) = insns.get(guard + 1).filter(|op| op.mnemonic == "s_cbranch_execz").and_then(target) else {
        return false;
    };
    let Some(close) = insns.iter().position(|op| op.offset == end) else {
        return false;
    };
    let Some(open) = restore(&insns[close]).and_then(|pair| saved(close, pair)) else {
        return false;
    };
    if !(test.mnemonic == "v_cmpx_gt_u32"
        && test.enc == Enc::Vopc
        && test.aux.sdwa.is_none()
        && test.src[..] == [count, lane])
        || open >= guard
        || first >= close
        || close >= exports.start
        || insns[open + 1..guard].iter().any(exec)
        || insns[guard + 1..].iter().any(|op| writes(op, count) || writes(op, lane))
        || insns[close..exports.vertex_start].iter().any(|op| covers(op) || touches(op))
    {
        return false;
    }
    // Up to the export sequence, EXEC only narrows or returns to a value saved since
    // `open`. Inside the guarded span the value was saved after the guard, so EXEC
    // stays within the lanes the guard kept; afterwards it stays within those it
    // started with. The export sequence narrows from there.
    let narrowed = insns.iter().enumerate().take(exports.start).skip(open + 1).all(|(at, op)| {
        if !exec(op) {
            return true;
        }
        if (op.mnemonic.starts_with("v_cmpx_") && op.aux.sdwa.is_none()) || op.mnemonic == "s_and_saveexec_b64" {
            return true;
        }
        let since = if at > guard && at < close { guard } else { open };
        restore(op).and_then(|pair| saved(at, pair)).is_some_and(|save| save >= since)
    });
    if !narrowed {
        return false;
    }
    let (tested, from, end) = (test.offset, insns[first].offset, insns[close].offset);
    // Branches before the 16-bit write stay on their side of the guard. When the
    // guard's own branch is taken, no lane is active.
    let entered = insns[..first].iter().enumerate().all(|(at, op)| match target(op) {
        None => true,
        Some(None) => false,
        Some(Some(t)) if at == guard + 1 => t > from,
        Some(Some(t)) if at < guard => t <= tested,
        Some(Some(t)) => t > tested && t <= from,
    });
    if !entered {
        return false;
    }
    // From the 16-bit write on, no path comes back into the span that ends at
    // `last`, and none from after the block comes back into it. When `last` is the
    // full write, no path leaves the span before it, and EXEC does not change in
    // it, so the full write reaches every lane the 16-bit write did.
    let closed = |last: usize, full: bool| {
        let to = insns[last].offset;
        insns.iter().enumerate().skip(first).all(|(at, op)| match target(op) {
            None => true,
            Some(None) => false,
            Some(Some(t)) if at < last => t > from && (t <= to || !full),
            Some(Some(t)) => t > to && (at < close || t > end),
        }) && !(full && insns[first..=last].iter().any(exec))
    };
    let mut last_read = first;
    for (at, op) in insns.iter().enumerate().skip(first + 1) {
        if op.mnemonic == "v_nop" {
            continue;
        }
        if covers(op) {
            return false;
        }
        let read = op.src.contains(&this);
        if read && !low_half_read(op) {
            return false;
        }
        if read {
            last_read = at;
        }
        if write(op) && !half_write(op) {
            return full_write(op) && closed(at, true);
        }
    }
    closed(last_read, false)
}

/// The logical 64-lane wave is split across desktop invocations. A first-lane
/// broadcast can be scalarized only when its source is already uniform.
fn validate_lane_ops(
    body: &[Insn],
    own: &BTreeSet<usize>,
    wave_control: bool,
    swizzles: bool,
    lds: bool,
) -> Result<(), String> {
    // Flat loads read the constant tables that follow the code.
    let program_counter = body.iter().any(|op| op.mnemonic == "s_getpc_b64");
    if wave_control {
        // A rendezvous inside a loop could run a different number of times per wave. A lane
        // leaves a loop by its own condition, so only value exchanges are a problem.
        for &(head, back) in &loops(body) {
            if let Some((_, op)) = body[head..=back].iter().enumerate().map(|(i, op)| (head + i, op)).find(|(i, op)| {
                matches!(op.mnemonic.as_str(), "v_readlane_b32" | "s_ff1_i32_b64" | "s_bcnt1_i32_b64")
                    || (op.mnemonic == "v_readfirstlane_b32" && !own.contains(i))
            }) {
                return Err(format!("mesh wave exchange {} at {:#x} inside a loop", op.mnemonic, op.offset));
            }
        }
    }
    let mut uniform = BTreeSet::from([5u8]); // the packed dispatch group identifier
    for (index, ins) in body.iter().enumerate() {
        let m = ins.mnemonic.as_str();
        if m == "v_nop" {
            continue;
        }
        let uniform_source = |source: &Opnd| match source {
            Opnd::Vgpr(v) => uniform.contains(v),
            Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => true,
            Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::Raw(_)
            | Opnd::Temp(_) => false,
        };
        if !wave_control
            && m == "v_readfirstlane_b32"
            && !own.contains(&index)
            && !ins.src.first().is_some_and(uniform_source)
            && !uniform_reciprocal(body, index)
        {
            return Err(format!("mesh broadcast of a lane-dependent value at {:#x}", ins.offset));
        }
        if swizzles && m == "ds_swizzle_b32" {
            if let Some(Opnd::Vgpr(dst)) = ins.dst.first() {
                uniform.remove(dst);
            }
            continue;
        }
        // Shared memory and its barriers are checked by `mesh_lds::validate`.
        let shared = lds && (mesh_lds::access(ins).is_some() || m == "s_barrier");
        if (matches!(ins.enc, Enc::Ds | Enc::Exp) && !shared)
            || (ins.enc == Enc::Flat && !(m.starts_with("flat_load_dword") && program_counter))
            || (ins.enc == Enc::Mimg && !image_read(m))
            || (ins.enc == Enc::Mtbuf && ins.op >= 4)
            || (ins.enc == Enc::Mubuf && !m.starts_with("buffer_load"))
            || (ins.enc == Enc::Vop1 && m.contains("lane") && m != "v_readfirstlane_b32")
            || (wave_control && !wave_mask_operands(ins) && !scalar_in_vcc(body, index))
            || !(ins.enc != Enc::Sopp
                || shared
                || matches!(
                    m,
                    "s_nop"
                        | "s_waitcnt"
                        | "s_inst_prefetch"
                        | "s_branch"
                        | "s_cbranch_scc0"
                        | "s_cbranch_scc1"
                        | "s_cbranch_execz"
                        | "s_cbranch_execnz"
                )
                || wave_control && matches!(m, "s_cbranch_vccz" | "s_cbranch_vccnz"))
            || (matches!(ins.enc, Enc::Vop2 | Enc::Vop3) && m.contains("lane"))
            || ins.src.iter().any(|op| matches!(op, Opnd::Raw(_)))
        {
            return Err(format!("unsupported mesh operation {m} at {:#x}", ins.offset));
        }
        if let Some(Opnd::Vgpr(dst)) = ins.dst.first() {
            // The observed scalarized view loads and 24-bit products have
            // group-uniform addresses/operands at their broadcast sites.
            let same = match m {
                "v_mov_b32" | "v_mul_u32_u24" => ins.src.iter().all(uniform_source),
                "buffer_load_format_x" => ins.src.iter().all(uniform_source),
                _ => false,
            };
            uniform.remove(dst);
            if same {
                uniform.insert(*dst);
            }
            let words = match m {
                _ if ins.enc == Enc::Mtbuf => (ins.op & 3) as u8 + 1,
                "buffer_load_dwordx4" => 4,
                "buffer_load_dwordx3" => 3,
                "buffer_load_dwordx2" => 2,
                _ => 1,
            };
            for extra in 1..words {
                if let Some(v) = dst.checked_add(extra) {
                    uniform.remove(&v);
                }
            }
        }
    }
    Ok(())
}

/// Instruction ranges of the program's loops, from the head to the backward branch.
pub(super) fn loops(body: &[Insn]) -> Vec<(usize, usize)> {
    body.iter()
        .enumerate()
        .filter(|(_, op)| op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_some() && op.aux.imm < 0)
        .filter_map(|(back, op)| {
            let target = (op.offset + 4).checked_add_signed(isize::try_from(op.aux.imm * 4).expect("64-bit isize"))?;
            Some((body.iter().position(|op| op.offset == target)?, back))
        })
        .collect()
}

/// Loops that sample with a sampler picked per lane among sampler-heap entries:
/// after any moves to the null register, which do nothing: four first-lane reads of the descriptor words, two 64-bit comparisons joined into EXEC,
/// the sample, and a loop over the lanes left. Returns the reads and the sample.
fn sampler_waterfalls(body: &[Insn], base: u8) -> Vec<([usize; 4], usize)> {
    use Opnd::{ExecLo, Sgpr as S, Vgpr as V};
    let entry = |at: usize, s: u8| {
        body[..at].iter().rev()
            .find(|op| op.dst.iter().any(|d| matches!(d, S(n) if *n <= s && s < n + match op.enc {
                Enc::Smem => 1u8 << (op.op & 7),
                _ if op.mnemonic.ends_with("_b64") => 2,
                Enc::Sop2 | Enc::Sopk | Enc::Sop1 | Enc::Sopc | Enc::Sopp | Enc::Vop2 | Enc::Vop1 | Enc::Vopc | Enc::Vop3 | Enc::Vinterp | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Exp | Enc::Unknown => 1,
            })))
            .is_some_and(|op| op.mnemonic == "s_load_dwordx4" && op.src.first() == Some(&S(base)) && op.aux.imm % 16 == 0)
    };
    loops(body)
        .into_iter()
        .filter_map(|(head, back)| {
            // Moves to the null register do nothing.
            let head = head
                + body
                    .get(head..back)?
                    .iter()
                    .take_while(|op| op.mnemonic == "s_mov_b32" && op.dst == [Opnd::Null])
                    .count();
            let code = body.get(head..back)?;
            let kind = |op: &Insn, name: &str| op.mnemonic == name && op.aux.sdwa.is_none();
            let (S(k), V(n)) = (*code.first()?.dst.first()?, *code[0].src.first()?) else { return None };
            let k8 = k;
            for i in 0..4 {
                let op = code.get(i)?;
                if !kind(op, "v_readfirstlane_b32")
                    || op.dst != [S(k8 + u8::try_from(i).expect("a register offset under 256"))]
                    || op.src != [V(n + u8::try_from(i).expect("a register offset under 256"))]
                {
                    return None;
                }
                // Every value the lane may hold is a word of a sampler-heap entry.
                let mut defs = body[..head]
                    .iter()
                    .enumerate()
                    .rev()
                    .filter(|(_, d)| d.dst.contains(&V(n + u8::try_from(i).expect("a register offset under 256"))));
                let (at, first) = defs.next()?;
                let source =
                    |at: usize, d: &Insn| kind(d, "v_mov_b32") && matches!(d.src.as_slice(), [S(s)] if entry(at, *s));
                if !source(at, first) {
                    return None;
                }
            }
            let rest: Vec<(usize, &Insn)> = code
                .iter()
                .enumerate()
                .skip(4)
                .filter(|(_, op)| {
                    !(op.enc == Enc::Smem
                        || op.mnemonic == "v_nop"
                        || op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_none())
                })
                .collect();
            let [(_, low), (_, high), (_, both), (_, save), tail @ ..] = rest.as_slice() else { return None };
            let pair = |op: &Insn, i: u8| kind(op, "v_cmp_eq_u64") && op.src.get(..2) == Some(&[S(k8 + i), V(n + i)]);
            let masks = [*low.dst.first()?, *high.dst.first()?];
            if !pair(low, 0)
                || !pair(high, 2)
                || both.mnemonic != "s_and_b64"
                || both.src != masks
                || save.mnemonic != "s_and_saveexec_b64"
                || save.src != both.dst
            {
                return None;
            }
            let [image, (_, left)] = tail else { return None };
            if !image.1.mnemonic.starts_with("image_sample")
                || image.1.src.last() != Some(&S(k8))
                || left.mnemonic != "s_xor_b64"
                || left.dst != [ExecLo]
                || body[back].mnemonic != "s_cbranch_execnz"
            {
                return None;
            }
            Some(([head, head + 1, head + 2, head + 3], head + image.0))
        })
        .collect()
}

/// Image reads with an explicit level: no implicit derivatives, no writes.
fn image_read(mnemonic: &str) -> bool {
    matches!(mnemonic, "image_load" | "image_load_mip" | "image_get_resinfo")
        || (mnemonic.starts_with("image_sample") || mnemonic.starts_with("image_gather4"))
            && (mnemonic.contains("_lz") || mnemonic.ends_with("_l") || mnemonic.ends_with("_l_o"))
}

fn wave_mask_operands(ins: &Insn) -> bool {
    if ins.src.iter().chain(&ins.dst).any(|op| matches!(op, Opnd::ExecHi | Opnd::VccHi)) {
        return false;
    }
    if ins.src.iter().any(|op| matches!(op, Opnd::ExecLo | Opnd::VccLo)) {
        // Each invocation stores one bit of a guest mask. These instructions
        // can use that bit directly. Numeric reads of a mask need both words.
        return matches!(
            ins.mnemonic.as_str(),
            "s_cselect_b64"
                | "s_mov_b64"
                | "s_and_b64"
                | "s_andn2_b64"
                | "v_cndmask_b32"
                | "s_or_b64"
                | "s_xor_b64"
                | "s_orn2_b64"
                | "s_nand_b64"
                | "s_nor_b64"
                | "s_xnor_b64"
                | "s_not_b64"
                | "s_and_saveexec_b64"
                | "s_or_saveexec_b64"
                | "s_andn2_saveexec_b64"
        );
    }
    ins.mnemonic != "s_mov_b32" || ins.dst != [Opnd::ExecLo]
}

/// Whether the scalar add at `index` reads VCC as the plain number a scalar
/// multiply left there, in the same straight run. The compiler uses `vcc_lo` as
/// a spare scalar register for an index into a table, and every invocation
/// computes the whole product, so no invocation holds only one bit of it.
fn scalar_in_vcc(body: &[Insn], index: usize) -> bool {
    use Opnd::VccLo;
    let ins = &body[index];
    if !matches!(ins.mnemonic.as_str(), "s_add_i32" | "s_add_u32")
        || ins.dst.contains(&VccLo)
        || ins.src.iter().chain(&ins.dst).any(|op| matches!(op, Opnd::ExecLo | Opnd::ExecHi | Opnd::VccHi))
    {
        return false;
    }
    let start = super::operand_fields::run_start(body, index);
    body[start..index].iter().rev().find(|op| op.dst.contains(&VccLo)).is_some_and(|op| op.mnemonic == "s_mul_i32")
}

// The guest builds a division seed from a scalar divisor through four VALU
// operations. Prove every lane actually produced the same value at the read.
fn uniform_reciprocal(body: &[Insn], index: usize) -> bool {
    let Some(start) = index.checked_sub(5) else {
        return false;
    };
    let [convert, scalar, reciprocal, multiply, to_integer, read] = &body[start..=index] else {
        return false;
    };
    use Opnd::{ConstInt, ExecHi, ExecLo, Literal, Sgpr, Vgpr};
    let ([lane @ Vgpr(_)], [divisor @ Sgpr(_)]) = (convert.dst.as_slice(), convert.src.as_slice()) else {
        return false;
    };
    if convert.mnemonic != "v_cvt_f32_u32"
        || scalar.mnemonic != "s_sub_i32"
        || scalar.src != [ConstInt(0), *divisor]
        || reciprocal.mnemonic != "v_rcp_iflag_f32"
        || reciprocal.src != [*lane]
        || multiply.mnemonic != "v_mul_legacy_f32"
        || multiply.src != [Literal(0x4f7ffffe), *lane]
        || to_integer.mnemonic != "v_cvt_u32_f32"
        || to_integer.src != [*lane]
        || read.src != [*lane]
        || [reciprocal, multiply, to_integer].iter().any(|op| op.dst != [*lane])
        || [convert, reciprocal, multiply, to_integer, read]
            .iter()
            .any(|op| !matches!(op.enc, Enc::Vop1 | Enc::Vop2) || op.aux.sdwa.is_some())
    {
        return false;
    }
    !body[..index].iter().any(|op| {
        let name = op.mnemonic.as_str();
        let full_exec = name == "s_mov_b64" && op.dst == [ExecLo] && op.src == [ConstInt(-1)];
        (!full_exec && (op.dst.contains(&ExecLo) || op.dst.contains(&ExecHi)))
            || name.starts_with("v_cmpx_")
            || name.contains("_saveexec_")
            || name.contains("_wrexec_")
            || (op.enc == Enc::Sopp
                && Emitter::branch_cond(op.op).is_some()
                && (convert.pc() + 1..=read.pc()).contains(&(op.pc() + 4 + op.aux.imm * 4)))
    })
}

fn signature(
    h: &mut String,
    name: &str,
    elements: &[SigElement],
    flat: &[u32],
    interp: Option<&InputInterp>,
    output_order: &[String],
) -> Result<(), String> {
    let _ = writeln!(h, "struct {name} {{");
    // A linked program declares its outputs in the pixel consumer's register
    // order, so DXC packs them where the consumer reads them. Field names keep
    // the signature index that the exports write.
    let mut ordered: Vec<_> = elements.iter().enumerate().collect();
    if !output_order.is_empty() {
        ordered.sort_by_cached_key(|(_, e)| {
            let name = semantic(e);
            output_order.iter().position(|s| s.eq_ignore_ascii_case(&name)).unwrap_or(usize::MAX)
        });
    }
    for (i, e) in ordered {
        if !(matches!(e.comp_type, 1..=3) || e.comp_type == 6 && name == "Vertex")
            || !(matches!(e.sysval, 0 | 1) || name == "Vertex" && e.sysval == 2)
            || e.mask == 0
            || e.mask > 15
            || !e.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(format!("unsupported mesh output signature element {e:?}"));
        }
        let sem = semantic(e);
        let modifier = interp.and_then(|mods| mods.get(&sem)).unwrap_or(
            if e.comp_type == 3 || e.comp_type == 6 && !flat.contains(&e.register) { "" } else { "nointerpolation" },
        );
        // A pixel consumer that pulls attributes declares them with the
        // TB_VERTEX_INPUT macro (nointerpolation on SM 6); mesh shaders are SM 6.
        let modifier = if modifier == "TB_VERTEX_INPUT" { "nointerpolation" } else { modifier };
        let _ = writeln!(h, "    {modifier} {} attr{i} : {sem};", sig_type(e).0);
    }
    if name == "Primitive" {
        h.push_str("    bool cull : SV_CullPrimitive;\n");
    }
    h.push_str("};\n");
    Ok(())
}

fn write_exports(
    em: &mut Emitter<'_>,
    field: &str,
    elements: &[SigElement],
    exports: &[Insn],
    registers: &[Param],
    first_param: i64,
) -> Result<(), String> {
    for (i, e) in elements.iter().enumerate() {
        let param = registers.iter().position(|p| p.registers().contains(&e.register)).filter(|_| e.sysval == 0);
        let target = match e.sysval {
            1 => 12,
            2 => 13,
            _ => first_param + i64::try_from(param.ok_or("unmapped mesh parameter")?).expect("a parameter index"),
        };
        let Some(export) = exports.iter().find(|ins| ins.aux.imm == target) else {
            // The program leaves the output unset; its value is undefined.
            let last = first_param + i64::try_from(registers.len()).expect("a few registers");
            if e.sysval == 0 && field == "vertex" && exports.iter().all(|ins| ins.aux.imm < last) {
                continue;
            }
            return Err(format!("missing mesh export for {}{} (target {target})", e.name, e.index));
        };
        if export.aux.imm2 & 1 != 0 {
            return Err(format!("unsupported packed mesh export {target}"));
        }
        let mut values = Vec::new();
        for ch in 0..4 {
            if e.mask & (1 << ch) == 0 {
                continue;
            }
            // A channel the program never exports has no defined value.
            let (ch, high) = match param {
                Some(p) => registers[p].channel(e.register, ch).ok_or("unmapped mesh parameter")?,
                None => (ch, None),
            };
            let op = if export.aux.mask & (1 << ch) == 0 {
                &Opnd::ConstInt(0)
            } else {
                export.src.get(ch).ok_or("missing mesh export operand")?
            };
            em.touch(op);
            let value = r(op)?;
            if let Some(high) = high {
                values.push(format!("f16tof32(({value} >> {}) & 0xffffu)", if high { 16 } else { 0 }));
                continue;
            }
            values.push(match e.comp_type {
                3 | 6 => format!("asfloat({value})"),
                2 => format!("asint({value})"),
                _ => value,
            });
        }
        em.line(&format!("result.{field}.attr{i} = {}({});", sig_type(e).0, values.join(", ")));
    }
    Ok(())
}

#[cfg(test)]
fn fssm_rows(rows: &[[u32; 5]]) -> Vec<u8> {
    let mut program = vec![0; 0x100];
    program[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    let offset = (program.len() - 16) as u64;
    program[0xe8..0xe8 + 8].copy_from_slice(&offset.to_le_bytes());
    program[0xf8..0xf8 + 4].copy_from_slice(&(rows.len() as u32).to_le_bytes());
    program.extend(rows.iter().flatten().copied().flat_map(u32::to_le_bytes));
    let size = (program.len() - 16) as u32;
    program[8..12].copy_from_slice(&size.to_le_bytes());
    program
}

#[cfg(test)]
pub(super) fn heap_extract(rows: &[[u32; 5]], flags: u32, isa: &[u8]) -> crate::ShaderExtract {
    crate::ShaderExtract {
        stage: crate::Stage::Mesh,
        shader_model: (6, 5),
        required_features: Some(1 << 25),
        entry: None,
        isa: isa.to_vec(),
        isa_data: isa.to_vec(),
        isa_offset_in_fssm: 0,
        isa_preamble: [0; 4],
        fssm: fssm_rows(rows),
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        psv_threads: None,
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        primitive_sig: Vec::new(),
        has_input_sig: false,
        has_output_sig: false,
        has_root_sig: true,
        has_psv0: false,
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        root_sig: Some(tuxbox_dxbc::rootsig::RootSig {
            version: 1,
            flags,
            params: Vec::new(),
            num_static_samplers: 0,
            static_samplers: Vec::new(),
        }),
    }
}

#[cfg(test)]
fn assert_class5_mesh_pointer() {
    let row = [5, 0, 1, 0, 0x0e];
    let ex = heap_extract(&[row], 0x400, &[]);
    assert_eq!(super::mesh_heap_base(&ex), Some(22));
    let mut compute = ex;
    compute.stage = crate::Stage::Compute;
    assert_eq!(super::mesh_heap_base(&compute), None);
    assert_eq!(super::mesh_heap_base(&heap_extract(&[row], 0, &[])), None);
    assert_eq!(super::mesh_heap_base(&heap_extract(&[row, row], 0x400, &[])), None);
    let wide = [5, 0, 2, 0, 0x0e];
    assert_eq!(super::mesh_heap_base(&heap_extract(&[wide], 0x400, &[])), None);
}

#[cfg(test)]
fn assert_class5_descriptor_load() {
    // s4 = s4 << 5; s[4:7] = s[22:23][s4]; s8 = buffer[s4][0].
    let words = [0x8f048504, 0xf408010b, 0x08000000, 0xf4200202, 0xfa000000];
    let isa: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let ex = heap_extract(&[[5, 0, 1, 0, 0x0e]], 0x400, &isa);
    let insns = disassemble(&ex.isa);
    assert_eq!(
        insns.iter().map(|ins| ins.mnemonic.as_str()).collect::<Vec<_>>(),
        vec!["s_lshl_b32", "s_load_dwordx4", "s_buffer_load_dword"]
    );
    let mut em = Emitter::new(&ex, insns.clone());
    em.resource_heap_base = super::mesh_heap_base(&ex);
    em.compute_heap = true;
    em.resolve_resources().unwrap();
    assert!(matches!(em.res.get(&1).map(Vec::as_slice), Some([super::Res::HeapLoad(4)])));
    assert!(matches!(em.res.get(&2).map(Vec::as_slice), Some([super::Res::HeapBuffer(4)])));
    for (idx, ins) in insns.iter().enumerate() {
        em.emit_insn(idx, ins, false, None).unwrap();
    }
    assert!(em.body.contains("s4 = tb_heap_index(s4 >> 5)"));
    let binds = |body: &str| body.matches("ResourceDescriptorHeap[s4]").count();
    assert_eq!(binds(&em.body), 1);
    em.emit_insn(2, &insns[2], false, None).unwrap();
    assert_eq!(binds(&em.body), 1, "unchanged s4 reuses the heap local");
    em.ws(&Opnd::Sgpr(4), "s4 + 1u").unwrap();
    em.emit_insn(2, &insns[2], false, None).unwrap();
    assert_eq!(binds(&em.body), 2, "a write of s4 binds the descriptor again");
    let mut open = true;
    em.end_guard(&mut open);
    em.emit_insn(2, &insns[2], false, None).unwrap();
    assert_eq!(binds(&em.body), 3, "a skipped guard binds the descriptor again");
    em.drop_heap_handles();
    em.emit_insn(2, &insns[2], false, None).unwrap();
    assert_eq!(binds(&em.body), 4, "a loop rebinds the descriptor");
    assert!(!em.body.contains("NonUniformResourceIndex"));
    let handles = em.heap_handle_decls();
    assert_eq!(handles.matches("ByteAddressBuffer").count(), 1);
    assert!(handles.contains("ByteAddressBuffer tb_heap_raw_4;"));
    let decls = em.resource_decls().unwrap();
    assert!(decls.contains("uint tb_heap_index(uint i) { return i; }"));
    assert!(!decls.contains("space32766"));
}

#[cfg(test)]
#[path = "../tests/hlsl/mesh.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/hlsl/mesh/output_budget_tests.rs"]
mod output_budget_tests;
