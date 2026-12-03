//! Lower the compiler's inline RDNA2 BVH64 and BVH32 ray-query loops to
//! native ray queries.
//!
//! The console compiler turns an HLSL `RayQuery` with one `Proceed()` and no
//! candidate shader code into one loop around `image_bvh64_intersect_ray` or
//! two `image_bvh_intersect_ray`s: a node stack, an instance-node branch that
//! transforms the ray, and a triangle test that either takes the first hit or
//! keeps the nearest. That loop is recognised by its structure, not by program,
//! and replaced by a single query instruction. The scene is the title's
//! acceleration structure the loop's descriptor names; it is read from the
//! runtime's private scene space, like `scarlett_rays`, which runs first and
//! keeps its programs.
mod bvh32;
use super::{Emitter, Enc, Insn, Opnd, ShaderExtract, Stage};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const MNEMONIC: &str = "tb_bvh64_ray_query";
pub(super) const ATTR_MNEMONIC: &str = "tb_bvh64_ray_attr";

/// Triangle facing the walk rejects, from the instance flags it builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CullMode {
    None,
    Back,
    Front,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum QueryKind {
    /// Stops at the first accepted triangle.
    FirstHit { committed_nodes: Vec<u8> },
    /// Keeps the nearest triangle and, if read, its barycentrics and facing.
    ClosestHit { bary_x: Option<u8>, bary_y: Option<u8>, front_face: Option<u8>, committed_nodes: Vec<u8> },
}

/// A committed-hit property the code after the walk loads from the hit's
/// instance or leaf node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum AttrKind {
    GeometryIndexShl8,
    InstanceIndex,
    PrimitiveIndex,
    InstanceID,
    InstanceContribution,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttrRead {
    pub(super) query_offset: usize,
    pub(super) kind: AttrKind,
    pub(super) dst: u8,
}

#[derive(Clone, Debug)]
pub(super) struct InlineQuery {
    pub(super) entry_offset: usize,
    /// The `s_and_b32` that masks the scene descriptor's address, and the SGPR
    /// holding that descriptor word there.
    pub(super) scene_capture_offset: usize,
    pub(super) scene_sgpr: u8,
    pub(super) origin: [u8; 3],
    pub(super) direction: [u8; 3],
    pub(super) tmax: u8,
    pub(super) tmin: Opnd,
    pub(super) kind: QueryKind,
    pub(super) cull_non_opaque: bool,
    /// Set by the walk when it gives up; the native query always completes.
    pub(super) incomplete: Option<u8>,
    pub(super) instance_mask: Opnd,
    pub(super) cull: CullMode,
    pub(super) attrs: BTreeSet<AttrKind>,
}

#[derive(Default)]
pub(super) struct Prepared {
    pub(super) queries: BTreeMap<usize, InlineQuery>,
    /// Capture instruction offset -> (scene SGPR, query offset) to resolve.
    pub(super) captures: BTreeMap<usize, Vec<(u8, usize)>>,
    /// Post-walk accessor pseudo-instructions by offset.
    pub(super) attrs: BTreeMap<usize, AttrRead>,
}

fn vg(o: &Opnd) -> Option<u8> {
    match *o {
        Opnd::Vgpr(v) => Some(v),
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
    }
}

fn sg(o: &Opnd) -> Option<u8> {
    match *o {
        Opnd::Sgpr(s) => Some(s),
        Opnd::Vgpr(_)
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
    }
}

fn branch_target(ins: &Insn) -> Option<usize> {
    if ins.mnemonic.starts_with("s_cbranch_") || ins.mnemonic == "s_branch" {
        let target = ins.offset.cast_signed() + 4 + isize::try_from(ins.aux.imm).expect("64-bit isize") * 4;
        usize::try_from(target).ok()
    } else {
        None
    }
}

/// Memory other than the walk's own node fetches and stack: a loop that has
/// it runs candidate code and is not a pure query.
fn is_external_mem(ins: &Insn) -> bool {
    [
        "image_sample",
        "image_load",
        "image_store",
        "image_atomic",
        "buffer_load",
        "buffer_store",
        "buffer_atomic",
        "s_load_",
        "s_buffer_load",
    ]
    .iter()
    .any(|p| ins.mnemonic.starts_with(p))
        || ins.mnemonic == "s_barrier"
}

fn has_or_imm(ins: &Insn, val: i64) -> bool {
    matches!(ins.mnemonic.as_str(), "v_or_b32" | "s_or_b32")
        && ins.src.iter().any(|o| *o == Opnd::ConstInt(val) || *o == Opnd::Literal(crate::rdna2::low_word(val)))
}

/// The instance inclusion mask, tested against word 0 of the instance node's
/// `flat_load_dwordx4` at +0x30 (bits 31:24 hold the D3D12 `InstanceMask`).
pub(super) fn extract_instance_mask(body: &[Insn], bvh_rel: usize) -> Option<Opnd> {
    let hdr_pos = (bvh_rel + 1..body.len().min(bvh_rel + 80)).find(|&i| body[i].mnemonic == "flat_load_dwordx4")?;
    let hdr0 = vg(body[hdr_pos].dst.first()?)?;
    // The instance-node branch: node type 6.
    let inst_branch = (hdr_pos + 1..body.len().min(hdr_pos + 60))
        .find(|&i| body[i].mnemonic == "v_cmpx_eq_u32" && body[i].src.first() == Some(&Opnd::ConstInt(6)))?;
    let mut shifted_mask_sgpr: Option<(u8, u8)> = None;
    for ins in &body[inst_branch + 1..body.len().min(inst_branch + 16)] {
        if ins.mnemonic == "s_lshl_b32"
            && matches!(ins.src.as_slice(), [Opnd::Sgpr(_), Opnd::ConstInt(24)])
            && let (Some(dst), Some(src)) = (ins.dst.first().and_then(sg), ins.src.first().and_then(sg))
        {
            shifted_mask_sgpr = Some((dst, src));
        }
        // One mask bit: `v_lshrrev_b32 dst, bit, hdr0`.
        if ins.mnemonic == "v_lshrrev_b32"
            && let [Opnd::ConstInt(bit), Opnd::Vgpr(v)] = ins.src.as_slice()
            && *v == hdr0
            && (24..=31).contains(bit)
        {
            return Some(Opnd::Literal(1u32 << (bit - 24)));
        }
        // The top two bits or any bit: `v_cmp_lt_u32 _, 0x3fffffff | 0x00ffffff, hdr0`.
        if ins.mnemonic == "v_cmp_lt_u32" {
            match ins.src.as_slice() {
                [Opnd::Literal(0x3fff_ffff), Opnd::Vgpr(v), ..] if *v == hdr0 => return Some(Opnd::Literal(0xC0)),
                [Opnd::Literal(0x00ff_ffff), Opnd::Vgpr(v), ..] if *v == hdr0 => return Some(Opnd::Literal(0xFF)),
                _ => {}
            }
        }
        if ins.mnemonic == "v_and_b32" {
            match ins.src.as_slice() {
                // A literal mask in bits 31:24.
                [Opnd::Literal(lit), Opnd::Vgpr(v)]
                    if *v == hdr0 && *lit & 0xff00_0000 != 0 && *lit & 0x00ff_ffff == 0 =>
                {
                    return Some(Opnd::Literal((lit >> 24) & 0xff));
                }
                // A dynamic mask shifted into place by `s_lshl_b32 tmp, m, 24`.
                [Opnd::Sgpr(s), Opnd::Vgpr(v)] if *v == hdr0 && shifted_mask_sgpr.is_some_and(|(tmp, _)| tmp == *s) => {
                    return shifted_mask_sgpr.map(|(_, m)| Opnd::Sgpr(m));
                }
                _ => {}
            }
        }
    }
    None
}

/// The static triangle-facing cull from the instance flags built in the loop.
pub(super) fn extract_cull_mode(body: &[Insn], bvh_rel: usize) -> Option<CullMode> {
    for i in (bvh_rel + 1)..body.len().saturating_sub(1) {
        let (ins, next) = (&body[i], &body[i + 1]);
        if ins.mnemonic == "v_mul_i32_i24"
            && next.mnemonic == "v_and_or_b32"
            && matches!(next.src.get(1), Some(Opnd::ConstInt(3)))
            && ins.dst.first() == next.src.first()
        {
            return match ins.src.first() {
                Some(Opnd::ConstInt(0)) => Some(CullMode::None),
                Some(Opnd::ConstInt(1)) => Some(CullMode::Back),
                Some(Opnd::ConstInt(-1)) => Some(CullMode::Front),
                _ => None,
            };
        }
    }
    None
}

pub(super) struct HitInfo {
    pub(super) tmin: Opnd,
    pub(super) kind: QueryKind,
    pub(super) cull_non_opaque: bool,
}

/// The triangle test after the intersection: `t = num * rcp(denom)` checked
/// against tMin and tMax, then either the first-hit state change or the
/// closest-hit commit block.
pub(super) fn extract_hit_info(body: &[Insn], bvh_rel: usize, bvh_dst: u8, tmax: u8) -> Option<HitInfo> {
    let denom = bvh_dst.checked_add(1)?;
    let rcp_pos = (bvh_rel + 1..body.len())
        .find(|&i| body[i].mnemonic == "v_rcp_f32" && body[i].src.first() == Some(&Opnd::Vgpr(denom)))?;
    let rcp_reg = vg(body[rcp_pos].dst.first()?)?;
    let product_of = |ins: &Insn, x: u8| {
        matches!(ins.mnemonic.as_str(), "v_mul_legacy_f32" | "v_mul_f32")
            && matches!(ins.src.as_slice(), [Opnd::Vgpr(a), Opnd::Vgpr(b)] if (*a == rcp_reg && *b == x) || (*a == x && *b == rcp_reg))
    };
    let mul_pos = (rcp_pos + 1..body.len().min(rcp_pos + 12)).find(|&i| product_of(&body[i], bvh_dst))?;
    let t_reg = vg(body[mul_pos].dst.first()?)?;
    let window = &body[mul_pos + 1..body.len().min(mul_pos + 28)];

    let mut tmin = None;
    let mut saw_tmax_cmp = false;
    let mut first_hit_pos = None;
    let mut closest_exec_pos = None;
    for (rel, ins) in window.iter().enumerate() {
        if ins.mnemonic == "v_cmp_gt_f32" && ins.src.get(1) == Some(&Opnd::Vgpr(t_reg)) {
            tmin = ins.src.first().copied();
        } else if ins.mnemonic == "v_cmp_lt_f32" && ins.src.first() == Some(&Opnd::Vgpr(t_reg)) {
            tmin = ins.src.get(1).copied();
        } else if ins.mnemonic == "v_cmp_ge_f32"
            && ins.src.first() == Some(&Opnd::Vgpr(t_reg))
            && ins.src.get(1) == Some(&Opnd::Vgpr(tmax))
        {
            saw_tmax_cmp = true;
        } else if ins.mnemonic == "v_cndmask_b32"
            && matches!(ins.src.as_slice(), [Opnd::ConstInt(0), Opnd::ConstInt(3), ..])
        {
            first_hit_pos = Some(rel);
            break;
        } else if matches!(ins.mnemonic.as_str(), "s_and_saveexec_b32" | "s_and_saveexec_b64") {
            closest_exec_pos = Some(rel);
            break;
        }
    }
    let tmin = tmin?;
    if !saw_tmax_cmp {
        return None;
    }

    if let Some(state_pos) = first_hit_pos {
        // The walk's state becomes "done" (3); tMax and the committed node follow.
        let mut committed_node = None;
        let mut updated_tmax = false;
        for ins in &window[state_pos + 1..window.len().min(state_pos + 6)] {
            if ins.mnemonic != "v_cndmask_b32" {
                break;
            }
            let dst = vg(ins.dst.first()?)?;
            if dst == tmax && ins.src.first() == Some(&Opnd::Vgpr(t_reg)) && ins.src.get(1) == Some(&Opnd::Vgpr(tmax)) {
                updated_tmax = true;
            } else if ins.src.get(1) == Some(&Opnd::Vgpr(dst)) && dst != tmax {
                committed_node = Some(dst);
            }
        }
        if !updated_tmax {
            return None;
        }
        return Some(HitInfo {
            tmin,
            kind: QueryKind::FirstHit { committed_nodes: vec![committed_node?] },
            cull_non_opaque: false,
        });
    }

    // The closest-hit commit block runs from `s_and_saveexec` to the EXEC restore.
    let exec_pos = closest_exec_pos?;
    let commit = &body[mul_pos + 1 + exec_pos + 1..body.len().min(mul_pos + 1 + exec_pos + 48)];
    let (bary_src_x, bary_src_y) = (bvh_dst.checked_add(2)?, bvh_dst.checked_add(3)?);
    let (mut bary_x, mut bary_y, mut front_face) = (None, None, None);
    let mut updated_tmax = false;
    let mut cull_non_opaque = false;
    let mut nodes: Vec<u8> = Vec::new();
    for ins in commit {
        if matches!(ins.mnemonic.as_str(), "s_mov_b32" | "s_mov_b64") && ins.dst.first() == Some(&Opnd::ExecLo) {
            if updated_tmax {
                break;
            }
            continue;
        }
        if ins.mnemonic == "v_cmpx_ne_u32" && ins.src.first() == Some(&Opnd::ConstInt(1)) {
            cull_non_opaque = true;
            continue;
        }
        if matches!(ins.mnemonic.as_str(), "v_mul_legacy_f32" | "v_mul_f32") {
            let dst = vg(ins.dst.first()?)?;
            if product_of(ins, bary_src_x) {
                bary_x = Some(dst);
            } else if product_of(ins, bary_src_y) {
                bary_y = Some(dst);
            }
        } else if ins.mnemonic == "v_xor_b32" {
            if let Some(dst) = ins.dst.first().and_then(vg) {
                front_face = Some(dst);
            }
        } else if ins.mnemonic == "v_mov_b32"
            && let (Some(dst), Some(src)) = (ins.dst.first().and_then(vg), ins.src.first().and_then(vg))
        {
            if dst == tmax && src == t_reg {
                updated_tmax = true;
            } else if dst != tmax
                    && (cull_non_opaque || nodes.len() < 2)
                    // With an opacity test, only moves after it commit.
                    && (!cull_non_opaque || updated_tmax || bary_x.is_some() || front_face.is_some())
                    && !nodes.contains(&dst)
            {
                nodes.push(dst);
            }
        }
    }
    if !updated_tmax || nodes.is_empty() {
        return None;
    }
    Some(HitInfo {
        tmin,
        kind: QueryKind::ClosestHit { bary_x, bary_y, front_face, committed_nodes: nodes },
        cull_non_opaque,
    })
}

/// The register the walk sets to all ones when it gives up.
fn extract_incomplete_reg(body: &[Insn], bvh_rel: usize) -> Option<u8> {
    body[..bvh_rel]
        .iter()
        .find(|ins| {
            ins.mnemonic == "v_cndmask_b32" && matches!(ins.src.as_slice(), [Opnd::ConstInt(0), Opnd::ConstInt(-1), ..])
        })
        .and_then(|ins| vg(ins.dst.first()?))
}

pub(super) struct PreLoopSetup {
    pub(super) capture_offset: usize,
    pub(super) scene_sgpr: u8,
    /// The scene header's root-node load and the store seeding the stack.
    pub(super) dead_offsets: Vec<usize>,
}

/// Before the loop: `s_and_b32 lo, scene, 0xffffff00`, `s_or_b32 hdr, lo, 48`,
/// `v_mov_b32 v, hdr` and the `flat_load_dword` of the scene's root node, then
/// the `ds_write_b32` that seeds the stack.
pub(super) fn find_preloop_setup(ops: &[Insn], setup_end_idx: usize) -> Option<PreLoopSetup> {
    let start = setup_end_idx.saturating_sub(140);
    let or_idx = (start..setup_end_idx).rev().find(|&i| {
        ops[i].mnemonic == "s_or_b32" && matches!(ops[i].src.as_slice(), [Opnd::Sgpr(_), Opnd::ConstInt(48)])
    })?;
    let s_lo = sg(ops[or_idx].src.first()?)?;
    let s_hdr = sg(ops[or_idx].dst.first()?)?;
    // The mask may be hoisted well above the header address.
    let and_idx = (0..or_idx).rev().find(|&i| {
        ops[i].mnemonic == "s_and_b32"
            && ops[i].dst.first() == Some(&Opnd::Sgpr(s_lo))
            && matches!(ops[i].src.as_slice(), [Opnd::Sgpr(_), Opnd::Literal(0xffff_ff00)])
    })?;
    let scene_sgpr = sg(ops[and_idx].src.first()?)?;
    let mov_idx = (or_idx + 1..setup_end_idx)
        .find(|&i| ops[i].mnemonic == "v_mov_b32" && ops[i].src.first() == Some(&Opnd::Sgpr(s_hdr)))?;
    let v_addr = vg(ops[mov_idx].dst.first()?)?;
    let flat_idx = (mov_idx + 1..setup_end_idx)
        .find(|&i| ops[i].mnemonic == "flat_load_dword" && ops[i].src.first() == Some(&Opnd::Vgpr(v_addr)))?;
    let mut dead_offsets = vec![ops[flat_idx].offset];
    if let Some(ds_idx) = (or_idx + 1..setup_end_idx).rev().find(|&i| ops[i].mnemonic == "ds_write_b32") {
        dead_offsets.push(ops[ds_idx].offset);
    }
    Some(PreLoopSetup { capture_offset: ops[and_idx].offset, scene_sgpr, dead_offsets })
}

pub(super) enum PostFlatEdit {
    Nop(usize),
    Attr(usize, AttrRead),
}

/// The compiler's `Committed*()` accessors after the walk, each one or two
/// `flat_load_dword`s from the committed node:
/// - `CommittedGeometryIndex()`: `| 60`, load (dropped), `| 48`, load, `>> 8`
/// - `CommittedPrimitiveIndex()`: `| 60`, load (dropped), `v_lshl_add_u32 _, 2, 52`, load
/// - `CommittedInstanceContributionToHitGroupIndex()`: `| 52`, load
/// - `CommittedInstanceID()`: `| 48`, load
/// - `CommittedInstanceIndex()`: `| 112`, load
///
/// Only the loads are replaced, so interleaved code and offsets stay.
pub(super) fn find_postloop_attrs(
    ops: &[Insn],
    after_loop: usize,
    max_limit: usize,
    query_offset: usize,
) -> Vec<PostFlatEdit> {
    let limit = ops.len().min(after_loop + 260).min(max_limit);
    let mut out = Vec::new();
    let mut consumed: BTreeSet<usize> = BTreeSet::new();
    let attr = |kind, dst| AttrRead { query_offset, kind, dst };
    for k in after_loop..limit {
        if matches!(ops[k].mnemonic.as_str(), "image_bvh64_intersect_ray" | "image_bvh_intersect_ray" | "s_endpgm") {
            break;
        }
        if consumed.contains(&k) || ops[k].mnemonic != "flat_load_dword" {
            continue;
        }
        let Some(dst) = ops[k].dst.first().and_then(vg) else { continue };
        let prev = &ops[after_loop.max(k.saturating_sub(14))..k];
        if prev.iter().any(|o| has_or_imm(o, 60)) {
            let Some(k2) = (k + 1..limit.min(k + 24)).find(|&j| ops[j].mnemonic == "flat_load_dword") else { continue };
            let Some(dst2) = ops[k2].dst.first().and_then(vg) else { continue };
            let mid = &ops[k + 1..k2];
            let has_48 = mid.iter().any(|o| has_or_imm(o, 48));
            let has_52_prim = prev.iter().chain(mid).any(|o| {
                o.mnemonic == "v_lshl_add_u32" && matches!(o.src.as_slice(), [_, Opnd::ConstInt(2), Opnd::ConstInt(52)])
            }) || mid
                .iter()
                .any(|o| o.mnemonic == "v_cndmask_b32" && o.src.first() == Some(&Opnd::ConstInt(52)));
            let has_shr8 = (k2 + 1..limit.min(k2 + 5)).any(|j| {
                ops[j].mnemonic == "v_lshrrev_b32"
                    && matches!(ops[j].src.as_slice(), [Opnd::ConstInt(8), Opnd::Vgpr(v)] if *v == dst2)
            });
            let kind = if has_48 && has_shr8 {
                AttrKind::GeometryIndexShl8
            } else if has_52_prim {
                AttrKind::PrimitiveIndex
            } else {
                continue;
            };
            out.push(PostFlatEdit::Nop(k));
            out.push(PostFlatEdit::Attr(k2, attr(kind, dst2)));
            consumed.extend([k, k2]);
        } else if let Some(kind) =
            [(52, AttrKind::InstanceContribution), (48, AttrKind::InstanceID), (112, AttrKind::InstanceIndex)]
                .into_iter()
                .find_map(|(imm, kind)| prev.iter().any(|o| has_or_imm(o, imm)).then_some(kind))
        {
            out.push(PostFlatEdit::Attr(k, attr(kind, dst)));
            consumed.insert(k);
        }
    }
    out
}

struct Planned {
    head_idx: usize,
    back_idx: usize,
    query: InlineQuery,
    dead_offsets: Vec<usize>,
    root_loads: Vec<usize>,
    post_attrs: Vec<PostFlatEdit>,
}

/// One BVH64 walk: the innermost `s_cbranch_scc1` loop around a single
/// `image_bvh64_intersect_ray`, with no other memory traffic.
fn plan_bvh64(ops: &[Insn], back_edges: &[(usize, usize)], bvh_idx: usize, planned: &[Planned]) -> Option<Planned> {
    let bvh = &ops[bvh_idx];
    let &(head_idx, back_idx) =
        back_edges.iter().filter(|&&(h, b)| h < bvh_idx && bvh_idx < b).min_by_key(|&&(h, b)| b - h)?;
    if planned.iter().any(|p| head_idx <= p.back_idx && p.head_idx <= back_idx) {
        return None;
    }
    let body = &ops[head_idx..=back_idx];
    if body.iter().filter(|o| o.mnemonic == "image_bvh64_intersect_ray").count() != 1
        || body.iter().any(is_external_mem)
    {
        return None;
    }
    let bvh_dst = bvh.dst.first().and_then(vg)?;
    let reg = |i: usize| bvh.src.get(i).and_then(vg);
    let tmax = reg(2)?;
    let origin = [reg(3)?, reg(4)?, reg(5)?];
    let direction = [reg(6)?, reg(7)?, reg(8)?];
    let bvh_rel = bvh_idx - head_idx;
    let instance_mask = extract_instance_mask(body, bvh_rel)?;
    let cull = extract_cull_mode(body, bvh_rel)?;
    let incomplete = extract_incomplete_reg(body, bvh_rel);

    // Branches from outside may only enter at the top of the walk, all at one place.
    let (lo_off, hi_off) = (ops[head_idx].offset, ops[back_idx].offset);
    let entry_limit = ops[(head_idx + 3).min(back_idx)].offset;
    let mut incoming: Vec<(usize, usize)> = Vec::new();
    for (i, ins) in ops.iter().enumerate() {
        if (head_idx..=back_idx).contains(&i) {
            continue;
        }
        if let Some(t) = branch_target(ins).filter(|t| (lo_off..=hi_off).contains(t)) {
            if t > entry_limit {
                return None;
            }
            incoming.push((i, t));
        }
    }
    let entry_offset = match incoming.first() {
        Some(&(_, first)) if incoming.iter().any(|&(_, t)| t != first) => return None,
        Some(&(_, first)) => first,
        None => lo_off,
    };
    let setup_end = match incoming.as_slice() {
        [(i, _)] if ops[*i].mnemonic == "s_branch" => *i,
        _ => head_idx,
    };
    let setup = find_preloop_setup(ops, setup_end)?;
    let hit = extract_hit_info(body, bvh_rel, bvh_dst, tmax)?;
    Some(Planned {
        head_idx,
        back_idx,
        query: InlineQuery {
            entry_offset,
            scene_capture_offset: setup.capture_offset,
            scene_sgpr: setup.scene_sgpr,
            origin,
            direction,
            tmax,
            tmin: hit.tmin,
            kind: hit.kind,
            cull_non_opaque: hit.cull_non_opaque,
            incomplete,
            instance_mask,
            cull,
            attrs: BTreeSet::new(),
        },
        dead_offsets: setup.dead_offsets,
        root_loads: Vec::new(),
        post_attrs: Vec::new(),
    })
}

fn nop(op: &mut Insn) {
    op.dwords = 1;
    op.enc = Enc::Sopp;
    op.op = 0;
    op.mnemonic = "s_nop".into();
    op.src = Vec::new();
    op.dst = Vec::new();
    op.aux = Default::default();
    op.raw = vec![0xbf80_0000];
}

/// Replaces each recognised walk with one query instruction and each
/// committed-hit accessor after it with an attribute read.
pub(super) fn prepare(ex: &ShaderExtract, ops: &mut Vec<Insn>) -> Prepared {
    let mut prepared = Prepared::default();
    if ex.stage != Stage::Compute
        || !ex.resources.iter().any(|r| r.res_type == 4)
        || !ops.iter().any(|op| matches!(op.mnemonic.as_str(), "image_bvh64_intersect_ray" | "image_bvh_intersect_ray"))
    {
        return prepared;
    }
    let back_edges: Vec<(usize, usize)> = ops
        .iter()
        .enumerate()
        .filter(|(_, ins)| ins.mnemonic == "s_cbranch_scc1")
        .filter_map(|(idx, ins)| {
            let target = branch_target(ins).filter(|&t| t < ins.offset)?;
            Some((ops.iter().position(|o| o.offset == target)?, idx))
        })
        .collect();
    let mut planned: Vec<Planned> = Vec::new();
    for bvh_idx in (0..ops.len()).filter(|&i| ops[i].mnemonic == "image_bvh64_intersect_ray") {
        if let Some(p) = plan_bvh64(ops, &back_edges, bvh_idx, &planned) {
            planned.push(p);
        }
    }
    planned.extend(bvh32::plan(ops, &planned));
    if planned.is_empty() {
        return prepared;
    }

    // Each walk's accessors follow it, or follow the forward branch it ends
    // with. A scan stops at the next walk or epilogue and never claims a block
    // that two walks share.
    let post_starts: Vec<usize> = planned
        .iter()
        .map(|p| {
            ops.get(p.back_idx + 1)
                .filter(|ins| ins.mnemonic == "s_branch")
                .and_then(branch_target)
                .and_then(|t| ops.iter().position(|o| o.offset == t))
                .filter(|&ti| ti > p.back_idx + 1)
                .unwrap_or(p.back_idx + 1)
        })
        .collect();
    let mut target_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &s in &post_starts {
        *target_counts.entry(s).or_default() += 1;
    }
    let barriers: BTreeSet<usize> = planned.iter().map(|p| p.head_idx).chain(post_starts.iter().copied()).collect();
    let all_dead: BTreeSet<usize> = planned.iter().flat_map(|p| p.dead_offsets.iter().copied()).collect();
    let mut claimed: BTreeSet<usize> = BTreeSet::new();
    for (p, &start) in planned.iter_mut().zip(&post_starts) {
        let scan_start = if target_counts[&start] == 1 { start } else { p.back_idx + 1 };
        let max_limit = barriers.range((scan_start + 1)..).next().copied().unwrap_or(ops.len());
        p.post_attrs = find_postloop_attrs(ops, scan_start, max_limit, p.query.entry_offset)
            .into_iter()
            .filter(|e| {
                let (PostFlatEdit::Nop(i) | PostFlatEdit::Attr(i, _)) = *e;
                !all_dead.contains(&ops[i].offset) && claimed.insert(i)
            })
            .collect();
        p.query.attrs = p
            .post_attrs
            .iter()
            .filter_map(|e| if let PostFlatEdit::Attr(_, a) = e { Some(a.kind) } else { None })
            .collect();
    }

    // Accessor edits keep indices; splice the walks back to front.
    for p in &planned {
        for e in &p.post_attrs {
            match *e {
                PostFlatEdit::Nop(idx) => nop(&mut ops[idx]),
                PostFlatEdit::Attr(idx, attr) => {
                    let op = &mut ops[idx];
                    op.dwords = 1;
                    op.enc = Enc::Vop1;
                    op.op = 0;
                    op.mnemonic = ATTR_MNEMONIC.into();
                    op.src = Vec::new();
                    op.dst = vec![Opnd::Vgpr(attr.dst)];
                    op.aux = Default::default();
                    op.raw = vec![0x7e00_0080];
                    prepared.attrs.insert(op.offset, attr);
                }
            }
        }
    }
    let mut dead_offsets: BTreeSet<usize> = BTreeSet::new();
    let mut root_loads: BTreeSet<usize> = BTreeSet::new();
    planned.sort_by_key(|p| p.head_idx);
    for p in planned.into_iter().rev() {
        dead_offsets.extend(p.dead_offsets);
        root_loads.extend(p.root_loads);
        let q = p.query;
        let mut src: Vec<Opnd> = q.origin.iter().chain(&q.direction).chain([&q.tmax]).map(|&r| Opnd::Vgpr(r)).collect();
        src.extend([q.tmin, q.instance_mask].into_iter().filter(|o| matches!(o, Opnd::Vgpr(_) | Opnd::Sgpr(_))));
        let mut dst = vec![Opnd::Vgpr(q.tmax)];
        match &q.kind {
            QueryKind::FirstHit { committed_nodes } => dst.extend(committed_nodes.iter().map(|&n| Opnd::Vgpr(n))),
            QueryKind::ClosestHit { bary_x, bary_y, front_face, committed_nodes } => dst.extend(
                [*bary_x, *bary_y, *front_face]
                    .into_iter()
                    .flatten()
                    .chain(committed_nodes.iter().copied())
                    .map(Opnd::Vgpr),
            ),
        }
        dst.extend(q.incomplete.map(Opnd::Vgpr));
        let mut pseudo = ops[p.head_idx].clone();
        pseudo.offset = q.entry_offset;
        pseudo.dwords = 1;
        pseudo.enc = Enc::Vop1;
        pseudo.op = 0;
        pseudo.mnemonic = MNEMONIC.into();
        pseudo.src = src;
        pseudo.dst = dst;
        pseudo.aux = Default::default();
        pseudo.raw = vec![0x7e00_0080];
        ops.splice(p.head_idx..=p.back_idx, std::iter::once(pseudo));
        prepared.captures.entry(q.scene_capture_offset).or_default().push((q.scene_sgpr, q.entry_offset));
        prepared.queries.insert(q.entry_offset, q);
    }
    for op in ops.iter_mut() {
        if root_loads.contains(&op.offset) {
            let dst_reg = match op.dst.first() {
                Some(Opnd::Sgpr(r)) if *r <= 105 => u32::from(*r),
                _ => 0,
            };
            op.dwords = 1;
            op.enc = Enc::Sop1;
            op.op = 3;
            op.mnemonic = "s_mov_b32".into();
            op.src = vec![Opnd::ConstInt(1)];
            op.aux = Default::default();
            op.raw = vec![0xbe80_0381 | (dst_reg << 16)];
        }
    }
    ops.retain(|op| !dead_offsets.contains(&op.offset));
    prepared
}

/// The scene a captured descriptor names: the title acceleration structure at
/// that table slot, as a register of the runtime's private scene space.
pub(super) fn resolve_scene(em: &Emitter<'_>, table: u8, offset: u32, query: usize) -> Result<usize, String> {
    let (kind, register, space) = em.table_binding_space(table, offset, 32)?;
    if kind.is_some_and(|k| k != 0) {
        return Err(format!("ray query at {query:#x}: s{table} + {offset:#x} is not an SRV ({kind:?})"));
    }
    super::scarlett_rays::scene_index(em.ex, space, register).ok_or_else(|| {
        format!("ray query at {query:#x}: t{register} space{space} is not a title acceleration structure")
    })
}

fn operand_expr(em: &mut Emitter<'_>, o: Opnd) -> Result<String, String> {
    match o {
        Opnd::ConstInt(0) => Ok("0.0".into()),
        Opnd::ConstF32(f) => Ok(format!("{f:?}")),
        Opnd::Literal(bits) => Ok(format!("asfloat({bits:#x}u)")),
        Opnd::Vgpr(v) => {
            em.touch(&o);
            Ok(format!("asfloat(v{v})"))
        }
        Opnd::Sgpr(s) => {
            em.touch(&o);
            Ok(format!("asfloat(s{s})"))
        }
        other @ (Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecLo
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_)) => Err(format!("unsupported ray query TMin operand {other:?}")),
    }
}

fn mask_expr(em: &mut Emitter<'_>, mask: Opnd) -> Result<String, String> {
    match mask {
        Opnd::Literal(m) => Ok(format!("{m:#x}u")),
        Opnd::Sgpr(s) => {
            em.touch(&mask);
            Ok(format!("(s{s} & 0xffu)"))
        }
        other @ (Opnd::Vgpr(_)
        | Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecLo
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_)) => Err(format!("unsupported ray query instance mask operand {other:?}")),
    }
}

fn attr_var(query_offset: usize, kind: AttrKind) -> String {
    let suffix = match kind {
        AttrKind::GeometryIndexShl8 => "geom",
        AttrKind::InstanceIndex => "inst",
        AttrKind::PrimitiveIndex => "prim",
        AttrKind::InstanceID => "instid",
        AttrKind::InstanceContribution => "instct",
    };
    format!("tb_rq_{suffix}_{query_offset:x}")
}

pub(super) fn emit_attr(em: &mut Emitter<'_>, ins: &Insn) -> Result<(), String> {
    let attr = *em
        .ray_query_attrs
        .get(&ins.offset)
        .ok_or_else(|| format!("missing ray query attribute at {:#x}", ins.offset))?;
    em.touch(&Opnd::Vgpr(attr.dst));
    let var = attr_var(attr.query_offset, attr.kind);
    em.regs.insert(var.clone());
    let value = if attr.kind == AttrKind::GeometryIndexShl8 { format!("({var} << 8u)") } else { var };
    em.line(&format!("if (exec_lo & 1u) v{} = {value};", attr.dst));
    Ok(())
}

pub(super) fn emit(em: &mut Emitter<'_>, ins: &Insn) -> Result<(), String> {
    let q =
        em.ray_queries.get(&ins.offset).cloned().ok_or_else(|| format!("missing ray query at {:#x}", ins.offset))?;
    let scene = *em
        .ray_query_scenes
        .get(&ins.offset)
        .ok_or_else(|| format!("ray query at {:#x}: unresolved scene", ins.offset))?;
    let id = em.tmp;
    em.tmp += 1;
    for &op in ins.src.iter().chain(&ins.dst) {
        em.touch(&op);
    }
    for &kind in &q.attrs {
        em.regs.insert(attr_var(q.entry_offset, kind));
    }
    let tmin = operand_expr(em, q.tmin)?;
    let mask = mask_expr(em, q.instance_mask)?;
    let mut flags = vec![
        "RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES",
        if q.cull_non_opaque { "RAY_FLAG_CULL_NON_OPAQUE" } else { "RAY_FLAG_FORCE_OPAQUE" },
    ];
    if matches!(q.kind, QueryKind::FirstHit { .. }) {
        flags.push("RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH");
    }
    match q.cull {
        CullMode::None => {}
        CullMode::Back => flags.push("RAY_FLAG_CULL_BACK_FACING_TRIANGLES"),
        CullMode::Front => flags.push("RAY_FLAG_CULL_FRONT_FACING_TRIANGLES"),
    }
    let [ox, oy, oz] = q.origin;
    let [dx, dy, dz] = q.direction;
    let tmax = q.tmax;
    let rq = format!("tb_rq{id}");
    em.line("if (exec_lo & 1u) {");
    if let Some(inc) = q.incomplete {
        em.line(&format!("    v{inc} = 0u;"));
    }
    em.line(&format!("    float tb_tmin{id} = max(0.0, {tmin});"));
    em.line(&format!("    float tb_tmax{id} = asfloat(v{tmax});"));
    em.line(&format!("    if (tb_tmax{id} > tb_tmin{id}) {{"));
    em.line(&format!(
        "        RayDesc tb_rd{id} = {{asfloat(uint3(v{ox}, v{oy}, v{oz})), tb_tmin{id}, asfloat(uint3(v{dx}, v{dy}, v{dz})), tb_tmax{id}}};"
    ));
    em.line(&format!("        RayQuery<{}> {rq};", flags.join(" | ")));
    em.line(&format!("        {rq}.TraceRayInline(tbScarlettScene{scene}, RAY_FLAG_NONE, {mask}, tb_rd{id});"));
    // A valid structure ends on its own. A corrupt or stale one can keep
    // yielding candidates; Abort() ends it with what is committed so far.
    em.line(&format!("        uint tb_rqg{id} = 0u;"));
    em.line(&format!("        while ({rq}.Proceed()) {{ if (++tb_rqg{id} >= 65536u) {rq}.Abort(); }}"));
    em.line(&format!("        if ({rq}.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {{"));
    em.line(&format!("            v{tmax} = asuint({rq}.CommittedRayT());"));
    let nodes = match &q.kind {
        QueryKind::FirstHit { committed_nodes } => committed_nodes,
        QueryKind::ClosestHit { bary_x, bary_y, front_face, committed_nodes } => {
            if bary_x.is_some() || bary_y.is_some() {
                em.line(&format!("            float2 tb_bary{id} = {rq}.CommittedTriangleBarycentrics();"));
            }
            if let Some(bx) = bary_x {
                em.line(&format!("            v{bx} = asuint(tb_bary{id}.x);"));
            }
            if let Some(by) = bary_y {
                em.line(&format!("            v{by} = asuint(tb_bary{id}.y);"));
            }
            if let Some(ff) = front_face {
                em.line(&format!("            v{ff} = {rq}.CommittedTriangleFrontFace() ? 254u : 255u;"));
            }
            committed_nodes
        }
    };
    for &n in nodes {
        em.line(&format!("            v{n} = 1u;"));
    }
    for &kind in &q.attrs {
        let call = match kind {
            AttrKind::GeometryIndexShl8 => "CommittedGeometryIndex",
            AttrKind::InstanceIndex => "CommittedInstanceIndex",
            AttrKind::PrimitiveIndex => "CommittedPrimitiveIndex",
            AttrKind::InstanceID => "CommittedInstanceID",
            AttrKind::InstanceContribution => "CommittedInstanceContributionToHitGroupIndex",
        };
        em.line(&format!("            {} = {rq}.{call}();", attr_var(q.entry_offset, kind)));
    }
    em.line("        }");
    em.line("    }");
    em.line("}");
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/hlsl/ray_query.rs"]
mod tests;
