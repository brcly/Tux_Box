//! The BVH32 form of the walk, for scenes the compiler reads through scalar
//! loads.
//!
//! One loop holds two `image_bvh_intersect_ray`s, the top-level step and the
//! bottom-level step, and closes with several backward `s_cbranch_scc0`s to
//! one head. Before it the scene header is read with `s_load_dword` from
//! `((descriptor >> 8) << 8) | 0x30`, and the instance header inside it with
//! `s_load_dwordx4`. The loop is replaced like the BVH64 walk; the header's
//! root-node load becomes a constant valid node so the code that guards the
//! walk on an empty scene still runs the query.
use super::{CullMode, HitInfo, InlineQuery, Planned, QueryKind, branch_target, sg, vg};
use super::{Insn, Opnd};
use std::collections::{BTreeMap, BTreeSet};

/// Memory other than the walk's node fetches, stack and scalar header loads.
fn is_external_mem(ins: &Insn) -> bool {
    [
        "image_sample",
        "image_load",
        "image_store",
        "image_atomic",
        "buffer_load",
        "buffer_store",
        "buffer_atomic",
        "s_buffer_load",
    ]
    .iter()
    .any(|p| ins.mnemonic.starts_with(p))
        || ins.mnemonic == "s_barrier"
}

/// The instance inclusion mask, tested against word 0 of the instance header
/// the walk reads with `s_load_dwordx4 hdr, addr, 0` between the two steps.
pub(super) fn extract_instance_mask(body: &[Insn], tlas_rel: usize, blas_rel: usize) -> Option<Opnd> {
    let hdr_pos = (tlas_rel + 1..blas_rel.min(tlas_rel + 140))
        .find(|&i| body[i].mnemonic == "s_load_dwordx4" && body[i].aux.imm == 0)?;
    let hdr0 = sg(body[hdr_pos].dst.first()?)?;
    let scan = |window: &[Insn]| -> Option<Opnd> {
        let mut top_bits: Option<u8> = None;
        let mut one_bit: Option<(u8, u32)> = None;
        let mut shifted_mask: Option<(u8, u8)> = None;
        for ins in window {
            let src = ins.src.as_slice();
            match ins.mnemonic.as_str() {
                // `s_brev_b32 c, -4` is 0x3fffffff: `c < hdr0` tests the top two bits.
                "s_brev_b32" if src.first() == Some(&Opnd::ConstInt(-4)) => top_bits = ins.dst.first().and_then(sg),
                "s_lshl_b32" => {
                    if let ([Opnd::Sgpr(m), Opnd::ConstInt(24)], Some(dst)) = (src, ins.dst.first().and_then(sg)) {
                        shifted_mask = Some((dst, *m));
                    }
                }
                "s_cmp_lt_u32" => match src {
                    [Opnd::Sgpr(c), Opnd::Sgpr(h)] if top_bits == Some(*c) && *h == hdr0 => {
                        return Some(Opnd::Literal(0xC0));
                    }
                    [Opnd::Literal(0x00ff_ffff), Opnd::Sgpr(h)] if *h == hdr0 => return Some(Opnd::Literal(0xFF)),
                    _ => {}
                },
                "s_cmp_gt_u32" if matches!(src, [Opnd::Sgpr(h), Opnd::Literal(0x00ff_ffff)] if *h == hdr0) => {
                    return Some(Opnd::Literal(0xFF));
                }
                "s_cmp_lt_i32" if matches!(src, [Opnd::Sgpr(h), Opnd::ConstInt(0)] if *h == hdr0) => {
                    return Some(Opnd::Literal(0x80));
                }
                "s_lshr_b32" => {
                    if let ([Opnd::Sgpr(h), Opnd::ConstInt(bit)], Some(dst)) = (src, ins.dst.first().and_then(sg))
                        && *h == hdr0
                        && (24..=31).contains(bit)
                    {
                        one_bit = Some((dst, 1u32 << (bit - 24)));
                    }
                }
                "s_and_b32" => match src {
                    // A literal mask in bits 31:24.
                    [Opnd::Sgpr(h), Opnd::Literal(lit)]
                        if *h == hdr0 && lit & 0xff00_0000 != 0 && lit & 0x00ff_ffff == 0 =>
                    {
                        return Some(Opnd::Literal((lit >> 24) & 0xff));
                    }
                    // One mask bit: `s_lshr_b32 t, hdr0, bit` then `t & 1`.
                    [Opnd::Sgpr(t), Opnd::ConstInt(1)] | [Opnd::ConstInt(1), Opnd::Sgpr(t)]
                        if one_bit.is_some_and(|(b, _)| b == *t) =>
                    {
                        return one_bit.map(|(_, m)| Opnd::Literal(m));
                    }
                    // A dynamic mask shifted into place by `s_lshl_b32 tmp, m, 24`.
                    [Opnd::Sgpr(a), Opnd::Sgpr(b)] => {
                        if let Some((tmp, m)) = shifted_mask
                            && ((*a == hdr0 && *b == tmp) || (*a == tmp && *b == hdr0))
                        {
                            return Some(Opnd::Sgpr(m));
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        None
    };
    // The test follows the load, or the instance-node branch
    // (`s_andn2_b32 vcc, ...; s_cbranch_vccnz`) after it, or comes later still.
    if let Some(mask) = scan(&body[hdr_pos + 1..blas_rel.min(hdr_pos + 12)]) {
        return Some(mask);
    }
    let branch = (hdr_pos + 2..blas_rel).find(|&i| {
        body[i].mnemonic == "s_cbranch_vccnz"
            && body[i.saturating_sub(6)..i]
                .iter()
                .any(|k| k.mnemonic == "s_andn2_b32" && k.dst.first() == Some(&Opnd::VccLo))
    });
    if let Some(mask) = branch.and_then(|b| scan(&body[b + 1..blas_rel.min(b + 18)])) {
        return Some(mask);
    }
    scan(&body[hdr_pos + 1..blas_rel])
}

/// The static triangle-facing cull: the facing factor from the triangle
/// (`v_mul_i32_i24 v, s, s`) scaled by the ray flags' factor (`v_mul_i32_i24 v, k, v`).
pub(super) fn extract_cull_mode(body: &[Insn], tlas_rel: usize, blas_rel: usize) -> Option<CullMode> {
    for i in tlas_rel + 1..blas_rel {
        let ins = &body[i];
        if ins.mnemonic != "v_mul_i32_i24" || !matches!(ins.src.as_slice(), [Opnd::Sgpr(_), Opnd::Sgpr(_), ..]) {
            continue;
        }
        let Some(v) = ins.dst.first().and_then(vg) else { continue };
        let scaled = body[i + 1..blas_rel.min(i + 8)].iter().find(|next| {
            next.mnemonic == "v_mul_i32_i24"
                && next.dst.first() == Some(&Opnd::Vgpr(v))
                && next.src.get(1) == Some(&Opnd::Vgpr(v))
        });
        if let Some(next) = scaled {
            return match next.src.first() {
                Some(Opnd::ConstInt(0)) => Some(CullMode::None),
                Some(Opnd::ConstInt(1)) => Some(CullMode::Back),
                Some(Opnd::ConstInt(-1)) => Some(CullMode::Front),
                _ => None,
            };
        }
    }
    None
}

/// The triangle test after the bottom-level step: `t = num * rcp(denom)`
/// checked against tMin and tMax, then the first-hit state change, a
/// `v_cndmask` commit of the nearest hit, or the closest-hit commit block.
pub(super) fn extract_hit_info(body: &[Insn], blas_rel: usize, blas_dst: u8, tmax: u8) -> Option<HitInfo> {
    let denom = blas_dst.checked_add(1)?;
    let rcp_pos = (blas_rel + 1..body.len())
        .find(|&i| body[i].mnemonic == "v_rcp_f32" && body[i].src.first() == Some(&Opnd::Vgpr(denom)))?;
    let rcp_reg = vg(body[rcp_pos].dst.first()?)?;
    let product_of = |ins: &Insn, x: u8| {
        matches!(ins.mnemonic.as_str(), "v_mul_legacy_f32" | "v_mul_f32")
            && matches!(ins.src.as_slice(), [Opnd::Vgpr(a), Opnd::Vgpr(b)] if (*a == rcp_reg && *b == x) || (*a == x && *b == rcp_reg))
    };
    let mul_pos = (rcp_pos + 1..body.len().min(rcp_pos + 14)).find(|&i| product_of(&body[i], blas_dst))?;
    let t_reg = vg(body[mul_pos].dst.first()?)?;
    let window = &body[mul_pos + 1..body.len().min(mul_pos + 24)];

    let mut tmin = None;
    let mut saw_tmax_cmp = false;
    let (mut first_hit_pos, mut select_pos, mut closest_exec_pos) = (None, None, None);
    for (rel, ins) in window.iter().enumerate() {
        if ins.mnemonic == "v_cmp_le_f32" && ins.src.get(1) == Some(&Opnd::Vgpr(t_reg)) {
            tmin = ins.src.first().copied();
        } else if ins.mnemonic == "v_cmp_ge_f32" && ins.src.first() == Some(&Opnd::Vgpr(t_reg)) {
            tmin = ins.src.get(1).copied();
        } else if ins.mnemonic == "v_cmp_lt_f32"
            && ins.src.first() == Some(&Opnd::Vgpr(t_reg))
            && ins.src.get(1) == Some(&Opnd::Vgpr(tmax))
        {
            saw_tmax_cmp = true;
        } else if !saw_tmax_cmp {
            continue;
        } else if ins.mnemonic == "v_cndmask_b32"
            && matches!(ins.src.as_slice(), [Opnd::ConstInt(3), Opnd::ConstInt(0), ..])
        {
            first_hit_pos = Some(rel);
            break;
        } else if ins.mnemonic == "v_cndmask_b32" && ins.dst.first() == ins.src.first() {
            select_pos = Some(rel);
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

    if let Some(pos) = first_hit_pos.or(select_pos) {
        // The walk's state becomes "done" (3), or the nearest hit is selected
        // in place; tMax and the committed nodes follow as selects.
        let first_hit = first_hit_pos.is_some();
        let start = if first_hit { pos + 1 } else { pos };
        let mut committed_nodes: Vec<u8> = Vec::new();
        let mut updated_tmax = false;
        for ins in window[start..].iter().take(8).take_while(|ins| ins.mnemonic == "v_cndmask_b32") {
            let dst = vg(ins.dst.first()?)?;
            if dst == tmax && ins.src.first() == Some(&Opnd::Vgpr(tmax)) && ins.src.get(1) == Some(&Opnd::Vgpr(t_reg)) {
                updated_tmax = true;
            } else if dst != tmax && ins.src.first() == Some(&Opnd::Vgpr(dst)) && !committed_nodes.contains(&dst) {
                committed_nodes.push(dst);
            }
        }
        if !updated_tmax || committed_nodes.is_empty() {
            return None;
        }
        let kind = if first_hit {
            QueryKind::FirstHit { committed_nodes }
        } else {
            QueryKind::ClosestHit { bary_x: None, bary_y: None, front_face: None, committed_nodes }
        };
        return Some(HitInfo { tmin, kind, cull_non_opaque: false });
    }

    // The closest-hit commit block runs from `s_and_saveexec` to the EXEC restore.
    let exec_pos = closest_exec_pos?;
    let commit = &body[mul_pos + 1 + exec_pos + 1..body.len().min(mul_pos + 1 + exec_pos + 48)];
    let (bary_src_x, bary_src_y) = (blas_dst.checked_add(2)?, blas_dst.checked_add(3)?);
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
        } else if ins.mnemonic == "v_mov_b32" {
            let Some(dst) = ins.dst.first().and_then(vg) else { continue };
            match ins.src.first() {
                Some(Opnd::Vgpr(src)) if dst == tmax && *src == t_reg => updated_tmax = true,
                // With an opacity test, only moves after it commit.
                Some(Opnd::Vgpr(_) | Opnd::Sgpr(_))
                    if dst != tmax
                        && (!cull_non_opaque || updated_tmax || bary_x.is_some() || front_face.is_some())
                        && !nodes.contains(&dst) =>
                {
                    nodes.push(dst)
                }
                _ => {}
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

/// The walk's iteration counter (`v_add_nc_u32 w, 1, w` at its head), which
/// the code after it compares against its limit to tell a walk that gave up.
fn extract_watchdog_reg(body: &[Insn], tlas_rel: usize) -> Option<u8> {
    body[..tlas_rel.min(12)].iter().find_map(|ins| {
        let dst = ins.dst.first().and_then(vg)?;
        (ins.mnemonic == "v_add_nc_u32"
            && matches!(ins.src.as_slice(), [Opnd::ConstInt(1), Opnd::Vgpr(v)] if *v == dst))
        .then_some(dst)
    })
}

pub(super) struct PreLoopSetup {
    pub(super) capture_offset: usize,
    pub(super) scene_sgpr: u8,
    pub(super) root_load_offset: usize,
}

/// Before the loop, with no other walk in between: `s_lshr_b64 p, scene, 8`,
/// the header address `s_or_b32 a, a, 48` built from it, and the root-node
/// load `s_load_dword r, a, 0`.
pub(super) fn find_preloop_setup(ops: &[Insn], head_idx: usize) -> Option<PreLoopSetup> {
    let start = head_idx.saturating_sub(90);
    let load_idx = (start..head_idx).rev().find(|&i| ops[i].mnemonic == "s_load_dword" && ops[i].aux.imm == 0)?;
    let s_va = sg(ops[load_idx].src.first()?)?;
    let or_idx = (start..load_idx).rev().find(|&i| {
        ops[i].mnemonic == "s_or_b32"
            && ops[i].dst.first() == Some(&Opnd::Sgpr(s_va))
            && ops[i].src.get(1) == Some(&Opnd::ConstInt(48))
    })?;
    let lshr_idx = (start..or_idx).rev().find(|&i| {
        ops[i].mnemonic == "s_lshr_b64" && matches!(ops[i].src.as_slice(), [Opnd::Sgpr(_), Opnd::ConstInt(8)])
    })?;
    if ops[lshr_idx..head_idx].iter().any(|o| o.mnemonic.starts_with("image_bvh")) {
        return None;
    }
    Some(PreLoopSetup {
        capture_offset: ops[lshr_idx].offset,
        scene_sgpr: sg(ops[lshr_idx].src.first()?)?,
        root_load_offset: ops[load_idx].offset,
    })
}

/// Every BVH32 walk with no candidate code, outside the walks already planned.
pub(super) fn plan(ops: &[Insn], planned: &[Planned]) -> Vec<Planned> {
    let mut by_head: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, ins) in ops.iter().enumerate().filter(|(_, ins)| ins.mnemonic == "s_cbranch_scc0") {
        let Some(target) = branch_target(ins).filter(|&t| t < ins.offset) else { continue };
        if let Some(head) = ops.iter().position(|o| o.offset == target) {
            let back = by_head.entry(head).or_default();
            *back = (*back).max(idx);
        }
    }
    let mut out: Vec<Planned> = Vec::new();
    for (head_idx, back_idx) in by_head {
        let overlaps = |p: &Planned| head_idx <= p.back_idx && p.head_idx <= back_idx;
        if planned.iter().chain(&out).any(overlaps) {
            continue;
        }
        if let Some(p) = plan_walk(ops, head_idx, back_idx) {
            out.push(p);
        }
    }
    out
}

fn plan_walk(ops: &[Insn], head_idx: usize, back_idx: usize) -> Option<Planned> {
    let body = &ops[head_idx..=back_idx];
    let steps: Vec<usize> = (0..body.len()).filter(|&i| body[i].mnemonic == "image_bvh_intersect_ray").collect();
    let &[tlas_rel, blas_rel] = steps.as_slice() else { return None };
    if body.iter().any(is_external_mem) {
        return None;
    }
    let (tlas, blas) = (&body[tlas_rel], &body[blas_rel]);
    let reg = |i: usize| tlas.src.get(i).and_then(vg);
    let tmax = reg(1)?;
    let origin = [reg(2)?, reg(3)?, reg(4)?];
    let direction = [reg(5)?, reg(6)?, reg(7)?];
    let instance_mask = extract_instance_mask(body, tlas_rel, blas_rel)?;
    let cull = extract_cull_mode(body, tlas_rel, blas_rel)?;
    // No branch from outside enters the loop, not even at its head.
    let (lo_off, hi_off) = (ops[head_idx].offset, ops[back_idx].offset);
    let entered = ops.iter().enumerate().any(|(i, ins)| {
        !(head_idx..=back_idx).contains(&i) && branch_target(ins).is_some_and(|t| (lo_off..=hi_off).contains(&t))
    });
    if entered {
        return None;
    }
    let setup = find_preloop_setup(ops, head_idx)?;
    let hit = extract_hit_info(body, blas_rel, blas.dst.first().and_then(vg)?, tmax)?;
    Some(Planned {
        head_idx,
        back_idx,
        query: InlineQuery {
            entry_offset: lo_off,
            scene_capture_offset: setup.capture_offset,
            scene_sgpr: setup.scene_sgpr,
            origin,
            direction,
            tmax,
            tmin: hit.tmin,
            kind: hit.kind,
            cull_non_opaque: hit.cull_non_opaque,
            incomplete: extract_watchdog_reg(body, tlas_rel),
            instance_mask,
            cull,
            attrs: BTreeSet::new(),
        },
        dead_offsets: Vec::new(),
        root_loads: vec![setup.root_load_offset],
        post_attrs: Vec::new(),
    })
}
