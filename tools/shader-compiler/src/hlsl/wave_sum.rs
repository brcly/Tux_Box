//! Fixed-width DPP sums, extrema and prefix scans. Keep intermediate
//! register writes and the restored EXEC observable after each reduction.
use super::{Emitter, Enc, Insn, Opnd};
use std::collections::BTreeSet;

mod guards;
pub(super) mod result_wait;
pub(super) use guards::reduction_regions;
use guards::*;

pub(super) const DPP_REDUCE: u32 = 0x7ff1;
pub(super) const READ_LANE: u32 = 0x7ff2;
// A straight-line DPP8 exchange is not a reduction. Preserve the actual
// partner, and do not let the approximate single-lane retry erase it.
pub(super) const DPP8_EXCHANGE: u32 = 0x7fe7;
// An inclusive wave32 prefix sum built from DPP16 row shifts (see `lower_row_scan`).
pub(super) const DPP_SCAN: u32 = 0x7ff3;

/// Console and LLVM encoders use s0 and inline zero respectively for the
/// unused third VOP3 source. Only that single bit may differ.
fn constant_lane_encoding(ins: &Insn, dst: u8, src: u8, lane: u32) -> bool {
    let second = ((128 + lane) << 9) | 256 | u32::from(src);
    matches!(ins.raw.as_slice(), [op, operands]
        if *op == 0xd760_0000 | u32::from(dst) && *operands & !(128 << 18) == second)
}

/// Prove full-EXEC straight-line within-octet exchanges in complete
/// 32-thread blocks, including groups containing multiple waves.
/// No branch, EXEC modification, early return, LDS or unknown operands.
/// Static descriptor loads and a single terminal store can be admitted;
/// the main emitter still resolves their resource and address metadata.
/// DPP8 FI=0 and FI=1 are equivalent here: every selected source lane
/// is active, and no instruction may change EXEC. Each source stays within
/// its octet. Constant readlane is
/// only allowed at 32 threads where wave32/wave64 agree for lanes 0..31.
pub(super) fn straight_exchange(insns: &mut [Insn], group: [u32; 3]) -> bool {
    let Some(lanes) = group.into_iter().try_fold(1u32, u32::checked_mul) else {
        return false;
    };
    if !(32..=1024).contains(&lanes)
        || lanes % 32 != 0
        || group[2] > 64
        || insns.len() > 4096
        || insns.last().is_none_or(|i| i.mnemonic != "s_endpgm")
    {
        return false;
    }
    let mut found = false;
    let mut stored = false;
    for (idx, i) in insns.iter().enumerate() {
        if !i.is_complete() {
            return false;
        }
        let ordinary = |o: &Opnd| {
            matches!(o, Opnd::Vgpr(_) | Opnd::Sgpr(0..=105) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_))
        };
        if stored && !matches!(i.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "s_endpgm") {
            return false;
        }
        if i.enc == Enc::Vop2 && matches!(i.src.first(), Some(Opnd::Raw(233 | 234))) {
            if !matches!(
                i.mnemonic.as_str(),
                "v_add_nc_u32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
                    | "v_min_u32"
                    | "v_max_u32"
                    | "v_min_i32"
                    | "v_max_i32"
            ) || !matches!(i.dst[..], [Opnd::Vgpr(_)])
                || !matches!(i.src[..], [Opnd::Raw(233 | 234), Opnd::Vgpr(_)])
                || i.raw.len() != 2
            {
                return false;
            }
            found = true;
        } else if i.mnemonic == "v_readlane_b32" {
            let [Opnd::Vgpr(dst @ 0..=105)] = i.dst[..] else { return false };
            let (Some(Opnd::Vgpr(src)), Some(Opnd::ConstInt(lane @ 0..=31))) = (i.src.first(), i.src.get(1)) else {
                return false;
            };
            if lanes != 32 || !constant_lane_encoding(i, dst, *src, u32::try_from(*lane).expect("0..=31")) {
                return false;
            }
        } else if i.enc == Enc::Smem && i.mnemonic == "s_load_dwordx4" {
            // Descriptor loads only; actual resource provenance is checked
            // by the normal resource resolver. No runtime scalar offset.
            if i.raw.get(1).is_none_or(|w| w >> 25 != 0x7d) || !i.src.iter().chain(&i.dst).all(ordinary) {
                return false;
            }
        } else if i.enc == Enc::Mubuf && i.mnemonic == "buffer_store_dword" {
            // One terminal write, with no subsequent shared exchange or
            // memory read. The normal emitter validates address and binding.
            if !found || !i.src.iter().chain(&i.dst).all(ordinary) {
                return false;
            }
            stored = true;
        } else if i.enc == Enc::Sopp {
            if !(matches!(i.mnemonic.as_str(), "s_nop" | "s_waitcnt")
                || i.mnemonic == "s_endpgm" && idx + 1 == insns.len())
            {
                return false;
            }
        } else if !(matches!(
            i.mnemonic.as_str(),
            "v_mov_b32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_min_u32"
                | "v_max_u32"
                | "v_lshlrev_b32"
                | "v_lshrrev_b32"
                | "s_mov_b32"
                | "s_movk_i32"
        ) && i.src.iter().chain(&i.dst).all(ordinary))
        {
            return false;
        }
    }
    if !found {
        return false;
    }
    for i in insns {
        if i.enc == Enc::Vop2 && matches!(i.src.first(), Some(Opnd::Raw(233 | 234))) {
            let control = i.raw[1];
            i.op = DPP8_EXCHANGE;
            i.src[0] = Opnd::Vgpr((control & 0xff) as u8);
            i.aux.imm = i64::from(control >> 8);
        } else if i.mnemonic == "v_readlane_b32" {
            let Opnd::Vgpr(dst) = i.dst[0] else { unreachable!() };
            i.op = READ_LANE;
            i.dst[0] = Opnd::Sgpr(dst);
            i.src.truncate(2);
        }
    }
    true
}

// Reductions may have a completed vector load and a second predicate.
// The scalar AND intersects that predicate with the saved EXEC before the
// CNDMASK sets excluded lanes to the reduction's identity.
enum NeutralIdentity {
    // Immediate neutral: v_or_b32 / v_max_u32 (0), v_and_b32 / v_min_u32 (-1),
    // v_add_nc_u32 (0) and v_add_f32 (0.0 == 0x00000000). Accept ConstInt or
    // Literal encodings of the same bits.
    Immediate(i64),
    // Exact literal bits, used directly or materialized by a preceding v_mov_b32.
    LiteralBits(u32),
}

/// Some reductions select into one register and copy it to the accumulator:
/// `v_cndmask_b32 vS, id, vIn, sM; v_mov_b32 vA, vS`, with every lane active
/// after the SAVEEXEC. Replace the copy by the same select into vA, so the
/// reduction starts from the usual select. vS keeps its value for later use.
pub(super) fn merge_select_copy(insns: &mut [Insn], first: usize) {
    let (Some(at), Some(before)) = (first.checked_sub(1), first.checked_sub(2)) else { return };
    let (copy, select) = (&insns[at], &insns[before]);
    let ([Opnd::Vgpr(acc)], [Opnd::Vgpr(source)], [Opnd::Vgpr(selected)]) =
        (copy.dst.as_slice(), copy.src.as_slice(), select.dst.as_slice())
    else {
        return;
    };
    if copy.mnemonic != "v_mov_b32"
        || copy.enc != Enc::Vop1
        || copy.raw.len() != 1
        || select.mnemonic != "v_cndmask_b32"
        || select.enc != Enc::Vop3
        || select.raw.len() != 2
        || source != selected
        || acc == source
        || insns[first].dst != [Opnd::Vgpr(*acc)]
        || select.src.iter().any(|o| matches!(o, Opnd::Vgpr(r) if r == acc || r == source))
    {
        return;
    }
    let acc = *acc;
    let mut twin = select.clone();
    twin.offset = copy.offset;
    twin.dst = vec![Opnd::Vgpr(acc)];
    // VOP3 VDST is the low byte of the first word.
    twin.raw[0] = (twin.raw[0] & !0xff) | u32::from(acc);
    insns[at] = twin;
}

/// A wave32 inclusive prefix sum of vA over the whole wave, after a SAVEEXEC
/// that enables every lane:
///
/// ```text
///   v_add_nc_u32 vA, row_shr:N(vA), vA      ; N = 1, 2, 4, 8: prefix within each row
///   s_mov_b32 exec_lo, 0xffff0000
///   v_permlanex16_b32 vT, vA, -1, -1         ; FI: lane 15 of the other row
///   v_add_nc_u32 vA, vT, vA                  ; the upper row adds the lower row's total
///   s_mov_b32 exec_lo, -1
/// ```
///
/// A row shift past the start of a row adds nothing with either BOUND_CTRL.
/// The first instruction becomes `tb_row_scan_add32` writing vA and vT (the
/// upper lanes of vT receive the lower row's total, as the permute leaves them);
/// the rest become no-ops. Returns the index after the scan.
pub(super) fn lower_row_scan(insns: &mut [Insn], first: usize) -> Option<usize> {
    let block = insns.get(first..first + 8)?;
    let Some(&Opnd::Vgpr(acc)) = block[0].dst.first() else { return None };
    for (ins, shift) in block[..4].iter().zip([0x111u32, 0x112, 0x114, 0x118]) {
        let word = *ins.raw.get(1)?;
        if ins.enc != Enc::Vop2 || ins.mnemonic != "v_add_nc_u32" || ins.raw.len() != 2
            || ins.src != [Opnd::Raw(250), Opnd::Vgpr(acc)] || ins.dst != [Opnd::Vgpr(acc)]
            || word & 0xff != u32::from(acc) || (word >> 8) & 0x1ff != shift
            // No source modifiers; every row and bank enabled.
            || (word >> 20) & 0xf != 0 || word >> 24 != 0xff
        {
            return None;
        }
    }
    let [Opnd::Vgpr(tmp)] = block[5].dst[..] else { return None };
    let fetch_inactive = block[5].raw.first().is_some_and(|w| (w >> 11) & 3 == 1);
    if tmp == acc
        || block[4].mnemonic != "s_mov_b32"
        || block[4].dst != [Opnd::ExecLo]
        || block[4].src != [Opnd::Literal(0xffff_0000)]
        || block[5].mnemonic != "v_permlanex16_b32"
        || !fetch_inactive
        || block[5].src != [Opnd::Vgpr(acc), Opnd::ConstInt(-1), Opnd::ConstInt(-1)]
        || block[6].mnemonic != "v_add_nc_u32"
        || block[6].enc != Enc::Vop2
        || block[6].dst != [Opnd::Vgpr(acc)]
        || block[6].src != [Opnd::Vgpr(tmp), Opnd::Vgpr(acc)]
        || block[7].mnemonic != "s_mov_b32"
        || block[7].dst != [Opnd::ExecLo]
        || block[7].src != [Opnd::ConstInt(-1)]
    {
        return None;
    }
    // Every lane is active: a wave32 SAVEEXEC of -1 with only lane-local
    // selects and copies (and scalar masks) since.
    let mut saved = false;
    for op in insns[first.saturating_sub(8)..first].iter().rev() {
        if op.mnemonic == "s_or_saveexec_b32" && op.src == [Opnd::ConstInt(-1)] {
            saved = true;
            break;
        }
        let local = matches!(
            op.mnemonic.as_str(),
            "v_mov_b32" | "v_cndmask_b32" | "s_and_b32" | "s_waitcnt" | "s_nop" | "v_nop"
        );
        if !local || op.dst.contains(&Opnd::ExecLo) {
            return None;
        }
    }
    if !saved {
        return None;
    }
    let scan = &mut insns[first];
    scan.op = DPP_SCAN;
    scan.aux.imm = 0;
    scan.mnemonic = "tb_row_scan_add32".into();
    scan.src = vec![Opnd::Vgpr(acc)];
    scan.dst = vec![Opnd::Vgpr(acc), Opnd::Vgpr(tmp)];
    for op in &mut insns[first + 1..first + 8] {
        op.mnemonic = "v_nop".into();
        op.enc = Enc::Vop1;
        op.src.clear();
        op.dst = vec![Opnd::Vgpr(acc)];
    }
    Some(first + 8)
}

fn masked_prologue(insns: &[Insn], first: usize, identity: NeutralIdentity) -> Option<(usize, Opnd, Opnd)> {
    let select = insns.get(first.checked_sub(1)?)?;
    let [ident, _, mask @ Opnd::Sgpr(_)] = select.src[..] else {
        return None;
    };
    let (expected, want_reg, want_literal) = match (identity, ident) {
        (NeutralIdentity::Immediate(v), Opnd::ConstInt(k)) if k == v => (Opnd::ConstInt(v), None, None),
        (NeutralIdentity::Immediate(v), Opnd::Literal(k)) if k == crate::rdna2::low_word(v) => {
            (Opnd::Literal(k), None, None)
        }
        (NeutralIdentity::LiteralBits(bits), Opnd::Literal(k)) if k == bits => (ident, None, None),
        (NeutralIdentity::LiteralBits(bits), Opnd::Vgpr(reg)) => (Opnd::Vgpr(reg), Some(reg), Some(bits)),
        _ => return None,
    };
    let mut mask_sources = None;
    let mut ident_reg_found = want_reg.is_none();
    for (index, op) in insns[..first - 1].iter().enumerate().rev() {
        match op.mnemonic.as_str() {
            "s_waitcnt" | "v_nop" => (),
            // The original select of `merge_select_copy`: the same inputs into
            // a register the reduction does not read.
            "v_cndmask_b32"
                if op.src == select.src && op.dst != select.dst && !op.dst.iter().any(|d| select.src.contains(d)) => {}
            "v_mov_b32" if want_reg.is_some() => {
                let [Opnd::Vgpr(reg)] = op.dst[..] else { return None };
                let [Opnd::Literal(bits)] = op.src[..] else { return None };
                if Some(reg) != want_reg || Some(bits) != want_literal {
                    return None;
                }
                ident_reg_found = true;
            }
            "s_and_b32" | "s_and_b64" if mask_sources.is_none() && op.dst == [mask] => {
                mask_sources = Some((op.mnemonic.as_str(), &op.src));
            }
            save @ ("s_or_saveexec_b32" | "s_or_saveexec_b64") => {
                let [saved @ Opnd::Sgpr(_)] = op.dst[..] else {
                    return None;
                };
                let matches = match mask_sources {
                    Some((and, sources)) => (save.ends_with("32") == and.ends_with("32")) && sources.contains(&saved),
                    None => saved == mask,
                };
                if matches && ident_reg_found {
                    return Some((index, mask, expected));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn masked_identity(operation: &str) -> Option<NeutralIdentity> {
    match operation {
        "v_or_b32" | "v_xor_b32" | "v_max_u32" => Some(NeutralIdentity::Immediate(0)),
        "v_and_b32" | "v_min_u32" => Some(NeutralIdentity::Immediate(-1)),
        "v_add_nc_u32" => Some(NeutralIdentity::Immediate(0)),
        // +0.0 in either precision.
        "v_add_f32" | "v_add_f16" => Some(NeutralIdentity::Immediate(0)),
        "v_min_i32" => Some(NeutralIdentity::LiteralBits(i32::MAX as u32)),
        "v_max_i32" => Some(NeutralIdentity::LiteralBits(i32::MIN.cast_unsigned())),
        "v_min_f32" => Some(NeutralIdentity::LiteralBits(f32::INFINITY.to_bits())),
        "v_max_f32" => Some(NeutralIdentity::LiteralBits(f32::NEG_INFINITY.to_bits())),
        _ => None,
    }
}

// Whether the floating-extrema shape is the masked form (saveexec + identity
// move + scalar AND + CNDMASK) rather than the nand form. The caller routes
// floating extrema here; the nand form keeps its own lowering.
pub(super) fn masked_floating(insns: &[Insn], first: usize) -> bool {
    let Some(insn) = insns.get(first) else { return false };
    let Some(id) = masked_identity(&insn.mnemonic) else {
        return false;
    };
    masked_prologue(insns, first, id).is_some()
}

pub(super) fn lower(insns: &mut [Insn], first: usize) -> Result<(u32, usize), &'static str> {
    let start = first.checked_sub(2).ok_or("missing reduction prologue")?;
    let tail = &insns[start..];
    let operation = &insns[first].mnemonic;
    let floating = matches!(operation.as_str(), "v_min_f32" | "v_max_f32");
    // The floating form inserts the neutral value between SAVEEXEC and CNDMASK.
    let masked = masked_identity(operation)
        .map(|id| masked_prologue(insns, first, id).ok_or("unrecognized masked DPP prologue"))
        .transpose()?;
    let (save, neutral, expected_mask): (&Insn, Opnd, Opnd) = if let Some((index, mask, neutral)) = masked {
        (&insns[index], neutral, mask)
    } else if floating {
        let prologue = start.checked_sub(1).ok_or("missing extrema prologue")?;
        let identity_bits =
            if operation == "v_min_f32" { f32::INFINITY.to_bits() } else { f32::NEG_INFINITY.to_bits() };
        if tail[0].mnemonic != "v_mov_b32" || tail[0].src != [Opnd::Literal(identity_bits)] {
            return Err("unexpected extrema identity");
        }
        let [reg @ Opnd::Vgpr(_)] = tail[0].dst[..] else {
            return Err("invalid identity register");
        };
        (&insns[prologue], reg, Opnd::Sgpr(0)) // mask patched after saved is bound
    } else {
        let Some(NeutralIdentity::Immediate(int)) = masked_identity(operation) else {
            return Err("unexpected identity encoding");
        };
        (&tail[0], Opnd::ConstInt(int), Opnd::Sgpr(0)) // mask patched after saved is bound
    };
    let width = match save.mnemonic.as_str() {
        "s_or_saveexec_b32" => 32,
        "s_or_saveexec_b64" => 64,
        _ => return Err("unrecognized DPP reduction prologue"),
    };
    let last_read = if width == 32 { 8 } else { 10 };
    let block = tail.get(..last_read + 2).ok_or("truncated wave reduction")?;
    let [Opnd::Sgpr(saved)] = save.dst[..] else {
        return Err("invalid saved EXEC register");
    };
    let [Opnd::Vgpr(acc)] = block[1].dst[..] else {
        return Err("invalid accumulator");
    };
    let expected_mask = if masked.is_some() { expected_mask } else { Opnd::Sgpr(saved) };
    if save.src != [Opnd::ConstInt(-1)]
        || block[1].mnemonic != "v_cndmask_b32"
        || block[1].src.len() != 3
        || block[1].src[0] != neutral
        || !matches!(block[1].src[1], Opnd::Vgpr(_))
        || block[1].src[2] != expected_mask
    {
        return Err("invalid masked reduction input");
    }

    // The first three DPP8 shuffles accumulate pairs, quads and octets.
    // DPP16 row_mirror combines the two octets in each 16-lane row.
    for (step, ins) in block[2..6].iter().enumerate() {
        let [Opnd::Raw(selector), rhs] = ins.src[..] else {
            return Err("unrecognized DPP reduction shuffle");
        };
        let Some(&word) = ins.raw.get(1) else {
            return Err("missing DPP reduction control");
        };
        // SAVEEXEC enabled every lane, so FI has no effect.
        let valid = if step == 3 {
            // ROW_MIRROR also stays in bounds. Preserve the row/bank masks and modifiers.
            selector == 250 && (word & !((1 << 18) | (1 << 19))) >> 8 == 0xff0140
        } else {
            // Each lane holds a partial for its half. The selected lane must hold
            // the complementary half of the same pair, quad or octet.
            let selectors = word >> 8;
            matches!(selector, 233 | 234)
                && (0..8).all(|lane| {
                    let partner = (selectors >> (3 * lane)) & 7;
                    (partner >> step) == ((lane >> step) ^ 1)
                })
        };
        if !valid
            || (word & 0xff) as u8 != acc
            || rhs != Opnd::Vgpr(acc)
            || &ins.mnemonic != operation
            || ins.dst != [Opnd::Vgpr(acc)]
        {
            return Err("unrecognized DPP reduction shuffle");
        }
    }
    let perm = &block[6];
    let [tmp @ Opnd::Vgpr(_)] = perm.dst[..] else {
        return Err("invalid cross-row destination");
    };
    let vr = Opnd::Vgpr(acc);
    if perm.mnemonic != "v_permlanex16_b32"
        || perm.src != [vr, Opnd::ConstInt(0), Opnd::ConstInt(0)]
        || &block[7].mnemonic != operation
        || block[7].dst != [vr]
        || block[7].src != [tmp, vr]
    {
        return Err("unrecognized cross-row add");
    }
    // A shared tail was lowered with the other reduction: its read already
    // names its SGPR (see below).
    let lane_read = |ins: &Insn, lane| match ins.dst[..] {
        [Opnd::Vgpr(d @ 0..=105)] | [Opnd::Sgpr(d @ 0..=105)]
            if ins.mnemonic == "v_readlane_b32"
                && matches!(ins.dst[0], Opnd::Vgpr(_)) == (ins.op != READ_LANE)
                && ins.src.first() == Some(&vr)
                && ins.src.get(1) == Some(&Opnd::ConstInt(lane))
                && constant_lane_encoding(ins, d, acc, crate::rdna2::low_word(lane)) =>
        {
            Ok(d)
        }
        _ => Err("invalid integer sum lane read"),
    };
    if width == 64 {
        let high = lane_read(&block[8], 32)?;
        if &block[9].mnemonic != operation || block[9].dst != [vr] || block[9].src != [Opnd::Sgpr(high), vr] {
            return Err("missing upper-half add");
        }
    }
    // The console compiler can end one reduction with a jump to another's
    // lane-0 read and EXEC restore. Every lane then reads lane 0 of the same
    // register there, whichever path arrived, so the two share that tail.
    let end = shared_tail(insns, start + last_read).unwrap_or(start + last_read);
    lane_read(&insns[end], 0)?;
    let restore = insns.get(end + 1).ok_or("truncated wave reduction")?;
    if restore.mnemonic != (if width == 32 { "s_mov_b32" } else { "s_mov_b64" })
        || restore.dst != [Opnd::ExecLo]
        || restore.src != [Opnd::Sgpr(saved)]
    {
        return Err("integer sum does not restore EXEC");
    }

    for (step, ins) in insns[first..first + 4].iter_mut().enumerate() {
        ins.op = DPP_REDUCE;
        ins.src = vec![vr];
        ins.aux.imm = i64::try_from(step).expect("a DPP step of at most 32 lanes");
    }
    // READLANE's encoded destination names an SGPR. Mark just the actual
    // broadcasts here so the independent scalar lane-spill pass ignores them.
    let reads = (8..last_read).step_by(2).map(|i| start + i).chain(std::iter::once(end));
    for at in reads {
        let ins = &mut insns[at];
        if ins.op == READ_LANE {
            continue;
        }
        let Opnd::Vgpr(dst) = ins.dst[0] else {
            return Err("invalid lane result");
        };
        ins.op = READ_LANE;
        ins.dst[0] = Opnd::Sgpr(dst);
        ins.src.truncate(2);
    }
    let next = if end == start + last_read { end + 2 } else { start + last_read + 1 };
    Ok((width, next))
}

/// Where the unconditional forward jump at `at` lands, when it is one.
fn shared_tail(insns: &[Insn], at: usize) -> Option<usize> {
    let jump = insns.get(at).filter(|i| i.enc == Enc::Sopp && i.mnemonic == "s_branch" && i.aux.imm > 0)?;
    let target = jump.pc() + 4 + 4 * jump.aux.imm;
    insns.iter().enumerate().skip(at + 1).find(|(_, i)| i.pc() == target).map(|(index, _)| index)
}

/// Validate the control flow of a single reduction region: the one whose first
/// DPP instruction is at `first`, spanning the byte offsets `start..=end`.
/// Returns an error when the region may execute on a partial lane set (an early
/// exit before it, or a divergent branch crossing it). `verified_reads` are the
/// result reads of the regions before this one, matching the order
/// [`check_control_flow`] processes them.
pub(super) fn check_region(
    insns: &[Insn],
    first: usize,
    start: i64,
    end: i64,
    verified_reads: &[usize],
) -> Result<(), String> {
    let ins = &insns[first];
    // A row scan sums with the integer add's identity.
    let operation = if ins.op == DPP_SCAN { "v_add_nc_u32" } else { ins.mnemonic.as_str() };
    for (branch_index, branch) in insns.iter().enumerate().filter(|(_, i)| i.enc == Enc::Sopp) {
        let pc = branch.pc();
        if branch.op == 1 && pc < start {
            return Err(format!("wave reduction at {start:#x} after an early exit"));
        }
        if Emitter::branch_cond(branch.op).is_some() {
            let target = pc + 4 + 4 * branch.aux.imm;
            if ((pc < start && target >= start) || (pc > end && target <= end) || (pc >= start && pc <= end))
                && !guard_region(
                    insns,
                    branch_index,
                    usize::try_from(start).map_err(|_| "negative wave region")?,
                    usize::try_from(end).map_err(|_| "negative wave region")?,
                    first,
                    operation,
                    verified_reads,
                )
            {
                if std::env::var("TUXBOX_WAVE_DEBUG").is_ok() {
                    let prev = insns.get(branch_index.saturating_sub(1));
                    eprintln!(
                        "WAVEDEBUG region=[{start:#x}..{end:#x}] op={} branch_idx={} op={} pc={:#x} target={:#x} prev={:?}",
                        ins.mnemonic,
                        branch_index,
                        branch.op,
                        pc,
                        target,
                        prev.map(|p| (p.mnemonic.as_str(), p.src.iter().map(|o| format!("{o:?}")).collect::<Vec<_>>()))
                    );
                }
                return Err(format!("wave reduction at {start:#x} may execute in divergent control flow"));
            }
        }
    }
    Ok(())
}

/// Validate fixed-width reductions and return EXECZ instruction indices whose
/// masked region and whole-wave arrival permit a wave-wide empty-EXEC vote.
pub(super) fn check_control_flow(insns: &[Insn], width: u32) -> Result<BTreeSet<usize>, String> {
    let mut execz_guards = BTreeSet::new();
    let mut verified_reads = Vec::new();
    for (first, region) in reduction_regions(insns, width) {
        let start = insns[*region.start()].pc();
        let end = insns[*region.end()].pc();
        let last_read = *region.end() - 1;
        check_region(insns, first, start, end, &verified_reads)?;
        // Every branch that affects the region passed `check_region`, so the
        // EXECZ ones among them are safe to vote on.
        for (branch_index, branch) in insns.iter().enumerate().filter(|(_, i)| i.enc == Enc::Sopp) {
            let pc = branch.pc();
            if branch.op == 8 && Emitter::branch_cond(branch.op).is_some() {
                let target = pc + 4 + 4 * branch.aux.imm;
                if (pc < start && target >= start) || (pc > end && target <= end) || (pc >= start && pc <= end) {
                    execz_guards.insert(branch_index);
                }
            }
        }
        verified_reads.push(last_read);
    }
    Ok(execz_guards)
}

// Only a complete, single guest wave64 may use group rendezvous. Every
// branch must be proven group-uniform and every collective must be one of the
// exact recognized reductions. All other programs keep the native path.
pub(super) fn portable_single_wave(insns: &[Insn]) -> bool {
    let mut covered = vec![false; insns.len()];
    let mut masks = Vec::new();
    let mut reads = Vec::new();
    for (first, i) in insns.iter().enumerate() {
        if i.op != DPP_REDUCE || i.aux.imm != 0 {
            continue;
        }
        let Some(start) = first.checked_sub(2) else { return false };
        let Some(block) = insns.get(start..start + 12) else { return false };
        // The same group-shared exchange works for the already verified
        // extrema pattern, but only with the direct saved-EXEC predicate.
        // A materialized identity belongs to the protected region too.
        let operation = i.mnemonic.as_str();
        if !matches!(
            operation,
            "v_add_nc_u32"
                | "v_add_f32"
                | "v_min_u32"
                | "v_max_u32"
                | "v_min_i32"
                | "v_max_i32"
                | "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_min_f32"
                | "v_max_f32"
        ) {
            return false;
        }
        let Some((covered_start, _, _)) =
            masked_identity(operation).and_then(|identity| masked_prologue(insns, first, identity))
        else {
            return false;
        };
        if covered_start != start && !(covered_start + 1 == start && block[0].mnemonic == "v_mov_b32") {
            return false;
        }
        let save = &insns[covered_start];
        let [Opnd::Sgpr(saved)] = save.dst[..] else { return false };
        if saved >= 105
            || saved % 2 != 0
            || save.mnemonic != "s_or_saveexec_b64"
            || save.src != [Opnd::ConstInt(-1)]
            || block[1].mnemonic != "v_cndmask_b32"
            || block[1].src.get(2) != Some(&Opnd::Sgpr(saved))
            || !block[2..6].iter().enumerate().all(|(step, i)| {
                i.op == DPP_REDUCE
                    && i.aux.imm == i64::try_from(step).expect("a DPP step of at most 32 lanes")
                    && i.mnemonic == operation
            })
            || block[6].mnemonic != "v_permlanex16_b32"
            || block[6].raw.first().is_none_or(|w| w & 0x7800 != 0)
            || block[7].mnemonic != operation
            || block[9].mnemonic != operation
            || block[11].mnemonic != "s_mov_b64"
            || block[11].dst != [Opnd::ExecLo]
            || block[11].src != [Opnd::Sgpr(saved)]
            || covered[covered_start..start + 12].iter().any(|&v| v)
        {
            return false;
        }
        for (idx, lane) in [(8, 32), (10, 0)] {
            let read = &block[idx];
            if read.op != READ_LANE
                || read.enc != Enc::Vop3
                || read.src.get(1) != Some(&Opnd::ConstInt(lane))
                || !matches!(read.dst[..], [Opnd::Sgpr(n)] if n != saved && n != saved + 1)
            {
                return false;
            }
        }
        masks.extend([saved, saved + 1]);
        reads.push(start + 10);
        covered[covered_start..start + 12].fill(true);
    }
    if reads.is_empty() {
        return false;
    }
    for (idx, i) in insns.iter().enumerate() {
        if covered[idx] {
            continue;
        }
        // The generic emitter represents an EXEC bit per invocation, not a
        // full scalar mask. Do not let a saved mask escape the reduction.
        if masks.iter().any(|&n| super::reads_sgpr(i, n)) {
            return false;
        }
        if i.enc == Enc::Sopp {
            if Emitter::branch_cond(i.op).is_some() {
                let prior: Vec<_> = reads.iter().copied().filter(|&r| r < idx).collect();
                if !uniform_forward_guard(insns, idx, i.offset, &prior) {
                    return false;
                }
                continue;
            }
            if matches!(i.mnemonic.as_str(), "s_nop" | "s_waitcnt")
                || (i.mnemonic == "s_endpgm" && idx + 1 == insns.len())
            {
                continue;
            }
            return false;
        }
        // No other wave/quad instructions, EXEC transitions, or LDS accesses.
        // Keep a deliberately small whitelist of ordinary ALU and buffer ops.
        let lane_local = matches!(
            i.mnemonic.as_str(),
            "v_mov_b32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_lshlrev_b32"
                | "v_lshrrev_b32"
                | "v_mul_lo_u32"
                | "v_add_f32"
                | "v_mul_f32"
                | "v_ldexp_f32"
                | "s_mov_b32"
                | "s_movk_i32"
                | "s_add_u32"
                | "s_sub_u32"
                | "s_getpc_b64"
                | "s_lshl_b32"
                | "s_bitcmp0_b32"
                | "s_bitcmp1_b32"
                | "s_cselect_b32"
                | "s_cmp_eq_u32"
                | "s_cmp_lg_u32"
                | "s_cmp_gt_u32"
                | "s_cmp_ge_u32"
                | "s_cmp_lt_u32"
                | "s_cmp_le_u32"
                | "s_cmp_eq_i32"
                | "s_cmp_lg_i32"
                | "s_cmp_gt_i32"
                | "s_cmp_ge_i32"
                | "s_cmp_lt_i32"
                | "s_cmp_le_i32"
        ) && i.src.iter().chain(&i.dst).all(|o| {
            matches!(
                o,
                Opnd::Vgpr(_) | Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) | Opnd::Scc
            )
        });
        let buffer = matches!(i.enc, Enc::Mubuf | Enc::Smem)
            && (i.mnemonic.starts_with("buffer_load_dword")
                || i.mnemonic.starts_with("buffer_store_dword")
                || i.mnemonic.starts_with("s_load_dword")
                || i.mnemonic.starts_with("s_buffer_load_dword"))
            && i.src
                .iter()
                .chain(&i.dst)
                .all(|o| matches!(o, Opnd::Vgpr(_) | Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::Literal(_)));
        if !lane_local && !buffer {
            return false;
        }
    }
    true
}

/// The native compute local IDs are x-fast, then y, then z. A group-shared
/// exchange indexes the whole workgroup, not the x coordinate alone.
pub(super) fn portable_lane_id(group: [u32; 3]) -> String {
    let [x, y, z] = group;
    if y == 1 && z == 1 { "gtid.x".into() } else { format!("(gtid.x + {x}u * (gtid.y + {y}u * gtid.z))") }
}

/// Reserve enough shared slots for every invocation. The larger allocation
/// is used only by the proven straight-line DPP8 path; a group-wide barrier
/// must not be introduced into independently diverging guest waves.
pub(super) fn portable_declarations(group: [u32; 3]) -> String {
    let lanes = group.into_iter().product::<u32>();
    if lanes <= 64 {
        PORTABLE_DECLARATIONS.to_owned()
    } else {
        PORTABLE_DECLARATIONS.replace("tb_reduction_lanes[64]", &format!("tb_reduction_lanes[{lanes}]"))
    }
}

// A second barrier prevents a fast host subgroup from overwriting a slot
// before the other subgroup has consumed it. The verifier above ensures
// that every invocation reaches these barriers in the same order.
pub(super) const PORTABLE_DECLARATIONS: &str = r#"
groupshared uint tb_reduction_lanes[64];
uint tb_reduction_read(uint lane, uint value, uint source) {
    tb_reduction_lanes[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    uint result = tb_reduction_lanes[source];
    GroupMemoryBarrierWithGroupSync();
    return result;
}
"#;

#[cfg(test)]
#[path = "../tests/hlsl/wave_sum.rs"]
mod tests;
