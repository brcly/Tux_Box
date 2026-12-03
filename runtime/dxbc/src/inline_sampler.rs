//! Recover static samplers from literal RDNA2 image descriptors when the
//! serialized desktop root omits samplers declared by PSV and FSSM.
use crate::{
    Dxbc, compute_table, fssm,
    rdna2::{self, Enc, Opnd},
    xdat,
};

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

/// Return a standard D3D12_STATIC_SAMPLER_DESC as thirteen serialized dwords.
#[must_use]
pub fn pixel(shader: &[u8]) -> Option<[u32; 13]> {
    let d = Dxbc::parse(shader).ok()?;
    let chunk = |tag| {
        let c = d.chunk(tag)?;
        shader.get(c.offset..c.offset + c.size)
    };
    let dxil = chunk(b"DXIL")?;
    if word(dxil, 0)? >> 16 != 0 {
        return None;
    }
    let psv = chunk(b"PSV0")?;
    let resources = psv.get(4usize.checked_add(word(psv, 0)? as usize)?..)?;
    let count = word(resources, 0)? as usize;
    let stride = word(resources, 4)? as usize;
    if stride < 16 || count > 128 {
        return None;
    }
    let mut samplers =
        resources.get(8..)?.get(..count.checked_mul(stride)?)?.chunks_exact(stride).filter(|r| word(r, 0) == Some(1));
    let row = samplers.next()?;
    let reg = word(row, 8)?;
    let space = word(row, 4)?;
    if word(row, 12)? != reg || samplers.next().is_some() {
        return None;
    }
    let variants = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = variants.as_slice() else {
        return None;
    };
    let mut used = compute_table::records(program)?.filter(|row| row[0] == 0x401);
    if used.next()?[2] != reg || used.next().is_some() {
        return None;
    }

    // Reuse the same control-flow proof as private sampler recovery. A
    // single immutable state can retain the original PSV binding even if
    // the native program copies its words or uses a loop.
    let recovered = sites(&fssm::decode(program).ok()?.isa, 5)?;
    let [sampler] = recovered.descriptors.as_slice() else {
        return None;
    };
    let mut sampler = *sampler;
    sampler[10] = reg;
    sampler[11] = space;
    Some(sampler)
}

// Match the comparison sample/gather variants handled by the HLSL emitter.
// The sampler words themselves do not distinguish Sample from SampleCmp.
fn comparison(op: u32) -> bool {
    matches!(
        op,
        40..=47
            | 56..=63
            | 72..=79
            | 88..=95
            | 106
            | 107
            | 110
            | 111
            | 170
            | 171
            | 186
            | 187
            | 234
            | 235
            | 238
            | 239
    )
}

fn descriptor(words: [u32; 4], reg: u32, space: u32, visibility: u32, compare: bool) -> Option<[u32; 13]> {
    let [address, lod_word, filters, border_word] = words;
    if address & 0x9fff_8000 != 0
        || lod_word & 0xff00_0000 != 0
        || filters & 0xe00f_c000 != 0
        || border_word & 0x3fff_ffff != 0
    {
        return None;
    }
    let aniso_ratio = (address >> 9) & 7;
    if aniso_ratio > 4 {
        return None;
    }
    let cmp_bits = (address >> 12) & 7;
    let func = if compare {
        cmp_bits + 1
    } else if cmp_bits == 0 {
        1
    } else {
        return None;
    };
    let filter_mode = (address >> 29) & 3;
    if filter_mode > 2 || (compare && filter_mode != 0) {
        return None;
    }
    let min_raw = lod_word & 0xfff;
    let max_raw = (lod_word >> 12) & 0xfff;
    if min_raw > max_raw {
        return None;
    }
    let min_lod = if min_raw == 0 { 0 } else { (min_raw as f32 / 256.0).to_bits() };
    let max_lod = if max_raw == 0xfff {
        f32::MAX.to_bits()
    } else if max_raw == 0 {
        0
    } else {
        (max_raw as f32 / 256.0).to_bits()
    };
    let xy_mag = (filters >> 20) & 3;
    let xy_min = (filters >> 22) & 3;
    let z_filter = (filters >> 24) & 3;
    let mip = (filters >> 26) & 3;
    let preclamp = (filters >> 28) & 1;
    if z_filter == 3 || mip == 3 || (preclamp == 0 && mip != 0) {
        return None;
    }
    let reduction = if compare {
        1
    } else if filter_mode == 1 {
        2
    } else if filter_mode == 2 {
        3
    } else {
        0
    };
    let (filter, aniso) = if xy_min == 3 && xy_mag == 3 && mip == 2 && (1..=4).contains(&aniso_ratio) {
        (0x55 | (reduction << 7), 1 << aniso_ratio)
    } else if xy_min <= 1 && xy_mag <= 1 {
        ((xy_min << 4) | (xy_mag << 2) | u32::from(mip == 2) | (reduction << 7), 1)
    } else {
        return None;
    };
    let border = border_word >> 30;
    if border > 2 {
        return None;
    }
    let axis = |shift: u32| match (address >> shift) & 7u32 {
        0 => Some(1), // WRAP
        1 => Some(2), // MIRROR
        2 => Some(3), // CLAMP
        3 => Some(5), // MIRROR_ONCE
        4 => Some(5), // Xbox MIRROR_ONCE_HALF_BORDER -> MIRROR_ONCE
        5 => Some(4), // Xbox HALF_BORDER -> BORDER
        6 => Some(4), // BORDER
        7 => Some(5), // Xbox MIRROR_ONCE_BORDER -> MIRROR_ONCE
        _ => None,
    };
    let bias_raw = (filters & 0x3fff).cast_signed() << 18 >> 18;
    let bias = if bias_raw == 0 { 0 } else { (bias_raw as f32 / 256.0).to_bits() };
    Some([filter, axis(0)?, axis(3)?, axis(6)?, bias, aniso, func, border, min_lod, max_lod, reg, space, visibility])
}

/// Match a literal state to a serialized D3D12 static sampler. The
/// compiler and root builder share this decoder instead of maintaining
/// independent (and potentially inconsistent) filter tables.
#[must_use]
pub fn matches_static(words: [u32; 4], sampler: &[u32; 13], compare: bool) -> bool {
    let Some(decoded) = descriptor(words, sampler[10], sampler[11], sampler[12], compare) else {
        return false;
    };
    same_state(&decoded, sampler)
}

/// Whether a serialized static sampler has the sampling state of a decoded
/// literal (the first ten fields: filter, addressing, bias, anisotropy,
/// comparison, border and LOD range; register, space and visibility are
/// binding identity). Console-only encodings are folded onto the desktop
/// states they sample as: half-border addressing is border, the mirror-once
/// variants are mirror-once, unsigned-integer border colors equal their
/// float counterparts, and an unbounded hardware MaxLOD equals any root
/// MaxLOD of at least 4095/256.
#[must_use]
pub fn same_state(decoded: &[u32; 13], sampler: &[u32; 13]) -> bool {
    let address = |mode: u32| match mode {
        6 => 4,
        7 | 8 => 5,
        other => other,
    };
    let border = |color: u32| match color {
        3 => 1,
        4 => 2,
        other => other,
    };
    let mut expected = [0u32; 10];
    expected.copy_from_slice(&sampler[..10]);
    for slot in &mut expected[1..=3] {
        *slot = address(*slot);
    }
    expected[7] = border(expected[7]);
    if decoded[9] == f32::MAX.to_bits() && f32::from_bits(sampler[9]) >= 4095.0 / 256.0 {
        expected[9] = decoded[9];
    }
    decoded[..10] == expected
}

/// Sampler words written only inside an EXEC-guarded block that the sampling
/// instruction directly follows:
///
/// ```text
/// s_mov  entry, exec          ; before any EXEC change
/// s_and_saveexec saved, entry
/// s_cbranch_execz restore
///   literal words ...
/// restore: s_mov exec, saved
/// image_sample ... words
/// ```
///
/// No path reaches the sample with other words: when the guard is skipped
/// every lane is inactive, and so is the sample. Wave32 and wave64 forms are
/// both recognized.
fn guarded_inline_words(
    ops: &[rdna2::Insn],
    image: usize,
    base: u8,
    clobbers: &dyn Fn(&rdna2::Insn, u8) -> bool,
) -> Option<[u32; 4]> {
    let restore = image.checked_sub(1)?;
    let r = &ops[restore];
    let [Opnd::Sgpr(saved)] = *r.src.as_slice() else {
        return None;
    };
    let wave32 = match r.mnemonic.as_str() {
        "s_mov_b32" => true,
        "s_mov_b64" => false,
        _ => return None,
    };
    if r.dst != [Opnd::ExecLo] {
        return None;
    }
    let target = |i: &rdna2::Insn| i.pc() + 4 + i.aux.imm * 4;
    let branch = ops[..restore].iter().rposition(|i| i.mnemonic == "s_cbranch_execz" && target(i) == r.pc())?;
    let guard = &ops[branch.checked_sub(1)?];
    let [Opnd::Sgpr(entry)] = *guard.src.as_slice() else {
        return None;
    };
    let saveexec = if wave32 { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
    if guard.mnemonic != saveexec || guard.dst != [Opnd::Sgpr(saved)] || saved == entry {
        return None;
    }
    let capture_name = if wave32 { "s_mov_b32" } else { "s_mov_b64" };
    let capture = ops[..branch - 1]
        .iter()
        .position(|i| i.mnemonic == capture_name && i.dst == [Opnd::Sgpr(entry)] && i.src == [Opnd::ExecLo])?;
    if ops[..capture].iter().any(|i| {
        i.mnemonic.contains("branch")
            || i.mnemonic.contains("exec")
            || i.mnemonic.starts_with("v_cmpx")
            || i.dst.iter().any(|d| matches!(d, Opnd::ExecLo | Opnd::ExecHi))
    }) {
        return None;
    }
    let pair_clobbered = |i: &rdna2::Insn, reg: u8| {
        clobbers(i, reg) || (!wave32 && reg.checked_add(1).is_some_and(|hi| clobbers(i, hi)))
    };
    if ops[capture + 1..branch - 1].iter().any(|i| pair_clobbered(i, entry)) {
        return None;
    }
    let jumps_elsewhere = ops.iter().enumerate().any(|(j, i)| {
        matches!(i.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_call_b64")
            || (i.enc == Enc::Sopp
                && matches!(i.op, 2 | 4..=9)
                && (target(i) <= ops[capture].pc()
                    || ((guard.pc() + 1..=ops[image].pc()).contains(&target(i)) && j != branch)))
    });
    if jumps_elsewhere {
        return None;
    }
    let block = &ops[branch + 1..restore];
    if block.iter().any(|i| i.mnemonic.contains("branch") || pair_clobbered(i, saved)) {
        return None;
    }
    let mut words = [0; 4];
    for (j, out) in (0u8..).zip(words.iter_mut()) {
        let reg = base.checked_add(j)?;
        let i = block.iter().rev().find(|op| clobbers(op, reg))?;
        if i.dst != [Opnd::Sgpr(reg)] {
            return None;
        }
        *out = match (i.mnemonic.as_str(), i.src.as_slice()) {
            ("s_movk_i32", []) => rdna2::low_word(i.aux.imm),
            ("s_mov_b32", [Opnd::ConstInt(v)]) => rdna2::low_word(*v),
            ("s_mov_b32", [Opnd::Literal(v)]) => *v,
            ("s_brev_b32", [Opnd::ConstInt(v)]) => rdna2::low_word(*v).reverse_bits(),
            ("s_brev_b32", [Opnd::Literal(v)]) => v.reverse_bits(),
            _ => return None,
        };
    }
    Some(words)
}

/// Every PC in this map refers to a native MIMG instruction whose sampler is
/// materialized entirely by scalar constant operations.
pub struct InlineSamplers {
    /// The distinct sampler descriptors, each as thirteen D3D12_STATIC_SAMPLER_DESC dwords.
    pub descriptors: Vec<[u32; 13]>,
    /// Each MIMG instruction's offset, with the index of its descriptor.
    pub sites: std::collections::BTreeMap<usize, u32>,
}

/// Classify literal states separately from the source registers. The native
/// compiler may fold several equal samplers to the same state, so a recovered
/// root uses private slots keyed by the descriptor words and comparison mode.
#[must_use]
pub fn sites(isa: &[u8], visibility: u32) -> Option<InlineSamplers> {
    classify(isa, visibility, false)
}

/// As [`sites`], leaving out samplers that are not literals the classifier knows.
#[must_use]
pub fn literal_sites(isa: &[u8], visibility: u32) -> Option<InlineSamplers> {
    classify(isa, visibility, true)
}

/// The private samplers of a program whose own root signature is unknown.
#[must_use]
pub fn rootless(shader: &[u8], stage: u32) -> Option<Vec<[u32; 13]>> {
    let d = Dxbc::parse(shader).ok()?;
    let c = d.chunk(b"DXIL")?;
    let dxil = shader.get(c.offset..c.offset + c.size)?;
    let programs = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = programs.as_slice() else { return None };
    Some(literal_sites(&fssm::decode(program).ok()?.isa, if stage == 0 { 5 } else { 0 })?.descriptors)
}

/// The start and target instruction indices of a local PC-relative far jump
/// (`s_getpc_b64` + `s_add_u32`/`s_sub_u32` + optional carry + `s_setpc_b64`).
fn local_jump(ops: &[rdna2::Insn], i: usize) -> Option<(usize, usize)> {
    let (getpc, target) = [4, 3].into_iter().filter(|&k| k <= i + 1).find_map(|k| {
        let getpc = i + 1 - k;
        let seq = &ops[getpc..=i];
        let to = (seq[0].pc()).checked_add(4)?.checked_add(rdna2::pc_relative_jump(seq)?)?;
        Some((getpc, to))
    })?;
    let target = ops.binary_search_by_key(&usize::try_from(target).ok()?, |op| op.offset).ok()?;
    Some((getpc, target))
}

fn classify(isa: &[u8], visibility: u32, partial: bool) -> Option<InlineSamplers> {
    use std::collections::{BTreeMap, BTreeSet};
    let ops = rdna2::disassemble(isa);
    if ops.len() > 131072 || !matches!(visibility, 0 | 1 | 5 | 6 | 7) {
        return None;
    }
    // Wave32 programs (EXEC manipulated only as 32-bit masks) write one SGPR
    // per lane mask: a compare or carry-out into s[n] leaves s[n + 1] intact.
    let wave32 = ops.iter().any(|op| op.mnemonic.ends_with("exec_b32"))
        && !ops.iter().any(|op| op.mnemonic.ends_with("exec_b64"));
    let is_carry_sdst = |op: &rdna2::Insn| {
        op.enc == Enc::Vop3
            && (op.mnemonic.contains("_co_")
                || matches!(
                    op.mnemonic.as_str(),
                    "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64"
                ))
    };
    let clobbers = |op: &rdna2::Insn, r: u8| {
        if wave32 && op.mnemonic.starts_with("v_cmp") {
            return op.dst.first() == Some(&Opnd::Sgpr(r));
        }
        if wave32 && is_carry_sdst(op) {
            return ((op.raw[0] >> 8) & 127) as u8 == r;
        }
        rdna2::clobbers_scalar(op, r)
    };
    // A local jump whose target the code computes from its own PC is a branch
    // unless another branch lands inside its PC-calculation sequence.
    let far_candidates: Vec<(usize, usize, usize)> = (0..ops.len())
        .filter_map(|i| {
            let (getpc, target) = local_jump(&ops, i)?;
            Some((getpc, i, target))
        })
        .collect();
    let jump = |op: &rdna2::Insn| matches!(op.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64");
    let mut successors = vec![[None; 2]; ops.len()];
    let mut branch_targets = BTreeSet::new();
    for (i, op) in ops.iter().enumerate() {
        let name = op.mnemonic.as_str();
        if name.starts_with("s_movrel")
            || name.starts_with("s_subvector_loop")
            || matches!(name, "s_call_b64" | "s_rfe_b64" | "s_trap")
        {
            return None;
        }
        // The target is unknown unless resolved as a local PC-relative far jump below.
        if jump(op) {
            continue;
        }
        if name.contains("branch") {
            if op.enc != Enc::Sopp || !matches!(op.op, 2 | 4..=9) {
                return None;
            }
            let to = (op.pc()).checked_add(4)?.checked_add(op.aux.imm.checked_mul(4)?)?;
            let target = ops.binary_search_by_key(&usize::try_from(to).ok()?, |i| i.offset).ok()?;
            successors[i][0] = Some(target);
            branch_targets.insert(target);
        }
        if i + 1 < ops.len() && name != "s_branch" && name != "s_endpgm" {
            successors[i][1] = Some(i + 1);
        }
    }
    for &(_, _, target) in &far_candidates {
        branch_targets.insert(target);
    }
    let mut resolved_far = BTreeSet::new();
    for (getpc, jump_at, target) in far_candidates {
        if !(getpc + 1..=jump_at).any(|k| branch_targets.contains(&k)) {
            successors[jump_at][0] = Some(target);
            resolved_far.insert(jump_at);
        }
    }
    // A loop header can follow an unconditional branch and alignment NOPs.
    // Such padding has no path from entry and cannot define a sampler word.
    let mut incoming = vec![Vec::new(); ops.len()];
    let mut reachable = vec![false; ops.len()];
    let mut work = vec![0];
    let mut entries = BTreeSet::new();
    if ops.iter().enumerate().any(|(i, op)| jump(op) && !resolved_far.contains(&i)) {
        // Jump targets are code that follows an unconditional transfer.
        let mut open = false;
        for (i, op) in ops.iter().enumerate() {
            if open && op.mnemonic != "s_nop" {
                entries.insert(i);
                open = false;
            }
            open |= jump(op) || matches!(op.mnemonic.as_str(), "s_branch" | "s_endpgm");
        }
        work.extend(&entries);
    }
    while let Some(pc) = work.pop() {
        if std::mem::replace(reachable.get_mut(pc)?, true) {
            continue;
        }
        for target in successors[pc].into_iter().flatten() {
            incoming[target].push(pc);
            work.push(target);
        }
    }
    // A wave64 mask occupies an even-aligned pair, so an odd VOP3 comparison
    // destination proves one-word masks throughout the program.
    let one_word = ops.iter().any(|op| {
        op.enc == Enc::Vop3 && op.mnemonic.starts_with("v_cmp_") && matches!(op.dst[..], [Opnd::Sgpr(n)] if n & 1 != 0)
    });
    // Accept a literal only if every reaching definition supplies exactly
    // that value, including loop backedges and moves between SGPRs.
    let reaching = |pc: usize, reg: u8| -> Option<u32> {
        if pc == 0 || entries.contains(&pc) {
            return None; // No reaching definition at program entry.
        }
        let mut literal = None;
        let mut seen = BTreeSet::new();
        let mut pending: Vec<_> = incoming[pc].iter().map(|&i| (i, reg)).collect();
        while let Some((i, mut r)) = pending.pop() {
            if !seen.insert((i, r)) {
                continue;
            }
            let op = &ops[i];
            // One-word compare masks leave the next register alone.
            let mask = one_word && op.enc == Enc::Vop3 && op.mnemonic.starts_with("v_cmp") && op.dst != [Opnd::Sgpr(r)];
            if clobbers(op, r) && !mask {
                let value = if op.mnemonic == "s_mov_b64" && op.enc == Enc::Sop1 {
                    // Resolve the requested half of an ordinary SGPR pair
                    // copy using pre-instruction definitions, including overlap.
                    let [Opnd::Sgpr(dst)] = op.dst[..] else { return None };
                    let [Opnd::Sgpr(src)] = op.src[..] else { return None };
                    if dst > 104 || src > 104 || dst % 2 != 0 || src % 2 != 0 {
                        return None;
                    }
                    let half = r.checked_sub(dst)?;
                    if half > 1 {
                        return None;
                    }
                    r = src.checked_add(half)?;
                    None
                } else {
                    if op.dst != [Opnd::Sgpr(r)] {
                        return None;
                    }
                    match (op.mnemonic.as_str(), op.src.as_slice()) {
                        ("s_movk_i32", []) => Some(rdna2::low_word(op.aux.imm)),
                        ("s_mov_b32", [Opnd::ConstInt(v)]) => Some(rdna2::low_word(*v)),
                        ("s_mov_b32", [Opnd::Literal(v)]) => Some(*v),
                        ("s_brev_b32", [Opnd::ConstInt(v)]) => Some(rdna2::low_word(*v).reverse_bits()),
                        ("s_brev_b32", [Opnd::Literal(v)]) => Some(v.reverse_bits()),
                        ("s_mov_b32", [Opnd::Sgpr(src)]) => {
                            r = *src;
                            None
                        }
                        _ => return None,
                    }
                };
                if let Some(value) = value {
                    if literal.replace(value).is_some_and(|last| last != value) {
                        return None;
                    }
                    continue;
                }
            }
            if i == 0 || incoming[i].is_empty() || entries.contains(&i) {
                return None;
            }
            pending.extend(incoming[i].iter().map(|&pred| (pred, r)));
        }
        literal
    };
    let mut states = BTreeMap::new();
    for (i, op) in ops.iter().enumerate().filter(|(_, op)| {
        op.enc == Enc::Mimg
            && (op.mnemonic.starts_with("image_sample")
                || op.mnemonic.starts_with("image_gather")
                || op.mnemonic == "image_get_lod")
    }) {
        let Opnd::Sgpr(base) = *op.src.last()? else {
            return None;
        };
        let mut words = [0; 4];
        let mut literal = (0u8..).zip(words.iter_mut()).all(|(n, word)| {
            let value = base.checked_add(n).and_then(|reg| reaching(i, reg));
            if let Some(v) = value {
                *word = v;
            }
            value.is_some()
        });
        if !literal && let Some(guarded) = guarded_inline_words(&ops, i, base, &clobbers) {
            words = guarded;
            literal = true;
        }
        // A sampler loaded from a descriptor keeps the binding it came from.
        let compare = comparison(op.op);
        if !literal || descriptor(words, 0, 32765, visibility, compare).is_none() {
            if !partial {
                return None;
            }
            continue;
        }
        states.insert(op.offset, (words, compare));
    }
    let unique: BTreeSet<_> = states.values().copied().collect();
    if unique.is_empty() || unique.len() > 128 {
        return None;
    }
    let mut descriptors = Vec::new();
    let mut slots = BTreeMap::new();
    for (words, compare) in unique {
        let slot = u32::try_from(descriptors.len()).ok()?;
        descriptors.push(descriptor(words, slot, 32765, visibility, compare)?);
        slots.insert((words, compare), slot);
    }
    Some(InlineSamplers { descriptors, sites: states.into_iter().map(|(pc, words)| (pc, slots[&words])).collect() })
}

/// Validate original static sampler declarations in both PSV and FSSM before
/// synthesizing omitted pixel or compute static samplers. Dynamic heap samplers require
/// the guest's actual sampler heap.
#[must_use]
pub fn private(shader: &[u8], stage: u32) -> Option<Vec<[u32; 13]>> {
    validated_private(shader, stage).or_else(|| rootless_private(shader, stage))
}

/// The private samplers xshader declares for a root-less program (no RTS0)
/// with more than one PSV sampler: every literal sampling site, exactly as
/// `literal_sites` assigns them (hlsl.rs `private_samplers`). The host root must carry
/// the same descriptors, whatever else the shader's samplers come from.
#[must_use]
pub fn rootless_private(shader: &[u8], stage: u32) -> Option<Vec<[u32; 13]>> {
    let d = Dxbc::parse(shader).ok()?;
    if d.chunk(b"RTS0").is_some() || !matches!(stage, 0 | 5) {
        return None;
    }
    let chunk = |tag| {
        let c = d.chunk(tag)?;
        shader.get(c.offset..c.offset + c.size)
    };
    let dxil = chunk(b"DXIL")?;
    if word(dxil, 0)? >> 16 != stage {
        return None;
    }
    let psv = chunk(b"PSV0")?;
    let resources = psv.get(4usize.checked_add(word(psv, 0)? as usize)?..)?;
    let count = word(resources, 0)? as usize;
    if count == 0 {
        return None;
    }
    let stride = word(resources, 4)? as usize;
    if count > 128 || stride < 16 {
        return None;
    }
    let samplers = resources
        .get(8..)?
        .get(..count.checked_mul(stride)?)?
        .chunks_exact(stride)
        .filter(|r| word(r, 0) == Some(1))
        .count();
    if samplers < 2 {
        return None;
    }
    let programs = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = programs.as_slice() else {
        return None;
    };
    Some(literal_sites(&fssm::decode(program).ok()?.isa, if stage == 0 { 5 } else { 0 })?.descriptors)
}

fn validated_private(shader: &[u8], stage: u32) -> Option<Vec<[u32; 13]>> {
    let d = Dxbc::parse(shader).ok()?;
    let chunk = |tag| {
        let c = d.chunk(tag)?;
        shader.get(c.offset..c.offset + c.size)
    };
    let dxil = chunk(b"DXIL")?;
    // Heap-indexing pixel programs qualify too: `sites`/`literal_sites` gives
    // private slots only to literal samplers, never to samplers read from either heap.
    if !matches!(stage, 0 | 5) || word(dxil, 0)? >> 16 != stage {
        return None;
    }
    let psv = chunk(b"PSV0")?;
    let resources = psv.get(4usize.checked_add(word(psv, 0)? as usize)?..)?;
    let count = word(resources, 0)? as usize;
    let stride = word(resources, 4)? as usize;
    if count > 128 || stride < 16 {
        return None;
    }
    let mut names = std::collections::BTreeSet::new();
    for r in resources.get(8..)?.get(..count.checked_mul(stride)?)?.chunks_exact(stride) {
        if word(r, 0)? == 1 && (word(r, 8)? != word(r, 12)? || word(r, 4)? == 32765 || !names.insert(word(r, 8)?)) {
            return None;
        }
    }
    if names.is_empty() {
        return None;
    }
    let programs = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = programs.as_slice() else {
        return None;
    };
    for row in compute_table::records(program)?.filter(|r| r[0] == 0x401) {
        if !names.remove(&row[2]) {
            return None;
        }
    }
    if !names.is_empty() {
        return None;
    }
    // Strict first; a program mixing literal and table/heap samplers gets private slots for
    // its literal sites only (xshader's `private_samplers` makes the same fallback).
    let isa = fssm::decode(program).ok()?.isa;
    let visibility = if stage == 0 { 5 } else { 0 };
    Some(sites(&isa, visibility).or_else(|| literal_sites(&isa, visibility))?.descriptors)
}

/// Static samplers a pixel shader declares in PSV and FSSM and carries as literal
/// states, but that the title's root signature leaves out. The console compiles a
/// static sampler into the program, so a title can drop it from the root it creates
/// pipelines with; the host needs it back.
///
/// Each one takes a sampler register the shader declares and the root does not
/// cover, so the returned descriptors can be appended to the root's own.
#[must_use]
pub fn omitted(shader: &[u8], root: &crate::rootsig::RootSig) -> Option<Vec<[u32; 13]>> {
    let d = Dxbc::parse(shader).ok()?;
    let chunk = |tag| {
        let c = d.chunk(tag)?;
        shader.get(c.offset..c.offset + c.size)
    };
    let dxil = chunk(b"DXIL")?;
    // Samplers indexed from the sampler heap need the guest's actual heap.
    if word(dxil, 0)? >> 16 != 0 || u64::from_le_bytes(chunk(b"SFI0")?.try_into().ok()?) & (3 << 25) != 0 {
        return None;
    }
    let psv = chunk(b"PSV0")?;
    let resources = psv.get(4usize.checked_add(word(psv, 0)? as usize)?..)?;
    let count = word(resources, 0)? as usize;
    let stride = word(resources, 4)? as usize;
    if count > 128 || stride < 16 {
        return None;
    }
    let mut declared = Vec::new();
    for r in resources.get(8..)?.get(..count.checked_mul(stride)?)?.chunks_exact(stride) {
        if word(r, 0)? == 1 {
            if word(r, 8)? != word(r, 12)? {
                return None;
            }
            declared.push((word(r, 8)?, word(r, 4)?));
        }
    }
    let programs = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = programs.as_slice() else {
        return None;
    };
    let recorded: Vec<_> = compute_table::records(program)?.filter(|r| r[0] == 0x401).map(|r| r[2]).collect();
    omitted_states(&fssm::decode(program).ok()?.isa, &declared, &recorded, &root.static_samplers)
}

/// Literal sampler states a shader stage carries that no static sampler of `root`
/// visible to it has. The console compiled these words into the program, so they
/// decide how it samples even where the root it runs under names another state, or
/// the program indexes a descriptor heap and `omitted` cannot rely on its declarations.
///
/// Each state takes a register of the private space 32765, in the order
/// `literal_sites` lists them, so the returned descriptors can be appended to
/// the root's own. The registers follow every sampler register the root uses in
/// any space: a translation names a sampler by its register. It finds these by
/// state in the root it reads.
#[must_use]
pub fn unmatched(shader: &[u8], stage: u32, root: &crate::rootsig::RootSig) -> Option<Vec<[u32; 13]>> {
    let first = private_base(root)?;
    let d = Dxbc::parse(shader).ok()?;
    let c = d.chunk(b"DXIL")?;
    let dxil = shader.get(c.offset..c.offset + c.size)?;
    let visibility = match stage {
        0 => 5,
        1 => 1,
        5 => 0,
        13 => 7,
        14 => 6,
        _ => return None,
    };
    if word(dxil, 0)? >> 16 != stage {
        return None;
    }
    let programs = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = programs.as_slice() else {
        return None;
    };
    unmatched_states(&fssm::decode(program).ok()?.isa, visibility, &root.static_samplers, first)
}

/// The register after every sampler register the root uses, static or in a table.
fn private_base(root: &crate::rootsig::RootSig) -> Option<u32> {
    use crate::rootsig::RootParamKind;
    let mut first = 0u32;
    for s in &root.static_samplers {
        first = first.max(s[10].checked_add(1)?);
    }
    for param in &root.params {
        if let RootParamKind::Table(ranges) = &param.kind {
            for r in ranges.iter().filter(|r| r.range_type == 3) {
                first = first.max(r.base_register.checked_add(r.num)?);
            }
        }
    }
    Some(first)
}

fn unmatched_states(isa: &[u8], visibility: u32, statics: &[[u32; 13]], first: u32) -> Option<Vec<[u32; 13]>> {
    // A root with no static samplers is recovered whole by `pixel` and `private`
    // when every sampler is a literal; one that also reads samplers from a table
    // takes its literal states here. One with private samplers was built here
    // already. At most 128 distinct literal states each take a register from `first`.
    if (statics.is_empty() && sites(isa, visibility).is_some())
        || statics.iter().any(|s| s[11] == 32765)
        || first.checked_add(128).is_none()
    {
        return None;
    }
    let visible = |s: &&[u32; 13]| s[12] == 0 || s[12] == visibility;
    let missing: Vec<_> = literal_sites(isa, visibility)?
        .descriptors
        .into_iter()
        .filter(|state| !statics.iter().filter(visible).any(|s| same_state(state, s)))
        .zip(first..)
        .map(|(mut state, register)| {
            state[10] = register;
            state
        })
        .collect();
    (!missing.is_empty()).then_some(missing)
}

fn omitted_states(
    isa: &[u8],
    declared: &[(u32, u32)],
    recorded: &[u32],
    statics: &[[u32; 13]],
) -> Option<Vec<[u32; 13]>> {
    use std::collections::BTreeSet;
    // A root with no static samplers is recovered whole by `pixel` and `private`.
    if statics.is_empty() || statics.iter().any(|s| s[11] == 32765) {
        return None;
    }
    // PSV and FSSM must name the same static samplers, each register once.
    let names: BTreeSet<_> = declared.iter().map(|&(register, _)| register).collect();
    if names.len() != declared.len()
        || recorded.len() != declared.len()
        || recorded.iter().copied().collect::<BTreeSet<_>>() != names
        || declared.iter().any(|&(_, space)| space == 32765)
    {
        return None;
    }
    let pixel = |s: &&[u32; 13]| matches!(s[12], 0 | 5);
    let mut free: Vec<_> = declared
        .iter()
        .filter(|&&(register, space)| !statics.iter().filter(pixel).any(|s| (s[10], s[11]) == (register, space)))
        .map(|&(register, space)| (space, register))
        .collect();
    free.sort_unstable();
    let states = literal_sites(isa, 5)?.descriptors;
    let missing: Vec<_> =
        states.into_iter().filter(|state| !statics.iter().filter(pixel).any(|s| same_state(state, s))).collect();
    // Every missing state needs a declared register of its own. Which of several
    // takes which is only a name: the translation reads the same root.
    if missing.is_empty() || missing.len() > free.len() {
        return None;
    }
    Some(
        missing
            .into_iter()
            .zip(free)
            .map(|(mut state, (space, register))| {
                state[10] = register;
                state[11] = space;
                state
            })
            .collect(),
    )
}

#[cfg(test)]
#[path = "tests/inline_sampler.rs"]
mod tests;
