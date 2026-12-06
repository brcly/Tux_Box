//! Structured vertex selections with read-only resource accesses. A host
//! invocation follows its own mask bit; wave scalar state cannot escape a join.
use super::*;
use std::ops::Range;

struct Arm {
    range: Range<usize>,
    children: Vec<Region>,
}

struct Region {
    start: usize,
    end: usize,
    saved: u8,
    owns_save: bool,
    arms: [Arm; 2],
    writes: BTreeSet<Reg>,
}

fn pair(op: &Opnd) -> Option<u8> {
    match *op {
        Opnd::Sgpr(n @ 0..=104) if n.is_multiple_of(2) => Some(n),
        Opnd::Sgpr(_)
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
        | Opnd::Temp(_) => None,
    }
}

fn scalar_writes(ins: &Insn) -> impl Iterator<Item = Reg> + '_ {
    (0..106).filter(|&n| crate::rdna2::clobbers_scalar(ins, n)).map(Reg::S)
}

pub(super) fn writes_vcc(ins: &Insn) -> bool {
    !ins.mnemonic.starts_with("v_cmpx_")
        && (ins.dst.iter().any(|dst| matches!(dst, Opnd::VccLo | Opnd::VccHi))
            || ins.mnemonic.starts_with("v_div_scale_"))
}

fn ordinary(l: &Lowering, at: usize) -> bool {
    let ins = &l.em.insns[at];
    let m = ins.mnemonic.as_str();
    if matches!(m, "s_nop" | "v_nop" | "s_waitcnt") {
        return true;
    }
    if ins.enc == Enc::Smem && (ins.op <= 4 || (8..=12).contains(&ins.op))
        || ins.enc == Enc::Mubuf && m.starts_with("buffer_load_")
        || ins.enc == Enc::Mimg && matches!(m, "image_load" | "image_load_mip")
    {
        // Resource lowering still checks the complete descriptor and operands.
        // UAV reads are excluded: other invocations may write those resources.
        return l.em.res.get(&at).is_some_and(|views| {
            views.iter().all(|view| {
                matches!(
                    view,
                    Res::HeapLoad(_)
                        | Res::HeapBuffer(_)
                        | Res::HeapRaw(_)
                        | Res::HeapTexture(_, _)
                        | Res::Cb(_)
                        | Res::CbDyn(_)
                        | Res::Tex(_, _)
                        | Res::Buf(_, false)
                        | Res::Raw(_, false)
                        | Res::TBuf(_, false)
                        | Res::CodeTbl
                )
            })
        });
    }
    if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc) {
        return !m.starts_with("v_cmpx_")
            && !crate::hlsl::is_quad_exchange(ins)
            && (matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)]) || m.starts_with("v_cmp_") && m.ends_with("32"));
    }
    alu::scalar_word_alu(ins)
        || ins.enc == Enc::Sopc && m.ends_with("32")
        || ins.enc == Enc::Sopk && m.starts_with("s_cmpk_") && m.ends_with("32")
        || matches!(m, "s_mov_b64" | "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64")
            && ins.dst.first().and_then(pair).is_some()
}

fn arm(
    l: &Lowering,
    range: Range<usize>,
    token: usize,
    aliases: &mut BTreeMap<u8, usize>,
    depth: usize,
    shared_restore: Option<u8>,
) -> Option<Arm> {
    let mut children = Vec::new();
    let mut at = range.start;
    while at < range.end {
        let ins = &l.em.insns[at];
        if ins.mnemonic == "s_and_saveexec_b64" || kill::supported_comparison(ins) {
            let child = plan(l, at, range.end, token, aliases, depth + 1, shared_restore)?;
            at = child.end + 1;
            children.push(child);
            continue;
        }
        if !ordinary(l, at) {
            return None;
        }
        aliases.retain(|&n, _| !(0..2).any(|k| crate::rdna2::clobbers_scalar(ins, n + k)));
        if ins.mnemonic == "s_mov_b64" && ins.src == [Opnd::ExecLo] {
            aliases.insert(pair(ins.dst.first()?)?, token);
        }
        at += 1;
    }
    Some(Arm { range, children })
}

fn plan(
    l: &Lowering,
    start: usize,
    limit: usize,
    token: usize,
    aliases: &mut BTreeMap<u8, usize>,
    depth: usize,
    shared_restore: Option<u8>,
) -> Option<Region> {
    if depth > 64 {
        return None;
    }
    let code = &l.em.insns;
    let ins = code.get(start)?;
    let owns_save = ins.mnemonic == "s_and_saveexec_b64";
    if !owns_save && !kill::supported_comparison(ins) {
        return None;
    }
    let skip = code.get(start + 1)?;
    if skip.mnemonic != "s_cbranch_execz" || skip.aux.imm <= 0 {
        return None;
    }
    let middle = branch::target(code, skip).ok()?;
    if middle > limit || middle == limit && shared_restore.is_none() {
        return None;
    }
    let split = &code[middle];
    let (end, other) = if split.mnemonic == "s_andn2_b64" && split.dst == [Opnd::ExecLo] {
        let skip = code.get(middle + 1)?;
        if skip.mnemonic != "s_cbranch_execz" || skip.aux.imm <= 0 {
            return None;
        }
        let end = branch::target(code, skip).ok()?;
        (end, middle + 2..end)
    } else {
        (middle, middle..middle)
    };
    if end > limit || end == limit && shared_restore.is_none() {
        return None;
    }
    let restore = &code[end];
    let saved = pair(restore.src.first()?)?;
    if restore.mnemonic != "s_mov_b64"
        || restore.dst != [Opnd::ExecLo]
        || middle != end && split.src != [Opnd::Sgpr(saved), Opnd::ExecLo]
    {
        return None;
    }
    if owns_save {
        if ins.dst != [Opnd::Sgpr(saved)] {
            return None;
        }
        aliases.insert(saved, token);
    }
    let shared = end == limit && middle == end && shared_restore == Some(saved) && !owns_save;
    if !shared && aliases.get(&saved) != Some(&token) || !aliases.contains_key(&saved) {
        return None;
    }
    let saved_token = aliases[&saved];
    let entry = aliases.clone();
    let mut left = entry.clone();
    let first = arm(l, start + 2..middle, start + 1, &mut left, depth, (middle == end).then_some(saved))?;
    if left.get(&saved) != Some(&saved_token) {
        return None;
    }
    let mut right = entry;
    // Scalar writes from a prior arm are wave-wide, even for a vertex which
    // skipped it. A saved mask overwritten there cannot identify this entry.
    let first_writes: BTreeSet<_> = code[first.range.clone()].iter().flat_map(scalar_writes).collect();
    right.retain(|&n, _| !(0..2).any(|k| first_writes.contains(&Reg::S(n + k))));
    let second = arm(l, other, start + 1, &mut right, depth, None)?;
    if right.get(&saved) != Some(&saved_token) {
        return None;
    }
    let writes: BTreeSet<_> = [first.range.clone(), second.range.clone()]
        .into_iter()
        .flat_map(|r| code[r].iter().flat_map(scalar_writes))
        .collect();
    aliases.retain(|&n, _| !(0..2).any(|k| writes.contains(&Reg::S(n + k))));
    Some(Region { start, end, saved, owns_save, arms: [first, second], writes })
}

fn mask(l: &mut Lowering, block: usize, op: &Opnd, defs: &BTreeMap<Reg, Defined>) -> Result<Value, String> {
    match *op {
        Opnd::ConstInt(-1) | Opnd::ExecLo => return Ok(l.dx.i32(1)),
        Opnd::ConstInt(0) => return Ok(l.dx.i32(0)),
        Opnd::VccLo if matches!(defs.get(&Reg::VccLo), Some(Defined::VertexPredicate { word: 0, .. })) => {
            return Ok(l.body.read(Reg::VccLo, block));
        }
        Opnd::Sgpr(_)
        | Opnd::Vgpr(_)
        | Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_) => {}
    }
    if let Some(n) = pair(op) {
        if (0..2).all(|k| defs.get(&Reg::S(n + k)) == Some(&Defined::VertexExec(k))) {
            return Ok(l.dx.i32(1));
        }
        if let Some(&Defined::VertexPredicate { word: 0, uniform }) = defs.get(&Reg::S(n))
            && defs.get(&Reg::S(n + 1)) == Some(&Defined::VertexPredicate { word: 1, uniform })
        {
            return Ok(l.body.read(Reg::S(n), block));
        }
    }
    Err("direct: unverified vertex selection mask".into())
}

fn instruction(l: &mut Lowering, block: usize, ins: &Insn, defs: &mut BTreeMap<Reg, Defined>) -> Result<(), String> {
    if matches!(ins.mnemonic.as_str(), "s_nop" | "v_nop" | "s_waitcnt") {
        return Ok(());
    }
    if ins.enc == Enc::Sopc || ins.enc == Enc::Sopk && ins.mnemonic.starts_with("s_cmpk_") {
        for op in if ins.enc == Enc::Sopc { &ins.src } else { &ins.dst } {
            l.check_raster_operand(op, defs)?;
        }
        l.instruction(l.current, block)?;
        defs.insert(Reg::Scc, Defined::Word);
        return Ok(());
    }
    if ins.mnemonic == "s_cselect_b32" && !defs.contains_key(&Reg::Scc) {
        return Err("direct: vertex arm select needs a defined SCC".into());
    }
    if !resources::lower(l, block, ins, defs, None)? && !vertex::uniform_instruction(l, block, ins, defs)? {
        let dst = l.raster_alu(block, ins, defs)?;
        defs.insert(dst, Defined::Word);
        if matches!(dst, Reg::S(_)) {
            // An arithmetic SCC must be established by a supported comparison.
            defs.remove(&Reg::Scc);
        }
    }
    if let [Opnd::Vgpr(n)] = ins.dst.as_slice() {
        // Uniform inputs selected by a varying mask do not establish a
        // wave-uniform result after reconvergence.
        if defs.get(&Reg::V(*n)) == Some(&Defined::WaveUniform) {
            defs.insert(Reg::V(*n), Defined::Word);
        }
    }
    Ok(())
}

fn emit(
    l: &mut Lowering,
    block: usize,
    region: &Region,
    defs: &mut BTreeMap<Reg, Defined>,
    conditions: &mut Vec<Value>,
) -> Result<usize, String> {
    let code = &l.em.insns;
    // RDNA2 CMPX writes EXEC alone. Keep an incoming VCC when every arm
    // leaves it untouched; a conditional write still cannot escape this join.
    let writes_vcc = code[region.start..region.end].iter().any(writes_vcc);
    l.current = region.start;
    let bits = if region.owns_save {
        let src = code[region.start].src.first().ok_or("direct: missing vertex selection mask")?;
        let bits = mask(l, block, src, defs)?;
        for k in 0..2 {
            defs.insert(Reg::S(region.saved + k), Defined::VertexExec(k));
        }
        defs.remove(&Reg::Scc);
        bits
    } else {
        kill::compare(l, block, &code[region.start], defs)?
    };
    let zero = l.dx.i32(0);
    let condition = l.compare(block, Predicate::Ne, bits, zero);
    conditions.push(condition);
    let (yes, no) = branch::fork(l, block, condition);
    l.body.seal(no);
    let join = l.body.add_block();
    if writes_vcc {
        defs.remove(&Reg::VccLo);
        defs.remove(&Reg::VccHi);
    }
    defs.remove(&Reg::Scc);
    let mut results = [defs.clone(), defs.clone()];
    let mut prior_writes = BTreeSet::new();
    for ((arm, mut path), defs) in region.arms.iter().zip([yes, no]).zip(&mut results) {
        defs.retain(|reg, _| !prior_writes.contains(reg));
        let one = l.dx.i32(1);
        l.body.write(Reg::ExecLo, path, one);
        let mut children = arm.children.iter().peekable();
        let mut at = arm.range.start;
        while at < arm.range.end {
            if children.peek().is_some_and(|child| child.start == at) {
                let child = children.next().expect("planned vertex region");
                path = emit(l, path, child, defs, conditions)?;
                at = child.end + 1;
            } else {
                l.current = at;
                instruction(l, path, &code[at], defs)?;
                at += 1;
            }
        }
        prior_writes.extend(code[arm.range.clone()].iter().flat_map(scalar_writes));
        l.body.push(path, Instruction::Branch(join.try_into().expect("vertex join")), None);
        l.body.add_edge(path, join);
    }
    let [mut left, right] = results;
    branch::merge_defs(&mut left, &right, &BTreeSet::new(), false);
    left.retain(|reg, _| !region.writes.contains(reg));
    left.remove(&Reg::Scc);
    if writes_vcc {
        left.remove(&Reg::VccLo);
        left.remove(&Reg::VccHi);
    }
    *defs = left;
    l.body.seal(join);
    let one = l.dx.i32(1);
    l.body.write(Reg::ExecLo, join, one);
    Ok(join)
}

pub(super) fn lower(
    l: &mut Lowering,
    block: usize,
    defs: &mut BTreeMap<Reg, Defined>,
    next_branch: Option<usize>,
) -> Result<Option<(usize, usize, Vec<Value>)>, String> {
    let mut aliases = (0..=104u8)
        .step_by(2)
        .filter(|&n| (0..2).all(|k| defs.get(&Reg::S(n + k)) == Some(&Defined::VertexExec(k))))
        .map(|n| (n, 0))
        .collect();
    let limit = next_branch.unwrap_or(l.em.insns.len());
    let Some(region) = plan(l, l.current, limit, 0, &mut aliases, 0, None) else { return Ok(None) };
    let mut conditions = Vec::new();
    let join = emit(l, block, &region, defs, &mut conditions)?;
    Ok(Some((region.end, join, conditions)))
}
