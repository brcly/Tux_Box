//! A compare can remove covered lanes immediately before the final exports.
//! The SCC branch skips those exports when the entire wave is dead.
use super::*;

fn scheduling(code: &[Insn]) -> &[Insn] {
    let start = code.iter().position(|op| !matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop"));
    &code[start.unwrap_or(code.len())..]
}

pub(super) fn supported_comparison(cmp: &Insn) -> bool {
    (cmp.enc == Enc::Vopc || cmp.enc == Enc::Vop3 && cmp.dst == [Opnd::ExecLo])
        && (cmp.aux.sdwa.is_none() || alu::sdwa_comparison(cmp))
        && cmp.mnemonic.starts_with("v_cmpx_")
        && !cmp.mnemonic.contains("_class_")
        && ["_f32", "_f16", "_u32", "_i32", "_u64", "_i64"].iter().any(|suffix| cmp.mnemonic.ends_with(suffix))
}

/// Compare under the current EXEC. A 64-bit register operand consumes both
/// words, even when comparison with a literal only changes its upper word.
pub(super) fn compare(
    l: &mut Lowering,
    block: usize,
    cmp: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<Value, String> {
    if !supported_comparison(cmp) {
        return Err("direct: unsupported pixel kill selection".into());
    }
    l.raster_compare_operands(cmp, defined)?;
    l.instruction(l.current, block)?;
    Ok(l.body.read(Reg::ExecLo, block))
}

pub(super) fn lower(
    l: &mut Lowering,
    block: usize,
    quad: &mut quad::QuadExec,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<Option<Value>, String> {
    let [cmp, subtract, branch, apply, tail @ ..] = &l.em.insns[l.current..] else { return Ok(None) };
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let words = if narrow { 1 } else { 2 };
    let [survivors @ Opnd::Sgpr(reg)] = subtract.dst.as_slice() else { return Ok(None) };
    let [saved, live] = apply.src.as_slice() else { return Ok(None) };
    if l.em.insns[..l.current].iter().any(|op| op.enc == Enc::Exp)
        || !supported_comparison(cmp)
        || subtract.mnemonic != if narrow { "s_andn2_b32" } else { "s_andn2_b64" }
        || subtract.src != [*survivors, Opnd::ExecLo]
        || !quad.saved_coverage(*survivors, words)
        || branch.mnemonic != "s_cbranch_scc0"
        || branch.aux.imm <= 0
        || apply.mnemonic != if narrow { "s_and_b32" } else { "s_and_b64" }
        || apply.dst != [Opnd::ExecLo]
        || live != survivors
        || saved == survivors
        || !quad.saved_coverage(*saved, words)
    {
        return Ok(None);
    }
    let target = branch.pc() + 4 + 4 * branch.aux.imm;
    let Some(jump) = tail.iter().position(|op| op.pc() == target) else { return Ok(None) };
    let (stores, empty) = tail.split_at(jump);
    let [restore, rest @ ..] = scheduling(empty) else { return Ok(None) };
    let [null, rest @ ..] = scheduling(rest) else { return Ok(None) };
    let [end, ..] = scheduling(rest) else { return Ok(None) };
    let [body @ .., last, done] = stores else { return Ok(None) };
    if done.mnemonic != "s_endpgm"
        || last.enc != Enc::Exp
        || last.raw[0] & 0x1800 != 0x1800
        || !body.iter().all(|op| matches!(op.mnemonic.as_str(), "v_mov_b32" | "v_cvt_pkrtz_f16_f32" | "s_nop" | "exp"))
        || restore.mnemonic != if narrow { "s_mov_b32" } else { "s_mov_b64" }
        || restore.dst != [Opnd::ExecLo]
        || restore.src != [*survivors]
        || null.enc != Enc::Exp
        || null.aux.imm != 9
        || null.aux.mask != 0
        || null.raw[0] & 0x1800 != 0x1800
        || end.mnemonic != "s_endpgm"
    {
        return Ok(None);
    }
    let bits = compare(l, block, cmp, defined)?;
    let zero = l.dx.i32(0);
    let killed = l.compare(block, Predicate::Ne, bits, zero);
    let discard = l.dx.op("dx.op.discard", l.dx.t.void, &[l.dx.t.i1], &[Attr::NoUnwind]);
    let call = l.dx.call(discard, 82, &[killed]);
    l.body.push(block, call, None);
    // Discard controls coverage on the host. Remaining lanes follow the color/depth arm.
    l.body.write(Reg::ExecLo, block, quad.coverage());
    quad.clobber(*reg, words);
    for k in 0..words {
        defined.remove(&Reg::S(*reg + k));
    }
    Ok(Some(killed))
}

/// A wave with no surviving coverage takes the terminal null-export arm. In the
/// live arm, killed lanes can still supply derivatives to neighboring survivors.
pub(super) fn guarded(
    l: &mut Lowering,
    block: usize,
    quad: &mut quad::QuadExec,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<(Value, Value), String> {
    let reg = survivor_register(l, l.current)?;
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let cmp = &l.em.insns[l.current];
    let selected = quad.select_survivor_kill(l, block, cmp, reg, defined)?;
    let (killed, alive) = quad.survivor_guard(l, block, reg, if narrow { 1 } else { 2 }, selected, defined)?;
    Ok((killed, alive))
}

/// EXECNZ can guard the subtraction itself. Along the empty edge the kill
/// mask is zero, so subtracting it preserves every survivor. The live edge's
/// temporary WQM and EXEC writes are both overwritten at the common restore.
pub(super) fn empty_guard_live(l: &Lowering, at: usize) -> Option<u8> {
    let code = &l.em.insns;
    let [cmp, nonempty, empty, subtract, dead, expand, restrict, taken, ..] = &code[at..] else { return None };
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let and = if narrow { "s_and_b32" } else { "s_and_b64" };
    let wqm = if narrow { "s_wqm_b32" } else { "s_wqm_b64" };
    let [keep @ Opnd::Sgpr(live)] = subtract.dst.as_slice() else { return None };
    let [tmp @ Opnd::Sgpr(_)] = expand.dst.as_slice() else { return None };
    let target = |op: &Insn| branch::target(code, op).ok();
    if !supported_comparison(cmp)
        || nonempty.mnemonic != "s_cbranch_execnz"
        || target(nonempty)? != at + 3
        || empty.mnemonic != "s_branch"
        || taken.mnemonic != "s_branch"
        || expand.mnemonic != wqm
        || expand.src != [*keep]
        || keep == tmp
        || restrict.mnemonic != and
        || restrict.dst != [Opnd::ExecLo]
        || restrict.src != [Opnd::ExecLo, *tmp]
        || !super::mask_flow::null_exit(code, at + 4, target(dead)?, narrow)
        || code[..at].iter().any(|op| op.enc == Enc::Exp)
    {
        return None;
    }
    let join = target(taken)?;
    let mut skip = target(empty)?;
    if skip <= at + 7 || join + 1 >= code.len() {
        return None;
    }
    while skip < join {
        let op = &code[skip];
        skip = match op.mnemonic.as_str() {
            "s_branch" => target(op).filter(|&next| next > skip)?,
            "s_nop" => skip + 1,
            _ => return None,
        };
    }
    let again = &code[join];
    let restore = &code[join + 1];
    if skip != join
        || again.mnemonic != wqm
        || again.dst != expand.dst
        || again.src != expand.src
        || restore.mnemonic != and
        || restore.dst != [Opnd::ExecLo]
        || !matches!(restore.src.as_slice(), [Opnd::Sgpr(_), source] if source == tmp)
    {
        return None;
    }
    Some(*live)
}

/// A prior selection may compute a kill mask through ordinary EXEC
/// arithmetic. Its subtraction and terminal null edge have the same coverage
/// semantics as the compare immediately preceding a conventional discard.
pub(super) fn mask_guarded(
    l: &mut Lowering,
    block: usize,
    quad: &mut quad::QuadExec,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<Option<(Value, Value)>, String> {
    let at = l.current;
    if at == 0 || !matches!(l.em.insns[at].mnemonic.as_str(), "s_andn2_b32" | "s_andn2_b64") {
        return Ok(None);
    }
    let live = survivor_register(l, at - 1).ok().or_else(|| at.checked_sub(3).and_then(|cmp| empty_guard_live(l, cmp)));
    let Some(reg) = live else { return Ok(None) };
    let words = if crate::meta::pixel_wave32(&l.em.ex.fssm) { 1 } else { 2 };
    quad.survivor_guard_after(l, block, reg, words, quad.coverage(), defined, at + 2).map(Some)
}

/// Check the subtraction, all-dead branch and terminating null export.
pub(super) fn survivor_register(l: &Lowering, at: usize) -> Result<u8, String> {
    let why = || {
        if l.em.insns[at].mnemonic.starts_with("s_and_saveexec") {
            format!("direct: unsupported predicated SAVEEXEC region at {:#x}", l.em.insns[at].offset)
        } else {
            format!("direct: unsupported conditional pixel export at {:#x}", l.em.insns[at].offset)
        }
    };
    let [_, subtract, branch, after @ ..] = &l.em.insns[at..] else { return Err(why()) };
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let andn = if narrow { "s_andn2_b32" } else { "s_andn2_b64" };
    let and = if narrow { "s_and_b32" } else { "s_and_b64" };
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let [keep @ Opnd::Sgpr(reg)] = subtract.dst.as_slice() else { return Err(why()) };
    if subtract.mnemonic != andn
        || subtract.src != [*keep, Opnd::ExecLo]
        || branch.mnemonic != "s_cbranch_scc0"
        || branch.aux.imm <= 0
        || l.em.insns[..at].iter().any(|op| op.enc == Enc::Exp)
    {
        return Err(why());
    }
    let target = branch.pc() + 4 + 4 * branch.aux.imm;
    let split = after.iter().position(|op| op.pc() == target).ok_or_else(why)?;
    let (work, skipped) = after.split_at(split);
    let skipped = match skipped {
        [mask, tail @ ..]
            if mask.mnemonic == and && mask.dst == [Opnd::ExecLo] && mask.src == [Opnd::ExecLo, *keep] =>
        {
            tail
        }
        other => other,
    };
    let [restore, rest @ ..] = scheduling(skipped) else { return Err(why()) };
    let [null, rest @ ..] = scheduling(rest) else { return Err(why()) };
    let [end, ..] = scheduling(rest) else { return Err(why()) };
    if restore.mnemonic != mov
        || restore.src != [*keep]
        || restore.dst != [Opnd::ExecLo]
        || end.mnemonic != "s_endpgm"
        || null.enc != Enc::Exp
        || null.aux.imm != 9
        || null.aux.mask != 0
        || null.raw[0] & 0x1800 != 0x1800
    {
        return Err(why());
    }
    // A terminal live arm precedes a trailing null return. Some layouts put
    // the null return in the middle of the function and jump over it instead.
    // Each accepted jump targets an instruction, and the dead arm must still
    // restore this exact mask and terminate without any other effect.
    let Some((last, live)) = work.split_last() else { return Err(why()) };
    let live_returns =
        last.mnemonic == "s_endpgm" && live.last().is_some_and(|op| op.enc == Enc::Exp && op.raw[0] & 0x1800 == 0x1800);
    let resume = (last.mnemonic == "s_branch")
        .then(|| super::branch::target(&l.em.insns, last).ok())
        .flatten()
        .filter(|&j| l.em.insns[j].pc() > end.pc());
    if !(live_returns || resume.is_some()) || live.iter().any(|op| op.mnemonic == "s_endpgm") {
        return Err(why());
    }
    Ok(*reg)
}

pub(super) fn discard(l: &mut Lowering, block: usize, condition: Value) {
    let f = l.dx.op("dx.op.discard", l.dx.t.void, &[l.dx.t.i1], &[Attr::NoUnwind]);
    let call = l.dx.call(f, 82, &[condition]);
    l.body.push(block, call, None);
}
