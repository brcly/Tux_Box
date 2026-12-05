//! Order raster CFG edges forward except actual cycle back edges. A function
//! can contain both real loops and physical backward joins outside those loops.
use super::*;
use std::collections::BTreeSet;

fn branch(ins: &Insn) -> bool {
    ins.mnemonic == "s_branch" || ins.mnemonic.starts_with("s_cbranch_")
}

fn target(code: &[Insn], ins: &Insn) -> Option<usize> {
    let pc = ins.pc().checked_add(4)?.checked_add(ins.aux.imm.checked_mul(4)?)?;
    code.binary_search_by_key(&pc, Insn::pc).ok()
}

/// Enter a rotated mask loop through its ordinary header. The first jump
/// bypasses `EXEC = saved & remaining`; if `remaining` is still exactly EXEC,
/// seeding `saved` makes that first restore redundant. This exposes a single
/// conditional back edge without moving work across an executed instruction.
pub(super) fn close_rotated_entries(code: &mut [Insn]) {
    if code.iter().any(|ins| matches!(ins.mnemonic.as_str(), "s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64")) {
        return;
    }
    let incoming: BTreeSet<_> = code.iter().filter(|ins| branch(ins)).filter_map(|ins| target(code, ins)).collect();
    for entry in 0..code.len() {
        let jump = &code[entry];
        if jump.mnemonic != "s_branch" || jump.aux.imm <= 0 {
            continue;
        }
        let Some(body) = target(code, jump) else { continue };
        let Some(restore) = (entry + 1..body).find(|&at| code[at].mnemonic != "s_nop") else { continue };
        let prefix = &code[restore];
        let narrow = prefix.mnemonic == "s_and_b32";
        let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
        let and = if narrow { "s_and_b32" } else { "s_and_b64" };
        let [Opnd::Sgpr(saved), Opnd::Sgpr(driver)] = prefix.src.as_slice() else { continue };
        let (saved, driver) = (*saved, *driver);
        let width = if narrow { 1 } else { 2 };
        if prefix.mnemonic != and
            || prefix.dst != [Opnd::ExecLo]
            || saved > 106 - width
            || driver > 106 - width
            || saved == driver
            || !narrow && (!saved.is_multiple_of(2) || !driver.is_multiple_of(2))
            || code[restore + 1..body].iter().any(|ins| ins.mnemonic != "s_nop")
        {
            continue;
        }
        let Some(latch) = (body + 1..code.len())
            .find(|&at| code[at].mnemonic == "s_cbranch_scc1" && target(code, &code[at]) == Some(restore))
        else {
            continue;
        };
        let Some(save_at) =
            (body..latch).find(|&at| (0..width).any(|k| crate::rdna2::clobbers_scalar(&code[at], saved + k)))
        else {
            continue;
        };
        if code[save_at].mnemonic != mov
            || code[save_at].dst != [Opnd::Sgpr(saved)]
            || code[save_at].src != [Opnd::ExecLo]
            || code[body..save_at]
                .iter()
                .any(|ins| (0..width).any(|k| crate::hlsl::rewrite::reads_sgpr(ins, saved + k)))
        {
            continue;
        }
        // The redundant AND sets SCC. Its first consumer must follow an
        // independent SCC definition; carry-in and CSELECT consume old SCC.
        let mut dead_scc = false;
        for ins in &code[body..latch] {
            let m = ins.mnemonic.as_str();
            if ins.src.contains(&Opnd::Scc)
                || m.starts_with("s_cselect_")
                || m.starts_with("s_addc_")
                || m.starts_with("s_subb_")
                || branch(ins)
            {
                break;
            }
            if ins.enc == Enc::Sopc || ins.enc == Enc::Sop2 && m != "s_mul_i32" {
                dead_scc = true;
                break;
            }
        }
        if !dead_scc {
            continue;
        }
        let Some(seed) =
            (0..entry).rev().find(|&at| (0..width).any(|k| crate::rdna2::clobbers_scalar(&code[at], driver + k)))
        else {
            continue;
        };
        if code[seed].mnemonic != mov
            || code[seed].dst != [Opnd::Sgpr(driver)]
            || code[seed].src != [Opnd::ExecLo]
            || (seed + 1..=entry).any(|at| incoming.contains(&at))
            || code[seed + 1..entry].iter().any(|ins| {
                ins.dst.contains(&Opnd::ExecLo)
                    || ins.dst.contains(&Opnd::ExecHi)
                    || ins.mnemonic.starts_with("v_cmpx_")
                    || ins.mnemonic.contains("saveexec")
                    || ins.mnemonic.contains("wrexec")
            })
        {
            continue;
        }
        let mut seed = code[save_at].clone();
        seed.offset = code[entry].offset;
        code[entry] = seed;
    }
}

/// A forward exit test followed immediately by a backward jump is one
/// inverted loop latch. A remaining-mask test can likewise skip over the
/// unconditional exit. Invert only when the jump has no independent entry.
pub(super) fn normalize_latches(code: &mut [Insn]) {
    let incoming: BTreeSet<_> = code.iter().filter(|op| branch(op)).filter_map(|op| target(code, op)).collect();
    for at in 0..code.len().saturating_sub(1) {
        let (test, jump) = (&code[at], &code[at + 1]);
        if !matches!(
            test.mnemonic.as_str(),
            "s_cbranch_scc0"
                | "s_cbranch_scc1"
                | "s_cbranch_vccz"
                | "s_cbranch_vccnz"
                | "s_cbranch_execz"
                | "s_cbranch_execnz"
        ) || test.aux.imm <= 0
            || jump.mnemonic != "s_branch"
            || incoming.contains(&(at + 1))
        {
            continue;
        }
        let (Some(exit), Some(mut destination)) = (target(code, test), target(code, jump)) else { continue };
        if destination > at {
            let retire = at.checked_sub(1).and_then(|i| code.get(i)).is_some_and(|op| {
                matches!(op.mnemonic.as_str(), "s_andn2_b32" | "s_andn2_b64")
                    && matches!(op.dst.as_slice(), [r @ Opnd::Sgpr(_)] if op.src == [*r, Opnd::ExecLo])
            });
            if !(retire && test.mnemonic == "s_cbranch_scc1" && exit == at + 2) {
                continue;
            }
            while let Some(op) = code.get(destination) {
                let next = match op.mnemonic.as_str() {
                    "s_nop" if destination + 1 < code.len() => destination + 1,
                    "s_branch" if op.aux.imm >= 0 => target(code, op).unwrap_or(destination),
                    _ => break,
                };
                if next <= destination {
                    break;
                }
                destination = next;
            }
        }
        if exit <= at + 1 {
            continue;
        }
        let Ok(inverted) = i16::try_from((code[destination].pc() - test.pc() - 4) / 4) else { continue };
        let Ok(forward) = i16::try_from((code[exit].pc() - jump.pc() - 4) / 4) else { continue };
        let test = &mut code[at];
        test.op ^= 1;
        test.mnemonic = match test.op {
            4 => "s_cbranch_scc0",
            5 => "s_cbranch_scc1",
            6 => "s_cbranch_vccz",
            7 => "s_cbranch_vccnz",
            8 => "s_cbranch_execz",
            9 => "s_cbranch_execnz",
            _ => unreachable!("conditional branch opcode"),
        }
        .into();
        test.aux.imm = i64::from(inverted);
        test.raw[0] = 0xbf80_0000 | test.op << 16 | u32::from(inverted.cast_unsigned());
        let jump = &mut code[at + 1];
        if exit == at + 2 {
            jump.op = 0;
            jump.mnemonic = "s_nop".into();
            jump.aux.imm = 0;
            jump.raw[0] = 0xbf80_0000;
        } else {
            jump.aux.imm = i64::from(forward);
            jump.raw[0] = 0xbf82_0000 | u32::from(forward.cast_unsigned());
        }
    }
}

/// No PC-relative address may observe relocated instruction positions. DFS
/// back edges retain their cycles; independent backward joins become forward.
pub(super) fn relocate(code: &[Insn]) -> Option<(Vec<Insn>, BTreeMap<usize, usize>)> {
    if code.is_empty()
        || code.iter().any(|ins| matches!(ins.mnemonic.as_str(), "s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64"))
        || !code.iter().any(|ins| branch(ins) && ins.aux.imm < 0)
    {
        return None;
    }
    let mut edges = Vec::with_capacity(code.len());
    let mut counts = vec![0usize; code.len()];
    for (at, ins) in code.iter().enumerate() {
        let mut next = Vec::new();
        if branch(ins) {
            next.push(target(code, ins)?);
        }
        if ins.mnemonic != "s_branch" && ins.mnemonic != "s_endpgm" && at + 1 < code.len() {
            next.push(at + 1);
        }
        for &to in &next {
            counts[to] += 1;
        }
        edges.push(next);
    }
    // Removing DFS back edges makes the ordering graph acyclic without
    // suppressing any edge in the emitted program. Use an explicit stack:
    // large shader blocks must not consume the host's recursion stack.
    let mut colors = vec![0u8; code.len()];
    let mut back_edges = BTreeSet::new();
    for root in 0..code.len() {
        if colors[root] != 0 {
            continue;
        }
        colors[root] = 1;
        let mut stack = vec![(root, 0usize)];
        while let Some((at, edge)) = stack.last_mut() {
            if let Some(&to) = edges[*at].get(*edge) {
                *edge += 1;
                match colors[to] {
                    0 => {
                        colors[to] = 1;
                        stack.push((to, 0));
                    }
                    1 => {
                        back_edges.insert((*at, to));
                    }
                    _ => {}
                }
            } else {
                colors[*at] = 2;
                stack.pop();
            }
        }
    }
    for (at, next) in edges.iter_mut().enumerate() {
        next.retain(|&to| {
            if back_edges.contains(&(at, to)) {
                counts[to] -= 1;
                false
            } else {
                true
            }
        });
    }
    let mut pending: BTreeSet<_> = counts.iter().enumerate().filter_map(|(at, &n)| (n == 0).then_some(at)).collect();
    let mut order = Vec::with_capacity(code.len());
    while let Some(at) = pending.pop_first() {
        order.push(at);
        for &to in &edges[at] {
            counts[to] -= 1;
            if counts[to] == 0 {
                pending.insert(to);
            }
        }
    }
    if order.len() != code.len() || order.first() != Some(&0) || order.iter().copied().eq(0..code.len()) {
        return None;
    }
    let mut positions = vec![0usize; code.len()];
    let mut result = Vec::new();
    let mut jumps = Vec::new();
    let mut offset = 0usize;
    for (rank, &at) in order.iter().enumerate() {
        positions[at] = offset;
        let mut ins = code[at].clone();
        ins.offset = offset;
        offset = offset.checked_add(ins.dwords.checked_mul(4)?)?;
        if branch(&ins) {
            jumps.push((result.len(), target(code, &code[at])?));
        }
        let falls_through = ins.mnemonic != "s_branch" && ins.mnemonic != "s_endpgm" && at + 1 < code.len();
        result.push(ins);
        if falls_through && order.get(rank + 1) != Some(&(at + 1)) {
            jumps.push((result.len(), at + 1));
            result.push(Insn {
                offset,
                dwords: 1,
                enc: Enc::Sopp,
                op: 2,
                raw: vec![0xbf82_0000],
                mnemonic: "s_branch".into(),
                dst: Vec::new(),
                src: Vec::new(),
                aux: Default::default(),
            });
            offset = offset.checked_add(4)?;
        }
    }
    for (at, to) in jumps {
        let ins = &mut result[at];
        let destination = i64::try_from(positions[to]).ok()?;
        let displacement = i16::try_from((destination - ins.pc() - 4) / 4).ok()?;
        ins.aux.imm = i64::from(displacement);
        ins.raw[0] = ins.raw[0] & !0xffff | u32::from(displacement.cast_unsigned());
    }
    let origins = positions.into_iter().zip(code).map(|(at, original)| (at, original.offset)).collect();
    Some((result, origins))
}

#[cfg(test)]
fn forward(code: &[Insn]) -> Option<Vec<Insn>> {
    relocate(code).map(|(code, _)| code)
}

#[cfg(test)]
#[path = "../../tests/hlsl/raster_layout.rs"]
mod tests;
