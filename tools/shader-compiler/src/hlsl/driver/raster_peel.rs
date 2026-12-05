//! Peel the first condition of a rotated remaining-mask loop. The entry
//! evaluates the same test and takes the same exit before any body work;
//! later trips retain the original conditional back edge.
use super::*;

pub(super) fn target(code: &[Insn], ins: &Insn) -> Option<usize> {
    let pc = ins.pc().checked_add(4)?.checked_add(ins.aux.imm.checked_mul(4)?)?;
    code.binary_search_by_key(&pc, Insn::pc).ok()
}

pub(super) fn branch(ins: &Insn) -> bool {
    ins.mnemonic == "s_branch" || ins.mnemonic.starts_with("s_cbranch_")
}

pub(super) fn peel(code: &[Insn]) -> Option<(Vec<Insn>, BTreeMap<usize, usize>)> {
    if code.iter().any(|ins| matches!(ins.mnemonic.as_str(), "s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64")) {
        return None;
    }
    for (entry, ins) in code.iter().enumerate() {
        if ins.mnemonic != "s_branch" || ins.aux.imm <= 0 {
            continue;
        }
        if let Some(result) = super::raster_counted::expand(code, entry) {
            return Some(result);
        }
        let test = target(code, ins)?;
        let Some(body) = (entry + 1..test).find(|&at| code[at].mnemonic != "s_nop") else { continue };
        if let Some(result) = rotate_copy_prefix(code, entry, test) {
            return Some(result);
        }
        let first = &code[body];
        let narrow = first.mnemonic == "s_and_b32";
        let and = if narrow { "s_and_b32" } else { "s_and_b64" };
        let [Opnd::Sgpr(saved), Opnd::Sgpr(driver)] = first.src.as_slice() else { continue };
        if first.mnemonic != and || first.dst != [Opnd::ExecLo] || saved == driver {
            continue;
        }
        let Some(latch) = (test..code.len())
            .find(|&at| code[at].mnemonic == "s_cbranch_scc1" && target(code, &code[at]) == Some(body))
        else {
            continue;
        };
        let Some(writer) = code[test..latch].iter().rev().find(|op| !matches!(op.mnemonic.as_str(), "s_nop" | "v_nop"))
        else {
            continue;
        };
        if writer.mnemonic != if narrow { "s_andn2_b32" } else { "s_andn2_b64" }
            || writer.dst != [Opnd::Sgpr(*driver)]
            || writer.src != [Opnd::Sgpr(*driver), Opnd::ExecLo]
            || latch + 1 >= code.len()
            || code[test..latch].iter().any(|op| {
                op.mnemonic == "s_endpgm" || branch(op) && target(code, op).is_none_or(|to| to < test || to > latch)
            })
            || code.iter().enumerate().any(|(at, op)| {
                branch(op)
                    && !(body..=latch).contains(&at)
                    && at != entry
                    && target(code, op).is_some_and(|to| (body..=latch).contains(&to))
            })
        {
            continue;
        }
        return rewrite(code, entry, test, latch);
    }
    None
}

/// Move the back-edge copies to the end of a rotated loop. The original
/// VCC test guards the copies, which preserve VCC. A second test of that
/// same predicate then branches to the body. Neither the first iteration
/// nor the exit runs the copies. Each resource instruction keeps one site.
fn rotate_copy_prefix(code: &[Insn], entry: usize, body: usize) -> Option<(Vec<Insn>, BTreeMap<usize, usize>)> {
    let prefix = entry + 1;
    let copies = code.get(prefix..body)?;
    if !copies.iter().any(|ins| matches!(ins.mnemonic.as_str(), "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32"))
        || !copies.iter().all(|ins| match ins.mnemonic.as_str() {
            "s_waitcnt" | "s_nop" | "v_nop" => true,
            "v_mov_b32" => ins.enc == Enc::Vop1 && ins.op == 1 && matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)]),
            "s_mov_b32" | "v_readfirstlane_b32" => matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=105)]),
            _ => false,
        })
    {
        return None;
    }
    let first = copies.iter().position(|op| op.mnemonic != "s_nop")? + prefix;
    let latch = (body..code.len()).find(|&at| {
        matches!(code[at].mnemonic.as_str(), "s_cbranch_vccz" | "s_cbranch_vccnz")
            && target(code, &code[at]).is_some_and(|to| (prefix..=first).contains(&to))
    })?;
    if latch + 1 >= code.len()
        || code.iter().enumerate().any(|(at, op)| {
            at != latch && branch(op) && target(code, op).is_some_and(|to| (prefix..body).contains(&to))
        })
    {
        return None;
    }
    let back = target(code, &code[latch])?;
    let order: Vec<_> =
        (0..entry).chain(prefix..back).chain(body..=latch).chain(back..body).chain(latch..code.len()).collect();
    let mut positions = vec![None; code.len()];
    let mut offset = 0usize;
    let mut result = Vec::with_capacity(code.len());
    let mut origins = BTreeMap::new();
    for &old in &order {
        let mut ins = code[old].clone();
        ins.offset = offset;
        // Direct branches to the original latch must test the exit first.
        positions[old].get_or_insert(offset);
        origins.insert(offset, code[old].offset);
        offset = offset.checked_add(ins.dwords.checked_mul(4)?)?;
        result.push(ins);
    }
    positions[entry] = positions[body];
    for (ins, old) in result.iter_mut().zip(order) {
        if !branch(ins) {
            continue;
        }
        let destination = if old != latch {
            target(code, &code[old])?
        } else if Some(ins.offset) == positions[latch] {
            ins.op ^= 1;
            ins.mnemonic = if ins.op == 6 { "s_cbranch_vccz" } else { "s_cbranch_vccnz" }.into();
            ins.raw[0] = 0xbf80_0000 | ins.op << 16;
            latch + 1
        } else {
            body
        };
        let delta = i16::try_from((i64::try_from(positions[destination]?).ok()? - ins.pc() - 4) / 4).ok()?;
        ins.aux.imm = i64::from(delta);
        ins.raw[0] = ins.raw[0] & !0xffff | u32::from(delta.cast_unsigned());
    }
    Some((result, origins))
}

fn rewrite(code: &[Insn], entry: usize, test: usize, latch: usize) -> Option<(Vec<Insn>, BTreeMap<usize, usize>)> {
    let mut result = Vec::new();
    let mut origins = BTreeMap::new();
    let mut positions = vec![0; code.len()];
    let mut copies = BTreeMap::new();
    let mut sites = Vec::new();
    let mut offset = 0;
    for at in 0..code.len() {
        positions[at] = offset;
        let items: Vec<_> = if at == entry { (test..=latch).collect() } else { vec![at] };
        for old in items {
            let mut ins = code[old].clone();
            ins.offset = offset;
            let copied = at == entry;
            if copied {
                copies.insert(old, offset);
            }
            origins.insert(offset, code[old].offset);
            offset = offset.checked_add(ins.dwords.checked_mul(4)?)?;
            sites.push((old, copied));
            result.push(ins);
        }
    }
    for (ins, (old, copied)) in result.iter_mut().zip(sites) {
        if !branch(ins) {
            continue;
        }
        let to = if copied && old == latch {
            ins.op = 4;
            ins.mnemonic = "s_cbranch_scc0".into();
            ins.raw[0] = 0xbf84_0000;
            positions[latch + 1]
        } else {
            let destination = target(code, &code[old])?;
            if copied { *copies.get(&destination)? } else { positions[destination] }
        };
        let displacement = i16::try_from((i64::try_from(to).ok()? - ins.pc() - 4) / 4).ok()?;
        ins.aux.imm = i64::from(displacement);
        ins.raw[0] = ins.raw[0] & !0xffff | u32::from(displacement.cast_unsigned());
    }
    Some((result, origins))
}

#[cfg(test)]
#[path = "../../tests/hlsl/raster_peel.rs"]
mod tests;
