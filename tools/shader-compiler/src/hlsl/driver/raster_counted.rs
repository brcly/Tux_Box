//! Expand small pixel loops with two exits: a uniform trip limit and an empty
//! remaining-lane mask. Each trip retains its own conditional exit, so the
//! register copies and resource reads on later trips only run for survivors.
use super::raster_peel::{branch, target};
use super::*;

struct Loop {
    repeat: usize,
    counter_step: usize,
    latch: usize,
    limit: usize,
    limit_exit: usize,
}

impl Loop {
    fn find(code: &[Insn], entry: usize) -> Option<Self> {
        let counter_step = target(code, &code[entry])?;
        if counter_step <= entry + 1 {
            return None;
        }
        let [add, compare, exit, ..] = code.get(counter_step..)? else { return None };
        let [reg @ Opnd::Sgpr(counter)] = add.dst.as_slice() else { return None };
        let [left, Opnd::ConstInt(limit @ 0..=8)] = compare.src.as_slice() else { return None };
        if add.mnemonic != "s_add_i32"
            || add.src != [*reg, Opnd::ConstInt(1)]
            || compare.mnemonic != "s_cmp_gt_i32"
            || left != reg
            || exit.mnemonic != "s_cbranch_scc1"
        {
            return None;
        }
        let limit_exit = target(code, exit)?;
        let latch = (counter_step + 3..code.len()).find(|&i| branch(&code[i]) || code[i].mnemonic == "s_endpgm")?;
        let repeat = target(code, &code[latch])?;
        if code[latch].mnemonic != "s_cbranch_scc1"
            || !(entry + 1..counter_step).contains(&repeat)
            || limit_exit <= latch
            || code[latch - 1].src.get(1) != Some(&Opnd::ExecLo)
            || !matches!(code[latch - 1].mnemonic.as_str(), "s_andn2_b32" | "s_andn2_b64")
        {
            return None;
        }
        // Only clone the limit-exit result when it rejoins the normal exit
        // directly (possibly skipping alignment nops).
        let [mark, jump, ..] = code.get(limit_exit..)? else { return None };
        let join = target(code, jump)?;
        if mark.mnemonic != "v_mov_b32"
            || jump.mnemonic != "s_branch"
            || join <= latch
            || !code[latch + 1..join].iter().all(|op| op.mnemonic == "s_nop")
        {
            return None;
        }
        let seed = code[..entry].iter().rposition(|op| crate::rdna2::clobbers_scalar(op, *counter))?;
        if code[seed].mnemonic != "s_mov_b32" || code[seed].src != [Opnd::ConstInt(0)] || code[seed].dst != [*reg] {
            return None;
        }
        // No alternate entry may bypass the seed or start in a later trip.
        let island = entry + 1..repeat;
        let separate_return = !island.is_empty() && code[repeat - 1].mnemonic == "s_endpgm";
        for (at, op) in code.iter().enumerate() {
            if ((seed + 1..=entry).contains(&at) || (repeat..latch).contains(&at))
                && at != counter_step
                && (crate::rdna2::clobbers_scalar(op, *counter)
                    || op.mnemonic.starts_with("s_movreld_")
                    || op.mnemonic == "s_movrelsd_2_b32")
            {
                return None;
            }
            if at != entry && at != latch && branch(op) {
                let to = target(code, op)?;
                if (seed + 1..=latch).contains(&to) && !(separate_return && island.contains(&to)) {
                    return None;
                }
            }
        }
        if code[seed + 1..entry]
            .iter()
            .chain(&code[repeat..counter_step])
            .any(|op| branch(op) || op.mnemonic == "s_endpgm")
        {
            return None;
        }
        let limit = usize::try_from(*limit).ok()?;
        // Bound code growth even if a large shader contains a small literal trip count.
        ((latch - entry).checked_mul(limit)? <= 256).then_some(Self { repeat, counter_step, latch, limit, limit_exit })
    }

    fn expand(&self, code: &[Insn]) -> Option<(Vec<Insn>, BTreeMap<usize, usize>)> {
        let Self { repeat, counter_step, latch, limit, limit_exit } = *self;
        // A terminal block belonging to another path may sit between the
        // entry jump and the back edge. Keep that block at its original label.
        let mut sites: Vec<_> = (0..repeat).collect();
        for trip in 0..=limit {
            if trip != 0 {
                sites.extend(repeat..counter_step);
            }
            // Keep the counter and SCC values, including on the limit edge.
            sites.extend(counter_step..counter_step + 2);
            if trip == limit {
                sites.push(limit_exit);
            } else {
                sites.extend(counter_step + 3..=latch);
            }
        }
        sites.extend(latch + 1..code.len());
        let mut positions = vec![None; code.len()];
        let mut result = Vec::with_capacity(sites.len());
        let mut origins = BTreeMap::new();
        let mut offset = 0;
        for &old in &sites {
            let mut ins = code[old].clone();
            ins.offset = offset;
            // The original cold arm is last and remains the target of its other callers.
            positions[old] = Some(offset);
            origins.insert(offset, code[old].offset);
            offset = offset.checked_add(ins.dwords * 4)?;
            result.push(ins);
        }
        positions[counter_step] = Some(result[repeat].offset);
        for (ins, old) in result.iter_mut().zip(sites) {
            if !branch(ins) {
                continue;
            }
            let to = if old == latch {
                ins.mnemonic = "s_cbranch_scc0".into();
                ins.op = 4;
                ins.raw[0] = 0xbf84_0000;
                latch + 1
            } else {
                target(code, &code[old])?
            };
            let delta = i16::try_from((i64::try_from(positions[to]?).ok()? - ins.pc() - 4) / 4).ok()?;
            ins.aux.imm = i64::from(delta);
            ins.raw[0] = ins.raw[0] & !0xffff | u32::from(delta.cast_unsigned());
        }
        Some((result, origins))
    }
}

pub(super) fn expand(code: &[Insn], entry: usize) -> Option<(Vec<Insn>, BTreeMap<usize, usize>)> {
    Loop::find(code, entry)?.expand(code)
}
