//! Successors of RDNA2 instructions in the compute control-flow graph.
use super::{Emitter, Enc};
use std::collections::{BTreeMap, BTreeSet};

/// Whether an instruction ends its block, and where it may go.
pub(super) enum Flow {
    Next,
    Jump(usize),
    Conditional(usize),
    /// An unconditional jump back with a hang budget: when the budget runs
    /// out the program ends, as falling through to the next instruction could
    /// enter another loop from the side.
    GuardedJump(usize),
    End,
}

/// Maximum number of rounds allowed by a guarded back edge.
pub(super) fn iteration_limit(em: &Emitter) -> u32 {
    if em.paired { crate::hlsl::paired_wave64::PAIRED_ITERATION_LIMIT } else { crate::loop_guard::cap(em.ex.stage) }
}

/// How instruction `index` passes control on. A back edge whose loop has no
/// proven bound carries a hang budget that can end the loop.
pub(super) fn flow(em: &Emitter, index: usize) -> Result<Flow, String> {
    let insns = &em.insns;
    let ins = &insns[index];
    if ins.enc != Enc::Sopp {
        return Ok(Flow::Next);
    }
    if ins.mnemonic == "s_endpgm" {
        return Ok(Flow::End);
    }
    if !matches!(ins.op, 2 | 4..=9) {
        return Ok(Flow::Next);
    }
    // As `rewrite::election::branch_pc`: SIMM16 dwords after the next instruction.
    let pc = ins.pc() + 4 + ins.aux.imm * 4;
    let end = insns.last().map_or(0, |l| l.offset + l.dwords * 4);
    let target = if usize::try_from(pc).is_ok_and(|pc| pc >= end) {
        insns.len()
    } else {
        insns
            .iter()
            .position(|i| i64::try_from(i.offset).is_ok_and(|o| o == pc))
            .ok_or_else(|| format!("direct: branch at {:#x} into an instruction", ins.offset))?
    };
    let bounded = em.wave_bounded_latches.contains(&index);
    Ok(match ins.op {
        2 if target > index || bounded => Flow::Jump(target),
        2 => Flow::GuardedJump(target),
        _ => Flow::Conditional(target),
    })
}

/// Basic block index per instruction, followed by the exit block. Block zero is the prologue.
pub(super) fn block_map(em: &Emitter, barrier_blocks: bool) -> Result<Vec<usize>, String> {
    let insns = &em.insns;
    let mut leaders = BTreeSet::from([0usize]);
    for i in 0..insns.len() {
        if barrier_blocks && super::passes::barrier(em, i) {
            leaders.insert(i);
        }
        match flow(em, i)? {
            Flow::Next => {}
            Flow::Jump(t) | Flow::Conditional(t) | Flow::GuardedJump(t) => {
                leaders.extend([t, i + 1]);
            }
            Flow::End => {
                leaders.insert(i + 1);
            }
        }
    }
    // Block 0 is the prologue; the program's blocks follow, then the exit.
    let mut block_of = Vec::with_capacity(insns.len() + 1);
    let mut block = 0;
    for i in 0..=insns.len() {
        if leaders.contains(&i) {
            block += 1;
        }
        block_of.push(block);
    }
    Ok(block_of)
}

pub(super) fn implicit_sample(ins: &crate::rdna2::Insn) -> bool {
    ins.enc == Enc::Mimg && (0x20..0x40).contains(&ins.op) && matches!(ins.op & 7, 0 | 1 | 5 | 6)
}

/// Plan implicit samples before the prologue chooses a lane layout. A backward
/// branch alone does not put every instruction between its endpoints in a loop:
/// an exit-only path can lie between the header and the latch.
pub(super) fn sample_loops(
    em: &Emitter,
    blocks: &[usize],
    dispatch: bool,
    walked: bool,
) -> Result<BTreeMap<usize, bool>, String> {
    use crate::hlsl::structured_cfg::{DominatorTree, LoopForest};
    let mut samples: BTreeMap<_, _> =
        em.insns.iter().enumerate().filter(|(_, ins)| implicit_sample(ins)).map(|(i, _)| (i, dispatch)).collect();
    if samples.is_empty() || dispatch {
        return Ok(samples);
    }
    if em.insns.iter().any(|ins| ins.enc == Enc::Sopp && matches!(ins.op, 2 | 4..=9) && ins.aux.imm < 0) {
        if walked {
            let loops = super::walk::loop_ranges(&em.insns)?;
            for (&site, in_loop) in &mut samples {
                *in_loop = loops.iter().any(|&(head, latch)| (head..=latch).contains(&site));
            }
            return Ok(samples);
        }
        let exit = blocks[em.insns.len()];
        let mut succs = vec![Vec::new(); exit + 1];
        succs[0].push(blocks[0]);
        for (i, pair) in blocks.windows(2).enumerate().filter(|(_, pair)| pair[0] != pair[1]) {
            let successors = &mut succs[pair[0]];
            match flow(em, i)? {
                Flow::Next => successors.push(pair[1]),
                Flow::End => successors.push(exit),
                Flow::Jump(t) => successors.push(blocks[t]),
                Flow::Conditional(t) => successors.extend([blocks[t], pair[1]]),
                Flow::GuardedJump(t) => successors.extend([blocks[t], exit]),
            }
        }
        let dom = DominatorTree::build(&succs, 0);
        let forest = LoopForest::build(&succs, &dom).map_err(|()| super::IRREDUCIBLE)?;
        for (&site, in_loop) in &mut samples {
            *in_loop = forest.owner[blocks[site]].is_some();
        }
    }
    Ok(samples)
}
