//! Dominator-tree and post-dominator structured HLSL control-flow emitter.
//!
//! Computes an iterative dominator tree, reducible natural loop forest, and
//! per-scope post-dominator graph over RDNA2 basic blocks so shaders lower to
//! structured `if`/`else` diamonds and `[loop] while (true)` loops instead of a
//! flat `while (tb_pc != N)` dispatcher or deep `tb_skip` chains. Any oversized
//! single scope falls back to a bounded per-scope topological guard, and any
//! irreducible CFG returns `Ok(false)` so the caller keeps the dispatcher.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

thread_local! {
    static OFF: Cell<bool> = const { Cell::new(false) };
}

/// Run `translate` with structured emission off, for a program whose
/// structured form is larger than the compiler budget allows.
pub fn without<T>(translate: impl FnOnce() -> T) -> T {
    OFF.with(|off| off.set(true));
    let result = translate();
    OFF.with(|off| off.set(false));
    result
}

/// Whether `without` turned structured emission off for this thread.
pub(super) fn disabled() -> bool {
    OFF.with(Cell::get)
}

use super::{Emitter, Enc, branch_pc, is_quad_exchange, is_row_move};

mod emit;
use emit::RegionEmitter;

#[derive(Clone, Debug)]
pub(super) enum Terminator {
    Exit,
    Jump(usize),
    Branch { cond: String, taken: usize, fallthrough: usize },
}

#[derive(Clone, Debug)]
pub(super) struct BasicBlock {
    pub(super) lines: Vec<String>,
    pub(super) term: Terminator,
}

pub(super) struct FlowGraph {
    pub(super) blocks: Vec<BasicBlock>,
    /// Successors of each block (`0..blocks.len()`), plus exit sink at `blocks.len()`.
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) exit: usize,
}

impl FlowGraph {
    /// Build basic-block structure and successors without rendering instructions yet,
    /// so we can compute the dominator tree and loop forest first (and pass accurate
    /// `em.loop_depth` to `emit_insn` when rendering blocks inside loops).
    fn build_skeleton(em: &Emitter<'_>, entry: usize) -> Result<(Self, Vec<(usize, usize)>), String> {
        let n = em.insns.len();
        let mut off2idx: HashMap<usize, usize> = em.insns.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
        let prog_end = em.insns.last().map_or(0, |l| l.offset + l.dwords * 4);
        if em.insns.last().is_some() {
            off2idx.insert(prog_end, n);
        }

        let mut leaders = BTreeSet::from([entry]);
        let mut tgt: HashMap<usize, usize> = HashMap::new();
        for (i, ins) in em.insns.iter().enumerate().skip(entry) {
            if ins.enc != Enc::Sopp {
                continue;
            }
            if Emitter::branch_cond(ins.op).is_some() {
                let t = branch_pc(ins);
                let at = usize::try_from(t).ok();
                let ti = if at.is_some_and(|at| at >= prog_end) {
                    n
                } else {
                    *off2idx
                        .get(&at.unwrap_or(usize::MAX))
                        .ok_or_else(|| format!("branch at {:#x} targets mid-instruction {t:#x}", ins.offset))?
                };
                tgt.insert(i, ti);
                if ti < n {
                    leaders.insert(ti);
                }
                if i + 1 < n {
                    leaders.insert(i + 1);
                }
            } else if matches!(ins.op, 1 | 0x1e) && i + 1 < n {
                leaders.insert(i + 1);
            }
        }

        let starts: Vec<usize> = leaders.into_iter().filter(|&s| s < n).collect();
        let mut start_to_block: HashMap<usize, usize> = HashMap::with_capacity(starts.len());
        for (bi, &st) in starts.iter().enumerate() {
            start_to_block.insert(st, bi);
        }
        let exit = starts.len();
        let mut ranges = Vec::with_capacity(starts.len());
        let mut blocks = Vec::with_capacity(starts.len());
        let mut succs = vec![Vec::new(); exit + 1];

        for (bi, &start) in starts.iter().enumerate() {
            let end = starts.get(bi + 1).copied().unwrap_or(n);
            ranges.push((start, end));
            let last = &em.insns[end - 1];
            let map_target = |idx: usize| -> usize { if idx >= n { exit } else { start_to_block[&idx] } };
            let term = if last.enc == Enc::Sopp && matches!(last.op, 1 | 0x1e) {
                Terminator::Exit
            } else if let (Some(c), Some(&t)) =
                (if last.enc == Enc::Sopp { Emitter::branch_cond(last.op) } else { None }, tgt.get(&(end - 1)))
            {
                let taken = map_target(t);
                let fall = map_target(end);
                if last.op == 2 || taken == fall {
                    if taken == exit { Terminator::Exit } else { Terminator::Jump(taken) }
                } else {
                    let whole_wave = super::mask_ballots::branch(em, end - 1, last.op);
                    let cond = super::wave_cull::branch_condition(em, last, whole_wave.as_deref().unwrap_or(c));
                    Terminator::Branch { cond, taken, fallthrough: fall }
                }
            } else {
                let fall = map_target(end);
                if fall == exit { Terminator::Exit } else { Terminator::Jump(fall) }
            };

            match &term {
                Terminator::Exit => succs[bi].push(exit),
                Terminator::Jump(t) => succs[bi].push(*t),
                Terminator::Branch { taken, fallthrough, .. } => {
                    succs[bi].push(*taken);
                    succs[bi].push(*fallthrough);
                }
            }
            blocks.push(BasicBlock { lines: Vec::new(), term });
        }

        Ok((FlowGraph { blocks, succs, exit }, ranges))
    }

    fn render_blocks(
        &mut self,
        em: &mut Emitter<'_>,
        is_ps: bool,
        ranges: &[(usize, usize)],
        forest: &LoopForest,
    ) -> Result<(), String> {
        let insns = em.insns.clone();
        let saved_depth = em.loop_depth;
        for (bi, &(start, end)) in ranges.iter().enumerate() {
            let mut depth = 0u32;
            let mut cur = forest.owner[bi];
            while let Some(lid) = cur {
                depth += 1;
                cur = forest.loops[lid].parent;
            }
            em.loop_depth = depth;
            em.drop_heap_handles();
            let saved_body = std::mem::take(&mut em.body);
            for i in start..end {
                let ins = &insns[i];
                for o in ins.src.iter().chain(ins.dst.iter()) {
                    em.touch(o);
                }
                if is_quad_exchange(ins) {
                    let declared = if em.pixel_wave && !is_row_move(ins) {
                        em.emit_pixel_quad_exchange(i, ins)
                    } else if em.whole_wave_dispatch {
                        em.emit_exchange_read(i, ins)
                    } else {
                        Ok(())
                    };
                    if let Err(e) = declared {
                        em.body = saved_body;
                        em.loop_depth = saved_depth;
                        em.drop_heap_handles();
                        return Err(e);
                    }
                }
                let is_ctl =
                    ins.enc == Enc::Sopp && (Emitter::branch_cond(ins.op).is_some() || matches!(ins.op, 1 | 0x1e));
                if !is_ctl || matches!(ins.mnemonic.as_str(), "s_swappc_b64" | "s_call_b64" | "s_subvector_loop_begin")
                {
                    let res = em
                        .emit_insn(i, ins, is_ps, None)
                        .map_err(|e| format!("{e} [{} @ {:#x}]", ins.mnemonic, ins.offset));
                    if let Err(e) = res {
                        em.body = saved_body;
                        em.loop_depth = saved_depth;
                        em.drop_heap_handles();
                        return Err(e);
                    }
                } else if em.emit_isa_comments && matches!(ins.op, 1 | 0x1e) {
                    em.line(&format!("// {:#06x} {}", ins.offset, ins.mnemonic));
                }
            }
            let rendered = std::mem::replace(&mut em.body, saved_body);
            self.blocks[bi].lines = rendered.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        }
        em.loop_depth = saved_depth;
        em.drop_heap_handles();
        Ok(())
    }
}

/// Cooper-Harvey-Kennedy iterative dominator tree over an arbitrary directed graph.
pub(super) struct DominatorTree {
    pub(super) order: Vec<usize>,
    pub(super) rpo_index: Vec<Option<usize>>,
    pub(super) idom: Vec<Option<usize>>,
}

impl DominatorTree {
    pub(super) fn build(succs: &[Vec<usize>], entry: usize) -> Self {
        let n = succs.len();
        let mut visited = vec![false; n];
        let mut post = Vec::new();
        // Iterative DFS avoids stack overflow on large shader CFGs.
        let mut stack: Vec<(usize, usize)> = vec![(entry, 0)];
        visited[entry] = true;
        while let Some((u, ci)) = stack.last_mut() {
            let u = *u;
            if *ci < succs[u].len() {
                let v = succs[u][*ci];
                *ci += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(u);
                stack.pop();
            }
        }
        post.reverse();
        let order = post;
        let mut rpo_index = vec![None; n];
        for (idx, &node) in order.iter().enumerate() {
            rpo_index[node] = Some(idx);
        }

        let mut preds = vec![Vec::new(); n];
        for &u in &order {
            for &v in &succs[u] {
                if rpo_index[v].is_some() {
                    preds[v].push(u);
                }
            }
        }

        let mut idom: Vec<Option<usize>> = vec![None; n];
        idom[entry] = Some(entry);

        let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
            while b1 != b2 {
                // Both walks stay on processed, reachable blocks, which have an
                // order and an immediate dominator.
                let order = |b: usize| rpo_index[b].expect("a reachable block");
                while order(b1) > order(b2) {
                    b1 = idom[b1].expect("a processed block");
                }
                while order(b2) > order(b1) {
                    b2 = idom[b2].expect("a processed block");
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().skip(1) {
                let mut new_idom = None;
                for &p in &preds[b] {
                    if idom[p].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom != idom[b] {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        idom[entry] = None;

        DominatorTree { order, rpo_index, idom }
    }

    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        let Some(a_idx) = self.rpo_index[a] else {
            return false;
        };
        while let Some(p) = self.idom[b] {
            if p == a {
                return true;
            }
            if self.rpo_index[p].expect("a dominator is reachable") < a_idx {
                return false;
            }
            b = p;
        }
        false
    }

    pub(super) fn immediate(&self, node: usize) -> Option<usize> {
        self.idom.get(node).copied().flatten()
    }
}

#[derive(Clone, Debug)]
pub(super) struct NaturalLoop {
    pub(super) header: usize,
    pub(super) body: BTreeSet<usize>,
    pub(super) exits: Vec<usize>,
    pub(super) parent: Option<usize>,
}

pub(super) struct LoopForest {
    pub(super) loops: Vec<NaturalLoop>,
    /// Innermost loop owning each block, if any.
    pub(super) owner: Vec<Option<usize>>,
}

impl LoopForest {
    pub(super) fn build(succs: &[Vec<usize>], dom: &DominatorTree) -> Result<Self, ()> {
        let n = succs.len();
        let mut preds = vec![Vec::new(); n];
        for &u in &dom.order {
            for &v in &succs[u] {
                if dom.rpo_index[v].is_some() {
                    preds[v].push(u);
                }
            }
        }

        // Collect all back-edges (u -> h where h dominates u), grouped by header.
        let mut back_by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &u in &dom.order {
            for &v in &succs[u] {
                if dom.rpo_index[v].is_none() {
                    continue;
                }
                if dom.dominates(v, u) {
                    back_by_header.entry(v).or_default().push(u);
                } else if dom.rpo_index[v].expect("checked above")
                    <= dom.rpo_index[u].expect("`order` holds reachable blocks")
                {
                    // Non-dominating retreating edge => irreducible loop.
                    return Err(());
                }
            }
        }

        let mut loops = Vec::new();
        for (header, latches) in back_by_header {
            let mut body = BTreeSet::from([header]);
            let mut work = Vec::new();
            for latch in latches {
                if body.insert(latch) {
                    work.push(latch);
                }
            }
            while let Some(node) = work.pop() {
                for &p in &preds[node] {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
            // Verify reducibility: every entry into body from outside must target header.
            for &member in &body {
                if member == header {
                    continue;
                }
                for &p in &preds[member] {
                    if !body.contains(&p) {
                        return Err(());
                    }
                }
            }
            let mut exit_set = BTreeSet::new();
            for &member in &body {
                for &s in &succs[member] {
                    if !body.contains(&s) {
                        exit_set.insert(s);
                    }
                }
            }
            // A loop with no explicit exit edge leaves only when its iteration
            // guard trips, just like the block dispatcher; bind it to the program
            // exit so the scope graph remains connected without any member selecting it.
            if exit_set.is_empty() {
                exit_set.insert(succs.len() - 1);
            }
            loops.push(NaturalLoop { header, body, exits: exit_set.into_iter().collect(), parent: None });
        }

        // Compute loop nesting: parent is the smallest strictly enclosing loop.
        let count = loops.len();
        for i in 0..count {
            let header = loops[i].header;
            let mut best: Option<(usize, usize)> = None;
            for j in 0..count {
                if i != j && loops[j].body.contains(&header) {
                    let sz = loops[j].body.len();
                    if best.is_none_or(|(_, bsz)| sz < bsz) {
                        best = Some((j, sz));
                    }
                }
            }
            loops[i].parent = best.map(|(j, _)| j);
        }

        let mut owner = vec![None; n];
        for &node in &dom.order {
            let mut best: Option<(usize, usize)> = None;
            for (li, lp) in loops.iter().enumerate() {
                if lp.body.contains(&node) {
                    let sz = lp.body.len();
                    if best.is_none_or(|(_, bsz)| sz < bsz) {
                        best = Some((li, sz));
                    }
                }
            }
            owner[node] = best.map(|(li, _)| li);
        }

        Ok(LoopForest { loops, owner })
    }

    pub(super) fn direct_child_loop(&self, block: usize, current_loop: Option<usize>) -> Option<usize> {
        let mut cur = self.owner[block]?;
        loop {
            if Some(cur) == current_loop {
                return None;
            }
            if self.loops[cur].parent == current_loop {
                return Some(cur);
            }
            cur = self.loops[cur].parent?;
        }
    }
}

/// Emit structured HLSL for the shader body into `em.body`.
/// Returns `Ok(true)` if structured emission succeeded, `Ok(false)` if the CFG
/// is irreducible or hits nesting/growth fallbacks (caller uses fallback emission),
/// or `Err` on an instruction translation error.
pub(in crate::hlsl) fn try_emit(em: &mut Emitter<'_>, is_ps: bool, entry: usize) -> Result<bool, String> {
    let (mut graph, ranges) = FlowGraph::build_skeleton(em, entry)?;
    if graph.blocks.is_empty() {
        return Ok(true);
    }
    let dom = DominatorTree::build(&graph.succs, 0);
    let Ok(forest) = LoopForest::build(&graph.succs, &dom) else {
        return Ok(false);
    };
    if forest.loops.is_empty() && !graph.blocks.iter().any(|b| matches!(b.term, Terminator::Branch { .. })) {
        return Ok(false);
    }
    graph.render_blocks(em, is_ps, &ranges, &forest)?;
    let Ok((mut emitter, top)) = RegionEmitter::new(&graph, &forest) else {
        return Ok(false);
    };
    // A back edge with a verified guest trip bound (`wave_bounded_latches`) keeps no
    // watchdog, as in the skip-flag form: a translator cap would truncate it.
    emitter.uncapped = (0..graph.blocks.len())
        .filter(|&bi| em.wave_bounded_latches.contains(&(ranges[bi].1 - 1)))
        .filter_map(|bi| match graph.blocks[bi].term {
            Terminator::Jump(t) | Terminator::Branch { taken: t, .. } => Some(t),
            Terminator::Exit => None,
        })
        .collect();
    emitter.loop_cap = crate::loop_guard::cap(em.ex.stage);
    emitter.loop_report = em.loop_report;
    emitter.nested_cap = crate::loop_guard::enabled().then(|| crate::loop_guard::dispatch_cap(em.ex.stage));
    if emitter.emit_top(&top).is_err() {
        return Ok(false);
    }
    for line in emitter.lines {
        em.body.push_str(&line);
        em.body.push('\n');
    }
    Ok(true)
}

#[cfg(test)]
#[path = "../../tests/hlsl/structured_cfg.rs"]
mod tests;
