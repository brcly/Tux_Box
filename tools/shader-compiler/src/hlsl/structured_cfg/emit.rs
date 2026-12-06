//! Scope-graph construction and structured region emission for reducible CFGs.

use std::collections::{HashMap, HashSet};

use super::{DominatorTree, FlowGraph, LoopForest, Terminator};

/// Maximum HLSL nesting depth before falling back to guarded topological flow
/// inside the current scope (DXC/Clang allows 256 brackets total).
const MAX_DEPTH: usize = 96;
/// Maximum allowed block-line growth factor (150%) + slack before guarded fallback.
const GROWTH_PERCENT: usize = 150;
const GROWTH_SLACK: usize = 256;
/// Small exit tails up to this many lines are cloned into arms so early returns
/// emit cleanly as `if (c) { <tail>; break; }` instead of wrapping the remainder.
const EXIT_TAIL_LINES: usize = 48;
/// Nesting levels shown by indentation. Deeper code keeps this indent: at
/// two spaces a level, leading spaces were half the bytes of the deepest
/// programs (6.8 of 13 MB), which DXC skips but the size budget counts.
const MAX_INDENT_DEPTH: usize = 8;
/// Iteration watchdog cap on emitted natural loops.
const LOOP_CAP: u32 = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ScopeNode {
    Block(usize),
    Loop(usize),
    Continue,
    Exit(usize),
    Sink,
}

impl ScopeNode {
    fn is_code(self) -> bool {
        matches!(self, ScopeNode::Block(_) | ScopeNode::Loop(_))
    }
}

pub(super) struct ScopeGraph {
    loop_id: Option<usize>,
    nodes: Vec<ScopeNode>,
    succs: Vec<Vec<usize>>,
    entry: usize,
    sink: usize,
    post_dom: DominatorTree,
    main_post_dom: DominatorTree,
    weights: Vec<usize>,
}

impl ScopeGraph {
    fn build(graph: &FlowGraph, forest: &LoopForest, loop_id: Option<usize>, entry_block: usize) -> Result<Self, ()> {
        let mut nodes: Vec<ScopeNode> = Vec::new();
        let mut succs: Vec<Vec<usize>> = Vec::new();
        let mut locals: HashMap<ScopeNode, usize> = HashMap::new();

        let add = |node: ScopeNode,
                   nodes: &mut Vec<ScopeNode>,
                   succs: &mut Vec<Vec<usize>>,
                   locals: &mut HashMap<ScopeNode, usize>|
         -> usize {
            if let Some(&id) = locals.get(&node) {
                return id;
            }
            let id = nodes.len();
            nodes.push(node);
            succs.push(Vec::new());
            locals.insert(node, id);
            id
        };

        let representative = |target: usize| -> ScopeNode {
            if let Some(lid) = loop_id {
                let lp = &forest.loops[lid];
                if target == lp.header {
                    return ScopeNode::Continue;
                }
                if !lp.body.contains(&target) {
                    return ScopeNode::Exit(target);
                }
            } else if target == graph.exit {
                return ScopeNode::Exit(graph.exit);
            }
            if let Some(child) = forest.direct_child_loop(target, loop_id)
                && forest.loops[child].header == target
            {
                return ScopeNode::Loop(child);
            }
            ScopeNode::Block(target)
        };

        let start_node = if loop_id.is_some() { ScopeNode::Block(entry_block) } else { representative(entry_block) };
        let entry = add(start_node, &mut nodes, &mut succs, &mut locals);

        let mut cursor = 0;
        while cursor < nodes.len() {
            let node = nodes[cursor];
            let targets: Vec<usize> = match node {
                ScopeNode::Block(b) => graph.succs[b].clone(),
                ScopeNode::Loop(cid) => forest.loops[cid].exits.clone(),
                ScopeNode::Continue | ScopeNode::Exit(_) | ScopeNode::Sink => Vec::new(),
            };
            let mut edges = Vec::with_capacity(targets.len());
            for t in targets {
                let rep = representative(t);
                let lid = add(rep, &mut nodes, &mut succs, &mut locals);
                edges.push(lid);
            }
            succs[cursor] = edges;
            cursor += 1;
        }

        let sink = add(ScopeNode::Sink, &mut nodes, &mut succs, &mut locals);
        for local in 0..sink {
            if matches!(nodes[local], ScopeNode::Continue | ScopeNode::Exit(_)) {
                succs[local].push(sink);
            }
        }

        let weights: Vec<usize> = nodes
            .iter()
            .map(|&n| match n {
                ScopeNode::Block(b) => graph.blocks[b].lines.len().max(1),
                ScopeNode::Loop(cid) => {
                    forest.loops[cid].body.iter().map(|&b| graph.blocks[b].lines.len().max(1)).sum()
                }
                ScopeNode::Continue | ScopeNode::Exit(_) | ScopeNode::Sink => 0,
            })
            .collect();

        let reverse = |edges: &[Vec<usize>]| -> Vec<Vec<usize>> {
            let mut rev = vec![Vec::new(); edges.len()];
            for (u, vs) in edges.iter().enumerate() {
                for &v in vs {
                    rev[v].push(u);
                }
            }
            rev
        };

        let post_dom = DominatorTree::build(&reverse(&succs), sink);
        if post_dom.order.len() != nodes.len() {
            return Err(());
        }

        // Build main-graph edges excluding loop exits or small exit tails at top level.
        let mut is_exit_tail = vec![false; nodes.len()];
        if loop_id.is_none() {
            for local in 0..sink {
                if !nodes[local].is_code() {
                    continue;
                }
                let mut seen = HashSet::new();
                let mut stack = vec![local];
                let mut w = 0usize;
                let mut ok = true;
                while let Some(u) = stack.pop() {
                    if matches!(nodes[u], ScopeNode::Continue) {
                        ok = false;
                        break;
                    }
                    if !nodes[u].is_code() || !seen.insert(u) {
                        continue;
                    }
                    w += weights[u];
                    if w > EXIT_TAIL_LINES {
                        ok = false;
                        break;
                    }
                    for &s in &succs[u] {
                        stack.push(s);
                    }
                }
                is_exit_tail[local] = ok;
            }
        }

        let mut main_succs = vec![Vec::new(); nodes.len()];
        for local in 0..sink {
            if !nodes[local].is_code() {
                main_succs[local] = succs[local].clone();
                continue;
            }
            let filtered: Vec<usize> = succs[local]
                .iter()
                .copied()
                .filter(|&s| {
                    if loop_id.is_some() {
                        !matches!(nodes[s], ScopeNode::Exit(_))
                    } else {
                        !matches!(nodes[s], ScopeNode::Exit(_)) && !is_exit_tail[s]
                    }
                })
                .collect();
            main_succs[local] = if filtered.is_empty() { succs[local].clone() } else { filtered };
        }
        let main_post_dom = DominatorTree::build(&reverse(&main_succs), sink);

        Ok(ScopeGraph { loop_id, nodes, succs, entry, sink, post_dom, main_post_dom, weights })
    }

    fn join(&self, local: usize) -> Option<usize> {
        let pdom = self.post_dom.immediate(local).unwrap_or(self.sink);
        if self.nodes[pdom].is_code() {
            return Some(pdom);
        }
        if let Some(main) = self.main_post_dom.immediate(local)
            && self.nodes[main].is_code()
        {
            return Some(main);
        }
        if pdom == self.sink { None } else { Some(pdom) }
    }

    fn reaches(&self, from: usize, target: usize) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![from];
        while let Some(u) = stack.pop() {
            if u == target {
                return true;
            }
            if !seen.insert(u) {
                continue;
            }
            for &s in &self.succs[u] {
                stack.push(s);
            }
        }
        false
    }

    fn total_weight(&self) -> usize {
        (0..self.nodes.len()).filter(|&i| self.nodes[i].is_code()).map(|i| self.weights[i]).sum()
    }

    fn reach_weight(&self, start: usize) -> usize {
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        let mut w = 0usize;
        while let Some(u) = stack.pop() {
            if !self.nodes[u].is_code() || !seen.insert(u) {
                continue;
            }
            w += self.weights[u];
            for &s in &self.succs[u] {
                stack.push(s);
            }
        }
        w
    }

    fn code_order(&self) -> Vec<usize> {
        // Reverse postorder over the acyclic scope graph gives topological order.
        let mut visited = vec![false; self.nodes.len()];
        let mut post = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(self.entry, 0)];
        visited[self.entry] = true;
        while let Some((u, ci)) = stack.last_mut() {
            let u = *u;
            if *ci < self.succs[u].len() {
                let v = self.succs[u][*ci];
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
        post.into_iter().filter(|&n| self.nodes[n].is_code()).collect()
    }
}

struct ScopeFrame {
    start_emitted: usize,
    limit: usize,
}

#[derive(Clone, Copy)]
struct Flow<'a> {
    scope: &'a ScopeGraph,
    exit_selector: Option<&'a str>,
    stop: usize,
    tail: bool,
}

pub(super) struct RegionEmitter<'a> {
    graph: &'a FlowGraph,
    forest: &'a LoopForest,
    scopes: HashMap<usize, ScopeGraph>,
    pub(super) lines: Vec<String>,
    frames: Vec<ScopeFrame>,
    emitted: usize,
    loop_seq: usize,
    guard_seq: usize,
    early_end: bool,
    /// Rounds per loop (`loop_guard::cap`). Each loop counts from zero on entry,
    /// so its exit is uniform whenever its own trip count is.
    pub(super) loop_cap: u32,
    /// Shared budget across parented structured loops (`loop_guard::dispatch_cap`),
    /// so nested loops cannot multiply `loop_cap` without adding a counter to
    /// single-loop programs. `None` when `TUXBOX_LOOP_GUARD=0`.
    pub(super) nested_cap: Option<u32>,
    used_nested_guard: bool,
    /// Header blocks of loops whose guest trip bound is verified: no watchdog.
    pub(super) uncapped: HashSet<usize>,
    /// The loop report's key for site 0 (`crate::loop_report`), when the root has one.
    pub(super) loop_report: Option<u32>,
}

impl<'a> RegionEmitter<'a> {
    pub(super) fn new(graph: &'a FlowGraph, forest: &'a LoopForest) -> Result<(Self, ScopeGraph), ()> {
        let top = ScopeGraph::build(graph, forest, None, 0)?;
        let mut scopes = HashMap::new();
        for (li, lp) in forest.loops.iter().enumerate() {
            scopes.insert(li, ScopeGraph::build(graph, forest, Some(li), lp.header)?);
        }
        Ok((
            RegionEmitter {
                graph,
                forest,
                scopes,
                lines: Vec::new(),
                frames: Vec::new(),
                emitted: 0,
                loop_seq: 0,
                guard_seq: 0,
                early_end: false,
                loop_cap: LOOP_CAP,
                nested_cap: None,
                used_nested_guard: false,
                uncapped: HashSet::new(),
                loop_report: None,
            },
            top,
        ))
    }

    fn indent(depth: usize) -> String {
        "    ".to_string() + &"  ".repeat(depth.min(MAX_INDENT_DEPTH))
    }

    fn add(&mut self, depth: usize, text: &str) {
        self.lines.push(format!("{}{text}", Self::indent(depth)));
    }

    fn check_budget(&self) -> Result<(), usize> {
        for (idx, frame) in self.frames.iter().enumerate().rev() {
            if self.emitted.saturating_sub(frame.start_emitted) > frame.limit {
                return Err(idx);
            }
        }
        Ok(())
    }

    pub(super) fn emit_top(&mut self, top: &ScopeGraph) -> Result<(), ()> {
        self.emit_scope(top, None, 0).map_err(|_| ())?;
        if self.early_end {
            self.lines.insert(0, "    do {".to_string());
            self.lines.push("    } while (false);".to_string());
        }
        if self.used_nested_guard {
            self.lines.insert(0, "    uint tb_nested_guard = 0u;".to_string());
        }
        Ok(())
    }

    fn emit_scope(&mut self, scope: &ScopeGraph, exit_selector: Option<&str>, depth: usize) -> Result<(), usize> {
        let mark_lines = self.lines.len();
        let mark_emitted = self.emitted;
        let mark_early = self.early_end;
        let mark_nested = self.used_nested_guard;
        let limit = (scope.total_weight() * GROWTH_PERCENT / 100) + GROWTH_SLACK;
        let frame_idx = self.frames.len();
        self.frames.push(ScopeFrame { start_emitted: self.emitted, limit });

        let flow = Flow { scope, exit_selector, stop: scope.sink, tail: true };
        let res = self.emit_from(flow, scope.entry, depth);
        self.frames.pop();

        match res {
            Ok(()) => Ok(()),
            Err(overflow_frame) if overflow_frame == frame_idx => {
                self.lines.truncate(mark_lines);
                self.emitted = mark_emitted;
                self.early_end = mark_early;
                self.used_nested_guard = mark_nested;
                self.emit_guarded(scope, exit_selector, depth)
            }
            Err(outer) => Err(outer),
        }
    }

    fn emit_from(&mut self, flow: Flow<'_>, start: usize, depth: usize) -> Result<(), usize> {
        if depth > MAX_DEPTH {
            return Err(self.frames.len().saturating_sub(1));
        }
        let scope = flow.scope;
        let mut local = start;
        while local != flow.stop {
            let node = scope.nodes[local];
            if !node.is_code() {
                self.emit_leave(flow, node, depth);
                return Ok(());
            }

            let loop_sel = self.emit_node(node, depth)?;
            let succs = &scope.succs[local];
            if succs.is_empty() {
                return Ok(());
            }
            if succs.iter().all(|&s| s == succs[0]) {
                local = succs[0];
                continue;
            }

            let join = Self::choose_join(flow, local);
            local = match join {
                Some(j) => self.emit_branches(flow, node, loop_sel.as_deref(), succs, j, depth)?,
                None => self.emit_split(flow, node, loop_sel.as_deref(), succs, depth)?,
            };
        }
        Ok(())
    }

    fn choose_join(flow: Flow<'_>, local: usize) -> Option<usize> {
        let scope = flow.scope;
        let join = scope.join(local);
        if flow.stop == scope.sink || join == Some(flow.stop) {
            return join;
        }
        if let Some(j) = join
            && scope.reaches(j, flow.stop)
        {
            return Some(j);
        }
        if scope.succs[local].iter().any(|&t| scope.reaches(t, flow.stop)) {
            return Some(flow.stop);
        }
        join
    }

    fn emit_node(&mut self, node: ScopeNode, depth: usize) -> Result<Option<String>, usize> {
        match node {
            ScopeNode::Block(b) => {
                for line in &self.graph.blocks[b].lines {
                    self.add(depth, line);
                }
                self.emitted += self.graph.blocks[b].lines.len().max(1);
                self.check_budget()?;
                Ok(None)
            }
            ScopeNode::Loop(lid) => {
                let id = self.loop_seq;
                self.loop_seq += 1;
                let multi_exit = self.forest.loops[lid].exits.len() > 1;
                let selector = multi_exit.then(|| format!("tb_ex{id}"));
                if let Some(sel) = &selector {
                    self.add(depth, &format!("uint {sel} = 0u;"));
                }
                // The watchdog counts at the top of the body rather than in a
                // `for` header, and steps with `min(n + 1, cap)` rather than
                // `n += 1`. The check above it leaves every count below its
                // cap, so the `min` never changes a value, but DXC's scalar
                // evolution cannot see an induction variable through it. A
                // trip count it can work out sends induction variable
                // simplification and loop deletion through every user of the
                // loop's header values, which in a translated program is all
                // code after the loop: 8% of DXC's instructions on a program
                // with 178 loops, 5% over 64 programs, for one `umin` per
                // round in the DXIL. `continue` still passes the count.
                let nested = self.forest.loops[lid].parent.is_some();
                // Each round's count, where it reaches a power of two.
                let note = self
                    .loop_report
                    .map(|base| format!(" tb_loop_note({}u, tb_g{id});", crate::loop_report::key(base, id)))
                    .unwrap_or_default();
                if self.uncapped.contains(&self.forest.loops[lid].header) {
                    // Neither its own count nor the shared nested budget: the
                    // skip-flag form leaves this back edge unguarded too.
                    self.add(depth, "[loop] while (true) {");
                } else if let Some(nested_cap) = self.nested_cap.filter(|_| nested) {
                    self.used_nested_guard = true;
                    self.add(depth, &format!("uint tb_g{id} = 0u;"));
                    self.add(
                        depth,
                        &format!(
                            "[loop] while (true) {{ if (tb_g{id} == {cap}u || tb_nested_guard == {nested_cap}u) break; tb_g{id} = min(tb_g{id} + 1u, {cap}u); tb_nested_guard = min(tb_nested_guard + 1u, {nested_cap}u);{note}",
                            cap = self.loop_cap
                        ),
                    );
                } else {
                    self.add(depth, &format!("uint tb_g{id} = 0u;"));
                    self.add(
                        depth,
                        &format!(
                            "[loop] while (true) {{ if (tb_g{id} == {cap}u) break; tb_g{id} = min(tb_g{id} + 1u, {cap}u);{note}",
                            cap = self.loop_cap
                        ),
                    );
                }
                let child = self.scopes.remove(&lid).expect("child loop scope");
                let res = self.emit_scope(&child, selector.as_deref(), depth + 1);
                self.scopes.insert(lid, child);
                res?;
                self.add(depth, "}");
                Ok(selector)
            }
            ScopeNode::Continue | ScopeNode::Exit(_) | ScopeNode::Sink => Ok(None),
        }
    }

    fn emit_leave(&mut self, flow: Flow<'_>, node: ScopeNode, depth: usize) {
        if flow.tail && (!matches!(node, ScopeNode::Exit(_)) || flow.scope.loop_id.is_none()) {
            return;
        }
        match node {
            ScopeNode::Continue => self.add(depth, "continue;"),
            ScopeNode::Exit(_) if flow.scope.loop_id.is_none() => {
                self.early_end = true;
                self.add(depth, "break;");
            }
            ScopeNode::Exit(target) => {
                if let Some(sel) = flow.exit_selector {
                    let lid = flow.scope.loop_id.expect("an exit selector belongs to a loop scope");
                    let idx = self.forest.loops[lid].exits.iter().position(|&x| x == target).unwrap_or(0);
                    self.add(depth, &format!("{sel} = {idx}u; break;"));
                } else {
                    self.add(depth, "break;");
                }
            }
            ScopeNode::Block(_) | ScopeNode::Loop(_) | ScopeNode::Sink => {}
        }
    }

    fn arm_cond(&self, node: ScopeNode, loop_sel: Option<&str>, arm_indices: &[usize]) -> String {
        match node {
            ScopeNode::Block(b) => {
                let Terminator::Branch { cond, .. } = &self.graph.blocks[b].term else {
                    return "true".to_string();
                };
                if arm_indices == [0] {
                    cond.clone()
                } else {
                    let c = cond.trim();
                    if let Some(inner) = c.strip_prefix('!').filter(|s| !s.contains("&&") && !s.contains("||")) {
                        inner.to_string()
                    } else if let Some(lhs) =
                        c.strip_suffix(" == 0u").filter(|l| !l.contains("&&") && !l.contains("||"))
                    {
                        format!("{lhs} != 0u")
                    } else if let Some(lhs) =
                        c.strip_suffix(" != 0u").filter(|l| !l.contains("&&") && !l.contains("||"))
                    {
                        format!("{lhs} == 0u")
                    } else {
                        format!("!({cond})")
                    }
                }
            }
            ScopeNode::Loop(_) => {
                let sel = loop_sel.unwrap_or("0u");
                arm_indices.iter().map(|&i| format!("{sel} == {i}u")).collect::<Vec<_>>().join(" || ")
            }
            ScopeNode::Continue | ScopeNode::Exit(_) | ScopeNode::Sink => "true".to_string(),
        }
    }

    fn group_arms(succs: &[usize], skip_target: Option<usize>) -> Vec<(usize, Vec<usize>)> {
        let mut arms: Vec<(usize, Vec<usize>)> = Vec::new();
        for (idx, &t) in succs.iter().enumerate() {
            if Some(t) == skip_target {
                continue;
            }
            if let Some((_, indices)) = arms.iter_mut().find(|(target, _)| *target == t) {
                indices.push(idx);
            } else {
                arms.push((t, vec![idx]));
            }
        }
        arms
    }

    fn emit_branches(
        &mut self,
        flow: Flow<'_>,
        node: ScopeNode,
        loop_sel: Option<&str>,
        succs: &[usize],
        join: usize,
        depth: usize,
    ) -> Result<usize, usize> {
        let arms = Self::group_arms(succs, Some(join));
        let total_arms: usize = arms.iter().map(|(_, ids)| ids.len()).sum();
        let complete = total_arms == succs.len();
        let inner = Flow { stop: join, tail: false, ..flow };

        for (ai, (target, indices)) in arms.iter().enumerate() {
            let is_last = ai + 1 == arms.len();
            if ai == 0 {
                let cond = self.arm_cond(node, loop_sel, indices);
                self.add(depth, &format!("if ({cond}) {{"));
            } else if is_last && complete {
                self.add(depth, "} else {");
            } else {
                let cond = self.arm_cond(node, loop_sel, indices);
                self.add(depth, &format!("}} else if ({cond}) {{"));
            }
            self.emit_from(inner, *target, depth + 1)?;
        }
        if !arms.is_empty() {
            self.add(depth, "}");
        }
        Ok(join)
    }

    fn emit_split(
        &mut self,
        flow: Flow<'_>,
        node: ScopeNode,
        loop_sel: Option<&str>,
        succs: &[usize],
        depth: usize,
    ) -> Result<usize, usize> {
        let mut arms = Self::group_arms(succs, None);
        // Place the heaviest arm last so it continues un-indented after the branch.
        let heaviest_pos =
            arms.iter().enumerate().max_by_key(|(_, (t, _))| flow.scope.reach_weight(*t)).map(|(i, _)| i).unwrap_or(0);
        let (fall_target, _) = arms.remove(heaviest_pos);
        let inner = Flow { stop: flow.scope.sink, tail: false, ..flow };
        for (target, indices) in &arms {
            let cond = self.arm_cond(node, loop_sel, indices);
            self.add(depth, &format!("if ({cond}) {{"));
            self.emit_from(inner, *target, depth + 1)?;
            self.add(depth, "}");
        }
        Ok(fall_target)
    }

    /// Guarded topological fallback for an oversized single scope: keeps nested
    /// loops structured while preventing exponential block duplication.
    fn emit_guarded(&mut self, scope: &ScopeGraph, exit_selector: Option<&str>, depth: usize) -> Result<(), usize> {
        let gid = self.guard_seq;
        self.guard_seq += 1;
        let var = format!("tb_fl{gid}");
        self.add(depth, &format!("uint {var} = {}u;", scope.entry));

        let order = scope.code_order();
        for local in order {
            let node = scope.nodes[local];
            self.add(depth, &format!("if ({var} == {local}u) {{"));
            let loop_sel = self.emit_node(node, depth + 1)?;
            let succs = &scope.succs[local];
            if succs.len() == 1 || succs.iter().all(|&s| s == succs[0]) {
                self.emit_guarded_edge(scope, exit_selector, &var, succs[0], depth + 1);
            } else {
                let arms = Self::group_arms(succs, None);
                for (ai, (target, indices)) in arms.iter().enumerate() {
                    let is_last = ai + 1 == arms.len();
                    if ai == 0 {
                        let cond = self.arm_cond(node, loop_sel.as_deref(), indices);
                        self.add(depth + 1, &format!("if ({cond}) {{"));
                    } else if is_last {
                        self.add(depth + 1, "} else {");
                    } else {
                        let cond = self.arm_cond(node, loop_sel.as_deref(), indices);
                        self.add(depth + 1, &format!("}} else if ({cond}) {{"));
                    }
                    self.emit_guarded_edge(scope, exit_selector, &var, *target, depth + 2);
                }
                self.add(depth + 1, "}");
            }
            self.add(depth, "}");
        }
        Ok(())
    }

    fn emit_guarded_edge(
        &mut self,
        scope: &ScopeGraph,
        exit_selector: Option<&str>,
        var: &str,
        target: usize,
        depth: usize,
    ) {
        let node = scope.nodes[target];
        if node.is_code() {
            self.add(depth, &format!("{var} = {target}u;"));
        } else {
            let flow = Flow { scope, exit_selector, stop: scope.sink, tail: false };
            self.emit_leave(flow, node, depth);
        }
    }
}
