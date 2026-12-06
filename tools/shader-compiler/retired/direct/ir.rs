//! A function under construction, in SSA form from the start.
//!
//! Registers are variables. Reading one walks back to its definition and
//! inserts a phi where control flow joins (Braun et al., "Simple and
//! Efficient Construction of Static Single Assignment Form", 2013): a block
//! is sealed once all its predecessors are known, and the phis it was given
//! before that are completed then. A phi whose operands are all one value is
//! replaced by that value. Instructions are numbered as they are created and
//! renumbered when the function is flattened into the module.
use std::collections::{HashMap, HashSet};
use tuxbox_dxil::module::{Instruction, Type, TypeId, Value};
mod edge;
mod mask_changes;
mod masks;

/// A register as the lowering names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Reg {
    S(u8),
    V(u8),
    /// The upper console lane's copy of a vector register in paired wave64.
    Vh(u8),
    /// Bits exported to a raster signature row and column on this path.
    Output(u8, u8),
    ExecLo,
    ExecHi,
    VccLo,
    VccHi,
    Scc,
    M0,
    /// A modeled hardware register: 0 MODE, 1 and 2 the flat scratch words.
    Hw(u8),
    /// The lane's loop rounds so far (`tb_guard`).
    Guard,
    /// Rounds of loops that synchronize the group (`tb_sync_guard`).
    SyncGuard,
    /// The next program block of a dispatch loop.
    Pc,
    /// A mask word's ballot captured after the instruction that wrote it.
    Ballot(u8),
    /// The lane count a vote took after instruction n (`tb_votes<n>`).
    Vote(u32),
    /// A temporary a rewrite added (`tb_s{n}`).
    Temp(u16),
    /// The descriptor a scalar register pair holds, by table slot (`tb_dsel{n}`).
    Dsel(u16),
    /// Bitmap bit for an image descriptor loaded into this SGPR. Zero means unknown.
    HeapWriteBit(u8),
}

struct Block {
    preds: Vec<usize>,
    phis: Vec<u32>,
    code: Vec<u32>,
    sealed: bool,
}

/// A register class kept in a local array, for programs that address its
/// registers relatively (`tb_v`, `tb_s`): reads and writes are loads and stores.
#[derive(Clone)]
pub(super) struct Table {
    /// The array (an `alloca`), its type, a pointer to one word, the word type.
    pub(super) array: Value,
    pub(super) array_ty: TypeId,
    pub(super) word_ptr: TypeId,
    /// Constant indices 0..len, the first being the zero the GEPs start with.
    pub(super) index: Vec<Value>,
}

pub(super) struct Body {
    blocks: Vec<Block>,
    /// Vector and scalar register tables, when the program addresses them relatively.
    pub(super) vtable: Option<Table>,
    /// The upper console lane's vector registers, in paired wave64.
    pub(super) vhtable: Option<Table>,
    pub(super) stable: Option<Table>,
    pub(super) track_heap_writes: bool,
    /// Proven whole-quad mask expansions and the lane bits they expand.
    pub(super) quad_masks: HashMap<Value, Value>,
    insts: Vec<(Instruction, Option<TypeId>)>,
    defs: HashMap<(Reg, usize), Value>,
    /// Phis created in a block before it was sealed, to complete at sealing.
    incomplete: HashMap<usize, Vec<(Reg, u32)>>,
    /// Trivial phis and what they stand for.
    replaced: HashMap<u32, Value>,
    /// The value a register holds before the program writes it.
    initial: HashMap<Reg, Value>,
    /// The type every register value has.
    word: TypeId,
    flag: TypeId,
    zero: Value,
    /// Values the HLSL computes in `precise` variables.
    precise_roots: Vec<Value>,
}

impl Body {
    /// A function of `blocks` basic blocks whose registers are `word`-typed,
    /// unset registers reading `zero`.
    pub(super) fn new(blocks: usize, word: TypeId, flag: TypeId, zero: Value) -> Self {
        Self {
            blocks: (0..blocks)
                .map(|_| Block { preds: Vec::new(), phis: Vec::new(), code: Vec::new(), sealed: false })
                .collect(),
            vtable: None,
            vhtable: None,
            stable: None,
            track_heap_writes: false,
            quad_masks: HashMap::new(),
            insts: Vec::new(),
            defs: HashMap::new(),
            incomplete: HashMap::new(),
            replaced: HashMap::new(),
            initial: HashMap::new(),
            word,
            flag,
            zero,
            precise_roots: Vec::new(),
        }
    }

    /// `value` is computed as the HLSL computes a `precise` variable.
    pub(super) fn precise(&mut self, value: Value) {
        self.precise_roots.push(value);
    }

    /// Every instruction a `precise` value depends on, as DXC's precise
    /// propagation finds them: through every operand, integer or float, and
    /// from a load to the stores into the same table.
    fn precise_set(&self) -> std::collections::HashSet<u32> {
        let mut stores: HashMap<Value, Vec<Value>> = HashMap::new();
        for (inst, _) in &self.insts {
            if let Instruction::Store(pointer, value, _) = inst {
                stores.entry(self.table_base(*pointer)).or_default().push(*value);
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut work: Vec<Value> = self.precise_roots.clone();
        while let Some(value) = work.pop() {
            let Value::Result(id) = self.resolve(value) else { continue };
            if !seen.insert(id) {
                continue;
            }
            let inst = &self.insts[id as usize].0;
            operands(inst, &mut |v| work.push(v));
            if let Instruction::Load(_, pointer, _) = inst {
                work.extend(stores.get(&self.table_base(*pointer)).into_iter().flatten().copied());
            }
        }
        seen
    }

    /// The array a table word's address points into, else the address.
    fn table_base(&self, pointer: Value) -> Value {
        let resolved = self.resolve(pointer);
        let Value::Result(id) = resolved else { return resolved };
        if let Instruction::GetElementPtr(_, _, ops) = &self.insts[id as usize].0 {
            return ops.first().copied().unwrap_or(pointer);
        }
        pointer
    }

    /// Input components on which this straight-line result depends. Walk the
    /// same value operands as dead-code elimination, after constant folding.
    pub(super) fn input_mask(&self, value: Value, inputs: &HashMap<Value, u128>) -> u128 {
        let mut pending = vec![value];
        let mut seen = std::collections::HashSet::new();
        let mut mask = 0;
        while let Some(v) = pending.pop() {
            if let Some(bit) = inputs.get(&v) {
                mask |= bit;
            } else if let Value::Result(id) = self.resolve(v)
                && seen.insert(id)
            {
                operands(&self.insts[id as usize].0, &mut |v| pending.push(v));
            }
        }
        mask
    }

    /// A new empty block, for control flow a single instruction needs.
    pub(super) fn add_block(&mut self) -> usize {
        self.blocks.push(Block { preds: Vec::new(), phis: Vec::new(), code: Vec::new(), sealed: false });
        self.blocks.len() - 1
    }

    pub(super) fn add_edge(&mut self, from: usize, to: usize) {
        self.blocks[to].preds.push(from);
    }

    /// The value `reg` holds on entry when the program has not written it.
    pub(super) fn set_initial(&mut self, reg: Reg, value: Value) {
        if self.table_slot(reg).is_some() {
            // A table register starts as a store in the entry block.
            self.write(reg, 0, value);
            return;
        }
        self.initial.insert(reg, value);
    }

    /// The table and slot of a register kept in a table.
    fn table_slot(&self, reg: Reg) -> Option<(Table, usize)> {
        match reg {
            Reg::V(n) => self.vtable.clone().map(|t| (t, usize::from(n))),
            Reg::Vh(n) => self.vhtable.clone().map(|t| (t, usize::from(n))),
            Reg::S(n) if usize::from(n) < 128 => self.stable.clone().map(|t| (t, usize::from(n))),
            Reg::S(_)
            | Reg::Output(_, _)
            | Reg::ExecLo
            | Reg::ExecHi
            | Reg::VccLo
            | Reg::VccHi
            | Reg::Scc
            | Reg::M0
            | Reg::Hw(_)
            | Reg::Guard
            | Reg::SyncGuard
            | Reg::Pc
            | Reg::Ballot(_)
            | Reg::Vote(_)
            | Reg::Temp(_)
            | Reg::Dsel(_)
            | Reg::HeapWriteBit(_) => None,
        }
    }

    /// The address of word `index` of `table`.
    pub(super) fn table_word(&mut self, block: usize, table: &Table, index: Value) -> Value {
        let gep = Instruction::GetElementPtr(true, table.array_ty, vec![table.array, table.index[0], index]);
        self.push(block, gep, Some(table.word_ptr))
    }

    /// Append an instruction to `block`; its result, if it has a type.
    pub(super) fn push(&mut self, block: usize, inst: Instruction, ty: Option<TypeId>) -> Value {
        let id = u32::try_from(self.insts.len()).expect("fewer than 2^32 instructions");
        self.insts.push((inst, ty));
        self.blocks[block].code.push(id);
        Value::Result(id)
    }

    /// Append to the entry block, staying before its terminator. Lazy
    /// `createHandle` calls belong in the prologue; after a later fork they
    /// must not hide that branch from the reverse-postorder walk.
    pub(super) fn push_prologue(&mut self, inst: Instruction, ty: Option<TypeId>) -> Value {
        let before_end = self.blocks[0].code.last().copied().is_some_and(|i| {
            matches!(
                self.insts[i as usize].0,
                Instruction::Branch(_)
                    | Instruction::CondBranch(..)
                    | Instruction::Return(_)
                    | Instruction::Unreachable
            )
        });
        let id = u32::try_from(self.insts.len()).expect("fewer than 2^32 instructions");
        self.insts.push((inst, ty));
        if before_end {
            let at = self.blocks[0].code.len() - 1;
            self.blocks[0].code.insert(at, id);
        } else {
            self.blocks[0].code.push(id);
        }
        Value::Result(id)
    }

    pub(super) fn write(&mut self, reg: Reg, block: usize, value: Value) {
        if let Some((table, slot)) = self.table_slot(reg) {
            let at = self.table_word(block, &table, table.index[slot]);
            self.push(block, Instruction::Store(at, value, 3), None);
            return;
        }
        if self.track_heap_writes
            && let Reg::S(n) = reg
        {
            // Reusing the index register loses the guest slot it came from.
            self.defs.insert((Reg::HeapWriteBit(n), block), self.zero);
        }
        self.defs.insert((reg, block), value);
    }

    pub(super) fn read(&mut self, reg: Reg, block: usize) -> Value {
        if let Some((table, slot)) = self.table_slot(reg) {
            let at = self.table_word(block, &table, table.index[slot]);
            let word = self.word;
            return self.push(block, Instruction::Load(word, at, 3), Some(word));
        }
        if let Some(&value) = self.defs.get(&(reg, block)) {
            return self.resolve(value);
        }
        self.read_recursive(reg, block)
    }

    fn read_recursive(&mut self, reg: Reg, block: usize) -> Value {
        let value = if !self.blocks[block].sealed {
            let phi = self.new_phi(block);
            self.incomplete.entry(block).or_default().push((reg, phi));
            Value::Result(phi)
        } else if self.blocks[block].preds.is_empty() {
            self.initial.get(&reg).copied().unwrap_or(self.zero)
        } else if let [pred] = self.blocks[block].preds[..] {
            self.read(reg, pred)
        } else {
            let phi = self.new_phi(block);
            // Break cycles: the phi is the register's value while its operands are read.
            self.defs.insert((reg, block), Value::Result(phi));
            self.complete_phi(reg, phi, block)
        };
        self.defs.insert((reg, block), value);
        value
    }

    /// Merge two already computed values at the join of a forward branch.
    pub(super) fn merge_value(&mut self, block: usize, ty: TypeId, edges: [(usize, Value); 2]) -> Value {
        if edges[0].1 == edges[1].1 {
            return edges[0].1;
        }
        let incoming = edges.into_iter().map(|(pred, value)| (value, pred.try_into().expect("block index"))).collect();
        let id = u32::try_from(self.insts.len()).expect("instruction index");
        self.insts.push((Instruction::Phi(ty, incoming), Some(ty)));
        self.blocks[block].phis.push(id);
        Value::Result(id)
    }

    fn new_phi(&mut self, block: usize) -> u32 {
        let id = u32::try_from(self.insts.len()).expect("fewer than 2^32 instructions");
        self.insts.push((Instruction::Phi(self.word, Vec::new()), Some(self.word)));
        self.blocks[block].phis.push(id);
        id
    }

    fn complete_phi(&mut self, reg: Reg, phi: u32, block: usize) -> Value {
        let preds = self.blocks[block].preds.clone();
        let incoming: Vec<(Value, u32)> =
            preds.iter().map(|&p| (self.read(reg, p), u32::try_from(p).expect("fewer than 2^32 blocks"))).collect();
        self.insts[phi as usize].0 = Instruction::Phi(self.word, incoming);
        self.remove_trivial(phi)
    }

    /// A phi whose operands are all one value (besides itself) is that value.
    fn remove_trivial(&mut self, phi: u32) -> Value {
        let Instruction::Phi(_, incoming) = &self.insts[phi as usize].0 else { unreachable!("a phi") };
        let mut same = None;
        for &(value, _) in incoming {
            let value = self.resolve(value);
            if Some(value) == same || value == Value::Result(phi) {
                continue;
            }
            if same.is_some() {
                return Value::Result(phi);
            }
            same = Some(value);
        }
        let same = same.unwrap_or(self.zero);
        self.replaced.insert(phi, same);
        same
    }

    /// Analyses may retain a register version before its loop header is
    /// sealed. Compare the values after resolving eliminated trivial phis.
    pub(super) fn same_value(&self, left: Value, right: Value) -> bool {
        self.resolve(left) == self.resolve(right)
    }

    /// A loop can pass one unchanged value through mutually recursive phis.
    /// Every incoming path must carry that value, and each cycle must have
    /// an incoming definition. Incomplete loop headers cannot prove either.
    pub(super) fn phi_matches(&self, value: Value, expected: Value) -> bool {
        let value = self.resolve(value);
        let expected = self.resolve(expected);
        if value == expected {
            return true;
        }
        let mut phis = HashSet::new();
        let mut users: HashMap<Value, Vec<Value>> = HashMap::new();
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            if value == expected || !phis.insert(value) {
                continue;
            }
            let Value::Result(id) = value else { return false };
            let Instruction::Phi(_, edges) = &self.insts[id as usize].0 else { return false };
            if edges.is_empty() {
                return false;
            }
            for &(operand, _) in edges {
                let operand = self.resolve(operand);
                users.entry(operand).or_default().push(value);
                pending.push(operand);
            }
        }
        pending.push(expected);
        while let Some(input) = pending.pop() {
            if let Some(dependents) = users.remove(&input) {
                pending.extend(dependents.into_iter().filter(|phi| phis.remove(phi)));
            }
        }
        phis.is_empty()
    }

    /// What a value stands for once trivial phis are gone.
    fn resolve(&self, mut value: Value) -> Value {
        while let Value::Result(id) = value {
            match self.replaced.get(&id) {
                Some(&next) => value = next,
                None => break,
            }
        }
        value
    }

    /// All predecessors of `block` are known: complete the phis it was given.
    pub(super) fn seal(&mut self, block: usize) {
        for (reg, phi) in self.incomplete.remove(&block).unwrap_or_default() {
            self.complete_phi(reg, phi, block);
        }
        self.blocks[block].sealed = true;
    }

    /// The blocks block `b`'s terminator can pass control to.
    fn successors(&self, b: usize) -> Vec<usize> {
        let last = self.blocks[b].code.last().map(|&id| &self.insts[id as usize].0);
        match last {
            Some(Instruction::Branch(t)) => vec![*t as usize],
            Some(Instruction::CondBranch(_, t, f)) => vec![*f as usize, *t as usize],
            _ => Vec::new(),
        }
    }

    /// The blocks control reaches in reverse postorder, each block's place in
    /// it (`usize::MAX` for one it never reaches), and the immediate
    /// dominators by place (Cooper, Harvey and Kennedy).
    fn dominators(&self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let order = self.reverse_postorder();
        let mut place = vec![usize::MAX; self.blocks.len()];
        for (at, &b) in order.iter().enumerate() {
            place[b] = at;
        }
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &order {
            for s in self.successors(b) {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; order.len()];
        idom[0] = 0;
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while a > b {
                    a = idom[a];
                }
                while b > a {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for at in 1..order.len() {
                let mut new = usize::MAX;
                for &p in &preds[order[at]] {
                    let pp = place[p];
                    if idom[pp] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX { pp } else { intersect(&idom, pp, new) };
                }
                if new != idom[at] {
                    idom[at] = new;
                    changed = true;
                }
            }
        }
        (order, place, idom)
    }

    /// Whether every loop has one entry, as DXIL requires: each edge to a
    /// block earlier in reverse postorder goes to a block that dominates its
    /// source.
    pub(super) fn reducible(&self) -> bool {
        let (order, place, idom) = self.dominators();
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 {
                return false;
            }
            b = idom[b];
        };
        order
            .iter()
            .enumerate()
            .all(|(at, &b)| self.successors(b).into_iter().all(|s| place[s] > at || dominates(place[s], at)))
    }

    /// Give each loop one latch, as LLVM's loop simplification leaves DXC's
    /// loops: the back edges of a header with several go to a new block that
    /// jumps to it, and the header's phis take their values from phis there.
    /// The DXIL-to-SPIR-V structurizer of vkd3d-proton expects that form.
    pub(super) fn single_latches(&mut self) {
        let (order, place, _) = self.dominators();
        for &header in &order {
            // In a reducible function an edge back in reverse postorder is a back edge.
            let mut latches: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&b| place[b] >= place[header] && self.successors(b).contains(&header))
                .collect();
            latches.dedup();
            if latches.len() < 2 {
                continue;
            }
            let latch = self.add_block();
            let to = |b: usize| u32::try_from(b).expect("fewer than 2^32 blocks");
            let (old, new) = (to(header), to(latch));
            for &b in &latches {
                let id = *self.blocks[b].code.last().expect("a terminator") as usize;
                let terminator = &mut self.insts[id].0;
                if let Instruction::Branch(target) = terminator {
                    *target = new;
                } else if let Instruction::CondBranch(_, t, f) = terminator {
                    for target in [t, f] {
                        if *target == old {
                            *target = new;
                        }
                    }
                }
            }
            self.push(latch, Instruction::Branch(old), None);
            let phis: Vec<u32> =
                self.blocks[header].phis.iter().copied().filter(|p| !self.replaced.contains_key(p)).collect();
            for phi in phis {
                let Instruction::Phi(ty, incoming) = self.insts[phi as usize].0.clone() else { continue };
                let (mut back, mut entry): (Vec<_>, Vec<_>) =
                    incoming.into_iter().partition(|&(_, b)| latches.contains(&(b as usize)));
                back.sort_by_key(|&(_, b)| b);
                back.dedup_by_key(|&mut (_, b)| b);
                let first = self.resolve(back[0].0);
                let value = if back.iter().all(|&(v, _)| self.resolve(v) == first) {
                    first
                } else {
                    let id = u32::try_from(self.insts.len()).expect("fewer than 2^32 instructions");
                    self.insts.push((Instruction::Phi(ty, back), Some(ty)));
                    self.blocks[latch].phis.push(id);
                    Value::Result(id)
                };
                entry.push((value, new));
                self.insts[phi as usize].0 = Instruction::Phi(ty, entry);
            }
            self.blocks[header].preds.retain(|p| !latches.contains(p));
            self.blocks[header].preds.push(latch);
            self.blocks[latch].preds = latches;
            self.blocks[latch].sealed = true;
        }
    }

    /// The blocks control can reach from block 0, in reverse postorder.
    fn reverse_postorder(&self) -> Vec<usize> {
        let successors = |b: usize| self.successors(b);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        // Iterative depth-first walk: (block, successors still to visit).
        let mut stack = vec![(0usize, successors(0))];
        seen[0] = true;
        while let Some((b, rest)) = stack.last_mut() {
            if let Some(next) = rest.pop() {
                if !seen[next] {
                    seen[next] = true;
                    let more = successors(next);
                    stack.push((next, more));
                }
            } else {
                post.push(*b);
                stack.pop();
            }
        }
        post.reverse();
        post
    }

    /// The function's blocks in the module's form, phis first, every value
    /// renumbered to its place.
    pub(super) fn flatten(
        self,
        pure: impl Fn(&Instruction) -> bool,
        is_float: impl Fn(TypeId) -> bool,
    ) -> (Vec<Vec<(Instruction, Option<TypeId>)>>, Vec<u32>) {
        let precise = self.precise_set();
        // Results nothing uses, from instructions with no other effect, go;
        // removing one can leave its operands unused in turn.
        let mut uses = vec![0u32; self.insts.len()];
        let kept = |id: &u32| !self.replaced.contains_key(id);
        let all: Vec<u32> =
            self.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.code)).copied().filter(kept).collect();
        for &id in &all {
            operands(&self.insts[id as usize].0, &mut |v| {
                if let Value::Result(r) = self.resolve(v) {
                    uses[r as usize] += 1;
                }
            });
        }
        let mut dead = vec![false; self.insts.len()];
        let mut work: Vec<u32> = all;
        while let Some(id) = work.pop() {
            let (inst, ty) = &self.insts[id as usize];
            if dead[id as usize] || uses[id as usize] != 0 || ty.is_none() || !pure(inst) {
                continue;
            }
            dead[id as usize] = true;
            operands(inst, &mut |v| {
                if let Value::Result(r) = self.resolve(v) {
                    uses[r as usize] -= 1;
                    work.push(r);
                }
            });
        }
        // Blocks in reverse postorder from the entry: a value's definition
        // then comes before every use outside a phi, as the writer needs.
        let layout = self.reverse_postorder();
        let mut place = vec![u32::MAX; self.blocks.len()];
        for (at, &b) in (0u32..).zip(&layout) {
            place[b] = at;
        }
        let mut order = Vec::new();
        for &b in &layout {
            let block = &self.blocks[b];
            let phis = block.phis.iter().filter(|p| !self.replaced.contains_key(p));
            order.push(phis.chain(&block.code).copied().filter(|id| !dead[*id as usize]).collect::<Vec<u32>>());
        }
        // The flat number of each kept instruction that has a result.
        let mut number = HashMap::new();
        for (next, &id) in (0u32..).zip(order.iter().flatten()) {
            number.insert(id, next);
        }
        let map = |value: Value| match self.resolve(value) {
            Value::Result(id) => Value::Result(number[&id]),
            other @ (Value::Global(_) | Value::Function(_) | Value::Constant(_) | Value::Argument(_)) => other,
        };
        // Precise instructions lose their fast-math flags; precise calls of a
        // float result are listed for `!dx.precise`.
        let mut marked = Vec::new();
        let mut at = 0u32;
        let blocks = order
            .iter()
            .map(|ids| {
                ids.iter()
                    .map(|&id| {
                        let (inst, ty) = &self.insts[id as usize];
                        let mut inst = relabel(remap(&prune(inst, &place), &map), &place);
                        if precise.contains(&id) {
                            if let Instruction::FastBinary(op, a, b) = inst {
                                inst = Instruction::Binary(op, a, b);
                            } else if let Instruction::FastCompare(p, a, b) = inst {
                                inst = Instruction::Compare(p, a, b);
                            }
                            if matches!(inst, Instruction::Call(..)) && ty.is_some_and(&is_float) {
                                marked.push(at);
                            }
                        }
                        at += 1;
                        (inst, *ty)
                    })
                    .collect()
            })
            .collect();
        (blocks, marked)
    }
}

/// Every value operand of `inst`.
fn operands(inst: &Instruction, visit: &mut impl FnMut(Value)) {
    match inst {
        Instruction::Binary(_, a, b)
        | Instruction::FastBinary(_, a, b)
        | Instruction::Compare(_, a, b)
        | Instruction::FastCompare(_, a, b)
        | Instruction::Store(a, b, _) => {
            visit(*a);
            visit(*b);
        }
        Instruction::Cast(_, v, _) | Instruction::ExtractValue(v, _) | Instruction::Load(_, v, _) => visit(*v),
        Instruction::Select(c, a, b) | Instruction::CmpXchg(c, a, b) => {
            visit(*c);
            visit(*a);
            visit(*b);
        }
        Instruction::AtomicRmw(_, a, b) => {
            visit(*a);
            visit(*b);
        }
        Instruction::Call(_, args) | Instruction::GetElementPtr(_, _, args) => args.iter().for_each(|&v| visit(v)),
        Instruction::Phi(_, incoming) => incoming.iter().for_each(|&(v, _)| visit(v)),
        Instruction::CondBranch(c, _, _) => visit(*c),
        Instruction::Return(v) => v.iter().for_each(|&v| visit(v)),
        Instruction::Branch(_) | Instruction::Unreachable | Instruction::Alloca(..) => {}
    }
}

/// `inst` with every value operand passed through `map`.
fn remap(inst: &Instruction, map: &impl Fn(Value) -> Value) -> Instruction {
    let all = |values: &[Value]| values.iter().map(|&v| map(v)).collect::<Vec<_>>();
    match inst {
        Instruction::Binary(op, a, b) => Instruction::Binary(*op, map(*a), map(*b)),
        Instruction::FastBinary(op, a, b) => Instruction::FastBinary(*op, map(*a), map(*b)),
        Instruction::FastCompare(p, a, b) => Instruction::FastCompare(*p, map(*a), map(*b)),
        Instruction::Cast(op, v, ty) => Instruction::Cast(*op, map(*v), *ty),
        Instruction::Compare(p, a, b) => Instruction::Compare(*p, map(*a), map(*b)),
        Instruction::Select(c, a, b) => Instruction::Select(map(*c), map(*a), map(*b)),
        Instruction::ExtractValue(v, idx) => Instruction::ExtractValue(map(*v), idx.clone()),
        Instruction::Call(f, args) => Instruction::Call(*f, all(args)),
        Instruction::Phi(ty, incoming) => Instruction::Phi(*ty, incoming.iter().map(|&(v, b)| (map(v), b)).collect()),
        Instruction::Branch(b) => Instruction::Branch(*b),
        Instruction::CondBranch(c, a, b) => Instruction::CondBranch(map(*c), *a, *b),
        Instruction::Return(v) => Instruction::Return(v.map(map)),
        Instruction::Unreachable => Instruction::Unreachable,
        Instruction::Alloca(ty, count, align) => Instruction::Alloca(*ty, *count, *align),
        Instruction::Load(ty, p, align) => Instruction::Load(*ty, map(*p), *align),
        Instruction::Store(p, v, align) => Instruction::Store(map(*p), map(*v), *align),
        Instruction::GetElementPtr(inbounds, ty, ops) => Instruction::GetElementPtr(*inbounds, *ty, all(ops)),
        Instruction::AtomicRmw(op, p, v) => Instruction::AtomicRmw(*op, map(*p), map(*v)),
        Instruction::CmpXchg(p, c, n) => Instruction::CmpXchg(map(*p), map(*c), map(*n)),
    }
}

/// A phi without the edges from blocks control never reaches, which the
/// layout leaves out.
fn prune(inst: &Instruction, place: &[u32]) -> Instruction {
    let Instruction::Phi(ty, incoming) = inst else { return inst.clone() };
    Instruction::Phi(*ty, incoming.iter().copied().filter(|&(_, b)| place[b as usize] != u32::MAX).collect())
}

/// `inst` with its block numbers moved to their place in the layout.
fn relabel(inst: Instruction, place: &[u32]) -> Instruction {
    let at = |b: u32| place[b as usize];
    match inst {
        Instruction::Branch(b) => Instruction::Branch(at(b)),
        Instruction::CondBranch(c, t, f) => Instruction::CondBranch(c, at(t), at(f)),
        Instruction::Phi(ty, incoming) => Instruction::Phi(ty, incoming.into_iter().map(|(v, b)| (v, at(b))).collect()),
        other @ (Instruction::Binary(..)
        | Instruction::FastBinary(..)
        | Instruction::Cast(..)
        | Instruction::Compare(..)
        | Instruction::FastCompare(..)
        | Instruction::Select(..)
        | Instruction::ExtractValue(..)
        | Instruction::Call(..)
        | Instruction::Return(_)
        | Instruction::Unreachable
        | Instruction::Alloca(..)
        | Instruction::Load(..)
        | Instruction::Store(..)
        | Instruction::GetElementPtr(..)
        | Instruction::AtomicRmw(..)
        | Instruction::CmpXchg(..)) => other,
    }
}

/// Flatten `body` into `function` of `module`.
pub(super) fn define(dx: &mut super::dx::Dx, function: tuxbox_dxil::module::FunctionId, mut body: Body) {
    body.single_latches();
    let (blocks, precise) = body.flatten(
        |inst| match inst {
            Instruction::Call(f, _) => dx.m.is_pure(*f),
            Instruction::Store(..)
            | Instruction::AtomicRmw(..)
            | Instruction::CmpXchg(..)
            | Instruction::Branch(_)
            | Instruction::CondBranch(..)
            | Instruction::Return(_)
            | Instruction::Unreachable
            | Instruction::Alloca(..) => false,
            Instruction::Binary(..)
            | Instruction::FastBinary(..)
            | Instruction::Cast(..)
            | Instruction::Compare(..)
            | Instruction::FastCompare(..)
            | Instruction::Select(..)
            | Instruction::ExtractValue(..)
            | Instruction::Phi(..)
            | Instruction::Load(..)
            | Instruction::GetElementPtr(..) => true,
        },
        |ty| matches!(dx.m.type_of(ty), Type::Half | Type::Float | Type::Double),
    );
    if blocks.iter().flatten().any(|(_, ty)| ty.is_some_and(|t| matches!(dx.m.type_of(t), Type::Double))) {
        dx.uses_doubles();
    }
    dx.record_heap_use(blocks.iter().flatten().map(|(ins, _)| ins));
    dx.m.define(function, blocks);
    dx.m.set_precise(function, precise);
}

#[cfg(test)]
#[path = "../../src/tests/hlsl/constant_phi.rs"]
mod constant_phi_tests;
