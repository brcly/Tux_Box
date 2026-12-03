//! The program walked by every lane of the group in order, as the HLSL's skip
//! flags walk it (`Emitter::emit_program`): a forward branch raises the lane's
//! skip label, the instructions before a pending label run only in the lanes
//! not skipping to it, and a loop is one `do`/`while` with a continue flag.
//! The lowering uses this where lanes exchange values through group memory
//! (compute swizzle): every lane must reach each exchange, so the exchange
//! sits outside the guards, and a lane that skipped its instruction reads 0.
use super::Lowering;
use super::ir::Reg;
use crate::hlsl::rewrite::{GROUP_GATHER, GROUP_READ, exchanges};
use crate::rdna2::{Enc, Insn, Opnd};
use std::collections::{BTreeMap, BTreeSet};
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Type, Value};

/// An open loop: its header block, closing branch and continue flag.
struct Open {
    header: usize,
    back: usize,
    flag: Opnd,
    accepted: bool,
}

/// The branch structure `emit_program` builds: forward branches to their
/// targets, closing back edges to their headers.
struct Shape {
    target: BTreeMap<usize, usize>,
    back: BTreeMap<usize, usize>,
    heads: BTreeMap<usize, usize>,
    labels: BTreeSet<usize>,
    earliest: BTreeMap<usize, usize>,
    loops: Vec<(usize, usize)>,
}

fn shape(insns: &[Insn]) -> Result<Shape, String> {
    let n = insns.len();
    let end = insns.last().map_or(0, |l| l.offset + l.dwords * 4);
    let mut target = BTreeMap::new();
    let mut back = BTreeMap::new();
    for (i, ins) in insns.iter().enumerate() {
        if ins.enc != Enc::Sopp {
            continue;
        }
        if matches!(ins.op, 1 | 0x1e) && i + 1 < n {
            target.insert(i, n);
            continue;
        }
        if !matches!(ins.op, 2 | 4..=9) {
            continue;
        }
        let pc = ins.pc() + 4 + ins.aux.imm * 4;
        let t = if usize::try_from(pc).is_ok_and(|pc| pc >= end) {
            n
        } else {
            insns
                .iter()
                .position(|x| i64::try_from(x.offset).is_ok_and(|o| o == pc))
                .ok_or_else(|| format!("direct: branch at {:#x} into an instruction", ins.offset))?
        };
        if t <= i {
            back.insert(i, t);
        } else {
            target.insert(i, t);
        }
    }
    let mut heads: BTreeMap<usize, usize> = BTreeMap::new();
    for (&b, &l) in &back {
        let e = heads.entry(l).or_insert(b);
        *e = (*e).max(b);
    }
    // Earlier back edges to a header are `continue`s: forward jumps to the closing one.
    let continues: Vec<(usize, usize)> =
        back.iter().filter(|&(&b, &l)| heads[&l] != b).map(|(&b, &l)| (b, heads[&l])).collect();
    for (b, closing) in continues {
        back.remove(&b);
        target.insert(b, closing);
    }
    let loops: Vec<(usize, usize)> = heads.iter().map(|(&l, &b)| (l, b)).collect();
    for &(l1, b1) in &loops {
        for &(l2, b2) in &loops {
            let disjoint = b1 < l2 || b2 < l1;
            let nested = (l1 <= l2 && b2 <= b1) || (l2 <= l1 && b1 <= b2);
            if !(disjoint || nested) {
                return Err(INTERLEAVED.into());
            }
        }
    }
    let labels: BTreeSet<usize> = target.values().copied().collect();
    let mut earliest: BTreeMap<usize, usize> = BTreeMap::new();
    for (&branch, &label) in &target {
        earliest.entry(label).and_modify(|first| *first = (*first).min(branch)).or_insert(branch);
    }
    Ok(Shape { target, back, heads, labels, earliest, loops })
}

/// Loop intervals visited by every lane in the guarded walk.
pub(super) fn loop_ranges(insns: &[Insn]) -> Result<Vec<(usize, usize)>, String> {
    Ok(shape(insns)?.loops)
}

/// An exchange the walk hoists out of the guards: the group exchanges under
/// compute swizzle, and an indexed lane read (`emit_indexed_read`).
fn hoisted_exchange(compute_swizzle: bool, ins: &Insn) -> bool {
    (compute_swizzle && exchanges(ins)) || ins.mnemonic == INDEXED_READ
}

const INDEXED_READ: &str = "tb_indexed_readlane";

/// Loops that overlap without nesting, which one do/while each cannot hold:
/// the HLSL then dispatches the blocks (`passes`).
pub(super) const INTERLEAVED: &str = "direct: interleaved loops in a walked program not ported";

impl Lowering<'_, '_> {
    /// A group lane read where no walk hoists it (`emit_compute_swizzle`
    /// unhoisted): under lockstep a read of the lane, else the exchange in place.
    pub(super) fn group_read(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let skip = self.temporary();
        let (end, value) = self.exchange(i, block, &[], skip, false)?;
        let d = *self.em.insns[i].dst.first().ok_or("direct: group lane read without a destination")?;
        self.write_scalar(end, &d, value)?;
        Ok(end)
    }

    /// Lower the program from block `first` as every lane walks it; the
    /// block it ends in.
    pub(super) fn walk(&mut self, first: usize) -> Result<usize, String> {
        let em = self.em;
        let insns = &em.insns;
        let n = insns.len();
        let shape = shape(insns)?;
        let skip = self.temporary();
        let zero = self.dx.i32(0);
        self.write_scalar(first, &skip, zero)?;
        let mut cur = first;
        // The block a guard closes into, and the labels it waits for.
        let mut guard: Option<usize> = None;
        let mut waiting: Vec<usize> = Vec::new();
        let mut loops: Vec<Open> = Vec::new();
        let mut hoisted: Option<(usize, Value)> = None;
        for (i, ins) in insns.iter().enumerate() {
            self.current = i;
            if let Some(&b) = shape.heads.get(&i) {
                cur = self.close_guard(cur, &mut guard);
                waiting.clear();
                let header = self.body.add_block();
                self.branch_to(cur, header);
                cur = header;
                let flag = self.temporary();
                self.write_scalar(cur, &flag, zero)?;
                loops.push(Open { header, back: b, flag, accepted: em.accepted_swizzle_loops.contains(&b) });
            }
            let mut active: Vec<usize> = shape
                .labels
                .iter()
                .copied()
                .filter(|&t| t > i && shape.earliest.get(&t).is_some_and(|&b| b < i))
                .collect();
            // A lane that skips to the end no longer counts towards S_BARRIER.
            if ins.mnemonic == "s_barrier"
                && shape.loops.is_empty()
                && active.iter().all(|&t| t == n || (t + 1 == n && insns[t].mnemonic == "s_endpgm"))
            {
                active.clear();
            }
            if ins.mnemonic == "tb_first_exec_lane" {
                cur = self.close_guard(cur, &mut guard);
                waiting.clear();
                let (end, elected) = self.election(cur, &active, skip)?;
                cur = end;
                hoisted = Some((i, elected));
            }
            if crate::hlsl::rewrite::is_quad_exchange(ins) {
                // Read by every lane before the guards (`emit_exchange_read`).
                if !loops.is_empty() && !em.whole_wave_dispatch {
                    return Err("direct: lane move inside backward control flow".into());
                }
                cur = self.close_guard(cur, &mut guard);
                waiting.clear();
                let value = self.exchange_read(ins, cur)?;
                hoisted = Some((i, value));
            }
            if hoisted_exchange(em.compute_swizzle, ins) && !active.is_empty() {
                cur = self.close_guard(cur, &mut guard);
                waiting.clear();
                let accepted = loops.last().is_some_and(|l| l.accepted);
                let (end, value) = self.exchange(i, cur, &active, skip, accepted)?;
                cur = end;
                hoisted = Some((i, value));
            }
            if self.lds_wait_barriers.contains(&i) {
                cur = self.close_guard(cur, &mut guard);
                waiting.clear();
                cur = self.barrier(cur);
            }
            if active != waiting || (guard.is_some() && shape.heads.contains_key(&i)) {
                cur = self.close_guard(cur, &mut guard);
                if let Some(&nearest) = active.iter().min() {
                    let at = self.body.read(self.reg(&skip)?, cur);
                    let label = self.dx.i32(u32::try_from(nearest).map_err(|_| "direct: program too long")?);
                    let running = self.compare(cur, Predicate::Ult, at, label);
                    cur = self.open_guard(cur, running, &mut guard);
                }
                waiting = active;
            }
            cur = if let Some(&t) = shape.target.get(&i) {
                // A forward branch or an early end: the lane skips to the label.
                let taken = if ins.op == 2 || matches!(ins.op, 1 | 0x1e) {
                    self.dx.int(self.dx.t.i1, 1)
                } else {
                    self.branch_condition(i, cur)
                };
                let at = self.body.read(self.reg(&skip)?, cur);
                let label = self.dx.i32(u32::try_from(t).map_err(|_| "direct: program too long")?);
                let raised = self.select(cur, taken, label, zero);
                let higher = self.compare(cur, Predicate::Ugt, raised, at);
                let next = self.select(cur, higher, raised, at);
                self.write_scalar(cur, &skip, next)?;
                cur
            } else if shape.back.contains_key(&i) || (ins.enc == Enc::Sopp && ins.mnemonic == "s_endpgm") {
                // The closing branch is the loop's own (below); the last
                // instruction ends the walk.
                cur
            } else if crate::hlsl::rewrite::is_quad_exchange(ins) {
                let value = match hoisted.take() {
                    Some((at, value)) if at == i => value,
                    _ => return Err("direct: lane move without its read".into()),
                };
                self.exchange_write(ins, cur, value)?
            } else if hoisted_exchange(em.compute_swizzle, ins) || ins.mnemonic == "tb_first_exec_lane" {
                let value = match hoisted.take() {
                    Some((at, value)) if at == i => value,
                    _ => {
                        let accepted = loops.last().is_some_and(|l| l.accepted);
                        let (end, value) = self.exchange(i, cur, &[], skip, accepted)?;
                        cur = end;
                        value
                    }
                };
                let d = *ins.dst.first().ok_or("direct: exchange without a destination")?;
                if matches!(ins.mnemonic.as_str(), GROUP_READ | INDEXED_READ | "tb_first_exec_lane") {
                    self.write_scalar(cur, &d, value)?;
                } else {
                    self.write_vector(cur, &d, value)?;
                }
                cur
            } else {
                self.instruction(i, cur)?
            };
            self.after_instruction(i, cur)?;
            if guard.is_some() && shape.target.get(&i).is_some_and(|t| waiting.contains(t)) {
                // Another branch to a waited-for label: the guard is decided again.
                cur = self.close_guard(cur, &mut guard);
                waiting.clear();
            }
            if let Some(&head) = shape.back.get(&i) {
                let open = loops.pop().filter(|l| l.back == i).ok_or("direct: loop not closed where it was opened")?;
                cur = self.close_loop(i, head, open, cur, &mut guard, &mut waiting, &shape, skip)?;
            }
        }
        Ok(self.close_guard(cur, &mut guard))
    }

    /// The back edge `i` of the loop from `head`: the continue flag in the
    /// lanes running, then another round while it holds and the lane is not
    /// leaving the loop (`emit_program`'s `do`/`while`).
    #[allow(clippy::too_many_arguments)]
    fn close_loop(
        &mut self,
        i: usize,
        head: usize,
        open: Open,
        cur: usize,
        guard: &mut Option<usize>,
        waiting: &mut Vec<usize>,
        shape: &Shape,
        skip: Opnd,
    ) -> Result<usize, String> {
        let em = self.em;
        let mut cur = cur;
        let body = &em.insns[head..=i];
        let vote = open.accepted
            && body.iter().enumerate().any(|(k, x)| {
                exchanges(x)
                    || x.mnemonic == "s_barrier"
                    || x.mnemonic == "tb_first_exec_lane"
                    || x.mnemonic == "tb_indexed_readlane"
                    || self.lds_wait_barriers.contains(&(head + k))
            });
        if vote {
            cur = self.close_guard(cur, guard);
            waiting.clear();
        }
        let taken = self.branch_condition(i, cur);
        let mut flag = self.zext(cur, taken);
        if shape.labels.contains(&i) {
            // A `continue` jumped here: iterate again.
            let at = self.body.read(self.reg(&skip)?, cur);
            let here = self.dx.i32(u32::try_from(i).map_err(|_| "direct: program too long")?);
            let continued = self.compare(cur, Predicate::Eq, at, here);
            let continued = self.zext(cur, continued);
            flag = self.bin(cur, BinOp::Or, flag, continued);
        }
        self.write_scalar(cur, &open.flag, flag)?;
        cur = self.close_guard(cur, guard);
        waiting.clear();
        let here = self.dx.i32(u32::try_from(i).map_err(|_| "direct: program too long")?);
        if shape.labels.range(head + 1..=i).next().is_some() {
            // Targets inside the body are forgotten; one past the latch stays.
            let at = self.body.read(self.reg(&skip)?, cur);
            let past = self.compare(cur, Predicate::Ugt, at, here);
            let zero = self.dx.i32(0);
            let kept = self.select(cur, past, at, zero);
            self.write_scalar(cur, &skip, kept)?;
        }
        let flag = self.body.read(self.reg(&open.flag)?, cur);
        let zero = self.dx.i32(0);
        let mut again = self.compare(cur, Predicate::Ne, flag, zero);
        if shape.labels.range(i + 1..).next().is_some() {
            let at = self.body.read(self.reg(&skip)?, cur);
            let staying = self.compare(cur, Predicate::Ule, at, here);
            again = self.both(cur, again, staying);
        }
        if vote {
            again = self.wave_any_true(cur, again);
        }
        // The hang budget: uniform for a loop that meets the group, else the lane's own.
        if !em.wave_bounded_latches.contains(&i) {
            let syncs = vote || body.iter().any(|x| x.enc == Enc::Sopp && x.op == 0x0a || exchanges(x));
            let reg = if syncs { Reg::SyncGuard } else { Reg::Guard };
            let count = self.body.read(reg, cur);
            let one = self.dx.i32(1);
            let next = self.bin(cur, BinOp::Add, count, one);
            let counted = self.select(cur, again, next, count);
            self.body.write(reg, cur, counted);
            let cap = self.dx.i32(crate::loop_guard::cap(crate::Stage::Compute));
            let within = self.compare(cur, Predicate::Ult, next, cap);
            again = self.both(cur, again, within);
        }
        let after = self.body.add_block();
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        self.body.push(cur, Instruction::CondBranch(again, to(open.header), to(after)), None);
        self.body.add_edge(cur, open.header);
        self.body.add_edge(cur, after);
        self.body.seal(open.header);
        self.body.seal(after);
        Ok(after)
    }

    /// Run the following instructions only where `running` holds.
    fn open_guard(&mut self, cur: usize, running: Value, guard: &mut Option<usize>) -> usize {
        let (inside, after) = (self.body.add_block(), self.body.add_block());
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        self.body.push(cur, Instruction::CondBranch(running, to(inside), to(after)), None);
        self.body.add_edge(cur, inside);
        self.body.add_edge(cur, after);
        self.body.seal(inside);
        *guard = Some(after);
        inside
    }

    /// Close the open guard, if any; the block after it.
    fn close_guard(&mut self, cur: usize, guard: &mut Option<usize>) -> usize {
        let Some(after) = guard.take() else { return cur };
        self.branch_to(cur, after);
        self.body.seal(after);
        after
    }

    fn branch_to(&mut self, from: usize, to: usize) {
        self.body.push(from, Instruction::Branch(u32::try_from(to).expect("few blocks")), None);
        self.body.add_edge(from, to);
    }

    /// The thread's number in its group, as the HLSL numbers `tb_lane`: row by
    /// row, or two by two in a group that takes derivatives and has rows.
    pub(super) fn group_lane(&mut self, block: usize) -> Value {
        let i32 = self.dx.t.i32;
        let [tx, ty, tz] = crate::hlsl::compute_group(self.em.ex);
        let blocks = self.derivatives && (ty > 1 || tz > 1) && tx % 2 == 0 && ty % 2 == 0;
        if !blocks {
            let f = self.dx.op("dx.op.flattenedThreadIdInGroup.i32", i32, &[], &[Attr::NoUnwind, Attr::ReadNone]);
            let call = self.dx.call(f, 96, &[]);
            return self.body.push(block, call, Some(i32));
        }
        let f = self.dx.op("dx.op.threadIdInGroup.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let [x, y, z] = [0u32, 1, 2].map(|k| {
            let c = self.dx.i32(k);
            let call = self.dx.call(f, 95, &[c]);
            self.body.push(block, call, Some(i32))
        });
        // ((z * (ty / 2) + y / 2) * (tx / 2) + x / 2) * 4 + (y & 1) * 2 + (x & 1)
        let (one, two, four) = (self.dx.i32(1), self.dx.i32(2), self.dx.i32(4));
        let (half_y, half_x) = (self.dx.i32(ty / 2), self.dx.i32(tx / 2));
        let zy = self.bin(block, BinOp::Mul, z, half_y);
        let y2 = self.udiv(block, y, two);
        let row = self.bin(block, BinOp::Add, zy, y2);
        let row = self.bin(block, BinOp::Mul, row, half_x);
        let x2 = self.udiv(block, x, two);
        let quad = self.bin(block, BinOp::Add, row, x2);
        let quad = self.bin(block, BinOp::Mul, quad, four);
        let yo = self.bin(block, BinOp::And, y, one);
        let yo = self.bin(block, BinOp::Mul, yo, two);
        let xo = self.bin(block, BinOp::And, x, one);
        let within = self.bin(block, BinOp::Add, yo, xo);
        self.bin(block, BinOp::Add, quad, within)
    }

    /// The address of word `index` of `tb_swizzle`, the group's exchange array.
    fn swizzle_word(&mut self, block: usize, index: Value) -> Value {
        let words = u64::from(self.group_threads());
        let i32 = self.dx.t.i32;
        let array = self.dx.m.ty(Type::Array(words, i32));
        let global = match self.swizzle {
            Some(g) => g,
            None => {
                let g = Value::Global(self.dx.m.global_var("tb_swizzle", array, 3));
                self.swizzle = Some(g);
                g
            }
        };
        let pointer = self.dx.m.ty(Type::Pointer(i32, 3));
        let zero = self.dx.i32(0);
        self.body.push(block, Instruction::GetElementPtr(false, array, vec![global, zero, index]), Some(pointer))
    }

    fn group_threads(&self) -> u32 {
        crate::hlsl::compute_group(self.em.ex).into_iter().fold(1u32, u32::saturating_mul)
    }

    /// Whether the lane skips none of `labels` (`not_skipping`).
    fn not_skipping(&mut self, block: usize, labels: &[usize], skip: Opnd) -> Result<Value, String> {
        let mut all = self.dx.int(self.dx.t.i1, 1);
        for &t in labels {
            let at = self.body.read(self.reg(&skip)?, block);
            let label = self.dx.i32(u32::try_from(t).map_err(|_| "direct: program too long")?);
            let before = self.compare(block, Predicate::Ult, at, label);
            all = self.both(block, all, before);
        }
        Ok(all)
    }

    /// `tb_first_exec_lane` (`emit_program`'s election): the lowest lane of the
    /// guest wave in EXEC and not skipping, by an atomic minimum in the
    /// wave's first exchange word between group meetings.
    fn election(&mut self, block: usize, active: &[usize], skip: Opnd) -> Result<(usize, Value), String> {
        let lane = self.group_lane(block);
        let (k63, none) = (self.dx.i32(63), self.dx.i32(u32::MAX));
        let start = self.dx.i32(!63);
        let base = self.bin(block, BinOp::And, lane, start);
        let within = self.bin(block, BinOp::And, lane, k63);
        let zero = self.dx.i32(0);
        let first = self.compare(block, Predicate::Eq, within, zero);
        let block = self.when(block, first, |l, b| {
            let at = l.swizzle_word(b, base);
            let void = l.dx.t.void;
            l.body.push(b, Instruction::Store(at, none, 3), Some(void));
            Ok(b)
        })?;
        let block = self.barrier(block);
        let running = self.active(block);
        let keep = self.not_skipping(block, active, skip)?;
        let candidate = self.both(block, running, keep);
        let block = self.when(block, candidate, |l, b| {
            let at = l.swizzle_word(b, base);
            let i32 = l.dx.t.i32;
            l.body.push(b, Instruction::AtomicRmw(10, at, within), Some(i32));
            Ok(b)
        })?;
        let block = self.barrier(block);
        let at = self.swizzle_word(block, base);
        let i32 = self.dx.t.i32;
        let elected = self.body.push(block, Instruction::Load(i32, at, 3), Some(i32));
        let held = self.temporary();
        self.write_scalar(block, &held, elected)?;
        let block = self.barrier(block);
        let elected = self.body.read(self.reg(&held)?, block);
        Ok((block, elected))
    }

    /// A group exchange (`emit_compute_swizzle`): every lane publishes, the
    /// group meets, each reads its partner's word, and the group meets again.
    /// `active` are the labels a lane may be skipping to here.
    fn exchange(
        &mut self,
        i: usize,
        block: usize,
        active: &[usize],
        skip: Opnd,
        accepted: bool,
    ) -> Result<(usize, Value), String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        let count = self.group_threads();
        let zero = self.dx.i32(0);
        let mut block = block;
        if m == GROUP_READ {
            let mask = if ins.aux.imm == 31 { 31u32 } else { 63u32 };
            if em.lockstep.is_some() && em.required_wave_size == Some(mask + 1) {
                // The whole wave is here (`lockstep`): the lane is read directly.
                let value = self.read(block, &ins.src[0])?;
                let lane = self.read(block, &ins.src[1])?;
                let k = self.dx.i32(mask);
                let lane = self.bin(block, BinOp::And, lane, k);
                return Ok((block, self.read_lane(block, value, lane)));
            }
            if count == 0 || count > 1024 || !count.is_multiple_of(mask + 1) {
                return Err(format!("direct: group lane read needs complete blocks of {} lanes", mask + 1));
            }
        }
        let lane = self.group_lane(block);
        let mut value = self.read(block, &ins.src[0])?;
        let publish_guard = match m {
            GROUP_GATHER => !active.is_empty(),
            GROUP_READ => accepted && !active.is_empty(),
            INDEXED_READ => false,
            _ => true,
        };
        if publish_guard {
            let mut keep = self.not_skipping(block, active, skip)?;
            if m == "ds_swizzle_b32" {
                let running = self.active(block);
                keep = self.both(block, running, keep);
            }
            value = self.select(block, keep, value, zero);
        }
        let at = self.swizzle_word(block, lane);
        let void = self.dx.t.void;
        self.body.push(block, Instruction::Store(at, value, 3), Some(void));
        block = self.barrier(block);
        let i32 = self.dx.t.i32;
        let (index, bounded) = match m {
            "ds_swizzle_b32" => {
                let mode = crate::rdna2::low_word(ins.aux.imm);
                let quad = mode & 0x8000 != 0;
                if ins.raw[0] & 0x3_0000 != 0 || (quad && mode & 0xff00 != 0x8000) {
                    return Err("direct: compute DS swizzle encoding not ported".into());
                }
                let index = if quad {
                    let (three, two) = (self.dx.i32(3), self.dx.i32(2));
                    let start = self.dx.i32(!3);
                    let base = self.bin(block, BinOp::And, lane, start);
                    let within = self.bin(block, BinOp::And, lane, three);
                    let at = self.bin(block, BinOp::Mul, within, two);
                    let pattern = self.dx.i32(mode & 255);
                    let pick = self.bin(block, BinOp::LShr, pattern, at);
                    let pick = self.bin(block, BinOp::And, pick, three);
                    self.bin(block, BinOp::Or, base, pick)
                } else {
                    let start = self.dx.i32(!31);
                    let base = self.bin(block, BinOp::And, lane, start);
                    let (and, or, xor) =
                        (self.dx.i32(mode & 31), self.dx.i32((mode >> 5) & 31), self.dx.i32((mode >> 10) & 31));
                    let kept = self.bin(block, BinOp::And, lane, and);
                    let set = self.bin(block, BinOp::Or, kept, or);
                    let moved = self.bin(block, BinOp::Xor, set, xor);
                    self.bin(block, BinOp::Or, base, moved)
                };
                (index, false)
            }
            _ => {
                let mask = if matches!(m, GROUP_READ | INDEXED_READ) && ins.aux.imm == 31 { 31u32 } else { 63 };
                let named = self.read(block, &ins.src[1])?;
                let k = self.dx.i32(mask);
                let within = self.bin(block, BinOp::And, named, k);
                let start = self.dx.i32(!mask);
                let base = self.bin(block, BinOp::And, lane, start);
                (self.bin(block, BinOp::Or, base, within), true)
            }
        };
        let mut word = if bounded {
            // `tb_swizzle_read`: 0 past the array.
            let words = self.dx.i32(count);
            let inside = self.compare(block, Predicate::Ult, index, words);
            let safe = self.select(block, inside, index, zero);
            let at = self.swizzle_word(block, safe);
            let loaded = self.body.push(block, Instruction::Load(i32, at, 3), Some(i32));
            self.select(block, inside, loaded, zero)
        } else {
            let at = self.swizzle_word(block, index);
            self.body.push(block, Instruction::Load(i32, at, 3), Some(i32))
        };
        if matches!(m, GROUP_READ | INDEXED_READ) && !active.is_empty() {
            let keep = self.not_skipping(block, active, skip)?;
            word = self.select(block, keep, word, zero);
        }
        // The read is kept past the second meeting in a register.
        let held = self.temporary();
        self.write_scalar(block, &held, word)?;
        block = self.barrier(block);
        let word = self.body.read(self.reg(&held)?, block);
        Ok((block, word))
    }
}
