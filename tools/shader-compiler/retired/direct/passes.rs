//! The HLSL's block dispatcher (`Emitter::emit_body_dispatch`) for a program
//! with wave operations or barriers: each pass tests every program block in
//! program order, so a lane that jumps forward joins the later block in the
//! same pass and only a jump back waits for the next. A barrier starts a
//! block, which a lane enters once its wave has caught up. The plain
//! dispatcher (`Lowering::build_dispatch`) returns to one test after every
//! block, which is the same for each lane alone but not for the lanes a wave
//! operation sees together.
use super::Lowering;
use super::ir::Reg;
use crate::rdna2::{Enc, Opnd};
use std::collections::BTreeSet;
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate};

/// The pass structure: a test for each program block.
pub(super) struct Passes {
    /// The test of each program block, by block number; the exit's ends the pass.
    tests: Vec<usize>,
    /// The program blocks that start at `s_barrier`.
    barriers: BTreeSet<usize>,
    /// The pass count, and the barrier block a lane may enter in this pass.
    guard: Opnd,
    selected: Opnd,
}

impl Passes {
    /// The test a jump out of program block `block` continues the pass at.
    pub(super) fn next(&self, block: usize) -> usize {
        self.tests[block + 1]
    }
}

/// Whether instruction `i` starts a block of its own in the pass dispatcher.
pub(super) fn barrier(em: &crate::hlsl::Emitter, i: usize) -> bool {
    em.insns.get(i).is_some_and(|x| x.enc == Enc::Sopp && x.op == 0x0a)
}

impl Lowering<'_, '_> {
    /// Make the tests and registers of the pass dispatcher (`emit_body_dispatch`
    /// refuses the programs it cannot keep in order).
    pub(super) fn start_passes(&mut self) -> Result<(), String> {
        if !self.em.reduction_execz_guards.is_empty() {
            return Err(crate::hlsl::lockstep::DISPATCHED_VOTE.into());
        }
        if !self.em.wave_bounded_latches.is_empty() {
            return Err("direct: bounded wave reduction in a block-dispatched program".into());
        }
        let tests = (0..=self.exit).map(|_| self.body.add_block()).collect();
        let barriers = (0..self.em.insns.len()).filter(|&i| barrier(self.em, i)).map(|i| self.block_of[i]).collect();
        let (guard, selected) = (self.temporary(), self.temporary());
        let zero = self.dx.i32(0);
        self.write_scalar(0, &guard, zero)?;
        self.write_scalar(0, &selected, zero)?;
        self.passes = Some(Passes { tests, barriers, guard, selected });
        Ok(())
    }

    /// The loop of passes: another while the program has not ended and its
    /// budget lasts (`loop_guard::dispatch_cap`), the barrier choice, and the
    /// tests in program order.
    pub(super) fn build_passes(&mut self, header: usize) -> Result<(), String> {
        let Some(passes) = self.passes.take() else { return Ok(()) };
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        let (exit, first) = (self.exit, self.block_of[0]);
        let latch = passes.tests[exit];
        self.body.push(latch, Instruction::Branch(to(header)), None);
        self.body.add_edge(latch, header);
        self.body.seal(header);
        let pc = self.body.read(Reg::Pc, header);
        let end = self.dx.i32(to(exit));
        let running = self.compare(header, Predicate::Ne, pc, end);
        let count = self.read(header, &passes.guard)?;
        let limit = if self.em.paired {
            crate::hlsl::paired_wave64::PAIRED_ITERATION_LIMIT
        } else {
            crate::loop_guard::dispatch_cap(crate::Stage::Compute)
        };
        let cap = self.dx.i32(limit);
        let within = self.compare(header, Predicate::Ult, count, cap);
        let one = self.dx.i32(1);
        let more = self.bin(header, BinOp::Add, count, one);
        self.write_scalar(header, &passes.guard, more)?;
        let go = self.both(header, running, within);
        let prepare = self.body.add_block();
        self.body.push(header, Instruction::CondBranch(go, to(prepare), to(exit)), None);
        self.body.add_edge(header, prepare);
        self.body.add_edge(header, exit);
        self.body.seal(prepare);
        if !passes.barriers.is_empty() {
            // tb_wait, tb_busy, tb_low and tb_sel: the earliest barrier goes first.
            let i1 = self.dx.t.i1;
            let mut wait = self.dx.int(i1, 0);
            for &b in &passes.barriers {
                let at = self.dx.i32(to(b));
                let here = self.compare(prepare, Predicate::Eq, pc, at);
                wait = self.either(prepare, wait, here);
            }
            let yes = self.dx.int(i1, 1);
            let moving = self.logic_xor(prepare, wait, yes);
            let busy = self.wave_any_true(prepare, moving);
            let low = self.wave_min(prepare, pc);
            let behind = self.compare(prepare, Predicate::Ne, pc, low);
            let hold = self.either(prepare, busy, behind);
            let wait = self.both(prepare, wait, hold);
            let none = self.dx.i32(0xffff_fffe);
            let chosen = self.select(prepare, wait, none, pc);
            self.write_scalar(prepare, &passes.selected, chosen)?;
        }
        self.body.push(prepare, Instruction::Branch(to(passes.tests[first])), None);
        self.body.add_edge(prepare, passes.tests[first]);
        for b in first..exit {
            let test = passes.tests[b];
            self.body.seal(test);
            let pc = self.body.read(Reg::Pc, test);
            let at = self.dx.i32(to(b));
            let mut hit = self.compare(test, Predicate::Eq, pc, at);
            if passes.barriers.contains(&b) {
                let chosen = self.read(test, &passes.selected)?;
                let entered = self.compare(test, Predicate::Eq, chosen, at);
                hit = self.both(test, hit, entered);
            }
            let next = passes.tests[b + 1];
            self.body.push(test, Instruction::CondBranch(hit, to(b), to(next)), None);
            self.body.add_edge(test, b);
            self.body.add_edge(test, next);
        }
        self.body.seal(latch);
        Ok(())
    }

    /// `WaveActiveMin` of a uint.
    fn wave_min(&mut self, block: usize, value: tuxbox_dxil::module::Value) -> tuxbox_dxil::module::Value {
        let (i8, i32) = (self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op("dx.op.waveActiveOp.i32", i32, &[i32, i8, i8], &[Attr::NoUnwind]);
        let (min, unsigned) = (self.dx.int(i8, 2), self.dx.int(i8, 1));
        let call = self.dx.call(f, 119, &[value, min, unsigned]);
        self.dx.uses_wave_ops();
        self.body.push(block, call, Some(i32))
    }
}
