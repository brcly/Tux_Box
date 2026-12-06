//! Descriptors chosen at run time (`Emitter::bsel`, `Emitter::msel`): a
//! scalar register pair holds one of several table descriptors, recorded as
//! the table slot it was loaded from (`tb_dsel<n>`), and an instruction that
//! may name any of them runs once per candidate, guarded by that slot
//! (`emit_insn_body`).
use super::Lowering;
use super::ir::Reg;
use crate::hlsl::Res;
use crate::rdna2::Enc;
use tuxbox_dxil::module::{BinOp, Predicate};

impl Lowering<'_, '_> {
    /// Instruction `i`'s resources: the candidate being lowered, else the
    /// analysis' resolution.
    pub(super) fn res_of(&self, i: usize) -> Option<Vec<Res>> {
        match &self.res_override {
            Some((at, res)) if *at == i => Some(res.clone()),
            _ => self.em.res.get(&i).cloned(),
        }
    }

    /// The selector updates before instruction `i`, and its guarded copies
    /// when it names a selected descriptor; the block execution continues in,
    /// or `None` when the instruction is lowered as usual.
    pub(super) fn select_descriptor(&mut self, i: usize, block: usize) -> Result<Option<usize>, String> {
        let em = self.em;
        if let Some((reg, candidates)) = em.bsel.get(&i) {
            let copies: Vec<(Vec<(u16, u32)>, Vec<Res>)> =
                candidates.iter().map(|&(id, res)| (vec![(*reg, id)], vec![res])).collect();
            return self.guarded_copies(i, block, copies).map(Some);
        }
        if !em.msel.is_empty() || !em.bsel.is_empty() {
            if let Some(&(d, table, reg, imm)) = em.dsel_runtime.get(&i) {
                let offset = self.body.read(Reg::S(reg), block);
                let k = self.dx.i32(imm);
                let slot = self.bin(block, BinOp::Add, offset, k);
                let table = self.dx.i32(u32::from(table) << 24);
                let id = self.bin(block, BinOp::Or, table, slot);
                self.body.write(Reg::Dsel(d), block, id);
            }
            if let Some(&(d, id)) = em.dsel_loads.get(&i) {
                let id = self.dx.i32(id);
                self.body.write(Reg::Dsel(d), block, id);
            }
            if let Some(&(d, s)) = em.dsel_moves.get(&i) {
                let id = self.body.read(Reg::Dsel(s), block);
                self.body.write(Reg::Dsel(d), block, id);
            }
        }
        if em.insns[i].enc == Enc::Mimg
            && let Some(sel) = em.msel.get(&i)
        {
            // One copy per (texture, sampler) pair; a list of one needs no test.
            let samplers: Vec<Option<(u32, Res)>> =
                if sel.samp.is_empty() { vec![None] } else { sel.samp.iter().copied().map(Some).collect() };
            let mut copies = Vec::new();
            for &(tid, texture) in &sel.tex {
                for s in &samplers {
                    let mut tests = Vec::new();
                    if sel.tex.len() > 1 {
                        tests.push((sel.tex_reg, tid));
                    }
                    let mut res = vec![texture];
                    if let Some((sid, sampler)) = *s {
                        if sel.samp.len() > 1 {
                            tests.push((sel.samp_reg, sid));
                        }
                        res.push(sampler);
                    }
                    copies.push((tests, res));
                }
            }
            return self.guarded_copies(i, block, copies).map(Some);
        }
        Ok(None)
    }

    /// Instruction `i` once per candidate, each where its selector tests hold.
    fn guarded_copies(
        &mut self,
        i: usize,
        block: usize,
        copies: Vec<(Vec<(u16, u32)>, Vec<Res>)>,
    ) -> Result<usize, String> {
        let mut block = block;
        for (tests, res) in copies {
            let mut holds = self.dx.int(self.dx.t.i1, 1);
            for (reg, id) in tests {
                let held = self.body.read(Reg::Dsel(reg), block);
                let id = self.dx.i32(id);
                let same = self.compare(block, Predicate::Eq, held, id);
                holds = self.both(block, holds, same);
            }
            self.res_override = Some((i, res));
            let result = self.when(block, holds, |l, b| l.instruction(i, b));
            self.res_override = None;
            block = result?;
        }
        Ok(block)
    }
}
