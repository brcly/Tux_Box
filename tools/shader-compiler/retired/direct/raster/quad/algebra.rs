//! Boolean facts about per-lane mask values. Containment is proved from SSA
//! definitions, so equivalent masks need not have the same register or value ID.
use super::*;

impl QuadExec {
    pub(super) fn write_saved_mask(&self, l: &mut Lowering, block: usize, base: u8, words: u8, mask: Mask) {
        l.body.write(Reg::S(base), block, mask.bit);
        if words == 2 {
            l.body.write(Reg::S(base + 1), block, l.dx.i32(0));
        }
    }

    /// A scalar mask update can escape a per-quad guard when executing it
    /// with an empty local EXEC would have kept that lane's previous bit.
    pub(in super::super) fn guard_identity_writes(&self, l: &mut Lowering, prior: &Self) -> BTreeSet<Reg> {
        let (no, one) = (l.dx.int(l.dx.t.i1, 0), l.dx.i32(1));
        let mut preserved = BTreeSet::new();
        for (&base, &(words, mask)) in &self.saved {
            if let Some(&(width, before)) = prior.saved.get(&base)
                && width == words
                && l.body.mask_unchanged_when_clear(prior.exec.bit, before.bit, mask.bit, no, one)
            {
                preserved.extend((base..base + words).map(Reg::S));
            }
        }
        if let Some((before, after)) = prior.vcc.zip(self.vcc)
            && l.body.mask_unchanged_when_clear(prior.exec.bit, before.bit, after.bit, no, one)
        {
            preserved.extend([Reg::VccLo, Reg::VccHi]);
        }
        preserved
    }

    pub(super) fn difference(&self, l: &mut Lowering, block: usize, a: Mask, b: Mask) -> Mask {
        let zero = l.dx.i32(0);
        if b.bit == zero {
            return a;
        }
        if b.contains(a) || l.body.mask_contains(b.bit, a.bit, zero, l.dx.i32(1)) {
            return Mask { lanes: Lanes::Selected, bit: zero, uniform: Some(zero) };
        }
        let one = l.dx.i32(1);
        let inverted = l.bin(block, BinOp::Xor, b.bit, one);
        let bit = l.bin(block, BinOp::And, a.bit, inverted);
        // A complement is uniform only when helpers agree as well. An
        // all-covered mask can still omit helpers that the minuend selects.
        let uniform = if b.uniform == Some(b.bit) {
            a.uniform.map(|v| l.bin(block, BinOp::And, v, inverted))
        } else if a.lanes == Lanes::Coverage && !self.killed || a.lanes == Lanes::Survivors {
            a.uniform.zip(b.uniform).map(|(x, y)| {
                let excluded = l.bin(block, BinOp::Xor, y, one);
                l.bin(block, BinOp::And, x, excluded)
            })
        } else {
            None
        };
        Mask { lanes: Lanes::Selected, bit, uniform }
    }
}
