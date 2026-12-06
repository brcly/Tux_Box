//! A VCCNZ edge may skip register-only work even when VCC varies by lane.
//! On fallthrough every VCC bit is zero. Keep values proven equal on both
//! paths and require a fresh definition before using any other destination.
use super::*;

impl QuadExec {
    /// A quad sum of four identical floats has the same strict sign as its
    /// source when both paths flush binary32 inputs before comparison.
    /// Only the sign is shared across the join. The intermediate sums are not.
    fn quad_sign_arm(&self, l: &mut Lowering, block: usize, target: usize) -> Option<BTreeSet<Reg>> {
        if !matches!(self.exec.lanes, Lanes::All | Lanes::SurvivorQuads) {
            return None;
        }
        let code = &l.em.insns;
        let [x, add_x, y, add_y, total, jump] = code.get(l.current + 1..target)? else { return None };
        let single = code.get(target)?;
        let (source, first, second) = (*x.src.first()?, *x.dst.first()?, *y.dst.first()?);
        let (Opnd::Vgpr(n), Opnd::Vgpr(a), Opnd::Vgpr(b)) = (source, first, second) else { return None };
        let add = |op: &Insn, left, right| {
            op.mnemonic == "v_add_f32"
                && op.enc == Enc::Vop2
                && op.raw.len() == 1
                && op.dst == [first]
                && (op.src == [left, right] || op.src == [right, left])
        };
        let sign = |op: &Insn, src| {
            op.mnemonic == "v_cmp_lt_f32"
                && op.enc == Enc::Vopc
                && op.raw.len() == 1
                && op.dst == [Opnd::VccLo]
                && op.src == [Opnd::ConstInt(0), src]
        };
        if a == b
            || a == n
            || b == n
            || !crate::hlsl::pixel_quad::straight_axis_move(x)
            || !crate::hlsl::pixel_quad::straight_axis_move(y)
            || x.aux.imm == y.aux.imm
            || y.src != [first]
            || !add(add_x, source, first)
            || !add(add_y, first, second)
            || !sign(total, first)
            || !sign(single, source)
            || jump.mnemonic != "s_branch"
            || branch::target(code, jump).ok()? != target + 1
            || self.scalar_value(l, block, n).is_none()
        {
            return None;
        }
        // Input flushing is enabled at entry. A write to an unrelated MODE
        // field (for instance f64 rounding) preserves this proof.
        let changes_input_mode = code.iter().any(|ins| {
            if ins.mnemonic == "s_denorm_mode" {
                return true;
            }
            let word = ins.raw[0];
            matches!(ins.mnemonic.as_str(), "s_setreg_b32" | "s_setreg_imm32_b32")
                && word & 63 == 1
                && (crate::hlsl::modeled_hwreg_mask(word) << ((word >> 6) & 31)) & 0x10 != 0
        });
        (!changes_input_mode).then(|| BTreeSet::from([Reg::V(a), Reg::V(b)]))
    }

    pub(in super::super) fn equivalent_vcc_arm(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        next_branch: Option<usize>,
    ) -> Option<usize> {
        let branch = &l.em.insns[l.current];
        if branch.mnemonic != "s_cbranch_vccnz"
            || branch.aux.imm <= 0
            || self.vcc.is_none()
            || self.uniform_vcc(l, block, defined).is_some()
        {
            return None;
        }
        let end = branch::target(&l.em.insns, branch).ok()?;
        if next_branch.is_some_and(|target| target < end) {
            return None;
        }
        if let Some(scratch) = self.quad_sign_arm(l, block, end) {
            self.forget_guard_writes(&scratch);
            self.broadcasts.retain(|n, _| !scratch.contains(&Reg::V(*n)));
            defined.retain(|r, _| !scratch.contains(r));
            return Some(end);
        }
        let zero = l.dx.i32(0);
        let whole =
            matches!(self.exec.lanes, Lanes::All | Lanes::SelectedQuads | Lanes::SurvivorQuads | Lanes::PriorQuads);
        let mut zeros = BTreeMap::new();
        let mut vcc_zero = true;
        for index in l.current + 1..end {
            let ins = &l.em.insns[index];
            if ins.aux.sdwa.is_some() || l.em.epilog_pack.contains_key(&index) {
                return None;
            }
            let mut is_zero = |src: &Opnd| {
                if let Opnd::Vgpr(n) = src {
                    zeros.get(n).copied().unwrap_or_else(|| {
                        defined.contains_key(&Reg::V(*n)) && self.scalar_value(l, block, *n) == Some(zero)
                    })
                } else {
                    matches!(src, Opnd::ConstInt(0) | Opnd::Literal(0))
                        || matches!(src, Opnd::ConstF32(value) if value.to_bits() == 0)
                }
            };
            match (ins.mnemonic.as_str(), ins.enc, ins.dst.as_slice(), ins.src.as_slice()) {
                ("s_waitcnt" | "s_nop" | "v_nop", _, _, _) => {}
                ("v_mov_b32", Enc::Vop1, [Opnd::Vgpr(dst)], [src])
                    if ins.op == 1 || whole && crate::hlsl::pixel_quad::straight_axis_move(ins) =>
                {
                    let value = is_zero(src);
                    zeros.insert(*dst, value);
                }
                ("v_add_f32", Enc::Vop2, [Opnd::Vgpr(dst)], [a, b]) => {
                    let value = is_zero(a) && is_zero(b);
                    zeros.insert(*dst, value);
                }
                // A nonempty EXEC elects one of the lanes whose value was
                // just proven zero. The taken edge must retain that same word.
                ("v_readfirstlane_b32", Enc::Vop1, [Opnd::Sgpr(dst)], [src @ Opnd::Vgpr(_)])
                    if self.nonempty()
                        && defined.get(&Reg::S(*dst)) == Some(&Defined::Word)
                        && !self.saved.iter().any(|(&base, &(width, _))| (base..base + width).contains(dst))
                        && is_zero(src) =>
                {
                    let prior = l.body.read(Reg::S(*dst), block);
                    if !l.body.same_value(prior, zero) {
                        return None;
                    }
                }
                ("v_cmp_lt_f32", Enc::Vopc, [Opnd::VccLo], [a, b]) => {
                    vcc_zero = is_zero(a) && is_zero(b);
                }
                ("v_cndmask_b32", Enc::Vop3, [Opnd::Vgpr(dst)], [a, b, Opnd::VccLo])
                    if ins.raw[0] & !255 == 0xd5010000 && ins.raw[1] >> 27 == 0 =>
                {
                    let value = is_zero(a) && (vcc_zero || is_zero(b));
                    zeros.insert(*dst, value);
                }
                _ => return None,
            }
        }

        // A zero under this EXEC stays zero on either edge, and both edges
        // preserve the old bits elsewhere. Other temporary values may differ.
        let mut unknown = BTreeSet::new();
        for (n, known_zero) in zeros {
            if !known_zero || self.scalar_value(l, block, n) != Some(zero) {
                unknown.insert(Reg::V(n));
                self.broadcasts.remove(&n);
            }
        }
        if !vcc_zero {
            unknown.extend([Reg::VccLo, Reg::VccHi]);
        }
        self.forget_guard_writes(&unknown);
        defined.retain(|r, _| !unknown.contains(r));
        Some(end)
    }
}
