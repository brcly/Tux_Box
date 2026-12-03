//! What an image instruction's operands are known to hold: a zero mip, a literal zero or a
//! constant VGPR, proved from the instructions before it.
use super::*;

impl Emitter<'_> {
    /// `image_store_mip`'s relative mip is statically zero on every path that
    /// reaches `idx` in the same basic block, with `EXEC` unchanged.
    pub(in crate::hlsl) fn zero_mip_before(
        &self,
        idx: usize,
        ncoord: usize,
        a16: bool,
        addr_reg: impl Fn(usize) -> Opnd,
    ) -> bool {
        use crate::rdna2::clobbers_scalar;
        let idx_off = self.insns[idx].pc();
        let mut block_start_off = 0i64;
        for ins in &self.insns {
            if ins.enc == Enc::Sopp && (Self::branch_cond(ins.op).is_some() || ins.op == 2) {
                let target = ins.pc() + 4 + 4 * ins.aux.imm;
                if target <= idx_off && target > block_start_off {
                    block_start_off = target;
                }
            }
        }
        let writes_vgpr = |ins: &Insn, reg: u8| -> bool {
            if ins.mnemonic == "v_nop" || ins.mnemonic.contains("store") || ins.enc == Enc::Exp {
                return false;
            }
            let width = match ins.enc {
                Enc::Mimg => image_data_registers(ins),
                Enc::Mtbuf => (ins.op & 3) as u8 + 1,
                Enc::Mubuf => Self::mubuf_dwords(&ins.mnemonic).map_or(1, |n| u8::try_from(n).expect("1 to 4 dwords")),
                _ if float64::pair_result(&ins.mnemonic) => 2,
                Enc::Sop2
                | Enc::Sopk
                | Enc::Sop1
                | Enc::Sopc
                | Enc::Sopp
                | Enc::Smem
                | Enc::Vop2
                | Enc::Vop1
                | Enc::Vopc
                | Enc::Vop3
                | Enc::Vinterp
                | Enc::Ds
                | Enc::Flat
                | Enc::Exp
                | Enc::Unknown => 1,
            };
            ins.dst
                .iter()
                .any(|o| matches!(*o, Opnd::Vgpr(d) if (d..=d.saturating_add(width.saturating_sub(1))).contains(&reg)))
        };
        let barrier = |ins: &Insn| -> bool {
            (ins.enc == Enc::Sopp && (Self::branch_cond(ins.op).is_some() || matches!(ins.op, 1 | 2)))
                || ins.mnemonic.contains("exec")
                || ins.mnemonic.starts_with("v_cmpx")
                || ins.dst.iter().any(|d| matches!(d, Opnd::ExecLo | Opnd::ExecHi))
        };
        let imm_const = |o: &Opnd| -> Option<u32> {
            match *o {
                Opnd::ConstInt(c) => Some(crate::rdna2::low_word(c)),
                Opnd::Literal(v) => Some(v),
                Opnd::ConstF32(f) => Some(f.to_bits()),
                Opnd::Sgpr(_)
                | Opnd::Vgpr(_)
                | Opnd::VccLo
                | Opnd::VccHi
                | Opnd::ExecLo
                | Opnd::ExecHi
                | Opnd::M0
                | Opnd::Scc
                | Opnd::Null
                | Opnd::Raw(_)
                | Opnd::Temp(_) => None,
            }
        };
        if a16 {
            let Opnd::Vgpr(mut target) = addr_reg(ncoord / 2) else { return false };
            let hi = (ncoord & 1) != 0;
            for j in (0..idx).rev() {
                let ins = &self.insns[j];
                if (ins.pc()) < block_start_off || barrier(ins) {
                    return false;
                }
                if !writes_vgpr(ins, target) {
                    continue;
                }
                if ins.dst.first() != Some(&Opnd::Vgpr(target)) || ins.aux.sdwa.is_some() {
                    return false;
                }
                return match ins.mnemonic.as_str() {
                    "v_mov_b32" => match ins.src.first() {
                        Some(Opnd::Vgpr(src)) => {
                            target = *src;
                            for k in (0..j).rev() {
                                let prev = &self.insns[k];
                                if (prev.pc()) < block_start_off || barrier(prev) {
                                    return false;
                                }
                                if !writes_vgpr(prev, target) {
                                    continue;
                                }
                                return prev.dst.first() == Some(&Opnd::Vgpr(target))
                                    && prev.aux.sdwa.is_none()
                                    && prev.mnemonic == "v_mov_b32"
                                    && prev
                                        .src
                                        .first()
                                        .and_then(imm_const)
                                        .is_some_and(|c| if hi { c >> 16 == 0 } else { c & 0xffff == 0 });
                            }
                            false
                        }
                        Some(o) => imm_const(o).is_some_and(|c| if hi { c >> 16 == 0 } else { c & 0xffff == 0 }),
                        None => false,
                    },
                    "v_and_b32_e32" | "v_and_b32_e64" => ins
                        .src
                        .iter()
                        .filter_map(imm_const)
                        .any(|mask| if hi { mask >> 16 == 0 } else { mask & 0xffff == 0 }),
                    "v_lshlrev_b32_e32" | "v_lshlrev_b32_e64" if !hi => {
                        ins.src.first().and_then(imm_const).is_some_and(|shift| shift >= 16)
                    }
                    "v_lshrrev_b32_e32" | "v_lshrrev_b32_e64" if hi => {
                        ins.src.first().and_then(imm_const).is_some_and(|shift| shift >= 16)
                    }
                    "v_xor_b32_e32" | "v_xor_b32_e64" => {
                        ins.src.len() >= 2 && ins.src[0] == ins.src[1] && matches!(ins.src[0], Opnd::Vgpr(_))
                    }
                    _ => false,
                };
            }
            return false;
        }
        let Opnd::Vgpr(mut target) = addr_reg(ncoord) else { return false };
        let mut cursor = idx;
        for _ in 0..4 {
            let mut found = None;
            for j in (0..cursor).rev() {
                let ins = &self.insns[j];
                if (ins.pc()) < block_start_off || barrier(ins) {
                    return false;
                }
                if writes_vgpr(ins, target) {
                    found = Some(j);
                    break;
                }
            }
            let Some(j) = found else { return false };
            let ins = &self.insns[j];
            if ins.dst.first() != Some(&Opnd::Vgpr(target)) || ins.aux.sdwa.is_some() {
                return false;
            }
            match ins.mnemonic.as_str() {
                "v_mov_b32" => match ins.src.first() {
                    Some(o) if imm_const(o) == Some(0) => return true,
                    Some(Opnd::Vgpr(src)) => {
                        target = *src;
                        cursor = j;
                    }
                    Some(Opnd::Sgpr(s)) => {
                        for k in (0..j).rev() {
                            let producer = &self.insns[k];
                            if (producer.pc()) < block_start_off || barrier(producer) {
                                return false;
                            }
                            if clobbers_scalar(producer, *s) {
                                return producer.dst == [Opnd::Sgpr(*s)]
                                    && ((producer.mnemonic == "s_mov_b32"
                                        && producer.src.first().and_then(imm_const) == Some(0))
                                        || (producer.mnemonic == "s_movk_i32" && producer.aux.imm == 0));
                            }
                        }
                        return false;
                    }
                    _ => return false,
                },
                "v_xor_b32_e32" | "v_xor_b32_e64"
                    if ins.src.len() >= 2 && ins.src[0] == ins.src[1] && matches!(ins.src[0], Opnd::Vgpr(_)) =>
                {
                    return true;
                }
                _ => return false,
            }
        }
        false
    }

    /// A literal move immediately preceding the use, with no branch entering after
    /// the move. The two instructions therefore see the same active lanes.
    pub(in crate::hlsl) fn immediate_zero_before(&self, idx: usize, reg: Opnd) -> bool {
        let Some(mov) = self.insns[..idx].iter().rev().find(|i| i.mnemonic != "s_waitcnt") else {
            return false;
        };
        mov.enc == Enc::Vop1
            && mov.mnemonic == "v_mov_b32"
            && mov.aux.sdwa.is_none()
            && mov.dst.first() == Some(&reg)
            && matches!(mov.src.first(), Some(Opnd::ConstInt(0) | Opnd::Literal(0)))
            && !self.insns.iter().any(|i| {
                let target = i.pc() + 4 + 4 * i.aux.imm;
                i.enc == Enc::Sopp
                    && Self::branch_cond(i.op).is_some()
                    && target > mov.pc()
                    && target <= self.insns[idx].pc()
            })
    }

    /// Statically known value of a VGPR at instruction `idx`: the most recent write in
    /// program order must be a `v_mov_b32` of a constant. Used where HLSL demands a
    /// literal (texel offsets).
    pub(in crate::hlsl) fn const_vgpr(&self, idx: usize, reg: u8) -> Option<u32> {
        for ins in self.insns[..idx].iter().rev() {
            if ins.dst.iter().any(|d| matches!(d, Opnd::Vgpr(n) if *n == reg)) {
                if ins.mnemonic != "v_mov_b32" {
                    return None;
                }
                return match ins.src.first() {
                    Some(Opnd::ConstInt(v)) => Some(crate::rdna2::low_word(*v)),
                    Some(Opnd::Literal(v)) => Some(*v),
                    Some(Opnd::ConstF32(f)) => Some(f.to_bits()),
                    _ => None,
                };
            }
        }
        None
    }
}
