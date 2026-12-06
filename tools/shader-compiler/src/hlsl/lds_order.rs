use super::{Emitter, Enc, Insn, Opnd};
use std::collections::BTreeSet;

/// Draining waits that order shared-memory phases. After EXEC is restored
/// the rendezvous may have to run outside the guard around the guest wait.
#[derive(Default)]
pub(super) struct WaitBarriers {
    pub(super) exchange: BTreeSet<usize>,
    pub(super) restored: BTreeSet<usize>,
}

impl WaitBarriers {
    pub(super) fn analyze<L: AsRef<[(usize, usize)]>>(em: &Emitter, loops: impl FnOnce() -> L) -> Self {
        let threads = super::compute_group(em.ex).into_iter().fold(1u32, u32::saturating_mul);
        if !em.is_cs || !(2..=64).contains(&threads) || !em.insns.iter().any(|ins| ins.enc == Enc::Ds) {
            return Self::default();
        }
        let ranges = loops();
        let loops = ranges.as_ref();
        Self {
            exchange: exchange_waits(&em.insns, loops),
            restored: if threads == 64 { restored_write_waits(&em.insns, loops) } else { BTreeSet::new() },
        }
    }

    #[cfg(feature = "direct-dxil")]
    pub(super) fn needs_walk(&self, insns: &[Insn]) -> bool {
        if self.restored.is_empty() {
            return false;
        }
        let mut resume_at = 0;
        insns.iter().enumerate().any(|(i, ins)| {
            if ins.mnemonic == "s_endpgm" {
                resume_at = i64::MAX;
            } else if ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some() {
                resume_at = resume_at.max(super::branch_pc(ins));
            }
            self.restored.contains(&i) && ins.pc() < resume_at
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
    Atomic,
}

/// A masked set of producers can publish LDS, restore EXEC, and let a
/// different set of lanes read the data. The host may split that guest
/// wave into two subgroups. Rendezvous outside the emulated branch guards,
/// even for host lanes that skip the guest store or its consumer.
pub(super) fn restored_write_waits(insns: &[Insn], loops: &[(usize, usize)]) -> BTreeSet<usize> {
    let mut sites = BTreeSet::new();
    let mut wrote = false;
    let mut restored = false;
    let mut wait = None;
    for (i, ins) in insns.iter().enumerate() {
        let name = ins.mnemonic.as_str();
        match name {
            "s_mov_b64" if ins.dst.first() == Some(&Opnd::ExecLo) => restored = wrote,
            "s_waitcnt"
                if restored
                    && ins.aux.imm & 0x3f00 == 0
                    && !loops.iter().any(|&(head, back)| head <= i && i <= back) =>
            {
                wait.get_or_insert(i);
            }
            "s_barrier" | "s_endpgm" => {
                wrote = false;
                restored = false;
                wait = None;
            }
            _ if ins.enc == Enc::Ds => {
                let local = ins.raw[0] & (1 << 17) == 0;
                if local && name.starts_with("ds_read") {
                    sites.extend(wait);
                }
                wrote = local && name.starts_with("ds_write");
                restored = false;
                wait = None;
            }
            _ => {}
        }
    }
    sites
}

/// A guest wave can exchange LDS data using LGKM waits alone. Only insert host
/// workgroup barriers where every invocation reaches the wait. Forward branch
/// arms reconverge at their target. The number of loop iterations can vary.
pub(super) fn exchange_waits(insns: &[Insn], loops: &[(usize, usize)]) -> BTreeSet<usize> {
    let mut barriers = BTreeSet::new();
    let mut previous = None;
    let mut drained = None;
    let mut resume_at = 0;
    for (index, ins) in insns.iter().enumerate() {
        let name = ins.mnemonic.as_str();
        if name == "s_endpgm" {
            resume_at = i64::MAX;
        } else if ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some() {
            resume_at = resume_at.max(ins.pc() + 4 + 4 * ins.aux.imm);
        }
        if loops.iter().any(|&(head, back)| head <= index && index <= back) {
            previous = None;
            drained = None;
            continue;
        }
        if name == "s_waitcnt" && ins.aux.imm & 0x3f00 == 0 && ins.pc() >= resume_at {
            drained.get_or_insert(index);
        }
        if name == "s_barrier" {
            previous = None;
            drained = None;
        }
        if ins.enc != Enc::Ds {
            continue;
        }
        let access = if ins.raw[0] & (1 << 17) != 0 {
            None // GDS has a different address space.
        } else if name.starts_with("ds_write") {
            Some(Access::Write)
        } else if name.starts_with("ds_read") {
            Some(Access::Read)
        } else if matches!(name, "ds_max_u32" | "ds_min_i32" | "ds_max_i32") {
            Some(Access::Atomic)
        } else {
            None
        };
        if access.is_some() && previous.is_some() && previous != access {
            barriers.extend(drained);
        }
        previous = access;
        drained = None;
    }
    barriers
}

#[cfg(test)]
#[path = "../tests/hlsl/lds_order.rs"]
mod tests;
