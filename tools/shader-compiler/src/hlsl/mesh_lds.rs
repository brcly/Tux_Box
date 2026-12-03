//! Group shared memory in mesh programs. A 128-vertex mesh group is two guest
//! waves of 64 lanes, and the host evaluates every lane once on its own thread,
//! so the guest LDS allocation maps onto one HLSL `groupshared` array.
//!
//! The guest orders the LDS accesses of one wave by instruction order alone.
//! Host threads of the same guest wave need a barrier for that, so every read
//! must follow the last write in an earlier barrier phase, and every write the
//! last read. Each `s_barrier` must be reached by every thread exactly once.
use super::Emitter;
use crate::rdna2::{Enc, Insn};

/// The host keeps 4 KiB of the 32 KiB `groupshared` limit for its own wave
/// exchanges and the group's output counts.
const MAX_BYTES: u32 = 28672;

/// Whether a group of `vertices` lanes can hold `bytes` of shared memory.
/// A 256-vertex group evaluates two lanes per thread one after the other, so
/// their accesses could not meet at a barrier.
pub(super) fn fits(vertices: u16, bytes: u32) -> bool {
    vertices == 128 && bytes <= MAX_BYTES && bytes.is_multiple_of(4)
}

/// Whether `ins` reads (false) or writes (true) the group's LDS allocation.
/// GDS (bit 17) is the global data share; the `addtid` forms address by lane.
pub(super) fn access(ins: &Insn) -> Option<bool> {
    let m = ins.mnemonic.as_str();
    (ins.enc == Enc::Ds
        && ins.raw.first().is_some_and(|word| word & (1 << 17) == 0)
        && (m.starts_with("ds_read") || m.starts_with("ds_write"))
        && !m.contains("addtid"))
    .then(|| m.starts_with("ds_write"))
}

/// Whether a loop (or, with `skips`, a forward branch over it) encloses `index`.
fn enclosed(body: &[Insn], index: usize, skips: bool) -> bool {
    let at = body[index].pc();
    body.iter().any(|b| {
        if b.enc != Enc::Sopp || Emitter::branch_cond(b.op).is_none() {
            return false;
        }
        let pc = b.pc();
        let target = pc + 4 + 4 * b.aux.imm;
        (target <= at && at <= pc) || (skips && pc < at && at < target)
    })
}

/// Whether every thread reaches `index` exactly once.
pub(super) fn top_level(body: &[Insn], index: usize) -> bool {
    !enclosed(body, index, true)
}

/// Checks that barriers separate the LDS reads from the writes, in a program
/// whose LDS accesses each run once.
pub(super) fn validate(body: &[Insn]) -> Result<(), String> {
    let (mut wrote, mut read) = (false, false);
    for (index, ins) in body.iter().enumerate() {
        if ins.mnemonic == "s_barrier" {
            if !top_level(body, index) {
                return Err(format!("mesh barrier at {:#x} under a branch", ins.offset));
            }
            (wrote, read) = (false, false);
            continue;
        }
        let Some(write) = access(ins) else { continue };
        if enclosed(body, index, false) {
            return Err(format!("mesh LDS access {} at {:#x} inside a loop", ins.mnemonic, ins.offset));
        }
        if (write && read) || (!write && wrote) {
            return Err(format!("mesh LDS access {} at {:#x} without a barrier", ins.mnemonic, ins.offset));
        }
        if write {
            wrote = true;
        } else {
            read = true;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/hlsl/mesh_lds.rs"]
mod tests;
