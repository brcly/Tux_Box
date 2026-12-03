//! Descriptor waterfall loops run as one pass where each console lane has a host thread.
//!
//! The console compiler loads through a descriptor that differs per lane by serving
//! one heap offset per pass:
//!
//! ```text
//!         s_mov_b32 sM, exec_lo              ; the lanes still to serve
//!   loop: v_readfirstlane_b32 sL, vI         ; the first one's heap offset
//!         v_cmpx_eq_u32 sL, vI               ; EXEC: the lanes with that offset
//!         s_load_dwordx4 s[D..], s[B..], sL  ; its descriptor
//!         buffer_load_dword vX, ..., s[D..]  ; loads through it
//!         s_andn2_wrexec_b32 sM, sM          ; retire them
//!         s_cbranch_execnz loop
//! ```
//!
//! With one host thread per console lane (`resolve_wave32`), a scalar register is a
//! variable of each thread, so every lane can take its own offset and load through its
//! own descriptor at once. The read then gives each active lane its own value
//! (`Emitter::emit_own_lane_read`), the compare leaves EXEC as it was, and the back
//! branch goes. The retire still clears sM and EXEC and sets SCC as the last pass did.
//! The offset and descriptor registers hold each lane's own value afterwards, so they
//! must not be read again before they are written. DXC and the drivers otherwise build
//! a loop of wave operations around each such load.

use std::collections::BTreeSet;

use super::*;

/// One loop: the indices of its lane read, compare, descriptor load and back branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hlsl) struct DescriptorWaterfall {
    pub read: usize,
    pub compare: usize,
    pub load: usize,
    pub branch: usize,
}

/// The descriptor waterfall loops of a 32-lane console program, by shape and liveness.
pub(in crate::hlsl) fn descriptor_waterfalls(insns: &[Insn]) -> Vec<DescriptorWaterfall> {
    let targets: BTreeSet<i64> = insns
        .iter()
        .filter(|i| i.enc == Enc::Sopp && Emitter::branch_cond(i.op).is_some())
        .map(|i| i.pc() + 4 + 4 * i.aux.imm)
        .collect();
    (0..insns.len()).filter_map(|head| waterfall(insns, head, &targets)).collect()
}

/// Run once each descriptor waterfall whose load the resource pass found to read the
/// descriptor heap, with each lane on its own offset.
pub(in crate::hlsl) fn run_descriptor_waterfalls_once(em: &mut Emitter<'_>) {
    let loops: Vec<DescriptorWaterfall> = descriptor_waterfalls(&em.insns)
        .into_iter()
        .filter(|w| matches!(em.res.get(&w.load).and_then(|found| found.first()), Some(Res::HeapLoad(_))))
        .collect();
    run_once(&mut em.insns, &loops);
    em.waterfall_lane_reads.extend(loops.iter().map(|w| w.read));
    em.nonuniform_heap_loads.extend(loops.iter().map(|w| w.load));
}

/// Run each loop once: no compare, no back branch. `read` and `load` stay as they are.
pub(in crate::hlsl) fn run_once(insns: &mut [Insn], loops: &[DescriptorWaterfall]) {
    for w in loops {
        for slot in [w.compare, w.branch] {
            let op = &mut insns[slot];
            op.mnemonic = "v_nop".into();
            op.enc = Enc::Vop1;
            op.src.clear();
            op.dst = vec![Opnd::Vgpr(0)];
        }
    }
}

fn waterfall(insns: &[Insn], head: usize, targets: &BTreeSet<i64>) -> Option<DescriptorWaterfall> {
    let read = &insns[head];
    let (Some(&Opnd::Sgpr(lane)), Some(&Opnd::Vgpr(index))) = (read.dst.first(), read.src.first()) else {
        return None;
    };
    if read.mnemonic != "v_readfirstlane_b32" || lane > 105 {
        return None;
    }
    let compare = insns.get(head + 1)?;
    let operands = [Opnd::Sgpr(lane), Opnd::Vgpr(index)];
    if compare.mnemonic != "v_cmpx_eq_u32"
        || !(compare.src.get(..2) == Some(&operands[..])
            || compare.src.get(..2) == Some(&[operands[1], operands[0]][..]))
    {
        return None;
    }
    let mut k = head + 2;
    while waits(insns.get(k)?) {
        k += 1;
    }
    // The descriptor, from the scalar offset the read produced.
    let load_at = k;
    let load = &insns[k];
    let Some(&Opnd::Sgpr(descriptor)) = load.dst.first() else { return None };
    let words = match load.mnemonic.as_str() {
        "s_load_dwordx4" => 4,
        "s_load_dwordx8" => 8,
        _ => return None,
    };
    let Some(&Opnd::Sgpr(base)) = load.src.first() else { return None };
    let soffset = load.raw.get(1).copied().unwrap_or(0) >> 25;
    let span = |first: u8, count: u8| first..first.saturating_add(count);
    if soffset != u32::from(lane)
        || span(descriptor, words).contains(&base)
        || span(descriptor, words).contains(&(base + 1))
    {
        return None;
    }
    k += 1;
    // Loads through it, and waits: nothing that writes a scalar, a mask or memory.
    let mut loads = 0;
    while let Some(op) = insns.get(k) {
        if waits(op) {
            k += 1;
        } else if vector_load(op, descriptor) {
            loads += 1;
            k += 1;
        } else {
            break;
        }
    }
    let (retire, branch) = (insns.get(k)?, insns.get(k + 1)?);
    let Some(&Opnd::Sgpr(mask)) = retire.dst.first() else { return None };
    if loads == 0
        || retire.mnemonic != "s_andn2_wrexec_b32"
        || retire.src[..] != [Opnd::Sgpr(mask)]
        || mask > 105
        || mask == lane
        || span(descriptor, words).contains(&mask)
        || branch.mnemonic != "s_cbranch_execnz"
        || branch.pc() + 4 + 4 * branch.aux.imm != read.pc()
    {
        return None;
    }
    // Only the back edge enters the loop; nothing inside is a branch target.
    if targets.iter().any(|&t| t > read.pc() && t <= branch.pc()) || !serves_exec(insns, head, mask, targets) {
        return None;
    }
    let mut left: Vec<u8> = span(descriptor, words).collect();
    left.push(lane);
    dead_after(insns, k + 2, left).then_some(DescriptorWaterfall {
        read: head,
        compare: head + 1,
        load: load_at,
        branch: k + 1,
    })
}

/// A branch, or a jump through a register.
fn jumps(op: &Insn) -> bool {
    let m = op.mnemonic.as_str();
    op.enc == Enc::Sopp && (Emitter::branch_cond(op.op).is_some() || m.contains("branch"))
        || m.starts_with("s_setpc")
        || m.starts_with("s_swappc")
        || m.starts_with("s_getpc")
}

fn waits(op: &Insn) -> bool {
    matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop" | "s_waitcnt_vmcnt" | "s_waitcnt_vscnt")
}

/// A buffer or image load whose resource is the loaded descriptor and that
/// writes vector registers only.
fn vector_load(op: &Insn, descriptor: u8) -> bool {
    let m = op.mnemonic.as_str();
    matches!(op.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg)
        && (m.starts_with("buffer_load_")
            || m.starts_with("tbuffer_load_")
            || m.starts_with("image_load")
            || m.starts_with("image_sample"))
        && op.src.contains(&Opnd::Sgpr(descriptor))
        && op.dst.iter().all(|o| matches!(o, Opnd::Vgpr(_)))
}

/// Whether the loop starts with `sM` holding EXEC: the lanes still to serve are the
/// lanes that entered. Every lane the single pass serves is then one the loop served.
fn serves_exec(insns: &[Insn], head: usize, mask: u8, targets: &BTreeSet<i64>) -> bool {
    for at in (0..head).rev() {
        let op = &insns[at];
        if targets.contains(&insns[at + 1].pc()) && at + 1 != head || jumps(op) {
            return false;
        }
        let writes = |o: &Opnd| op.dst.contains(o);
        if writes(&Opnd::Sgpr(mask)) {
            return op.mnemonic == "s_mov_b32" && op.src[..] == [Opnd::ExecLo];
        }
        // `v_cmpx` writes EXEC though the decoder names VCC.
        if writes(&Opnd::ExecLo) || op.mnemonic.contains("exec") || op.mnemonic.starts_with("v_cmpx") {
            return false;
        }
    }
    false
}

/// Whether each of `scalars` is written before it is read from `at` on, along the
/// straight line of instructions. An operand names only the first register of a
/// pair or a descriptor, so reads count the registers after it the operand can
/// cover, and writes only those they surely cover.
fn dead_after(insns: &[Insn], mut at: usize, mut scalars: Vec<u8>) -> bool {
    while let Some(op) = insns.get(at) {
        if scalars.is_empty() || op.mnemonic == "s_endpgm" {
            return true;
        }
        if jumps(op) {
            return false;
        }
        let wide = op.mnemonic.split('_').any(|part| matches!(part, "b64" | "u64" | "i64" | "f64"));
        let read = if op.enc == Enc::Mimg {
            8
        } else if matches!(op.enc, Enc::Mubuf | Enc::Mtbuf) {
            4
        } else if op.enc == Enc::Smem || wide {
            2
        } else {
            1
        };
        if op.src.iter().any(|o| matches!(*o, Opnd::Sgpr(first) if scalars.iter().any(|n| (first..first.saturating_add(read)).contains(n))))
        {
            return false;
        }
        let written = if op.enc == Enc::Smem {
            1u8 << op.op.min(4)
        } else if wide && matches!(op.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk) {
            2
        } else {
            1
        };
        for o in &op.dst {
            if let Opnd::Sgpr(first) = *o {
                scalars.retain(|n| !(first..first.saturating_add(written)).contains(n));
            }
        }
        at += 1;
    }
    true
}

#[cfg(test)]
#[path = "../../tests/hlsl/descriptor_waterfall_once.rs"]
mod tests;
