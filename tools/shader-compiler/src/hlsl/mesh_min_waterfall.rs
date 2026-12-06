//! A wave64 `WaveActiveMin` waterfall inside a mesh loop. Each lane walks its
//! own list of indices. Every iteration the wave takes the smallest current
//! index (inactive lanes count as 0xffffffff), leaves the loop once that is
//! 0xffffffff, and runs the rest of the iteration only on the lanes whose
//! current index equals it:
//!
//! ```text
//! s_or_saveexec_b64 saved, -1
//! v_cndmask_b32     t, -1, v, saved
//! v_min_u32 t, t, t (row_shr:1/2/3, row_bcast) ; v_permlanex16_b32 ; v_min_u32
//! v_readlane_b32    s, t, 32 ; v_min_u32 t, s, t ; v_readlane_b32 s, t, 0
//! s_mov_b64         exec, saved
//! s_cmp_eq_u32      s, -1 ; s_cbranch_scc1 <past the loop>
//! s_mov_b64         x, exec ; v_cmpx_eq_u32 s, v
//! ```
//!
//! A lane advances its list only in the iterations where its index is the
//! minimum, so it handles its own indices in its own order whichever lanes
//! share the iteration. When the loop exchanges nothing else between lanes
//! (`validate_lane_ops` still checks the rewritten program), each lane can read
//! its own current index instead: `s = readfirstlane(t)` marked as an own-lane
//! read. A lane then leaves the loop when its own list ends rather than when
//! every list has.
use super::Emitter;
use crate::rdna2::{Enc, Insn, Opnd};
use Opnd::{ConstInt as I, ExecLo, Raw, Scc, Sgpr as S, Vgpr as V};
use std::collections::BTreeSet;

fn skip_waits(body: &[Insn], mut at: usize) -> usize {
    while body.get(at).is_some_and(|op| matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop")) {
        at += 1;
    }
    at
}

fn target(op: &Insn) -> Option<usize> {
    (op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_some())
        .then(|| (op.offset + 4).checked_add_signed(isize::try_from(op.aux.imm * 4).expect("64-bit isize")))
        .flatten()
}

/// The minimum scan starting at `save`: the index of the final `v_readlane_b32`
/// and the `v_cmpx_eq_u32` that selects the lanes, or None.
fn recognize(body: &[Insn], save: usize) -> Option<(usize, usize)> {
    let op = &body[save];
    let ([saved @ S(_)], [I(-1)]) = (op.dst.as_slice(), op.src.as_slice()) else { return None };
    if op.mnemonic != "s_or_saveexec_b64" {
        return None;
    }
    let k = skip_waits(body, save + 1);
    let scan = body.get(k..k + 11)?;
    let ([t @ V(_)], [I(-1), v @ V(_), sel]) = (scan[0].dst.as_slice(), scan[0].src.as_slice()) else { return None };
    if scan[0].mnemonic != "v_cndmask_b32" || sel != saved || scan[0].aux.sdwa.is_some() {
        return None;
    }
    // The DPP word names the exchanged register in its low byte.
    let V(lanes) = *t else { return None };
    let dpp_min = |op: &Insn, source: u16, control: u32| {
        op.mnemonic == "v_min_u32"
            && op.dst == [*t]
            && op.src == [Raw(source), *t]
            && op.raw.get(1) == Some(&(control | u32::from(lanes)))
    };
    let min = |op: &Insn, other: Opnd| op.mnemonic == "v_min_u32" && op.dst == [*t] && op.src == [other, *t];
    let ([V(s)], [high, I(32), ..]) = (scan[7].dst.as_slice(), scan[7].src.as_slice()) else { return None };
    let ([x @ V(_)], [crossed, I(0), I(0)]) = (scan[5].dst.as_slice(), scan[5].src.as_slice()) else { return None };
    let scanned = dpp_min(&scan[1], 233, 0xde54_c100)
        && dpp_min(&scan[2], 233, 0x9360_1200)
        && dpp_min(&scan[3], 233, 0x0009_2400)
        && dpp_min(&scan[4], 250, 0xff09_4000)
        && scan[5].mnemonic == "v_permlanex16_b32"
        && crossed == t
        && min(&scan[6], *x)
        && scan[7].mnemonic == "v_readlane_b32"
        && high == t
        && min(&scan[8], S(*s))
        && scan[9].mnemonic == "v_readlane_b32"
        && scan[9].dst == [V(*s)]
        && scan[9].src.starts_with(&[*t, I(0)])
        && scan[10].mnemonic == "s_mov_b64"
        && scan[10].dst == [ExecLo]
        && scan[10].src == [*saved];
    if !scanned {
        return None;
    }
    let at = skip_waits(body, k + 11);
    let tail = body.get(at..at + 4)?;
    let selects = tail[0].mnemonic == "s_cmp_eq_u32"
        && tail[0].dst == [Scc]
        && tail[0].src == [S(*s), I(-1)]
        && tail[1].mnemonic == "s_cbranch_scc1"
        && tail[2].mnemonic == "s_mov_b64"
        && tail[2].src == [ExecLo]
        && tail[3].mnemonic == "v_cmpx_eq_u32"
        && tail[3].aux.sdwa.is_none()
        && tail[3].src.len() >= 2
        && (tail[3].src[..2] == [S(*s), *v] || tail[3].src[..2] == [*v, S(*s)]);
    selects.then_some((k + 9, at + 3))
}

/// Rewrite each such waterfall whose exit branch leaves the loop that repeats
/// it. Returns the own-lane reads it leaves behind.
pub(super) fn lower(body: &mut [Insn]) -> BTreeSet<usize> {
    let loops = super::mesh::loops(body);
    let mut found = BTreeSet::new();
    let mut save = 0;
    while save < body.len() {
        let Some((read, select)) = recognize(body, save) else {
            save += 1;
            continue;
        };
        // Outside its loop the scan would run only the minimum's lanes once.
        let exit = target(&body[select - 2]);
        let repeated = loops
            .iter()
            .any(|&(head, back)| head <= save && select < back && exit.is_some_and(|t| t > body[back].offset));
        if repeated {
            let k = read - 9;
            for op in &mut body[k + 1..read] {
                op.enc = Enc::Sopp;
                op.op = 0;
                op.mnemonic = "s_nop".into();
                op.dst.clear();
                op.src.clear();
                op.aux = Default::default();
            }
            let t = body[k].dst[0];
            let s = body[read].dst[0];
            let op = &mut body[read];
            op.enc = Enc::Vop1;
            op.op = 2;
            op.mnemonic = "v_readfirstlane_b32".into();
            op.dst = vec![match s {
                V(n) => S(n),
                other @ (Opnd::Sgpr(_)
                | Opnd::VccLo
                | Opnd::VccHi
                | Opnd::ExecLo
                | Opnd::ExecHi
                | Opnd::M0
                | Opnd::Scc
                | Opnd::Null
                | Opnd::ConstInt(_)
                | Opnd::ConstF32(_)
                | Opnd::Literal(_)
                | Opnd::Raw(_)
                | Opnd::Temp(_)) => other,
            }];
            op.src = vec![t];
            op.aux = Default::default();
            found.insert(read);
        }
        save = select + 1;
    }
    found
}

#[cfg(test)]
#[path = "../tests/hlsl/mesh_min_waterfall.rs"]
pub(super) mod tests;

/// First-lane reads that only select which lanes run the rest of an iteration:
/// either `s = readfirstlane(v); cmpx_eq(s, v); ...; exec = andn2_wrexec(left); loop while exec`
/// or `s = readfirstlane(v); m = cmp_eq(s, v); m = and_saveexec(m); ...; exec ^= m; loop while exec`.
/// A lane runs the rest only when `s` is its own `v`, so it can read its own.
pub(crate) fn waterfall_reads(body: &[Insn]) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    for (head, back) in super::mesh::loops(body) {
        let closes =
            |name: &str| body[back].mnemonic == "s_cbranch_execnz" && back > head && body[back - 1].mnemonic == name;
        let (wrexec, xor) = (closes("s_andn2_wrexec_b64"), closes("s_xor_b64") && body[back - 1].dst == [Opnd::ExecLo]);
        if !wrexec && !xor {
            continue;
        }
        for i in head..back {
            let read = &body[i];
            let ([s @ Opnd::Sgpr(_)], [v @ Opnd::Vgpr(_)]) = (read.dst.as_slice(), read.src.as_slice()) else {
                continue;
            };
            if read.mnemonic != "v_readfirstlane_b32" {
                continue;
            }
            // Only waits, scalar loads and further reads may come before the comparison.
            let compare = body[i + 1..back]
                .iter()
                .position(|op| {
                    !(op.mnemonic == "v_readfirstlane_b32"
                        || op.mnemonic == "v_nop"
                        || op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_none())
                        && (op.mnemonic.starts_with("v_cmpx") || op.enc != Enc::Smem || op.src.contains(s))
                })
                .map(|at| i + 1 + at);
            let Some(at) = compare else { continue };
            let op = &body[at];
            if op.aux.sdwa.is_some() || op.src.len() < 2 || (op.src[..2] != [*s, *v] && op.src[..2] != [*v, *s]) {
                continue;
            }
            // The saved EXEC that the close flips back must be the one saved here.
            let save = &body[at + 1];
            let kept =
                |m: &Opnd| body.get(at + 2..back - 1).is_some_and(|rest| rest.iter().all(|op| !op.dst.contains(m)));
            if (wrexec && op.mnemonic == "v_cmpx_eq_u32")
                || (xor
                    && op.mnemonic == "v_cmp_eq_u32"
                    && save.mnemonic == "s_and_saveexec_b64"
                    && save.src == op.dst
                    && save.dst.len() == 1
                    && body[back - 1].src.contains(&save.dst[0])
                    && kept(&save.dst[0]))
            {
                found.insert(i);
            }
        }
    }
    found
}

#[cfg(feature = "direct-dxil")]
/// Compare, EXEC update and loop-back of a recognized waterfall. Each mesh
/// thread already holds its own index, so those instructions are not lowered.
pub(crate) fn waterfall_skip(body: &[Insn]) -> BTreeSet<usize> {
    let own = waterfall_reads(body);
    let mut skip = BTreeSet::new();
    for (head, back) in super::mesh::loops(body) {
        let closes =
            |name: &str| body[back].mnemonic == "s_cbranch_execnz" && back > head && body[back - 1].mnemonic == name;
        let wrexec = closes("s_andn2_wrexec_b64");
        let xor = closes("s_xor_b64") && body[back - 1].dst == [Opnd::ExecLo];
        if !wrexec && !xor {
            continue;
        }
        let mut used = false;
        for &i in &own {
            if i < head || i >= back {
                continue;
            }
            let read = &body[i];
            let ([s @ Opnd::Sgpr(_)], [v @ Opnd::Vgpr(_)]) = (read.dst.as_slice(), read.src.as_slice()) else {
                continue;
            };
            let compare = body[i + 1..back]
                .iter()
                .position(|op| {
                    !(op.mnemonic == "v_readfirstlane_b32"
                        || op.mnemonic == "v_nop"
                        || op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_none())
                        && (op.mnemonic.starts_with("v_cmpx") || op.enc != Enc::Smem || op.src.contains(s))
                })
                .map(|at| i + 1 + at);
            let Some(at) = compare else {
                continue;
            };
            let op = &body[at];
            if op.aux.sdwa.is_some() || op.src.len() < 2 || (op.src[..2] != [*s, *v] && op.src[..2] != [*v, *s]) {
                continue;
            }
            skip.insert(at);
            if xor {
                skip.insert(at + 1);
            }
            used = true;
        }
        if used {
            skip.insert(back - 1);
            skip.insert(back);
        }
    }
    skip
}
