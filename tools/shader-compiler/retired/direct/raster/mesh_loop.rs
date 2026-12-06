//! Uniform scalar counted loops: `s_cbranch_scc0/scc1` back to a single header.
//! Each mesh thread holds its own SCC, so the trip count is per invocation.
use super::*;
use crate::Stage;
use std::collections::{BTreeMap, BTreeSet};
use tuxbox_dxil::module::{BinOp, Instruction, Predicate};

pub(super) fn latches(code: &[Insn]) -> BTreeMap<usize, usize> {
    code.iter()
        .enumerate()
        .filter_map(|(i, ins)| {
            if ins.aux.imm >= 0 || !matches!(ins.mnemonic.as_str(), "s_cbranch_scc0" | "s_cbranch_scc1") {
                return None;
            }
            let head = branch::target(code, ins).ok()?;
            (head < i).then_some((head, i))
        })
        .collect()
}

pub(super) fn allowed(code: &[Insn], head: usize, latch: usize, latches: &BTreeMap<usize, usize>) -> bool {
    // A loop containing only scalar comparisons cannot change its own exit condition.
    if code[head..latch].iter().all(|ins| ins.enc == Enc::Sopc || ins.mnemonic == "s_nop") {
        return false;
    }
    if latches.iter().any(|(&h, &t)| (h, t) != (head, latch) && h >= head && t <= latch) {
        return false;
    }
    if code[head..=latch].iter().any(|ins| {
        matches!(
            ins.mnemonic.as_str(),
            "s_endpgm" | "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_barrier" | "s_cbranch_execnz"
        ) || ins.enc == Enc::Exp
    }) {
        return false;
    }
    !code[head..latch].iter().any(|ins| {
        let branch = ins.mnemonic == "s_branch"
            || branch::conditional(ins)
            || matches!(ins.mnemonic.as_str(), "s_cbranch_execz" | "s_cbranch_execnz");
        if !branch {
            return false;
        }
        match branch::target(code, ins) {
            // A forward jump past the latch is a break. Only a jump before the
            // header leaves this loop's region.
            Ok(t) => t < head,
            Err(_) => true,
        }
    })
}

fn body_writes(code: &[Insn]) -> BTreeSet<Reg> {
    let mut out = BTreeSet::new();
    for ins in code {
        if let Some(dst) = ins.dst.first() {
            match *dst {
                Opnd::Sgpr(n) => {
                    let width = if ins.enc == Enc::Smem {
                        1 << (ins.op % 8)
                    } else if ins.mnemonic.ends_with("64") || ins.mnemonic.starts_with("v_cmp_") {
                        2
                    } else {
                        1
                    };
                    out.extend((n..n.saturating_add(width)).map(Reg::S));
                }
                Opnd::Vgpr(n) => {
                    let width = u8::try_from(crate::hlsl::heap_offsets::result_words(ins).max(1)).unwrap_or(1);
                    out.extend((n..n.saturating_add(width)).map(Reg::V));
                }
                Opnd::ExecLo => {
                    out.extend([Reg::ExecLo, Reg::ExecHi]);
                }
                Opnd::VccLo => {
                    out.extend([Reg::VccLo, Reg::VccHi]);
                }
                Opnd::Scc => {
                    out.insert(Reg::Scc);
                }
                Opnd::VccHi
                | Opnd::ExecHi
                | Opnd::M0
                | Opnd::Null
                | Opnd::ConstInt(_)
                | Opnd::ConstF32(_)
                | Opnd::Literal(_)
                | Opnd::Raw(_)
                | Opnd::Temp(_) => {}
            }
        }
        if branch::invalidates_condition(ins) {
            out.insert(Reg::Scc);
        }
    }
    out
}

pub(super) fn header(l: &mut Lowering, before: usize, defined: &mut BTreeMap<Reg, Defined>, body: &[Insn]) -> usize {
    let header = l.body.add_block();
    let zero = l.dx.i32(0);
    l.body.write(Reg::Guard, before, zero);
    l.body.push(before, Instruction::Branch(header.try_into().expect("mesh loop header")), None);
    l.body.add_edge(before, header);
    let written = body_writes(body);
    for &reg in defined.keys() {
        if !written.contains(&reg) {
            let value = l.body.read(reg, before);
            l.body.write(reg, header, value);
        }
    }
    // An SCC branch that *is* the header still consumes the SCC from before
    // the loop (a popcount or compare that just set it).
    if !matches!(body.first().map(|ins| ins.mnemonic.as_str()), Some("s_cbranch_scc0" | "s_cbranch_scc1")) {
        defined.remove(&Reg::Scc);
    }
    header
}

pub(super) fn latch(
    l: &mut Lowering,
    block: usize,
    header: usize,
    ins: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<usize, String> {
    if !defined.contains_key(&Reg::Scc) {
        return Err(format!("direct: mesh loop latch needs a defined SCC at {:#x}", ins.offset));
    }
    let scc = l.body.read(Reg::Scc, block);
    let zero = l.dx.i32(0);
    let sense = if ins.mnemonic == "s_cbranch_scc1" { Predicate::Ne } else { Predicate::Eq };
    let repeat = l.compare(block, sense, scc, zero);
    let rounds = l.body.read(Reg::Guard, block);
    let one = l.dx.i32(1);
    let rounds = l.bin(block, BinOp::Add, rounds, one);
    l.body.write(Reg::Guard, block, rounds);
    let cap = l.dx.i32(crate::loop_guard::cap(Stage::Mesh));
    let allowed = l.compare(block, Predicate::Ult, rounds, cap);
    let repeat = l.both(block, repeat, allowed);
    let exit = l.body.add_block();
    l.body.push(
        block,
        Instruction::CondBranch(
            repeat,
            header.try_into().expect("mesh loop header"),
            exit.try_into().expect("mesh loop exit"),
        ),
        None,
    );
    l.body.add_edge(block, header);
    l.body.add_edge(block, exit);
    l.body.seal(header);
    l.body.seal(exit);
    Ok(exit)
}
