//! Console wave64 compute on 32-lane hardware: each host thread runs two console lanes.
//!
//! Thread `n` of a host wave holds console lanes `n` and `n + 32`. Scalar registers
//! and lane masks keep their full console values, the same in every thread of the
//! wave, so branches and scalar instructions need no rewriting. Vector registers are
//! stored once per lane. A vector instruction is emitted once and run for each lane
//! with that lane's registers and mask bits, and a mask it produces is rebuilt from
//! all 64 results. No part of this needs a barrier.
//!
//! A partial group occupies the first lanes of one console wave. Each host thread
//! still holds two lanes. Lanes past the group begin outside EXEC and participate
//! when the program widens EXEC, as a reduction over all 64 lanes does. Their
//! thread IDs, which the console leaves unspecified, continue the group's numbering.
//! Standalone DXIL can pad even a one-thread group to a complete host wave.

use std::collections::BTreeSet;

use super::*;

/// Runaway watchdog shared by paired HLSL and direct DXIL loops.
pub(super) const PAIRED_ITERATION_LIMIT: u32 = 1 << 24;

#[cfg(test)]
#[path = "../tests/hlsl/paired_readlane_loop.rs"]
mod readlane_tests;

#[cfg(test)]
#[path = "../tests/hlsl/paired_row_scan.rs"]
mod row_scan_tests;

#[cfg(test)]
#[path = "../tests/hlsl/paired_half_reduction.rs"]
mod half_reduction_tests;

#[cfg(test)]
#[path = "../tests/hlsl/paired_spills.rs"]
mod spill_tests;

#[cfg(test)]
#[path = "../tests/hlsl/paired_mask_source.rs"]
mod mask_source_tests;

/// Translate a wave64 compute program for hosts with 32-lane waves.
///
/// # Errors
///
/// The first pairing's message when the program cannot be translated for 32-lane waves, even after its
/// per-key count rewrite.
pub fn translate_paired_wave64(ex: &ShaderExtract) -> Result<Translated, String> {
    translate_paired(ex, false)
}

/// The translation [`takes_over`] chose for `reason`. Programs whose lane accesses
/// `whole_wave_safe` proved also keep their spilled scalars in scalars.
pub(super) fn translate_taken_over(ex: &ShaderExtract, reason: &str) -> Result<Translated, String> {
    translate_paired(ex, lower_spills_for(reason))
}

fn translate_paired(ex: &ShaderExtract, spills: bool) -> Result<Translated, String> {
    let threads = compute_group(ex).into_iter().try_fold(1u32, u32::checked_mul).unwrap_or(0);
    if threads == 0 || !(threads % 64 == 0 || part_wave(threads)) || threads > 2048 {
        return Err("paired wave64 needs whole console waves, or at least half of one, and at most 2048 threads".into());
    }
    with_paired_retries(ex, || emit_paired(prepare_paired(ex, spills)?))
}

fn lower_spills_for(reason: &str) -> bool {
    reason.starts_with("v_readlane_b32 at ") || reason.starts_with("wave reduction at ")
}

/// Lower a checked compute group as pairs. A single partial wave can pad the
/// host launch to 32 invocations and start missing guest lanes outside EXEC.
pub(super) fn lower_taken_over(ex: &ShaderExtract, reason: &str) -> Result<Vec<u8>, String> {
    lower_paired(ex, lower_spills_for(reason))
}

pub(super) fn lower_paired(ex: &ShaderExtract, spills: bool) -> Result<Vec<u8>, String> {
    with_paired_retries(ex, || super::direct::lower(&prepare_paired(ex, spills)?))
}

fn with_paired_retries<T>(ex: &ShaderExtract, run: impl Fn() -> Result<T, String>) -> Result<T, String> {
    let first = run();
    if first.is_ok() {
        return first;
    }
    // As for the ordinary translation, the per-key count rewrite is a last resort.
    let mut insns = disassemble(&ex.isa);
    if lower_local_pc_transfers(&mut insns).is_err() {
        return first;
    }
    match with_key_counts(&insns, run) {
        Some(Ok(retried)) => Ok(retried),
        _ => first,
    }
}

fn prepare_paired(ex: &ShaderExtract, spills: bool) -> Result<Emitter<'_>, String> {
    let mut insns = disassemble(&ex.isa);
    lower_local_pc_transfers(&mut insns)?;
    let key_counts = if rewriting() { lower_key_counts(&mut insns) } else { Vec::new() };
    if spills {
        lower_scalar_spills(&mut insns);
    }
    let mut em = Emitter::new(ex, insns);
    em.paired = true;
    em.required_wave_size = Some(32);
    em.vreg_array = false;
    let spilled: Vec<_> = em
        .insns
        .iter()
        .flat_map(|i| i.dst.iter().chain(&i.src))
        .filter(|o| matches!(o, Opnd::Temp(LANE_TEMP_BASE..)))
        .map(name)
        .collect::<Result<_, _>>()?;
    em.regs.extend(spilled);
    if !em.resolve_packed(None)? {
        em.resolve_resources()?;
    }
    counters_are_private(&em, &key_counts)?;
    em.infer_tbuf_types();
    if em.packed.is_none() && !em.uav_uint.is_empty() {
        em.resolve_wide_image_atomics()?;
    }
    em.resolve_structured_strides();
    em.prepare_field_reads();
    em.live = em.live_in();
    Ok(em)
}

fn emit_paired(mut em: Emitter<'_>) -> Result<Translated, String> {
    let ex = em.ex;
    // The same prepared program, lowered straight to DXIL where that is ported.
    let direct = super::direct::lower(&em);
    em.emit_body(false)?;
    em.body = super::paired_runs::merge(&em.body);
    // The console differences the four lanes of a quad. In a group that is one row those
    // are four threads in a row, and the host's quads of a one-row group are the same four
    // lanes. In a group with rows the console numbers a derivative-taking program's threads
    // two by two (measured on RDNA2), which `prologue` follows for even widths and heights.
    if em.compute_derivatives {
        check_derivative_group(compute_group(ex))?;
    }
    let mut hlsl = em.finish(false, &[], None)?;
    {
        let d = super::bvh_node::declarations(&hlsl);
        hlsl.insert_str(0, &d);
    }
    hlsl.insert_str(0, &em.unsupplied_line());
    hlsl.insert_str(0, &super::sampler_heap::unresolved_inputs(ex, em.packed.is_some(), &em.live));
    hlsl.insert_str(0, &format!("// entry-live registers (read before written): {}\n", em.live.join(" ")));
    Ok(Translated {
        hlsl,
        entry: "main",
        profile: "cs_6_6",
        needs_barycentrics: false,
        packed_dot_product: false,
        typed_int64_atomics: !em.wide_visibility_uavs.is_empty()
            || em.packed.as_ref().is_some_and(|p| !p.wide_images.is_empty()),
        required_wave_size: Some(32),
        portable_compute_group: None,
        ps_input_interp: InputInterp::default(),
        direct,
    })
}

pub(super) fn check_derivative_group([x, y, z]: [u32; 3]) -> Result<(), String> {
    if z == 1 && (y == 1 || (x % 2 == 0 && y % 2 == 0)) {
        Ok(())
    } else {
        Err("paired wave64: implicit derivatives".into())
    }
}

/// The group size that fills the lower half of one console wave and one host wave.
pub(super) const HALF_WAVE: u32 = 32;

pub(super) const INCOMPLETE_WAVE64: &str = "wave operation requires complete 64-lane compute waves";

/// Partial group sizes supported by the paired source emitter. Its lower
/// 32 guest lanes all start active.
pub(super) fn part_wave(threads: u32) -> bool {
    (HALF_WAVE..64).contains(&threads)
}

/// Whether the program keeps EXEC in two words, as only a 64-lane console wave does.
fn console_wave64(insns: &[Insn]) -> bool {
    let exec = |i: &&Insn| {
        i.mnemonic.starts_with("s_")
            && (i.mnemonic.contains("saveexec")
                || i.mnemonic.contains("wrexec")
                || i.dst.iter().chain(&i.src).any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi)))
    };
    let narrow_compare = |i: &Insn| {
        i.enc == Enc::Vop3
            && i.mnemonic.starts_with("v_cmp_")
            && matches!(i.dst.as_slice(), [Opnd::Sgpr(n)] if n & 1 != 0)
    };
    insns.iter().filter(exec).any(|i| i.mnemonic.ends_with("_b64"))
        && !insns.iter().filter(exec).any(|i| i.mnemonic.ends_with("_b32"))
        && !insns.iter().any(narrow_compare)
}

/// Whether the two-lane form can stand in for a one-lane-per-thread translation
/// refused for `reason`, on any host.
///
/// - A group of 32 to 63 threads is part of one 64-lane console wave. A
///   reduction over the whole wave reads the lanes that never start.
/// - A lane exchange inside a loop needs every thread to take the loop in step.
///   Here a 64-lane console wave already branches as one.
/// - A constant lane read in a non-uniform loop needs the same wave-local PC.
///   Scalars it spills to vector lanes are spilled once per wave.
///   Group barriers must remain unconditional and outside all backward spans.
pub(super) fn takes_over(ex: &ShaderExtract, reason: &str) -> bool {
    if ex.stage != Stage::Compute {
        return false;
    }
    let threads = compute_group(ex).into_iter().try_fold(1u32, u32::checked_mul).unwrap_or(0);
    match reason {
        INCOMPLETE_WAVE64 => part_wave(threads),
        "compute swizzle inside a loop" => threads != 0 && threads % 64 == 0 && console_wave64(&disassemble(&ex.isa)),
        _ if indexed_lane::read_in_nonuniform_loop(reason) => whole_wave_safe(ex, threads, false),
        _ if takes_over_row_scan(ex, threads, reason) => true,
        _ if unrecognized_shuffle(reason) => half_reduction_safe(ex, threads, reason),
        // A binary16 add rounds after each tree level. A float32 wave sum is
        // not equivalent; preserve the original adds and lane exchanges.
        _ if reason.starts_with("wave reduction at ") && reason.ends_with(": unsupported reduction op v_add_f16") => {
            whole_wave_safe(ex, threads, false)
        }
        _ => false,
    }
}

/// The per-thread shortcut could not prove the election or reduction. A paired
/// wave runs the original instructions with a single scalar PC and both EXEC words.
pub(super) fn takes_over_wave_control(ex: &ShaderExtract, threads: u32, reason: &str) -> bool {
    let election = reason.starts_with("unverified EXEC election at ");
    let reduction =
        reason.starts_with("wave reduction at ") && reason.ends_with(" may execute in divergent control flow");
    (election || reduction)
        && checked_wave64(ex, threads, false, |i| {
            i.mnemonic == "v_readlane_b32" || election && i.mnemonic == "s_ff1_i32_b64" && i.src == [Opnd::ExecLo]
        })
}

/// A single guest wave runs one scalar PC. Each of the 32 host threads owns
/// both its guest lanes. First-lane reads and branches on VCC see both halves.
pub(super) fn single_wave_control(ex: &ShaderExtract, threads: u32) -> bool {
    threads == 64
        && checked_wave64(ex, threads, false, |i| {
            matches!(i.mnemonic.as_str(), "s_cbranch_vccz" | "s_cbranch_vccnz")
                || i.mnemonic == "v_readfirstlane_b32"
                    && i.aux.sdwa.is_none()
                    && matches!((i.dst.as_slice(), i.src.as_slice()), ([Opnd::Sgpr(_)], [Opnd::Vgpr(_)]))
        })
}

/// A half-add tree may reach a shuffle refusal rather than an unsupported-op
/// refusal. Only the reported half-add instruction selects the exact paired
/// interpreter, with the same wave-width and group-barrier proof as before.
fn half_reduction_safe(ex: &ShaderExtract, threads: u32, reason: &str) -> bool {
    let Some(at) = reason
        .strip_prefix("wave reduction at 0x")
        .and_then(|tail| tail.split_once(':'))
        .and_then(|(hex, _)| usize::from_str_radix(hex, 16).ok())
    else {
        return false;
    };
    disassemble(&ex.isa).iter().any(|ins| {
        ins.offset == at
            && ins.enc == Enc::Vop2
            && ins.mnemonic == "v_add_f16"
            && matches!(ins.src.first(), Some(Opnd::Raw(233 | 234 | 250)))
    }) && whole_wave_safe(ex, threads, false)
}

/// No group rendezvous is needed for a paired wave's scalar lane reads. Do not
/// confuse that with a proof that arbitrary *group* barriers converge: require
/// each original barrier to be on the straight path, with no branch over it and
/// no back edge enclosing it. Keep partial waves, mixed widths, indirect PC
/// transfers and unproved read encodings on their existing refusal paths.
fn whole_wave_safe(ex: &ShaderExtract, threads: u32, split_exec: bool) -> bool {
    checked_wave64(ex, threads, split_exec, |i| i.mnemonic == "v_readlane_b32")
}

fn checked_wave64(ex: &ShaderExtract, threads: u32, split_exec: bool, read: impl Fn(&Insn) -> bool) -> bool {
    if threads == 0
        || threads > 1024
        || !threads.is_multiple_of(64)
        || ex.fspx_config.is_some_and(|cfg| cfg[4] == 0x100001)
    {
        return false;
    }
    let insns = disassemble(&ex.isa);
    if !(console_wave64(&insns) || split_exec && split_exec_wave64(&insns))
        || insns.last().is_none_or(|i| i.mnemonic != "s_endpgm")
        || insns.iter().any(|i| !i.is_complete())
    {
        return false;
    }
    for ins in &insns {
        if matches!(
            ins.mnemonic.as_str(),
            "s_setpc_b64"
                | "s_swappc_b64"
                | "s_call_b64"
                | "s_rfe_b64"
                | "s_cbranch_i_fork"
                | "s_cbranch_g_fork"
                | "s_join_b64"
        ) {
            return false;
        }
        if !matches!(ins.mnemonic.as_str(), "v_readlane_b32" | "v_writelane_b32") {
            continue;
        }
        // Neither looks at EXEC: a write reaches its lane from one scalar of the wave.
        if !lane_access(ins) {
            return false;
        }
    }
    insns.iter().any(read) && barriers_on_straight_path(&insns)
}

/// A single counted loop with its barrier immediately before the increment.
/// The constant initialization must dominate every entrance, and no edge may
/// skip the barrier to reach the update, comparison or latch.
fn uniform_barrier_loop(insns: &[Insn], latch: usize, head: usize) -> bool {
    let Some([barrier, add, cmp, branch]) = latch.checked_sub(3).and_then(|i| insns.get(i..=latch)) else {
        return false;
    };
    let [Opnd::Sgpr(counter)] = add.dst.as_slice() else { return false };
    if barrier.mnemonic != "s_barrier"
        || barrier.offset < head
        || branch.mnemonic != "s_cbranch_scc0"
        || cmp.mnemonic != "s_cmp_eq_u32"
        || !matches!(cmp.src.as_slice(), [reg, Opnd::ConstInt(1..=64)] if reg == &add.dst[0])
        || add.mnemonic != "s_add_i32"
        || add.src != [add.dst[0], Opnd::ConstInt(1)]
    {
        return false;
    }
    let before = insns.partition_point(|i| i.offset < head);
    let writes = |i: &Insn| crate::rdna2::clobbers_scalar(i, *counter);
    let Some(init) = insns[..before].iter().rposition(writes) else { return false };
    insns[init].mnemonic == "s_mov_b32"
        && insns[init].dst == add.dst
        && insns[init].src == [Opnd::ConstInt(0)]
        && !insns[init + 1..latch - 2].iter().any(writes)
        && insns.iter().enumerate().all(|(j, op)| {
            if op.enc != Enc::Sopp || Emitter::branch_cond(op.op).is_none() || j == latch {
                return true;
            }
            let target = branch_pc(op);
            j > init && target > op.pc() && !(barrier.pc() < target && target <= branch.pc())
        })
}

/// Every workgroup barrier must be reached by all guest waves. A vote over
/// one guest wave only proves convergence within that wave.
pub(super) fn barriers_on_straight_path(insns: &[Insn]) -> bool {
    if let Some(last) = insns.iter().rposition(|i| i.mnemonic == "s_barrier")
        && insns[..last].iter().any(|i| i.mnemonic == "s_endpgm")
    {
        return false;
    }
    let end = insns.last().map_or(0, |i| i.offset + i.dwords * 4);
    let offsets: BTreeSet<_> = insns.iter().map(|i| i.offset).chain([end]).collect();
    let barriers: Vec<_> = insns.iter().filter(|i| i.mnemonic == "s_barrier").map(|i| i.offset).collect();
    let mut loops = Vec::new();
    for (index, ins) in insns.iter().enumerate() {
        if ins.enc != Enc::Sopp || Emitter::branch_cond(ins.op).is_none() {
            continue;
        }
        let Ok(to) = usize::try_from(branch_pc(ins)) else {
            return false;
        };
        if !offsets.contains(&to) {
            return false;
        }
        if barriers
            .iter()
            .any(|&at| if to <= ins.offset { to <= at && at <= ins.offset } else { ins.offset < at && at < to })
            && !(to < ins.offset && uniform_barrier_loop(insns, index, to))
        {
            return false;
        }
        if to <= ins.offset {
            loops.push((to, ins.offset));
        }
    }
    // Interleaved loops require a block dispatcher. Its group-barrier schedule
    // is not established by the straight-path proof above. Without a barrier
    // there is no schedule: each console wave runs alone in its host wave.
    if barriers.is_empty() {
        return true;
    }
    loops.sort_unstable_by_key(|&(head, tail)| (head, std::cmp::Reverse(tail)));
    let mut stack = Vec::new();
    for (head, tail) in loops {
        while stack.last().is_some_and(|&end| end < head) {
            stack.pop();
        }
        if stack.last().is_some_and(|&end| tail > end) {
            return false;
        }
        stack.push(tail);
    }
    true
}

/// A wave64 compiler may set a mask with adjacent low/high word moves rather
/// than one b64 move. Both halves are explicit constants and no branch may
/// enter between them. This is not a wave32 save-EXEC, predicate or partial
/// mask calculation: all of those still make the width unproved here.
fn split_exec_wave64(insns: &[Insn]) -> bool {
    let touches = |i: &Insn| {
        i.mnemonic.starts_with("s_")
            && (i.mnemonic.contains("saveexec")
                || i.mnemonic.contains("wrexec")
                || i.dst.iter().chain(&i.src).any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi)))
    };
    if !insns.iter().any(|i| touches(i) && i.mnemonic.ends_with("_b64"))
        || insns.iter().any(|i| {
            i.enc == Enc::Vop3
                && i.mnemonic.starts_with("v_cmp_")
                && matches!(i.dst.as_slice(), [Opnd::Sgpr(n)] if n & 1 != 0)
        })
    {
        return false;
    }
    let entries: BTreeSet<_> =
        insns.iter().filter(|i| i.enc == Enc::Sopp && Emitter::branch_cond(i.op).is_some()).map(branch_pc).collect();
    let constant_move = |i: &Insn, destination: Opnd| {
        i.enc == Enc::Sop1
            && i.mnemonic == "s_mov_b32"
            && i.dst == [destination]
            && matches!(i.src.as_slice(), [Opnd::ConstInt(_) | Opnd::Literal(_)])
    };
    let mut paired = BTreeSet::new();
    for (index, low) in insns.iter().enumerate() {
        if constant_move(low, Opnd::ExecLo)
            && insns
                .get(index + 1)
                .is_some_and(|high| constant_move(high, Opnd::ExecHi) && !entries.contains(&(high.pc())))
        {
            paired.extend([index, index + 1]);
        }
    }
    insns.iter().enumerate().all(|(index, i)| !touches(i) || !i.mnemonic.ends_with("_b32") || paired.contains(&index))
}

fn unrecognized_shuffle(reason: &str) -> bool {
    reason.starts_with("wave reduction at ") && reason.ends_with(": unrecognized DPP reduction shuffle")
}

/// The one-lane path recognizes wave32 row scans, but not this wave64 form.
/// Do not replace it with a sum: run all four row-shift instructions, its mask
/// changes and later lane reads exactly in the existing paired interpreter.
pub(super) fn takes_over_row_scan(ex: &ShaderExtract, threads: u32, reason: &str) -> bool {
    if !unrecognized_shuffle(reason) {
        return false;
    }
    let insns = disassemble(&ex.isa);
    let rows = insns.windows(4).any(|ops| {
        ops.iter().zip([1, 2, 4, 8]).all(|(op, step)| {
            op.enc == Enc::Vop2
                && op.mnemonic == "v_add_nc_u32"
                && op.src.first() == Some(&Opnd::Raw(250))
                && op.raw.get(1).is_some_and(|control| (control >> 8) & 0x1ff == 0x110 + step)
        })
    });
    rows && whole_wave_safe(ex, threads, true)
}

/// A branch on a lane mask tests the whole console mask.
pub(super) fn branch_condition(op: u32) -> Option<&'static str> {
    Some(match op {
        6 => "(vcc_lo | vcc_hi) == 0u",
        7 => "(vcc_lo | vcc_hi) != 0u",
        8 => "(exec_lo | exec_hi) == 0u",
        9 => "(exec_lo | exec_hi) != 0u",
        _ => return None,
    })
}

/// The compute prologue: registers, the two lanes this thread runs, and the host group.
pub(super) fn prologue(em: &Emitter<'_>, header: &mut String, group_register: usize) {
    let [x, y, z] = compute_group(em.ex);
    let threads = x * y * z;
    // Part of a console wave is one whole host wave. Its upper lanes past the group start
    // inactive.
    let (host, upper) = if part_wave(threads) {
        match (1u32 << (threads - HALF_WAVE)) - 1 {
            0 => (HALF_WAVE, "0u".to_owned()),
            mask => (HALF_WAVE, format!("{mask:#x}u")),
        }
    } else {
        (threads / 2, "0xffffffffu".to_owned())
    };
    let _ = writeln!(header, "[WaveSize(32)]\n[numthreads({host}, 1, 1)]");
    let _ = writeln!(header, "void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {{");
    let _ = writeln!(
        header,
        "    uint exec_lo = 0xffffffffu, exec_hi = {upper}, vcc_lo = 0u, vcc_hi = 0u, scc = 0u, m0 = 0u, nul = 0u;"
    );
    em.heap_sampler_locals(header);
    // A register-relative move picks its register at run time, so such a program
    // keeps every vector register in one table.
    let table = em.insns.iter().any(relative_move);
    let mut names = Vec::new();
    for register in &em.regs {
        if is_vector_register(register) {
            if !table {
                names.push(format!("{register}__[2] = {{0u, 0u}}"));
            }
        } else if register == "tb_fp_mode" {
            names.push(format!("{register} = 0xc0u"));
        } else {
            names.push(format!("{register} = 0u"));
        }
    }
    let _ = writeln!(header, "    uint {};", names.join(", "));
    if table {
        let _ = writeln!(header, "    uint tb_v[256][2] = (uint[256][2])0;");
        for n in 0..256 {
            let _ = writeln!(header, "#define v{n}__ tb_v[{n}]");
        }
    }
    // Full subgroups follow the thread index, so each run of 32 threads is one wave.
    let _ = writeln!(header, "    uint tb_pair = WaveGetLaneIndex(), tb_first = (gtid.x / 32u) * 64u;");
    // A program that takes derivatives in a group with rows has its threads two by two:
    // lanes 4k to 4k+3 are the block k, left to right and then down.
    let blocks = em.compute_derivatives && y > 1;
    for lane in 0..2 {
        let flat = format!("(tb_first + tb_pair + {}u)", 32 * lane);
        if blocks {
            let across = x / 2;
            let _ = writeln!(
                header,
                "    v0__[{lane}] = 2u * (({flat} / 4u) % {across}u) + ({flat} & 1u); v1__[{lane}] = 2u * (({flat} / 4u) / {across}u) + (({flat} >> 1u) & 1u); v2__[{lane}] = 0u;"
            );
            continue;
        }
        let _ = writeln!(
            header,
            "    v0__[{lane}] = {flat} % {x}u; v1__[{lane}] = ({flat} / {x}u) % {y}u; v2__[{lane}] = {flat} / {}u;",
            x * y
        );
    }
    let g = group_register;
    let _ = writeln!(header, "    s{} = gid.x; s{} = gid.y; s{} = gid.z;", g, g + 1, g + 2);
}

/// `code` with each vector register replaced by the copy of it that lane `tb_h` holds.
fn lane_registers(code: &str) -> String {
    let mut out = String::with_capacity(code.len() + code.len() / 4);
    for line in code.lines() {
        let mut at = 0;
        // `identifiers` yields each name with the rest of its line.
        for (word, after) in identifiers(line) {
            let end = line.len() - after.len();
            out.push_str(&line[at..end]);
            if is_vector_register(word) {
                out.push_str("__[tb_h]");
            }
            at = end;
        }
        out.push_str(&line[at..]);
        out.push('\n');
    }
    out
}

fn relative_move(ins: &Insn) -> bool {
    matches!(ins.mnemonic.as_str(), "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32")
}

/// A move whose source, destination or both are the named register plus M0.
fn move_relative(em: &mut Emitter<'_>, ins: &Insn) -> Result<(), String> {
    let (Some(Opnd::Vgpr(to)), Some(Opnd::Vgpr(from))) = (ins.dst.first(), ins.src.first()) else {
        return Err("paired wave64: register-relative move with a non-VGPR operand".into());
    };
    let register =
        |n: u8, relative: bool| if relative { format!("tb_v[({n}u + m0) & 255u]") } else { format!("v{n}__") };
    let source = register(*from, ins.mnemonic != "v_movreld_b32");
    let destination = register(*to, ins.mnemonic != "v_movrels_b32");
    em.line("{");
    // Both lanes are read before either is written.
    for lane in 0..2u32 {
        em.line(&format!("uint tbr_{lane} = {source}[{lane}];"));
    }
    for lane in 0..2u32 {
        let active = lane_bit("exec_lo", "exec_hi", lane);
        em.line(&format!("if ({active} != 0u) {destination}[{lane}] = tbr_{lane};"));
    }
    em.line("}");
    Ok(())
}

fn is_vector_register(name: &str) -> bool {
    name.len() > 1 && name.starts_with('v') && name[1..].bytes().all(|b| b.is_ascii_digit())
}

fn per_lane(encoding: Enc) -> bool {
    matches!(
        encoding,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Ds
    )
}

/// Identifiers in a piece of emitted code, ignoring comment lines.
fn identifiers(code: &str) -> impl Iterator<Item = (&str, &str)> {
    code.lines().filter(|line| !line.trim_start().starts_with("//")).flat_map(|line| {
        let mut found = Vec::new();
        let bytes = line.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            if bytes[at].is_ascii_alphabetic() || bytes[at] == b'_' {
                let start = at;
                while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                    at += 1;
                }
                // A member such as `.x` or a literal suffix is not a register.
                if start == 0 || (bytes[start - 1] != b'.' && !bytes[start - 1].is_ascii_digit()) {
                    found.push((&line[start..at], &line[at..]));
                }
            } else if bytes[at].is_ascii_digit() {
                while at < bytes.len() && bytes[at].is_ascii_alphanumeric() {
                    at += 1;
                }
            } else {
                at += 1;
            }
        }
        found
    })
}

/// The two words of the lane mask a vector instruction writes through `operand`.
fn mask_words(operand: &Opnd) -> Option<[String; 2]> {
    match operand {
        Opnd::Sgpr(n) => Some([format!("s{n}"), format!("s{}", n + 1)]),
        Opnd::VccLo => Some(["vcc_lo".into(), "vcc_hi".into()]),
        Opnd::ExecLo => Some(["exec_lo".into(), "exec_hi".into()]),
        Opnd::Vgpr(_)
        | Opnd::VccHi
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_) => None,
    }
}

/// `true` in the bit of `word_lo`/`word_hi` belonging to console lane `lane` (an expression).
fn lane_bit(low: &str, high: &str, lane: u32) -> String {
    let word = if lane == 0 { low } else { high };
    format!("(({word} >> tb_pair) & 1u)")
}

fn first_lane(destination: &str) -> [String; 1] {
    [format!(
        "uint tb_leader = exec_lo != 0u ? firstbitlow(exec_lo) : (exec_hi != 0u ? 32u + firstbitlow(exec_hi) : 0u); {destination}"
    )]
}

/// Read vector register or scalar `source` of console lane `tb_leader` into `destination`.
fn read_lane(em: &mut Emitter<'_>, destination: &Opnd, source: &Opnd, leader: &str) -> Result<(), String> {
    // The destination field of a lane read numbers a scalar register.
    let destination = &match *destination {
        Opnd::Vgpr(n @ 0..=105) => Opnd::Sgpr(n),
        Opnd::Vgpr(106) => Opnd::VccLo,
        Opnd::Vgpr(107) => Opnd::VccHi,
        Opnd::Vgpr(124) => Opnd::M0,
        Opnd::Vgpr(126) => Opnd::ExecLo,
        Opnd::Vgpr(127) => Opnd::ExecHi,
        Opnd::Vgpr(n) => return Err(format!("paired wave64: lane read into scalar code {n}")),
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
    };
    em.touch(destination);
    em.touch(source);
    let to = name(destination)?;
    let value = match source {
        Opnd::Vgpr(n) => format!(
            "{to} = tb_leader < 32u ? WaveReadLaneAt(v{n}__[0], tb_leader) : WaveReadLaneAt(v{n}__[1], tb_leader - 32u);"
        ),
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
        | Opnd::Temp(_)) => format!("{to} = {};", r(other)?),
    };
    // A heap index read from a wave with no active lane becomes slot 0.
    let value = if leader.is_empty() && em.heap_index_reads.contains(&em.cur_idx) {
        format!("{value} if ((exec_lo | exec_hi) == 0u) {to} = 0u;")
    } else {
        value
    };
    let first =
        if leader.is_empty() { first_lane(&value)[0].clone() } else { format!("uint tb_leader = {leader}; {value}") };
    em.line(&format!("{{ {first} }}"));
    Ok(())
}

/// The temporary that stands for a source moved from another lane.
const MOVED: u16 = 60000;

/// Statements that set `{prefix}{lane}` to vector register `v{register}` as console lane
/// `partner` (an expression in `tb_from`) holds it. Both host reads run in every thread.
fn from_lane(register: u32, prefix: &str, lane: u32, partner: &str) -> [String; 3] {
    [
        format!("uint tb_from{lane} = {partner};"),
        format!(
            "uint tb_low{lane} = WaveReadLaneAt(v{register}__[0], tb_from{lane} & 31u), tb_high{lane} = WaveReadLaneAt(v{register}__[1], tb_from{lane} & 31u);"
        ),
        format!("uint {prefix}{lane} = tb_from{lane} < 32u ? tb_low{lane} : tb_high{lane};"),
    ]
}

/// Whether console lane `tb_from{lane}` is active.
fn source_active(lane: u32) -> String {
    format!("(((tb_from{lane} < 32u ? exec_lo : exec_hi) >> (tb_from{lane} & 31u)) & 1u) != 0u")
}

fn dpp8(em: &mut Emitter<'_>, ins: &Insn, fetch_inactive: bool) -> Result<Vec<String>, String> {
    if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) {
        return Err("paired wave64: DPP8 outside a short encoding".into());
    }
    let control = *ins.raw.get(1).ok_or("paired wave64: DPP8 without its control word")?;
    let (register, selectors) = (control & 0xff, control >> 8);
    em.regs.insert(format!("v{register}"));
    let mut lines = Vec::new();
    for lane in 0..2u32 {
        let me = format!("(tb_pair + {}u)", 32 * lane);
        let partner = format!("({me} & ~7u) | (({selectors:#x}u >> (3u * ({me} & 7u))) & 7u)");
        lines.extend(from_lane(register, "tbd_", lane, &partner));
        if !fetch_inactive {
            lines.push(format!("if (!({})) tbd_{lane} = 0u;", source_active(lane)));
        }
    }
    Ok(lines)
}

/// The sixteen-lane-row controls: which lane each lane reads, and which lanes write.
fn dpp16(em: &mut Emitter<'_>, ins: &Insn) -> Result<Vec<String>, String> {
    if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2) {
        return Err("paired wave64: DPP16 outside a short arithmetic encoding".into());
    }
    let control = *ins.raw.get(1).ok_or("paired wave64: DPP16 without its control word")?;
    let (register, select) = (control & 0xff, (control >> 8) & 0x1ff);
    let (fetch_inactive, zero_invalid) = (control & (1 << 18) != 0, control & (1 << 19) != 0);
    let (banks, rows) = ((control >> 24) & 0xf, control >> 28);
    if control & 0x00f0_0000 != 0 {
        return Err("paired wave64: DPP16 source modifiers".into());
    }
    em.regs.insert(format!("v{register}"));
    let mut lines = Vec::new();
    for lane in 0..2u32 {
        let me = format!("(tb_pair + {}u)", 32 * lane);
        let count = select & 15;
        // (the lane read, whether it lies inside the row)
        let (partner, inside) = match select {
            0..=0xff => (format!("({me} & ~3u) | (({select:#x}u >> (2u * ({me} & 3u))) & 3u)"), "true".to_string()),
            0x101..=0x10f => (format!("({me} + {count}u) & 63u"), format!("({me} & 15u) + {count}u < 16u")),
            0x111..=0x11f => (format!("({me} - {count}u) & 63u"), format!("({me} & 15u) >= {count}u")),
            0x121..=0x12f => (format!("({me} & ~15u) | (({me} - {count}u) & 15u)"), "true".to_string()),
            0x140 => (format!("({me} & ~15u) | (15u - ({me} & 15u))"), "true".to_string()),
            0x141 => (format!("({me} & ~7u) | (7u - ({me} & 7u))"), "true".to_string()),
            0x150..=0x15f => (format!("({me} & ~15u) | {count}u"), "true".to_string()),
            0x160..=0x16f => (format!("{me} ^ {count}u"), "true".to_string()),
            _ => return Err(format!("paired wave64: DPP16 control {select:#x}")),
        };
        lines.extend(from_lane(register, "tbd_", lane, &partner));
        let valid =
            if fetch_inactive { format!("({inside})") } else { format!("({inside}) && {}", source_active(lane)) };
        lines.push(format!("bool tbo_{lane} = {valid};"));
        lines.push(format!("if (!tbo_{lane}) tbd_{lane} = 0u;"));
        let enabled = format!("((({rows}u >> ({me} >> 4)) & ({banks}u >> ({me} & 3u))) & 1u)");
        let writes = if zero_invalid { enabled } else { format!("({enabled} & (tbo_{lane} ? 1u : 0u))") };
        lines.push(format!("uint tbw_{lane} = {writes};"));
    }
    Ok(lines)
}

/// Rows of sixteen lanes exchange values, within a row or with the neighbouring one.
fn permlane(em: &mut Emitter<'_>, ins: &Insn) -> Result<(), String> {
    // OP_SEL[0] fetches from inactive lanes and OP_SEL[1] zeroes what an inactive lane
    // would have supplied. OP_SEL[3] is set by the console compiler and selects nothing
    // here; LLVM reads the same words as `op_sel:[1,0]`.
    let flags = (ins.raw[0] >> 11) & 0xf;
    if flags & 4 != 0 || ins.aux.mask != 0 || ins.aux.imm != 0 || ins.aux.imm2 != 0 {
        return Err("paired wave64: permlane modifiers".into());
    }
    let (fetch_inactive, zero_inactive) = (flags & 1 != 0, flags & 2 != 0);
    let (Some(Opnd::Vgpr(to)), Some(Opnd::Vgpr(from))) = (ins.dst.first(), ins.src.first()) else {
        return Err("paired wave64: permlane operands".into());
    };
    let (low, high) = (r(&ins.src[1])?, r(&ins.src[2])?);
    let across = if ins.mnemonic == "v_permlanex16_b32" { " ^ 16u" } else { "" };
    em.line("{");
    for lane in 0..2u32 {
        let me = format!("(tb_pair + {}u)", 32 * lane);
        let selector = format!("((({me} & 8u) != 0u ? {high} : {low}) >> (4u * ({me} & 7u))) & 15u");
        let partner = format!("(({me} & ~15u){across}) | ({selector})");
        for line in from_lane(u32::from(*from), "tbp_", lane, &partner) {
            em.line(&line);
        }
    }
    // Both lanes are read before either is written. An inactive source supplies its
    // value, zero, or nothing, in which case the destination keeps what it had.
    for lane in 0..2u32 {
        let active = lane_bit("exec_lo", "exec_hi", lane);
        let source = source_active(lane);
        em.line(&if fetch_inactive {
            format!("if ({active} != 0u) v{to}__[{lane}] = tbp_{lane};")
        } else if zero_inactive {
            format!("if ({active} != 0u) v{to}__[{lane}] = {source} ? tbp_{lane} : 0u;")
        } else {
            format!("if ({active} != 0u && {source}) v{to}__[{lane}] = tbp_{lane};")
        });
    }
    em.line("}");
    Ok(())
}

/// Permute lanes within each quad (QDMode) or within each 32-lane half-wave.
fn ds_swizzle(em: &mut Emitter<'_>, ins: &Insn) -> Result<(), String> {
    let mode = crate::rdna2::low_word(ins.aux.imm);
    let quad = mode & 0x8000 != 0;
    if ins.raw[0] & 0x3_0000 != 0 || (quad && mode & 0xff00 != 0x8000) {
        return Err("unsupported compute DS swizzle encoding".into());
    }
    let (Some(Opnd::Vgpr(to)), Some(Opnd::Vgpr(from))) = (ins.dst.first(), ins.src.first()) else {
        return Err("paired wave64: ds_swizzle operands".into());
    };
    em.line("{");
    for lane in 0..2u32 {
        let me = format!("(tb_pair + {}u)", 32 * lane);
        let partner = if quad {
            format!("({me} & ~3u) | (({:#x}u >> (2u * ({me} & 3u))) & 3u)", mode & 255)
        } else {
            format!("({me} & ~31u) | ((({me} & {}u) | {}u) ^ {}u)", mode & 31, (mode >> 5) & 31, (mode >> 10) & 31)
        };
        for line in from_lane(u32::from(*from), "tbs_", lane, &partner) {
            em.line(&line);
        }
        em.line(&format!("if (!({})) tbs_{lane} = 0u;", source_active(lane)));
    }
    // Both lanes are read before either is written.
    for lane in 0..2u32 {
        let active = lane_bit("exec_lo", "exec_hi", lane);
        em.line(&format!("if ({active} != 0u) v{to}__[{lane}] = tbs_{lane};"));
    }
    em.line("}");
    Ok(())
}

pub(super) fn emit(em: &mut Emitter<'_>, idx: usize, ins: &Insn, is_ps: bool, br: Option<usize>) -> Result<(), String> {
    let m = ins.mnemonic.as_str();
    if !per_lane(ins.enc) {
        let start = em.body.len();
        em.emit_insn_body(idx, ins, is_ps, br)?;
        if identifiers(&em.body[start..]).any(|(word, _)| word.starts_with("Wave") || word.starts_with("Quad")) {
            return Err(format!("paired wave64: unhandled wave operation in scalar instruction {m}"));
        }
        return Ok(());
    }
    if em.bsel.contains_key(&idx) {
        // One guarded copy per descriptor the instruction may name, chosen by a scalar
        // every lane shares. Each copy comes back here and is expanded for its lanes.
        return em.emit_insn_body(idx, ins, is_ps, br);
    }
    if em.emit_isa_comments {
        em.line(&format!("// {:#06x} {m}", ins.offset));
    }
    em.cur_idx = idx;
    if !matches!(m, "v_readfirstlane_b32" | "v_readlane_b32") {
        for operand in ins.src.iter().chain(&ins.dst) {
            em.touch(operand);
        }
    }
    let destination = ins.dst.first();
    match m {
        "v_readfirstlane_b32" => {
            return read_lane(em, destination.ok_or("no destination")?, &ins.src[0], "");
        }
        "v_readlane_b32" => {
            let lane = format!("({}) & 63u", r(&ins.src[1])?);
            return read_lane(em, destination.ok_or("no destination")?, &ins.src[0], &lane);
        }
        "v_writelane_b32" => {
            let Some(Opnd::Vgpr(n)) = destination else { return Err("paired wave64: writelane destination".into()) };
            let (value, lane) = (r(&ins.src[0])?, r(&ins.src[1])?);
            em.line(&format!("if ((({lane}) & 63u) == tb_pair) v{n}__[0] = {value};"));
            em.line(&format!("if ((({lane}) & 63u) == tb_pair + 32u) v{n}__[1] = {value};"));
            return Ok(());
        }
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
            // The first source is a whole mask word, not this lane's bit.
            let Some(Opnd::Vgpr(n)) = destination else { return Err("paired wave64: mbcnt destination".into()) };
            let mask = r(&ins.src[0])?;
            for lane in 0..2u32 {
                let add = match &ins.src[1] {
                    Opnd::Vgpr(a) => format!("v{a}__[{lane}]"),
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
                    | Opnd::Temp(_)) => r(other)?,
                };
                let below = match (m.ends_with("lo_u32_b32"), lane) {
                    (true, 0) => "((1u << tb_pair) - 1u)",
                    (true, _) => "0xffffffffu",
                    (false, 0) => "0u",
                    (false, _) => "((1u << tb_pair) - 1u)",
                };
                let active = lane_bit("exec_lo", "exec_hi", lane);
                em.line(&format!("if ({active} != 0u) v{n}__[{lane}] = {add} + countbits(({mask}) & {below});"));
            }
            return Ok(());
        }
        _ => {}
    }
    if matches!(m, "v_permlane16_b32" | "v_permlanex16_b32") {
        return permlane(em, ins);
    }
    if m == "ds_swizzle_b32" {
        return ds_swizzle(em, ins);
    }
    if relative_move(ins) {
        return move_relative(em, ins);
    }
    // A DPP8 first source reads a neighbour within the lane's group of eight.
    let (mut moved, mut gated) = (None, false);
    match ins.src.first() {
        Some(&Opnd::Raw(code @ (233 | 234))) => moved = Some(dpp8(em, ins, code == 234)?),
        Some(&Opnd::Raw(250)) => (moved, gated) = (Some(dpp16(em, ins)?), true),
        _ => {}
    }
    let mut ins = ins.clone();
    if moved.is_some() {
        ins.src[0] = Opnd::Temp(MOVED);
    }
    let ins = &ins;
    if m.contains("permlane")
        || m.contains("swizzle")
        || m.starts_with("tb_")
        || m.starts_with("ds_append")
        || m.starts_with("ds_consume")
        || m.starts_with("ds_ordered")
    {
        return Err(format!("paired wave64: cross-lane instruction {m}"));
    }

    let start = em.body.len();
    em.emit_insn_body(idx, ins, is_ps, br)?;
    // The instruction is named once, above; each lane's copy carries code only.
    let code: String = em
        .body
        .split_off(start)
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .flat_map(|line| [line, "\n"])
        .collect();
    if let Some((word, _)) = identifiers(&code).find(|(word, _)| {
        word.starts_with("Wave")
            || word.starts_with("Quad")
            || word.starts_with("tb_lane")
            || word.starts_with("tb_swizzle")
    }) {
        return Err(format!("paired wave64: {m} needs {word}"));
    }
    // RDNA2's `v_cmpx` writes EXEC only. The decoder still names VCC as the
    // compare's destination, and rebuilding it would clear the VCC bits of
    // every lane the compare left out.
    let mut written: Vec<[String; 2]> =
        if m.starts_with("v_cmpx_") { Vec::new() } else { ins.dst.iter().filter_map(mask_words).collect() };
    // `v_cmpx` and the two-operand carry forms name their mask destination only in the opcode.
    let implied = if m.starts_with("v_cmpx_") {
        Some(Opnd::ExecLo)
    } else if ins.enc == Enc::Vop2 && (m.contains("_co_") || m.ends_with("_co_u32")) {
        Some(Opnd::VccLo)
    } else {
        None
    };
    // Three-operand carry and 64-bit multiply-add keep their mask destination in the first word.
    let carries = m.contains("_co_") || m.ends_with("_co_u32") || matches!(m, "v_mad_u64_u32" | "v_mad_i64_i32");
    let scalar = if ins.enc == Enc::Vop3 && carries {
        match (ins.raw[0] >> 8) & 0x7f {
            c @ 0..=105 => Some(Opnd::Sgpr(u8::try_from(c).expect("0..=105"))),
            106 => Some(Opnd::VccLo),
            _ => None,
        }
    } else {
        None
    };
    if let Some(words) = scalar.as_ref().and_then(mask_words)
        && !written.contains(&words)
    {
        written.push(words);
    }
    if let Some(words) = implied.as_ref().and_then(mask_words)
        && !written.contains(&words)
    {
        written.push(words);
    }
    let mut read: Vec<[String; 2]> = vec![["vcc_lo".into(), "vcc_hi".into()], ["exec_lo".into(), "exec_hi".into()]];
    // Only a select, a carry-in and v_div_fmas read VCC as a mask: elsewhere it is a scalar value.
    let selects = m.starts_with("v_cndmask") || m.contains("_co_ci_");
    let values = || ins.src.iter().enumerate().filter(|&(index, _)| !selects || index != 2).map(|(_, operand)| operand);
    if values().any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi)) {
        return Err(format!("paired wave64: {m} reads EXEC as a value"));
    }
    if values().any(|o| matches!(o, Opnd::VccLo | Opnd::VccHi)) {
        let implicit = m.starts_with("v_div_fmas") || (selects && ins.src.get(2).is_none_or(|o| *o == Opnd::VccLo));
        if implicit {
            return Err(format!("paired wave64: {m} reads VCC as a mask and as a value"));
        }
        read.remove(0);
    }
    if selects
        && let Some(Opnd::Sgpr(mask)) = ins.src.get(2)
        && values().any(|o| matches!(o, Opnd::Sgpr(n) if *n == *mask || *n == *mask + 1))
    {
        return Err(format!("paired wave64: {m} reads s{mask} as a mask and as a value"));
    }
    if selects
        && let Some(words) = ins.src.get(2).and_then(mask_words)
        && !read.contains(&words)
    {
        read.push(words);
    }
    // Every scalar the code assigns must be a mask this instruction is known to write.
    for (word, after) in identifiers(&code) {
        let scalar = word == "vcc_lo"
            || word == "vcc_hi"
            || word == "exec_lo"
            || word == "exec_hi"
            || (word.len() > 1 && word.starts_with('s') && word[1..].bytes().all(|b| b.is_ascii_digit()));
        let after = after.trim_start();
        if scalar
            && after.starts_with('=')
            && !after.starts_with("==")
            && !written.iter().any(|w| w.iter().any(|n| n == word))
        {
            return Err(format!("paired wave64: {m} writes {word} outside a known mask"));
        }
    }
    let used: BTreeSet<&str> = identifiers(&code).map(|(word, _)| word).collect();
    if used.is_empty() && written.is_empty() {
        return Ok(());
    }
    // A lane needs its bit of a mask only if the code names the mask.
    let mut shadowed: Vec<[String; 2]> =
        read.iter().filter(|w| w.iter().any(|n| used.contains(n.as_str()))).cloned().collect();
    for words in &written {
        if !shadowed.contains(words) {
            shadowed.push(words.clone());
        }
    }
    // A written mask's registers can also be a scalar source, as in `s[0:1] = s0 < v1`.
    // Each lane's mask then starts from the value the instruction reads, not clear; a lane
    // that is not active keeps to zero when the mask is rebuilt.
    let sourced: Vec<&[String; 2]> = written
        .iter()
        .filter(|words| !read.contains(words))
        .filter(|words| {
            identifiers(&code).any(|(word, after)| {
                let after = after.trim_start();
                words.iter().any(|name| name == word) && (!after.starts_with('=') || after.starts_with("=="))
            })
        })
        .collect();
    let exec = ["exec_lo".to_string(), "exec_hi".to_string()];
    em.line("{");
    for [low, high] in &sourced {
        em.line(&format!("uint tbs_{low} = {low}, tbs_{high} = {high};"));
    }
    if let Some(reads) = &moved {
        for line in reads {
            em.line(line);
        }
    }
    for words @ [low, high] in &shadowed {
        // A mask the instruction only writes starts clear and needs no copy.
        if read.contains(words) {
            em.line(&format!("uint tbx_{low}[2] = {{{low}, {high}}};"));
        }
    }
    if !written.is_empty() && !shadowed.contains(&exec) {
        // Rebuilt masks keep to the lanes that were active.
        em.line("uint tbx_exec_lo[2] = {exec_lo, exec_hi};");
    }
    for [low, _] in &written {
        em.line(&format!("bool tbm_{low}[2] = {{false, false}};"));
    }
    // The code is written once and expanded for each lane the thread holds, on that
    // lane's registers. A loop over the lanes costs DXC far more than two copies do.
    let mut lane = String::new();
    for words @ [low, high] in &shadowed {
        // A mask the instruction only writes starts clear in every lane, unless it is also a source.
        let bit = format!("(tbx_{low}[tb_h] >> tb_pair) & 1u");
        let (clear, clear_high) = if sourced.contains(&words) {
            (format!("tbs_{low}"), format!("tbs_{high}"))
        } else {
            ("0u".into(), "0u".into())
        };
        let value = if gated && low == "exec_lo" {
            format!("{bit} & (tb_h == 0u ? tbw_0 : tbw_1)")
        } else if read.contains(words) {
            bit
        } else {
            clear
        };
        // The upper word of a lane's own mask is zero; declare it only for code that names it.
        if written.contains(words) || used.contains(high.as_str()) {
            let _ = writeln!(lane, "    uint {low} = {value}, {high} = {clear_high};");
        } else {
            let _ = writeln!(lane, "    uint {low} = {value};");
        }
    }
    if moved.is_some() {
        let _ = writeln!(lane, "    uint {} = tb_h == 0u ? tbd_0 : tbd_1;", name(&Opnd::Temp(MOVED))?);
    }
    for vector in used.iter().filter(|w| is_vector_register(w)) {
        em.regs.insert((*vector).to_string());
    }
    lane.push_str(&lane_registers(&code));
    for [low, _] in &written {
        let _ = writeln!(lane, "    tbm_{low}[tb_h] = ({low} & 1u) != 0u;");
    }
    if lane.lines().any(|line| line.trim_start().starts_with('#')) {
        // A directive cannot sit inside a macro.
        for index in 0..2 {
            em.line(&format!("{{ const uint tb_h = {index}u;"));
            em.body.push_str(&lane);
            em.line("}");
        }
    } else {
        // A name of its own for each copy, so none needs undefining. An instruction can
        // be written more than once, for each descriptor it may name. `TB_P` marks code
        // that only computes on the lane's own registers, which `paired_runs` may merge.
        let pure = matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
            && written.is_empty()
            && sourced.is_empty()
            && moved.is_none()
            && super::paired_runs::guarded(&lane);
        let prefix = if pure { "TB_P" } else { "TB_L" };
        let idx = em.tmp;
        em.tmp += 1;
        em.line(&format!("#define {prefix}{idx}(tb_h) {{ \\"));
        for line in lane.lines() {
            em.body.push_str(line);
            em.body.push_str(" \\\n");
        }
        em.line("}");
        em.line(&format!("{prefix}{idx}(0u) {prefix}{idx}(1u)"));
    }
    for [low, high] in &written {
        // Inactive lanes write zero. A compare into EXEC already includes the old mask.
        let (a, b) = (format!("WaveActiveBallot(tbm_{low}[0]).x"), format!("WaveActiveBallot(tbm_{low}[1]).x"));
        em.line(&format!("{low} = {a} & tbx_exec_lo[0]; {high} = {b} & tbx_exec_lo[1];"));
    }
    em.line("}");
    Ok(())
}
