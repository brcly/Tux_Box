//! Materialize the standalone vertex-fetch ABI from input-assembler attributes.
use super::*;

pub(super) fn fetch(
    l: &mut Lowering,
    block: usize,
    inputs: &[Element],
    loads: &mut HashMap<Value, u128>,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<(), String> {
    let ex = l.em.ex;
    let ins = &l.em.insns[l.current];
    let merged = defined.get(&Reg::S(12)) == Some(&Defined::Export(MergedValue::FetchLo))
        && defined.get(&Reg::S(13)) == Some(&Defined::Export(MergedValue::FetchHighByte))
        && ins.raw == [0xbe8c_210c];
    let ordinary = ins.raw == [0xbe84_2104]
        && l.em.insns[..l.current]
            .iter()
            .all(|i| matches!(i.mnemonic.as_str(), "v_nop" | "s_nop" | "s_inst_prefetch" | "s_waitcnt"));
    if ex.stage != Stage::Vertex || !(ordinary || merged) || !ex.input_sig.iter().any(|e| e.sysval == 0) {
        return Err("direct: unresolved raster subroutine call".into());
    }
    let mut first = if merged { 9u8 } else { 4u8 };
    for reg in crate::hlsl::distinct_regs(ex.input_sig.iter().filter(|e| e.sysval == 0)) {
        if !ex.input_sig.iter().any(|e| e.sysval == 0 && e.register == reg && e.rw_mask != 0) {
            continue;
        }
        for channel in 0..4u8 {
            let Some((id, col)) = sig_lookup(&ex.input_sig, reg, usize::from(channel)) else { continue };
            if ex.input_sig[id].sysval != 0 {
                continue;
            }
            let v = l.raster_input(
                block,
                id.try_into().expect("signature ID"),
                col.try_into().expect("component"),
                &inputs[id],
                loads,
            );
            let reg = Reg::V(first + channel);
            l.body.write(reg, block, v);
            defined.insert(reg, Defined::Word);
        }
        first += 4;
    }
    // The return address has no corresponding guest address in the host draw.
    let pc = if merged { 12 } else { 4 };
    defined.remove(&Reg::S(pc));
    defined.remove(&Reg::S(pc + 1));
    Ok(())
}

/// Guest addresses and wave-local indices can identify the current vertex's
/// record. None is an ordinary scalar value in the host vertex shader.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MergedValue {
    WaveInfo,
    WaveId,
    WaveBase,
    LowCount,
    Lane,
    Record,
    FetchLo,
    FetchHi,
    FetchHighByte,
    NextLo,
    NextHi,
}

pub(super) fn entry(defs: &mut BTreeMap<Reg, Defined>) -> Result<(), String> {
    use MergedValue::{FetchHi, FetchLo, NextHi, NextLo, WaveInfo};
    for (sgpr, v) in [(3, WaveInfo), (6, NextLo), (7, NextHi), (12, FetchLo), (13, FetchHi)] {
        if defs.insert(Reg::S(sgpr), Defined::Export(v)).is_some() {
            return Err("direct: vertex user data overlaps the merged system registers".into());
        }
    }
    Ok(())
}

pub(super) fn finish(l: &Lowering, ins: &Insn, defs: &BTreeMap<Reg, Defined>) -> Result<(), String> {
    if let [Opnd::Sgpr(r @ 0..=104)] = ins.src.as_slice()
        && r % 2 == 0
        && defs.get(&Reg::S(*r)) == Some(&Defined::Export(MergedValue::NextLo))
        && defs.get(&Reg::S(r + 1)) == Some(&Defined::Export(MergedValue::NextHi))
        && l.em.insns[l.current + 1..].first().is_some_and(|op| op.mnemonic == "s_endpgm")
    {
        return Ok(());
    }
    Err("direct: unverified merged vertex return address".into())
}

pub(super) fn merged_instruction(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    outputs: &[Element],
    defs: &mut BTreeMap<Reg, Defined>,
) -> Result<bool, String> {
    use MergedValue::{FetchHi, FetchHighByte, Lane, LowCount, NextHi, NextLo, Record, WaveBase, WaveId, WaveInfo};
    let origin = |op: &Opnd| l.reg(op).ok().and_then(|r| defs.get(&r)).copied();
    let stride = u32::try_from(scalar_count(outputs).next_multiple_of(4) * 4).expect("vertex signature stride");
    if ins.mnemonic == "s_barrier" {
        return Ok(true);
    }
    if ins.enc == Enc::Exp || ins.mnemonic == "s_branch" || branch::conditional(ins) {
        return Err("direct: unverified merged vertex control flow or export".into());
    }
    if ins.enc == Enc::Ds {
        store(l, block, ins, outputs, stride, defs)?;
        return Ok(true);
    }
    if ins.enc == Enc::Smem
        && (8..=12).contains(&ins.op)
        && let Some([Res::Buf(slot, uav)]) = l.em.res.get(&l.current).map(Vec::as_slice)
        && !l.em.reflected_strides.contains(&(*uav, *slot))
    {
        return Err("direct: merged vertex structured buffer has no verified stride".into());
    }
    if ins.enc == Enc::Smem && ins.op <= 4 {
        let Some(Defined::Table(table)) = ins.src.first().and_then(origin) else {
            return Err("direct: merged vertex load has no descriptor table".into());
        };
        let offset = u32::try_from(ins.aux.imm).map_err(|_| "direct: invalid merged vertex descriptor offset")?;
        if l.em.fssm_descriptor(table, offset, 32).is_none() {
            return Err("direct: unverified merged vertex table descriptor".into());
        }
        l.em.table_binding_space(table, offset, 32)?;
    }
    let [dst] = ins.dst.as_slice() else { return Ok(false) };
    let value = match (ins.mnemonic.as_str(), ins.src.as_slice()) {
        ("s_mov_b64", [Opnd::Sgpr(src @ 0..=104)])
            if src % 2 == 0
                && origin(&Opnd::Sgpr(*src)) == Some(Defined::Export(NextLo))
                && origin(&Opnd::Sgpr(src + 1)) == Some(Defined::Export(NextHi)) =>
        {
            let Opnd::Sgpr(d @ 0..=104) = dst else { return Err("direct: invalid vertex return address copy".into()) };
            if d % 2 != 0 {
                return Err("direct: unaligned vertex return address copy".into());
            }
            defs.insert(Reg::S(d + 1), Defined::Export(NextHi));
            NextLo
        }
        ("s_mov_b32", [src]) if origin(src) == Some(Defined::Export(FetchHi)) => FetchHi,
        ("s_and_b32", [src, Opnd::Literal(255)]) if origin(src) == Some(Defined::Export(FetchHi)) => FetchHighByte,
        ("s_bfe_u32", [src, Opnd::Literal(0x40018)]) if origin(src) == Some(Defined::Export(WaveInfo)) => WaveId,
        ("s_lshl_b32", [src, Opnd::ConstInt(shift)])
            if origin(src) == Some(Defined::Export(WaveId))
                && (0..32).contains(shift)
                && (1u32 << shift) == stride * 64 =>
        {
            WaveBase
        }
        ("v_mbcnt_lo_u32_b32", [Opnd::ConstInt(-1), Opnd::ConstInt(0), ..]) if ins.aux.mask == 0 => LowCount,
        ("v_mbcnt_hi_u32_b32", [Opnd::ConstInt(-1), src, ..])
            if ins.aux.mask == 0 && origin(src) == Some(Defined::Export(LowCount)) =>
        {
            Lane
        }
        ("v_mad_u32_u24", [lane, Opnd::ConstInt(size), base])
            if ins.aux.mask == 0
                && u32::try_from(*size) == Ok(stride)
                && origin(lane) == Some(Defined::Export(Lane))
                && origin(base) == Some(Defined::Export(WaveBase)) =>
        {
            Record
        }
        _ => return Ok(false),
    };
    if !matches!(dst, Opnd::Sgpr(_) | Opnd::Vgpr(_)) {
        return Err("direct: invalid merged vertex address destination".into());
    }
    defs.insert(l.reg(dst)?, Defined::Export(value));
    Ok(true)
}

fn store(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    outputs: &[Element],
    stride: u32,
    defs: &mut BTreeMap<Reg, Defined>,
) -> Result<(), String> {
    let pair = match ins.mnemonic.as_str() {
        "ds_write_b64" => false,
        "ds_write2_b64" => true,
        _ => return Err("direct: unsupported merged vertex LDS operation".into()),
    };
    let [base, a, b] = ins.src.as_slice() else { return Err("direct: malformed vertex record store".into()) };
    if ins.raw[0] & (1 << 17) != 0 || defs.get(&l.reg(base)?) != Some(&Defined::Export(MergedValue::Record)) {
        return Err("direct: unresolved vertex record address".into());
    }
    let offsets = ins.raw[0] & 0xffff;
    let fields =
        if pair { [Some((a, (offsets & 255) * 8)), Some((b, (offsets >> 8) * 8))] } else { [Some((a, offsets)), None] };
    for (src, byte) in fields.into_iter().flatten() {
        let Opnd::Vgpr(v @ 0..=254) = src else { return Err("direct: invalid vertex record source pair".into()) };
        if byte % 4 != 0 || byte + 8 > stride {
            return Err("direct: vertex store outside its LDS record".into());
        }
        for k in 0..2u8 {
            let word = byte / 4 + u32::from(k);
            if let Some((row, col)) = record_field(outputs, word) {
                let src = Opnd::Vgpr(v + k);
                l.check_raster_operand(&src, defs)?;
                let value = l.read(block, &src)?;
                l.capture_output(block, row, usize::from(col), value, defs);
            }
        }
    }
    Ok(())
}

/// At full vertex EXEC, lane-local operations on uniform inputs stay uniform.
/// Track those words separately from per-vertex data and symbolic lane masks.
pub(super) fn uniform_instruction(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<bool, String> {
    let uniform_source = |op: &Opnd| match op {
        Opnd::Vgpr(n) => defined.get(&Reg::V(*n)) == Some(&Defined::WaveUniform),
        Opnd::Sgpr(n) => defined.get(&Reg::S(*n)) == Some(&Defined::Word),
        Opnd::Literal(_) | Opnd::ConstF32(_) | Opnd::ConstInt(_) => true,
        Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecLo
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::Raw(_)
        | Opnd::Temp(_) => false,
    };
    let pair = |n: u8| {
        if n > 104 || !n.is_multiple_of(2) {
            return None;
        }
        let &Defined::VertexPredicate { word: 0, uniform } = defined.get(&Reg::S(n))? else { return None };
        (defined.get(&Reg::S(n + 1)) == Some(&Defined::VertexPredicate { word: 1, uniform })).then_some(uniform)
    };
    match (ins.mnemonic.as_str(), ins.dst.as_slice(), ins.src.as_slice()) {
        (_, [Opnd::Vgpr(dst)], _) if uniform_alu_sources(ins).is_some_and(|mut src| src.all(uniform_source)) => {
            l.raster_alu(block, ins, defined)?;
            defined.insert(Reg::V(*dst), Defined::WaveUniform);
        }
        ("v_readfirstlane_b32", [Opnd::Sgpr(dst)], [Opnd::Vgpr(src)])
            if ins.enc == Enc::Vop1
                && ins.aux.sdwa.is_none()
                && defined.get(&Reg::V(*src)) == Some(&Defined::WaveUniform) =>
        {
            let value = l.body.read(Reg::V(*src), block);
            l.body.write(Reg::S(*dst), block, value);
            defined.insert(Reg::S(*dst), Defined::Word);
        }
        (m, [dest @ (Opnd::Sgpr(_) | Opnd::VccLo)], [a, b, ..])
            if matches!(ins.enc, Enc::Vop3 | Enc::Vopc)
                && ins.aux.sdwa.is_none()
                && !l.em.one_word_vector_mask()
                && m.starts_with("v_cmp_")
                && m.ends_with("32") =>
        {
            if let Opnd::Sgpr(n) = *dest
                && (n > 104 || !n.is_multiple_of(2))
            {
                return Err("direct: invalid vertex mask pair".into());
            }
            for op in [a, b] {
                l.check_raster_operand(op, defined)?;
            }
            let uniform = uniform_source(a) && uniform_source(b);
            l.instruction(l.current, block)?;
            defined.insert(l.reg(dest)?, Defined::VertexPredicate { word: 0, uniform });
            if let Opnd::Sgpr(n) = *dest {
                defined.insert(Reg::S(n + 1), Defined::VertexPredicate { word: 1, uniform });
            }
        }
        ("s_mov_b64", [Opnd::Sgpr(n @ 0..=104)], [Opnd::ExecLo]) if n.is_multiple_of(2) => {
            defined.insert(Reg::S(*n), Defined::VertexExec(0));
            defined.insert(Reg::S(n + 1), Defined::VertexExec(1));
        }
        ("s_cselect_b64", [Opnd::Sgpr(n @ 0..=104)], [Opnd::ExecLo, Opnd::ConstInt(0)]) if n.is_multiple_of(2) => {
            let value = l.body.read(Reg::Scc, block);
            l.body.write(Reg::S(*n), block, value);
            defined.insert(Reg::S(*n), Defined::VertexPredicate { word: 0, uniform: true });
            defined.insert(Reg::S(n + 1), Defined::VertexPredicate { word: 1, uniform: true });
        }
        (
            m @ ("s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64"),
            [dst @ (Opnd::VccLo | Opnd::Sgpr(_))],
            [a, b],
        ) => {
            if let Opnd::Sgpr(n) = *dst
                && (n > 104 || !n.is_multiple_of(2))
            {
                return Ok(false);
            }
            // At full vertex EXEC a saved EXEC bit is one. For a predicate,
            // only its bit for this vertex participates in the operation.
            let mask = |l: &mut Lowering, op: &Opnd| match *op {
                // A literal all-ones mask sets inactive bits too. Its bit for
                // this vertex is known, but a wave-wide zero test after XOR
                // cannot be inferred from the active vertices alone.
                Opnd::ConstInt(-1) if m == "s_xor_b64" => Some((l.dx.i32(1), false)),
                Opnd::ExecLo => Some((l.dx.i32(1), true)),
                Opnd::Sgpr(n)
                    if n <= 104
                        && n.is_multiple_of(2)
                        && defined.get(&Reg::S(n)) == Some(&Defined::VertexExec(0))
                        && defined.get(&Reg::S(n + 1)) == Some(&Defined::VertexExec(1)) =>
                {
                    Some((l.dx.i32(1), true))
                }
                Opnd::Sgpr(n) => pair(n).map(|uniform| (l.body.read(Reg::S(n), block), uniform)),
                Opnd::VccLo => match defined.get(&Reg::VccLo) {
                    Some(Defined::VertexPredicate { word: 0, uniform }) => {
                        Some((l.body.read(Reg::VccLo, block), *uniform))
                    }
                    _ => None,
                },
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
            };
            let Some(((left, ua), (mut right, ub))) = mask(l, a).zip(mask(l, b)) else { return Ok(false) };
            let uniform = ua && ub;
            if m == "s_andn2_b64" {
                let one = l.dx.i32(1);
                right = l.bin(block, BinOp::Xor, right, one);
            }
            let op = match m {
                "s_or_b64" => BinOp::Or,
                "s_xor_b64" => BinOp::Xor,
                _ => BinOp::And,
            };
            let value = l.bin(block, op, left, right);
            let reg = l.reg(dst)?;
            l.body.write(reg, block, value);
            defined.insert(reg, Defined::VertexPredicate { word: 0, uniform });
            if let Opnd::Sgpr(n) = *dst {
                defined.insert(Reg::S(n + 1), Defined::VertexPredicate { word: 1, uniform });
            }
            if uniform {
                l.body.write(Reg::Scc, block, value);
                defined.insert(Reg::Scc, Defined::Word);
            } else {
                defined.remove(&Reg::Scc);
            }
        }
        ("v_cndmask_b32", [Opnd::Vgpr(dst)], [a, b, Opnd::Sgpr(n)]) if ins.enc == Enc::Vop3 && pair(*n).is_some() => {
            l.check_raster_operand(a, defined)?;
            l.check_raster_operand(b, defined)?;
            l.instruction(l.current, block)?;
            defined.insert(Reg::V(*dst), Defined::Word);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// A vertex invocation can skip a predicated store independently when the
/// skipped arm only writes per-vertex data and local descriptor registers.
/// Scalar results from a wave which took the arm cannot escape the join.
pub(super) fn store_guard(l: &Lowering, defined: &BTreeMap<Reg, Defined>) -> Option<usize> {
    let code = &l.em.insns;
    let compare = &code[l.current];
    let skip = code.get(l.current + 1)?;
    if !super::kill::supported_comparison(compare) || skip.mnemonic != "s_cbranch_execz" || skip.aux.imm <= 0 {
        return None;
    }
    let end = super::branch::target(code, skip).ok()?;
    let restore = &code[end];
    let [Opnd::Sgpr(low @ 0..=104)] = restore.src.as_slice() else { return None };
    if restore.mnemonic != "s_mov_b64"
        || restore.dst != [Opnd::ExecLo]
        || !low.is_multiple_of(2)
        || !(0..2).all(|k| defined.get(&Reg::S(low + k)) == Some(&Defined::VertexExec(k)))
    {
        return None;
    }
    let mut stores = false;
    for ins in &code[l.current + 2..end] {
        match ins.mnemonic.as_str() {
            "s_waitcnt" | "s_nop" | "v_nop" => {}
            "v_mov_b32" if matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)]) => {}
            "s_load_dwordx4" if !(0..2).any(|k| crate::rdna2::clobbers_scalar(ins, low + k)) => {}
            "buffer_store_dword" => stores = true,
            _ => return None,
        }
    }
    stores.then_some(end)
}

/// Split guarded vertex arithmetic by invocation. Each vertex
/// executes one arm. Both must define any new VGPR used after the restore.
pub(super) fn vector_arms(
    l: &mut Lowering,
    block: usize,
    defined: &mut BTreeMap<Reg, Defined>,
    next_branch: Option<usize>,
) -> Result<Option<(usize, usize, Value)>, String> {
    let code = &l.em.insns;
    let start = l.current;
    let compare = &code[start];
    if !super::kill::supported_comparison(compare) {
        return Ok(None);
    }
    let nop = |op: &Insn| matches!(op.mnemonic.as_str(), "v_nop" | "s_nop" | "s_waitcnt");
    let lane_local = |op: &Insn| {
        matches!(op.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
            && matches!(op.dst.as_slice(), [Opnd::Vgpr(_)])
            && !crate::hlsl::is_quad_exchange(op)
    };
    let arm = |first: usize| {
        let op = code.get(first)?;
        if op.mnemonic == "s_cbranch_execz" {
            return (op.aux.imm > 0).then(|| branch::target(code, op).ok()).flatten().map(|end| first + 1..end);
        }
        // An arm without EXECZ still executes wave-wide scalar writes and
        // comparisons when all lanes are masked. Only local VGPR writes
        // and waits can be skipped independently by each vertex.
        let length = code[first..].iter().position(|op| !nop(op) && !lane_local(op))?;
        Some(first..first + length)
    };
    let Some(first_arm) = arm(start + 1) else { return Ok(None) };
    let middle = first_arm.end;
    let split = &code[middle];
    let (end, alternate) = if split.mnemonic == "s_andn2_b64" {
        let Some(other_arm) = arm(middle + 1) else { return Ok(None) };
        (other_arm.end, other_arm)
    } else {
        (middle, middle..middle)
    };
    let restore = &code[end];
    let [Opnd::Sgpr(saved @ 0..=104)] = restore.src.as_slice() else { return Ok(None) };
    if next_branch.is_some_and(|target| target <= end)
        || restore.mnemonic != "s_mov_b64"
        || restore.dst != [Opnd::ExecLo]
        || !saved.is_multiple_of(2)
        || !(0..2).all(|k| defined.get(&Reg::S(saved + k)) == Some(&Defined::VertexExec(k)))
        || middle != end && (split.dst != [Opnd::ExecLo] || split.src != [Opnd::Sgpr(*saved), Opnd::ExecLo])
    {
        return Ok(None);
    }
    let arms = [first_arm, alternate];
    let arm_scalar = |op: &Insn| match (op.mnemonic.as_str(), op.dst.as_slice(), op.src.as_slice()) {
        ("s_mov_b32", [Opnd::Sgpr(n @ 0..=105)], [Opnd::Literal(_) | Opnd::ConstF32(_) | Opnd::ConstInt(_)])
            if n != saved && *n != saved + 1 =>
        {
            Some(Reg::S(*n))
        }
        _ => None,
    };
    if !arms.iter().all(|arm| {
        code[arm.clone()].iter().all(|op| {
            nop(op)
                || arm_scalar(op).is_some()
                || matches!(op.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc)
                    && matches!(op.dst.as_slice(), [Opnd::Vgpr(_) | Opnd::VccLo])
                    && !op.mnemonic.starts_with("v_cmpx_")
                    && !crate::hlsl::is_quad_exchange(op)
        })
    }) {
        return Ok(None);
    }

    let mask = super::kill::compare(l, block, compare, defined)?;
    let writes_vcc = arms.iter().any(|arm| code[arm.clone()].iter().any(vertex_region::writes_vcc));
    let zero = l.dx.i32(0);
    let condition = l.compare(block, Predicate::Ne, mask, zero);
    let (yes, no) = branch::fork(l, block, condition);
    l.body.seal(no);
    let join = l.body.add_block();
    if writes_vcc {
        defined.remove(&Reg::VccLo);
        defined.remove(&Reg::VccHi);
    }
    let mut results = [defined.clone(), defined.clone()];
    let mut scalar_writes = BTreeSet::new();
    for ((arm, path), defs) in arms.into_iter().zip([yes, no]).zip(&mut results) {
        // The wave may have executed an earlier arm even when this vertex skipped it.
        defs.retain(|reg, _| !scalar_writes.contains(reg));
        let one = l.dx.i32(1);
        l.body.write(Reg::ExecLo, path, one);
        for i in arm {
            l.current = i;
            if !nop(&code[i]) {
                let dst = l.raster_alu(path, &code[i], defs)?;
                if arm_scalar(&code[i]).is_some() {
                    scalar_writes.insert(dst);
                }
                defs.insert(dst, Defined::Word);
            }
        }
        l.body.push(path, Instruction::Branch(join.try_into().expect("vertex join")), None);
        l.body.add_edge(path, join);
    }
    let [mut left, right] = results;
    branch::merge_defs(&mut left, &right, &BTreeSet::new(), false);
    // CMPX leaves VCC intact. A conditional VCC write or the nonempty SCC
    // cannot be inferred from this vertex's arm after reconvergence.
    left.retain(|reg, _| !scalar_writes.contains(reg));
    if writes_vcc {
        left.remove(&Reg::VccLo);
        left.remove(&Reg::VccHi);
    }
    left.remove(&Reg::Scc);
    *defined = left;
    l.body.seal(join);
    Ok(Some((end, join, condition)))
}
