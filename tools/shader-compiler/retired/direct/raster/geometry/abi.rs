//! Merged ES/GS system registers are physical addresses, wave information
//! and lane indices. Only their proven interface uses map to a host primitive.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Origin {
    WaveInfo,
    WaveId,
    RingOffset,
    InternalLo,
    InternalHi,
    HighByte,
    RingPage,
    RingBytes,
    WaveBase,
    LowCount,
    Lane,
    PrimitiveBase,
    PackedOffsets,
    ShiftedLow,
    ShiftedHigh,
    ThirdOffset,
    Vertex(u8),
    Predicate(u8),
}

pub(super) fn entry(defined: &mut BTreeMap<Reg, Defined>) {
    use Origin::{InternalHi, InternalLo, PackedOffsets, RingOffset, ThirdOffset, WaveInfo};
    for (r, origin) in [
        (Reg::S(2), RingOffset),
        (Reg::S(3), WaveInfo),
        (Reg::S(8), InternalLo),
        (Reg::S(9), InternalHi),
        (Reg::V(0), PackedOffsets),
        (Reg::V(1), ThirdOffset),
    ] {
        defined.insert(r, Defined::Geometry(origin));
    }
}

/// The hardware limits EXEC to the primitive count in this merged wave. The
/// host already starts exactly one GS invocation per primitive. The count and
/// SCC cannot subsequently be observed as ordinary per-primitive numbers.
pub(super) fn primitive_mask(code: &[Insn], defs: &mut BTreeMap<Reg, Defined>) -> bool {
    let Some(dst) = crate::hlsl::merged_wave_mask(code, Stage::Geometry) else { return false };
    if defs.get(&Reg::S(3)) != Some(&Defined::Geometry(Origin::WaveInfo)) {
        return false;
    }
    defs.remove(&Reg::S(dst));
    defs.remove(&Reg::Scc);
    true
}

pub(super) fn instruction(
    l: &mut Lowering,
    ins: &Insn,
    defs: &mut BTreeMap<Reg, Defined>,
    stride: u32,
) -> Result<bool, String> {
    use Origin::{
        HighByte, InternalHi, InternalLo, Lane, LowCount, PackedOffsets, PrimitiveBase, RingBytes, RingOffset,
        RingPage, ShiftedHigh, ShiftedLow, ThirdOffset, Vertex, WaveBase, WaveId, WaveInfo,
    };
    let [dst] = ins.dst.as_slice() else { return Ok(false) };
    let origin = |op: &Opnd| {
        l.reg(op).ok().and_then(|reg| match defs.get(&reg) {
            Some(Defined::Geometry(o)) => Some(*o),
            _ => None,
        })
    };
    let num = |l: &mut Lowering, src: &Opnd| {
        if l.check_raster_operand(src, defs).is_err() {
            return None;
        }
        let value = l.read(0, src).ok()?;
        l.known(value)
    };
    if ins.mnemonic == "s_mov_b32" && *dst == Opnd::M0 && ins.src.first().and_then(origin) == Some(WaveId) {
        return Ok(true);
    }
    let origins: Vec<_> = ins.src.iter().map(origin).collect();
    let result = match (ins.mnemonic.as_str(), ins.src.as_slice(), origins.as_slice()) {
        ("s_bfe_u32", [_, Opnd::Literal(0x80010)], [Some(WaveInfo), _]) => WaveId,
        ("s_and_b32", [_, Opnd::Literal(255)], [Some(InternalHi), _]) => HighByte,
        ("s_mov_b32", [_], [Some(InternalLo)]) => InternalLo,
        ("s_load_dword", [Opnd::Sgpr(base)], [Some(InternalLo)])
            if ins.raw.get(1) == Some(&0xfa00_00b8)
                && defs.get(&Reg::S(*base + 1)) == Some(&Defined::Geometry(HighByte)) =>
        {
            RingPage
        }
        ("s_lshl_b32", [_, Opnd::ConstInt(8)], [Some(RingPage), _]) => RingBytes,
        (
            "s_add_i32" | "s_add_u32",
            [_, _],
            [Some(RingBytes), Some(RingOffset)] | [Some(RingOffset), Some(RingBytes)],
        ) => WaveBase,
        ("v_mbcnt_lo_u32_b32", [Opnd::ConstInt(-1), Opnd::ConstInt(0), ..], _) if ins.aux.mask == 0 => LowCount,
        ("v_mbcnt_hi_u32_b32", [Opnd::ConstInt(-1), _, ..], [_, Some(LowCount), ..]) if ins.aux.mask == 0 => Lane,
        ("v_mad_u32_u24", [size, _, _], [_, Some(Lane), Some(WaveBase | RingOffset)]) if ins.aux.mask == 0 => {
            if num(l, size) != Some(stride) {
                return Err("direct: geometry output ring stride differs from the declared primitive".into());
            }
            PrimitiveBase
        }
        ("v_lshlrev_b32", [shift, _], [_, Some(PackedOffsets)])
            if num(l, shift) == Some(2) && ins.aux.sdwa.is_some_and(|ctl| ctl & !255 == 0x05860600) =>
        {
            Vertex(1)
        }
        ("v_lshlrev_b32", [Opnd::ConstInt(2), _], [_, Some(PackedOffsets)]) if ins.aux.sdwa.is_none() => ShiftedLow,
        ("v_lshrrev_b32", [Opnd::ConstInt(14), _], [_, Some(PackedOffsets)]) if ins.aux.sdwa.is_none() => ShiftedHigh,
        ("v_lshlrev_b32", [Opnd::ConstInt(2), _], [_, Some(ThirdOffset)]) if ins.aux.sdwa.is_none() => Vertex(2),
        ("v_and_b32", [Opnd::Literal(0x3fffc), _], [_, Some(ShiftedLow)]) if ins.aux.sdwa.is_none() => Vertex(0),
        ("v_and_b32", [Opnd::Literal(0x3fffc), _], [_, Some(ShiftedHigh)]) if ins.aux.sdwa.is_none() => Vertex(1),
        ("v_and_b32", [Opnd::Literal(0x3fffc), _], [_, Some(Vertex(2))]) if ins.aux.sdwa.is_none() => Vertex(2),
        _ => return Ok(false),
    };
    if !matches!(dst, Opnd::Sgpr(_) | Opnd::Vgpr(_)) {
        return Err("direct: invalid geometry address destination".into());
    }
    defs.insert(l.reg(dst)?, Defined::Geometry(result));
    Ok(true)
}

/// Only the current primitive's lane bit can feed a conditional vector select.
/// A mask in an SGPR pair is never available as an ordinary scalar value.
pub(super) fn predicate(l: &mut Lowering, ins: &Insn, defs: &mut BTreeMap<Reg, Defined>) -> Result<bool, String> {
    match (ins.mnemonic.as_str(), ins.dst.as_slice(), ins.src.as_slice()) {
        (name, [Opnd::Sgpr(n)], [a, b, ..])
            if name.starts_with("v_cmp_")
                && name.ends_with("32")
                && ins.enc == Enc::Vop3
                && ins.aux.sdwa.is_none()
                && *n <= 104
                && n % 2 == 0 =>
        {
            for src in [a, b] {
                l.check_raster_operand(src, defs)?;
            }
            l.instruction(l.current, 0)?;
            for r in [*n, *n + 1] {
                defs.insert(Reg::S(r), Defined::Geometry(Origin::Predicate(*n)));
            }
        }
        ("v_cndmask_b32", [Opnd::Vgpr(n)], [a, b, Opnd::Sgpr(flag)])
            if ins.enc == Enc::Vop3
                && *flag <= 104
                && [*flag, *flag + 1]
                    .iter()
                    .all(|r| defs.get(&Reg::S(*r)) == Some(&Defined::Geometry(Origin::Predicate(*flag)))) =>
        {
            for src in [a, b] {
                l.check_raster_operand(src, defs)?;
            }
            l.instruction(l.current, 0)?;
            defs.insert(Reg::V(*n), Defined::Word);
        }
        _ => return Ok(false),
    }
    Ok(true)
}
