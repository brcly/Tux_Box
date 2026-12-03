//! Loads through a buffer's own address.
//!
//! A buffer descriptor keeps its base address in word 0 and the low 16 bits
//! of word 1 (`SQ_BUF_RSRC_WORD0..1` in Mesa's `gfx10-rsrc.json`: BASE_ADDRESS,
//! BASE_ADDRESS_HI). Some ProjectScarlett compute programs read buffers as
//! arrays of 256-byte records through that address instead of through the
//! descriptor:
//!
//! ```text
//! s_load_dwordx4  s[80:83], s[84:85], 0x60   ; a raw buffer's descriptor
//! s_and_b32       s63, s80, 0xffffff00       ; the base, low byte cleared
//! s_and_b32       s94, s81, 0xff
//! s_add_u32       s33, s16, s63              ; plus a record offset
//! s_addc_u32      s32, s17, s94
//! s_or_b32        s35, s33, 52               ; plus a field offset
//! v_mov_b32       v48, s35
//! v_mov_b32       v49, s32
//! flat_load_dword v44, v[48:49]
//! ```
//!
//! Others shift the base right and left by 8 to clear the low byte, pass it
//! through a vector register and read it back with `v_readlane_b32`, or load
//! with `s_load_dword`. Clearing the base's low byte and then setting fields
//! below 256 with OR is how a compiler addresses data declared 256-byte
//! aligned; console raw buffers are only required to be 16-byte aligned
//! (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`), so the alignment is the title's own
//! declaration. Under it every such address is the base plus an offset.
//!
//! The host has no base address to give the program, so the translation gives
//! it zero: the descriptor's words 0 and 1 read as 0, the program's own
//! arithmetic leaves the offset in the address registers, and each load reads
//! the descriptor's buffer at that offset. That holds only while the address
//! is used as an address, so the registers are followed from the descriptor to
//! the loads, and a program that uses one as anything else is refused.
use super::*;

/// Stands for "one of several scenes": every title scene is a view of the
/// same console-format buffer, so an address from any of them reads it.
pub(super) const ANY: u32 = u32::MAX;

/// The descriptor (`table << 24 | offset`) and which half of an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    /// Word 1 masked to keep at least its low byte, the base's bits 32..39.
    Word1(u32),
    /// The base's bits 8..39, shifted down.
    Page(u32),
    /// The low word of the base plus an offset.
    Low(u32),
    /// The high word of the same address.
    High(u32),
    /// A word read through such an address. A console scene holds addresses
    /// in its own view (a BLAS's page in an instance node, node pointers), so
    /// it may be one; it is also ordinary data.
    Loaded(u32),
    /// A 64-bit node pointer for a resource with base 0: an address in the
    /// view shifted right by 3, plus a node pointer.
    Node(u32),
}

impl Part {
    fn desc(self) -> u32 {
        match self {
            Part::Word1(d) | Part::Page(d) | Part::Low(d) | Part::High(d) | Part::Loaded(d) | Part::Node(d) => d,
        }
    }

    fn with(self, d: u32) -> Part {
        match self {
            Part::Word1(_) => Part::Word1(d),
            Part::Page(_) => Part::Page(d),
            Part::Low(_) => Part::Low(d),
            Part::High(_) => Part::High(d),
            Part::Loaded(_) => Part::Loaded(d),
            Part::Node(_) => Part::Node(d),
        }
    }

    /// The fact for a register holding `self` on one path and `other` on another.
    pub(super) fn join(self, other: Part) -> Option<Part> {
        if self == other {
            return Some(self);
        }
        let any = if self.desc() == other.desc() { self.desc() } else { ANY };
        match (self.with(0), other.with(0)) {
            (a, b) if a == b => Some(self.with(any)),
            (Part::Page(_) | Part::Loaded(_), Part::Page(_) | Part::Loaded(_)) => Some(Part::Loaded(any)),
            (Part::High(_) | Part::Word1(_), Part::High(_) | Part::Word1(_)) => Some(Part::High(any)),
            _ => None,
        }
    }
}

/// The address part a register holds, certain or possible.
fn part(value: Option<&Sym>) -> Option<Part> {
    match value? {
        Sym::Address(p) | Sym::MaybeAddress(p) => Some(*p),
        Sym::DirectRaw(_)
        | Sym::MeshRawAddress { .. }
        | Sym::SamplerOffset(_)
        | Sym::HeapSampler(_)
        | Sym::HeapOffset
        | Sym::HeapDescriptor(..)
        | Sym::HeapWord(..)
        | Sym::HeapSamplerIndex(_)
        | Sym::HeapSamplerOffset
        | Sym::NoLaneRead
        | Sym::InlineWord(_)
        | Sym::Table(_)
        | Sym::Desc { .. }
        | Sym::Multi { .. }
        | Sym::Code
        | Sym::Size(_) => None,
    }
}

/// The address half a register holds, counting the descriptor's own words.
fn half(value: Option<&Sym>) -> Option<(u32, bool)> {
    if let Some(p) = part(value) {
        return match p {
            Part::Word1(desc) | Part::High(desc) => Some((desc, true)),
            Part::Low(desc) => Some((desc, false)),
            Part::Page(_) | Part::Loaded(_) | Part::Node(_) => None,
        };
    }
    match value? {
        Sym::Desc { table, off, k: k @ (0 | 1) } => Some((u32::from(*table) << 24 | *off, *k == 1)),
        Sym::Address(Part::Word1(desc) | Part::High(desc)) => Some((*desc, true)),
        Sym::Address(Part::Low(desc)) => Some((*desc, false)),
        Sym::DirectRaw(_)
        | Sym::MeshRawAddress { .. }
        | Sym::SamplerOffset(_)
        | Sym::HeapSampler(_)
        | Sym::HeapOffset
        | Sym::HeapDescriptor(..)
        | Sym::HeapWord(..)
        | Sym::HeapSamplerIndex(_)
        | Sym::HeapSamplerOffset
        | Sym::NoLaneRead
        | Sym::InlineWord(_)
        | Sym::Table(_)
        | Sym::Desc { .. }
        | Sym::Multi { .. }
        | Sym::Code
        | Sym::Size(_)
        | Sym::Address(_)
        | Sym::MaybeAddress(_) => None,
    }
}

fn held(sym: &HashMap<u16, Sym>, operand: Option<&Opnd>) -> Option<u32> {
    constant(operand).or_else(|| match operand.and_then(key).and_then(|k| sym.get(&k)) {
        Some(Sym::InlineWord(v)) => Some(*v),
        _ => None,
    })
}

fn constant(operand: Option<&Opnd>) -> Option<u32> {
    match operand {
        Some(Opnd::ConstInt(value)) => Some(crate::rdna2::low_word(*value)),
        Some(Opnd::Literal(value)) => Some(*value),
        _ => None,
    }
}

/// Dataflow key of a register operand: SGPR number, or 2000+ for a VGPR.
fn key(operand: &Opnd) -> Option<u16> {
    match operand {
        Opnd::Sgpr(n) => Some(u16::from(*n)),
        Opnd::Vgpr(n) => Some(2000 + u16::from(*n)),
        Opnd::VccLo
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
        | Opnd::Temp(_) => None,
    }
}

/// Dataflow key of the fact that an SGPR holds zero, beside the descriptor
/// facts and clear of `descriptor_size::KEY` and the lane-spill keys above it.
/// The zero high half of a 64-bit shift is often set before a loop.
const ZERO: u16 = 6000;

/// Whether the last write to `register` in this block, before `at`, set it to zero.
fn zero_before(insns: &[Insn], block_start: usize, at: usize, register: u16) -> bool {
    for ins in insns[block_start..at].iter().rev() {
        let low = ins.dst.first().and_then(key);
        if ins.dst.iter().filter_map(key).any(|d| d == register)
            || (ins.mnemonic.ends_with("_b64") && low == Some(register.wrapping_sub(1)))
        {
            return matches!(ins.mnemonic.as_str(), "s_mov_b32" | "v_mov_b32") && constant(ins.src.first()) == Some(0);
        }
    }
    false
}

/// The registers an instruction writes, by dataflow key. `v_readlane_b32` and
/// `v_readfirstlane_b32` write the SGPR their VDST field names, which the
/// decoder reports as a VGPR number.
fn destination(ins: &Insn) -> Option<u16> {
    match (ins.mnemonic.as_str(), ins.dst.first()) {
        (
            "v_readlane_b32"
            | "v_readfirstlane_b32"
            | "tb_indexed_readlane"
            | "tb_wave32_readlane"
            | "tb_resolve_readlane"
            | "tb_group_readlane",
            Some(Opnd::Vgpr(n)),
        ) => Some(u16::from(*n)),
        (_, Some(d)) => key(d),
        _ => None,
    }
}

/// Every register an instruction writes, by dataflow key, counting the width
/// of multi-dword results.
fn destinations(ins: &Insn) -> Vec<u16> {
    let Some(first) = destination(ins) else { return Vec::new() };
    let m = ins.mnemonic.as_str();
    let width = if m.contains("bvh") {
        4
    } else if let Some(n) = m.split("_dwordx").nth(1).and_then(|n| n.get(..1)).and_then(|n| n.parse::<u16>().ok()) {
        n
    } else if ins.enc == Enc::Mimg {
        u16::try_from(ins.aux.mask.count_ones().max(1)).expect("an 8-bit mask")
    } else if m.ends_with("_b64") || m.ends_with("_u64") || m.ends_with("_i64") || m.ends_with("_f64") {
        2
    } else {
        1
    };
    let mut out: Vec<u16> = (0..width).map(|k| first + k).collect();
    // A carry or compare result written beside the main one.
    out.extend(ins.dst.iter().skip(1).filter_map(key));
    out
}

/// Whether `high` holds the high half of the address whose page is `desc`'s.
fn page_high(sym: &HashMap<u16, Sym>, high: u16, desc: u32) -> bool {
    matches!(part(sym.get(&high)), Some(Part::High(d) | Part::Word1(d)) if d == desc || d == ANY || desc == ANY)
}

/// The address half an instruction computes from address halves, if it is
/// one of the steps addresses take.
fn result(insns: &[Insn], block_start: usize, idx: usize, sym: &HashMap<u16, Sym>) -> Option<Part> {
    let ins = &insns[idx];
    let source = |i: usize| ins.src.get(i).and_then(key).and_then(|k| half(sym.get(&k)));
    let plain = |i: usize| {
        ins.src
            .get(i)
            .is_some_and(|o| constant(Some(o)).is_some() || key(o).is_some_and(|k| half(sym.get(&k)).is_none()))
    };
    let either = |want_high: bool| -> Option<u32> {
        [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
            let (desc, high) = source(a)?;
            (high == want_high && plain(b)).then_some(desc)
        })
    };
    let low_or_high = |desc: u32, high: bool| if high { Part::High(desc) } else { Part::Low(desc) };
    match ins.mnemonic.as_str() {
        "s_mov_b32"
        | "v_mov_b32"
        | "v_readfirstlane_b32"
        | "v_readlane_b32"
        | "tb_indexed_readlane"
        | "tb_wave32_readlane"
        | "tb_resolve_readlane"
        | "tb_group_readlane" => match part(ins.src.first().and_then(key).and_then(|k| sym.get(&k))) {
            Some(p) => Some(p),
            None => source(0).map(|(desc, high)| low_or_high(desc, high)),
        },
        // Word 1's low byte or half, or the base with its low byte cleared.
        "s_and_b32" | "v_and_b32" => [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
            let (desc, high) = source(a)?;
            let mask = held(sym, ins.src.get(b))?;
            match high {
                true if mask & 0xff == 0xff => Some(Part::Word1(desc)),
                false if mask & 0xffff_ff00 == 0xffff_ff00 => Some(Part::Low(desc)),
                _ => None,
            }
        }),
        // A page shifted into a node pointer, and node offsets added to it.
        "v_lshlrev_b64" if constant(ins.src.first()) == Some(5) => {
            let base = ins.src.get(1).and_then(key)?;
            match part(sym.get(&base)) {
                Some(Part::Page(desc) | Part::Loaded(desc)) => Some(Part::Node(desc)),
                _ => None,
            }
        }
        "v_add_co_u32" | "v_add_co_ci_u32" | "v_addc_co_u32" | "v_add_nc_u32" | "s_add_u32" | "s_addc_u32"
            if [(0, 1), (1, 0)].into_iter().any(|(a, b)| {
                matches!(part(ins.src.get(a).and_then(key).and_then(|k| sym.get(&k))), Some(Part::Node(_))) && plain(b)
            }) =>
        {
            [0, 1].into_iter().find_map(|a| match part(ins.src.get(a).and_then(key).and_then(|k| sym.get(&k))) {
                Some(Part::Node(desc)) => Some(Part::Node(desc)),
                _ => None,
            })
        }
        "s_add_u32" | "v_add_co_u32" | "v_add_nc_u32" | "v_add_u32" => either(false).map(Part::Low),
        "s_addc_u32" | "v_add_co_ci_u32" | "v_addc_co_u32" => either(true).map(Part::High),
        // A field below 256 set in the cleared low byte.
        "s_or_b32" | "v_or_b32" => [(0, 1), (1, 0)].into_iter().find_map(|(a, b)| {
            let (desc, false) = source(a)? else { return None };
            constant(ins.src.get(b)).filter(|bits| *bits < 256).map(|_| Part::Low(desc))
        }),
        "s_lshr_b64" if constant(ins.src.get(1)) == Some(8) => {
            let base = ins.src.first().and_then(key)?;
            let (desc, false) = half(sym.get(&base))? else { return None };
            (half(sym.get(&(base + 1))) == Some((desc, true))).then_some(Part::Page(desc))
        }
        // A page back into an address. Its high half is zero, or the page's
        // own high half from `s_lshr_b64`.
        "v_lshlrev_b64" if constant(ins.src.first()) == Some(8) => {
            let base = ins.src.get(1).and_then(key)?;
            let Some(Part::Page(desc) | Part::Loaded(desc)) = part(sym.get(&base)) else { return None };
            (sym.get(&(ZERO + base + 1)) == Some(&Sym::InlineWord(0))
                || zero_before(insns, block_start, idx, base + 1)
                || page_high(sym, base + 1, desc))
            .then_some(Part::Low(desc))
        }
        "s_lshl_b64" if constant(ins.src.get(1)) == Some(8) => {
            let base = ins.src.first().and_then(key)?;
            let Some(Part::Page(desc) | Part::Loaded(desc)) = part(sym.get(&base)) else { return None };
            (sym.get(&(base + 1)) == Some(&Sym::InlineWord(0))
                || page_high(sym, base + 1, desc)
                || sym.get(&(ZERO + base + 1)) == Some(&Sym::InlineWord(0))
                || zero_before(insns, block_start, idx, base + 1))
            .then_some(Part::Low(desc))
        }
        // The same descriptor's address on both sides of a select.
        "v_cndmask_b32" | "s_cselect_b32" => {
            if let (Some(a), Some(b)) = (source(0), source(1)) {
                return (a == b).then(|| low_or_high(a.0, a.1));
            }
            // A scene's page, or a page read from the scene (a BLAS), on each side.
            let pick = |i: usize| part(ins.src.get(i).and_then(key).and_then(|k| sym.get(&k)));
            pick(0)?.join(pick(1)?)
        }
        _ => None,
    }
}

/// What one instruction does with addresses.
pub(super) enum Step {
    /// It computed an address half; its result facts are written.
    Address,
    /// It reads an address half as data.
    Data(u32),
    /// It does not touch addresses.
    Other,
}

/// Whether the instruction at `idx` runs in the first arm of a straight-line
/// if/else on EXEC: `s_and_saveexec_b32 sX` before it and `s_andn2_b32 exec,
/// sX, exec` after it, with no branch or other EXEC write between.
fn first_arm(insns: &[Insn], idx: usize) -> bool {
    let exec_write =
        |op: &Insn| op.dst.iter().any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi)) || op.mnemonic.contains("exec");
    let branch = |op: &Insn| op.enc == Enc::Sopp && Emitter::branch_cond(op.op).is_some();
    let Some(open) = (idx.saturating_sub(64)..idx).rev().find(|&i| exec_write(&insns[i]) || branch(&insns[i])) else {
        return false;
    };
    let Some(&Opnd::Sgpr(saved)) = insns[open].dst.first().filter(|_| insns[open].mnemonic == "s_and_saveexec_b32")
    else {
        return false;
    };
    let Some(close) = (idx + 1..insns.len().min(idx + 64)).find(|&i| exec_write(&insns[i]) || branch(&insns[i])) else {
        return false;
    };
    let op = &insns[close];
    op.mnemonic == "s_andn2_b32"
        && op.dst.first() == Some(&Opnd::ExecLo)
        && op.src.as_slice() == [Opnd::Sgpr(saved), Opnd::ExecLo]
}

/// Follow one instruction.
pub(super) fn step(
    insns: &[Insn],
    block_start: usize,
    idx: usize,
    sym: &mut HashMap<u16, Sym>,
    written: &mut BTreeSet<u16>,
) -> Step {
    let ins = &insns[idx];
    // A register cleared in some lanes (below) holds an address or zero.
    // Combined with another address it is the zero: the walk builds a 64-bit
    // offset whose high half it cleared. On its own it is the address.
    let null_or: Vec<(u16, Sym)> = {
        let is_null_or = |k: u16| {
            matches!(sym.get(&k), Some(Sym::MaybeAddress(_))) && sym.get(&(ZERO + k)) == Some(&Sym::InlineWord(0))
        };
        let wide = ins.mnemonic.ends_with("_b64") || ins.mnemonic.ends_with("_u64") || ins.mnemonic.ends_with("_i64");
        let lows: Vec<u16> = ins.src.iter().filter_map(key).collect();
        let keys: Vec<u16> = lows.iter().flat_map(|&k| if wide { vec![k, k + 1] } else { vec![k] }).collect();
        let other_address = |k: u16| keys.iter().any(|&o| o != k && !is_null_or(o) && part(sym.get(&o)).is_some());
        // The high half of a 64-bit operand whose low half is plain data.
        let high_of_data = |k: u16| wide && k > 0 && lows.contains(&(k - 1)) && part(sym.get(&(k - 1))).is_none();
        keys.iter()
            .copied()
            .filter(|&k| is_null_or(k) && (other_address(k) || high_of_data(k)))
            .map(|k| (k, sym[&k]))
            .collect()
    };
    if let Some(d) = destination(ins) {
        sym.remove(&(ZERO + d));
        if ins.mnemonic.ends_with("_b64") || ins.mnemonic.ends_with("_dwordx2") || ins.mnemonic.contains("bvh") {
            for k in 1..4 {
                sym.remove(&(ZERO + d + k));
            }
        }
        if ins.enc == Enc::Smem && ins.mnemonic.contains("_dwordx") {
            for k in 1..16 {
                sym.remove(&(ZERO + d + k));
            }
        }
        if matches!(ins.mnemonic.as_str(), "s_mov_b32" | "v_mov_b32") && constant(ins.src.first()) == Some(0) {
            sym.insert(ZERO + d, Sym::InlineWord(0));
        }
    }
    for (k, _) in &null_or {
        sym.remove(k);
    }
    let computed = result(insns, block_start, idx, sym);
    for (k, v) in null_or {
        if !destinations(ins).contains(&k) {
            sym.insert(k, v);
        }
    }
    // Whatever writes a register ends the address fact it held, whichever
    // part of the analysis handles the instruction.
    // A register the instruction also reads (a load's own base) is left to
    // the code that handles it, which reads it first.
    let reads: Vec<u16> = ins.src.iter().filter_map(key).flat_map(|k| [k, k + 1]).collect();
    // A vector register cleared to zero may be cleared in some lanes only:
    // walks mark lanes without an instance this way, inside an if/else on
    // EXEC, while the other lanes keep the address and load through it. The
    // register holds an address or null.
    // More generally, any vector write in the first arm of an if/else on EXEC
    // leaves the other arm's lanes holding the old value.
    if ((ins.mnemonic == "v_mov_b32" && constant(ins.src.first()) == Some(0))
        || (computed.is_none() && first_arm(insns, idx)))
        && let (Some(Opnd::Vgpr(_)), Some(d)) = (ins.dst.first(), destination(ins))
        && let Some(Sym::Address(p) | Sym::MaybeAddress(p)) = sym.get(&d).copied()
    {
        sym.insert(d, Sym::MaybeAddress(p));
        return Step::Address;
    }
    for d in destinations(ins) {
        if !reads.contains(&d) && matches!(sym.get(&d), Some(Sym::Address(_) | Sym::MaybeAddress(_))) {
            sym.remove(&d);
        }
    }
    if let (Some(part), Some(d)) = (computed, destination(ins)) {
        // A copy of a descriptor word into a VGPR that a waterfall broadcasts is
        // left to `descriptor_broadcast`.
        let raw_word = matches!(ins.src.first().and_then(key).and_then(|k| sym.get(&k)), Some(Sym::Desc { .. }));
        if !(raw_word
            && matches!(ins.mnemonic.as_str(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32"))
        {
            // A result built from a possible address is possible only.
            let possible = ins.src.iter().filter_map(key).any(|k| matches!(sym.get(&k), Some(Sym::MaybeAddress(_))));
            sym.insert(d, if possible { Sym::MaybeAddress(part) } else { Sym::Address(part) });
            written.insert(d);
            if ins.mnemonic.ends_with("_b64") {
                match part {
                    Part::Low(desc) | Part::Page(desc) => sym.insert(
                        d + 1,
                        if possible { Sym::MaybeAddress(Part::High(desc)) } else { Sym::Address(Part::High(desc)) },
                    ),
                    Part::Word1(_) | Part::High(_) | Part::Loaded(_) | Part::Node(_) => sym.remove(&(d + 1)),
                };
                written.insert(d + 1);
            }
            return Step::Address;
        }
    }
    let address = |o: &Opnd| {
        key(o).and_then(|k| match sym.get(&k) {
            Some(Sym::Address(Part::Word1(desc) | Part::Page(desc) | Part::Low(desc) | Part::High(desc))) => {
                Some(*desc)
            }
            _ => None,
        })
    };
    // The address operands of the loads below are not data. A VOP3 encoding of
    // a VOP1, VOP2 or VOPC opcode has no third source; the decoder shows its
    // unused field as s0.
    let vop3_op = (ins.raw.first().copied().unwrap_or(0) >> 16) & 0x3ff;
    let three = |m: &str| {
        [
            "fma", "mad", "cndmask", "bfe", "bfi", "align", "min3", "max3", "med3", "lshl_or", "and_or", "or3", "add3",
            "lshl_add", "add_lshl", "xad", "xor3", "div_", "perm", "sad", "co_ci", "dot", "cube", "mac", "fmac", "mix",
        ]
        .iter()
        .any(|p| m.contains(p))
    };
    let promoted = ins.enc == Enc::Vop3
        && (vop3_op < 0x140
            || (0x180..0x200).contains(&vop3_op)
            || (!three(&ins.mnemonic) && ins.src.last() == Some(&Opnd::Sgpr(0))));
    let operands: &[Opnd] = match ins.enc {
        Enc::Flat if ins.mnemonic.contains("_load_") => &[],
        Enc::Flat => ins.src.get(1..2).unwrap_or(&[]),
        Enc::Smem => ins.src.get(1..).unwrap_or(&[]),
        Enc::Mimg => &[],
        _ if matches!(ins.mnemonic.as_str(), "v_nop" | "s_nop") => &[],
        _ if promoted => ins.src.get(..2.min(ins.src.len())).unwrap_or(&[]),
        Enc::Sop2
        | Enc::Sopk
        | Enc::Sop1
        | Enc::Sopc
        | Enc::Sopp
        | Enc::Vop2
        | Enc::Vop1
        | Enc::Vopc
        | Enc::Vop3
        | Enc::Vinterp
        | Enc::Ds
        | Enc::Mubuf
        | Enc::Mtbuf
        | Enc::Exp
        | Enc::Unknown => &ins.src,
    };
    // A test for null. The runtime never places a node at offset 0 of its
    // buffer (`bvh_node`), so an address is zero exactly when the console's is.
    let null_test = (ins.mnemonic.starts_with("v_cmp") || ins.mnemonic.starts_with("s_cmp"))
        && ["_eq_", "_ne_", "_lg_"].iter().any(|c| ins.mnemonic.contains(c))
        && ["u32", "i32"].iter().any(|t| ins.mnemonic.ends_with(t))
        && operands.len() == 2
        && operands.iter().any(|o| constant(Some(o)) == Some(0));
    if null_test {
        return Step::Other;
    }
    match operands.iter().find_map(address) {
        Some(desc) => Step::Data(desc),
        None => Step::Other,
    }
}

/// The scene view a BVH resource whose word 0 is `rsrc` reads: its base page
/// came from a scene descriptor or from a word read out of that scene.
pub(super) fn view(sym: &HashMap<u16, Sym>, rsrc: u16, node: Option<u16>) -> Option<u32> {
    if let Some(Part::Page(desc) | Part::Loaded(desc)) = part(sym.get(&rsrc)) {
        return Some(desc);
    }
    match sym.get(&rsrc) {
        // Base 0: the 64-bit node pointer carries the address.
        Some(Sym::InlineWord(0)) | None => match part(node.and_then(|n| sym.get(&n))) {
            Some(Part::Node(desc)) => Some(desc),
            _ => None,
        },
        _ => None,
    }
}

/// The descriptor whose buffer an access through this base pair reads.
pub(super) fn pointer(sym: &HashMap<u16, Sym>, low: u16) -> Option<u32> {
    match (part(sym.get(&low)), part(sym.get(&(low + 1)))) {
        // A half joined from several scenes (`ANY`) pairs with either one.
        (Some(Part::Low(desc)), Some(Part::High(other) | Part::Word1(other)))
        | (Some(Part::Node(desc)), Some(Part::Node(other)))
            if desc == other || other == ANY || desc == ANY =>
        {
            Some(if desc == ANY { other } else { desc })
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "../tests/hlsl/descriptor_address.rs"]
mod tests;
