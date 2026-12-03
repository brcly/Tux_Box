//! How a mesh program recovers the launch indices the translator synthesises.
//!
//! The translator writes the packed launch state itself: `s3` holds the number
//! of the 64-lane wave inside the group in bits 27:24, and `v5` holds the group
//! identifier shifted up by `group_shift`. The stage receives nothing but these
//! generated thread IDs, so the program derives the group identifier and the
//! logical lane from them, and the translator has to know that it did before it
//! runs the body once per lane.
//!
//! One instruction sequence is not the only correct one. A plain `s_lshr_b32` of
//! `s3` by 24, an `s_bfe_u32` that skips the low bits of the group, a
//! `v_lshlrev_b32` and a `v_add_u32` instead of a `v_lshl_add_u32`, or the group
//! shift taken before the wave broadcast all compute the same values. So there
//! are two forms of the check. `canonical` recognises the sequence the console
//! compiler emits today. `equivalent` replays the program up to its first branch,
//! with the same model the emitter uses for each instruction, and accepts the
//! calculation when
//!
//! * some instruction produces the group identifier for every identifier there
//!   is, in a value every lane of the group holds, and
//! * the register the export sequence reads as the lane index holds the logical
//!   lane, and nothing after the prologue writes it again.
//!
//! An instruction the replay does not model clears the registers it writes, and
//! a prefix that changes the execution mask ends the argument, so a calculation
//! that is not equivalent is still refused.
use super::{Emitter, mesh_lds};
use crate::rdna2::{Enc, Insn, Opnd};

/// The lanes of one console wave. The launch state names the wave inside the
/// group, and `v_mbcnt_*_u32_b32` with an all-ones mask counts how many lanes of
/// the wave precede the thread, so a lane's own number is what the two of them
/// together give.
const WAVE: u32 = 64;

/// Whether the launch calculation is one the translator can reproduce.
pub(super) fn validate(body: &[Insn], group_shift: i64, lane_index: Opnd) -> Result<(), String> {
    if canonical(body, group_shift, lane_index).is_ok()
        || equivalent(body, u32::try_from(group_shift).unwrap_or(0), lane_index)
    {
        return Ok(());
    }
    Err("unrecognized mesh launch group or wave/lane register calculation".into())
}

/// The literal instruction chains the console compiler emits: the wave number
/// from `s3` bits 27:24, the lane from `v_mbcnt`, and the group identifier from
/// `v5` shifted down by `group_shift`.
fn canonical(body: &[Insn], group_shift: i64, lane_index: Opnd) -> Result<(), String> {
    use Opnd::{ConstInt as I, Literal, Sgpr as S, Vgpr as V};

    fn def(code: &[Insn], at: usize, reg: Opnd) -> Option<(usize, &Insn)> {
        code[..at].iter().enumerate().rev().find(|(_, op)| writes(op, reg))
    }

    let mut group_x = false;
    let mut group_index = false;
    for (i, op) in body.iter().enumerate() {
        if op.enc == Enc::Sopp && !matches!(op.mnemonic.as_str(), "s_inst_prefetch" | "s_waitcnt") {
            break;
        }
        match (op.mnemonic.as_str(), op.src.as_slice()) {
            ("s_lshr_b32", [packed @ S(_), I(shift)]) if *shift == group_shift => {
                if let Some((j, read)) = def(body, i, *packed) {
                    group_x |=
                        read.mnemonic == "v_readfirstlane_b32" && read.src == [V(5)] && def(body, j, V(5)).is_none();
                }
            }
            ("v_lshl_add_u32", [wave @ S(_), I(6), lane @ V(_)]) if op.dst == [lane_index] => {
                let Some((bfe_idx, bfe)) = def(body, i, *wave) else {
                    continue;
                };
                let Some((hi_idx, hi)) = def(body, i, *lane) else {
                    continue;
                };
                let [I(-1), low @ V(_), ..] = hi.src.as_slice() else {
                    continue;
                };
                let Some((_, lo)) = def(body, hi_idx, *low) else {
                    continue;
                };
                group_index = bfe.mnemonic == "s_bfe_u32"
                    && bfe.src == [S(3), Literal(0x0004_0018)]
                    && def(body, bfe_idx, S(3)).is_none()
                    && hi.mnemonic == "v_mbcnt_hi_u32_b32"
                    && lo.mnemonic == "v_mbcnt_lo_u32_b32"
                    && lo.src.starts_with(&[I(-1), I(0)])
                    && !body[i + 1..].iter().any(|next| writes(next, lane_index));
            }
            _ => {}
        }
        if group_x && group_index {
            return Ok(());
        }
    }
    Err("unrecognized mesh launch group or wave/lane register calculation".into())
}

/// Whether `ins` writes the register `reg`, by name or inside the range it
/// names.
pub(super) fn writes(ins: &Insn, reg: Opnd) -> bool {
    use Opnd::{Sgpr as S, Vgpr as V};
    // The decoder gives an LDS write the unused destination field.
    if ins.mnemonic == "v_nop" || mesh_lds::access(ins) == Some(true) {
        return false;
    }
    let width = span(ins);
    // `v_readlane_b32` writes an SGPR, though the generic VOP3 decoder puts it `Vgpr`.
    let scalar_dst = ins.mnemonic == "v_readlane_b32";
    ins.dst.iter().any(|dst| match (*dst, reg) {
        (V(first), S(n)) if scalar_dst => n == first,
        (V(_), V(_)) if scalar_dst => false,
        (S(first), S(n)) | (V(first), V(n)) => n >= first && u16::from(n - first) < width,
        _ => false,
    })
}

/// How many dwords a destination the instruction names stands for.
fn span(ins: &Insn) -> u16 {
    match ins.enc {
        Enc::Smem => 1u16 << (ins.op & 7),
        Enc::Mubuf => Emitter::mubuf_dwords(&ins.mnemonic).map_or(1, |n| u16::try_from(n).expect("1 to 4 dwords")),
        _ if ins.mnemonic.ends_with("_b64") => 2,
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
        | Enc::Mtbuf
        | Enc::Mimg
        | Enc::Flat
        | Enc::Exp
        | Enc::Unknown => 1,
    }
}

/// A register value across the lanes of one group.
#[derive(Clone, PartialEq)]
enum Val {
    Uniform(u32),
    Varying(Vec<u32>),
}

#[derive(Clone, Copy, PartialEq)]
enum Reg {
    V(u8),
    S(u8),
}

fn reg(op: Opnd) -> Option<Reg> {
    match op {
        Opnd::Vgpr(n) => Some(Reg::V(n)),
        Opnd::Sgpr(n) => Some(Reg::S(n)),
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

fn at(val: &Val, lane: usize) -> u32 {
    match val {
        Val::Uniform(u) => *u,
        Val::Varying(v) => v[lane],
    }
}

fn lift2(a: &Option<Val>, b: &Option<Val>, lanes: usize, f: impl Fn(u32, u32) -> u32) -> Option<Val> {
    let (a, b) = (a.as_ref()?, b.as_ref()?);
    Some(match (a, b) {
        (Val::Uniform(x), Val::Uniform(y)) => Val::Uniform(f(*x, *y)),
        _ => Val::Varying((0..lanes).map(|i| f(at(a, i), at(b, i))).collect()),
    })
}

fn lift3(
    a: &Option<Val>,
    b: &Option<Val>,
    c: &Option<Val>,
    lanes: usize,
    f: impl Fn(u32, u32, u32) -> u32,
) -> Option<Val> {
    let (a, b, c) = (a.as_ref()?, b.as_ref()?, c.as_ref()?);
    Some(match (a, b, c) {
        (Val::Uniform(x), Val::Uniform(y), Val::Uniform(z)) => Val::Uniform(f(*x, *y, *z)),
        _ => Val::Varying((0..lanes).map(|i| f(at(a, i), at(b, i), at(c, i))).collect()),
    })
}

/// The low `width` bits, as the emitter's `s_bfe` and `v_bfe` forms mask them.
fn field_mask(width: u32) -> u32 {
    if width >= 32 { u32::MAX } else { (1u32 << width) - 1 }
}

/// The launch state one group identifier and one set of lanes produces, with
/// the value each instruction defined along the way.
struct Replay {
    v: Vec<Option<Val>>,
    s: Vec<Option<Val>>,
    lanes: Vec<u32>,
    shift: u32,
    produced: Vec<Option<(Reg, Val)>>,
    /// The registers `reset` gives back to "no value known".
    touched: Vec<Reg>,
}

impl Replay {
    fn new(group_shift: u32, group: u32, lanes: &[u32]) -> Self {
        let mut replay = Self {
            v: vec![None; 256],
            s: vec![None; 128],
            lanes: lanes.to_vec(),
            shift: group_shift,
            produced: Vec::new(),
            touched: Vec::new(),
        };
        replay.reset(group);
        replay
    }

    /// Start again on another group identifier with the same lanes.
    fn reset(&mut self, group: u32) {
        for reg in self.touched.drain(..) {
            match reg {
                Reg::V(n) => self.v[n as usize] = None,
                Reg::S(n) => self.s[n as usize] = None,
            }
        }
        self.produced.clear();
        // The launch state the translator writes: `s3 = (lane >> 6) << 24` and
        // `v5 = group << group_shift`. `v5` is an SGPR's worth of information in
        // a VGPR, so it is uniform over the group. `s3` is a scalar the console
        // keeps per wave, so it differs between the waves of one group however
        // few lanes a replay reads.
        self.s[3] = Some(Val::Varying(self.lanes.iter().map(|lane| (lane / WAVE) << 24).collect()));
        self.touched.push(Reg::S(3));
        self.v[5] = Some(Val::Uniform(group << self.shift));
        self.touched.push(Reg::V(5));
    }

    fn run(&mut self, region: &[Insn]) {
        for ins in region {
            self.step(ins);
        }
    }

    fn read(&self, op: &Opnd) -> Option<Val> {
        match *op {
            Opnd::Vgpr(n) => self.v.get(n as usize).and_then(|v| v.clone()),
            Opnd::Sgpr(n) => self.s.get(n as usize).and_then(|v| v.clone()),
            Opnd::ConstInt(c) => Some(Val::Uniform(crate::rdna2::low_word(c))),
            Opnd::Literal(l) => Some(Val::Uniform(l)),
            Opnd::Null => Some(Val::Uniform(0)),
            Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::ConstF32(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => None,
        }
    }

    fn value(&self, target: Reg) -> Option<&Val> {
        match target {
            Reg::V(n) => self.v.get(n as usize).and_then(|v| v.as_ref()),
            Reg::S(n) => self.s.get(n as usize).and_then(|v| v.as_ref()),
        }
    }

    fn store(&mut self, target: Reg, val: Option<Val>) {
        let slot = match target {
            Reg::V(n) => self.v.get_mut(n as usize),
            Reg::S(n) => self.s.get_mut(n as usize),
        };
        if let Some(slot) = slot {
            *slot = val;
            self.touched.push(target);
        }
    }

    fn dst(&self, ins: &Insn) -> Option<Reg> {
        match (*ins.dst.first()?, ins.mnemonic.as_str()) {
            // `v_readfirstlane_b32` and `v_readlane_b32` name a scalar
            // destination in the vector field.
            (Opnd::Vgpr(n), "v_readfirstlane_b32" | "v_readlane_b32") => Some(Reg::S(n)),
            (Opnd::Vgpr(n), _) => Some(Reg::V(n)),
            (Opnd::Sgpr(n), _) => Some(Reg::S(n)),
            _ => None,
        }
    }

    fn step(&mut self, ins: &Insn) {
        let produced = self.modelled(ins);
        if produced.is_none() {
            self.clear(ins);
        }
        self.produced.push(produced);
    }

    /// Run one instruction the model knows. `None` means no value is known, and
    /// the caller drops whatever the instruction writes.
    fn modelled(&mut self, ins: &Insn) -> Option<(Reg, Val)> {
        // A sub-dword address word selects its operands, which this model does
        // not read.
        if ins.aux.sdwa.is_some() {
            return None;
        }
        let lanes = self.lanes.len();
        let s0 = ins.src.first().and_then(|op| self.read(op));
        let s1 = ins.src.get(1).and_then(|op| self.read(op));
        let s2 = ins.src.get(2).and_then(|op| self.read(op));
        let val = match ins.mnemonic.as_str() {
            "s_mov_b32" => s0,
            // The immediate is the value, so no group identifier can hide here.
            "s_movk_i32" => Some(Val::Uniform(crate::rdna2::low_word(ins.aux.imm))),
            "s_lshr_b32" => lift2(&s0, &s1, lanes, |a, b| a >> (b & 31)),
            "s_lshl_b32" => lift2(&s0, &s1, lanes, |a, b| a << (b & 31)),
            "s_ashr_i32" => lift2(&s0, &s1, lanes, |a, b| (a.cast_signed() >> (b & 31)).cast_unsigned()),
            "s_and_b32" => lift2(&s0, &s1, lanes, |a, b| a & b),
            "s_or_b32" => lift2(&s0, &s1, lanes, |a, b| a | b),
            "s_xor_b32" => lift2(&s0, &s1, lanes, |a, b| a ^ b),
            "s_add_u32" | "s_add_i32" => lift2(&s0, &s1, lanes, |a, b| a.wrapping_add(b)),
            "s_sub_u32" | "s_sub_i32" => lift2(&s0, &s1, lanes, |a, b| a.wrapping_sub(b)),
            "s_mul_i32" => lift2(&s0, &s1, lanes, |a, b| a.wrapping_mul(b)),
            "s_bfe_u32" => lift2(&s0, &s1, lanes, |a, b| (a >> (b & 31)) & field_mask((b >> 16) & 127)),
            "v_mov_b32" => s0,
            // The all-ones mask counts the low or the high 32 lanes of the wave
            // that precede this thread; the emitter lowers them the same way.
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" if ins.src.first() == Some(&Opnd::ConstInt(-1)) => {
                let low = ins.mnemonic == "v_mbcnt_lo_u32_b32";
                let counts: Vec<u32> = self
                    .lanes
                    .iter()
                    .map(|lane| {
                        let k = lane % WAVE;
                        if low { k.min(32) } else { k.max(32) - 32 }
                    })
                    .collect();
                lift2(&s1, &Some(Val::Varying(counts)), lanes, |base, count| base.wrapping_add(count))
            }
            "v_lshl_add_u32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| (a << (b & 31)).wrapping_add(c)),
            "v_add_lshl_u32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| a.wrapping_add(b) << (c & 31)),
            "v_add3_u32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| a.wrapping_add(b).wrapping_add(c)),
            "v_lshl_or_b32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| (a << (b & 31)) | c),
            "v_and_or_b32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| (a & b) | c),
            "v_or3_b32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| a | b | c),
            "v_bfe_u32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| (a >> (b & 31)) & field_mask(c & 31)),
            "v_bfi_b32" => lift3(&s0, &s1, &s2, lanes, |a, b, c| (a & b) | (!a & c)),
            "v_mad_u32_u24" => {
                lift3(&s0, &s1, &s2, lanes, |a, b, c| (a & 0xff_ffff).wrapping_mul(b & 0xff_ffff).wrapping_add(c))
            }
            "v_lshlrev_b32" => lift2(&s0, &s1, lanes, |shift, a| a << (shift & 31)),
            "v_lshrrev_b32" => lift2(&s0, &s1, lanes, |shift, a| a >> (shift & 31)),
            "v_ashrrev_i32" => lift2(&s0, &s1, lanes, |shift, a| (a.cast_signed() >> (shift & 31)).cast_unsigned()),
            "v_add_u32" | "v_add_nc_u32" => lift2(&s0, &s1, lanes, |a, b| a.wrapping_add(b)),
            "v_sub_u32" | "v_sub_nc_u32" => lift2(&s0, &s1, lanes, |a, b| a.wrapping_sub(b)),
            "v_subrev_u32" | "v_subrev_nc_u32" => lift2(&s0, &s1, lanes, |a, b| b.wrapping_sub(a)),
            "v_and_b32" => lift2(&s0, &s1, lanes, |a, b| a & b),
            "v_or_b32" => lift2(&s0, &s1, lanes, |a, b| a | b),
            "v_xor_b32" => lift2(&s0, &s1, lanes, |a, b| a ^ b),
            "v_mul_lo_u32" => lift2(&s0, &s1, lanes, |a, b| a.wrapping_mul(b)),
            "v_min_u32" => lift2(&s0, &s1, lanes, |a, b| a.min(b)),
            "v_max_u32" => lift2(&s0, &s1, lanes, |a, b| a.max(b)),
            // The lowest active lane's value, which every lane then holds. Only
            // a value every lane already agrees on can be read back this way.
            "v_readfirstlane_b32" | "v_readlane_b32" => match s0 {
                Some(Val::Uniform(u)) => Some(Val::Uniform(u)),
                _ => None,
            },
            _ => None,
        };
        let val = val?;
        let dst = self.dst(ins)?;
        self.store(dst, Some(val.clone()));
        Some((dst, val))
    }

    /// Drop every value an instruction the model does not know could overwrite.
    fn clear(&mut self, ins: &Insn) {
        // The decoder gives an LDS write the unused destination field, and an
        // instruction without a destination overwrites nothing the replay tracks.
        if ins.dst.is_empty() || ins.mnemonic == "v_nop" || mesh_lds::access(ins) == Some(true) {
            return;
        }
        // `v_readlane_b32` names an SGPR in the vector destination field.
        let scalar_dst = ins.mnemonic == "v_readlane_b32";
        let width = if scalar_dst { 1 } else { span(ins) };
        for dst in &ins.dst {
            let base = match *dst {
                Opnd::Vgpr(n) if scalar_dst => Reg::S(n),
                Opnd::Vgpr(n) => Reg::V(n),
                Opnd::Sgpr(n) => Reg::S(n),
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
                | Opnd::Temp(_) => continue,
            };
            for k in 0..width {
                let n = u8::try_from(k).unwrap_or(u8::MAX);
                self.store(
                    match base {
                        Reg::V(first) => Reg::V(first.saturating_add(n)),
                        Reg::S(first) => Reg::S(first.saturating_add(n)),
                    },
                    None,
                );
            }
        }
        // An image or global write fills a range the decoder does not size.
        if matches!(ins.enc, Enc::Mimg | Enc::Flat)
            && let Some(Opnd::Vgpr(base)) = ins.dst.first()
        {
            for n in *base..=base.saturating_add(3) {
                self.store(Reg::V(n), None);
            }
        }
    }
}

/// Whether every lane holds `want`.
fn holds(val: &Val, want: u32) -> bool {
    match val {
        Val::Uniform(u) => *u == want,
        Val::Varying(v) => v.iter().all(|x| *x == want),
    }
}

/// Whether every lane of the group holds `want`, whatever lanes were read: a
/// value built only from uniform inputs is the same in all of them.
fn uniform(val: &Val, want: u32) -> bool {
    matches!(val, Val::Uniform(u) if *u == want)
}

/// Whether control leaves the straight-line prologue at `op`.
fn is_branch(op: &Insn) -> bool {
    let m = op.mnemonic.as_str();
    m.starts_with("s_branch")
        || m.starts_with("s_cbranch")
        || matches!(
            m,
            "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_call_i32" | "s_endpgm" | "s_trap" | "s_rfe_b64"
        )
}

/// Whether `op` leaves a host thread unable to stand for one logical lane: the
/// replay counts lanes the way the emitter does, with the whole wave present.
fn ends_the_wave(op: &Insn) -> bool {
    op.mnemonic.contains("exec")
        || op.mnemonic.starts_with("v_cmpx")
        || op.dst.iter().any(|dst| matches!(dst, Opnd::ExecLo | Opnd::ExecHi))
}

/// Group identifiers that set every bit of the 16-bit group dimension on its
/// own, so a value that equals the identifier for each of them is a candidate,
/// together with the runs an addition needs to carry.
fn samples() -> Vec<u32> {
    let mut out: Vec<u32> = (0..16).map(|bit| 1 << bit).collect();
    out.extend([0, 0x2, 0x3, 0xff, 0x100, 0xff_ff]);
    out.sort_unstable();
    out.dedup();
    out
}

/// Whether the prologue computes the group identifier and the logical lane with
/// instructions `canonical` does not know.
pub(super) fn equivalent(body: &[Insn], group_shift: u32, lane_index: Opnd) -> bool {
    // A group is 128 or 256 lanes, one per vertex.
    if !(1..=16).contains(&group_shift) {
        return false;
    }
    let end = body.iter().position(is_branch).unwrap_or(body.len());
    let region = &body[..end];
    if region.iter().any(ends_the_wave) {
        return false;
    }
    let Some(target) = reg(lane_index) else {
        return false;
    };
    let lanes = 1u32 << group_shift;
    // The register the export sequence reads must hold the logical lane, and
    // keep holding it until the prologue ends.
    let expected = Val::Varying((0..lanes).collect());
    for group in [0, 1, 0xff_ff] {
        let mut replay = Replay::new(group_shift, group, &(0..lanes).collect::<Vec<_>>());
        replay.run(region);
        if replay.value(target) != Some(&expected) {
            return false;
        }
    }
    if body[end..].iter().any(|op| writes(op, lane_index)) {
        return false;
    }
    // Some instruction must produce the group identifier itself. Each bit on its
    // own is only a candidate: a value that matches there can still differ where
    // two bits meet, so the candidates are then checked against every identifier,
    // with only the one lane an identifier is the same in all of.
    let edges = [0, lanes - 1];
    let mut candidates: Option<Vec<bool>> = None;
    for group in samples() {
        let mut replay = Replay::new(group_shift, group, &edges);
        replay.run(region);
        let produced: Vec<bool> =
            replay.produced.iter().map(|p| p.as_ref().is_some_and(|(_, v)| holds(v, group))).collect();
        candidates = Some(match candidates {
            None => produced,
            Some(previous) => previous.iter().zip(&produced).map(|(a, b)| *a && *b).collect(),
        });
    }
    let candidates = candidates.unwrap_or_default();
    let mut sweep = Replay::new(group_shift, 0, &[0]);
    (0..candidates.len()).filter(|index| candidates[*index]).any(|index| {
        // Nothing after the instruction that produces the identifier can change
        // the value it produced.
        let up_to = &region[..=index];
        (0..=0xffffu32).all(|group| {
            sweep.reset(group);
            sweep.run(up_to);
            sweep.produced.get(index).is_some_and(|p| p.as_ref().is_some_and(|(_, v)| uniform(v, group)))
        })
    })
}
