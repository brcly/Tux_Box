//! Whole-wave facts the HLSL takes by wave intrinsics: ballots of lane masks
//! captured after the instruction that writes them (`mask_ballots`), lane
//! counts (`vote_defs`, `tb_count_lanes`), the reduction EXECZ guards, and
//! `v_mbcnt`.
use super::Lowering;
use super::ir::Reg;
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Predicate, Value};

/// VCC's number among the ballot registers (`mask_ballots::VCC`).
const VCC: u8 = 106;

/// The ballot register of a mask word the HLSL captures (`mask_ballots::register`).
fn ballot_register(o: &Opnd) -> Option<u8> {
    match *o {
        Opnd::Sgpr(n) => Some(n),
        Opnd::VccLo => Some(VCC),
        Opnd::VccHi => Some(VCC + 1),
        Opnd::Vgpr(_)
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

impl Lowering<'_, '_> {
    /// After instruction `i`: the ballots and lane counts the HLSL takes there
    /// (`mask_ballots::capture`, `vote_defs`).
    pub(super) fn after_instruction(&mut self, i: usize, block: usize) -> Result<(), String> {
        let em = self.em;
        if let Some(ballots) = em.mask_ballots.as_ref()
            && let Some(defs) = ballots.defs.get(&i)
        {
            for &n in defs {
                let mask = if n == VCC { Reg::VccLo } else { Reg::S(n) };
                let word = self.body.read(mask, block);
                let bit = self.low_bit(block, word, true);
                let [x, y] = self.ballot(block, bit);
                self.body.write(Reg::Ballot(n), block, x);
                if ballots.width == 64 {
                    self.body.write(Reg::Ballot(n.checked_add(1).ok_or("direct: ballot past s255")?), block, y);
                }
            }
        }
        // Lockstep: the condition code an instruction sets, voted for the wave,
        // or the lane count it takes (`lockstep::Vote`).
        if let Some(vote) = em.lockstep.as_ref().and_then(|proof| proof.votes.get(&i)) {
            let mask = self.read(block, &vote.mask)?;
            let bit = self.low_bit(block, mask, true);
            let flag = if vote.count {
                let d = *em.insns[i].dst.first().ok_or("direct: lane count without a destination")?;
                let count = self.count_bits_wave(block, bit);
                self.write_scalar(block, &d, count)?;
                let zero = self.dx.i32(0);
                self.compare(block, Predicate::Ne, count, zero)
            } else {
                let any = self.wave_any_true(block, bit);
                if vote.none {
                    let i1 = self.dx.t.i1;
                    let yes = self.dx.int(i1, 1);
                    self.body.push(block, tuxbox_dxil::module::Instruction::Binary(BinOp::Xor, any, yes), Some(i1))
                } else {
                    any
                }
            };
            let scc = self.zext(block, flag);
            self.body.write(Reg::Scc, block, scc);
        }
        if em.vote_defs.contains(&i) {
            let mask = self.read(block, &em.insns[i].dst[0])?;
            let bit = self.low_bit(block, mask, true);
            let count = self.count_bits_wave(block, bit);
            self.body.write(Reg::Vote(u32::try_from(i).map_err(|_| "direct: program too long")?), block, count);
        }
        Ok(())
    }

    /// `WaveActiveCountBits(condition)`.
    fn count_bits_wave(&mut self, block: usize, condition: Value) -> Value {
        let (i32, i1) = (self.dx.t.i32, self.dx.t.i1);
        let f = self.dx.op("dx.op.waveAllOp", i32, &[i1], &[Attr::NoUnwind]);
        let call = self.dx.call(f, 135, &[condition]);
        self.dx.uses_wave_ops();
        self.body.push(block, call, Some(i32))
    }

    /// The mask word instruction `i` reads through `o` when the HLSL reads a
    /// captured ballot there instead (`mask_ballots::word`).
    pub(super) fn mask_word(&mut self, i: usize, block: usize, o: &Opnd) -> Option<Value> {
        let ballots = self.em.mask_ballots.as_ref().filter(|b| b.uses.contains(&i))?;
        let wide = ballots.width == 64;
        match o {
            Opnd::ExecLo | Opnd::ExecHi => {
                if *o == Opnd::ExecHi && !wide {
                    return Some(self.dx.i32(0));
                }
                let active = self.active(block);
                let [x, y] = self.ballot(block, active);
                Some(if *o == Opnd::ExecLo { x } else { y })
            }
            other @ (Opnd::Sgpr(_)
            | Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_)) => ballot_register(other).map(|n| self.body.read(Reg::Ballot(n), block)),
        }
    }

    /// The wave's word of a mask whose lanes instruction `i` counts or finds the
    /// first of under lockstep (`lockstep::word`): `mask` names the low word.
    pub(super) fn lockstep_word(&mut self, i: usize, block: usize, mask: &Opnd, high: bool) -> Option<Value> {
        self.em.lockstep.as_ref().filter(|proof| proof.ballots.contains(&i))?;
        let (mask, high) = if *mask == Opnd::ExecHi { (Opnd::ExecLo, true) } else { (*mask, high) };
        let value = self.read(block, &mask).ok()?;
        let bit = self.low_bit(block, value, true);
        let [x, y] = self.ballot(block, bit);
        Some(if high { y } else { x })
    }

    /// A mask word as the HLSL reads it for counting: a captured ballot, else
    /// under lockstep the wave's ballot of the low word's bits.
    pub(super) fn counted_word(&mut self, i: usize, block: usize, low: &Opnd, high: bool) -> Option<Value> {
        let named = if high { crate::hlsl::hi(low) } else { *low };
        if let Some(word) = self.mask_word(i, block, &named) {
            return Some(word);
        }
        self.lockstep_word(i, block, low, high)
    }

    /// `tb_count_lanes`: the lane count its vote took, and SCC.
    pub(super) fn count_lanes(&mut self, i: usize, ins: &Insn, block: usize) -> Result<usize, String> {
        let def = *self.em.vote_uses.get(&i).ok_or("direct: lane count without its predicate")?;
        let count = self.body.read(Reg::Vote(u32::try_from(def).map_err(|_| "direct: program too long")?), block);
        let d = ins.dst[0];
        self.write_scalar(block, &d, count)?;
        let zero = self.dx.i32(0);
        let set = self.compare(block, Predicate::Ne, count, zero);
        let flag = self.zext(block, set);
        self.body.write(Reg::Scc, block, flag);
        Ok(block)
    }

    /// A reduction's EXECZ guard: taken when no lane of the wave is in EXEC.
    pub(super) fn execz_guard(&mut self, block: usize) -> Value {
        let active = self.active(block);
        let any = self.wave_any_true_value(block, active);
        let i1 = self.dx.t.i1;
        let yes = self.dx.int(i1, 1);
        self.body.push(block, tuxbox_dxil::module::Instruction::Binary(BinOp::Xor, any, yes), Some(i1))
    }

    /// `v_mbcnt_lo/hi_u32_b32` (`emit_vec`): the mask's bits below this lane's
    /// number in its word, added to the second source.
    pub(super) fn mbcnt(&mut self, i: usize, ins: &Insn, block: usize) -> Result<usize, String> {
        let em = self.em;
        let m = ins.mnemonic.as_str();
        let (s, d) = (&ins.src, ins.dst[0]);
        let b = self.read(block, &s[1])?;
        if crate::hlsl::lone_lane::on() {
            self.write_vector(block, &d, b)?;
            return Ok(block);
        }
        if em.single_wave32 && m == "v_mbcnt_lo_u32_b32" && s[0] == Opnd::ConstInt(-1) {
            // The lanes below this one are the threads before it (`tb_lane`).
            let lane = self.group_lane(block);
            let value = self.bin(block, BinOp::Add, b, lane);
            self.write_vector(block, &d, value)?;
            return Ok(block);
        }
        if em.indexed_lane && s[0] == Opnd::ConstInt(-1) {
            // The lanes below this one in its guest wave, by its group number.
            let group_lane = self.group_lane(block);
            let (k31, k63, k32) = (self.dx.i32(31), self.dx.i32(63), self.dx.i32(32));
            let lane = match (em.indexed_lane_wave32, m == "v_mbcnt_lo_u32_b32") {
                (true, true) => self.bin(block, BinOp::And, group_lane, k31),
                (true, false) => self.dx.i32(0),
                (false, true) => self.bin(block, BinOp::And, group_lane, k63),
                (false, false) => {
                    let within = self.bin(block, BinOp::And, group_lane, k63);
                    let up = self.compare(block, Predicate::Ugt, within, k32);
                    let top = self.select(block, up, within, k32);
                    self.bin(block, BinOp::Sub, top, k32)
                }
            };
            let a = self.read(block, &s[0])?;
            let one = self.dx.i32(1);
            let shifted = self.masked_shift(block, BinOp::Shl, one, lane);
            let below = self.bin(block, BinOp::Sub, shifted, one);
            let all = self.dx.i32(u32::MAX);
            let wide = self.compare(block, Predicate::Uge, lane, k32);
            let below = self.select(block, wide, all, below);
            let bits = self.bin(block, BinOp::And, a, below);
            let count = self.countbits(block, bits);
            let v = self.bin(block, BinOp::Add, b, count);
            self.write_vector(block, &d, v)?;
            return Ok(block);
        }
        if em.indexed_lane
            && (matches!(s[0], Opnd::VccLo | Opnd::VccHi)
                || (!em.indexed_lane_wave32 && matches!(s[0], Opnd::ExecLo | Opnd::ExecHi)))
        {
            return Err("direct: indexed-lane v_mbcnt with a lane mask not ported".into());
        }
        let lane = self.lane_index(block);
        let lane = if m == "v_mbcnt_lo_u32_b32" {
            lane
        } else {
            let thirty_two = self.dx.i32(32);
            let at_least = self.compare(block, Predicate::Ugt, lane, thirty_two);
            let top = self.select(block, at_least, lane, thirty_two);
            self.bin(block, BinOp::Sub, top, thirty_two)
        };
        let a = if matches!(s[0], Opnd::ExecLo | Opnd::ExecHi) && !em.resolve_wave32 {
            // Each lane holds only its own EXEC bit; the console reads the wave's mask.
            let active = self.active(block);
            let [x, y] = self.ballot(block, active);
            if s[0] == Opnd::ExecLo { x } else { y }
        } else if let Some(word) =
            self.mask_word(i, block, &s[0]).or_else(|| self.lockstep_word(i, block, &s[0], false))
        {
            word
        } else {
            self.read(block, &s[0])?
        };
        // `low_mask(lane)`: the bits below the lane, all of them from 32 up.
        let one = self.dx.i32(1);
        let shifted = self.masked_shift(block, BinOp::Shl, one, lane);
        let below = self.bin(block, BinOp::Sub, shifted, one);
        let (thirty_two, all) = (self.dx.i32(32), self.dx.i32(u32::MAX));
        let wide = self.compare(block, Predicate::Uge, lane, thirty_two);
        let below = self.select(block, wide, all, below);
        let bits = self.bin(block, BinOp::And, a, below);
        let count = self.countbits(block, bits);
        let v = self.bin(block, BinOp::Add, b, count);
        self.write_vector(block, &d, v)?;
        Ok(block)
    }
}
