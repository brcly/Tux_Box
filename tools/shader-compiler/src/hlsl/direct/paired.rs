//! Paired wave64 (`paired_wave64.rs`): console wave64 compute on a host with
//! 32-lane waves. Host thread `n` runs console lanes `n` and `n + 32`. Scalar
//! registers and lane masks keep their full console values; a vector
//! instruction is lowered once for each lane, on that lane's registers
//! (`Lowering::half`) and with each mask it reads reduced to that lane's bit,
//! and the masks it writes are rebuilt from both lanes' bits by ballot.
use super::Lowering;
use super::ir::Reg;
use crate::rdna2::{Enc, Opnd};
use tuxbox_dxil::module::{BinOp, Predicate, Value};

/// A lane mask's two words as registers.
type Mask = (Reg, Reg);

/// Encodings that run per lane (`paired_wave64::per_lane`).
pub(super) fn per_lane(encoding: Enc) -> bool {
    matches!(
        encoding,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Ds
    )
}

/// The two words of the lane mask `operand` names (`mask_words`).
fn mask_words(operand: &Opnd) -> Option<Mask> {
    match *operand {
        Opnd::Sgpr(n) => Some((Reg::S(n), Reg::S(n.checked_add(1)?))),
        Opnd::VccLo => Some((Reg::VccLo, Reg::VccHi)),
        Opnd::ExecLo => Some((Reg::ExecLo, Reg::ExecHi)),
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

/// Whether `operand` names either word of `mask`.
fn names(operand: &Opnd, mask: Mask) -> bool {
    let reg = match *operand {
        Opnd::Sgpr(n) => Reg::S(n),
        Opnd::VccLo => Reg::VccLo,
        Opnd::VccHi => Reg::VccHi,
        Opnd::ExecLo => Reg::ExecLo,
        Opnd::ExecHi => Reg::ExecHi,
        Opnd::Vgpr(_)
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstInt(_)
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_) => return false,
    };
    reg == mask.0 || reg == mask.1
}

impl Lowering<'_, '_> {
    /// The paired prologue (`paired_wave64::prologue`): EXEC covers the
    /// console wave, the upper lanes past a part-wave group start outside it,
    /// and each lane's `v0`-`v2` continue the group's numbering.
    pub(super) fn paired_prologue(&mut self) -> Result<(), String> {
        let [x, y, z] = crate::hlsl::compute_group(self.em.ex);
        let threads = x * y * z;
        let half = crate::hlsl::paired_wave64::HALF_WAVE;
        let upper =
            if crate::hlsl::paired_wave64::part_wave(threads) { (1u32 << (threads - half)) - 1 } else { u32::MAX };
        let (all, upper) = (self.dx.i32(u32::MAX), self.dx.i32(upper));
        self.body.set_initial(Reg::ExecLo, all);
        self.body.set_initial(Reg::ExecHi, upper);
        let pair = self.lane_index(0);
        self.pair = Some(pair);
        let i32 = self.dx.t.i32;
        let thread = self.dx.op(
            "dx.op.threadIdInGroup.i32",
            i32,
            &[i32],
            &[tuxbox_dxil::module::Attr::NoUnwind, tuxbox_dxil::module::Attr::ReadNone],
        );
        let zero = self.dx.i32(0);
        let call = self.dx.call(thread, 95, &[zero]);
        let gtid = self.body.push(0, call, Some(i32));
        let (thirty_two, sixty_four) = (self.dx.i32(32), self.dx.i32(64));
        let wave = self.udiv(0, gtid, thirty_two);
        let first = self.bin(0, BinOp::Mul, wave, sixty_four);
        let base = self.bin(0, BinOp::Add, first, pair);
        let (xv, yv, xy) = (self.dx.i32(x), self.dx.i32(y), self.dx.i32(x * y));
        // A program that takes derivatives in a group with rows has its threads
        // two by two: lanes 4k to 4k+3 are block k, left to right, then down.
        let blocks = self.derivatives && y > 1;
        for lane in 0..2u8 {
            let offset = self.dx.i32(32 * u32::from(lane));
            let flat = self.bin(0, BinOp::Add, base, offset);
            let (v0, v1, v2) = if blocks {
                let (one, two, four, across) = (self.dx.i32(1), self.dx.i32(2), self.dx.i32(4), self.dx.i32(x / 2));
                let quad = self.udiv(0, flat, four);
                let column = self.urem(0, quad, across);
                let column = self.bin(0, BinOp::Mul, column, two);
                let right = self.bin(0, BinOp::And, flat, one);
                let v0 = self.bin(0, BinOp::Add, column, right);
                let row = self.udiv(0, quad, across);
                let row = self.bin(0, BinOp::Mul, row, two);
                let down = self.bin(0, BinOp::LShr, flat, one);
                let down = self.bin(0, BinOp::And, down, one);
                let v1 = self.bin(0, BinOp::Add, row, down);
                (v0, v1, self.dx.i32(0))
            } else {
                let v0 = self.urem(0, flat, xv);
                let row = self.udiv(0, flat, xv);
                let v1 = self.urem(0, row, yv);
                (v0, v1, self.udiv(0, flat, xy))
            };
            let regs = if lane == 0 { [Reg::V(0), Reg::V(1), Reg::V(2)] } else { [Reg::Vh(0), Reg::Vh(1), Reg::Vh(2)] };
            for (reg, value) in regs.into_iter().zip([v0, v1, v2]) {
                self.body.set_initial(reg, value);
            }
        }
        Ok(())
    }

    /// The host thread group: half the console's, a whole host wave for a
    /// part-wave group.
    pub(super) fn paired_threads(&self) -> [u32; 3] {
        let [x, y, z] = crate::hlsl::compute_group(self.em.ex);
        let threads = x * y * z;
        let half = crate::hlsl::paired_wave64::HALF_WAVE;
        [if crate::hlsl::paired_wave64::part_wave(threads) { half } else { threads / 2 }, 1, 1]
    }

    /// This lane's bit of mask word `word`.
    pub(super) fn pair_bit(&mut self, block: usize, word: Value) -> Value {
        let pair = self.pair.expect("the paired prologue set the lane");
        let shifted = self.masked_shift(block, BinOp::LShr, word, pair);
        let one = self.dx.i32(1);
        self.bin(block, BinOp::And, shifted, one)
    }

    /// A per-lane instruction in paired wave64 (`paired_wave64::emit`).
    pub(super) fn paired_lane(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        if matches!(m, "v_readfirstlane_b32" | "v_readlane_b32") && ins.aux.sdwa.is_none() {
            return self.paired_read_lane(i, block);
        }
        if matches!(m, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") && ins.aux.sdwa.is_none() {
            return self.paired_mbcnt(i, block);
        }
        if m == "v_writelane_b32" && ins.aux.sdwa.is_none() {
            return self.paired_write_lane(i, block);
        }
        if m == "ds_swizzle_b32" {
            return self.paired_swizzle(i, block);
        }
        if super::tables::paired_relative_move(m) {
            return self.paired_relative(ins, block);
        }
        if matches!(m, "v_permlane16_b32" | "v_permlanex16_b32") {
            return self.paired_permlane(i, block);
        }
        // A DPP source reads a neighbour's register (`dpp8`, `dpp16`); a DPP16
        // instruction writes only the lanes its row and bank masks enable.
        let mut moved: Option<([Value; 2], Option<[Value; 2]>)> = None;
        if ins.op < 0x7f00
            && let Some(&Opnd::Raw(code @ (233 | 234 | 250))) = ins.src.first()
        {
            moved = Some(if code == 250 {
                self.paired_dpp16(i, block)?
            } else {
                (self.paired_dpp8(i, block, code == 234)?, None)
            });
        }
        let cross_lane = matches!(m, "v_readfirstlane_b32" | "v_readlane_b32" | "v_writelane_b32")
            || m.starts_with("v_mbcnt")
            || m.contains("permlane")
            || m.contains("swizzle")
            || m.starts_with("tb_")
            || m.starts_with("ds_append")
            || m.starts_with("ds_consume")
            || m.starts_with("ds_ordered")
            || m.starts_with("v_movrel")
            || m.starts_with("v_swaprel")
            || ins.op >= 0x7f00
            || (moved.is_none() && matches!(ins.src.first(), Some(Opnd::Raw(_))));
        if cross_lane {
            return Err(format!("direct: paired {m} not ported"));
        }
        // The masks the instruction writes: its mask destinations, the implied
        // EXEC of v_cmpx and VCC of VOP2 carries, a VOP3 carry-out.
        let mut written: Vec<Mask> =
            if m.starts_with("v_cmpx_") { Vec::new() } else { ins.dst.iter().filter_map(mask_words).collect() };
        let implied = if m.starts_with("v_cmpx_") {
            Some(Opnd::ExecLo)
        } else if ins.enc == Enc::Vop2 && (m.contains("_co_") || m.ends_with("_co_u32")) {
            Some(Opnd::VccLo)
        } else {
            None
        };
        let carries = m.contains("_co_") || m.ends_with("_co_u32") || matches!(m, "v_mad_u64_u32" | "v_mad_i64_i32");
        let carry_out = if ins.enc == Enc::Vop3 && carries {
            match (ins.raw[0] >> 8) & 0x7f {
                c @ 0..=105 => Some(Opnd::Sgpr(u8::try_from(c).expect("0..=105"))),
                106 => Some(Opnd::VccLo),
                _ => None,
            }
        } else {
            None
        };
        for words in [carry_out, implied].iter().flatten().filter_map(mask_words) {
            if !written.contains(&words) {
                written.push(words);
            }
        }
        // The masks it reads as masks: VCC (unless a value), EXEC, a select's mask.
        let mut read: Vec<Mask> = vec![(Reg::VccLo, Reg::VccHi), (Reg::ExecLo, Reg::ExecHi)];
        let selects = m.starts_with("v_cndmask") || m.contains("_co_ci_");
        let values: Vec<&Opnd> =
            ins.src.iter().enumerate().filter(|&(k, _)| !selects || k != 2).map(|(_, o)| o).collect();
        if values.iter().any(|o| matches!(o, Opnd::ExecLo | Opnd::ExecHi)) {
            return Err(format!("direct: paired {m} reads EXEC as a value"));
        }
        if values.iter().any(|o| matches!(o, Opnd::VccLo | Opnd::VccHi)) {
            let implicit = m.starts_with("v_div_fmas") || (selects && ins.src.get(2).is_none_or(|o| *o == Opnd::VccLo));
            if implicit {
                return Err(format!("direct: paired {m} reads VCC as a mask and as a value"));
            }
            read.remove(0);
        }
        if selects
            && let Some(Opnd::Sgpr(mask)) = ins.src.get(2)
            && values.iter().any(|o| matches!(o, Opnd::Sgpr(n) if *n == *mask || *n == *mask + 1))
        {
            return Err(format!("direct: paired {m} reads s{mask} as a mask and as a value"));
        }
        if selects
            && let Some(words) = ins.src.get(2).and_then(mask_words)
            && !read.contains(&words)
        {
            read.push(words);
        }
        // A written mask the instruction also reads as a value starts from that value.
        let sourced: Vec<Mask> =
            written.iter().copied().filter(|w| !read.contains(w) && values.iter().any(|o| names(o, *w))).collect();
        let mut shadowed = read.clone();
        for w in &written {
            if !shadowed.contains(w) {
                shadowed.push(*w);
            }
        }
        // The full words before the instruction.
        let saved: Vec<(Mask, [Value; 2])> = shadowed
            .iter()
            .map(|&(lo, hi)| ((lo, hi), [self.body.read(lo, block), self.body.read(hi, block)]))
            .collect();
        let old_exec = [self.body.read(Reg::ExecLo, block), self.body.read(Reg::ExecHi, block)];
        let zero = self.dx.i32(0);
        let mut bits: Vec<[Value; 2]> = vec![[zero; 2]; written.len()];
        let mut block = block;
        let moved_operand = self.temporary();
        for half in 0..2u8 {
            for &((lo, hi), [full_lo, full_hi]) in &saved {
                let (mut low, high) = if read.contains(&(lo, hi)) {
                    let word = if half == 0 { full_lo } else { full_hi };
                    (self.pair_bit(block, word), zero)
                } else if sourced.contains(&(lo, hi)) {
                    (full_lo, full_hi)
                } else {
                    (zero, zero)
                };
                if let (Reg::ExecLo, Some((_, Some(writes)))) = (lo, moved) {
                    low = self.bin(block, BinOp::And, low, writes[usize::from(half)]);
                }
                self.body.write(lo, block, low);
                self.body.write(hi, block, high);
            }
            self.half = half;
            let result = match moved {
                Some((values, _)) => {
                    // The instruction on the neighbour's value in place of its first source.
                    self.write_scalar(block, &moved_operand, values[usize::from(half)])?;
                    let mut copy = ins.clone();
                    copy.src[0] = moved_operand;
                    self.vector(&copy, block)
                }
                None => self.instruction(i, block),
            };
            self.half = 0;
            block = result?;
            for (k, &(lo, _)) in written.iter().enumerate() {
                let word = self.body.read(lo, block);
                bits[k][usize::from(half)] = self.low_bit(block, word, true);
            }
            for &((lo, hi), [full_lo, full_hi]) in &saved {
                self.body.write(lo, block, full_lo);
                self.body.write(hi, block, full_hi);
            }
        }
        // Inactive lanes write zero; a compare into EXEC already holds the old mask.
        for (k, &(lo, hi)) in written.iter().enumerate() {
            let low = self.ballot(block, bits[k][0])[0];
            let high = self.ballot(block, bits[k][1])[0];
            let low = self.bin(block, BinOp::And, low, old_exec[0]);
            let high = self.bin(block, BinOp::And, high, old_exec[1]);
            self.body.write(lo, block, low);
            self.body.write(hi, block, high);
        }
        Ok(block)
    }

    /// Console lane `from`'s value of VGPR `register`, from the host half
    /// that holds it (`from_lane`), and whether that lane is in EXEC (`source_active`).
    fn read_lane_register(&mut self, block: usize, register: u8, from: Value) -> (Value, Value) {
        let (k31, k32) = (self.dx.i32(31), self.dx.i32(32));
        let at = self.bin(block, BinOp::And, from, k31);
        let low = self.body.read(Reg::V(register), block);
        let high = self.body.read(Reg::Vh(register), block);
        let low = self.read_lane(block, low, at);
        let high = self.read_lane(block, high, at);
        let lower = self.compare(block, Predicate::Ult, from, k32);
        let value = self.select(block, lower, low, high);
        let (el, eh) = (self.body.read(Reg::ExecLo, block), self.body.read(Reg::ExecHi, block));
        let word = self.select(block, lower, el, eh);
        let bit = self.masked_shift(block, BinOp::LShr, word, at);
        let one = self.dx.i32(1);
        let bit = self.bin(block, BinOp::And, bit, one);
        let zero = self.dx.i32(0);
        (value, self.compare(block, Predicate::Ne, bit, zero))
    }

    /// This host thread's console lane in half `half`.
    fn console_lane(&mut self, block: usize, half: u32) -> Value {
        let pair = self.pair.expect("the paired prologue set the lane");
        let offset = self.dx.i32(32 * half);
        self.bin(block, BinOp::Add, pair, offset)
    }

    /// `v_writelane_b32` in paired wave64: the console lane the scalar names
    /// takes the value, whatever its EXEC bit.
    fn paired_write_lane(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let ins = &self.em.insns[i];
        let Some(Opnd::Vgpr(n)) = ins.dst.first().copied() else {
            return Err("direct: paired writelane destination".into());
        };
        let value = self.read(block, &ins.src[0])?;
        let lane = self.read(block, &ins.src[1])?;
        let k63 = self.dx.i32(63);
        let lane = self.bin(block, BinOp::And, lane, k63);
        for (half, reg) in [(0u32, Reg::V(n)), (1, Reg::Vh(n))] {
            let me = self.console_lane(block, half);
            let here = self.compare(block, Predicate::Eq, lane, me);
            let old = self.body.read(reg, block);
            let new = self.select(block, here, value, old);
            self.body.write(reg, block, new);
        }
        Ok(block)
    }

    /// `ds_swizzle_b32` in paired wave64 (`paired_wave64::ds_swizzle`).
    fn paired_swizzle(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let ins = &self.em.insns[i];
        let mode = crate::rdna2::low_word(ins.aux.imm);
        let quad = mode & 0x8000 != 0;
        if ins.raw[0] & 0x3_0000 != 0 || (quad && mode & 0xff00 != 0x8000) {
            return Err("direct: paired DS swizzle encoding not ported".into());
        }
        let (Some(Opnd::Vgpr(to)), Some(Opnd::Vgpr(from))) = (ins.dst.first().copied(), ins.src.first().copied())
        else {
            return Err("direct: paired ds_swizzle operands".into());
        };
        let zero = self.dx.i32(0);
        let mut values = [zero; 2];
        for half in 0..2u32 {
            let me = self.console_lane(block, half);
            let partner = if quad {
                let (three, two) = (self.dx.i32(3), self.dx.i32(2));
                let start = self.dx.i32(!3);
                let base = self.bin(block, BinOp::And, me, start);
                let within = self.bin(block, BinOp::And, me, three);
                let at = self.bin(block, BinOp::Mul, within, two);
                let pattern = self.dx.i32(mode & 255);
                let pick = self.bin(block, BinOp::LShr, pattern, at);
                let pick = self.bin(block, BinOp::And, pick, three);
                self.bin(block, BinOp::Or, base, pick)
            } else {
                let start = self.dx.i32(!31);
                let base = self.bin(block, BinOp::And, me, start);
                let (and, or, xor) =
                    (self.dx.i32(mode & 31), self.dx.i32((mode >> 5) & 31), self.dx.i32((mode >> 10) & 31));
                let kept = self.bin(block, BinOp::And, me, and);
                let set = self.bin(block, BinOp::Or, kept, or);
                let moved = self.bin(block, BinOp::Xor, set, xor);
                self.bin(block, BinOp::Or, base, moved)
            };
            let (value, active) = self.read_lane_register(block, from, partner);
            values[half as usize] = self.select(block, active, value, zero);
        }
        // Both lanes are read before either is written.
        let (el, eh) = (self.body.read(Reg::ExecLo, block), self.body.read(Reg::ExecHi, block));
        for (half, reg, word) in [(0usize, Reg::V(to), el), (1, Reg::Vh(to), eh)] {
            let bit = self.pair_bit(block, word);
            let on = self.compare(block, Predicate::Ne, bit, zero);
            let old = self.body.read(reg, block);
            let new = self.select(block, on, values[half], old);
            self.body.write(reg, block, new);
        }
        Ok(block)
    }

    /// `v_permlane16_b32` / `v_permlanex16_b32` in paired wave64
    /// (`paired_wave64::permlane`): each lane reads the lane its row's
    /// selector nibble names, in its own row or the other of the pair.
    fn paired_permlane(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let ins = &self.em.insns[i];
        let flags = (ins.raw[0] >> 11) & 0xf;
        if flags & 4 != 0 || ins.aux.mask != 0 || ins.aux.imm != 0 || ins.aux.imm2 != 0 {
            return Err("direct: paired permlane modifiers not ported".into());
        }
        let (fetch_inactive, zero_inactive) = (flags & 1 != 0, flags & 2 != 0);
        let (Some(Opnd::Vgpr(to)), Some(Opnd::Vgpr(from))) = (ins.dst.first().copied(), ins.src.first().copied())
        else {
            return Err("direct: paired permlane operands".into());
        };
        let (low, high) = (self.read(block, &ins.src[1])?, self.read(block, &ins.src[2])?);
        let across = ins.mnemonic == "v_permlanex16_b32";
        let zero = self.dx.i32(0);
        let mut found = Vec::new();
        for half in 0..2u32 {
            let me = self.console_lane(block, half);
            let (eight, seven, four, fifteen) = (self.dx.i32(8), self.dx.i32(7), self.dx.i32(4), self.dx.i32(15));
            let upper = self.bin(block, BinOp::And, me, eight);
            let upper = self.compare(block, Predicate::Ne, upper, zero);
            let word = self.select(block, upper, high, low);
            let within = self.bin(block, BinOp::And, me, seven);
            let at = self.bin(block, BinOp::Mul, within, four);
            let shifted = self.masked_shift(block, BinOp::LShr, word, at);
            let selector = self.bin(block, BinOp::And, shifted, fifteen);
            let start = self.dx.i32(!15);
            let mut base = self.bin(block, BinOp::And, me, start);
            if across {
                let sixteen = self.dx.i32(16);
                base = self.bin(block, BinOp::Xor, base, sixteen);
            }
            let partner = self.bin(block, BinOp::Or, base, selector);
            found.push(self.read_lane_register(block, from, partner));
        }
        // Both lanes are read before either is written.
        let (el, eh) = (self.body.read(Reg::ExecLo, block), self.body.read(Reg::ExecHi, block));
        for (half, reg, word) in [(0usize, Reg::V(to), el), (1, Reg::Vh(to), eh)] {
            let (value, source) = found[half];
            let bit = self.pair_bit(block, word);
            let mut on = self.compare(block, Predicate::Ne, bit, zero);
            let value = if fetch_inactive {
                value
            } else if zero_inactive {
                self.select(block, source, value, zero)
            } else {
                on = self.both(block, on, source);
                value
            };
            let old = self.body.read(reg, block);
            let new = self.select(block, on, value, old);
            self.body.write(reg, block, new);
        }
        Ok(block)
    }

    /// A DPP8 source (`paired_wave64::dpp8`): each lane's neighbour in its
    /// group of eight; 0 from a lane outside EXEC unless FI fetches it.
    fn paired_dpp8(&mut self, i: usize, block: usize, fetch_inactive: bool) -> Result<[Value; 2], String> {
        let ins = &self.em.insns[i];
        if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) {
            return Err("direct: paired DPP8 outside a short encoding".into());
        }
        let control = *ins.raw.get(1).ok_or("direct: DPP8 without its control word")?;
        let (register, selectors) = (u8::try_from(control & 0xff).expect("a byte"), control >> 8);
        let zero = self.dx.i32(0);
        let mut values = [zero; 2];
        for half in 0..2u32 {
            let me = self.console_lane(block, half);
            let (seven, three) = (self.dx.i32(7), self.dx.i32(3));
            let start = self.dx.i32(!7);
            let base = self.bin(block, BinOp::And, me, start);
            let within = self.bin(block, BinOp::And, me, seven);
            let at = self.bin(block, BinOp::Mul, within, three);
            let pattern = self.dx.i32(selectors);
            let pick = self.bin(block, BinOp::LShr, pattern, at);
            let pick = self.bin(block, BinOp::And, pick, seven);
            let partner = self.bin(block, BinOp::Or, base, pick);
            let (value, active) = self.read_lane_register(block, register, partner);
            values[half as usize] = if fetch_inactive { value } else { self.select(block, active, value, zero) };
        }
        Ok(values)
    }

    /// A DPP16 source (`paired_wave64::dpp16`): the values, and which lanes write.
    fn paired_dpp16(&mut self, i: usize, block: usize) -> Result<([Value; 2], Option<[Value; 2]>), String> {
        let ins = &self.em.insns[i];
        if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2) {
            return Err("direct: paired DPP16 outside a short arithmetic encoding".into());
        }
        let control = *ins.raw.get(1).ok_or("direct: DPP16 without its control word")?;
        let (register, select) = (u8::try_from(control & 0xff).expect("a byte"), (control >> 8) & 0x1ff);
        let (fetch_inactive, zero_invalid) = (control & (1 << 18) != 0, control & (1 << 19) != 0);
        let (banks, rows) = ((control >> 24) & 0xf, control >> 28);
        if control & 0x00f0_0000 != 0 {
            return Err("direct: paired DPP16 source modifiers".into());
        }
        let zero = self.dx.i32(0);
        let (mut values, mut writes) = ([zero; 2], [zero; 2]);
        let i1 = self.dx.t.i1;
        for half in 0..2u32 {
            let me = self.console_lane(block, half);
            let count = select & 15;
            let k = |l: &mut Self, v: u32| l.dx.i32(v);
            let yes = self.dx.int(i1, 1);
            let (partner, inside) = match select {
                0..=0xff => {
                    let (three, two) = (k(self, 3), k(self, 2));
                    let start = k(self, !3);
                    let base = self.bin(block, BinOp::And, me, start);
                    let within = self.bin(block, BinOp::And, me, three);
                    let at = self.bin(block, BinOp::Mul, within, two);
                    let pattern = k(self, select);
                    let pick = self.bin(block, BinOp::LShr, pattern, at);
                    let pick = self.bin(block, BinOp::And, pick, three);
                    (self.bin(block, BinOp::Or, base, pick), yes)
                }
                0x101..=0x10f | 0x111..=0x11f => {
                    let (c, k15, k16, k63) = (k(self, count), k(self, 15), k(self, 16), k(self, 63));
                    let row = self.bin(block, BinOp::And, me, k15);
                    if select < 0x110 {
                        let moved = self.bin(block, BinOp::Add, me, c);
                        let partner = self.bin(block, BinOp::And, moved, k63);
                        let reach = self.bin(block, BinOp::Add, row, c);
                        (partner, self.compare(block, Predicate::Ult, reach, k16))
                    } else {
                        let moved = self.bin(block, BinOp::Sub, me, c);
                        let partner = self.bin(block, BinOp::And, moved, k63);
                        (partner, self.compare(block, Predicate::Uge, row, c))
                    }
                }
                0x121..=0x12f => {
                    let (c, k15) = (k(self, count), k(self, 15));
                    let start = k(self, !15);
                    let base = self.bin(block, BinOp::And, me, start);
                    let moved = self.bin(block, BinOp::Sub, me, c);
                    let within = self.bin(block, BinOp::And, moved, k15);
                    (self.bin(block, BinOp::Or, base, within), yes)
                }
                0x140 | 0x141 => {
                    let size = if select == 0x140 { 15 } else { 7 };
                    let mask = k(self, size);
                    let start = k(self, !size);
                    let base = self.bin(block, BinOp::And, me, start);
                    let within = self.bin(block, BinOp::And, me, mask);
                    let mirrored = self.bin(block, BinOp::Sub, mask, within);
                    (self.bin(block, BinOp::Or, base, mirrored), yes)
                }
                0x150..=0x15f => {
                    let start = k(self, !15);
                    let base = self.bin(block, BinOp::And, me, start);
                    let c = k(self, count);
                    (self.bin(block, BinOp::Or, base, c), yes)
                }
                0x160..=0x16f => {
                    let c = k(self, count);
                    (self.bin(block, BinOp::Xor, me, c), yes)
                }
                _ => return Err(format!("direct: paired DPP16 control {select:#x} not ported")),
            };
            let (value, active) = self.read_lane_register(block, register, partner);
            let valid = if fetch_inactive { inside } else { self.both(block, inside, active) };
            values[half as usize] = self.select(block, valid, value, zero);
            // `((rows >> (me >> 4)) & (banks >> (me & 3))) & 1`
            let (four, three, one) = (k(self, 4), k(self, 3), k(self, 1));
            let row = self.bin(block, BinOp::LShr, me, four);
            let rows_v = k(self, rows);
            let row_on = self.masked_shift(block, BinOp::LShr, rows_v, row);
            let bank = self.bin(block, BinOp::And, me, three);
            let banks_v = k(self, banks);
            let bank_on = self.masked_shift(block, BinOp::LShr, banks_v, bank);
            let enabled = self.bin(block, BinOp::And, row_on, bank_on);
            let enabled = self.bin(block, BinOp::And, enabled, one);
            writes[half as usize] = if zero_invalid {
                enabled
            } else {
                let v = self.zext(block, valid);
                self.bin(block, BinOp::And, enabled, v)
            };
        }
        Ok((values, Some(writes)))
    }

    /// A paired branch on VCC or EXEC tests the whole console mask.
    pub(super) fn paired_branch(&mut self, block: usize, op: u32) -> Option<Value> {
        let (lo, hi, taken_if_set) = match op {
            6 => (Reg::VccLo, Reg::VccHi, false),
            7 => (Reg::VccLo, Reg::VccHi, true),
            8 => (Reg::ExecLo, Reg::ExecHi, false),
            9 => (Reg::ExecLo, Reg::ExecHi, true),
            _ => return None,
        };
        let (l, h) = (self.body.read(lo, block), self.body.read(hi, block));
        let either = self.bin(block, BinOp::Or, l, h);
        let zero = self.dx.i32(0);
        let p = if taken_if_set { Predicate::Ne } else { Predicate::Eq };
        Some(self.compare(block, p, either, zero))
    }

    /// `v_readfirstlane_b32` / `v_readlane_b32` in paired wave64
    /// (`paired_wave64::read_lane`): console lane `tb_leader`'s value, from the
    /// half of the host thread that holds it.
    fn paired_read_lane(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let m = ins.mnemonic.as_str();
        // The destination field of a lane read numbers a scalar register.
        let destination = match ins.dst.first().copied() {
            Some(Opnd::Vgpr(n @ 0..=105)) => Opnd::Sgpr(n),
            Some(Opnd::Vgpr(106)) => Opnd::VccLo,
            Some(Opnd::Vgpr(107)) => Opnd::VccHi,
            Some(Opnd::Vgpr(124)) => Opnd::M0,
            Some(Opnd::Vgpr(126)) => Opnd::ExecLo,
            Some(Opnd::Vgpr(127)) => Opnd::ExecHi,
            Some(Opnd::Vgpr(n)) => return Err(format!("direct: paired lane read into scalar code {n}")),
            Some(other) => other,
            None => return Err("direct: lane read without a destination".into()),
        };
        let (exec_lo, exec_hi) = (self.body.read(Reg::ExecLo, block), self.body.read(Reg::ExecHi, block));
        let zero = self.dx.i32(0);
        let leader = if m == "v_readfirstlane_b32" {
            let low = self.first_bit_low(block, exec_lo);
            let high = self.first_bit_low(block, exec_hi);
            let thirty_two = self.dx.i32(32);
            let high = self.bin(block, BinOp::Add, thirty_two, high);
            let in_high = self.compare(block, Predicate::Ne, exec_hi, zero);
            let leader = self.select(block, in_high, high, zero);
            let in_low = self.compare(block, Predicate::Ne, exec_lo, zero);
            self.select(block, in_low, low, leader)
        } else {
            let lane = self.read(block, &ins.src[1])?;
            let sixty_three = self.dx.i32(63);
            self.bin(block, BinOp::And, lane, sixty_three)
        };
        let mut value = if let Opnd::Vgpr(n) = ins.src[0] {
            let thirty_one = self.dx.i32(31);
            let at = self.bin(block, BinOp::And, leader, thirty_one);
            let low = self.body.read(Reg::V(n), block);
            let high = self.body.read(Reg::Vh(n), block);
            let from_low = self.read_lane(block, low, at);
            let from_high = self.read_lane(block, high, at);
            let thirty_two = self.dx.i32(32);
            let below = self.compare(block, Predicate::Ult, leader, thirty_two);
            self.select(block, below, from_low, from_high)
        } else {
            self.read(block, &ins.src[0])?
        };
        if m == "v_readfirstlane_b32" && em.heap_index_reads.contains(&i) {
            // A heap index read from a wave with no active lane becomes slot 0.
            let either = self.bin(block, BinOp::Or, exec_lo, exec_hi);
            let none = self.compare(block, Predicate::Eq, either, zero);
            value = self.select(block, none, zero, value);
        }
        self.write_scalar(block, &destination, value)?;
        Ok(block)
    }

    /// `v_mbcnt_lo/hi_u32_b32` in paired wave64: the first source is a whole
    /// mask word; each lane counts its bits below the lane, in the word's half
    /// of the console wave.
    fn paired_mbcnt(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let ins = &self.em.insns[i];
        let m = ins.mnemonic.as_str();
        let Some(Opnd::Vgpr(n)) = ins.dst.first().copied() else {
            return Err("direct: paired mbcnt destination".into());
        };
        let mask = self.read(block, &ins.src[0])?;
        let pair = self.pair.expect("the paired prologue set the lane");
        let one = self.dx.i32(1);
        let below_pair = self.masked_shift(block, BinOp::Shl, one, pair);
        let below_pair = self.bin(block, BinOp::Sub, below_pair, one);
        let (all, zero) = (self.dx.i32(u32::MAX), self.dx.i32(0));
        let (exec_lo, exec_hi) = (self.body.read(Reg::ExecLo, block), self.body.read(Reg::ExecHi, block));
        let low = m == "v_mbcnt_lo_u32_b32";
        for half in 0..2u8 {
            let add = if let Opnd::Vgpr(a) = ins.src[1] {
                self.body.read(if half == 0 { Reg::V(a) } else { Reg::Vh(a) }, block)
            } else {
                self.read(block, &ins.src[1])?
            };
            let below = match (low, half) {
                (true, 0) | (false, 1) => below_pair,
                (true, _) => all,
                (false, _) => zero,
            };
            let bits = self.bin(block, BinOp::And, mask, below);
            let count = self.countbits(block, bits);
            let value = self.bin(block, BinOp::Add, add, count);
            let word = if half == 0 { exec_lo } else { exec_hi };
            let active = self.pair_bit(block, word);
            let on = self.compare(block, Predicate::Ne, active, zero);
            let reg = if half == 0 { Reg::V(n) } else { Reg::Vh(n) };
            let old = self.body.read(reg, block);
            let kept = self.select(block, on, value, old);
            self.body.write(reg, block, kept);
        }
        Ok(block)
    }
}
