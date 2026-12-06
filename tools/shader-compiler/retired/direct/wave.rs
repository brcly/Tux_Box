//! Reads across lanes (`emitter/vector_exchange.rs`): each console lane is a
//! host lane of the same wave, so a scalar read of one lane is a wave read.
use super::Lowering;
use crate::rdna2::{Enc, Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Value};

impl Lowering<'_, '_> {
    /// `WaveActiveBallot(condition)`: the four words of the mask.
    pub(super) fn ballot(&mut self, block: usize, condition: Value) -> [Value; 2] {
        let (i1, i32) = (self.dx.t.i1, self.dx.t.i32);
        let four = self.dx.four_i32();
        let f = self.dx.op("dx.op.waveActiveBallot", four, &[i1], &[Attr::NoUnwind]);
        let call = self.dx.call(f, 116, &[condition]);
        self.dx.uses_wave_ops();
        let mask = self.body.push(block, call, Some(four));
        let x = self.body.push(block, Instruction::ExtractValue(mask, vec![0]), Some(i32));
        let y = self.body.push(block, Instruction::ExtractValue(mask, vec![1]), Some(i32));
        [x, y]
    }

    /// All four words of `WaveActiveBallot(condition)`.
    pub(super) fn ballot4(&mut self, block: usize, condition: Value) -> [Value; 4] {
        let (i1, i32) = (self.dx.t.i1, self.dx.t.i32);
        let four = self.dx.four_i32();
        let f = self.dx.op("dx.op.waveActiveBallot", four, &[i1], &[Attr::NoUnwind]);
        let call = self.dx.call(f, 116, &[condition]);
        self.dx.uses_wave_ops();
        let mask = self.body.push(block, call, Some(four));
        [0, 1, 2, 3].map(|k| self.body.push(block, Instruction::ExtractValue(mask, vec![k]), Some(i32)))
    }

    /// `WaveGetLaneIndex()`.
    pub(super) fn lane_index(&mut self, block: usize) -> Value {
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.waveGetLaneIndex", i32, &[], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(f, 111, &[]);
        self.dx.uses_wave_ops();
        self.body.push(block, call, Some(i32))
    }

    /// Assign each independent host wave a distinct, consecutive guest wave. Host
    /// group-thread IDs need not arrive in lane order. All invocations initialize
    /// the counter atomically before the rendezvous, then only lane zero advances it.
    pub(super) fn multiwave_thread_index(&mut self, lane: Value) -> Result<Value, String> {
        if self.em.insns.iter().any(|i| {
            i.mnemonic == "s_barrier"
                || (i.enc == Enc::Ds && !matches!(i.mnemonic.as_str(), "ds_bpermute_b32" | "ds_nop"))
        }) {
            return Err("direct: multiwave lane numbering needs independent waves".into());
        }
        let i32 = self.dx.t.i32;
        let counter = Value::Global(self.dx.m.global_var("tb_wave_count", i32, 3));
        let zero = self.dx.i32(0);
        self.body.push(0, Instruction::AtomicRmw(0, counter, zero), Some(i32));
        self.barrier(0);
        let first = self.compare(0, Predicate::Eq, lane, zero);
        let increment = self.zext(0, first);
        let old = self.body.push(0, Instruction::AtomicRmw(1, counter, increment), Some(i32));
        let wave = self.read_lane(0, old, zero);
        let width = self.dx.i32(32);
        let base = self.bin(0, BinOp::Mul, wave, width);
        Ok(self.bin(0, BinOp::Add, base, lane))
    }

    /// HLSL `firstbitlow`: the lowest set bit, -1 for 0 (DXIL `FirstbitLo`).
    pub(super) fn first_bit_low(&mut self, block: usize, value: Value) -> Value {
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.unaryBits.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let call = self.dx.call(f, 32, &[value]);
        self.body.push(block, call, Some(i32))
    }

    /// The whole-wave forms `wave_alloc` rewrites DPP trees into, and
    /// The lane number of the first lane in EXEC, the same in every lane
    /// (`first_active_lane`): `tb_first_active_lane`, and `s_ff1_i32_b64` of
    /// EXEC outside paired wave64 (`emit_instruction`). A lone lane is its
    /// own wave: 0 in EXEC, else none.
    pub(super) fn first_exec_lane(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let d = *ins.dst.first().ok_or("direct: elected lane without a destination")?;
        let active = self.active(block);
        let (zero, none) = (self.dx.i32(0), self.dx.i32(u32::MAX));
        let lane = if crate::hlsl::lone_lane::on() && ins.src == [Opnd::ExecLo] {
            self.select(block, active, zero, none)
        } else {
            let [x, y] = self.ballot(block, active);
            let (low, high) = (self.first_bit_low(block, x), self.first_bit_low(block, y));
            let k32 = self.dx.i32(32);
            let high = self.bin(block, BinOp::Add, k32, high);
            let in_y = self.compare(block, Predicate::Ne, y, zero);
            let upper = self.select(block, in_y, high, none);
            let in_x = self.compare(block, Predicate::Ne, x, zero);
            self.select(block, in_x, low, upper)
        };
        self.write_scalar(block, &d, lane)?;
        Ok(block)
    }

    /// `tb_first_active_lane`: `WavePrefixSum` into a vector register, a
    /// `WaveActive*` reduction or the first active lane into a scalar one.
    pub(super) fn whole_wave(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        use crate::hlsl::wave_alloc::{PREFIX, TOTAL, WAVE_ACTIVE};
        let m = ins.mnemonic.as_str();
        let d = *ins.dst.first().ok_or("direct: whole-wave operation without a destination")?;
        let (i8, i32, f32) = (self.dx.t.i8, self.dx.t.i32, self.dx.t.f32);
        if self.lane_bit.is_some() {
            return Err(format!("direct: {m} in the wave32 resolve mode not ported"));
        }
        if m == "tb_first_active_lane" {
            return self.first_exec_lane(ins, block);
        }
        let value = self.read(block, &ins.src[0])?;
        self.dx.uses_wave_ops();
        if m == PREFIX {
            let f = self.dx.op("dx.op.wavePrefixOp.i32", i32, &[i32, i8, i8], &[Attr::NoUnwind]);
            let (sum, unsigned) = (self.dx.int(i8, 0), self.dx.int(i8, 1));
            let call = self.dx.call(f, 121, &[value, sum, unsigned]);
            let prefix = self.body.push(block, call, Some(i32));
            self.write_vector(block, &d, prefix)?;
            return Ok(block);
        }
        let key = if m == TOTAL {
            "sum"
        } else {
            m.strip_prefix(WAVE_ACTIVE).ok_or_else(|| format!("direct: {m} not ported"))?
        };
        // DXIL `WaveOpKind` (sum 0, min 2, max 3) and sign (0 signed, 1 unsigned),
        // or `WaveBitOpKind` (and 0, or 1, xor 2).
        let total = match key {
            "and" | "or" | "xor" => {
                let kind = match key {
                    "and" => 0,
                    "or" => 1,
                    _ => 2,
                };
                let f = self.dx.op("dx.op.waveActiveBit.i32", i32, &[i32, i8], &[Attr::NoUnwind]);
                let kind = self.dx.int(i8, kind);
                let call = self.dx.call(f, 120, &[value, kind]);
                self.body.push(block, call, Some(i32))
            }
            "fmin" | "fmax" => {
                let f = self.dx.op("dx.op.waveActiveOp.f32", f32, &[f32, i8, i8], &[Attr::NoUnwind]);
                let x = self.as_float(block, value);
                let (kind, sign) = (self.dx.int(i8, if key == "fmin" { 2 } else { 3 }), self.dx.int(i8, 0));
                let call = self.dx.call(f, 119, &[x, kind, sign]);
                let r = self.body.push(block, call, Some(f32));
                self.as_bits(block, r)
            }
            _ => {
                let (kind, sign) = match key {
                    "sum" => (0, 1),
                    "umin" => (2, 1),
                    "umax" => (3, 1),
                    "imin" => (2, 0),
                    "imax" => (3, 0),
                    _ => return Err(format!("direct: {m} not ported")),
                };
                let f = self.dx.op("dx.op.waveActiveOp.i32", i32, &[i32, i8, i8], &[Attr::NoUnwind]);
                let (kind, sign) = (self.dx.int(i8, kind), self.dx.int(i8, sign));
                let call = self.dx.call(f, 119, &[value, kind, sign]);
                self.body.push(block, call, Some(i32))
            }
        };
        self.write_scalar(block, &d, total)?;
        Ok(block)
    }

    /// `tb_row_scan_add32` (`wave_sum::lower_row_scan`): every lane active, the
    /// inclusive prefix sum in the accumulator, and lanes from 16 up the first
    /// row's total in the second register.
    pub(super) fn row_scan(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let [Opnd::Vgpr(acc), Opnd::Vgpr(tmp)] = ins.dst[..] else { return Err("direct: invalid row scan".into()) };
        if self.em.pixel_wave {
            return Err("direct: row scan needs a native wave32".into());
        }
        let value = self.body.read(self.vreg(acc), block);
        let (i8, i32) = (self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op("dx.op.wavePrefixOp.i32", i32, &[i32, i8, i8], &[Attr::NoUnwind]);
        let (sum, unsigned) = (self.dx.int(i8, 0), self.dx.int(i8, 1));
        let call = self.dx.call(f, 121, &[value, sum, unsigned]);
        self.dx.uses_wave_ops();
        let prefix = self.body.push(block, call, Some(i32));
        let scan = self.bin(block, BinOp::Add, prefix, value);
        let fifteen = self.dx.i32(15);
        let total = self.read_lane(block, scan, fifteen);
        let lane = self.lane_index(block);
        let sixteen = self.dx.i32(16);
        let upper = self.compare(block, Predicate::Uge, lane, sixteen);
        let old = self.body.read(self.vreg(tmp), block);
        let kept = self.select(block, upper, total, old);
        self.body.write(self.vreg(tmp), block, kept);
        self.body.write(self.vreg(acc), block, scan);
        Ok(block)
    }

    /// A lane move in a wave kept together (`emit_lockstep_dpp`): the first
    /// source read from its partner lane before EXEC guards the write, 0 from
    /// a partner outside EXEC unless FI fetches it.
    pub(super) fn lockstep_lane_move(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        if !matches!(ins.enc, crate::rdna2::Enc::Vop1 | crate::rdna2::Enc::Vop2) {
            return Err("direct: whole-wave lane move outside a short encoding".into());
        }
        let control = *ins.raw.get(1).ok_or("direct: lane move without its control word")?;
        let source = self.body.read(self.vreg(u8::try_from(control & 0xff).expect("a byte")), block);
        let lane = self.lane_index(block);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let mut fetch_inactive = false;
        let (group, span, pattern, bits) = match ins.src.first() {
            Some(Opnd::Raw(233)) => (7u32, 3u32, control >> 8, 7u32),
            Some(Opnd::Raw(250)) if control >> 8 == 0xff0940 => (15, 0, 0, 0),
            Some(Opnd::Raw(250)) if control & 0xfff3_0000 == 0xff00_0000 && control & 0x000c_0000 != 0 => {
                fetch_inactive = control & 0x0004_0000 != 0;
                (3, 2, (control >> 8) & 0xff, 3)
            }
            _ => return Err("direct: whole-wave lane reads: unsupported lane move".into()),
        };
        let start = k(self, !group);
        let base = self.bin(block, BinOp::And, lane, start);
        let mask = k(self, group);
        let within = self.bin(block, BinOp::And, lane, mask);
        let pick = if span == 0 {
            // row_mirror
            self.bin(block, BinOp::Sub, mask, within)
        } else {
            let step = k(self, span);
            let at = self.bin(block, BinOp::Mul, within, step);
            let p = k(self, pattern);
            let shifted = self.masked_shift(block, BinOp::LShr, p, at);
            let b = k(self, bits);
            self.bin(block, BinOp::And, shifted, b)
        };
        let partner = self.bin(block, BinOp::Or, base, pick);
        let mut moved = self.read_lane(block, source, partner);
        if !fetch_inactive {
            let active = self.active(block);
            let [x, _] = self.ballot(block, active);
            let one = k(self, 1);
            let bit = self.masked_shift(block, BinOp::Shl, one, partner);
            let held = self.bin(block, BinOp::And, x, bit);
            let zero = k(self, 0);
            let on = self.compare(block, Predicate::Ne, held, zero);
            moved = self.select(block, on, moved, zero);
        }
        let d = *ins.dst.first().ok_or("direct: lane move without a destination")?;
        if ins.mnemonic == "v_mov_b32" {
            self.write_vector(block, &d, moved)?;
            return Ok(block);
        }
        let t = self.temporary();
        self.write_scalar(block, &t, moved)?;
        let mut copy = ins.clone();
        copy.src[0] = t;
        self.vector(&copy, block)
    }

    /// `WaveActiveSum` of a uint.
    fn wave_sum(&mut self, block: usize, value: Value) -> Value {
        let (i8, i32) = (self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op("dx.op.waveActiveOp.i32", i32, &[i32, i8, i8], &[Attr::NoUnwind]);
        let (sum, unsigned) = (self.dx.int(i8, 0), self.dx.int(i8, 1));
        let call = self.dx.call(f, 119, &[value, sum, unsigned]);
        self.dx.uses_wave_ops();
        self.body.push(block, call, Some(i32))
    }

    /// `tb_wave_sum_u64` (`wave_sum64`): the 64-bit total of the lanes the
    /// saved EXEC had, as three 32-bit sums that cannot overflow.
    pub(super) fn wave_sum_u64(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let s = &ins.src;
        let (lo, hi, saved) = (self.read(block, &s[0])?, self.read(block, &s[1])?, self.read(block, &s[2])?);
        let on = self.has_lane(block, saved);
        let zero = self.dx.i32(0);
        let a = self.select(block, on, lo, zero);
        let b = self.select(block, on, hi, zero);
        let (mask, sixteen) = (self.dx.i32(0xffff), self.dx.i32(16));
        let low = self.bin(block, BinOp::And, a, mask);
        let l = self.wave_sum(block, low);
        let upper = self.bin(block, BinOp::LShr, a, sixteen);
        let h = self.wave_sum(block, upper);
        let w = self.wave_sum(block, b);
        let shifted = self.bin(block, BinOp::Shl, h, sixteen);
        let total = self.bin(block, BinOp::Add, l, shifted);
        self.write_scalar(block, &ins.dst[0], total)?;
        let carry_in = self.bin(block, BinOp::LShr, h, sixteen);
        let high = self.bin(block, BinOp::Add, w, carry_in);
        let wrapped = self.compare(block, Predicate::Ult, total, l);
        let carry = self.zext(block, wrapped);
        let high = self.bin(block, BinOp::Add, high, carry);
        self.write_scalar(block, &ins.dst[1], high)?;
        Ok(block)
    }

    /// `WaveReadLaneAt(value, lane)`.
    pub(super) fn read_lane(&mut self, block: usize, value: Value, lane: Value) -> Value {
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.waveReadLaneAt.i32", i32, &[i32, i32], &[Attr::NoUnwind]);
        let call = self.dx.call(f, 117, &[value, lane]);
        self.dx.uses_wave_ops();
        self.body.push(block, call, Some(i32))
    }

    /// `value` in the first lane in EXEC by ballot, 0 when none is
    /// (`first_active_lane`).
    fn first_active(&mut self, block: usize, value: Value) -> Value {
        let active = self.active(block);
        let [x, y] = self.ballot(block, active);
        let (zero, all, thirty_two) = (self.dx.i32(0), self.dx.i32(u32::MAX), self.dx.i32(32));
        let low = self.first_bit_low(block, x);
        let high = self.first_bit_low(block, y);
        let high = self.bin(block, BinOp::Add, thirty_two, high);
        let y_set = self.compare(block, Predicate::Ne, y, zero);
        let t = self.select(block, y_set, high, all);
        let x_set = self.compare(block, Predicate::Ne, x, zero);
        let t = self.select(block, x_set, low, t);
        let none = self.compare(block, Predicate::Eq, t, all);
        let lane = self.select(block, none, zero, t);
        let read = self.read_lane(block, value, lane);
        self.select(block, none, zero, read)
    }

    /// `v_readfirstlane_b32`: the first lane in EXEC, by ballot
    /// (`emit_readfirstlane`, `first_active_lane`).
    pub(super) fn read_first_lane(&mut self, ins: &Insn, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let d = ins.dst[0];
        let value = self.read(block, &ins.src[0])?;
        let zero = self.dx.i32(0);
        if em.waterfall_lane_reads.contains(&i) {
            // A descriptor waterfall's read, run once (`emit_own_lane_read`): each
            // active lane keeps its own value, the others the first active lane's.
            let first = self.first_active(block, value);
            let active = self.active(block);
            let v = self.select(block, active, value, first);
            self.write_scalar(block, &d, v)?;
            return Ok(block);
        }
        if self.lane_bit.is_some() {
            // Every lane holds EXEC: the first lane in it, 0 for none.
            let exec = self.body.read(super::ir::Reg::ExecLo, block);
            let none = self.compare(block, Predicate::Eq, exec, zero);
            let first = self.first_bit_low(block, exec);
            let lane = self.select(block, none, zero, first);
            let mut read = self.read_lane(block, value, lane);
            if em.heap_index_reads.contains(&i) {
                read = self.select(block, none, zero, read);
            }
            self.write_scalar(block, &d, read)?;
            return Ok(block);
        }
        if crate::hlsl::compute_group(em.ex) == [1, 1, 1]
            || em.pixel_heap
            || crate::hlsl::lone_lane::on()
            || em.quad_coverage
        {
            self.write_scalar(block, &d, value)?;
            return Ok(block);
        }
        let active = self.active(block);
        let [x, y] = self.ballot(block, active);
        let all = self.dx.i32(u32::MAX);
        let low = self.first_bit_low(block, x);
        let high = self.first_bit_low(block, y);
        let thirty_two = self.dx.i32(32);
        let high = self.bin(block, BinOp::Add, thirty_two, high);
        let y_set = self.compare(block, Predicate::Ne, y, zero);
        let t = self.select(block, y_set, high, all);
        let x_set = self.compare(block, Predicate::Ne, x, zero);
        let t = self.select(block, x_set, low, t);
        let none = self.compare(block, Predicate::Eq, t, all);
        let lane = self.select(block, none, zero, t);
        let mut read = self.read_lane(block, value, lane);
        if em.heap_index_reads.contains(&i) {
            // A heap index read from a wave with no active lane becomes slot 0.
            read = self.select(block, none, zero, read);
        }
        self.write_scalar(block, &d, read)?;
        Ok(block)
    }

    /// One step of a matched wave reduction (`wave_sum::DPP_REDUCE`,
    /// `emit_dpp_reduce`): the lane's value combined with a partner lane's.
    pub(super) fn reduction_step(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        if self.em.pixel_wave || self.em.portable_wave64 {
            return Err(format!("direct: {m} reduction step in this mode not ported"));
        }
        let acc = self.read(block, &ins.src[0])?;
        let id = self.lane_index(block);
        let control = ins.raw[1] >> 8;
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let lane = match (ins.aux.imm, control) {
            (0, _) => {
                let one = k(self, 1);
                self.bin(block, BinOp::Xor, id, one)
            }
            (1, 0x0093_6012) | (2, 0x0000_0924) => {
                let bit = if ins.aux.imm == 1 { 2 } else { 4 };
                let (keep, b) = (k(self, !(2 * bit - 1)), k(self, bit));
                let high = self.bin(block, BinOp::And, id, keep);
                let flipped = self.bin(block, BinOp::Xor, id, b);
                let low = self.bin(block, BinOp::And, flipped, b);
                self.bin(block, BinOp::Or, high, low)
            }
            (1, 0x00b3_e21a) => {
                let two = k(self, 2);
                self.bin(block, BinOp::Xor, id, two)
            }
            (2, 0x0068_8fac) => {
                let four = k(self, 4);
                self.bin(block, BinOp::Xor, id, four)
            }
            (1 | 2, _) => {
                let (seven, three, c) = (k(self, 7), k(self, 3), k(self, control));
                let not_seven = k(self, !7);
                let high = self.bin(block, BinOp::And, id, not_seven);
                let low = self.bin(block, BinOp::And, id, seven);
                let shift = self.bin(block, BinOp::Mul, low, three);
                let pick = self.masked_shift(block, BinOp::LShr, c, shift);
                let pick = self.bin(block, BinOp::And, pick, seven);
                self.bin(block, BinOp::Or, high, pick)
            }
            (3, _) => {
                let fifteen = k(self, 15);
                self.bin(block, BinOp::Xor, id, fifteen)
            }
            _ => return Err("direct: invalid reduction step".into()),
        };
        let partner = self.read_lane(block, acc, lane);
        let combined = match m {
            "v_add_nc_u32" => self.bin(block, BinOp::Add, partner, acc),
            "v_and_b32" => self.bin(block, BinOp::And, partner, acc),
            "v_or_b32" => self.bin(block, BinOp::Or, partner, acc),
            "v_xor_b32" => self.bin(block, BinOp::Xor, partner, acc),
            "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" => {
                let p = match m {
                    "v_min_u32" => Predicate::Ult,
                    "v_max_u32" => Predicate::Ugt,
                    "v_min_i32" => Predicate::Slt,
                    _ => Predicate::Sgt,
                };
                let first = self.compare(block, p, partner, acc);
                self.select(block, first, partner, acc)
            }
            "v_add_f32" | "v_min_f32" | "v_max_f32" | "v_add_f16" => self.float_reduce(block, m, partner, acc),
            _ => return Err(format!("direct: {m} reduction step not ported")),
        };
        self.write_vector(block, &ins.dst[0], combined)?;
        Ok(block)
    }

    /// A scan's read of one lane (`wave_sum::READ_LANE`): an SGPR lane is
    /// taken modulo the wave width.
    pub(super) fn scan_lane_read(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        if self.em.pixel_wave || self.em.portable_wave64 {
            return Err("direct: scan lane read in this mode not ported".into());
        }
        let value = self.read(block, &ins.src[0])?;
        let mut lane = self.read(block, &ins.src[1])?;
        if matches!(ins.src[1], Opnd::Sgpr(_)) {
            let width = self.em.required_wave_size.ok_or("direct: scan lane read without a wave width")?;
            let mask = self.dx.i32(width - 1);
            lane = self.bin(block, BinOp::And, lane, mask);
        }
        let read = self.read_lane(block, value, lane);
        self.write_scalar(block, &ins.dst[0], read)?;
        Ok(block)
    }

    /// `v_permlane16_b32` / `v_permlanex16_b32` (`emit_permlane16`): each lane
    /// reads a lane its row's selectors name, in its own row or the other; a
    /// source outside EXEC leaves the destination (FI and BOUND_CTRL clear).
    pub(super) fn permlane16(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let flags = (ins.raw[0] >> 11) & 0xf;
        if flags != 0 || ins.aux.mask != 0 || ins.aux.imm != 0 || ins.aux.imm2 != 0 || ins.aux.sdwa.is_some() {
            return Err(format!("direct: {m} modifiers not ported"));
        }
        if self.em.pixel_wave || self.em.portable_wave64 {
            return Err(format!("direct: {m} in this mode not ported"));
        }
        let value = self.read(block, &ins.src[0])?;
        let lo = self.read(block, &ins.src[1])?;
        let hi = self.read(block, &ins.src[2])?;
        let lane = self.lane_index(block);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let (eight, seven, fifteen, four, zero) = (k(self, 8), k(self, 7), k(self, 15), k(self, 4), k(self, 0));
        let upper = self.bin(block, BinOp::And, lane, eight);
        let upper = self.compare(block, Predicate::Ne, upper, zero);
        let sel = self.select(block, upper, hi, lo);
        let not15 = k(self, !15);
        let mut row = self.bin(block, BinOp::And, lane, not15);
        if m == "v_permlanex16_b32" {
            let sixteen = k(self, 16);
            row = self.bin(block, BinOp::Xor, row, sixteen);
        }
        let within = self.bin(block, BinOp::And, lane, seven);
        let shift = self.bin(block, BinOp::Mul, within, four);
        let pick = self.masked_shift(block, BinOp::LShr, sel, shift);
        let pick = self.bin(block, BinOp::And, pick, fifteen);
        let source = self.bin(block, BinOp::Or, row, pick);
        let read = self.read_lane(block, value, source);
        let active = self.active(block);
        let words = self.ballot4(block, active);
        let five = k(self, 5);
        let which = self.bin(block, BinOp::LShr, source, five);
        let mut word = words[0];
        for (n, &w) in (1u32..).zip(&words[1..]) {
            let at = k(self, n);
            let here = self.compare(block, Predicate::Eq, which, at);
            word = self.select(block, here, w, word);
        }
        let bit = self.masked_shift(block, BinOp::LShr, word, source);
        let one = k(self, 1);
        let bit = self.bin(block, BinOp::And, bit, one);
        let present = self.compare(block, Predicate::Ne, bit, zero);
        let d = ins.dst[0];
        let old = self.read(block, &d)?;
        let kept = self.select(block, present, read, old);
        self.write_vector(block, &d, kept)?;
        Ok(block)
    }
}
