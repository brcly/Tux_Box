//! Group shared memory (`emitter/lds.rs`): LDS is a `groupshared` array of
//! words, `tb_lds`, sized as the HLSL sizes it. A read past the array gives 0
//! and a write past it is dropped, as on the console (`tb_lds_load`,
//! `tb_lds_store`).
use super::Lowering;
use crate::rdna2::{Insn, Opnd};
use tuxbox_dxil::module::{Attr, BinOp, Instruction, Predicate, Type, Value};

/// The LLVM `atomicrmw` operation of an LDS atomic the HLSL writes as one
/// `Interlocked*` call; `None` for compare-store (`Some(u8::MAX)`) aside.
fn atomic_op(m: &str) -> Option<u8> {
    Some(match m {
        "ds_add_u32" | "ds_sub_u32" => 1,
        "ds_and_b32" => 3,
        "ds_or_b32" => 5,
        "ds_xor_b32" => 6,
        "ds_max_u32" => 9,
        "ds_min_u32" => 10,
        // The HLSL's compare-exchange loop leaves the signed extremum too.
        "ds_max_i32" => 7,
        "ds_min_i32" => 8,
        "ds_cmpst_b32" => u8::MAX,
        _ => return None,
    })
}

impl Lowering<'_, '_> {
    /// An LDS atomic in lanes in EXEC whose word is inside `tb_lds`; the `_rtn`
    /// forms write the old value, 0 in the other lanes.
    fn lds_atomic(&mut self, ins: &Insn, block: usize, op: u8) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let off = self.dx.i32(crate::rdna2::low_word(ins.aux.imm) & 0xffff);
        let address = self.read(block, &ins.src[0])?;
        let mut data = self.read(block, &ins.src[1])?;
        if m.starts_with("ds_sub") {
            let zero = self.dx.i32(0);
            data = self.bin(block, BinOp::Sub, zero, data);
        }
        let second = if op == u8::MAX { Some(self.read(block, &ins.src[2])?) } else { None };
        let byte = self.bin(block, BinOp::Add, address, off);
        let two = self.dx.i32(2);
        let index = self.bin(block, BinOp::LShr, byte, two);
        let limit = self.dx.i32(self.lds_words());
        let inside = self.compare(block, Predicate::Ult, index, limit);
        let active = self.active(block);
        let go = self.both(block, active, inside);
        let old = self.temporary();
        let zero = self.dx.i32(0);
        self.write_scalar(block, &old, zero)?;
        let block = self.when(block, go, |l, b| {
            let at = l.lds_word(b, index);
            let i32 = l.dx.t.i32;
            let value = match second {
                Some(new) => {
                    let i1 = l.dx.t.i1;
                    let pair = l.dx.m.ty(Type::Struct(None, vec![i32, i1]));
                    let result = l.body.push(b, Instruction::CmpXchg(at, data, new), Some(pair));
                    l.body.push(b, Instruction::ExtractValue(result, vec![0]), Some(i32))
                }
                None => l.body.push(b, Instruction::AtomicRmw(op, at, data), Some(i32)),
            };
            l.write_scalar(b, &old, value)?;
            Ok(b)
        })?;
        if m.contains("_rtn") {
            let Some(d) = ins.dst.first().copied() else { return Err("direct: atomic without a destination".into()) };
            let value = self.read(block, &old)?;
            self.write_vector(block, &d, value)?;
        }
        Ok(block)
    }

    /// The words of `tb_lds` (`finish`'s `lds_words`).
    fn lds_words(&self) -> u32 {
        self.em.reflected_lds_words.or_else(|| self.em.guest_lds_words()).unwrap_or(8192)
    }

    /// The `tb_lds` global, made the first time.
    fn lds(&mut self) -> Value {
        if let Some(lds) = self.lds {
            return lds;
        }
        let i32 = self.dx.t.i32;
        let array = self.dx.m.ty(Type::Array(u64::from(self.lds_words()), i32));
        let global = Value::Global(self.dx.m.global_var("tb_lds", array, 3));
        self.lds = Some(global);
        global
    }

    /// The address of word `index` of `tb_lds`; `index` must be in bounds.
    fn lds_word(&mut self, block: usize, index: Value) -> Value {
        let lds = self.lds();
        let i32 = self.dx.t.i32;
        let array = self.dx.m.ty(Type::Array(u64::from(self.lds_words()), i32));
        let pointer = self.dx.m.ty(Type::Pointer(i32, 3));
        let zero = self.dx.i32(0);
        self.body.push(block, Instruction::GetElementPtr(false, array, vec![lds, zero, index]), Some(pointer))
    }

    /// `tb_lds_load(byte)`.
    fn lds_load(&mut self, block: usize, byte: Value) -> Value {
        let two = self.dx.i32(2);
        let index = self.bin(block, BinOp::LShr, byte, two);
        let limit = self.dx.i32(self.lds_words());
        let inside = self.compare(block, Predicate::Ult, index, limit);
        let zero = self.dx.i32(0);
        let safe = self.select(block, inside, index, zero);
        let at = self.lds_word(block, safe);
        let i32 = self.dx.t.i32;
        let word = self.body.push(block, Instruction::Load(i32, at, 3), Some(i32));
        self.select(block, inside, word, zero)
    }

    /// `tb_lds_store(byte, value)`; the block execution continues in.
    fn lds_store(&mut self, block: usize, byte: Value, value: Value) -> Result<usize, String> {
        let two = self.dx.i32(2);
        let index = self.bin(block, BinOp::LShr, byte, two);
        let limit = self.dx.i32(self.lds_words());
        let inside = self.compare(block, Predicate::Ult, index, limit);
        self.when(block, inside, |l, b| {
            let at = l.lds_word(b, index);
            let void = l.dx.t.void;
            l.body.push(b, Instruction::Store(at, value, 3), Some(void));
            Ok(b)
        })
    }

    /// `ds_read*_b32` and `ds_write*_b32`.
    pub(super) fn lds_access(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        if m == "ds_swizzle_b32" {
            return self.swizzle(ins, block);
        }
        if matches!(m, "ds_bpermute_b32" | "ds_permute_b32") {
            return self.lane_permute(ins, block);
        }
        if ins.raw[0] & (1 << 17) != 0 {
            return Err("direct: GDS not ported".into());
        }
        if m == "ds_nop" {
            return Ok(block);
        }
        if m == "ds_wrxchg_rtn_b32" {
            // As the HLSL: an exchange is accepted where no branch can leave a
            // lane on a slot another lane exchanges (`lane_slots::private`).
            let em = self.em;
            let branches = em
                .insns
                .iter()
                .any(|x| x.enc == crate::rdna2::Enc::Sopp && crate::hlsl::Emitter::branch_cond(x.op).is_some());
            if branches && !crate::hlsl::lane_slots::private(em.lane_slots(), &em.insns, self.current) {
                return Err("direct: LDS exchange with unverified branch convergence".into());
            }
            return self.lds_atomic(ins, block, 0);
        }
        if let Some(op) = atomic_op(&m.replace("_rtn", "")) {
            return self.lds_atomic(ins, block, op);
        }
        if matches!(
            m,
            "ds_write_b16"
                | "ds_write_b16_d16_hi"
                | "ds_write_b8"
                | "ds_write_b8_d16_hi"
                | "ds_read_u16"
                | "ds_read_i16"
                | "ds_read_u8"
                | "ds_read_i8"
                | "ds_read_u16_d16"
                | "ds_read_u16_d16_hi"
                | "ds_read_u8_d16"
                | "ds_read_u8_d16_hi"
                | "ds_read_i8_d16"
                | "ds_read_i8_d16_hi"
        ) {
            return self.lds_part(ins, block);
        }
        if !matches!(
            m,
            "ds_read_b32"
                | "ds_read2_b32"
                | "ds_read2st64_b32"
                | "ds_write_b32"
                | "ds_write2_b32"
                | "ds_write2st64_b32"
        ) {
            return Err(format!("direct: {m} not ported"));
        }
        let s = &ins.src;
        let off = crate::rdna2::low_word(ins.aux.imm);
        let scale = if m.contains("st64") { 64 } else { 1 };
        let (off0, off1) = ((off & 0xff) * scale * 4, ((off >> 8) & 0xff) * scale * 4);
        let address = self.read(block, &s[0])?;
        let at = |l: &mut Self, o: u32| {
            let o = l.dx.i32(o);
            l.bin(block, BinOp::Add, address, o)
        };
        match m {
            "ds_read_b32" | "ds_read2_b32" | "ds_read2st64_b32" => {
                let Some(Opnd::Vgpr(vd)) = ins.dst.first().copied() else { return Err("direct: bad vdst".into()) };
                // Every lane reads; only lanes in EXEC keep the word.
                let offsets = if m == "ds_read_b32" { vec![off & 0xffff] } else { vec![off0, off1] };
                let words: Vec<Value> = offsets
                    .into_iter()
                    .map(|o| {
                        let byte = at(self, o);
                        self.lds_load(block, byte)
                    })
                    .collect();
                for (k, word) in (0u8..).zip(words) {
                    self.write_vector(block, &Opnd::Vgpr(vd.checked_add(k).ok_or("direct: data past v255")?), word)?;
                }
                Ok(block)
            }
            "ds_write_b32" => {
                let value = self.read(block, &s[1])?;
                let byte = at(self, off & 0xffff);
                self.in_exec_then(block, |l, b| l.lds_store(b, byte, value))
            }
            _ => {
                let (first, second) = (self.read(block, &s[1])?, self.read(block, &s[2])?);
                let (b0, b1) = (at(self, off0), at(self, off1));
                self.in_exec_then(block, |l, b| {
                    let b = l.lds_store(b, b0, first)?;
                    l.lds_store(b, b1, second)
                })
            }
        }
    }

    /// A byte or half of an LDS word. A write replaces its bits of the word by
    /// compare-exchange, as the HLSL's loop does: lanes may write the other
    /// parts of the same word at once.
    fn lds_part(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let bits: u32 = if m.contains("_b16") || m.contains("_u16") || m.contains("_i16") { 16 } else { 8 };
        let mask = (1u32 << bits) - 1;
        let address = self.read(block, &ins.src[0])?;
        let off = self.dx.i32(crate::rdna2::low_word(ins.aux.imm) & 0xffff);
        let byte = self.bin(block, BinOp::Add, address, off);
        let (three, eight) = (self.dx.i32(3), self.dx.i32(8));
        let within = self.bin(block, BinOp::And, byte, three);
        let shift = self.bin(block, BinOp::Mul, within, eight);
        let k = self.dx.i32(mask);
        if m.starts_with("ds_write") {
            let mut data = self.read(block, &ins.src[1])?;
            if m.ends_with("_d16_hi") {
                let sixteen = self.dx.i32(16);
                data = self.bin(block, BinOp::LShr, data, sixteen);
            }
            let data = self.bin(block, BinOp::And, data, k);
            let placed = self.bin(block, BinOp::Shl, data, shift);
            let field = self.bin(block, BinOp::Shl, k, shift);
            let all = self.dx.i32(u32::MAX);
            let keep = self.bin(block, BinOp::Xor, field, all);
            let two = self.dx.i32(2);
            let index = self.bin(block, BinOp::LShr, byte, two);
            let limit = self.dx.i32(self.lds_words());
            let inside = self.compare(block, Predicate::Ult, index, limit);
            let active = self.active(block);
            let go = self.both(block, active, inside);
            let old = self.temporary();
            return self.when(block, go, |l, b| {
                let at = l.lds_word(b, index);
                let i32 = l.dx.t.i32;
                let zero = l.dx.i32(0);
                let first = l.body.push(b, Instruction::AtomicRmw(5, at, zero), Some(i32));
                l.write_scalar(b, &old, first)?;
                let (head, after) = (l.body.add_block(), l.body.add_block());
                let to = |x: usize| u32::try_from(x).expect("few blocks");
                l.body.push(b, Instruction::Branch(to(head)), None);
                l.body.add_edge(b, head);
                let seen = l.read(head, &old)?;
                let kept = l.bin(head, BinOp::And, seen, keep);
                let new = l.bin(head, BinOp::Or, kept, placed);
                let i1 = l.dx.t.i1;
                let pair = l.dx.m.ty(Type::Struct(None, vec![i32, i1]));
                let result = l.body.push(head, Instruction::CmpXchg(at, seen, new), Some(pair));
                let now = l.body.push(head, Instruction::ExtractValue(result, vec![0]), Some(i32));
                l.write_scalar(head, &old, now)?;
                let again = l.compare(head, Predicate::Ne, now, seen);
                l.body.push(head, Instruction::CondBranch(again, to(head), to(after)), None);
                l.body.add_edge(head, head);
                l.body.add_edge(head, after);
                l.body.seal(head);
                l.body.seal(after);
                Ok(after)
            });
        }
        let word = self.lds_load(block, byte);
        let shifted = self.bin(block, BinOp::LShr, word, shift);
        let v = self.bin(block, BinOp::And, shifted, k);
        let d = ins.dst.first().copied().ok_or("direct: LDS read without a destination")?;
        let sign = |l: &mut Self, x: Value, width: u32| {
            let up = l.dx.i32(32 - width);
            let s = l.bin(block, BinOp::Shl, x, up);
            l.bin(block, BinOp::AShr, s, up)
        };
        let (low, high, sixteen) = (self.dx.i32(0xffff), self.dx.i32(0xffff_0000), self.dx.i32(16));
        let value = if m.contains("_d16") {
            let old = self.read(block, &d)?;
            let part = if m.starts_with("ds_read_i8") {
                let s = sign(self, v, 8);
                self.bin(block, BinOp::And, s, low)
            } else {
                v
            };
            if m.ends_with("_hi") {
                let kept = self.bin(block, BinOp::And, old, low);
                let up = self.bin(block, BinOp::Shl, part, sixteen);
                self.bin(block, BinOp::Or, kept, up)
            } else {
                let kept = self.bin(block, BinOp::And, old, high);
                self.bin(block, BinOp::Or, kept, part)
            }
        } else if m.contains("_i") {
            sign(self, v, bits)
        } else {
            v
        };
        self.write_vector(block, &d, value)?;
        Ok(block)
    }

    /// `ds_bpermute_b32` (each lane reads the lane its address names, 0 from a
    /// lane outside EXEC) and `ds_permute_b32` (each lane sends to the lane its
    /// address names), on a verified wave32 layout (`emit_ds`).
    fn lane_permute(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let m = ins.mnemonic.as_str();
        let backward = m == "ds_bpermute_b32";
        let bad_bits = if backward { ins.raw[0] & 0x3ff00 != 0 } else { ins.raw[0] & (1 << 17) != 0 };
        if self.em.required_wave_size != Some(32) || bad_bits {
            return Err(format!("direct: {m} outside a verified wave32 layout"));
        }
        let address = self.read(block, &ins.src[0])?;
        let data = self.read(block, &ins.src[1])?;
        let off =
            if backward { crate::rdna2::low_word(ins.aux.imm) } else { crate::rdna2::low_word(ins.aux.imm) & 0xffff };
        let k = self.dx.i32(off);
        let byte = self.bin(block, BinOp::Add, address, k);
        let (two, k31) = (self.dx.i32(2), self.dx.i32(31));
        let lane = self.bin(block, BinOp::LShr, byte, two);
        let lane = self.bin(block, BinOp::And, lane, k31);
        let active = self.active(block);
        let zero = self.dx.i32(0);
        let value = if backward {
            let offered = self.select(block, active, data, zero);
            self.read_lane(block, offered, lane)
        } else {
            // Every lane makes every read: lane k sends its value to the lane it names.
            let me = self.lane_index(block);
            let on = self.zext(block, active);
            let mut received = zero;
            for k in 0..32 {
                let at = self.dx.i32(k);
                let sends = self.read_lane(block, on, at);
                let to = self.read_lane(block, lane, at);
                let sent = self.read_lane(block, data, at);
                let sending = self.compare(block, Predicate::Ne, sends, zero);
                let here = self.compare(block, Predicate::Eq, to, me);
                let take = self.both(block, sending, here);
                received = self.select(block, take, sent, received);
            }
            received
        };
        let d = *ins.dst.first().ok_or("direct: permute without a destination")?;
        self.write_vector(block, &d, value)?;
        Ok(block)
    }

    /// `in_exec` for a `then` that may branch: the block it ends in.
    pub(super) fn in_exec_then(
        &mut self,
        block: usize,
        then: impl FnOnce(&mut Self, usize) -> Result<usize, String>,
    ) -> Result<usize, String> {
        let active = self.active(block);
        self.when(block, active, then)
    }

    /// Group-shared memory and group execution fence.
    pub(super) fn barrier(&mut self, block: usize) -> usize {
        self.group_fence(block, false)
    }

    pub(super) fn group_fence(&mut self, block: usize, uav: bool) -> usize {
        let (void, i32) = (self.dx.t.void, self.dx.t.i32);
        let f = self.dx.op("dx.op.barrier", void, &[i32], &[Attr::NoDuplicate, Attr::NoUnwind]);
        // DXIL SyncThreadGroup | TGSMFence, plus UAVFenceGlobal for AllMemoryBarrierWithGroupSync.
        let mode = self.dx.i32(if uav { 11 } else { 9 });
        let call = self.dx.call(f, 80, &[mode]);
        self.body.push(block, call, Some(void));
        block
    }

    /// Broadcast one lane per guest wave. All group threads must reach both
    /// barriers so readers finish before the next broadcast reuses the slots.
    pub(super) fn mesh_read_lane(
        &mut self,
        block: usize,
        lane: Value,
        value: Value,
        index: Value,
    ) -> Result<(usize, Value), String> {
        let six = self.dx.i32(6);
        let wave = self.bin(block, BinOp::LShr, lane, six);
        let mask = self.dx.i32(63);
        let in_wave = self.bin(block, BinOp::And, lane, mask);
        let want = self.bin(block, BinOp::And, index, mask);
        let write = self.compare(block, Predicate::Eq, in_wave, want);
        let block = self.when(block, write, |l, b| {
            let at = l.lds_word(b, wave);
            l.body.push(b, Instruction::Store(at, value, 3), Some(l.dx.t.void));
            Ok(b)
        })?;
        self.barrier(block);
        let at = self.lds_word(block, wave);
        let loaded = self.body.push(block, Instruction::Load(self.dx.t.i32, at, 3), Some(self.dx.t.i32));
        self.barrier(block);
        Ok((block, loaded))
    }

    /// Whether any lane of this 64-lane guest wave holds a nonzero `bit`.
    /// Empty waves skip the region, so a workgroup barrier would hang; lane 0
    /// clears the slots and the 64 arrivals spin on an add.
    pub(super) fn mesh_wave_any(&mut self, block: usize, lane: Value, bit: Value) -> Result<(usize, Value), String> {
        self.mesh_wave_reduce(block, lane, bit, false)
    }

    /// How many lanes of this 64-lane guest wave hold a nonzero `bit`.
    pub(super) fn mesh_wave_count(&mut self, block: usize, lane: Value, bit: Value) -> Result<(usize, Value), String> {
        self.mesh_wave_reduce(block, lane, bit, true)
    }

    fn mesh_wave_reduce(
        &mut self,
        mut block: usize,
        lane: Value,
        bit: Value,
        add: bool,
    ) -> Result<(usize, Value), String> {
        self.mesh_vote_gen = self.mesh_vote_gen.checked_add(1).ok_or("direct: mesh VCC vote overflow")?;
        let published = self.dx.i32(self.mesh_vote_gen);
        let six = self.dx.i32(6);
        let wave = self.bin(block, BinOp::LShr, lane, six);
        let mask = self.dx.i32(63);
        let in_wave = self.bin(block, BinOp::And, lane, mask);
        let zero = self.dx.i32(0);
        let one = self.dx.i32(1);
        let is_first = self.compare(block, Predicate::Eq, in_wave, zero);
        let four = self.dx.i32(4);
        let six_w = self.dx.i32(6);
        let eight = self.dx.i32(8);
        let or_index = self.bin(block, BinOp::Add, four, wave);
        let cnt_index = self.bin(block, BinOp::Add, six_w, wave);
        let flag_index = self.bin(block, BinOp::Add, eight, wave);
        let bit = self.bin(block, BinOp::And, bit, one);
        block = self.when(block, is_first, |l, b| {
            let or_at = l.lds_word(b, or_index);
            let cnt_at = l.lds_word(b, cnt_index);
            let flag = l.lds_word(b, flag_index);
            l.body.push(b, Instruction::AtomicRmw(0, or_at, zero), Some(l.dx.t.i32));
            l.body.push(b, Instruction::AtomicRmw(0, cnt_at, zero), Some(l.dx.t.i32));
            l.body.push(b, Instruction::AtomicRmw(0, flag, published), Some(l.dx.t.i32));
            Ok(b)
        })?;
        let ready_h = self.body.add_block();
        let ready_s = self.body.add_block();
        let go = self.body.add_block();
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        self.body.push(block, Instruction::Branch(to(ready_h)), None);
        self.body.add_edge(block, ready_h);
        self.body.add_edge(ready_s, ready_h);
        self.body.seal(ready_h);
        let flag = self.lds_word(ready_h, flag_index);
        let seen = self.body.push(ready_h, Instruction::AtomicRmw(1, flag, zero), Some(self.dx.t.i32));
        let armed = self.compare(ready_h, Predicate::Eq, seen, published);
        self.body.push(ready_h, Instruction::CondBranch(armed, to(go), to(ready_s)), None);
        self.body.add_edge(ready_h, go);
        self.body.add_edge(ready_h, ready_s);
        self.body.seal(ready_s);
        self.body.push(ready_s, Instruction::Branch(to(ready_h)), None);
        self.body.seal(go);
        let or_at = self.lds_word(go, or_index);
        let cnt_at = self.lds_word(go, cnt_index);
        let reduce = if add { 1 } else { 3 };
        self.body.push(go, Instruction::AtomicRmw(reduce, or_at, bit), Some(self.dx.t.i32));
        self.body.push(go, Instruction::AtomicRmw(1, cnt_at, one), Some(self.dx.t.i32));
        let header = self.body.add_block();
        let spin = self.body.add_block();
        let done = self.body.add_block();
        self.body.push(go, Instruction::Branch(to(header)), None);
        self.body.add_edge(go, header);
        self.body.add_edge(spin, header);
        self.body.seal(header);
        let cnt_at = self.lds_word(header, cnt_index);
        let seen = self.body.push(header, Instruction::AtomicRmw(1, cnt_at, zero), Some(self.dx.t.i32));
        let sixty_four = self.dx.i32(64);
        let ready = self.compare(header, Predicate::Uge, seen, sixty_four);
        self.body.push(header, Instruction::CondBranch(ready, to(done), to(spin)), None);
        self.body.add_edge(header, done);
        self.body.add_edge(header, spin);
        self.body.seal(spin);
        self.body.push(spin, Instruction::Branch(to(header)), None);
        self.body.seal(done);
        let or_at = self.lds_word(done, or_index);
        let loaded = self.body.push(done, Instruction::AtomicRmw(1, or_at, zero), Some(self.dx.t.i32));
        Ok((done, loaded))
    }

    /// `ds_swizzle_b32` in a 128-thread mesh group: bitmask or quad mode inside
    /// each 64-lane guest wave. Empty waves skip, so a workgroup barrier would
    /// hang; 64 arrivals publish through LDS and spin, as a VCC vote does.
    pub(super) fn mesh_swizzle(&mut self, ins: &Insn, mut block: usize, lane: Value) -> Result<usize, String> {
        let mode = crate::rdna2::low_word(ins.aux.imm);
        let quad = mode & 0x8000 != 0;
        if ins.raw[0] & 0x3_0000 != 0 || (quad && mode & 0xff00 != 0x8000) {
            return Err("direct: mesh DS swizzle encoding not ported".into());
        }
        self.mesh_vote_gen = self.mesh_vote_gen.checked_add(1).ok_or("direct: mesh swizzle overflow")?;
        let published = self.dx.i32(self.mesh_vote_gen);
        let six = self.dx.i32(6);
        let wave = self.bin(block, BinOp::LShr, lane, six);
        let mask = self.dx.i32(63);
        let in_wave = self.bin(block, BinOp::And, lane, mask);
        let zero = self.dx.i32(0);
        let one = self.dx.i32(1);
        let is_first = self.compare(block, Predicate::Eq, in_wave, zero);
        let partner = if quad {
            let (three, two) = (self.dx.i32(3), self.dx.i32(2));
            let start = self.dx.i32(!3);
            let base = self.bin(block, BinOp::And, in_wave, start);
            let within = self.bin(block, BinOp::And, in_wave, three);
            let at = self.bin(block, BinOp::Mul, within, two);
            let pattern = self.dx.i32(mode & 255);
            let pick = self.bin(block, BinOp::LShr, pattern, at);
            let pick = self.bin(block, BinOp::And, pick, three);
            self.bin(block, BinOp::Or, base, pick)
        } else {
            let start = self.dx.i32(!31);
            let base = self.bin(block, BinOp::And, in_wave, start);
            let (and, or, xor) =
                (self.dx.i32(mode & 31), self.dx.i32((mode >> 5) & 31), self.dx.i32((mode >> 10) & 31));
            let kept = self.bin(block, BinOp::And, in_wave, and);
            let set = self.bin(block, BinOp::Or, kept, or);
            let moved = self.bin(block, BinOp::Xor, set, xor);
            self.bin(block, BinOp::Or, base, moved)
        };
        let ten = self.dx.i32(10);
        let sixty_four = self.dx.i32(64);
        let wave_base = self.bin(block, BinOp::Mul, wave, sixty_four);
        let wave_base = self.bin(block, BinOp::Add, ten, wave_base);
        let value_index = self.bin(block, BinOp::Add, wave_base, in_wave);
        let partner_index = self.bin(block, BinOp::Add, wave_base, partner);
        let six_w = self.dx.i32(6);
        let eight = self.dx.i32(8);
        let cnt_index = self.bin(block, BinOp::Add, six_w, wave);
        let flag_index = self.bin(block, BinOp::Add, eight, wave);
        let source = self.read(block, &ins.src[0])?;
        let active = self.active(block);
        let offered = self.select(block, active, source, zero);
        block = self.when(block, is_first, |l, b| {
            let cnt_at = l.lds_word(b, cnt_index);
            let flag = l.lds_word(b, flag_index);
            l.body.push(b, Instruction::AtomicRmw(0, cnt_at, zero), Some(l.dx.t.i32));
            l.body.push(b, Instruction::AtomicRmw(0, flag, published), Some(l.dx.t.i32));
            Ok(b)
        })?;
        let ready_h = self.body.add_block();
        let ready_s = self.body.add_block();
        let go = self.body.add_block();
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        self.body.push(block, Instruction::Branch(to(ready_h)), None);
        self.body.add_edge(block, ready_h);
        self.body.add_edge(ready_s, ready_h);
        self.body.seal(ready_h);
        let flag = self.lds_word(ready_h, flag_index);
        let seen = self.body.push(ready_h, Instruction::AtomicRmw(1, flag, zero), Some(self.dx.t.i32));
        let armed = self.compare(ready_h, Predicate::Eq, seen, published);
        self.body.push(ready_h, Instruction::CondBranch(armed, to(go), to(ready_s)), None);
        self.body.add_edge(ready_h, go);
        self.body.add_edge(ready_h, ready_s);
        self.body.seal(ready_s);
        self.body.push(ready_s, Instruction::Branch(to(ready_h)), None);
        self.body.seal(go);
        let at = self.lds_word(go, value_index);
        let cnt_at = self.lds_word(go, cnt_index);
        self.body.push(go, Instruction::AtomicRmw(0, at, offered), Some(self.dx.t.i32));
        self.body.push(go, Instruction::AtomicRmw(1, cnt_at, one), Some(self.dx.t.i32));
        let header = self.body.add_block();
        let spin = self.body.add_block();
        let done = self.body.add_block();
        self.body.push(go, Instruction::Branch(to(header)), None);
        self.body.add_edge(go, header);
        self.body.add_edge(spin, header);
        self.body.seal(header);
        let cnt_at = self.lds_word(header, cnt_index);
        let seen = self.body.push(header, Instruction::AtomicRmw(1, cnt_at, zero), Some(self.dx.t.i32));
        let ready = self.compare(header, Predicate::Uge, seen, sixty_four);
        self.body.push(header, Instruction::CondBranch(ready, to(done), to(spin)), None);
        self.body.add_edge(header, done);
        self.body.add_edge(header, spin);
        self.body.seal(spin);
        self.body.push(spin, Instruction::Branch(to(header)), None);
        self.body.seal(done);
        let at = self.lds_word(done, partner_index);
        let loaded = self.body.push(done, Instruction::AtomicRmw(1, at, zero), Some(self.dx.t.i32));
        let d = *ins.dst.first().ok_or("direct: mesh swizzle without a destination")?;
        self.write_vector(done, &d, loaded)?;
        Ok(done)
    }
}
