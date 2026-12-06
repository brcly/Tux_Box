//! Mesh wave masks chosen by a uniform scalar condition, and vector words
//! that every lane of a full guest wave computes alike.
//!
//! `s_cselect_b64 s[n:n+1], exec, 0` keeps this lane's EXEC bit when SCC is
//! set, and zero otherwise. While every lane of the guest wave is in EXEC
//! that bit is the same in every lane. A vertex-count mask leaves inactive
//! lanes at zero. The pair is not a number. Only mask operations, a VCC
//! branch on a uniform pair, and `v_cndmask_b32` may consume it.
use super::*;

fn selected(word: u8, uniform: bool) -> Defined {
    Defined::VertexPredicate { word, uniform }
}

pub(super) fn selected_pair(defined: &BTreeMap<Reg, Defined>, low: u8) -> Option<bool> {
    if low > 104 || !low.is_multiple_of(2) {
        return None;
    }
    match (defined.get(&Reg::S(low)), defined.get(&Reg::S(low + 1))) {
        (
            Some(&Defined::VertexPredicate { word: 0, uniform }),
            Some(&Defined::VertexPredicate { word: 1, uniform: high }),
        ) if uniform == high => Some(uniform),
        // A saved EXEC pair is this lane's bit at the save. Combining it with
        // the live mask is a wave-mask operation, not a numeric one.
        (Some(&Defined::VertexExec(0)), Some(&Defined::VertexExec(1))) => Some(false),
        _ => None,
    }
}

pub(super) fn uniform_source(op: &Opnd, defined: &BTreeMap<Reg, Defined>) -> bool {
    match op {
        Opnd::Vgpr(n) => defined.get(&Reg::V(*n)) == Some(&Defined::WaveUniform),
        Opnd::Sgpr(n) => matches!(defined.get(&Reg::S(*n)), Some(Defined::Word | Defined::BufferCount)),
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
    }
}

fn word_pair(defined: &BTreeMap<Reg, Defined>, low: u8) -> bool {
    low <= 104
        && low.is_multiple_of(2)
        && matches!(defined.get(&Reg::S(low)), Some(Defined::Word))
        && matches!(defined.get(&Reg::S(low + 1)), Some(Defined::Word))
}

fn wave_mask_uniform(defined: &BTreeMap<Reg, Defined>, op: &Opnd, xor_ones: bool) -> Option<bool> {
    match *op {
        Opnd::ExecLo => Some(true),
        Opnd::ConstInt(-1) if xor_ones => Some(true),
        Opnd::Sgpr(n) => selected_pair(defined, n),
        Opnd::VccLo => match defined.get(&Reg::VccLo) {
            Some(&Defined::VertexPredicate { word: 0, uniform }) => Some(uniform),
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
    }
}

impl Lowering<'_, '_> {
    /// This invocation's EXEC bit is still the launch constant. Mesh lowering
    /// admits a path only while all 64 lanes of its guest wave execute it.
    pub(super) fn full_mesh_wave(&mut self, block: usize) -> bool {
        let exec = self.body.read(Reg::ExecLo, block);
        self.known(exec) == Some(1)
    }

    /// Whether a completed VGPR write left the same word in every lane of the
    /// guest wave. `defined` still describes the operands before the write.
    pub(super) fn mesh_uniform_write(&mut self, block: usize, ins: &Insn, defined: &BTreeMap<Reg, Defined>) -> bool {
        matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
            && uniform_alu_sources(ins).is_some_and(|mut sources| sources.all(|op| uniform_source(op, defined)))
            && self.full_mesh_wave(block)
    }

    /// Lower a scalar-selected wave mask and the mask operations which combine
    /// it. Returns false for an instruction that names no such mask.
    pub(super) fn mesh_wave_mask(
        &mut self,
        block: &mut usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        let m = ins.mnemonic.as_str();
        let at = ins.offset;
        if m == "v_cndmask_b32"
            && ins.enc == Enc::Vop3
            && ins.aux.sdwa.is_none()
            && let [a, b, Opnd::Sgpr(n)] = ins.src.as_slice()
            && (selected_pair(defined, *n).is_some() || word_pair(defined, *n))
        {
            let [Opnd::Vgpr(_)] = ins.dst.as_slice() else {
                return Err(format!("direct: mesh wave mask destination of {m} at {at:#x}"));
            };
            self.check_raster_operand(a, defined)?;
            self.check_raster_operand(b, defined)?;
            if selected_pair(defined, *n).is_some() {
                self.instruction(self.current, *block)?;
            } else {
                let lane = self.mesh_lane.ok_or("direct: mesh bitmask needs a lane")?;
                let bit = self.mesh_word_mask_bit(*block, *n, lane);
                let zero = self.dx.i32(0);
                let on = self.compare(*block, Predicate::Ne, bit, zero);
                let va = self.read(*block, a)?;
                let vb = self.read(*block, b)?;
                let value = self.select(*block, on, vb, va);
                self.write_vector(*block, &ins.dst[0], value)?;
            }
            defined.insert(self.reg(&ins.dst[0])?, Defined::Word);
            return Ok(true);
        }
        let (bit, uniform) = match (m, ins.src.as_slice()) {
            ("s_cselect_b64", [chosen, other]) => {
                let inverted = match (chosen, other) {
                    (Opnd::ExecLo, Opnd::ConstInt(0)) => false,
                    (Opnd::ConstInt(0), Opnd::ExecLo) => true,
                    _ => return Err(format!("direct: mesh scalar pair select of {chosen:?} and {other:?} at {at:#x}")),
                };
                if !defined.contains_key(&Reg::Scc) {
                    return Err(format!("direct: mesh scalar pair select needs a defined uniform SCC at {at:#x}"));
                }
                let scc = self.body.read(Reg::Scc, *block);
                let one = self.dx.i32(1);
                // SCC is uniform. Inactive lanes holding the same bit does not
                // change a later VCC zero-test once empty waves have skipped.
                let bit = if inverted { self.bin(*block, BinOp::Xor, scc, one) } else { scc };
                (bit, true)
            }
            ("s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64", [left, right])
                if !matches!(ins.dst.as_slice(), [Opnd::ExecLo]) =>
            {
                let xor_ones = m == "s_xor_b64";
                let left_wave = wave_mask_uniform(defined, left, xor_ones);
                let right_wave = wave_mask_uniform(defined, right, xor_ones);
                let left_words = matches!(left, Opnd::Sgpr(n) if word_pair(defined, *n));
                let right_words = matches!(right, Opnd::Sgpr(n) if word_pair(defined, *n));
                // A Word pair is a uniform 64-bit bitmask only when combined
                // with EXEC, VCC, or a saved mask. Two numbers stay numeric.
                let left_ok = left_wave.is_some() || left_words && right_wave.is_some();
                let right_ok = right_wave.is_some() || right_words && left_wave.is_some();
                if !(left_ok && right_ok) {
                    if left_wave.is_some() || right_wave.is_some() {
                        return Err(format!("direct: mesh wave mask {m} of {left:?} and {right:?} at {at:#x}"));
                    }
                    return Ok(false);
                }
                let a = self.mesh_mask_bit(*block, left, defined)?;
                let b = self.mesh_mask_bit(*block, right, defined)?;
                let one = self.dx.i32(1);
                let bit = if m == "s_or_b64" {
                    self.bin(*block, BinOp::Or, a, b)
                } else if m == "s_xor_b64" {
                    self.bin(*block, BinOp::Xor, a, b)
                } else if m == "s_andn2_b64" {
                    let not_b = self.bin(*block, BinOp::Xor, b, one);
                    self.bin(*block, BinOp::And, a, not_b)
                } else {
                    self.bin(*block, BinOp::And, a, b)
                };
                let ua = left_wave.unwrap_or(false);
                let ub = right_wave.unwrap_or(false);
                (bit, ua && ub)
            }
            _ => return Ok(false),
        };
        match ins.dst.as_slice() {
            [Opnd::Sgpr(n @ 0..=104)] if n.is_multiple_of(2) => {
                self.body.write(Reg::S(*n), *block, bit);
                defined.insert(Reg::S(*n), selected(0, uniform));
                defined.insert(Reg::S(n + 1), selected(1, uniform));
            }
            [Opnd::VccLo] => {
                self.body.write(Reg::VccLo, *block, bit);
                defined.insert(Reg::VccLo, selected(0, uniform));
                defined.remove(&Reg::VccHi);
            }
            _ => return Err(format!("direct: mesh wave mask destination of {m} at {at:#x}")),
        }
        // Bitwise forms set SCC if any lane remains. A uniform pair is this
        // invocation's bit; otherwise the guest wave votes.
        if m != "s_cselect_b64" {
            if uniform {
                self.body.write(Reg::Scc, *block, bit);
                defined.insert(Reg::Scc, Defined::Word);
            } else if let Some(lane) = self.mesh_lane {
                let (next, any) = self.mesh_wave_any(*block, lane, bit)?;
                *block = next;
                self.body.write(Reg::Scc, *block, any);
                defined.insert(Reg::Scc, Defined::Word);
            } else {
                defined.remove(&Reg::Scc);
            }
        }
        Ok(true)
    }

    /// This lane's bit of an EXEC/VCC/saved mask, or of a uniform 64-bit Word pair.
    fn mesh_mask_bit(&mut self, block: usize, op: &Opnd, defined: &BTreeMap<Reg, Defined>) -> Result<Value, String> {
        match *op {
            Opnd::ExecLo | Opnd::ConstInt(-1) => Ok(self.dx.i32(1)),
            Opnd::VccLo => Ok(self.body.read(Reg::VccLo, block)),
            Opnd::Sgpr(n) if selected_pair(defined, n).is_some() => Ok(self.body.read(Reg::S(n), block)),
            Opnd::Sgpr(n) if word_pair(defined, n) => {
                let lane = self.mesh_lane.ok_or("direct: mesh bitmask needs a lane")?;
                Ok(self.mesh_word_mask_bit(block, n, lane))
            }
            Opnd::Sgpr(_)
            | Opnd::Vgpr(_)
            | Opnd::VccHi
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => Err(format!("direct: mesh mask operand {op:?}")),
        }
    }

    /// Lane `k` of the guest wave reads bit `k` of `s[low:low+1]`.
    fn mesh_word_mask_bit(&mut self, block: usize, low: u8, lane: Value) -> Value {
        let lo = self.body.read(Reg::S(low), block);
        let hi = self.body.read(Reg::S(low + 1), block);
        let sixty_three = self.dx.i32(63);
        let thirty_two = self.dx.i32(32);
        let one = self.dx.i32(1);
        let in_wave = self.bin(block, BinOp::And, lane, sixty_three);
        let low_half = self.compare(block, Predicate::Ult, in_wave, thirty_two);
        let word = self.select(block, low_half, lo, hi);
        let high_pos = self.bin(block, BinOp::Sub, in_wave, thirty_two);
        let bitpos = self.select(block, low_half, in_wave, high_pos);
        let shifted = self.masked_shift(block, BinOp::LShr, word, bitpos);
        self.bin(block, BinOp::And, shifted, one)
    }
}
