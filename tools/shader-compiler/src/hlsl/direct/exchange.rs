//! Lane moves the rewrites turned DPP16 and DPP8 moves into (`rewrite::quad`):
//! the neighbour's value is read before the guards, by every lane of the wave
//! (`emit_exchange_read`), then written where EXEC and the row and bank masks
//! allow (`emit_quad_exchange`). A program with them is walked (`walk`).
use super::Lowering;
use crate::hlsl::{OP_DPP_BINARY, OP_DPP8_MOVE, OP_QUAD_MOVE, OP_ROW_ROR_MOVE, OP_ROW_SHARE_MOVE, OP_ROW_SHIFT_MOVE};
use crate::rdna2::Insn;
use tuxbox_dxil::module::{BinOp, Predicate, Value};

impl Lowering<'_, '_> {
    /// The value a lane move gives this lane, read by every lane.
    pub(super) fn exchange_read(&mut self, ins: &Insn, block: usize) -> Result<Value, String> {
        if ins.op == OP_DPP_BINARY {
            return Err(format!("direct: {} as a DPP binary exchange not ported", ins.mnemonic));
        }
        let selector = ins.aux.imm;
        let lane = self.lane_index(block);
        let k = |l: &mut Self, v: u32| l.dx.i32(v);
        let pick = |l: &mut Self, group: u32, bits: u32, width: u32| {
            let start = k(l, !group);
            let base = l.bin(block, BinOp::And, lane, start);
            let mask = k(l, group);
            let within = l.bin(block, BinOp::And, lane, mask);
            let step = k(l, width);
            let at = l.bin(block, BinOp::Mul, within, step);
            let pattern = k(l, u32::try_from(selector & 0xffff_ffff).expect("a selector word"));
            let shifted = l.masked_shift(block, BinOp::LShr, pattern, at);
            let b = k(l, bits);
            let chosen = l.bin(block, BinOp::And, shifted, b);
            l.bin(block, BinOp::Or, base, chosen)
        };
        let row = |l: &mut Self| {
            let start = k(l, !15);
            l.bin(block, BinOp::And, lane, start)
        };
        let mut offset = None;
        let source_lane = match ins.op {
            OP_QUAD_MOVE => pick(self, 3, 3, 2),
            OP_DPP8_MOVE => pick(self, 7, 7, 3),
            OP_ROW_SHARE_MOVE => {
                let base = row(self);
                let s = k(self, u32::try_from(selector & 0xffff_ffff).expect("a selector word"));
                self.bin(block, BinOp::Or, base, s)
            }
            OP_ROW_ROR_MOVE => {
                let base = row(self);
                let s = k(self, u32::try_from(selector & 0xffff_ffff).expect("a selector word"));
                let moved = self.bin(block, BinOp::Sub, lane, s);
                let fifteen = k(self, 15);
                let within = self.bin(block, BinOp::And, moved, fifteen);
                self.bin(block, BinOp::Or, base, within)
            }
            OP_ROW_SHIFT_MOVE => {
                let fifteen = k(self, 15);
                let within = self.bin(block, BinOp::And, lane, fifteen);
                let s = k(self, u32::try_from(selector.unsigned_abs()).map_err(|_| "direct: shift selector")?);
                let shifted = self.bin(block, if selector < 0 { BinOp::Sub } else { BinOp::Add }, within, s);
                offset = Some(shifted);
                let base = row(self);
                let wrapped = self.bin(block, BinOp::And, shifted, fifteen);
                self.bin(block, BinOp::Or, base, wrapped)
            }
            _ => {
                let s = k(self, u32::try_from(selector & 0xffff_ffff).expect("a selector word"));
                self.bin(block, BinOp::Xor, lane, s)
            }
        };
        // DPP8 carries FI in its source code and has no bound control.
        let dpp8 = ins.op == OP_DPP8_MOVE;
        let fetch_inactive = if dpp8 { ins.raw[0] & 0x1ff == 234 } else { ins.raw[1] & (1 << 18) != 0 };
        let bound_ctrl = dpp8 || ins.raw[1] & (1 << 19) != 0;
        let source = self.read(block, &ins.src[0])?;
        let zero = k(self, 0);
        let d = *ins.dst.first().ok_or("direct: lane move without a destination")?;
        let mut value = if fetch_inactive {
            self.read_lane(block, source, source_lane)
        } else if bound_ctrl {
            let active = self.active(block);
            let offered = self.select(block, active, source, zero);
            self.read_lane(block, offered, source_lane)
        } else {
            // An inactive source leaves this lane's destination as it was.
            let moved = self.read_lane(block, source, source_lane);
            let active = self.active(block);
            let on = self.zext(block, active);
            let held = self.read_lane(block, on, source_lane);
            let held = self.compare(block, Predicate::Ne, held, zero);
            let old = self.read(block, &d)?;
            self.select(block, held, moved, old)
        };
        if let Some(offset) = offset {
            let sixteen = k(self, 16);
            let outside = self.compare(block, Predicate::Uge, offset, sixteen);
            let fallback = if bound_ctrl { zero } else { self.read(block, &d)? };
            value = self.select(block, outside, fallback, value);
        }
        Ok(value)
    }

    /// The lane move's write: masked by its DPP16 rows and banks, then by EXEC.
    pub(super) fn exchange_write(&mut self, ins: &Insn, block: usize, value: Value) -> Result<usize, String> {
        let d = *ins.dst.first().ok_or("direct: lane move without a destination")?;
        let control = ins.raw.get(1).copied().unwrap_or(0);
        let mut value = value;
        if ins.op != OP_DPP8_MOVE && control >> 24 != 0xff {
            if self.em.ex.stage != crate::Stage::Compute {
                return Err("direct: masked DPP16 move outside a compute program".into());
            }
            let lane = self.lane_index(block);
            let (rows, banks) = (self.dx.i32(control >> 28), self.dx.i32((control >> 24) & 15));
            let (four, two, three, one) = (self.dx.i32(4), self.dx.i32(2), self.dx.i32(3), self.dx.i32(1));
            let r = self.bin(block, BinOp::LShr, lane, four);
            let row = self.masked_shift(block, BinOp::LShr, rows, r);
            let b = self.bin(block, BinOp::LShr, lane, two);
            let b = self.bin(block, BinOp::And, b, three);
            let bank = self.masked_shift(block, BinOp::LShr, banks, b);
            let on = self.bin(block, BinOp::And, row, bank);
            let on = self.bin(block, BinOp::And, on, one);
            let zero = self.dx.i32(0);
            let on = self.compare(block, Predicate::Ne, on, zero);
            let old = self.read(block, &d)?;
            value = self.select(block, on, value, old);
        }
        self.write_vector(block, &d, value)?;
        Ok(block)
    }
}
