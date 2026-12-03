//! Byte sums of absolute differences. Quad forms slide the source by one
//! byte for each accumulator. A zero reference byte masks its contribution.
use super::Lowering;
use crate::rdna2::{Enc, Insn, Opnd};
use tuxbox_dxil::module::{BinOp, Predicate, Value};

impl Lowering<'_, '_> {
    fn sad_bytes(&mut self, block: usize, word: Value) -> [Value; 4] {
        let mask = self.dx.i32(255);
        [0, 8, 16, 24].map(|shift| {
            let n = self.dx.i32(shift);
            let field = self.bin(block, BinOp::LShr, word, n);
            self.bin(block, BinOp::And, field, mask)
        })
    }

    fn byte_difference_sum(&mut self, block: usize, window: &[Value], reference: &[Value; 4], masked: bool) -> Value {
        let zero = self.dx.i32(0);
        let mut sum = zero;
        for (&x, &y) in window.iter().zip(reference) {
            let less = self.compare(block, Predicate::Ult, x, y);
            let xy = self.bin(block, BinOp::Sub, x, y);
            let yx = self.bin(block, BinOp::Sub, y, x);
            let mut difference = self.select(block, less, yx, xy);
            if masked {
                let skip = self.compare(block, Predicate::Eq, y, zero);
                difference = self.select(block, skip, zero, difference);
            }
            sum = self.bin(block, BinOp::Add, sum, difference);
        }
        sum
    }

    pub(super) fn byte_sad(&mut self, ins: &Insn, block: usize) -> Result<usize, String> {
        let (Some(&Opnd::Vgpr(dst)), [a, b, c]) = (ins.dst.first(), ins.src.as_slice()) else {
            return Err("direct: invalid SAD operands".into());
        };
        if ins.enc != Enc::Vop3 || !ins.is_complete() || ins.raw[0] & 0xff00 != 0 || ins.raw[1] >> 27 != 0 {
            return Err("direct: unsupported SAD encoding or modifiers".into());
        }
        let a_lo = self.read(block, a)?;
        let b = self.read(block, b)?;
        let low = self.sad_bytes(block, a_lo);
        let reference = self.sad_bytes(block, b);
        if ins.mnemonic == "v_msad_u8" {
            let acc = self.read(block, c)?;
            let sum = self.byte_difference_sum(block, &low, &reference, true);
            let result = self.bin(block, BinOp::Add, acc, sum);
            self.write_vector(block, &Opnd::Vgpr(dst), result)?;
            return Ok(block);
        }

        let (Opnd::Vgpr(a), Opnd::Vgpr(c)) = (a, c) else {
            return Err("direct: quad SAD needs VGPR source ranges".into());
        };
        let packed = ins.mnemonic != "v_mqsad_u32_u8";
        let last = if packed { 1 } else { 3 };
        if c.checked_add(last).is_none() || dst.checked_add(last).is_none() {
            return Err("direct: quad SAD past v255".into());
        }
        let high = self.read(block, &Opnd::Vgpr(a.checked_add(1).ok_or("direct: quad SAD past v255")?))?;
        let high = self.sad_bytes(block, high);
        let bytes = [low, high].concat();
        let masked = ins.mnemonic != "v_qsad_pk_u16_u8";
        let mut sums = bytes
            .windows(4)
            .take(4)
            .map(|w| self.byte_difference_sum(block, w, &reference, masked))
            .collect::<Vec<_>>();
        // Read every accumulator before writing any potentially overlapping destination.
        let half = self.dx.i32(16);
        let mask = self.dx.i32(0xffff);
        for k in 0..=last {
            let acc = self.read(block, &Opnd::Vgpr(*c + k))?;
            let i = usize::from(k);
            sums[i] = if packed {
                let low = self.bin(block, BinOp::Add, acc, sums[2 * i]);
                let low = self.bin(block, BinOp::And, low, mask);
                let high = self.bin(block, BinOp::LShr, acc, half);
                let high = self.bin(block, BinOp::Add, high, sums[2 * i + 1]);
                let high = self.bin(block, BinOp::Shl, high, half);
                self.bin(block, BinOp::Or, low, high)
            } else {
                self.bin(block, BinOp::Add, acc, sums[i])
            };
        }
        for (k, word) in (0..=last).zip(sums) {
            self.write_vector(block, &Opnd::Vgpr(dst + k), word)?;
        }
        Ok(block)
    }
}
