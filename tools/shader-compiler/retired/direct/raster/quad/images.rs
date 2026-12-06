//! A read-only resource and uniform addressing arguments return one value for
//! every selected lane. Keep the unmasked result for scalar consumers, even
//! when another lane in that quad did not receive the VGPR write.
use super::*;

pub(in super::super) enum Read {
    Image,
    Buffer,
}

impl QuadExec {
    pub(in super::super) fn uniform_read(
        &mut self,
        l: &mut Lowering,
        block: usize,
        inputs: &[Opnd],
        dst: u8,
        words: u8,
        kind: Read,
    ) -> Result<bool, String> {
        if !inputs.iter().all(|op| self.uniform_source(l, block, op)) {
            return Ok(false);
        }
        let mut prior_inputs = BTreeMap::new();
        for input in inputs {
            if let Opnd::Vgpr(n) = *input {
                let scalar = self.scalar_value(l, block, n).expect("uniform texture argument");
                let reg = Reg::V(n);
                prior_inputs.insert(reg, (l.body.read(reg, block), scalar));
            }
        }
        let mut outputs = Vec::new();
        for k in 0..words {
            let n = dst.checked_add(k).ok_or("direct: uniform image destination overflow")?;
            outputs.push((n, l.body.read(Reg::V(n), block)));
        }
        let exec = l.body.read(Reg::ExecLo, block);
        let one = l.dx.i32(1);
        for (&reg, &(_, scalar)) in &prior_inputs {
            l.body.write(reg, block, scalar);
        }
        l.body.write(Reg::ExecLo, block, one);
        match kind {
            Read::Image => l.image(l.current, block)?,
            Read::Buffer => l.buffer(l.current, block)?,
        };
        let values: Vec<_> = outputs.iter().map(|&(n, _)| l.body.read(Reg::V(n), block)).collect();
        for (reg, (value, _)) in prior_inputs {
            l.body.write(reg, block, value);
        }
        for &(n, prior) in &outputs {
            l.body.write(Reg::V(n), block, prior);
        }
        l.body.write(Reg::ExecLo, block, exec);
        for ((n, _), scalar) in outputs.into_iter().zip(values) {
            l.write_vector(block, &Opnd::Vgpr(n), scalar)?;
            self.broadcasts.insert(n, (l.body.read(Reg::V(n), block), self.exec, scalar));
        }
        Ok(true)
    }
}
