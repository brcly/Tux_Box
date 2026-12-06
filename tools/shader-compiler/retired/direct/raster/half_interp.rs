//! Packed binary16 parameters use per-vertex values and perspective-center weights.
use super::*;

pub(super) fn prepare(em: &Emitter, inputs: &mut Vec<Element>) -> Result<Option<u8>, String> {
    let mut rows = BTreeSet::new();
    for ins in em.insns.iter().filter(|i| i.mnemonic == "v_interp_p1ll_f16") {
        let (attr, chan, high) = Emitter::f16_interp_descriptor(ins.raw[1]);
        let (row, _) =
            em.ps_attrs.get(attr).and_then(|p| p.component(chan, high)).ok_or("direct: unresolved half attribute")?;
        rows.insert(row);
    }
    if rows.is_empty() {
        return Ok(None);
    }
    for (input, e) in em.ex.input_sig.iter().zip(&mut *inputs) {
        if rows.contains(&input.register) {
            if input.comp_type != 6 || e.interpolation != 2 {
                return Err("direct: incompatible raster row for per-vertex half attributes".into());
            }
            e.interpolation = 1;
        }
    }
    let row = u8::try_from(inputs.len()).map_err(|_| "direct: too many raster inputs")?;
    inputs.push(Element {
        name: "SV_Barycentrics".into(),
        index: 0,
        system: 23,
        semantic: 28,
        component: 3,
        register: u8::MAX,
        first: 0,
        columns: 3,
        interpolation: 2,
        used: 0,
    });
    Ok(Some(row))
}

impl Lowering<'_, '_> {
    fn vertex_attribute(&mut self, block: usize, row: u32, col: u8, vertex: u8) -> Value {
        let (f32, i32, i8) = (self.dx.t.f32, self.dx.t.i32, self.dx.t.i8);
        let f = self.dx.op("dx.op.attributeAtVertex.f32", f32, &[i32, i32, i8, i8], &[Attr::NoUnwind, Attr::ReadNone]);
        let id = self.dx.i32(row);
        let zero = self.dx.i32(0);
        let col = self.dx.int(i8, i64::from(col));
        let vertex = self.dx.int(i8, i64::from(vertex));
        let call = self.dx.call(f, 137, &[id, zero, col, vertex]);
        self.body.push(block, call, Some(f32))
    }

    // Reconstruct the paired instructions after proving that both weights and the partial survived.
    pub(super) fn interpolate_half(
        &mut self,
        block: usize,
        p1: &Insn,
        p2: &Insn,
        weights: [Value; 2],
        inputs: &[Element],
        initialized: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(), String> {
        if self.em.ex.stage != Stage::Pixel
            || p1.mnemonic != "v_interp_p1ll_f16"
            || p1.enc != Enc::Vop3
            || p2.enc != Enc::Vop3
            || p2.mnemonic != "v_interp_p2_f16"
            || p1.raw[0] & 0xff00 != 0
            || p2.raw[0] & 0xff00 != 0
            || (p1.raw[1] | p2.raw[1]) >> 27 != 0
            || (p1.raw[1] ^ p2.raw[1]) & 511 != 0
            || p1.src.get(1) != Some(&Opnd::Vgpr(0))
            || p2.src.get(1) != Some(&Opnd::Vgpr(1))
            || p2.src.get(2) != p1.dst.first()
            || p1.dst == [Opnd::Vgpr(1)]
            || crate::meta::ps_input_enable(&self.em.ex.fssm).is_none_or(|bits| bits & 3 != 2)
        {
            return Err("direct: half interpolation needs a matching perspective-center pair".into());
        }
        let (attr, chan, high) = Emitter::f16_interp_descriptor(p1.raw[1]);
        let (row, col) = self
            .em
            .ps_attrs
            .get(attr)
            .and_then(|p| p.component(chan, high))
            .ok_or("direct: unresolved half attribute")?;
        let (id, field) = sig_lookup(&self.em.ex.input_sig, row, col).ok_or("direct: missing half component")?;
        let e = &inputs[id];
        if self.em.ex.input_sig[id].comp_type != 6 || e.interpolation != 1 || e.name.contains("_centroid") {
            return Err("direct: unsupported half interpolation signature".into());
        }
        let dest = &p2.dst[0];
        let reg = self.reg(dest)?;
        let id = u32::try_from(id).expect("signature ID");
        let field = u8::try_from(field).expect("component");
        let [base, b, c] = [0, 1, 2].map(|vertex| self.vertex_attribute(block, id, field, vertex));
        // SPI delivers a binary16 base and two binary16 differences. Their
        // nearest-even rounding precedes both interpolation instructions.
        let mut value = base;
        for (vertex, weight) in [b, c].into_iter().zip(weights) {
            let delta = self.exact(block, BinOp::Sub, vertex, base);
            let bits = self.as_bits(block, delta);
            let difference = self.f16_bits(block, bits, false);
            let difference = self.half_to_f32(block, difference);
            let w = self.as_float(block, weight);
            value = self.tertiary(block, super::super::float::op::FMAD, difference, w, value);
            self.body.precise(value);
        }
        let bits = self.as_bits(block, value);
        let half = if self.em.regs.contains("tb_fp_mode") {
            let mode = self.body.read(Reg::Hw(0), block);
            self.mode_half(block, bits, mode)
        } else {
            self.f16_bits(block, bits, false)
        };
        let word = if initialized.get(&reg) == Some(&Defined::Word) {
            let old = self.read(block, dest)?;
            let mask = self.dx.i32(0xffff_0000);
            let upper = self.bin(block, BinOp::And, old, mask);
            self.bin(block, BinOp::Or, upper, half)
        } else {
            // Only a low-half consumer may use this result until a full write.
            initialized.insert(reg, Defined::LowHalf);
            half
        };
        self.write_vector(block, dest, word)?;
        Ok(())
    }
}
