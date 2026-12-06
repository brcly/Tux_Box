//! Raster signature exports and input dependency tracking.
use super::*;

impl Lowering<'_, '_> {
    pub(super) fn capture_output(
        &mut self,
        block: usize,
        row: usize,
        col: usize,
        value: Value,
        defined: &mut BTreeMap<Reg, Defined>,
    ) {
        let reg = Reg::Output(u8::try_from(row).expect("raster row"), u8::try_from(col).expect("raster component"));
        self.body.write(reg, block, value);
        defined.insert(reg, Defined::Word);
    }

    pub(super) fn raster_return(
        &mut self,
        block: usize,
        raster: &mut Raster,
        state: &branch::State,
        loads: &HashMap<Value, u128>,
        bary_loads: &HashMap<Value, u128>,
    ) -> Result<(u128, u128), String> {
        let (mut input_use, mut bary_use) = (0, 0);
        if let Some(killed) = state.discard {
            kill::discard(self, block, killed);
        }
        for (row, e) in (0u8..).zip(&mut raster.outputs) {
            for col in 0..e.columns {
                let output = Reg::Output(row, col);
                if !state.defined.contains_key(&output) {
                    return Err("direct: raster output component has no export".into());
                }
                let v = self.body.read(output, block);
                if self.em.ex.stage == Stage::Vertex && e.semantic == 3 {
                    self.body.precise(v);
                }
                let mask = self.body.input_mask(v, loads);
                input_use |= mask;
                bary_use |= self.body.input_mask(v, bary_loads);
                for (n, dep) in raster.dependencies.iter_mut().enumerate() {
                    if e.allocated() && mask & (1 << n) != 0 {
                        *dep |= 1 << (e.register * 4 + e.first + col);
                    }
                }
                e.used |= 1 << col;
                self.raster_output(block, row, col, e.component, v);
            }
        }
        self.body.push(block, Instruction::Return(None), None);
        Ok((input_use, bary_use))
    }

    pub(super) fn export_parameter(
        &mut self,
        block: usize,
        ins: &Insn,
        outputs: &[Element],
        initialized: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(), String> {
        let target = ins.aux.imm;
        // A position-only vertex program may still issue the hardware's
        // PARAM0 export. Its output signature exposes no parameter to a PS.
        if target == 32 && outputs.len() == 1 && outputs[0].semantic == 3 && self.em.out_params.is_empty() {
            return Ok(());
        }
        let param = self
            .em
            .out_params
            .get(usize::try_from(target - 32).expect("parameter"))
            .ok_or("direct: unmapped parameter export")?;
        if ins.aux.imm2 & 1 != 0 {
            return Err("direct: compressed vertex parameter export".into());
        }
        for (row, e) in outputs.iter().enumerate().filter(|(_, e)| e.semantic == 0) {
            for col in 0..e.columns {
                let Some((chan, high)) = param.channel(u32::from(e.register), usize::from(e.first + col)) else {
                    continue;
                };
                if ins.aux.mask & (1 << chan) == 0 {
                    continue;
                }
                let src = ins.src.get(chan).ok_or("direct: incomplete parameter export")?;
                self.check_raster_operand(src, initialized)?;
                let mut bits = self.read(block, src)?;
                if let Some(high) = high {
                    if high {
                        let shift = self.dx.i32(16);
                        bits = self.bin(block, BinOp::LShr, bits, shift);
                    }
                    let f = self.half_to_f32(block, bits);
                    bits = self.as_bits(block, f);
                }
                self.capture_output(block, row, usize::from(col), bits, initialized);
            }
        }
        Ok(())
    }

    pub(super) fn interpolate(
        &mut self,
        block: usize,
        ins: &Insn,
        second: &Insn,
        inputs: &[Element],
        loads: &mut HashMap<Value, u128>,
    ) -> Result<Reg, String> {
        if self.em.ex.stage != Stage::Pixel
            || ins.enc != Enc::Vinterp
            || ins.op != 0
            || second.enc != Enc::Vinterp
            || second.op != 1
            || ins.dst != second.dst
            || ins.aux.imm != second.aux.imm
            || ins.aux.imm2 != second.aux.imm2
            || ins.src != [Opnd::Vgpr(0)]
            || second.src != [Opnd::Vgpr(1)]
            || ins.dst == [Opnd::Vgpr(1)]
            || crate::meta::ps_input_enable(&self.em.ex.fssm).is_none_or(|bits| bits & 3 != 2)
        {
            return Err("direct: raster interpolation needs an unmodified perspective-center pair".into());
        }
        let attr = usize::try_from(ins.aux.imm).map_err(|_| "direct: invalid raster attribute")?;
        let Some(Param::Full(row)) = self.em.ps_attrs.get(attr) else {
            return Err("direct: unresolved raster attribute".into());
        };
        let col = u8::try_from(ins.aux.imm2).map_err(|_| "direct: invalid raster channel")?;
        let (id, field) = sig_lookup(&self.em.ex.input_sig, *row, usize::from(col))
            .ok_or("direct: missing raster input component")?;
        let e = &inputs[id];
        if e.component != 3
            || e.interpolation != 2
            || e.name.contains("_centroid")
            || self.em.flat_attrs.contains(&attr)
        {
            return Err("direct: unsupported raster interpolation signature".into());
        }
        let value = self.raster_input(
            block,
            u8::try_from(id).expect("signature ID"),
            u8::try_from(field).expect("component"),
            e,
            loads,
        );
        let reg = self.reg(ins.dst.first().ok_or("direct: missing interpolation destination")?)?;
        self.write_vector(block, &ins.dst[0], value)?;
        Ok(reg)
    }

    pub(super) fn check_raster_operand(&self, op: &Opnd, initialized: &BTreeMap<Reg, Defined>) -> Result<(), String> {
        if matches!(op, Opnd::ConstInt(_) | Opnd::Literal(_) | Opnd::ConstF32(_))
            || matches!(op, Opnd::Vgpr(_) | Opnd::Sgpr(_))
                && matches!(
                    initialized.get(&self.reg(op)?),
                    Some(
                        Defined::Word
                            | Defined::WaveUniform
                            | Defined::BufferCount
                            | Defined::HeapDescriptor(1..=3)
                            | Defined::Descriptor(1..=3),
                    )
                )
        {
            return Ok(());
        }
        if *op == Opnd::VccLo
            && (initialized.get(&Reg::VccLo) == Some(&Defined::WaveUniform)
                || self.em.ex.stage != Stage::Pixel && initialized.get(&Reg::VccLo) == Some(&Defined::Word))
        {
            return Ok(());
        }
        if *op == Opnd::VccHi
            && self.em.ex.stage == Stage::Pixel
            && initialized.get(&Reg::VccHi) == Some(&Defined::Word)
        {
            return Ok(());
        }
        Err(format!("direct: unbound raster operand {op:?} at {:#x}", self.em.insns[self.current].offset))
    }
    pub(super) fn raster_input(
        &mut self,
        block: usize,
        row: u8,
        col: u8,
        e: &Element,
        loads: &mut HashMap<Value, u128>,
    ) -> Value {
        let vertex = self.dx.undef(self.dx.t.i32);
        self.raster_vertex_input(block, (row, col), e, vertex, loads)
    }

    pub(super) fn raster_vertex_input(
        &mut self,
        block: usize,
        (row, col): (u8, u8),
        e: &Element,
        vertex: Value,
        loads: &mut HashMap<Value, u128>,
    ) -> Value {
        let (i32, i8, f32) = (self.dx.t.i32, self.dx.t.i8, self.dx.t.f32);
        let (name, ty) = if e.component == 3 { ("dx.op.loadInput.f32", f32) } else { ("dx.op.loadInput.i32", i32) };
        let f = self.dx.op(name, ty, &[i32, i32, i8, i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let id = self.dx.i32(u32::from(row));
        let zero = self.dx.i32(0);
        let c = self.dx.int(i8, i64::from(col));
        let call = self.dx.call(f, 4, &[id, zero, c, vertex]);
        let raw = self.body.push(block, call, Some(ty));
        let bit = if e.allocated() { e.register * 4 + e.first + col } else { col };
        loads.insert(raw, 1 << bit);
        if e.component == 3 { self.as_bits(block, raw) } else { raw }
    }
    pub(super) fn raster_output(&mut self, block: usize, row: u8, col: u8, component: u8, v: Value) {
        let (i32, i8, f32) = (self.dx.t.i32, self.dx.t.i8, self.dx.t.f32);
        let (name, ty, value) = if component == 3 {
            ("dx.op.storeOutput.f32", f32, self.as_float(block, v))
        } else {
            ("dx.op.storeOutput.i32", i32, v)
        };
        let f = self.dx.op(name, self.dx.t.void, &[i32, i32, i8, ty], &[Attr::NoUnwind]);
        let id = self.dx.i32(u32::from(row));
        let zero = self.dx.i32(0);
        let c = self.dx.int(i8, i64::from(col));
        let call = self.dx.call(f, 5, &[id, zero, c, value]);
        self.body.push(block, call, None);
    }
}
