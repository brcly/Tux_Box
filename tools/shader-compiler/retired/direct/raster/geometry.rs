//! A geometry invocation owns one input primitive and the output records
//! written by its LDS stores. GS messages publish each vertex to stream zero.
mod abi;
use super::*;
pub(super) use abi::Origin;
use tuxbox_dxil::raster::Geometry;

pub(super) fn lower(em: &Emitter, inputs: Vec<Element>, outputs: Vec<Element>) -> Result<Vec<u8>, String> {
    if !crate::hlsl::merged_raster(em.ex) {
        return Err("direct: unrecognized geometry entry layout".into());
    }
    let info = em.ex.gs_info.ok_or("direct: missing geometry launch state")?;
    if !matches!(info.input_primitive, 1..=3)
        || !matches!(info.output_topology, 1 | 3 | 5)
        || !(1..=1024).contains(&info.max_vertex_count)
    {
        return Err("direct: unsupported geometry launch state".into());
    }
    let geometry =
        Geometry { primitive: info.input_primitive, topology: info.output_topology, vertices: info.max_vertex_count };
    let mut raster = Raster {
        stage: StageKind::Geometry,
        geometry: Some(geometry),
        mesh: None,
        early_depth: false,
        dependencies: vec![0; scalar_count(&inputs)],
        inputs,
        outputs,
    };
    let sites = BTreeSet::new();
    let mut l = Lowering::new(em, false, false, false, &sites)?;
    let ty = l.dx.m.ty(Type::Function(l.dx.t.void, vec![]));
    let main = l.dx.m.function("main", ty, &[]);
    let mut defined = BTreeMap::new();
    for (reg, value) in [(Reg::ExecLo, 1), (Reg::Hw(0), 0xc0)] {
        let v = l.dx.i32(value);
        l.body.set_initial(reg, v);
        defined.insert(reg, Defined::Word);
    }
    l.body.seal(0);
    resources::entry(&mut l, &mut defined)?;
    abi::entry(&mut defined);
    let mut stream = Stream {
        emitted: 0,
        slots: BTreeMap::new(),
        loads: HashMap::new(),
        input_use: 0,
        stride: scalar_count(&raster.outputs).next_multiple_of(4),
    };
    let primitive_bytes =
        u32::try_from(stream.stride).expect("raster signature stride") * 4 * u32::from(geometry.vertices);
    let mut code = em.insns.iter().enumerate();
    while let Some((i, ins)) = code.next() {
        l.current = i;
        if abi::primitive_mask(&em.insns[i..], &mut defined) {
            code.nth(2);
            continue;
        }
        match ins.mnemonic.as_str() {
            "s_endpgm" => break,
            "s_waitcnt" | "s_nop" | "v_nop" | "s_inst_prefetch" => continue,
            "ds_read_b32" | "ds_read2_b32" | "ds_write_b32" | "ds_write2_b32" => {
                stream.lds(&mut l, ins, &raster, geometry, &mut defined)?;
            }
            "s_sendmsg" => stream.message(&mut l, ins, &mut raster, geometry)?,
            _ => {
                if abi::instruction(&mut l, ins, &mut defined, primitive_bytes)? {
                    continue;
                }
                if ins.enc == Enc::Smem && ins.op <= 4 {
                    let Some(Opnd::Sgpr(base)) = ins.src.first() else {
                        return Err("direct: geometry table address".into());
                    };
                    let Some(Defined::Table(table)) = defined.get(&Reg::S(*base)) else {
                        return Err("direct: geometry load has no descriptor table".into());
                    };
                    let offset = u32::try_from(ins.aux.imm).map_err(|_| "direct: geometry descriptor offset")?;
                    if em.fssm_descriptor(*table, offset, 32).is_none() {
                        return Err("direct: unverified geometry table descriptor".into());
                    }
                    if em.ex.root_sig.is_some() {
                        em.table_binding_space(*table, offset, 32)?;
                    }
                }
                if abi::predicate(&mut l, ins, &mut defined)? {
                    continue;
                }
                if resources::lower(&mut l, 0, ins, &mut defined, None)? {
                    continue;
                }
                // A scalar condition is consumed only when explicitly tracked.
                if matches!(ins.mnemonic.as_str(), "s_cselect_b32" | "s_cselect_b64") {
                    return Err("direct: unsupported geometry scalar select".into());
                }
                let reg = l.raster_alu(0, ins, &defined)?;
                defined.insert(reg, Defined::Word);
            }
        }
    }
    for e in &mut raster.inputs {
        e.used = u8::try_from((stream.input_use >> (e.register * 4 + e.first)) & ((1 << e.columns) - 1))
            .expect("component mask");
    }
    l.body.push(0, Instruction::Return(None), None);
    ir::define(&mut l.dx, main, l.body);
    Ok(l.dx.finish_raster(main, raster))
}

struct Stream {
    emitted: u16,
    stride: usize,
    slots: BTreeMap<usize, Value>,
    loads: HashMap<Value, u128>,
    input_use: u128,
}

impl Stream {
    fn lds(
        &mut self,
        l: &mut Lowering,
        ins: &Insn,
        raster: &Raster,
        g: Geometry,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(), String> {
        let base = ins.src.first().ok_or("direct: missing geometry LDS base")?;
        if ins.raw[0] & (1 << 17) != 0 {
            return Err("direct: geometry LDS operation selects GDS".into());
        }
        let reading = ins.mnemonic.starts_with("ds_read");
        let vertex = match (reading, defined.get(&l.reg(base)?)) {
            (true, Some(Defined::Geometry(Origin::Vertex(k)))) if u32::from(*k) < g.primitive => u32::from(*k),
            (false, Some(Defined::Geometry(Origin::PrimitiveBase))) => 0,
            _ => return Err("direct: unresolved geometry LDS address".into()),
        };
        let offsets = ins.raw[0] & 0xffff;
        let pair = ins.mnemonic.ends_with("2_b32");
        let offsets = if pair { [Some((offsets & 255) * 4), Some((offsets >> 8) * 4)] } else { [Some(offsets), None] };
        let mut result = Vec::new();
        for (k, offset) in offsets.into_iter().flatten().enumerate() {
            let address = offset;
            if address % 4 != 0 {
                return Err("direct: unaligned geometry LDS address".into());
            }
            if reading {
                let word = address >> 2;
                let (row, col) = record_field(&raster.inputs, word).ok_or("direct: unmapped geometry input address")?;
                let axis = l.dx.i32(vertex);
                result.push(l.raster_vertex_input(
                    0,
                    (u8::try_from(row).expect("signature row"), col),
                    &raster.inputs[row],
                    axis,
                    &mut self.loads,
                ));
            } else {
                let src = ins.src.get(k + 1).ok_or("direct: missing geometry LDS store value")?;
                l.check_raster_operand(src, defined)?;
                let slot = (address / 4) as usize;
                if slot >= self.stride * usize::from(g.vertices) {
                    return Err("direct: geometry output LDS address outside declared vertices".into());
                }
                self.slots.insert(slot, l.read(0, src)?);
            }
        }
        if reading {
            let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else {
                return Err("direct: invalid geometry load destination".into());
            };
            for (k, value) in (0u8..).zip(result) {
                let reg = Reg::V(dst.checked_add(k).ok_or("direct: geometry load range overflow")?);
                l.body.write(reg, 0, value);
                defined.insert(reg, Defined::Word);
            }
        }
        Ok(())
    }

    fn message(&mut self, l: &mut Lowering, ins: &Insn, raster: &mut Raster, g: Geometry) -> Result<(), String> {
        let msg = ins.raw[0] & 0xffff;
        let (op, name) = match msg {
            0x03 => return Ok(()),
            0x12 => (98, "dx.op.cutStream"),
            0x22 => (97, "dx.op.emitStream"),
            0x32 => (99, "dx.op.emitThenCutStream"),
            _ => return Err("direct: unsupported geometry stream message".into()),
        };
        if msg & 0x20 != 0 {
            if self.emitted >= g.vertices {
                return Err("direct: geometry emits beyond its declared maximum".into());
            }
            for (row, e) in (0u8..).zip(&mut raster.outputs) {
                for col in 0..e.columns {
                    let word = e.register * 4 + e.first + col;
                    let slot = usize::from(self.emitted) * self.stride + usize::from(word);
                    let &value = self.slots.get(&slot).ok_or("direct: geometry emits an unwritten output component")?;
                    if e.semantic == 3 {
                        l.body.precise(value);
                    }
                    let inputs = l.body.input_mask(value, &self.loads);
                    self.input_use |= inputs;
                    for (i, dep) in raster.dependencies.iter_mut().enumerate() {
                        if inputs & (1 << i) != 0 {
                            *dep |= 1 << word;
                        }
                    }
                    e.used |= 1 << col;
                    l.raster_output(0, row, col, e.component, value);
                }
            }
            self.emitted += 1;
        }
        let byte = l.dx.t.i8;
        let f = l.dx.op(name, l.dx.t.void, &[byte], &[Attr::NoUnwind]);
        let zero = l.dx.int(byte, 0);
        let call = l.dx.call(f, op, &[zero]);
        l.body.push(0, call, None);
        Ok(())
    }
}
