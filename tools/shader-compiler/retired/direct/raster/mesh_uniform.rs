//! Scalar-derived vector values under EXEC. The shadow is uniform only for
//! the current active lanes. Guest VGPRs retain their inactive values.
use super::*;

pub(super) fn value(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &BTreeMap<Reg, Defined>,
    shadows: &BTreeMap<u8, Value>,
) -> Result<Option<Value>, String> {
    let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { return Ok(None) };
    let Some(sources) = uniform_alu_sources(ins) else { return Ok(None) };
    let mut replacements = BTreeMap::new();
    for op in sources {
        if wave_select::uniform_source(op, defined) {
            continue;
        }
        let Opnd::Vgpr(src) = op else { return Ok(None) };
        let Some(&value) = shadows.get(src) else { return Ok(None) };
        replacements.insert(*src, value);
    }
    // Pure ALU can be evaluated with the uniform source values even in lanes
    // outside EXEC. Restore all guest state before emitting its masked write.
    let mut saved = BTreeMap::new();
    for &src in replacements.keys().chain(std::iter::once(dst)) {
        saved.insert(src, l.body.read(Reg::V(src), block));
    }
    for (src, value) in replacements {
        l.body.write(Reg::V(src), block, value);
    }
    let exec = l.body.read(Reg::ExecLo, block);
    let one = l.dx.i32(1);
    l.body.write(Reg::ExecLo, block, one);
    let result = l.instruction(l.current, block);
    let value = l.body.read(Reg::V(*dst), block);
    l.body.write(Reg::ExecLo, block, exec);
    for (reg, value) in saved {
        l.body.write(Reg::V(reg), block, value);
    }
    result?;
    Ok(Some(value))
}
