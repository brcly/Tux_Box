//! Carry outputs are normalized lane masks, including VOP3B's secondary
//! SGPR destination. An encoded unused third source is not an operand.
use super::*;

impl QuadExec {
    pub(super) fn carry_alu(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        if !matches!(
            ins.mnemonic.as_str(),
            "v_add_co_u32"
                | "v_sub_co_u32"
                | "v_subrev_co_u32"
                | "v_add_co_ci_u32"
                | "v_sub_co_ci_u32"
                | "v_subrev_co_ci_u32"
        ) {
            return Ok(false);
        }
        if ins.aux.sdwa.is_some() || !matches!(ins.enc, Enc::Vop2 | Enc::Vop3) {
            return Err("direct: unsupported raster carry encoding".into());
        }
        let width = if self.narrow { 1 } else { 2 };
        let destination = if ins.enc == Enc::Vop3 {
            match (ins.raw[0] >> 8) & 127 {
                n @ 0..=105 if width == 1 || n.is_multiple_of(2) => {
                    Opnd::Sgpr(u8::try_from(n).expect("carry destination is at most 105"))
                }
                106 => Opnd::VccLo,
                125 if ins.raw[1] >> 27 == 0 => Opnd::Null,
                _ => return Err("direct: unsupported raster carry destination".into()),
            }
        } else {
            Opnd::VccLo
        };
        for source in &ins.src[..2] {
            l.check_raster_operand(source, defined)?;
        }
        let mut inputs = defined.clone();
        if ins.mnemonic.contains("_ci_") {
            let condition = if ins.enc == Enc::Vop3 { ins.src[2] } else { Opnd::VccLo };
            let mask = self
                .operand(l, block, &condition, width, defined)
                .ok_or("direct: raster carry-in needs a defined predicate mask")?;
            let reg = l.reg(&condition)?;
            l.body.write(reg, block, mask.bit);
            inputs.insert(reg, Defined::Word);
        }
        let result = l.raster_alu(block, ins, &inputs)?;
        defined.insert(result, Defined::Word);
        if destination == Opnd::Null {
            return Ok(true);
        }
        let bit = l.body.read(l.reg(&destination)?, block);
        let mask = Mask { lanes: Lanes::Selected, bit, uniform: None };
        if let Opnd::Sgpr(base) = destination {
            self.clobber(base, width);
            self.saved.insert(base, (width, mask));
            self.write_saved_mask(l, block, base, width, mask);
            for n in base..base + width {
                defined.remove(&Reg::S(n));
            }
        } else {
            self.vcc = Some(mask);
            defined.insert(Reg::VccLo, Defined::Word);
            if !self.narrow {
                defined.remove(&Reg::VccHi);
            }
        }
        Ok(true)
    }
}
