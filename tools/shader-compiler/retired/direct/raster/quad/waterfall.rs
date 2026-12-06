//! A uniform descriptor waterfall selects its entire entry mask on its first
//! trip. Prove that fact before bypassing the otherwise lane-dependent loop.
use super::*;

pub(super) struct Shape {
    pub read: usize,
    pub vector: u8,
    pub driver: u8,
    pub body: Vec<usize>,
}

fn group_key(first: &Insn, cmp: &Insn) -> Option<u8> {
    let ([Opnd::Sgpr(scalar)], [Opnd::Vgpr(vector)]) = (first.dst.as_slice(), first.src.as_slice()) else {
        return None;
    };
    if first.mnemonic != "v_readfirstlane_b32"
        || first.aux.sdwa.is_some()
        || !matches!(cmp.mnemonic.as_str(), "v_cmpx_eq_u32" | "v_cmpx_eq_i32")
        || cmp.aux.sdwa.is_some()
        || !(cmp.src[..2] == [Opnd::Sgpr(*scalar), Opnd::Vgpr(*vector)]
            || cmp.src[..2] == [Opnd::Vgpr(*vector), Opnd::Sgpr(*scalar)])
    {
        return None;
    }
    Some(*vector)
}

/// Match one inner descriptor loop that restores the outer selection before
/// its WREXEC. The inner header is checked again against its actual incoming
/// masks when lowering reaches it. Return only the descriptor work from both
/// levels for the outer loop's access and coordinate-stability checks.
fn nested_work(code: &[Insn], middle: &[usize], narrow: bool) -> Option<Vec<usize>> {
    let (restore, body) = middle.split_last()?;
    let (latch, body) = body.split_last()?;
    let (retire, body) = body.split_last()?;
    let read = body.iter().position(|&at| code[at].mnemonic == "v_readfirstlane_b32")?;
    let (prefix, inner) = body.split_at(read.checked_sub(2)?);
    let [save, driver, first, compare, payload @ ..] = inner else { return None };
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let wrexec = if narrow { "s_andn2_wrexec_b32" } else { "s_andn2_wrexec_b64" };
    let saved = |at: usize| match (&*code[at].dst, &*code[at].src) {
        ([Opnd::Sgpr(base)], [Opnd::ExecLo]) if code[at].mnemonic == mov && (narrow || base % 2 == 0) => Some(*base),
        _ => None,
    };
    let backup = saved(*save)?;
    let remaining = saved(*driver)?;
    let target = branch::target(code, &code[*latch]).ok()?;
    if backup == remaining
        || code[*latch].mnemonic != "s_cbranch_execnz"
        || target <= *driver
        || target > *first
        || code[*retire].mnemonic != wrexec
        || code[*retire].dst != [Opnd::Sgpr(remaining)]
        || code[*retire].src != [Opnd::Sgpr(remaining)]
        || code[*restore].mnemonic != mov
        || code[*restore].dst != [Opnd::ExecLo]
        || code[*restore].src != [Opnd::Sgpr(backup)]
        || group_key(&code[*first], &code[*compare]).is_none()
        || code[*first..*retire].iter().any(|ins| {
            (0..if narrow { 1 } else { 2 }).any(|k| {
                crate::rdna2::clobbers_scalar(ins, backup + k) || crate::rdna2::clobbers_scalar(ins, remaining + k)
            })
        })
        || !prefix.iter().all(|&at| matches!(code[at].enc, Enc::Smem | Enc::Sop1 | Enc::Sop2 | Enc::Sopk))
        || !payload.iter().any(|&at| code[at].mnemonic == "image_sample")
    {
        return None;
    }
    Some(prefix.iter().chain(payload).copied().collect())
}

impl QuadExec {
    pub(super) fn waterfall_shape(&self, l: &Lowering, latch: usize, allow_nested: bool) -> Option<Shape> {
        let code = &l.em.insns;
        if !matches!(code[latch].mnemonic.as_str(), "s_cbranch_execnz" | "s_cbranch_scc1") {
            return None;
        }
        // A scalar move to null has no side effects and can be the branch target.
        let work: Vec<_> = (l.current..latch)
            .filter(|&at| {
                let ins = &code[at];
                !(matches!(ins.mnemonic.as_str(), "s_nop" | "v_nop" | "s_waitcnt")
                    || ins.mnemonic == "s_mov_b32" && ins.dst == [Opnd::Null] && ins.src == [Opnd::ConstInt(0)])
            })
            .collect();
        let [read, compare, rest @ ..] = work.as_slice() else { return None };
        let vector = group_key(&code[*read], &code[*compare])?;
        let (&last, middle) = rest.split_last()?;
        let tail = &code[last];
        let width = if self.narrow { 1 } else { 2 };
        let op = if self.narrow { "s_andn2_wrexec_b32" } else { "s_andn2_wrexec_b64" };
        let ([Opnd::Sgpr(dst)], [Opnd::Sgpr(driver)]) = (tail.dst.as_slice(), tail.src.as_slice()) else {
            return None;
        };
        if tail.mnemonic != op
            || *dst > 105
            || *driver > 105
            || !self.narrow && (!dst.is_multiple_of(2) || !driver.is_multiple_of(2))
            || !self
                .saved
                .get(driver)
                .is_some_and(|(words, mask)| *words == width && l.body.same_value(mask.bit, self.exec.bit))
            || work[..work.len() - 1]
                .iter()
                .any(|&at| (0..width).any(|k| crate::rdna2::clobbers_scalar(&code[at], driver + k)))
        {
            return None;
        }
        let nested = allow_nested && middle.iter().any(|&at| code[at].mnemonic == "s_cbranch_execnz");
        let body = if nested { nested_work(code, middle, self.narrow)? } else { middle.to_vec() };
        if body.iter().any(|&at| {
            let ins = &code[at];
            ins.dst.contains(&Opnd::ExecLo)
                || ins.mnemonic.starts_with("v_cmpx_")
                || ins.mnemonic.contains("saveexec")
                || ins.mnemonic.contains("wrexec")
                || ins.enc == Enc::Sopp
                || ins.enc == Enc::Exp
        }) {
            return None;
        }
        Some(Shape { read: *read, vector, driver: *driver, body })
    }

    pub(super) fn one_trip_waterfall(&self, l: &mut Lowering, block: usize, latch: usize) -> bool {
        self.waterfall_shape(l, latch, false).is_some_and(|shape| self.scalar_value(l, block, shape.vector).is_some())
    }

    pub(super) fn identical_integer_selection(
        &self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        if !matches!(ins.mnemonic.as_str(), "v_cmpx_eq_u32" | "v_cmpx_eq_i32") || ins.aux.sdwa.is_some() {
            return Ok(false);
        }
        l.raster_compare_operands(ins, defined)?;
        let mut values = Vec::new();
        for op in &ins.src[..2] {
            let value = if let Opnd::Vgpr(n) = op {
                self.scalar_value(l, block, *n)
            } else if self.uniform_source(l, block, op) {
                Some(l.read(block, op)?)
            } else {
                None
            };
            let Some(value) = value else { return Ok(false) };
            values.push(value);
        }
        Ok(l.body.same_value(values[0], values[1]))
    }

    pub(super) fn write_exec_difference(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        let op = if self.narrow { "s_andn2_wrexec_b32" } else { "s_andn2_wrexec_b64" };
        if ins.mnemonic != op {
            return Ok(false);
        }
        let ([Opnd::Sgpr(dst)], [source]) = (ins.dst.as_slice(), ins.src.as_slice()) else {
            return Err("direct: unsupported WREXEC operands".into());
        };
        let width = if self.narrow { 1 } else { 2 };
        if *dst > 105 || !self.narrow && !dst.is_multiple_of(2) {
            return Err("direct: unsupported WREXEC destination".into());
        }
        let source = self.operand(l, block, source, width, defined).ok_or("direct: WREXEC needs a saved mask")?;
        let remaining = self.difference(l, block, source, self.exec);
        self.remember_full_exec(defined);
        self.remember_definitions(defined);
        self.clobber(*dst, width);
        self.saved.insert(*dst, (width, remaining));
        self.write_saved_mask(l, block, *dst, width, remaining);
        self.exec = remaining;
        l.body.write(Reg::ExecLo, block, remaining.bit);
        for n in *dst..*dst + width {
            defined.remove(&Reg::S(n));
        }
        self.mask_condition(l, block, ins, remaining, defined);
        Ok(true)
    }
}
