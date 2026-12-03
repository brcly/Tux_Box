//! Whether an integer compare gives one answer for the four pixels of a quad.
//!
//! Under whole-quad mode the console compiler counts something over a quad with
//! quad moves and integer adds, then compares, and branches on the result. One
//! pixel's operands differ from its neighbours', so no operand is uniform, yet
//! the compare is: each pixel sees the same four values in another order.
//!
//! Each register is tracked as a linear form over one per-pixel value at the
//! four positions of the quad: this pixel, the one across X, the one across Y
//! and the diagonal one. Integer add and subtract wrap, so they are linear; a
//! quad move permutes the positions. Two forms compare equal in every pixel, or
//! differ in every pixel, when their difference weighs the four positions
//! alike: that sum is the same number whichever pixel computes it.
//!
//! Nothing is assumed about the per-pixel value itself. Float arithmetic is not
//! linear and ends a form; so does any instruction not listed here.
use super::{Emitter, Enc, Insn, Opnd, pixel_quad};
use std::collections::BTreeMap;

/// `k` plus the weighted sum of one per-pixel value at the quad's positions:
/// [this pixel, across X, across Y, diagonal].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Form {
    /// The instruction that produced the per-pixel value. Meaningless while
    /// every weight is zero.
    base: usize,
    weights: [u32; 4],
    k: u32,
}

impl Form {
    fn constant(k: u32) -> Self {
        Self { base: usize::MAX, weights: [0; 4], k }
    }

    /// A value about which nothing is known but that each pixel holds one.
    fn value(base: usize) -> Self {
        Self { base, weights: [1, 0, 0, 0], k: 0 }
    }

    fn is_constant(&self) -> bool {
        self.weights == [0; 4]
    }

    /// The form the pixel across the given axis holds, seen from this pixel.
    fn across(self, x_axis: bool) -> Self {
        let [own, x, y, d] = self.weights;
        Self { weights: if x_axis { [x, own, d, y] } else { [y, d, own, x] }, ..self }
    }

    /// `self - other`, or `self + other`, when both speak of the same value.
    fn combine(self, other: Self, subtract: bool) -> Option<Self> {
        if !self.is_constant() && !other.is_constant() && self.base != other.base {
            return None;
        }
        let apply = |a: u32, b: u32| if subtract { a.wrapping_sub(b) } else { a.wrapping_add(b) };
        let mut weights = [0; 4];
        for (weight, (a, b)) in weights.iter_mut().zip(self.weights.into_iter().zip(other.weights)) {
            *weight = apply(a, b);
        }
        let base = if self.is_constant() { other.base } else { self.base };
        Some(Self { base, weights, k: apply(self.k, other.k) })
    }

    /// Whether every pixel of the quad computes the same number.
    fn same_in_every_pixel(&self) -> bool {
        self.weights.iter().all(|&weight| weight == self.weights[0])
    }
}

/// Whether the compare at `compare` writes the same VCC bit in all four pixels
/// of every quad.
///
/// It must be `v_cmp_eq_u32` or `v_cmp_ne_u32` into VCC, reached in a straight
/// line from the `s_wqm_b64 exec, exec` that turned whole quads on, with
/// nothing between them writing EXEC and no branch landing between them.
pub(super) fn symmetric_compare(code: &[Insn], compare: usize) -> bool {
    let Some(cmp) = code.get(compare) else { return false };
    if cmp.enc != Enc::Vopc
        || !matches!(cmp.mnemonic.as_str(), "v_cmp_eq_u32" | "v_cmp_ne_u32")
        || cmp.dst != [Opnd::VccLo]
        || cmp.raw.len() != 1
        || cmp.aux.sdwa.is_some()
    {
        return false;
    }
    let Some(entry) = whole_quad_entry(code, compare) else { return false };
    let mut forms: BTreeMap<u8, Form> = BTreeMap::new();
    for (at, ins) in code.iter().enumerate().take(compare).skip(entry + 1) {
        let Some(&Opnd::Vgpr(dst)) = ins.dst.first() else { continue };
        // Any other destination register of a wider write is no longer known.
        for other in ins.dst.iter().skip(1) {
            if let Opnd::Vgpr(reg) = other {
                forms.remove(reg);
            }
        }
        let form = transfer(&forms, ins).unwrap_or_else(|| Form::value(at));
        forms.insert(dst, form);
        if writes_pair(ins) {
            forms.remove(&dst.wrapping_add(1));
        }
    }
    let operand = |op: &Opnd| read(&forms, op);
    let [a, b] = cmp.src.as_slice() else { return false };
    operand(a).zip(operand(b)).and_then(|(a, b)| a.combine(b, true)).is_some_and(|d| d.same_in_every_pixel())
}

/// The whole-quad entry the compare runs under: the nearest `s_wqm_b64 exec,
/// exec` before it, with a straight line and an untouched EXEC in between.
fn whole_quad_entry(code: &[Insn], compare: usize) -> Option<usize> {
    let targets: Vec<i64> = code
        .iter()
        .filter(|ins| ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some())
        .map(|ins| ins.pc() + 4 + 4 * ins.aux.imm)
        .collect();
    for at in (0..compare).rev() {
        let ins = &code[at];
        // An instruction a branch lands on, other than the entry itself, may be
        // reached without the entry having run.
        if ins.mnemonic == "s_wqm_b64" && ins.dst == [Opnd::ExecLo] && ins.src == [Opnd::ExecLo] {
            return Some(at);
        }
        if targets.contains(&ins.pc())
            || (ins.enc == Enc::Sopp && Emitter::branch_cond(ins.op).is_some())
            || ins.dst.iter().any(|op| matches!(op, Opnd::ExecLo | Opnd::ExecHi))
            || ins.mnemonic.starts_with("v_cmpx")
            || ins.mnemonic.contains("saveexec")
            || ins.mnemonic.contains("wrexec")
        {
            return None;
        }
    }
    None
}

/// The form an instruction writes, or `None` when its result is only known to
/// be some per-pixel value.
fn transfer(forms: &BTreeMap<u8, Form>, ins: &Insn) -> Option<Form> {
    if ins.aux.sdwa.is_some() {
        return None;
    }
    if pixel_quad::straight_axis_move(ins) {
        return read(forms, &ins.src[0]).map(|form| form.across(ins.aux.imm == 0xb1));
    }
    match (ins.enc, ins.mnemonic.as_str(), ins.src.as_slice(), ins.raw.len()) {
        (Enc::Vop1, "v_mov_b32", [src], 1) => read(forms, src),
        (Enc::Vop2, "v_add_nc_u32", [a, b], 1) => read(forms, a)?.combine(read(forms, b)?, false),
        (Enc::Vop2, "v_sub_nc_u32", [a, b], 1) => read(forms, a)?.combine(read(forms, b)?, true),
        _ => None,
    }
}

/// The form of an operand: an inline constant, or a register written since the
/// whole-quad entry.
fn read(forms: &BTreeMap<u8, Form>, op: &Opnd) -> Option<Form> {
    match op {
        Opnd::ConstInt(k) => Some(Form::constant(crate::rdna2::low_word(*k))),
        Opnd::Vgpr(reg) => forms.get(reg).copied(),
        Opnd::Sgpr(_)
        | Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecLo
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::ConstF32(_)
        | Opnd::Literal(_)
        | Opnd::Raw(_)
        | Opnd::Temp(_) => None,
    }
}

/// Whether the instruction writes the register after its destination too.
fn writes_pair(ins: &Insn) -> bool {
    ins.mnemonic.ends_with("_b64") || ins.mnemonic.ends_with("_f64") || ins.mnemonic.ends_with("_u64")
}

#[cfg(test)]
#[path = "../tests/hlsl/quad_forms.rs"]
mod tests;
