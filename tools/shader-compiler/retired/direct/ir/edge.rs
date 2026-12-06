//! Determine a branch outcome for one incoming edge of a sealed join.
use super::{Body, Instruction, Value};
use tuxbox_dxil::module::{BinOp, Cast, Predicate};

/// Bits guaranteed one and bits guaranteed zero. Loads, wave operations and
/// phis from other blocks supply no known bits.
#[derive(Default, Clone, Copy)]
struct Bits {
    ones: u32,
    zeros: u32,
}

impl Bits {
    fn constant(n: u32) -> Self {
        Self { ones: n, zeros: !n }
    }

    fn nonzero(self) -> Option<bool> {
        if self.ones != 0 { Some(true) } else { (self.zeros == u32::MAX).then_some(false) }
    }
}

impl Body {
    pub(in super::super) fn successor_on_edge(
        &self,
        block: usize,
        pred: usize,
        constant: impl Fn(Value) -> Option<u32>,
    ) -> Option<usize> {
        let owner = &self.blocks[block];
        if !owner.sealed || !owner.preds.contains(&pred) {
            return None;
        }
        let last = *owner.code.last()?;
        let Instruction::CondBranch(test, yes, no) = self.insts[last as usize].0 else { return None };
        let take = self.bits_on_edge(test, block, pred, &constant, &mut 128).nonzero()?;
        Some(if take { yes } else { no } as usize)
    }

    fn bits_on_edge(
        &self,
        value: Value,
        block: usize,
        pred: usize,
        constant: &impl Fn(Value) -> Option<u32>,
        budget: &mut usize,
    ) -> Bits {
        let value = self.resolve(value);
        if let Some(n) = constant(value) {
            return Bits::constant(n);
        }
        let Value::Result(id) = value else { return Bits::default() };
        if *budget == 0 {
            return Bits::default();
        }
        *budget -= 1;
        let (inst, ty) = &self.insts[id as usize];
        if *ty != Some(self.word) && *ty != Some(self.flag) {
            return Bits::default();
        }
        let mut get = |v| self.bits_on_edge(v, block, pred, constant, budget);
        let mut bits = match inst {
            Instruction::Phi(_, values) if self.blocks[block].phis.contains(&id) => {
                // A second phi in the operand could belong to a previous loop iteration.
                values
                    .iter()
                    .find(|v| v.1 as usize == pred)
                    .and_then(|v| constant(self.resolve(v.0)))
                    .map(Bits::constant)
                    .unwrap_or_default()
            }
            Instruction::Select(c, a, b) => match get(*c).nonzero() {
                Some(true) => get(*a),
                Some(false) => get(*b),
                None => {
                    let (a, b) = (get(*a), get(*b));
                    Bits { ones: a.ones & b.ones, zeros: a.zeros & b.zeros }
                }
            },
            Instruction::Cast(Cast::ZExt, v, _) => get(*v),
            Instruction::Compare(op @ (Predicate::Eq | Predicate::Ne), a, b) => {
                let (a, b) = (get(*a), get(*b));
                if (a.ones & b.zeros) | (a.zeros & b.ones) != 0 {
                    Bits::constant(u32::from(*op == Predicate::Ne))
                } else if (a.ones | a.zeros) & (b.ones | b.zeros) == u32::MAX {
                    Bits::constant(u32::from(*op == Predicate::Eq))
                } else {
                    Bits::default()
                }
            }
            Instruction::Binary(op @ (BinOp::And | BinOp::Or | BinOp::Xor), a, b) => {
                let (a, b) = (get(*a), get(*b));
                if *op == BinOp::And {
                    Bits { ones: a.ones & b.ones, zeros: a.zeros | b.zeros }
                } else if *op == BinOp::Or {
                    Bits { ones: a.ones | b.ones, zeros: a.zeros & b.zeros }
                } else {
                    Bits {
                        ones: (a.ones & b.zeros) | (a.zeros & b.ones),
                        zeros: (a.ones & b.ones) | (a.zeros & b.zeros),
                    }
                }
            }
            Instruction::Phi(..)
            | Instruction::Binary(..)
            | Instruction::FastBinary(..)
            | Instruction::Cast(..)
            | Instruction::Compare(..)
            | Instruction::FastCompare(..)
            | Instruction::ExtractValue(..)
            | Instruction::Call(..)
            | Instruction::Branch(_)
            | Instruction::CondBranch(..)
            | Instruction::Return(_)
            | Instruction::Unreachable
            | Instruction::Alloca(..)
            | Instruction::Load(..)
            | Instruction::Store(..)
            | Instruction::GetElementPtr(..)
            | Instruction::AtomicRmw(..)
            | Instruction::CmpXchg(..) => Bits::default(),
        };
        if *ty == Some(self.flag) {
            bits.zeros |= !1;
            bits.ones &= 1;
        }
        bits
    }
}
