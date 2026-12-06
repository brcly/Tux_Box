//! Prove mask containment from SSA: clearing the parent also clears the child.
//! This follows definitions rather than shader instruction patterns, including
//! the i1/i32 conversions around EXEC tests and joins of forward paths.
use super::{Body, Instruction, Value};
use std::collections::{HashMap, HashSet};
use tuxbox_dxil::module::{BinOp, Cast, Predicate};

impl Body {
    pub(in super::super) fn mask_contains(
        &self,
        parent: Value,
        child: Value,
        false_flag: Value,
        true_word: Value,
    ) -> bool {
        self.mask_zero(parent, child, false_flag, true_word, &mut HashMap::new(), &mut 1024)
    }

    // Both operands of an integer AND can be nonzero in different bits. The
    // logical intersection rule applies when a true operand has bit zero set.
    fn single_bit(&self, value: Value, one: Value) -> bool {
        let value = self.resolve(value);
        let Value::Result(id) = value else { return value == one || value == self.zero };
        let (op, ty) = &self.insts[id as usize];
        *ty == Some(self.flag)
            || matches!(op, Instruction::Cast(Cast::ZExt, Value::Result(src), _) if self.insts[*src as usize].1 == Some(self.flag))
            || matches!(op, Instruction::Binary(BinOp::And, a, b) if *a == one || *b == one)
    }

    fn mask_zero(
        &self,
        parent: Value,
        child: Value,
        false_flag: Value,
        true_word: Value,
        memo: &mut HashMap<(Value, Value), bool>,
        budget: &mut usize,
    ) -> bool {
        let (parent, child) = (self.resolve(parent), self.resolve(child));
        if parent == true_word || child == parent || child == self.zero || child == false_flag {
            return true;
        }
        if let Some(&known) = memo.get(&(parent, child)) {
            return known;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        // Cycles and incomplete loop phis establish no new proof.
        memo.insert((parent, child), false);
        // Expanding a subset to its neighboring quad remains a subset of
        // the earlier expanded mask. Callers record only converged quad reads.
        let expanded = self.quad_masks.get(&parent).is_some_and(|&source| {
            let child_source = self.quad_masks.get(&child).copied().unwrap_or(child);
            self.mask_zero(source, child_source, false_flag, true_word, memo, budget)
        });
        let larger = if let Value::Result(p) = parent {
            let mut contains = |value| self.mask_zero(value, child, false_flag, true_word, memo, budget);
            match &self.insts[p as usize].0 {
                Instruction::Binary(BinOp::Or, a, b) => contains(*a) || contains(*b),
                Instruction::Binary(BinOp::And, a, b)
                    if self.insts[p as usize].1 == Some(self.flag)
                        || self.single_bit(*a, true_word) && self.single_bit(*b, true_word) =>
                {
                    contains(*a) && contains(*b)
                }
                Instruction::Cast(Cast::ZExt | Cast::SExt, value, _) => contains(*value),
                Instruction::Compare(Predicate::Ne, a, b) if *b == self.zero || *b == false_flag => contains(*a),
                Instruction::Compare(Predicate::Ne, a, b) if *a == self.zero || *a == false_flag => contains(*b),
                Instruction::Binary(..)
                | Instruction::FastBinary(..)
                | Instruction::Cast(..)
                | Instruction::Compare(..)
                | Instruction::FastCompare(..)
                | Instruction::Select(..)
                | Instruction::ExtractValue(..)
                | Instruction::Call(..)
                | Instruction::Phi(..)
                | Instruction::Branch(_)
                | Instruction::CondBranch(..)
                | Instruction::Return(_)
                | Instruction::Unreachable
                | Instruction::Alloca(..)
                | Instruction::Load(..)
                | Instruction::Store(..)
                | Instruction::GetElementPtr(..)
                | Instruction::AtomicRmw(..)
                | Instruction::CmpXchg(..) => false,
            }
        } else {
            false
        };
        if expanded || larger {
            memo.insert((parent, child), true);
            return true;
        }
        let Value::Result(id) = child else { return false };
        let mut zero = |v| self.mask_zero(parent, v, false_flag, true_word, memo, budget);
        let holds = match &self.insts[id as usize].0 {
            Instruction::Binary(BinOp::And, a, b) => zero(*a) || zero(*b),
            Instruction::Binary(BinOp::Or | BinOp::Xor, a, b) => zero(*a) && zero(*b),
            Instruction::Cast(Cast::ZExt | Cast::SExt | Cast::Trunc, v, _) => zero(*v),
            Instruction::Compare(Predicate::Ne, a, b) if *b == self.zero || *b == false_flag => zero(*a),
            Instruction::Compare(Predicate::Ne, a, b) if *a == self.zero || *a == false_flag => zero(*b),
            Instruction::Select(c, a, b) => zero(*b) && (zero(*a) || zero(*c)),
            Instruction::Phi(_, incoming) => {
                let invariant = match parent {
                    Value::Result(p) => self.forward_phi(p),
                    Value::Global(_) | Value::Function(_) | Value::Constant(_) | Value::Argument(_) => true,
                };
                let paired = if let Value::Result(p) = parent
                    && let Instruction::Phi(_, parents) = &self.insts[p as usize].0
                    && let Some(owner) = self.blocks.iter().find(|b| b.phis.contains(&id))
                    && owner.phis.contains(&p)
                    && owner.sealed
                    && !incoming.is_empty()
                    && parents.len() == incoming.len()
                {
                    // Match both phis on the same edge. Unfolding just the
                    // child could compare yesterday's mask with today's EXEC.
                    incoming.iter().all(|&(child, pred)| {
                        parents.iter().find(|&&(_, at)| at == pred).is_some_and(|&(parent, _)| {
                            self.mask_zero(parent, child, false_flag, true_word, memo, budget)
                        })
                    })
                } else {
                    false
                };
                paired
                    || ((invariant && self.blocks.iter().any(|b| b.phis.contains(&id) && b.sealed))
                        || self.forward_phi(id))
                        && !incoming.is_empty()
                        && incoming.iter().all(|&(v, _)| self.mask_zero(parent, v, false_flag, true_word, memo, budget))
            }
            Instruction::Binary(..)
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
            | Instruction::CmpXchg(..) => false,
        };
        memo.insert((parent, child), holds);
        holds
    }

    fn forward_phi(&self, id: u32) -> bool {
        let Some(owner) = self.blocks.iter().position(|b| b.phis.contains(&id) || b.code.contains(&id)) else {
            return false;
        };
        if !self.blocks[owner].sealed {
            return false;
        }
        let mut pending = self.blocks[owner].preds.clone();
        let mut seen = HashSet::new();
        while let Some(at) = pending.pop() {
            // A loop-carried incoming value describes a previous iteration.
            // An unsealed ancestor could still acquire such a back edge.
            if at == owner || !self.blocks[at].sealed {
                return false;
            }
            if seen.insert(at) {
                pending.extend_from_slice(&self.blocks[at].preds);
            }
        }
        true
    }
}

#[cfg(test)]
#[path = "../../../src/tests/hlsl/ssa_mask_bounds.rs"]
mod tests;
