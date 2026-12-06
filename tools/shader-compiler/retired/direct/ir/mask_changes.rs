//! Identity of normalized lane-mask bits outside a selected EXEC domain.
//! Numeric SGPR words never enter this proof: its callers supply masks whose
//! SSA values represent this invocation's zero-or-one bit.
use super::{Body, Instruction, Value};
use std::collections::HashMap;
use tuxbox_dxil::module::{BinOp, Cast, Predicate};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Form {
    Atom(Value),
    Binary(u8, usize, usize),
    Select(usize, usize, usize),
}

struct Proof<'a> {
    body: &'a Body,
    domain: Value,
    no: Value,
    one: Value,
    memo: HashMap<Value, usize>,
    forms: HashMap<Form, usize>,
    budget: usize,
}

impl Proof<'_> {
    fn intern(&mut self, form: Form) -> usize {
        let next = self.forms.len() + 2;
        *self.forms.entry(form).or_insert(next)
    }

    fn binary(&mut self, op: u8, a: usize, b: usize) -> usize {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        match (op, a, b) {
            (0, 0, _) => 0,
            (2, _, _) if a == b => 0,
            (0, 1, _) | (1 | 2, 0, _) => b,
            (0 | 1, _, _) if a == b => a,
            (1, 1, _) => 1,
            _ => self.intern(Form::Binary(op, a, b)),
        }
    }

    fn term(&mut self, value: Value) -> usize {
        let value = self.body.resolve(value);
        if value == self.domain || value == self.body.zero || value == self.no {
            return 0;
        }
        if value == self.one {
            return 1;
        }
        if let Some(&known) = self.memo.get(&value) {
            return known;
        }
        let atom = self.intern(Form::Atom(value));
        self.memo.insert(value, atom);
        let Value::Result(id) = value else { return atom };
        if self.budget == 0 {
            return atom;
        }
        self.budget -= 1;
        let body = self.body;
        let result = match &body.insts[id as usize].0 {
            Instruction::Binary(op @ (BinOp::And | BinOp::Or | BinOp::Xor), a, b) => {
                let (a, b) = (self.term(*a), self.term(*b));
                self.binary(
                    if *op == BinOp::And {
                        0
                    } else if *op == BinOp::Or {
                        1
                    } else {
                        2
                    },
                    a,
                    b,
                )
            }
            Instruction::Select(c, a, b) => {
                let (c, a, b) = (self.term(*c), self.term(*a), self.term(*b));
                match c {
                    0 => b,
                    1 => a,
                    _ if a == b => a,
                    _ => self.intern(Form::Select(c, a, b)),
                }
            }
            Instruction::Cast(Cast::ZExt, input, _) => {
                let input = self.term(*input);
                if input <= 1 { input } else { atom }
            }
            Instruction::Compare(Predicate::Ne, a, b) if *b == self.body.zero || *b == self.no => {
                let input = self.term(*a);
                if input <= 1 { input } else { atom }
            }
            Instruction::Compare(Predicate::Ne, a, b) if *a == self.body.zero || *a == self.no => {
                let input = self.term(*b);
                if input <= 1 { input } else { atom }
            }
            // A loop phi can describe a previous iteration; retain it as an
            // opaque atom rather than substituting any of its incoming masks.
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
            | Instruction::CmpXchg(..) => atom,
        };
        self.memo.insert(value, result);
        result
    }
}

impl Body {
    pub(in super::super) fn mask_unchanged_when_clear(
        &self,
        domain: Value,
        before: Value,
        after: Value,
        no: Value,
        one: Value,
    ) -> bool {
        let mut proof = Proof {
            body: self,
            domain: self.resolve(domain),
            no,
            one,
            memo: HashMap::new(),
            forms: HashMap::new(),
            budget: 1024,
        };
        proof.term(before) == proof.term(after)
    }
}

#[cfg(test)]
#[path = "../../../src/tests/hlsl/ssa_mask_changes.rs"]
mod tests;
