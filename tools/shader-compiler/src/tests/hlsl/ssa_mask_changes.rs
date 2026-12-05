use super::*;
use tuxbox_dxil::module::{Constant, Module, Type};

#[test]
fn retiring_or_adding_selected_bits_preserves_all_other_lanes() {
    let mut module = Module::new();
    let word = module.ty(Type::Int(32));
    let flag = module.ty(Type::Int(1));
    let zero = Value::Constant(module.constant(Constant::Int(word, 0)));
    let no = Value::Constant(module.constant(Constant::Int(flag, 0)));
    let one = Value::Constant(module.constant(Constant::Int(word, 1)));
    let mut body = Body::new(1, word, flag, zero);
    body.seal(0);
    let (old, entry, condition) = (Value::Argument(0), Value::Argument(1), Value::Argument(2));
    let selected = body.push(0, Instruction::Binary(BinOp::And, entry, condition), Some(word));
    let opposite = body.push(0, Instruction::Binary(BinOp::Xor, selected, one), Some(word));
    for op in [BinOp::And, BinOp::Or, BinOp::Xor] {
        let changed =
            body.push(0, Instruction::Binary(op, old, if op == BinOp::And { opposite } else { selected }), Some(word));
        assert!(body.mask_unchanged_when_clear(entry, old, changed, no, one));
    }
    assert!(!body.mask_unchanged_when_clear(entry, old, selected, no, one));
    let inverted = body.push(0, Instruction::Binary(BinOp::Xor, old, one), Some(word));
    assert!(!body.mask_unchanged_when_clear(entry, old, inverted, no, one));
    let active = body.push(0, Instruction::Compare(Predicate::Ne, entry, zero), Some(flag));
    let cast = body.push(0, Instruction::Cast(Cast::ZExt, active, word), Some(word));
    let changed = body.push(0, Instruction::Binary(BinOp::Or, old, cast), Some(word));
    assert!(body.mask_unchanged_when_clear(entry, old, changed, no, one));
}
