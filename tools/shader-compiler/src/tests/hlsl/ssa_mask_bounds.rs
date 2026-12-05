use super::*;
use tuxbox_dxil::module::{Constant, Module, Type, TypeId};

fn fixture() -> (Body, TypeId, TypeId, Value, Value) {
    let mut module = Module::new();
    let word = module.ty(Type::Int(32));
    let flag = module.ty(Type::Int(1));
    let zero = Value::Constant(module.constant(Constant::Int(word, 0)));
    let no = Value::Constant(module.constant(Constant::Int(flag, 0)));
    let one = Value::Constant(module.constant(Constant::Int(word, 1)));
    let mut body = Body::new(1, word, flag, zero);
    body.seal(0);
    (body, word, flag, no, one)
}

#[test]
fn scalar_uniformity_can_follow_nested_exec_tests_in_ssa() {
    let (mut body, word, flag, no, one) = fixture();
    let parent = Value::Argument(0);
    let low = body.push(0, Instruction::Binary(BinOp::And, parent, one), Some(word));
    let active = body.push(0, Instruction::Compare(Predicate::Ne, low, body.zero), Some(flag));
    let selected = body.push(0, Instruction::Binary(BinOp::And, active, Value::Argument(1)), Some(flag));
    let child = body.push(0, Instruction::Cast(Cast::ZExt, selected, word), Some(word));
    assert!(body.mask_contains(parent, child, no, one));
    assert!(!body.mask_contains(child, parent, no, one));
    let complement = body.push(0, Instruction::Binary(BinOp::Xor, child, one), Some(word));
    assert!(!body.mask_contains(parent, complement, no, one));
}

#[test]
fn all_phi_and_union_inputs_must_stay_within_the_parent() {
    let (mut body, word, _, no, one) = fixture();
    let parent = Value::Argument(0);
    let child = body.push(0, Instruction::Binary(BinOp::And, parent, Value::Argument(1)), Some(word));
    for op in [BinOp::Or, BinOp::Xor] {
        let bounded = body.push(0, Instruction::Binary(op, child, parent), Some(word));
        let wider = body.push(0, Instruction::Binary(op, child, Value::Argument(2)), Some(word));
        assert!(body.mask_contains(parent, bounded, no, one));
        assert!(!body.mask_contains(parent, wider, no, one));
    }
    let (left, right, join) = (body.add_block(), body.add_block(), body.add_block());
    body.add_edge(0, left);
    body.add_edge(0, right);
    body.add_edge(left, join);
    body.add_edge(right, join);
    for block in [left, right, join] {
        body.seal(block);
    }
    for incoming in [parent, Value::Argument(2)] {
        let phi = body.merge_value(join, word, [(left, child), (right, incoming)]);
        assert_eq!(body.mask_contains(parent, phi, no, one), incoming == parent);
    }
    let incomplete = body.push(join, Instruction::Phi(word, Vec::new()), Some(word));
    assert!(!body.mask_contains(parent, incomplete, no, one));
}

#[test]
fn a_select_is_bounded_when_its_false_arm_is_empty() {
    let (mut body, word, flag, no, one) = fixture();
    let parent = Value::Argument(0);
    let active = body.push(0, Instruction::Compare(Predicate::Ne, parent, body.zero), Some(flag));
    let bounded = body.push(0, Instruction::Select(active, Value::Argument(1), body.zero), Some(word));
    assert!(body.mask_contains(parent, bounded, no, one));
    let wider = body.push(0, Instruction::Select(active, body.zero, Value::Argument(1)), Some(word));
    assert!(!body.mask_contains(parent, wider, no, one));
}

#[test]
fn a_previous_iteration_mask_is_not_the_current_iteration_parent() {
    let (mut body, word, _, no, one) = fixture();
    let header = body.add_block();
    let latch = body.add_block();
    body.add_edge(0, header);
    body.add_edge(header, latch);
    body.add_edge(latch, header);
    let parent = body.merge_value(header, word, [(0, Value::Argument(0)), (latch, Value::Argument(1))]);
    let child = body.merge_value(header, word, [(0, body.zero), (latch, parent)]);
    body.seal(header);
    body.seal(latch);
    assert!(!body.mask_contains(parent, child, no, one));
}

#[test]
fn a_saved_register_version_can_name_an_eliminated_loop_phi() {
    let (mut body, _, _, _, _) = fixture();
    let reg = super::super::Reg::V(7);
    let original = Value::Argument(0);
    body.write(reg, 0, original);
    let header = body.add_block();
    let latch = body.add_block();
    body.add_edge(0, header);
    body.add_edge(header, latch);
    body.seal(latch);
    let saved = body.read(reg, header);
    body.add_edge(latch, header);
    body.seal(header);
    let current = body.read(reg, latch);
    assert!(body.same_value(saved, current));
    assert!(body.same_value(saved, original));
    body.write(reg, latch, Value::Argument(1));
    let updated = body.read(reg, latch);
    assert!(!body.same_value(saved, updated));
}

#[test]
fn loop_masks_can_be_bounded_by_an_invariant_entry_mask() {
    let (mut body, word, _, no, one) = fixture();
    let parent = Value::Argument(0);
    let first = body.push(0, Instruction::Binary(BinOp::And, parent, Value::Argument(1)), Some(word));
    let header = body.add_block();
    let latch = body.add_block();
    body.add_edge(0, header);
    body.add_edge(header, latch);
    body.add_edge(latch, header);
    let next = body.push(latch, Instruction::Binary(BinOp::And, parent, Value::Argument(2)), Some(word));
    let child = body.merge_value(header, word, [(0, first), (latch, next)]);
    body.seal(header);
    body.seal(latch);
    assert!(body.mask_contains(parent, child, no, one));
    assert!(!body.mask_contains(Value::Argument(1), child, no, one));
}

#[test]
fn mask_phi_inputs_must_match_the_same_predecessor() {
    let (mut body, word, _, no, one) = fixture();
    let (header, latch) = (body.add_block(), body.add_block());
    body.add_edge(0, header);
    body.add_edge(header, latch);
    body.add_edge(latch, header);
    let a = Value::Argument(0);
    let b = Value::Argument(1);
    let child_a = body.push(0, Instruction::Binary(BinOp::And, a, Value::Argument(2)), Some(word));
    let child_b = body.push(latch, Instruction::Binary(BinOp::And, b, Value::Argument(3)), Some(word));
    let parent = body.merge_value(header, word, [(0, a), (latch, b)]);
    let child = body.merge_value(header, word, [(latch, child_b), (0, child_a)]);
    let wrong_edge = body.merge_value(header, word, [(0, child_b), (latch, child_a)]);
    body.seal(header);
    body.seal(latch);
    assert!(body.mask_contains(parent, child, no, one));
    assert!(!body.mask_contains(parent, wrong_edge, no, one));
}

#[test]
fn an_unconditionally_active_parent_contains_every_child() {
    let (body, _, _, no, one) = fixture();
    assert!(body.mask_contains(one, Value::Argument(0), no, one));
    assert!(!body.mask_contains(body.zero, Value::Argument(0), no, one));
}

#[test]
fn coverage_stays_bounded_when_a_forward_arm_skips_a_discard() {
    let (mut body, word, _, no, one) = fixture();
    let covered = Value::Argument(0);
    let live = body.push(0, Instruction::Binary(BinOp::And, covered, Value::Argument(1)), Some(word));
    let (left, right, join) = (body.add_block(), body.add_block(), body.add_block());
    body.add_edge(0, left);
    body.add_edge(0, right);
    body.add_edge(left, join);
    body.add_edge(right, join);
    for block in [left, right, join] {
        body.seal(block);
    }
    let exec = body.merge_value(join, word, [(left, live), (right, one)]);
    let coverage = body.merge_value(join, word, [(left, live), (right, covered)]);
    assert!(body.mask_contains(exec, coverage, no, one));
    assert!(!body.mask_contains(coverage, exec, no, one));
}

#[test]
fn expanded_quad_masks_preserve_subset_relations() {
    let (mut body, word, _, no, one) = fixture();
    let a = Value::Argument(0);
    let small = body.push(0, Instruction::Binary(BinOp::And, a, Value::Argument(1)), Some(word));
    let (wide, narrow) = (Value::Argument(2), Value::Argument(3));
    body.quad_masks.insert(wide, a);
    body.quad_masks.insert(narrow, small);
    assert!(body.mask_contains(wide, narrow, no, one));
    assert!(body.mask_contains(wide, small, no, one));
    assert!(!body.mask_contains(narrow, wide, no, one));
    assert!(!body.mask_contains(a, narrow, no, one));
}

#[test]
fn a_union_contains_either_input_but_an_intersection_requires_both() {
    let (mut body, word, _, no, one) = fixture();
    let (a, b) = (Value::Argument(0), Value::Argument(1));
    let union = body.push(0, Instruction::Binary(BinOp::Or, a, b), Some(word));
    let both = body.push(0, Instruction::Binary(BinOp::And, a, b), Some(word));
    assert!(body.mask_contains(union, a, no, one));
    assert!(body.mask_contains(union, b, no, one));
    assert!(body.mask_contains(union, both, no, one));
    assert!(!body.mask_contains(both, a, no, one));
}

#[test]
fn nonzero_integer_tests_can_select_disjoint_bits_of_the_same_input() {
    let (mut body, word, flag, no, one) = fixture();
    let value = Value::Argument(0);
    let low = body.push(0, Instruction::Binary(BinOp::And, value, one), Some(word));
    let odd = body.push(0, Instruction::Compare(Predicate::Ne, low, body.zero), Some(flag));
    let nonzero = body.push(0, Instruction::Compare(Predicate::Ne, value, body.zero), Some(flag));
    // For value = 2 the input is nonzero and its low bit is clear.
    assert!(!body.mask_contains(odd, nonzero, no, one));
    let selected = body.push(0, Instruction::Binary(BinOp::And, odd, nonzero), Some(flag));
    assert!(body.mask_contains(selected, odd, no, one));
}
