use super::*;
use crate::hlsl::direct::dx::Dx;

#[test]
fn loop_carried_sampler_slot_needs_one_constant_on_all_paths() {
    let mut dx = Dx::new();
    let zero = dx.i32(0);
    let slot = dx.i32(64);
    let ty = dx.t.i32;
    let mut body = Body::new(4, ty, dx.t.i1, zero);
    let header = body.new_phi(1);
    let latch = body.new_phi(2);
    let incomplete = Value::Result(body.new_phi(3));
    let source = Value::Result(header);
    body.insts[header as usize].0 = Instruction::Phi(ty, vec![(slot, 0), (Value::Result(latch), 2)]);
    body.insts[latch as usize].0 = Instruction::Phi(ty, vec![(source, 1), (slot, 3)]);
    assert!(body.phi_matches(source, slot));
    for other in [zero, Value::Argument(0), incomplete] {
        body.insts[latch as usize].0 = Instruction::Phi(ty, vec![(source, 1), (other, 3)]);
        assert!(!body.phi_matches(source, slot));
    }
    // A separately uninitialized cycle feeding the join has no proven slot.
    body.insts[latch as usize].0 = Instruction::Phi(ty, vec![(Value::Result(latch), 2)]);
    assert!(!body.phi_matches(source, slot));
}
