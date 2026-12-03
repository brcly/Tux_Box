use super::{AliasOperand::*, alias_pair};

#[test]
fn a_named_buffer_texture_handoff_ends_the_current_placement_phase_in_either_direction() {
    let texture = || Texture { host: 47, pages: 17 };
    assert_eq!(alias_pair(Buffer(9), texture()), (9, 17, true));
    assert_eq!(alias_pair(texture(), Buffer(9)), (17, 9, true));

    // A null, ordinary heap or another texture retains the original operand.
    assert_eq!(alias_pair(Other(0), texture()), (0, 47, false));
    assert_eq!(alias_pair(texture(), Other(6)), (47, 6, false));
    assert_eq!(alias_pair(texture(), texture()), (47, 47, false));
    assert_eq!(alias_pair(Buffer(9), Buffer(10)), (9, 10, false));
}

#[test]
fn an_alias_barrier_has_no_transition_payload_for_indirect_ordering() {
    use super::*;
    let alias = RecordedBarrier {
        aliasing: AliasingBarrier {
            kind: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            before: ptr::null_mut(),
            after: ptr::null_mut(),
        },
    };
    let mut order = indirect_order::Order::default();
    // SAFETY: the aliasing payload set above matches its type.
    unsafe { alias.track_indirect(&mut order) };
    assert_eq!(order, indirect_order::Order::default());
}
