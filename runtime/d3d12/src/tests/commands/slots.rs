use super::*;

#[test]
#[cfg_attr(miri, ignore = "compares function addresses, which Miri makes distinct per use")]
fn scarlett_does_not_call_legacy_methods_at_reassigned_slots() {
    // These entries take different arguments on the two list ABIs.
    for index in [67, 68, 83, 84, 96, 117, 118, 127] {
        assert_ne!(DEVICE11_LIST_SLOTS[index] as usize, LIST_SLOTS[index] as usize, "list slot {index}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "compares function addresses, which Miri makes distinct per use")]
fn scarlett_routes_commands_to_their_gen9_entries() {
    for (index, entry) in [
        (69, crate::slot!(flush_texture_cache)),
        (70, crate::slot!(graphics::depth_bounds)),
        (84, crate::slot!(nop)),
        (85, crate::slot!(copy_texture)),
        (86, crate::slot!(copy_resource)),
        (98, crate::slot!(compute::compute_shader_limits::<true>)),
        (109, crate::slot!(graphics::depth_bounds)),
    ] {
        assert_eq!(DEVICE11_LIST_SLOTS[index] as usize, entry as usize, "list slot {index}");
    }
}
