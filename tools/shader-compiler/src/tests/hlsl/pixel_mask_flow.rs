use super::*;

fn proof(words: &[u32], narrow: bool) -> bool {
    let bytes: Vec<_> = words.iter().copied().chain([0xbf800000]).flat_map(u32::to_le_bytes).collect();
    let code = crate::rdna2::disassemble(&bytes);
    bounded(&code, 0, code.len() - 1, narrow)
}

#[test]
fn local_mask_saves_bound_a_restore_after_a_second_selection() {
    for (narrow, save, and, restore) in
        [(false, 0xbe96047e, 0x87fe6a7e, 0xbefe0416), (true, 0xbe96037e, 0x877e6a7e, 0xbefe0316)]
    {
        assert!(proof(&[save, 0x7d840e80, and, 0x7e100297, restore], narrow));
    }
}

#[test]
fn a_borrowed_mask_cannot_reactivate_a_skipped_quad() {
    assert!(!proof(&[0xbefe0414], false)); // exec = outside s[20:21]
    assert!(!proof(&[0xbefe0314], true));
    assert!(!proof(&[0xbe96047e, 0xbe9703c1, 0xbefe0416], false)); // clobbered high word
    assert!(!proof(&[0xbe96047e, 0x8f168116, 0xbefe0416], false)); // shifting moves lane bits
}

#[test]
fn both_forward_paths_must_bound_the_restored_mask() {
    // The conditional skips either a valid copy or an upper-word clobber.
    assert!(proof(&[0xbe96047e, 0xbf840001, 0xbe96047e, 0xbefe0416], false));
    assert!(!proof(&[0xbe96047e, 0xbf840001, 0xbe9703c1, 0xbefe0416], false));
    // An unconditional edge makes the invalid EXEC write unreachable.
    assert!(proof(&[0xbf820001, 0xbefe0414, 0xbe96047e], false));
    assert!(!proof(&[0xbf82ffff], false)); // back edge
    assert!(!proof(&[0xbf840004], false)); // escaping edge
}

#[test]
fn cmpx_does_not_create_a_new_bounded_vcc() {
    assert!(!proof(&[0x7daa0c80, 0xbefe046a], false));
    assert!(proof(&[0x7d840e80, 0xbefe046a], false));
}

#[test]
fn implicit_exec_writes_need_an_explicit_transfer_rule() {
    assert!(!proof(&[0xbe962514], false)); // s_or_saveexec_b64
    assert!(!proof(&[0xbe963a14], false)); // s_andn2_wrexec_b64
    assert!(!proof(&[0xbefc0380], false)); // arbitrary M0 changes still need an implicit-state model
}

#[test]
fn a_primitive_mask_reload_does_not_change_exec() {
    // Only EXEC bounds are proven here. Raster resource lowering must still
    // establish that s4 actually carries the launch primitive mask.
    assert!(proof(&[0xbefc0304], false));
    assert!(proof(&[0xbefc0304], true));
}

#[test]
fn whole_quad_mode_preserves_the_set_of_reachable_quads() {
    assert!(proof(&[0xbefe0a7e], false));
    assert!(proof(&[0xbefe097e], true));
    assert!(!proof(&[0xbefe0a14], false)); // expanding a mask from outside the region
}

#[test]
fn loop_back_edges_keep_only_bounds_that_hold_on_every_trip() {
    // Save the entry mask, repeatedly narrow it, then restore the local save.
    assert!(proof(&[0xbe96047e, 0x7d840e80, 0x87fe6a7e, 0xbf85fffd, 0xbefe0416], false));
    assert!(proof(&[0xbe96037e, 0x7d840e80, 0x877e6a7e, 0xbf85fffd, 0xbefe0316], true));
    // The back edge can overwrite the saved upper word before the next use.
    assert!(!proof(&[0xbe96047e, 0xbefe0416, 0xbe9703c1, 0xbf85fffd], false));
    // A value available only from a back edge cannot initialize the first trip.
    assert!(!proof(&[0xbefe0416, 0xbe96047e, 0xbf85fffd], false));
}

#[test]
fn a_remaining_mask_must_bound_vector_work_on_every_trip() {
    let decode = |words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        crate::rdna2::disassemble(&bytes)
    };
    let bounded_code = decode(&[0xbefe0414, 0x7e10028b, 0xbf85fffd, 0xbf800000]);
    assert!(bounded_driver(&bounded_code, 0, 3, false, 20));
    let unbounded_code = decode(&[0xbefe0428, 0x7e10028b, 0xbf85fffd, 0xbf800000]);
    assert!(!bounded_driver(&unbounded_code, 0, 3, false, 20));
    let late_assignment = decode(&[0x7e10028b, 0xbefe0414, 0xbf85fffd, 0xbf800000]);
    assert!(!bounded_driver(&late_assignment, 0, 3, false, 20));
}

#[test]
fn a_mid_loop_driver_exit_checks_the_next_trip_before_export() {
    for (narrow, restore, widen) in [(false, 0xbefe0414, 0xbefe0428), (true, 0xbefe0314, 0xbefe0328)] {
        // Execution can enter at the restore and loop back to the VGPR move.
        // A write earlier in physical order still needs to stay within the driver.
        let decode = |first: u32| {
            let words = [first, 0x7e10028b, restore, 0xbf85fffc, 0xbf800000];
            crate::rdna2::disassemble(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
        };
        assert!(bounded_driver_exit(&decode(0xbf800000), 0, 2, 4, narrow, 20));
        assert!(!bounded_driver_exit(&decode(widen), 0, 2, 4, narrow, 20));
    }
}

#[test]
fn a_terminal_all_dead_null_edge_does_not_widen_the_continuing_region() {
    let words: [u32; 9] =
        [0x8a847e04, 0xbf840003, 0x7e100297, 0xbf800000, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000];
    let decode = |words: &[u32]| {
        crate::rdna2::disassemble(&words.iter().copied().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
    };
    assert!(bounded(&decode(&words), 0, 3, false));
    for (index, bad) in [(1, 0xbf850003), (5, 0xbefe0406), (6, 0xf8001891)] {
        let mut code = words;
        code[index] = bad;
        assert!(!bounded(&decode(&code), 0, 3, false));
    }
}

#[test]
fn wrexec_remains_bounded_by_its_saved_source() {
    for (narrow, save, clear) in [(false, 0xbeac047e, 0xbeac3a2c), (true, 0xbeac037e, 0xbeac472c)] {
        assert!(proof(&[save, 0x7da40c00, clear, 0xbf89fffd], narrow));
        let outside = clear & !255 | 30;
        assert!(!proof(&[save, 0x7da40c00, outside, 0xbf89fffd], narrow));
    }
}

#[test]
fn rounding_changes_must_be_dead_or_overwritten_after_the_guard() {
    let check = |tail: &[u32]| {
        let words = [vec![0xba800881, 0], tail.to_vec()].concat();
        let code = crate::rdna2::disassemble(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        bounded(&code, 0, 1, false)
    };
    assert!(check(&[0x7e10028b, 0xbf810000])); // integer output does not read FP_ROUND16_64
    assert!(check(&[0x5e100300, 0xbf810000])); // explicit RTZ pack also ignores it
    assert!(check(&[0x7e141709, 0xbf810000])); // f16 -> f32 is exact
    assert!(!check(&[0x7e141709, 0x7e121508, 0xbf810000])); // widening cannot hide a later narrowing
    assert!(!check(&[0x7e121508, 0xbf810000])); // later f32 -> f16 conversion
    assert!(!check(&[0xb9000881, 0xbf810000])); // read back MODE[3:2]
    assert!(check(&[0xba800881, 3, 0x7e121508, 0xbf810000])); // unconditional overwrite
    assert!(!check(&[0xbf840002, 0xba800881, 3, 0x7e121508, 0xbf810000]));
    assert!(!check(&[0xbf82fffe])); // loop returns to the guarded write: no valid target
}

#[test]
fn a_wave32_compare_leaves_the_next_saved_mask_intact() {
    // Save EXEC to s3, compare to s2, then restore from s3.
    let code = [0xbe83037e, 0xd4010002, 0x00023c80, 0xbefe0303];
    assert!(proof(&code, true));
    // A numeric word written to the saved register still breaks the proof.
    assert!(!proof(&[code[0], code[1], code[2], 0xbe830381, code[3]], true));
}
