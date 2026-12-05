use super::*;

fn backedge(words: &[u32], narrow: bool) -> bool {
    let bytes = words.iter().copied().chain([0xbf800000]).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let code = crate::rdna2::disassemble(&bytes);
    let latch = code.len() - 1;
    let predecessors = loop_predecessors(&code, 0, latch).unwrap();
    mask_backedge(&code, &predecessors, 0, latch, 0, if narrow { 1 } else { 2 }, narrow)
}

#[test]
fn a_complete_mask_overwrite_replaces_intermediate_numeric_scratch() {
    for (narrow, mask) in [(false, 0xbe80047e), (true, 0xbe80037e)] {
        assert!(backedge(&[0xbe800387, mask], narrow));
        assert!(backedge(&[0xbf850001, 0xbe800387, mask], narrow));
        assert!(!backedge(&[0xbe800387, 0xbf850001, mask], narrow));
        assert!(!backedge(&[mask, 0xbe800387], narrow));
        assert_eq!(backedge(&[mask, 0xbe810387], narrow), narrow);
    }
}

#[test]
fn retiring_lanes_preserves_a_mask_on_every_reaching_path() {
    for (narrow, retire) in [(false, 0x8a807e00), (true, 0x8a007e00)] {
        assert!(backedge(&[retire], narrow));
        assert!(!backedge(&[0xbf850001, 0xbe800387, retire], narrow));
        assert_eq!(backedge(&[0xbe810387, retire], narrow), narrow);
    }
}

#[test]
fn each_incoming_backedge_path_must_finish_with_a_mask() {
    // The paths write different masks but both have a normalized lane bit.
    let both = [0xbf850002, 0xbe80047e, 0xbf820001, 0xbe80246a];
    assert!(backedge(&both, false));
    let mut partial = both;
    partial[3] = 0xbe80037e; // only the low half is replaced on one path
    assert!(!backedge(&partial, false));
    let mut number = both;
    number[1] = 0xbe800387;
    assert!(!backedge(&number, false));
}

#[test]
fn driver_input_validity_needs_complete_monotone_writes() {
    let decode = |words: &[u32]| {
        crate::rdna2::disassemble(&words.iter().copied().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
    };
    for (narrow, and, andn, clear, grow) in [
        (false, 0x878e7e0e, 0x8a8e7e0e, 0xbe8e0480, 0x888e7e0e),
        (true, 0x870e7e0e, 0x8a0e7e0e, 0xbe8e0380, 0x880e7e0e),
    ] {
        for word in [and, andn, clear] {
            assert!(clears_driver(&decode(&[word]), 14, narrow));
        }
        assert!(!clears_driver(&decode(&[grow]), 14, narrow));
        assert!(!clears_driver(&decode(&[0xbe8e0387]), 14, narrow));
        assert_eq!(clears_driver(&decode(&[0xbe8f0387]), 14, narrow), narrow);
    }
}
