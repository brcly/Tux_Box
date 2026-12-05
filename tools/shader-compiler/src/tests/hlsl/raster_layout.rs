use super::*;

fn decode(words: &[u32]) -> Vec<Insn> {
    crate::rdna2::disassemble(&words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())
}

fn trace(code: &[Insn], choices: u32) -> Vec<u32> {
    let mut at = 0;
    let mut decision = 0;
    let mut result = Vec::new();
    for _ in 0..100 {
        let ins = &code[at];
        if ins.mnemonic == "s_endpgm" {
            return result;
        }
        let taken = if ins.mnemonic.starts_with("s_cbranch_") {
            let yes = choices & (1 << decision) != 0;
            decision += 1;
            yes
        } else {
            ins.mnemonic == "s_branch"
        };
        if taken {
            at = target(code, ins).expect("valid edge");
        } else {
            if !branch(ins) {
                result.extend_from_slice(&ins.raw);
            }
            at += 1;
        }
    }
    panic!("acyclic trace did not terminate");
}

#[test]
fn reordered_diamonds_preserve_each_path_and_fallthrough() {
    for conditional in [false, true] {
        let mut words = vec![0xbe80038b, 0xbf850004, 0xbe800397, 0xbf820000, 0x81008100, 0xbf820000, 0xbe80039f];
        if conditional {
            words.extend([0xbf84fffc, 0xbe8003a9]);
        } else {
            words.push(0xbf82fffc);
        }
        words[5] |= u32::try_from(words.len() - 6).expect("small graph");
        words.push(0xbf810000);
        let original = decode(&words);
        let rewritten = forward(&original).expect("acyclic backward join");
        assert!(rewritten.iter().filter(|ins| branch(ins)).all(|ins| ins.aux.imm >= 0));
        for choices in 0..16 {
            assert_eq!(trace(&original, choices), trace(&rewritten, choices));
        }
    }
}

#[test]
fn actual_cycles_and_pc_observations_keep_their_original_layout() {
    assert!(forward(&decode(&[0xbe80038b, 0xbf85fffe, 0xbf810000])).is_none());
    assert!(forward(&decode(&[0xbe801f00, 0xbf850001, 0xbf820001, 0xbf82fffe, 0xbf810000])).is_none());
    assert!(forward(&decode(&[0xbe80038b, 0xbf820000, 0xbf810000])).is_none());
}

#[test]
fn physical_backward_joins_can_precede_a_real_loop() {
    // The early branch jumps to a physically later arm, which joins at the
    // earlier ADD. The join then skips the arm and enters a genuine loop.
    let original = decode(&[
        0xbe80038b, 0xbf850004, 0xbe800397, 0xbf820000, 0x81008100, 0xbf820002, 0xbe80039f, 0xbf82fffc, 0x80008100,
        0xbf85fffe, 0xbf810000,
    ]);
    let rewritten = forward(&original).expect("join outside the loop is reorderable");
    assert_eq!(rewritten.iter().filter(|ins| branch(ins) && ins.aux.imm < 0).count(), 1);
    for choices in 0..32 {
        assert_eq!(trace(&original, choices), trace(&rewritten, choices));
    }
}

#[test]
fn a_jump_into_the_back_edge_keeps_its_unconditional_destination() {
    let mut code = decode(&[0xbf850002, 0xbe80038b, 0xbf850001, 0xbf82fffd, 0xbf810000]);
    normalize_latches(&mut code);
    assert_eq!(code[3].mnemonic, "s_branch");
    assert_eq!(target(&code, &code[3]), Some(1));
}

#[test]
fn a_remaining_mask_skip_jumps_directly_to_its_empty_exit() {
    // Branch over the exit jump when s[0:1] still has lanes. The empty
    // path may pass through alignment and another jump before the restore.
    let original = decode(&[
        0x8a807e00, 0xbf850001, 0xbf820002, 0xbe810397, 0xbf810000, 0xbf800000, 0xbf820000, 0xbefe0404, 0xbf810000,
    ]);
    let mut code = original.clone();
    normalize_latches(&mut code);
    assert_eq!(code[1].mnemonic, "s_cbranch_scc0");
    assert_eq!(target(&code, &code[1]), Some(7));
    assert_eq!(code[2].mnemonic, "s_nop");
    assert_eq!(code[3].raw, original[3].raw);
}

#[test]
fn split_loop_latches_keep_their_exact_destinations() {
    for (test, inverse) in [(4, 5), (5, 4), (6, 7), (7, 6), (8, 9), (9, 8)] {
        for padding in [false, true] {
            let mut words = vec![0xbe80038b, 0xbf800000 | test << 16 | if padding { 2 } else { 1 }, 0xbf82fffd];
            if padding {
                words.push(0xbe810397);
            }
            words.push(0xbf810000);
            let original = decode(&words);
            let exit = target(&original, &original[1]).unwrap();
            let mut result = original.clone();
            normalize_latches(&mut result);
            assert_eq!(result[1].op, inverse);
            assert_eq!(target(&result, &result[1]), Some(0));
            if padding {
                assert_eq!(target(&result, &result[2]), Some(exit));
            } else {
                assert_eq!(result[2].mnemonic, "s_nop");
            }
        }
    }
}

#[test]
fn relocated_sites_keep_their_original_addresses() {
    let original = decode(&[
        0xbe80038b, 0xbf850004, 0xbe800397, 0xbf820000, 0x81008100, 0xbf820002, 0xbe80039f, 0xbf82fffc, 0x80008100,
        0xbf85fffe, 0xbf810000,
    ]);
    let (code, origins) = relocate(&original).unwrap();
    assert_eq!(origins.len(), original.len());
    for ins in code.iter().filter(|ins| !branch(ins)) {
        let at = origins[&ins.offset];
        let old = original.iter().find(|old| old.offset == at).unwrap();
        assert_eq!(ins.raw, old.raw);
    }
}
