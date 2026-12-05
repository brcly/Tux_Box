use super::*;

#[test]
fn peeled_entry_keeps_the_test_and_zero_trip_exit() {
    let original_words = [
        0xbe8e047e, 0xbf820002, 0x87fe0e00, 0x801e811e, 0x7d84121e, 0xbe80246a, 0x8a8e7e0e, 0xbf85fffa, 0xbefe0428,
        0xbf810000,
    ];
    let trace = |code: &[Insn], flags: u32| {
        let (mut at, mut decision) = (0, 0);
        let mut result = Vec::new();
        for _ in 0..100 {
            let ins = &code[at];
            if ins.mnemonic == "s_endpgm" {
                return result;
            }
            let take = if ins.mnemonic.starts_with("s_cbranch_scc") {
                let set = flags & (1 << decision) != 0;
                decision += 1;
                set == (ins.op == 5)
            } else {
                ins.mnemonic == "s_branch"
            };
            if take {
                at = target(code, ins).unwrap();
            } else {
                if !branch(ins) && ins.mnemonic != "s_nop" {
                    result.extend_from_slice(&ins.raw);
                }
                at += 1;
            }
        }
        panic!("finite flag stream must terminate")
    };
    for padded in [false, true] {
        let mut words = original_words.to_vec();
        if padded {
            words[1] = 0xbf820003;
            words.insert(2, 0xbf800000);
        }
        let original = crate::rdna2::disassemble(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        let (peeled, origins) = peel(&original).expect("rotated test");
        for flags in 0..16 {
            assert_eq!(trace(&original, flags), trace(&peeled, flags));
        }
        assert_eq!(origins.values().filter(|&&offset| offset == original[4 + usize::from(padded)].offset).count(), 2);
        assert!(peel(&peeled).is_none());
    }
}

#[test]
fn rotated_copies_follow_both_polarities_with_optional_alignment() {
    for op in [6, 7] {
        for padded in [false, true] {
            for copy in [0x7e10030a, 0xbe8a0387, 0x7e140509] {
                let mut words = vec![0xbf820001 + u32::from(padded)];
                if padded {
                    words.push(0xbf800000);
                }
                words.extend([copy, 0x7d861281, 0xbf80fffd | op << 16, 0xbf810000]);
                let code = crate::rdna2::disassemble(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
                let (rotated, sites) = peel(&code).expect("rotate a register-copy prefix");
                assert_eq!(rotated.len(), code.len());
                assert_eq!(sites.len(), code.len());
                // Each trip computes a fresh predicate in the body. Both
                // tests around the copies must observe that same predicate.
                let run = |program: &[Insn], trips: u32| {
                    let (mut at, mut count, mut copies) = (0usize, 0u32, Vec::new());
                    for _ in 0..100 {
                        let ins = &program[at];
                        if ins.mnemonic == "s_endpgm" {
                            return copies;
                        }
                        if ins.mnemonic.starts_with("v_cmp_") {
                            count += 1;
                        } else if ins.raw[0] == copy {
                            copies.push(count);
                        }
                        let nz = (count < trips) == (op == 7);
                        if ins.mnemonic == "s_branch"
                            || ins.mnemonic.starts_with("s_cbranch_vcc") && nz == (ins.op == 7)
                        {
                            at = target(program, ins).unwrap();
                        } else {
                            at += 1;
                        }
                    }
                    panic!("bounded copy loop must terminate");
                };
                for trips in 1..=4 {
                    assert_eq!(run(&code, trips), run(&rotated, trips));
                }
            }
        }
    }
}

#[test]
fn bounded_retirement_requires_a_single_counter_sequence() {
    let words = [
        0xbe9e0380, 0xbf820001, 0x7e100309, 0x811e811e, 0xbf02831e, 0xbf850006, 0x7e120308, 0x7da4141e, 0x8a947e14,
        0xbf85fff8, 0xbf810000, 0xbf800000, 0x7e1602c1, 0xbf82fffc, 0xbf810000,
    ];
    let decode = |words: &[u32]| {
        crate::rdna2::disassemble(&words.iter().copied().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
    };
    let code = decode(&words);
    let (result, origins) = super::super::raster_counted::expand(&code, 1).expect("bounded retirement");
    assert_eq!(origins.values().filter(|&&at| at == code[6].offset).count(), 3);
    for ins in result.iter().filter(|ins| origins[&ins.offset] == code[9].offset) {
        assert_eq!(ins.mnemonic, "s_cbranch_scc0");
        assert_eq!(origins[&result[target(&result, ins).unwrap()].offset], code[10].offset);
    }
    // A branch before the seed enters a separate return physically inside the
    // loop layout. Its destination must survive when the loop is expanded.
    let mut with_return = vec![0xbf850002, words[0], 0xbf820003, 0x7e120308, 0xbf810000];
    with_return.extend_from_slice(&words[2..]);
    let code = decode(&with_return);
    let (result, origins) = super::super::raster_counted::expand(&code, 2).expect("preserve the independent return");
    let other_exit = target(&result, &result[0]).unwrap();
    assert_eq!(origins[&result[other_exit].offset], code[3].offset);
    assert_eq!(result[other_exit + 1].mnemonic, "s_endpgm");
    let first_step = target(&result, &result[2]).unwrap();
    assert_eq!(origins[&result[first_step].offset], code[6].offset);
    for (at, replacement) in [
        (0, 0xbe9e0381),  // nonzero seed
        (4, 0xbf02891e),  // trip limit exceeds the expansion budget
        (6, 0xbe9e0382),  // scalar write to the counter in the loop
        (6, 0x7e3c0508),  // readfirstlane writes the counter
        (6, 0xbe803080),  // relative scalar destination can alias the counter
        (14, 0xbf82fff4), // external branch into the counter step
    ] {
        let mut altered = words;
        altered[at] = replacement;
        assert!(
            super::super::raster_counted::expand(&decode(&altered), 1).is_none(),
            "unexpected expansion for {replacement:#x}"
        );
    }
}
