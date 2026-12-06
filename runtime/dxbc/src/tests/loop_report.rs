use super::{BUCKETS, BYTES, ENTRIES, ENTRY_WORDS, LOST, Site, decode, key, program_id};

#[test]
fn a_key_holds_the_program_and_the_site() {
    let k = key(0xabcde, 0x123);
    assert_eq!(k, 0xabcd_e123);
    assert_eq!(Site::of(k), Site { program: 0xabcde, site: 0x123 });
    // Only the low 12 bits of a site and 20 of a program fit.
    assert_eq!(key(0x1_abcde, 0x1123), 0xabcd_e123);
}

#[test]
fn a_program_is_named_by_the_first_five_digits_of_its_request_digest() {
    assert_eq!(program_id("b30782ee8ee61a62"), Some(0xb3078));
    assert_eq!(program_id("B3078"), Some(0xb3078));
    assert_eq!(program_id("b307"), None);
    assert_eq!(program_id("zz0782ee"), None);
}

#[test]
fn decode_reads_each_used_entry_and_the_lost_count() {
    let mut words = vec![0u32; (BYTES / 4) as usize];
    let at = 7 * ENTRY_WORDS;
    words[at] = key(0xb3078, 5);
    words[at + 1] = 30; // 30 loop entries
    words[at + 1 + 10] = 2; // two reached 1,024 rounds
    words[at + 1 + 16] = 1; // one reached the 65,536 guard
    words[LOST as usize / 4] = 4;
    let (sites, lost) = decode(&words);
    assert_eq!(lost, 4);
    assert_eq!(sites.len(), 1);
    let (site, buckets) = &sites[0];
    assert_eq!(*site, Site { program: 0xb3078, site: 5 });
    assert_eq!((buckets[0], buckets[10], buckets[16]), (30, 2, 1));
    assert_eq!(buckets.iter().sum::<u32>(), 33);
}

#[test]
fn the_region_holds_every_entry_and_the_lost_word() {
    assert_eq!(ENTRY_WORDS, 1 + BUCKETS);
    assert_eq!(LOST, (ENTRIES * ENTRY_WORDS * 4) as u64);
    const { assert!(BYTES >= LOST + 4) };
    assert_eq!(BYTES % 16, 0);
    // A short or empty readback decodes to nothing rather than panicking.
    assert_eq!(decode(&[]), (Vec::new(), 0));
}

#[cfg(feature = "native-bindings")]
#[test]
fn a_backward_branch_is_a_loop() {
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    // s_nop 0; s_cbranch_scc1 -2; s_endpgm
    assert!(super::isa_has_loop(&words(&[0xbf80_0000, 0xbf85_fffe, 0xbf81_0000])));
    // s_branch +0 (forward); s_endpgm
    assert!(!super::isa_has_loop(&words(&[0xbf82_0000, 0xbf81_0000])));
}
