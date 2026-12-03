use super::*;

#[test]
fn a_vbr_continues_in_chunks_of_one_bit_less() {
    let mut w = Writer::new();
    w.vbr(5, 6);
    w.vbr(100, 6);
    // 5 in one chunk; 100 = 0b11_00100: 0b00100 with continuation, then 0b11.
    let bytes = w.finish();
    let word = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    assert_eq!(word & 0x3f, 5);
    assert_eq!((word >> 6) & 0x3f, 0b10_0100);
    assert_eq!((word >> 12) & 0x3f, 0b11);
}

#[test]
fn a_block_records_its_length_in_words_after_the_length_word() {
    let mut w = Writer::new();
    w.enter(8, 3);
    w.record(1, &[1]);
    w.exit();
    let bytes = w.finish();
    let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    // ENTER_SUBBLOCK (2 bits), id 8 (vbr8), width 3 (vbr4), aligned; then the length.
    assert_eq!(words[0] & 3, 1);
    assert_eq!(words[1] as usize, words.len() - 2);
}

#[test]
fn signed_values_keep_the_sign_in_bit_zero() {
    assert_eq!(signed(0), 0);
    assert_eq!(signed(3), 6);
    assert_eq!(signed(-3), 7);
    // The magnitude of i64::MIN leaves the word: only the sign remains, as in LLVM.
    assert_eq!(signed(i64::MIN), 1);
}
