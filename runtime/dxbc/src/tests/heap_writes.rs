use super::{BITS, BYTES, SLOTS, decode};

#[test]
fn slots_are_one_bit_past_the_unknown_bit() {
    // Bit 0 unknown; bits 1 and 33 are slots 0 and 32; bit 64 is slot 63.
    let words = [0b11, 0b10, 1];
    assert_eq!(decode(&words), (true, vec![0, 32, 63]));
    assert_eq!(decode(&[0, 0]), (false, vec![]));
    assert_eq!(decode(&[]), (false, vec![]));
}

#[test]
fn the_bitmap_holds_every_slot_below_the_limit() {
    assert_eq!(SLOTS + 1, BITS);
    assert_eq!(BYTES * 8, u64::from(BITS));
    let mut words = vec![0u32; (BYTES / 4) as usize];
    let last = SLOTS - 1 + 1;
    words[(last / 32) as usize] |= 1 << (last % 32);
    assert_eq!(decode(&words), (false, vec![SLOTS - 1]));
}
