use super::*;
use crate::rdna2::disassemble;

/// The image instruction two words decode to.
fn image(first: u32, second: u32) -> Insn {
    let isa: Vec<u8> = [first, second].iter().flat_map(|w| w.to_le_bytes()).collect();
    disassemble(&isa).remove(0)
}

/// `image_sample` of a 2D view into v7 onwards, with the given DMASK.
fn sample(dmask: u32, d16: bool) -> Insn {
    image(0xf080_0008 | (dmask << 8), 0x01e1_0704 | (u32::from(d16) << 31))
}

#[test]
fn a_packed_16_bit_result_takes_half_the_registers() {
    // Four components fill four registers, or two when packed in pairs.
    assert_eq!(result_words(&sample(0xf, false)), 4);
    assert_eq!(result_words(&sample(0xf, true)), 2);
    // An odd component takes a register of its own.
    assert_eq!(result_words(&sample(0x7, true)), 2);
    assert_eq!(result_words(&sample(0x7, false)), 3);
    assert_eq!(result_words(&sample(0x1, true)), 1);
    assert_eq!(result_words(&sample(0x3, true)), 1);
    assert_eq!(result_words(&sample(0x3, false)), 2);
    // 16-bit coordinates (A16, the bit below D16) do not pack the result.
    assert_eq!(result_words(&image(0xf080_0f08, 0x41e1_0704)), 4);
}

#[test]
fn a_gather_keeps_its_upper_bound() {
    // image_gather4_lz, with and without D16.
    assert_eq!(result_words(&image(0xf11c_0108, 0x01e1_0704)), 4);
    assert_eq!(result_words(&image(0xf11c_0108, 0x81e1_0704)), 4);
}
