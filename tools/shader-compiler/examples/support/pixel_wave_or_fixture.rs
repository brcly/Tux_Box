// A pixel program that ORs a one-hot value over its wave with the console
// compiler's 64-lane idiom, after switching off the pixels in even columns.
//
// Each pixel's bit index is `(2y + x / 8) & 15`, so pixels far apart in the
// target hold different bits, plus 16 in an even column, so a result holding a
// bit from 16 up read a pixel that was switched off.
// Exports: the wave's OR (pixels in odd columns only), the pixel's own bit,
// its column parity and its bit index.
//
// `reduction` is the VOP2 opcode byte of the reduction steps: 0x38 for OR,
// 0x3a for XOR.

/// The program's instruction words.
pub fn words(reduction: u32) -> Vec<u32> {
    let step = |control: u32| [(reduction << 24) | 0xe9, control];
    let mut words = vec![
        0x7e040f02, // v2 = pixel X as an unsigned integer.
        0x7e060f03, // v3 = pixel Y.
        0x34080681, // v4 = v3 << 1.
        0x2c0c0483, // v6 = v2 >> 3.
        0x4a080906, // v4 = 2y + x / 8.
        0x3608088f, // v4 &= 15.
        0x360a0481, // v5 = x & 1.
        0x7d8a0a80, // v_cmp_ne_u32 vcc, 0, v5: an odd column.
        0x4a0c0890, // v6 = v4 + 16.
        0x02080906, // v4 = vcc ? v4 : v6.
        0x7e100281, // v8 = 1.
        0x340e1104, // v7 = 1 << v4.
        0xbe8a246a, // s_and_saveexec_b64 s[10:11], vcc: odd columns only.
        0xbe8025c1, // s_or_saveexec_b64 s[0:1], -1.
        0xd5010000,
        0x00020e80, // v_cndmask_b32 v0, 0, v7, s[0:1].
    ];
    words.extend(step(0xde54c100)); // DPP8 pairs.
    words.extend(step(0x93601200)); // DPP8 quads.
    words.extend(step(0x00092400)); // DPP8 octets.
    words.extend([(reduction << 24) | 0xfa, 0xff094000]); // DPP16 row_mirror.
    words.extend([
        0xd7780001,
        0x02010100,                       // v_permlanex16_b32 v1, v0, 0, 0.
        (reduction << 24) | 0x0000_0101,  // v0 = v1 op v0.
        0xd7600002,
        0x00014100,                       // v_readlane_b32 s2, v0, 32.
        (reduction << 24) | 0x0000_0002,  // v0 = s2 op v0.
        0xd7600002,
        0x00010100, // v_readlane_b32 s2, v0, 0.
        0xbefe0400, // s_mov_b64 exec, s[0:1].
        0x7e120202, // v9 = s2.
        0xbefe040a, // s_mov_b64 exec, s[10:11]: every pixel again.
        0xf800180f,
        0x04050709, // Export v9, v7, v5, v4 as uint RGBA.
        0xbf810000, // s_endpgm.
    ]);
    words
}
