use super::*;
use crate::bc7::index_symbol;
use crate::encode::{Random, code, references, stream};
use crate::models::silicon_rans;
use crate::record::{self, Format};

fn deinterleave_bits(v: u32, n: u32) -> (u16, u16) {
    let mut even = 0u16;
    let mut odd = 0u16;
    for k in 0..n {
        even |= (((v >> (2 * k)) & 1) as u16) << k;
        odd |= (((v >> (2 * k + 1)) & 1) as u16) << k;
    }
    (even, odd)
}

fn code32(from: u32, to: u32, bits: u32) -> u32 {
    let size = 1i32 << bits;
    let mut r = ((to as i32) - (from as i32)).rem_euclid(size);
    if r >= size / 2 {
        r -= size;
    }
    if r >= 0 { (2 * r) as u32 } else { (-2 * r - 1) as u32 }
}

#[derive(Clone, Copy)]
struct TargetBlock {
    m_sym: usize,
    part: u32,
    w: [u32; 3],
    x: [u32; 3],
    y: [u32; 3],
    z: [u32; 3],
    ix: [u8; 16],
}

fn random_target(m_sym: usize, random: &mut Random) -> TargetBlock {
    let mdesc = &MODES[m_sym];
    let part = if mdesc.regions == 2 { random.below(32) as u32 } else { 0 };
    let mw = (1u32 << mdesc.base_bits) - 1;
    let mut w = [0u32; 3];
    let mut x = [0u32; 3];
    let mut y = [0u32; 3];
    let mut z = [0u32; 3];
    for c in 0..3 {
        let md = (1u32 << mdesc.deltas[c]) - 1;
        w[c] = (random.next() as u32) & mw;
        x[c] = (random.next() as u32) & md;
        if mdesc.regions == 2 {
            y[c] = (random.next() as u32) & md;
            z[c] = (random.next() as u32) & md;
        }
    }
    let ibits = if mdesc.regions == 2 { 3 } else { 4 };
    let imask = (1u8 << ibits) - 1;
    let mut ix = [0u8; 16];
    for slot in &mut ix {
        *slot = (random.next() as u8) & imask;
    }
    TargetBlock { m_sym, part, w, x, y, z, ix }
}

fn encode_blocks(blocks: &[TargetBlock], refs: &[(usize, usize)]) -> (Vec<Vec<u16>>, Vec<u8>) {
    const NONE_E: [[u32; 4]; 3] = [[0x8000, 0x200, 0x20, 0x20]; 3];
    const NONE_I: [u8; 16] = [8; 16];
    let mut lanes = vec![vec![0u16; 2 * blocks.len()]; 16];
    let mut ep_history = [[[0u32; 4]; 3]; 256];
    let mut ix_history = [[0u8; 16]; 256];
    let mut expected = vec![0u8; blocks.len() * 16];

    for (i, (blk, &(de, di))) in blocks.iter().zip(refs).enumerate() {
        let a = 2 * i;
        let b = a + 1;
        let (l0a, l0b) = deinterleave(code(di as u8, de as u8, 8) as u8);
        let (l1a, l1b) = deinterleave(di as u8);
        lanes[0][a] = l0a;
        lanes[0][b] = l0b;
        lanes[1][a] = l1a;
        lanes[1][b] = l1b;
        lanes[15][a] = blk.m_sym as u16;
        lanes[15][b] = blk.part as u16;

        let eref = match source(i, de) {
            Source::Zero => NONE_E,
            Source::Block(j) => ep_history[j & 255],
            Source::Dictionary(k) => DICTIONARY[k].0.map(|ch| ch.map(u32::from)),
        };
        let iref = match source(i, di) {
            Source::Zero => NONE_I,
            Source::Block(j) => ix_history[j & 255],
            Source::Dictionary(k) => DICTIONARY[k].1,
        };

        let mdesc = &MODES[blk.m_sym];
        let mode1 = (blk.m_sym + 1) as u32;
        let w_shift = 16 - mdesc.base_bits;
        let mut f_block = [[0u32; 4]; 3];
        let mut st_block = [[0u32; 4]; 3];
        for c in 0..3 {
            let dc = mdesc.deltas[c];
            let md = (1u32 << dc) - 1;
            let sh = 6u32.saturating_sub(dc);
            let zw = code32(eref[c][0] >> w_shift, blk.w[c], mdesc.base_bits);
            let zx = code32(eref[c][1] >> (10 - dc), blk.x[c], dc);
            let (wa, wb) = deinterleave_bits(zw, 8);
            let (xa, xb) = deinterleave_bits(zx, 5);
            lanes[2 + c][a] = wa;
            lanes[2 + c][b] = wb;
            lanes[5 + c][a] = xa;
            lanes[5 + c][b] = xb;
            let x10 = blk.x[c] << (10 - dc);
            if mdesc.regions == 2 {
                let zy = code32(eref[c][2] >> sh, blk.y[c], dc);
                let zz = code32(eref[c][3] >> sh, blk.z[c], dc);
                lanes[8 + c][a] = zy as u16;
                lanes[8 + c][b] = zz as u16;
                st_block[c] = [blk.w[c] << w_shift, x10, blk.y[c] << sh, blk.z[c] << sh];
                f_block[c] = [stream_w(mode1, blk.w[c]), blk.x[c], blk.y[c], blk.z[c]];
            } else {
                let v = (blk.w[c] & md) ^ if mdesc.transformed { 1u32 << (dc - 1) } else { 0 };
                let low_y = if dc >= 6 { v >> (dc - 6) } else { v << sh };
                st_block[c] = [blk.w[c] << w_shift, x10, low_y, x10 >> 4];
                f_block[c] = [stream_w(mode1, blk.w[c]), blk.x[c], 0, 0];
            }
        }
        ep_history[i & 255] = st_block;

        let ibits = if mdesc.regions == 2 { 3u32 } else { 4u32 };
        let ishift = 4 - ibits;
        let mut si_block = [0u8; 16];
        for yy in 0..4 {
            let mut codes = [0u16; 4];
            for xx in 0..4 {
                let p = yy * 4 + xx;
                codes[xx] = code(iref[p] >> ishift, blk.ix[p], ibits);
                si_block[p] = blk.ix[p] << ishift;
            }
            lanes[11 + yy][a] = index_symbol(codes[0], codes[1], yy);
            lanes[11 + yy][b] = index_symbol(codes[2], codes[3], yy);
        }
        ix_history[i & 255] = si_block;

        pack_block(blk.m_sym, blk.part, &f_block, &blk.ix, &mut expected[i * 16..i * 16 + 16]);
    }
    (lanes, expected)
}

#[test]
fn header_plans_match_bptc_bit_counts_and_do_not_overlap() {
    let plans = plans();
    assert_eq!(plans.len(), 14);
    for (desc, plan) in MODES.iter().zip(plans) {
        let expected_bits = if desc.regions == 2 { 82 } else { 65 };
        assert_eq!(plan.header_bits, expected_bits, "mode {:#04x}", desc.code);
        let mode_bits = if desc.code < 2 { 2u8 } else { 5u8 };
        let mut used = vec![false; expected_bits as usize];
        for b in 0..mode_bits as usize {
            used[b] = true;
        }
        for it in &plan.items {
            let pos = it.stream_pos as usize;
            assert!(pos >= mode_bits as usize && pos < expected_bits as usize);
            assert!(!used[pos], "duplicate stream bit {pos} in mode {:#04x}", desc.code);
            used[pos] = true;
        }
        assert!(used.iter().all(|&u| u), "unwritten header bit in mode {:#04x}", desc.code);
    }
}

#[test]
fn decodes_prechunk_dictionary_endpoints_and_indices() {
    let mut symbols = vec![0u16; 16 * 2];
    // Block 0, Mode 1 (m_sym=0, code=0x00, 2 regions, base=10, deltas=[5,5,5], part=0).
    // interleave(0, 1) == 2 -> di = de = 2 -> DICTIONARY[1].
    symbols[2 + 1] = 1;
    let lanes = Symbols { per_lane: 2, symbols, consumed: 0 };
    let mut out = [0u8; 16];
    let report = assemble(&lanes, &mut out).expect("BC6H dictionary decode");
    assert_eq!(report.dictionary_references, 2);
    // DICTIONARY[1]: ep = [[29824,0,0,0], [29824,0,0,0], [26752,0,0,0]]
    // -> rw = 466, gw = 466, bw = 418, x=y=z=0, part=0.
    let expected_low = (466u64 << 5) | (466u64 << 15) | (418u64 << 25);
    assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), expected_low);
    let mut expected_ix_bits = 0u64;
    let mut bit = 82 - 64;
    for (p, &v) in DICTIONARY[1].1.iter().enumerate() {
        let ix = u64::from(v >> 1);
        let nb = if p == 0 || p == usize::from(ANCHOR_2[0]) { 2 } else { 3 };
        expected_ix_bits |= (ix & ((1 << nb) - 1)) << bit;
        bit += nb;
    }
    assert_eq!(bit, 64);
    assert_eq!(u64::from_le_bytes(out[8..16].try_into().unwrap()), expected_ix_bits);
}

#[test]
fn rejects_invalid_mode_and_bad_sizes() {
    let mut symbols = vec![0u16; 16 * 2];
    symbols[15 * 2] = 14;
    let lanes = Symbols { per_lane: 2, symbols, consumed: 0 };
    let mut out = [0u8; 16];
    assert_eq!(assemble(&lanes, &mut out), Err(Error::BadState));

    assert_eq!(Format::from_mode(6), Some(Format::Bc6h));
    assert_eq!(record::decode(Format::Bc6h, &[0; 16], &mut []), Err(Error::BadAlphabet));
    assert_eq!(record::decode(Format::Bc6h, &[0; 16], &mut [0; 15]), Err(Error::BadAlphabet));
    assert_eq!(record::decode(Format::Bc6h, &[], &mut [0; 16]), Err(Error::Truncated));
}

#[test]
fn all_fourteen_modes_round_trip_through_stream_encoder() {
    let mut random = Random(0xbc64);
    // Cover all 14 modes explicitly, then random combinations across history and dictionary refs.
    for (count, longest) in [(14usize, 1usize), (300, 150), (800, 1000)] {
        let blocks: Vec<TargetBlock> = (0..count)
            .map(|i| {
                let m = if count == 14 { i } else { random.below(14) as usize };
                random_target(m, &mut random)
            })
            .collect();
        let refs: Vec<(usize, usize)> = (0..count).map(|i| references(i, &mut random)).collect();
        let (lanes, expected) = encode_blocks(&blocks, &refs);
        let data = stream(Format::Bc6h.widths(), &lanes, longest, &mut random);
        let mut out = vec![0u8; expected.len()];
        let report = record::decode(Format::Bc6h, &data, &mut out).unwrap();
        assert_eq!(out, expected);
        assert_eq!(report.unknown_controls, 0);
        // Verify the low 5 bits (or 2 bits for modes 0/1) match each block's BC6H mode code.
        for (blk, raw) in blocks.iter().zip(out.chunks_exact(16)) {
            let expected_code = MODES[blk.m_sym].code;
            let mask = if expected_code < 2 { 0x03 } else { 0x1f };
            assert_eq!(raw[0] & mask, expected_code);
        }
    }

    // Confirm the encoder's alphabet models accept every generated BC6H lane width.
    let models = silicon_rans();
    for &w in Format::Bc6h.widths() {
        assert!(models.get(w, 0).is_some());
    }
}
