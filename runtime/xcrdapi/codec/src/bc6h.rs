// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
//
// Ported for TuxBox from runtime/xcrdapi/src/bcpack/mod.rs; the BC6H block
// rebuilder follows the MIT-licensed OpenScarlett / leonida-asset-pipeline
// public BPTC layout specification.
//! Block rebuild for BC6H: 16 lanes, two symbols (E, O) per lane and block.
//!
//! | Lane | Content |
//! | --- | --- |
//! | 0, 1 | the references ([`crate::record`]) |
//! | 2-4 | R, G, B base endpoint residuals (`w`, E/O interleaved to 16 bits) |
//! | 5-7 | R, G, B delta-0 residuals (`x`, E/O interleaved to 10 bits) |
//! | 8-10 | R, G, B delta-1 (E) and delta-2 (O) residuals (`y`, `z`, 6 bits each) |
//! | 11-14 | rows 0-3 of the 16 pixel index residuals |
//! | 15 | BC6H mode index `0..=13` (E) and 5-bit partition index (O) |
use crate::bc7::ANCHOR_2;
use crate::lanes::Symbols;
use crate::rans::Error;
use crate::record::{Report, Source, deinterleave, interleave, references, source, unzigzag};
use crate::tables::bc6h::DICTIONARY;
use std::sync::OnceLock;

pub(crate) struct ModeDesc {
    pub code: u8,
    pub transformed: bool,
    pub base_bits: u32,
    pub deltas: [u32; 3],
    pub regions: u32,
    pub layout: &'static str,
}

pub(crate) const MODES: [ModeDesc; 14] = [
    ModeDesc {
        code: 0x00,
        transformed: true,
        base_bits: 10,
        deltas: [5, 5, 5],
        regions: 2,
        layout: "gy4 by4 bz4 rw10 gw10 bw10 rx5 gz4 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d",
    },
    ModeDesc {
        code: 0x01,
        transformed: true,
        base_bits: 7,
        deltas: [6, 6, 6],
        regions: 2,
        layout: "gy5 gz4 gz5 rw7 bz0 bz1 by4 gw7 by5 bz2 gy4 bw7 bz3 bz5 bz4 rx6 gy4_ gx6 gz4_ bx6 by4_ ry6 rz6 d",
    },
    ModeDesc {
        code: 0x02,
        transformed: true,
        base_bits: 11,
        deltas: [5, 4, 4],
        regions: 2,
        layout: "rw10 gw10 bw10 rx5 rw:10 gy4_ gx4 gw:10 bz0 gz4_ bx4 bw:10 bz1 by4_ ry5 bz2 rz5 bz3 d",
    },
    ModeDesc {
        code: 0x06,
        transformed: true,
        base_bits: 11,
        deltas: [4, 5, 4],
        regions: 2,
        layout: "rw10 gw10 bw10 rx4 rw:10 gz4 gy4_ gx5 gw:10 gz4_ bx4 bw:10 bz1 by4_ ry4 bz0 bz2 rz4 gy4 bz3 d",
    },
    ModeDesc {
        code: 0x0A,
        transformed: true,
        base_bits: 11,
        deltas: [4, 4, 5],
        regions: 2,
        layout: "rw10 gw10 bw10 rx4 rw:10 by4 gy4_ gx4 gw:10 bz0 gz4_ bx5 bw:10 by4_ ry4 bz1 bz2 rz4 bz4 bz3 d",
    },
    ModeDesc {
        code: 0x0E,
        transformed: true,
        base_bits: 9,
        deltas: [5, 5, 5],
        regions: 2,
        layout: "rw9 by4 gw9 gy4 bw9 bz4 rx5 gz4 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d",
    },
    ModeDesc {
        code: 0x12,
        transformed: true,
        base_bits: 8,
        deltas: [6, 5, 5],
        regions: 2,
        layout: "rw8 gz4 by4 gw8 bz2 gy4 bw8 bz3 bz4 rx6 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry6 rz6 d",
    },
    ModeDesc {
        code: 0x16,
        transformed: true,
        base_bits: 8,
        deltas: [5, 6, 5],
        regions: 2,
        layout: "rw8 bz0 by4 gw8 gy5 gy4 bw8 gz5 bz4 rx5 gz4 gy4_ gx6 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d",
    },
    ModeDesc {
        code: 0x1A,
        transformed: true,
        base_bits: 8,
        deltas: [5, 5, 6],
        regions: 2,
        layout: "rw8 bz1 by4 gw8 by5 gy4 bw8 bz5 bz4 rx5 gz4 gy4_ gx5 bz0 gz4_ bx6 by4_ ry5 bz2 rz5 bz3 d",
    },
    ModeDesc {
        code: 0x1E,
        transformed: false,
        base_bits: 6,
        deltas: [6, 6, 6],
        regions: 2,
        layout: "rw6 gz4 bz0 bz1 by4 gw6 gy5 by5 bz2 gy4 bw6 gz5 bz3 bz5 bz4 rx6 gy4_ gx6 gz4_ bx6 by4_ ry6 rz6 d",
    },
    ModeDesc {
        code: 0x03,
        transformed: false,
        base_bits: 10,
        deltas: [10, 10, 10],
        regions: 1,
        layout: "rw10 gw10 bw10 rx10 gx10 bx10",
    },
    ModeDesc {
        code: 0x07,
        transformed: true,
        base_bits: 11,
        deltas: [9, 9, 9],
        regions: 1,
        layout: "rw10 gw10 bw10 rx9 rw:10 gx9 gw:10 bx9 bw:10",
    },
    ModeDesc {
        code: 0x0B,
        transformed: true,
        base_bits: 12,
        deltas: [8, 8, 8],
        regions: 1,
        layout: "rw10 gw10 bw10 rx8 rw:11-10 gx8 gw:11-10 bx8 bw:11-10",
    },
    ModeDesc {
        code: 0x0F,
        transformed: true,
        base_bits: 16,
        deltas: [4, 4, 4],
        regions: 1,
        layout: "rw10 gw10 bw10 rx4 rw:15-10 gx4 gw:15-10 bx4 bw:15-10",
    },
];

#[derive(Clone, Copy)]
pub(crate) struct PlanItem {
    pub channel: i8,
    pub slot: i8,
    pub bit_idx: u8,
    pub stream_pos: u8,
}

pub(crate) struct Plan {
    pub header_bits: u32,
    pub items: Vec<PlanItem>,
}

pub(crate) fn plans() -> &'static [Plan; 14] {
    static PLANS: OnceLock<[Plan; 14]> = OnceLock::new();
    PLANS.get_or_init(|| {
        let map_field = |c0: u8, c1: u8| -> (i8, i8) {
            let ch = match c0 {
                b'r' => 0,
                b'g' => 1,
                _ => 2,
            };
            let sl = match c1 {
                b'w' => 0,
                b'x' => 1,
                b'y' => 2,
                _ => 3,
            };
            (ch, sl)
        };
        std::array::from_fn(|m| {
            let desc = &MODES[m];
            let mut pos = if desc.code < 2 { 2u32 } else { 5u32 };
            let mut items = Vec::with_capacity(84);
            for tok in desc.layout.split_whitespace() {
                if tok == "d" {
                    for b in 0..5u8 {
                        items.push(PlanItem {
                            channel: -1,
                            slot: -1,
                            bit_idx: b,
                            stream_pos: u8::try_from(pos).expect("a bit position in a 128-bit block") + b,
                        });
                    }
                    pos += 5;
                    continue;
                }
                let tb = tok.as_bytes();
                let (ch, sl) = map_field(tb[0], tb[1]);
                if let Some(colon) = tok.find(':') {
                    let span = &tok[colon + 1..];
                    let (hi, lo): (i32, i32) = if let Some(dash) = span.find('-') {
                        (
                            span[..dash].parse().expect("MODES layouts are well formed"),
                            span[dash + 1..].parse().expect("MODES layouts are well formed"),
                        )
                    } else {
                        let v: i32 = span.parse().expect("MODES layouts are well formed");
                        (v, v)
                    };
                    for b in (lo..=hi).rev() {
                        items.push(PlanItem {
                            channel: ch,
                            slot: sl,
                            bit_idx: u8::try_from(b).expect("a bit index within a field"),
                            stream_pos: u8::try_from(pos).expect("a bit position in a 128-bit block"),
                        });
                        pos += 1;
                    }
                } else if let Some(stripped) = tok.strip_suffix('_') {
                    let n: u32 = stripped[2..].parse().expect("MODES layouts are well formed");
                    for b in 0..n {
                        items.push(PlanItem {
                            channel: ch,
                            slot: sl,
                            bit_idx: u8::try_from(b).expect("a bit index within a field"),
                            stream_pos: u8::try_from(pos + b).expect("a bit position in a 128-bit block"),
                        });
                    }
                    pos += n;
                } else {
                    let n: u32 = tok[2..].parse().expect("MODES layouts are well formed");
                    let is_run = tb[1] == b'w' || tb[1] == b'x' || (tb[0] == b'r' && (tb[1] == b'y' || tb[1] == b'z'));
                    if is_run {
                        for b in 0..n {
                            items.push(PlanItem {
                                channel: ch,
                                slot: sl,
                                bit_idx: u8::try_from(b).expect("a bit index within a field"),
                                stream_pos: u8::try_from(pos + b).expect("a bit position in a 128-bit block"),
                            });
                        }
                        pos += n;
                    } else {
                        items.push(PlanItem {
                            channel: ch,
                            slot: sl,
                            bit_idx: u8::try_from(n).expect("a bit index within a field"),
                            stream_pos: u8::try_from(pos).expect("a bit position in a 128-bit block"),
                        });
                        pos += 1;
                    }
                }
            }
            Plan { header_bits: pos, items }
        })
    })
}

#[inline]
pub(crate) fn interleave_bits(a: u32, b: u32, n: u32) -> u32 {
    let mut out = 0u32;
    for k in 0..n {
        out |= (((a >> k) & 1) << (2 * k)) | (((b >> k) & 1) << (2 * k + 1));
    }
    out
}

#[inline]
fn unzigzag32(v: u32) -> i32 {
    if v & 1 != 0 { -((v + 1) >> 1).cast_signed() } else { (v >> 1).cast_signed() }
}

#[inline]
pub(crate) fn stream_w(mode1: u32, w: u32) -> u32 {
    if mode1 == 13 {
        (w & 0x3FF) | (((w >> 10) & 1) << 11) | (((w >> 11) & 1) << 10)
    } else if mode1 == 14 {
        let mut out = w & 0x3FF;
        for b in 10..16 {
            out |= ((w >> b) & 1) << (25 - b);
        }
        out
    } else {
        w
    }
}

struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    #[inline]
    fn put(&mut self, value: u32, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

pub(crate) fn pack_block(m_sym: usize, part: u32, f_block: &[[u32; 4]; 3], ix_block: &[u8; 16], out: &mut [u8]) {
    let mdesc = &MODES[m_sym];
    let plan = &plans()[m_sym];
    let ibits = if mdesc.regions == 2 { 3u32 } else { 4u32 };
    let second = if mdesc.regions == 2 { Some(usize::from(ANCHOR_2[part as usize])) } else { None };
    let mut w = Bits { v: u128::from(mdesc.code), at: plan.header_bits };
    for it in &plan.items {
        let bit = if it.channel < 0 {
            (part >> it.bit_idx) & 1
        } else {
            (f_block[usize::from(it.channel.cast_unsigned())][usize::try_from(it.slot).expect("a slot index")]
                >> it.bit_idx)
                & 1
        };
        if bit & 1 != 0 {
            w.v |= 1u128 << it.stream_pos;
        }
    }
    for (p, &ix) in ix_block.iter().enumerate() {
        let is_anchor = p == 0 || second == Some(p);
        let nb = if is_anchor { ibits - 1 } else { ibits };
        w.put(u32::from(ix), nb);
    }
    out[..16].copy_from_slice(&w.v.to_le_bytes());
}

/// Rebuilds BC6H blocks from the 16 decoded lanes.
///
/// # Errors
///
/// [`Error::BadState`] when a block's mode symbol is not one of BC6H's 14 modes.
///
/// # Panics
///
/// Never: each `expect` converts a value the function has already bounded.
pub fn assemble(lanes: &Symbols, out: &mut [u8]) -> Result<Report, Error> {
    type EpState = [[u32; 4]; 3];
    type IxState = [u8; 16];
    const NONE_E: EpState = [[0x8000, 0x200, 0x20, 0x20]; 3];
    const NONE_I: IxState = [8; 16];

    let _ = plans();
    let mut ep_history = [EpState::default(); 256];
    let mut ix_history = [IxState::default(); 256];
    let mut report = Report::default();
    let (l0, l1, l15) = (lanes.lane(0), lanes.lane(1), lanes.lane(15));

    for (i, block) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let a = 2 * i;
        let b = a + 1;
        let m_sym = usize::from(l15[a]);
        if m_sym > 13 {
            return Err(Error::BadState);
        }
        let mdesc = &MODES[m_sym];
        let mode1 = u32::try_from(m_sym + 1).expect("at most 14 modes (checked above)");
        let part = u32::from(l15[b]).min(31);
        let (de, di) = references(interleave(l0[a], l0[b]), interleave(l1[a], l1[b]));

        let eref = match source(i, de) {
            Source::Zero => NONE_E,
            Source::Block(j) => ep_history[j & 255],
            Source::Dictionary(k) => {
                report.dictionary_references += 1;
                DICTIONARY[k].0.map(|ch| ch.map(u32::from))
            }
        };
        let iref = match source(i, di) {
            Source::Zero => NONE_I,
            Source::Block(j) => ix_history[j & 255],
            Source::Dictionary(k) => {
                report.dictionary_references += 1;
                DICTIONARY[k].1
            }
        };

        let base = mdesc.base_bits;
        let mw = (1u32 << base) - 1;
        let w_shift = 16 - base;
        let mut f_block = [[0u32; 4]; 3];
        let mut st_block = [[0u32; 4]; 3];
        for c in 0..3 {
            let dc = mdesc.deltas[c];
            let md = (1u32 << dc) - 1;
            let sh = 6u32.saturating_sub(dc);
            let dz0 = unzigzag32(interleave_bits(u32::from(lanes.lane(2 + c)[a]), u32::from(lanes.lane(2 + c)[b]), 8));
            let dz1 = unzigzag32(interleave_bits(u32::from(lanes.lane(5 + c)[a]), u32::from(lanes.lane(5 + c)[b]), 5));
            let dz2 = unzigzag(lanes.lane(8 + c)[a]);
            let dz3 = unzigzag(lanes.lane(8 + c)[b]);
            let w = (eref[c][0] >> w_shift).cast_signed().wrapping_add(dz0).cast_unsigned() & mw;
            let x = (eref[c][1] >> (10 - dc)).cast_signed().wrapping_add(dz1).cast_unsigned() & md;
            let y = (eref[c][2] >> sh).cast_signed().wrapping_add(dz2).cast_unsigned() & md;
            let z = (eref[c][3] >> sh).cast_signed().wrapping_add(dz3).cast_unsigned() & md;
            let x10 = x << (10 - dc);
            if mdesc.regions == 2 {
                st_block[c] = [w << w_shift, x10, y << sh, z << sh];
                f_block[c] = [stream_w(mode1, w), x, y, z];
            } else {
                let v = (w & md) ^ if mdesc.transformed { 1u32 << (dc - 1) } else { 0 };
                let low_y = if dc >= 6 { v >> (dc - 6) } else { v << sh };
                st_block[c] = [w << w_shift, x10, low_y, x10 >> 4];
                f_block[c] = [stream_w(mode1, w), x, 0, 0];
            }
        }
        ep_history[i & 255] = st_block;

        let ibits = if mdesc.regions == 2 { 3u32 } else { 4u32 };
        let imask = (1u32 << ibits) - 1;
        let ishift = 4 - ibits;
        let mut ix_block = [0u8; 16];
        let mut si_block = [0u8; 16];
        for yy in 0..4 {
            let (ea, oa) = deinterleave((lanes.lane(11 + yy)[a] & 0xFF) as u8);
            let (eb, ob) = deinterleave((lanes.lane(11 + yy)[b] & 0xFF) as u8);
            let row_d = if yy < 3 { [oa, ea, ob, eb] } else { [ea, oa, eb, ob] };
            for (xx, &d) in row_d.iter().enumerate() {
                let p = yy * 4 + xx;
                let ix = (i32::from(iref[p] >> ishift)).wrapping_add(unzigzag(d)).cast_unsigned() & imask;
                ix_block[p] = (ix & 0xff) as u8;
                si_block[p] = ((ix << ishift) & 0xff) as u8;
            }
        }
        ix_history[i & 255] = si_block;

        pack_block(m_sym, part, &f_block, &ix_block, block);
    }

    Ok(report)
}

#[cfg(test)]
#[path = "tests/bc6h.rs"]
mod tests;
