use super::*;
use crate::encode::{MODELS, Random, stream};
use crate::lanes;
use crate::models::FREQ;
use crate::record::Format;

const FORMATS: [Format; 6] = [Format::Bc1, Format::Bc3, Format::Bc4, Format::Bc5, Format::Bc6h, Format::Bc7];

/// What a decode gives, for comparing the two decoders.
type Outcome = Result<(Vec<u16>, usize), Error>;

fn reference(data: &[u8], widths: &[u8], per_lane: usize) -> Outcome {
    lanes::decode(&mut data.iter().copied(), widths, per_lane, &MODELS).map(|s| (s.symbols, s.consumed))
}

fn fast(data: &[u8], widths: &[u8], per_lane: usize) -> Outcome {
    decode(data, widths, per_lane, &MODELS).map(|s| (s.symbols, s.consumed))
}

/// Symbols of every width up to the lane's, mostly small ones (as residuals
/// are), or mostly the widest values.
fn random_lanes(widths: &[u8], per_lane: usize, mode: u64, random: &mut Random) -> Vec<Vec<u16>> {
    widths
        .iter()
        .map(|&w| {
            let top = (1u32 << w) - 1;
            (0..per_lane)
                .map(|_| {
                    let value = match mode {
                        0 => random.next() as u32 & top,
                        1 => random.next() as u32 & ((1 << random.below(u64::from(w) + 1)) - 1) & 3,
                        _ => top - (random.below(3) as u32).min(top),
                    };
                    u16::try_from(value).unwrap()
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_lookup_matches_the_model_for_every_slot() {
    for (width, row) in FREQ.iter().enumerate() {
        let bits = width as u8 + 1;
        for index in 0..row.len() {
            let model = MODELS.get(bits, index as u8).unwrap();
            let lookup = model.lookup();
            for slot in 0..1u32 << 16 {
                let symbol = model.symbol(slot, bits);
                let (start, freq) = model.interval(symbol).unwrap();
                // The high bits of the state must not reach the table.
                let state = slot | 0x1234_0000;
                assert_eq!(lookup.entry(state), (symbol, freq, start), "{bits} bits, model {index}, slot {slot}");
            }
        }
    }
}

#[test]
fn fast_lanes_match_the_clock_by_clock_decoder() {
    let mut random = Random(0xfa57);
    let mut decoded = 0;
    for format in FORMATS {
        let widths = format.widths();
        for per_lane in [1, 2, 3, 17, 64, 301, 1000] {
            for mode in 0..3 {
                let longest = [1, 7, 60, 1500][random.below(4) as usize];
                let symbols = random_lanes(widths, per_lane, mode, &mut random);
                let mut data = stream(widths, &symbols, longest, &mut random);
                let expected = reference(&data, widths, per_lane);
                assert!(expected.is_ok());
                assert_eq!(fast(&data, widths, per_lane), expected, "{format:?}, {per_lane} per lane, mode {mode}");
                decoded += 1;
                data.extend([0; 21]);
                let slice = lanes::decode_slice(&data, widths, per_lane, &MODELS).unwrap();
                assert_eq!((slice.symbols, slice.consumed), expected.unwrap());
            }
        }
    }
    assert_eq!(decoded, 6 * 7 * 3);
}

#[test]
fn malformed_streams_fail_the_same_way_in_both_decoders() {
    let mut random = Random(0xbad5);
    let mut outcomes = [0usize; 4];
    for round in 0..240 {
        let format = FORMATS[round % FORMATS.len()];
        let widths = format.widths();
        let per_lane = 1 + random.below(120) as usize;
        let symbols = random_lanes(widths, per_lane, random.below(3), &mut random);
        let mut data = stream(widths, &symbols, 1 + random.below(80) as usize, &mut random);
        let at = random.below(data.len() as u64) as usize;
        match round / FORMATS.len() % 5 {
            0 => data[at] ^= 1 << random.below(8),
            1 => data.truncate(at),
            2 => data[at] = random.next() as u8,
            3 => data.extend(std::iter::repeat_n(0, 1 + random.below(40) as usize)),
            _ => data[at..].fill(0),
        }
        // A wrong symbol count is malformed too.
        let asked = if round % 7 == 0 { per_lane + 1 } else { per_lane };
        let expected = reference(&data, widths, asked);
        assert_eq!(fast(&data, widths, asked), expected, "{format:?}, round {round}");
        outcomes[match expected {
            Ok(_) => 0,
            Err(Error::Truncated) => 1,
            Err(Error::Stalled) => 2,
            Err(_) => 3,
        }] += 1;
    }
    // Every kind of outcome came up, so each was compared.
    assert!(outcomes.iter().all(|&n| n > 0), "{outcomes:?}");
}

#[test]
fn arguments_are_refused_as_before() {
    let data = [0x10u8, 0, 0, 0, 0, 1];
    for (widths, per_lane) in [(&[][..], 1), (&[10][..], 1), (&[0][..], 1), (&[8][..], 0), (&[8; 17][..], 1)] {
        assert_eq!(fast(&data, widths, per_lane), Err(Error::BadAlphabet));
        assert_eq!(reference(&data, widths, per_lane), Err(Error::BadAlphabet));
    }
    assert_eq!(fast(&[], &[8, 8], 4), reference(&[], &[8, 8], 4));
}

#[test]
fn bounded_destinations_receive_each_lanes_prefix() {
    let mut random = Random(0x8057);
    for format in FORMATS {
        let widths = format.widths();
        let expected = random_lanes(widths, 87, 1, &mut random);
        let data = stream(widths, &expected, 21, &mut random);
        let full = decode(&data, widths, 87, &MODELS).unwrap();
        for count in [1, 2, 31, 86, 87] {
            let decoded = decode_prefix(&data, widths, count, &MODELS)
                .unwrap_or_else(|e| panic!("{format:?} count {count} {e:?}"));
            for (i, lane) in expected.iter().enumerate() {
                assert_eq!(full.lane(i), lane, "control {format:?} lane {i}");
                assert_eq!(decoded.lane(i), &lane[..count], "{format:?} lane {i} count {count}");
            }
        }
        assert!(decode_prefix(&data[..widths.len()], widths, 87, &MODELS).is_err());
    }
}
