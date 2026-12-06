// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
//
// Ported for TuxBox from `decode_lanes_fast`, `fast_phase1_hdr`, `decode_step`
// and `transition` in src/rans.rs of bcpack-rs
// c23cf5cef7e4aa94f505734a76ebb25c42dc5621, used under Apache-2.0.
// Changes: TuxBox's model, lookup and error types, the progress rule and
// error kinds of `lanes::decode` (no cycle budget), and no statistics.
//! The lanes of [`crate::lanes`], decoded with the same clocks but fewer
//! steps.
//!
//! Bit masks hold which lanes want a byte, hold a symbol, process input or
//! drain, so a clock touches only the lanes that run in it. A symbol is
//! written out when it is decoded and the state advanced at once; the
//! hand-over and the lockstep release stay on the clocks
//! [`crate::lanes::decode`] gives them, so the feeder serves the same lanes
//! the same bytes. While every lane still running is inside a fragment and
//! none can finish one in the next clock, whole clocks run in a burst that
//! skips the state machine.
//!
//! The result, the bytes consumed and the error of a malformed stream are
//! those of [`crate::lanes::decode`]; the crate's tests compare the two.
use crate::lanes::{FEED_WINDOW, MAX_LANES, Symbols};
use crate::rans::{Error, LOWER, Lookup, MAX_SYMBOL_BITS, Models};

const IDLE: u8 = 0;
const HEADER0: u8 = 1;
const HEADER1: u8 = 2;
const HEADER2: u8 = 3;
const PAYLOAD: u8 = 4;
const DRAIN: u8 = 5;

/// Clocks without progress after which a stream is refused, as in
/// [`crate::lanes::decode`].
const PATIENCE: u64 = 64;

struct Lane<'m> {
    /// The state; after a decode it is already advanced past the symbol.
    p1: u32,
    input_left: u32,
    output_left: u32,
    /// Where the lane's next symbol goes in the output.
    out: usize,
    lookup: Option<&'m Lookup>,
    end_state: u32,
    input: u8,
    state: u8,
    /// Symbol width less one.
    alphabet: u8,
    index: u8,
    width: u8,
    input_full: bool,
    symbol_full: bool,
    long_header: bool,
    reset: bool,
    done: bool,
    started: bool,
}

impl Lane<'_> {
    /// Whether the lane's next clock can run in a burst: it will not take
    /// the last byte of its fragment, and in DRAIN its state is still above
    /// 2^24.
    #[inline(always)]
    fn plain_next(&self, draining: bool) -> bool {
        !((self.input_left < 2 && self.p1 < LOWER) || (draining && self.p1 == LOWER))
    }

    fn wants_byte(&self) -> bool {
        !self.input_full
            && match self.state {
                HEADER0 | HEADER1 | HEADER2 => true,
                PAYLOAD => self.input_left > 0,
                _ => false,
            }
    }
}

/// The lanes set in `mask`, lowest first (the feeder's order).
#[inline]
fn lanes_in(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

/// Decodes the lanes of [`crate::lanes::decode`] from a slice.
///
/// # Errors
///
/// Those of [`crate::lanes::decode`], for the same inputs.
pub(crate) fn decode(data: &[u8], widths: &[u8], per_lane: usize, models: &Models) -> Result<Symbols, Error> {
    decode_to::<false>(data, widths, per_lane, models)
}

/// Stops once every lane has produced its requested symbols. Storage requests
/// can end within a fragment, before the entropy states reach their terminators.
pub(crate) fn decode_prefix(data: &[u8], widths: &[u8], per_lane: usize, models: &Models) -> Result<Symbols, Error> {
    // In a complete stream the last fragment of each lane stops asking the
    // shared feeder for input. Keep that terminal schedule for exact fits.
    crate::lanes::decode_slice(data, widths, per_lane, models)
        .or_else(|_| decode_to::<true>(data, widths, per_lane, models))
}

fn decode_to<const PREFIX: bool>(
    data: &[u8],
    widths: &[u8],
    per_lane: usize,
    models: &Models,
) -> Result<Symbols, Error> {
    let count = widths.len();
    if count == 0
        || count > MAX_LANES
        || widths.iter().any(|w| !(1..=MAX_SYMBOL_BITS).contains(w))
        || per_lane == 0
        || per_lane > (u32::MAX / 2) as usize
    {
        return Err(Error::BadAlphabet);
    }
    let target = u32::try_from(per_lane).map_err(|_| Error::BadAlphabet)?;
    let total = count.checked_mul(per_lane).ok_or(Error::BadAlphabet)?;
    let mut symbols = Vec::new();
    symbols.try_reserve_exact(total).map_err(|_| Error::BadAlphabet)?;
    symbols.resize(total, 0u16);
    let mut lanes: Vec<Lane> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| Lane {
            p1: 0,
            input_left: 0,
            output_left: 0,
            out: i * per_lane,
            lookup: None,
            end_state: 0,
            input: 0,
            state: IDLE,
            alphabet: w - 1,
            index: 0,
            width: 1,
            input_full: false,
            symbol_full: false,
            long_header: false,
            reset: false,
            done: false,
            started: false,
        })
        .collect();
    let len = data.len();
    let mut slots = 0u32;
    let mut pos = 0usize;
    let mut exhausted = false;
    let mut cycle = 0u64;
    let mut last_change = 0u64;
    let mut state_sum = 0u32;
    // A done lane stays in lockstep until it hands off its last symbol.
    let mut pending = (1u32 << count) - 1;
    let mut payload_mask = 0u32;
    // Lanes whose fragment bytes are all taken while symbols still come out
    // of the state. In retail chunks a few lanes are here on most clocks, so
    // the burst carries them too.
    let mut drain_mask = 0u32;
    let mut needs = 0u32;
    let mut full = 0u32;
    let stalled_error = |exhausted: bool| if exhausted { Error::Truncated } else { Error::Stalled };

    loop {
        // The burst. A clock is plain (no lane changes state or finishes in
        // it) when every pending lane is in PAYLOAD or DRAIN, has at least 2
        // symbols left and will not end its fragment: a PAYLOAD lane ends it
        // by taking its last byte, a DRAIN lane by reaching 2^24 or below.
        // The step is the same for both (a lane takes no byte above 2^24).
        // Whether the next clock stays plain depends on the data, so each
        // lane says so after its step, and the burst stops after the clock
        // where one cannot go on; the general path makes the transition.
        if pending != 0 && (payload_mask | drain_mask) & pending == pending {
            let mut min_left = u32::MAX;
            for i in lanes_in(pending) {
                let lane = &lanes[i];
                min_left = min_left.min(if lane.plain_next(drain_mask >> i & 1 != 0) { lane.output_left } else { 0 });
            }
            // Every clock of the burst has a whole feed window available, so
            // the input cannot run out inside it.
            let burst = (min_left.saturating_sub(1) as usize).min((len - pos) / FEED_WINDOW);
            if burst > 0 {
                let mut stop = false;
                for _ in 0..burst {
                    let blocked = full & slots;
                    let mut requests = needs & !blocked;
                    let window = &data[pos..pos + FEED_WINDOW];
                    let mut fed = 0usize;
                    while requests != 0 && fed < FEED_WINDOW {
                        let i = requests.trailing_zeros() as usize;
                        requests &= requests - 1;
                        lanes[i].input = window[fed];
                        fed += 1;
                    }
                    pos += fed;
                    let stalled = blocked | requests;
                    let run = pending & !stalled;
                    let pushes = full & run;
                    slots |= pushes;
                    needs &= stalled;
                    full &= stalled;
                    for i in lanes_in(run) {
                        let lane = &mut lanes[i];
                        let lookup = lane.lookup.ok_or(Error::MissingModel)?;
                        let take = lane.p1 < LOWER;
                        let x = if take {
                            lane.input_left -= 1;
                            needs |= 1 << i;
                            lane.p1 << 8 | u32::from(lane.input)
                        } else {
                            lane.p1
                        };
                        if x > LOWER {
                            let (symbol, freq, start) = lookup.entry(x);
                            symbols[lane.out] = symbol;
                            lane.out += 1;
                            lane.output_left -= 1;
                            lane.p1 = freq.wrapping_mul(x >> 16).wrapping_add(x & 0xffff).wrapping_sub(start);
                            full |= 1 << i;
                        } else {
                            lane.p1 = x;
                        }
                        stop |= !lane.plain_next(drain_mask >> i & 1 != 0);
                    }
                    if slots & pending == pending {
                        slots = 0;
                    }
                    cycle += 1;
                    if fed != 0 || pushes != 0 {
                        last_change = cycle;
                    } else if cycle - last_change > PATIENCE {
                        return Err(stalled_error(exhausted));
                    }
                    if stop {
                        break;
                    }
                }
                for i in lanes_in(pending) {
                    let bit = 1 << i;
                    // A DRAIN lane asks for no byte and keeps its buffer flag.
                    if payload_mask & bit != 0 {
                        lanes[i].input_full = needs & bit == 0;
                    }
                    lanes[i].symbol_full = full & bit != 0;
                }
                continue;
            }
        }

        // Phase 0. The low lanes win the feeder. An unserved request or an
        // occupied output slot holds the whole lane for a clock.
        let pos_before = pos;
        let prev_state_sum = state_sum;
        let blocked = full & slots;
        let mut requests = needs & !blocked;
        let end = (pos + FEED_WINDOW).min(len);
        while requests != 0 && pos < end {
            let i = requests.trailing_zeros() as usize;
            requests &= requests - 1;
            lanes[i].input = data[pos];
            lanes[i].input_full = true;
            pos += 1;
        }
        // `lanes::decode` asks the source for one more byte, and so learns
        // the input is spent, only while the window has room.
        exhausted |= requests != 0 && pos == len && pos - pos_before < FEED_WINDOW;
        let stalled = blocked | requests;
        let pushes = full & !stalled;
        slots |= pushes;
        // Phase 1. Stalled lanes keep both buffer flags; the others have
        // handed off their old symbol and set the flags for the next clock.
        needs &= stalled;
        full &= stalled;
        for i in lanes_in(pending & !stalled) {
            let lane = &mut lanes[i];
            let old_state = lane.state;
            match old_state {
                PAYLOAD => {
                    // A PAYLOAD lane that is not stalled holds a byte.
                    let take = lane.p1 < LOWER;
                    let x = step::<PREFIX>(lane, take, &mut symbols)?;
                    full |= u32::from(lane.symbol_full) << i;
                    if lane.input_left != 0 {
                        needs |= u32::from(take) << i;
                        continue;
                    }
                    transition::<PREFIX>(lane, x);
                    payload_mask &= !(1 << i);
                    if lane.state == DRAIN {
                        drain_mask |= 1 << i;
                    }
                }
                DRAIN => {
                    let x = step::<PREFIX>(lane, false, &mut symbols)?;
                    full |= u32::from(lane.symbol_full) << i;
                    if x > LOWER {
                        continue;
                    }
                    transition::<PREFIX>(lane, x);
                    drain_mask &= !(1 << i);
                }
                _ => {
                    lane.symbol_full = false;
                    header(lane, models, target)?;
                    if lane.state == PAYLOAD {
                        payload_mask |= 1 << i;
                    }
                }
            }
            state_sum = state_sum - u32::from(old_state) + u32::from(lane.state);
            if lane.done && !lane.symbol_full {
                pending &= !(1 << i);
            }
            needs |= u32::from(lane.wants_byte()) << i;
        }
        if slots & pending == pending {
            slots = 0;
        }
        cycle += 1;
        if PREFIX && lanes[0].out == per_lane && lanes.iter().all(|lane| lane.started && lane.output_left == 0) {
            return Ok(Symbols { per_lane, symbols, consumed: pos });
        }
        if pending == 0 {
            if lanes.iter().any(|l| !matches!(l.end_state, LOWER | 0x1_0000 | 0x100)) {
                return Err(Error::EndState);
            }
            return Ok(Symbols { per_lane, symbols, consumed: pos });
        }
        if cycle == 1 || pos != pos_before || pushes != 0 || state_sum != prev_state_sum {
            last_change = cycle;
        } else if cycle - last_change > PATIENCE {
            return Err(stalled_error(exhausted));
        }
    }
}

/// Phase 1 of a lane in IDLE or a header state.
#[cold]
fn header<'m>(lane: &mut Lane<'m>, models: &'m Models, target: u32) -> Result<(), Error> {
    match lane.state {
        IDLE if !lane.started => {
            lane.started = true;
            lane.state = HEADER0;
            lane.output_left = target;
            lane.p1 = 0;
        }
        HEADER0 if lane.input_full => {
            let b = lane.input;
            lane.input_full = false;
            lane.input_left = 0;
            lane.state = HEADER1;
            lane.index = b & 15;
            lane.long_header = b & 0x20 != 0;
            lane.reset = b & 0x10 != 0;
            // The Verilog narrows in 4 bits and clamps to 9; above 8 is invalid.
            let narrowed = lane.alphabet.wrapping_sub(b >> 6) & 15;
            if narrowed > 8 {
                return Err(Error::BadAlphabet);
            }
            lane.width = narrowed + 1;
        }
        HEADER1 if lane.input_full => {
            lane.input_full = false;
            lane.lookup = Some(models.get(lane.width, lane.index).ok_or(Error::MissingModel)?.lookup());
            if lane.long_header {
                lane.input_left = u32::from(lane.input);
                lane.state = HEADER2;
            } else {
                lane.input_left = u32::from(lane.input) + 1;
                lane.state = PAYLOAD;
            }
        }
        HEADER2 if lane.input_full => {
            lane.input_full = false;
            lane.input_left = (u32::from(lane.input) << 8 | (lane.input_left & 0xff)) + 257;
            lane.state = PAYLOAD;
        }
        _ => {}
    }
    Ok(())
}

/// One clock of a PAYLOAD or DRAIN lane: takes the buffered byte if `take`,
/// decodes a symbol while the state is above 2^24 and symbols are left, and
/// returns the state before the decode.
#[inline(always)]
fn step<const PREFIX: bool>(lane: &mut Lane, take: bool, symbols: &mut [u16]) -> Result<u32, Error> {
    let lookup = lane.lookup.ok_or(Error::MissingModel)?;
    let x = if take { lane.p1 << 8 | u32::from(lane.input) } else { lane.p1 };
    lane.input_full &= !take;
    lane.input_left -= u32::from(take);
    lane.symbol_full = x > LOWER && (PREFIX || lane.output_left != 0);
    lane.p1 = x;
    if lane.symbol_full {
        let (symbol, freq, start) = lookup.entry(x);
        // A lane can be ahead of its peers. Keep consuming its interleaved
        // input until all lanes reach the requested prefix.
        if !PREFIX || lane.output_left != 0 {
            symbols[lane.out] = symbol;
            lane.out += 1;
            lane.output_left -= 1;
        }
        // `lanes::decode` advances the state when it hands the symbol over;
        // a stall freezes the lane until then, so advancing now is the same.
        lane.p1 = freq.wrapping_mul(x >> 16).wrapping_add(x & 0xffff).wrapping_sub(start);
    }
    Ok(x)
}

/// The end of a fragment's input (PAYLOAD) or of its draining (DRAIN).
#[cold]
fn transition<const PREFIX: bool>(lane: &mut Lane, x: u32) {
    if !PREFIX && lane.output_left == 0 {
        lane.done = true;
        lane.state = IDLE;
        lane.end_state = lane.p1;
    } else if lane.state == PAYLOAD && x != LOWER {
        lane.state = DRAIN;
    } else {
        lane.state = HEADER0;
        if lane.reset {
            lane.p1 = 0;
        }
    }
}

#[cfg(test)]
#[path = "tests/lanes_fast.rs"]
mod tests;
