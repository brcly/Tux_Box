//! The rANS fragment decoder of Microsoft's public hardware sample
//! (github.com/microsoft/silicon-rans, `mdu_minirans.v`, MIT licence),
//! modelled in software from its description and its state machine. No code
//! or table of the sample is copied here: callers supply the models.
//!
//! A lane is a sequence of fragments. Each fragment has a 2 or 3 byte header
//! and then its payload bytes:
//!
//! - header byte 0: bits 7-6 narrow the alphabet by that many high bits for
//!   this fragment, bit 5 selects a 3-byte header, bit 4 resets the rANS state
//!   once this fragment is decoded, bits 3-0 choose one of 16 models;
//! - header byte 1 (and 2): the payload length, `byte1 + 1`, or with a 3-byte
//!   header `(byte2 << 8 | byte1) + 257`.
//!
//! The state is 32 bits, probabilities are 16 bits and input is consumed a
//! byte at a time while the state is below 2^24. A symbol is decoded only
//! while the state is above 2^24. A fragment's last payload byte leaves the
//! state at exactly 2^24 at the end of a stream, or at 2^16 or 2^8 when the
//! encoder dropped trailing zero bytes; otherwise the remaining symbols are
//! decoded without input until the state falls to 2^24 or below and the next
//! header is read with the state carried over.
//!
//! A model gives each symbol a frequency out of 65536. Symbols are grouped by
//! their highest set bit: segment 0 is symbol 0, segment `s` holds symbols
//! `2^(s-1) .. 2^s`, all with the segment's frequency. Symbol 0 starts at
//! cumulative frequency 1 with one less than its frequency, so a low state
//! word of 0 is never a symbol.

use std::sync::OnceLock;

/// Widest symbol the decoder produces.
pub const MAX_SYMBOL_BITS: u8 = 9;
const SEGMENTS: usize = MAX_SYMBOL_BITS as usize + 1;
pub(crate) const LOWER: u32 = 1 << 24;
const TOTAL: u32 = 1 << 16;

/// Why a rANS stream could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The model's frequencies are zero where used or do not total 65536.
    BadModel,
    /// The alphabet is wider than nine bits or narrowed below one bit.
    BadAlphabet,
    /// A fragment selects a model the caller did not supply.
    MissingModel,
    /// The input ended inside a header or a payload.
    Truncated,
    /// The state can neither take input nor give a symbol: corrupt input,
    /// or more symbols in the stream than requested.
    Stalled,
    /// A low state word of 0, which no encoder produces.
    BadState,
    /// A lane finished in a state other than 2^24, 2^16 or 2^8.
    EndState,
    /// Bytes other than zero padding follow the last byte the lanes read.
    TrailingData,
}

/// One probability model for an alphabet of `bits` bits.
#[derive(Debug, Clone)]
pub struct Model {
    bits: u8,
    base: [u32; SEGMENTS],
    freq: [u32; SEGMENTS],
    /// Built on first use by the fast lane decoder.
    lookup: OnceLock<Lookup>,
}

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        // The lookup follows from the rest and may not be built yet.
        self.bits == other.bits && self.base == other.base && self.freq == other.freq
    }
}

impl Eq for Model {}

/// A model's symbol for every low state word, and each symbol's interval:
/// what the fast lane decoder reads instead of searching the segments. The
/// layout is that of `DecodeTable` in bcpack-rs c23cf5c (src/rans.rs, MIT OR
/// Apache-2.0); the entries come from [`Model::symbol`] and
/// [`Model::interval`].
#[derive(Clone)]
pub(crate) struct Lookup {
    /// The low 8 bits of the symbol in each slot.
    low: Box<[u8; 1 << 16]>,
    /// Slots from here on hold symbols of 256 and up (9-bit models only).
    high: u32,
    /// `freq << 16 | start` of each symbol, as [`Model::interval`] gives them.
    interval: Box<[u32; 512]>,
}

impl std::fmt::Debug for Lookup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Lookup")
    }
}

impl Lookup {
    fn build(model: &Model) -> Lookup {
        let mut low: Box<[u8; 1 << 16]> =
            vec![0u8; 1 << 16].into_boxed_slice().try_into().expect("a boxed slice of 65536 bytes");
        for (slot, entry) in (0u32..).zip(low.iter_mut()) {
            *entry = model.symbol(slot, model.bits).to_le_bytes()[0];
        }
        let mut interval = Box::new([0u32; 512]);
        for (symbol, entry) in (0u16..).zip(interval.iter_mut()) {
            if let Some((start, freq)) = model.interval(symbol) {
                *entry = freq << 16 | start;
            }
        }
        let high = if model.bits == MAX_SYMBOL_BITS { model.base[SEGMENTS - 1] } else { TOTAL };
        Lookup { low, high, interval }
    }

    /// The symbol in the low word of `state`, with its frequency and start.
    #[inline(always)]
    pub(crate) fn entry(&self, state: u32) -> (u16, u32, u32) {
        let slot = state & (TOTAL - 1);
        let symbol = u16::from(self.low[slot as usize]) | u16::from(slot >= self.high) << 8;
        let packed = self.interval[usize::from(symbol)];
        (symbol, packed >> 16, packed & (TOTAL - 1))
    }
}

impl Model {
    /// `freq[s]` is the frequency of each symbol of segment `s`; a model for a
    /// `bits`-bit alphabet has `bits + 1` segments.
    ///
    /// # Errors
    ///
    /// [`Error::BadAlphabet`] when `freq` has fewer than 2 or more than `SEGMENTS` segments;
    /// [`Error::BadModel`] when a used frequency is zero (or below 2 for symbol 0) or the frequencies do not
    /// total 65536.
    ///
    /// # Panics
    ///
    /// Never: each `expect` converts a value the function has already bounded.
    pub fn new(freq: &[u16]) -> Result<Model, Error> {
        if freq.len() < 2 || freq.len() > SEGMENTS {
            return Err(Error::BadAlphabet);
        }
        let mut model = Model {
            bits: u8::try_from(freq.len() - 1).expect("below SEGMENTS (checked above)"),
            base: [0; SEGMENTS],
            freq: [0; SEGMENTS],
            lookup: OnceLock::new(),
        };
        let mut at = 0u32;
        for (s, &f) in freq.iter().enumerate() {
            // Symbol 0 needs a frequency of 2: one slot is given up.
            if f == 0 || (s == 0 && f < 2) {
                return Err(Error::BadModel);
            }
            model.base[s] = at;
            model.freq[s] = u32::from(f);
            at += u32::from(f) * segment_size(s);
        }
        if at != TOTAL {
            return Err(Error::BadModel);
        }
        Ok(model)
    }

    /// Width of the model's alphabet in bits.
    #[must_use]
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Cumulative start and frequency of `symbol`, as the decoder subtracts
    /// them: what an encoder must use.
    #[must_use]
    pub fn interval(&self, symbol: u16) -> Option<(u32, u32)> {
        let s = segment_of(symbol);
        if s > usize::from(self.bits) {
            return None;
        }
        let start = self.base[s] + self.freq[s] * (u32::from(symbol) - segment_start(s));
        Some(if start == 0 { (1, self.freq[s] - 1) } else { (start, self.freq[s]) })
    }

    /// Symbol whose slot holds the low state word `slot`, decoding at most
    /// `bits` bits.
    pub(crate) fn symbol(&self, slot: u32, bits: u8) -> u16 {
        let mut s = usize::from(bits);
        while s > 0 && slot < self.base[s] {
            s -= 1;
        }
        u16::try_from(segment_start(s) + (slot - self.base[s]) / self.freq[s]).expect("a symbol of at most 9 bits")
    }
}

impl Model {
    /// The table the fast lane decoder reads, built on first use.
    pub(crate) fn lookup(&self) -> &Lookup {
        self.lookup.get_or_init(|| Lookup::build(self))
    }

    /// The state after decoding `symbol` from `state`, as the hardware
    /// computes it (modulo 2^32).
    pub(crate) fn advance(&self, state: u32, symbol: u16) -> u32 {
        let (start, freq) = self.interval(symbol).unwrap_or((0, 0));
        freq.wrapping_mul(state >> 16).wrapping_add(state & (TOTAL - 1)).wrapping_sub(start)
    }
}

fn segment_size(s: usize) -> u32 {
    if s == 0 { 1 } else { 1 << (s - 1) }
}

fn segment_start(s: usize) -> u32 {
    if s == 0 { 0 } else { 1 << (s - 1) }
}

fn segment_of(symbol: u16) -> usize {
    (u16::BITS - symbol.leading_zeros()) as usize
}

/// The 16 models a fragment header chooses from, for each alphabet width.
#[derive(Debug, Clone, Default)]
pub struct Models {
    by_width: Vec<[Option<Model>; 16]>,
}

impl Models {
    /// Add `model` as model `index` for its alphabet width.
    pub fn insert(&mut self, index: u8, model: Model) {
        let bits = usize::from(model.bits);
        if self.by_width.len() <= bits {
            self.by_width.resize_with(bits + 1, Default::default);
        }
        self.by_width[bits][usize::from(index & 15)] = Some(model);
    }

    pub(crate) fn get(&self, bits: u8, index: u8) -> Option<&Model> {
        self.by_width.get(usize::from(bits))?.get(usize::from(index))?.as_ref()
    }
}

/// Decodes one lane: `out.len()` symbols of at most `bits` bits each, from
/// fragments read through `input`. Returns the bytes consumed.
///
/// # Errors
///
/// [`Error::BadAlphabet`] for a width above `bits`, [`Error::MissingModel`] when a fragment selects a model
/// not supplied, [`Error::Truncated`] when the input ends inside a fragment, and [`Error::Stalled`] or a
/// state error when the stream is corrupt.
pub fn decode(
    input: &mut impl Iterator<Item = u8>,
    bits: u8,
    models: &Models,
    out: &mut [u16],
) -> Result<usize, Error> {
    if !(1..=MAX_SYMBOL_BITS).contains(&bits) {
        return Err(Error::BadAlphabet);
    }
    let mut used = 0usize;
    let mut next = || {
        used += 1;
        input.next().ok_or(Error::Truncated)
    };
    let mut state = 0u32;
    let mut written = 0usize;
    while written < out.len() {
        let header = next()?;
        let narrow = header >> 6;
        let width = bits.checked_sub(narrow).filter(|&w| w >= 1).ok_or(Error::BadAlphabet)?;
        let model = models.get(width, header & 15).ok_or(Error::MissingModel)?;
        let low = usize::from(next()?);
        let mut remaining = if header & 0x20 != 0 { (usize::from(next()?) << 8 | low) + 257 } else { low + 1 };
        // Payload: one byte in while the state is low, one symbol out while
        // it is high, as the hardware's processing state does each cycle.
        while remaining > 0 {
            let fed = state < LOWER;
            if fed {
                state = state << 8 | u32::from(next()?);
                remaining -= 1;
            }
            if state > LOWER && written < out.len() {
                state = step(model, width, state, &mut out[written])?;
                written += 1;
            } else if !fed {
                return Err(Error::Stalled);
            }
        }
        // Drain: the payload is spent, decode what the state still holds.
        while state > LOWER {
            if written == out.len() {
                return Err(Error::Stalled);
            }
            state = step(model, width, state, &mut out[written])?;
            written += 1;
        }
        if header & 0x10 != 0 {
            state = 0;
        }
    }
    Ok(used)
}

fn step(model: &Model, bits: u8, state: u32, out: &mut u16) -> Result<u32, Error> {
    let slot = state & (TOTAL - 1);
    if slot == 0 {
        return Err(Error::BadState);
    }
    let symbol = model.symbol(slot, bits);
    let (start, freq) = model.interval(symbol).ok_or(Error::BadState)?;
    *out = symbol;
    Ok(freq * (state >> 16) + slot - start)
}

#[cfg(test)]
#[path = "tests/rans.rs"]
mod tests;
