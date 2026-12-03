//! LLVM's bitstream: fields of any width packed little-endian into 32-bit
//! words, nested blocks whose length is patched in when they close, and
//! records. Records are written unabbreviated: a code and its operands as
//! 6-bit variable-width numbers, which every reader accepts.

/// Abbreviation IDs every stream defines.
const END_BLOCK: u64 = 0;
const ENTER_SUBBLOCK: u64 = 1;
const UNABBREV_RECORD: u64 = 3;

/// An open block: where its length word is, and the abbreviation width of
/// the block around it.
struct Open {
    length_word: usize,
    outer_width: u32,
}

pub(crate) struct Writer {
    words: Vec<u32>,
    /// Bits of the word being filled.
    current: u64,
    used: u32,
    /// The abbreviation ID width of the block being written.
    width: u32,
    blocks: Vec<Open>,
}

impl Writer {
    /// A stream whose top level uses 2-bit abbreviation IDs, as LLVM's does.
    pub(crate) fn new() -> Self {
        Self { words: Vec::new(), current: 0, used: 0, width: 2, blocks: Vec::new() }
    }

    /// Append the low `bits` bits of `value`.
    pub(crate) fn fixed(&mut self, value: u64, bits: u32) {
        debug_assert!(bits <= 64 && (bits == 64 || value >> bits == 0), "{value:#x} does not fit {bits} bits");
        let mut value = value;
        let mut bits = bits;
        while bits > 0 {
            let take = bits.min(32 - self.used);
            let part = value & ((1u64 << take) - 1);
            self.current |= part << self.used;
            self.used += take;
            value = if take == 64 { 0 } else { value >> take };
            bits -= take;
            if self.used == 32 {
                self.words.push(u32::try_from(self.current & 0xffff_ffff).expect("one word"));
                self.current = 0;
                self.used = 0;
            }
        }
    }

    /// Append `value` in chunks of `bits - 1` bits, each with a continuation bit.
    pub(crate) fn vbr(&mut self, value: u64, bits: u32) {
        let payload = bits - 1;
        let mut value = value;
        loop {
            let chunk = value & ((1u64 << payload) - 1);
            value >>= payload;
            if value == 0 {
                self.fixed(chunk, bits);
                return;
            }
            self.fixed(chunk | (1u64 << payload), bits);
        }
    }

    /// Pad with zero bits to the next 32-bit boundary.
    fn align(&mut self) {
        if self.used > 0 {
            self.fixed(0, 32 - self.used);
        }
    }

    /// Open block `id`, whose own abbreviation IDs are `width` bits wide.
    pub(crate) fn enter(&mut self, id: u32, width: u32) {
        self.fixed(ENTER_SUBBLOCK, self.width);
        self.vbr(u64::from(id), 8);
        self.vbr(u64::from(width), 4);
        self.align();
        let length_word = self.words.len();
        self.fixed(0, 32);
        self.blocks.push(Open { length_word, outer_width: self.width });
        self.width = width;
    }

    /// Close the innermost block and patch its length, in words after the length word.
    pub(crate) fn exit(&mut self) {
        let open = self.blocks.pop().expect("a block to close");
        self.fixed(END_BLOCK, self.width);
        self.align();
        let length = self.words.len() - open.length_word - 1;
        self.words[open.length_word] = u32::try_from(length).expect("a block under 16 GiB");
        self.width = open.outer_width;
    }

    /// One unabbreviated record.
    pub(crate) fn record(&mut self, code: u32, operands: &[u64]) {
        self.fixed(UNABBREV_RECORD, self.width);
        self.vbr(u64::from(code), 6);
        self.vbr(operands.len() as u64, 6);
        for &operand in operands {
            self.vbr(operand, 6);
        }
    }

    /// The finished stream, as bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        assert!(self.blocks.is_empty(), "every block is closed");
        self.align();
        self.words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

/// A signed value as LLVM writes it: the magnitude shifted left, the sign in bit 0.
pub(crate) fn signed(value: i64) -> u64 {
    if value >= 0 { value.cast_unsigned() << 1 } else { (value.unsigned_abs() << 1) | 1 }
}

/// Text as one operand per byte.
pub(crate) fn chars(text: &str) -> impl Iterator<Item = u64> + '_ {
    text.bytes().map(u64::from)
}

#[cfg(test)]
#[path = "tests/bitstream.rs"]
mod tests;
