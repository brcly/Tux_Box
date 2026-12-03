//! The heap slots a translated program stored images through.
//!
//! A program that picks its image store's view from the resource heap at run
//! time can write any texture with a view there; nothing in the program says
//! which. When the root the runtime translates it against ends with a root
//! UAV at `u0, space32766`, the translation sets one bit per guest heap slot
//! it stores through in that buffer. The runtime then publishes only the
//! textures at those slots instead of every writable texture in the heap.
//!
//! Bit 0 means a store whose slot the translation could not name: the
//! runtime must treat every writable view as written. Slot `n` is bit `n + 1`.
//!
//! The same buffer has a second half, at [`READS`], laid out the same way,
//! for the image views the program takes from the heap to read. These bits
//! name the host heap index the view was taken at, the one the index map
//! gives, which the program always has, rather than the guest slot: bit 0
//! only for an index past [`SLOTS`]. With it the runtime can keep resident
//! only the textures a bindless program actually reads.

/// Register and space of the bitmap.
pub const REGISTER: u32 = 0;
/// Register space of the bitmap.
pub const SPACE: u32 = 32766;
/// Bits in the bitmap: the unknown bit and one per slot below `SLOTS`. A
/// store through a higher slot sets the unknown bit, so a root UAV, which has
/// no bounds, is never written past this size.
pub const BITS: u32 = 1 << 20;
/// Descriptor slots the bitmap names one by one.
pub const SLOTS: u32 = BITS - 1;
/// Bytes of one half of the bitmap.
pub const BYTES: u64 = BITS as u64 / 8;
/// Where the read half starts.
pub const READS: u64 = BYTES;
/// Bytes the runtime gives the bitmap: the write half and the read half.
pub const TOTAL: u64 = 2 * BYTES;

/// What a bitmap records: whether a slot was unknown, and the slots stored
/// through, in ascending order.
#[must_use]
pub fn decode(words: &[u32]) -> (bool, Vec<u32>) {
    let unknown = words.first().is_some_and(|word| word & 1 != 0);
    let mut slots = Vec::new();
    for (index, &word) in (0u32..).zip(words) {
        let mut bits = if index == 0 { word & !1 } else { word };
        while bits != 0 {
            let bit = index * 32 + bits.trailing_zeros();
            slots.push(bit - 1);
            bits &= bits - 1;
        }
    }
    (unknown, slots)
}

#[cfg(test)]
#[path = "tests/heap_writes.rs"]
mod tests;
