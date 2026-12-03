//! A digest of one mip's guest bytes, kept to notice that the title changed them.
//!
//! The provider used to keep an exact copy of every placed texture for this
//! comparison, which is as much memory again as the textures themselves.

const SEEDS: [u64; 4] = [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344, 0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89];
const FIRST: u64 = 0x9e37_79b1_85eb_ca87;
const SECOND: u64 = 0xc2b2_ae3d_27d4_eb4f;
// The guarded digest reads the multipliers from memory.
pub(super) static FIRST_WORD: u64 = FIRST;
pub(super) static SECOND_WORD: u64 = SECOND;

/// Four independent 64-bit lanes and the length. Each step is invertible in its
/// lane and in its input word, so changing any one word always changes the
/// result. Other collisions need a chance match of 64 bits or more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device) struct Digest {
    lanes: [u64; 4],
    bytes: usize,
}

fn round(lane: u64, word: u64) -> u64 {
    lane.wrapping_add(word.wrapping_mul(SECOND)).rotate_left(31).wrapping_mul(FIRST)
}

impl Digest {
    pub(in crate::device) fn of(bytes: &[u8]) -> Self {
        let mut hasher = Hasher::new();
        hasher.update(bytes);
        hasher.finish()
    }
}

/// Builds the same digest as [`Digest::of`] from pieces, so that a mip which
/// spans several host runs is digested where it lies, without joining it.
pub(in crate::device) struct Hasher {
    lanes: [u64; 4],
    bytes: usize,
    pending: [u8; 32],
}

impl Hasher {
    pub(in crate::device) fn new() -> Self {
        Self { lanes: SEEDS, bytes: 0, pending: [0; 32] }
    }

    fn mix(lanes: &mut [u64; 4], block: &[u8; 32]) {
        for (lane, word) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = round(*lane, u64::from_le_bytes(*word));
        }
    }

    pub(in crate::device) fn update(&mut self, mut bytes: &[u8]) {
        let filled = self.bytes % 32;
        self.bytes += bytes.len();
        if filled != 0 {
            let take = bytes.len().min(32 - filled);
            self.pending[filled..filled + take].copy_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if filled + take < 32 {
                return;
            }
            Self::mix(&mut self.lanes, &self.pending);
        }
        let (blocks, tail) = bytes.as_chunks::<32>();
        for block in blocks {
            Self::mix(&mut self.lanes, block);
        }
        self.pending[..tail.len()].copy_from_slice(tail);
    }

    /// Adds `bytes` guest bytes at `source`, which the title may unmap or
    /// protect meanwhile. False when a page could not be read; the hasher is
    /// then of no further use.
    ///
    /// # Safety
    /// The guarded-copy handler must be installed (`guarded_copy::available`).
    pub(in crate::device) unsafe fn update_guest(&mut self, source: *const u8, bytes: usize) -> bool {
        let mut done = (32 - self.bytes % 32) % 32;
        if done != 0 {
            done = done.min(bytes);
            let mut head = [0u8; 32];
            // SAFETY: `head` is ours; a fault on `source` is reported.
            if !unsafe { super::guarded_copy::read(&mut head[..done], source) } {
                return false;
            }
            self.update(&head[..done]);
        }
        let blocks = (bytes - done) / 32;
        // SAFETY: as above, for the whole blocks.
        if !unsafe { super::guarded_digest::mix(&mut self.lanes, source.wrapping_add(done), blocks) } {
            return false;
        }
        self.bytes += blocks * 32;
        done += blocks * 32;
        let tail = bytes - done;
        if tail != 0 {
            let mut last = [0u8; 32];
            // SAFETY: as above, for the tail.
            if !unsafe { super::guarded_copy::read(&mut last[..tail], source.wrapping_add(done)) } {
                return false;
            }
            self.update(&last[..tail]);
        }
        true
    }

    pub(in crate::device) fn finish(mut self) -> Digest {
        let filled = self.bytes % 32;
        if filled != 0 {
            // The tail is zero-padded to a whole block.
            self.pending[filled..].fill(0);
            Self::mix(&mut self.lanes, &self.pending);
        }
        Digest { lanes: self.lanes, bytes: self.bytes }
    }
}
