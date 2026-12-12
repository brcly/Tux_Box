//! A digest of one mip's guest bytes, kept to notice that the title changed them.
//!
//! The provider used to keep an exact copy of every placed texture for this
//! comparison, which is as much memory again as the textures themselves.
//!
//! Each 4 KiB chunk is digested on its own and the chunks' lanes are folded
//! in order, so the GPU can digest a mip it just published a chunk per thread
//! group and read back only the chunks' lanes (`queue_copies::into_title`).

const SEEDS: [u64; 4] = [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344, 0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89];
const FIRST: u64 = 0x9e37_79b1_85eb_ca87;
const SECOND: u64 = 0xc2b2_ae3d_27d4_eb4f;
// The guarded digest reads the multipliers from memory.
pub(super) static FIRST_WORD: u64 = FIRST;
pub(super) static SECOND_WORD: u64 = SECOND;

/// Bytes digested before their lanes are folded into the digest.
pub(in crate::device) const CHUNK: usize = 4096;

/// Four independent 64-bit lanes and the length. Each step is invertible in its
/// lane and in its input word, and so is each fold in its chunk's lane, so
/// changing any one word always changes the result. Other collisions need a
/// chance match of 64 bits or more.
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

    /// The digest of `bytes` bytes whose chunks, in order, have `chunks` as
    /// their lanes ([`chunk_lanes`]).
    pub(in crate::device) fn from_chunks(chunks: &[[u64; 4]], bytes: usize) -> Self {
        let mut lanes = SEEDS;
        for chunk in chunks {
            fold(&mut lanes, chunk);
        }
        Self { lanes, bytes }
    }
}

fn fold(into: &mut [u64; 4], chunk: &[u64; 4]) {
    for (lane, word) in into.iter_mut().zip(chunk) {
        *lane = round(*lane, *word);
    }
}

/// The lanes of one chunk of at most `CHUNK` bytes, its last block padded
/// with zeros, as the GPU computes them.
#[cfg(test)]
pub(in crate::device) fn chunk_lanes(bytes: &[u8]) -> [u64; 4] {
    assert!(bytes.len() <= CHUNK);
    let mut lanes = SEEDS;
    let (blocks, tail) = bytes.as_chunks::<32>();
    for block in blocks {
        Hasher::mix(&mut lanes, block);
    }
    if !tail.is_empty() {
        let mut last = [0u8; 32];
        last[..tail.len()].copy_from_slice(tail);
        Hasher::mix(&mut lanes, &last);
    }
    lanes
}

/// Builds the same digest as [`Digest::of`] from pieces, so that a mip which
/// spans several host runs is digested where it lies, without joining it.
pub(in crate::device) struct Hasher {
    /// The current chunk's lanes.
    lanes: [u64; 4],
    /// The lanes of the chunks before it, folded.
    folded: [u64; 4],
    bytes: usize,
    /// Bytes mixed into lanes, in whole blocks.
    mixed: usize,
    pending: [u8; 32],
}

impl Hasher {
    pub(in crate::device) fn new() -> Self {
        Self { lanes: SEEDS, folded: SEEDS, bytes: 0, mixed: 0, pending: [0; 32] }
    }

    /// Mixes one block into the chunk, and folds the chunk once it is whole.
    fn block(&mut self, block: &[u8; 32]) {
        Self::mix(&mut self.lanes, block);
        self.mixed += 32;
        if self.mixed.is_multiple_of(CHUNK) {
            self.fold_chunk();
        }
    }

    fn fold_chunk(&mut self) {
        fold(&mut self.folded, &self.lanes);
        self.lanes = SEEDS;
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
            let block = self.pending;
            self.block(&block);
        }
        let (blocks, tail) = bytes.as_chunks::<32>();
        for block in blocks {
            self.block(block);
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
        // The head left no pending bytes: whole blocks follow, a chunk at a time.
        let mut blocks = (bytes - done) / 32;
        while blocks != 0 {
            let run = blocks.min((CHUNK - self.mixed % CHUNK) / 32);
            // SAFETY: as above, for these whole blocks.
            if !unsafe { super::guarded_digest::mix(&mut self.lanes, source.wrapping_add(done), run) } {
                return false;
            }
            self.bytes += run * 32;
            self.mixed += run * 32;
            done += run * 32;
            blocks -= run;
            if self.mixed.is_multiple_of(CHUNK) {
                self.fold_chunk();
            }
        }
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
            let block = self.pending;
            self.block(&block);
        }
        // A last chunk short of `CHUNK` bytes.
        if !self.mixed.is_multiple_of(CHUNK) {
            self.fold_chunk();
        }
        Digest { lanes: self.folded, bytes: self.bytes }
    }
}
