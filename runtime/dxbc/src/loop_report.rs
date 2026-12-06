//! How far a translated program's loops ran (`TUXBOX_LOOP_REPORT=1`).
//!
//! Every translated loop carries a guard (`loop_guard` in the translator), so
//! a loop whose trip count comes from wrong memory runs to the guard instead
//! of hanging the device, but only slowly. To see which loops do, the runtime
//! appends a root UAV at `u1, space32766` to a compute root that already takes
//! the heap write bitmap, pointing at a region after the bitmap's two halves.
//! A translation against such a root reports each loop's rounds there.
//!
//! The region is a hash table of [`ENTRIES`] entries of [`ENTRY_WORDS`] words:
//! a [`key`] naming the program and the loop site, then [`BUCKETS`] counters.
//! Counter `k` counts the loop entries that reached `2^k` rounds, so counter 0
//! counts entries and counter 16 those that reached the 65,536-round guard.
//! A site that found the table full adds to the word at [`LOST`].

/// Register of the report's root UAV.
pub const REGISTER: u32 = 1;
/// Register space of the report's root UAV.
pub const SPACE: u32 = 32766;
/// Entries in the table.
pub const ENTRIES: usize = 1024;
/// Power-of-two round counters per entry: 1 to 65,536 rounds.
pub const BUCKETS: usize = 17;
/// Words per entry: the key, then the counters.
pub const ENTRY_WORDS: usize = 1 + BUCKETS;
/// Byte offset of the count of reports that found the table full.
pub const LOST: u64 = (ENTRIES * ENTRY_WORDS * 4) as u64;
/// Bytes of the region, rounded up to 16.
pub const BYTES: u64 = (LOST + 4).div_ceil(16) * 16;
/// Where the region starts in the heap write bitmap's buffer.
pub const OFFSET: u64 = crate::heap_writes::TOTAL;

/// A loop site of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Site {
    /// The first 20 bits of the program's request digest ([`program_id`]).
    pub program: u32,
    /// The loop as the translation numbers it: `tb_gN` in a structured loop,
    /// the back edge's `tb_cN`, or the block a dispatcher pass restarts at.
    pub site: u32,
}

impl Site {
    /// The site a table key names.
    #[must_use]
    pub fn of(key: u32) -> Self {
        Self { program: key >> 12, site: key & 0xfff }
    }
}

/// The table key of `site` in `program`: 20 bits of program, 12 of site.
#[must_use]
pub fn key(program: u32, site: u32) -> u32 {
    ((program & 0xf_ffff) << 12) | (site & 0xfff)
}

/// A program's report name: the first five hex digits of its request digest,
/// so it matches the request and cache file names.
#[must_use]
pub fn program_id(digest: &str) -> Option<u32> {
    u32::from_str_radix(digest.get(..5)?, 16).ok()
}

/// The sites in a readback of the region with their counters, and how many
/// reports found the table full.
#[must_use]
pub fn decode(words: &[u32]) -> (Vec<(Site, [u32; BUCKETS])>, u32) {
    let sites = words
        .chunks_exact(ENTRY_WORDS)
        .take(ENTRIES)
        .filter(|entry| entry[0] != 0)
        .map(|entry| {
            let mut buckets = [0; BUCKETS];
            buckets.copy_from_slice(&entry[1..]);
            (Site::of(entry[0]), buckets)
        })
        .collect();
    let lost = usize::try_from(LOST / 4).ok().and_then(|at| words.get(at)).copied().unwrap_or(0);
    (sites, lost)
}

/// Whether console `shader` has a program with a backward branch: a loop.
#[cfg(feature = "native-bindings")]
#[must_use]
pub fn has_loop(shader: &[u8]) -> bool {
    crate::float64::any_program(shader, isa_has_loop)
}

/// Whether the instruction stream `isa` branches backward.
#[cfg(feature = "native-bindings")]
#[must_use]
pub fn isa_has_loop(isa: &[u8]) -> bool {
    crate::rdna2::instructions(isa).any(|op| {
        (op.mnemonic == "s_branch" || op.mnemonic.starts_with("s_cbranch_"))
            // A negative simm16: bit 15 of the branch word.
            && op.raw.first().is_some_and(|&word| word & 0x8000 != 0)
    })
}

#[cfg(test)]
#[path = "tests/loop_report.rs"]
mod tests;
