//! Which of the console's two memory pools backs a guest range.
//!
//! A title gives every physical page allocation a bandwidth class: GPU-optimal
//! (the Series X's 10 GB fast pool) or standard. The provider places its own
//! GPU copies by it: images over standard pages need no space on the card.
use super::{PAGE, POOL};

/// A page of the range is GPU-optimal.
pub const OPTIMAL: u32 = 1;
/// A page of the range is standard bandwidth.
pub const STANDARD: u32 = 2;
/// A page of the range shows no physical page: plain or unmapped memory.
pub const OTHER: u32 = 4;

/// The classes of the 64 KiB pages under `address..address + bytes`, as
/// [`OPTIMAL`], [`STANDARD`] and [`OTHER`] bits. Zero for an empty range.
#[unsafe(export_name = "TuxBoxMemoryClasses")]
pub extern "system" fn memory_classes(address: u64, bytes: u64) -> u32 {
    let (Ok(address), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return OTHER };
    let Some(end) = address.checked_add(bytes) else { return OTHER };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut classes = 0;
    let mut at = address & !(PAGE - 1);
    while at < end {
        classes |= match pool.mappings.get(&at).and_then(|token| pool.pages.get(token)) {
            Some(page) if page.optimal => OPTIMAL,
            Some(_) => STANDARD,
            None => OTHER,
        };
        if classes == OPTIMAL | STANDARD | OTHER {
            break;
        }
        at += PAGE;
    }
    classes
}

/// How the title sees a physical page, for [`tally`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Seen {
    pub(super) optimal: bool,
    /// Addresses where the CPU sees the page.
    pub(super) cpu_views: usize,
    /// Every address that shows the page, CPU views and GPU-only ones.
    pub(super) aliases: usize,
    /// A GPU tile reads the page.
    pub(super) tiled: bool,
}

/// One bandwidth class's pages, by how the title sees them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Side {
    pub(super) pages: u64,
    /// Seen by the CPU at one address or more.
    pub(super) cpu_mapped: u64,
    /// Seen by the CPU at two addresses or more: one home in video memory
    /// cannot serve them.
    pub(super) cpu_aliased: u64,
    /// Also shown at an address only the GPU uses.
    pub(super) gpu_aliased: u64,
    pub(super) tiled: u64,
}

impl Side {
    fn words(self) -> [u64; 5] {
        [self.pages, self.cpu_mapped, self.cpu_aliased, self.gpu_aliased, self.tiled]
    }
}

/// The census of step 3e: optimal pages, then standard ones.
pub(super) fn tally(pages: impl IntoIterator<Item = Seen>) -> [Side; 2] {
    let mut sides = [Side::default(); 2];
    for seen in pages {
        let side = &mut sides[usize::from(!seen.optimal)];
        side.pages += 1;
        side.cpu_mapped += u64::from(seen.cpu_views >= 1);
        side.cpu_aliased += u64::from(seen.cpu_views >= 2);
        side.gpu_aliased += u64::from(seen.aliases > seen.cpu_views);
        side.tiled += u64::from(seen.tiled);
    }
    sides
}

/// The live census as ten counts: [`Side`]'s fields for optimal pages, then
/// for standard ones.
///
/// # Safety
///
/// `out` must be writable for ten `u64`s.
#[unsafe(export_name = "TuxBoxPageCensus")]
pub unsafe extern "system" fn census_export(out: *mut [u64; 10]) {
    let sides = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        tally(pool.pages.values().map(|page| Seen {
            optimal: page.optimal,
            cpu_views: page.cpu_views,
            aliases: page.aliases,
            tiled: page.tile_view.strong_count() > 0,
        }))
    };
    let [optimal, standard] = sides.map(Side::words);
    let mut words = [0; 10];
    words[..5].copy_from_slice(&optimal);
    words[5..].copy_from_slice(&standard);
    // SAFETY: the caller passes ten writable u64s (`# Safety`).
    unsafe { out.write_unaligned(words) };
}

#[cfg(test)]
#[path = "../tests/memory_classes.rs"]
mod tests;
