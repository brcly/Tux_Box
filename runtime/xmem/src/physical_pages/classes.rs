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

#[cfg(test)]
#[path = "../tests/memory_classes.rs"]
mod tests;
