//! Convert the guest's mapping units to the native queue's 64 KiB tiles.
use super::{PAGE, PageRange};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use windows::core::HRESULT;

type Result<T> = core::result::Result<T, HRESULT>;

#[derive(Clone, Copy)]
pub(super) struct PageSize(u32);

/// The source page indices cycle through one block. An incrementing range
/// consists of a single block covering its entire length.
pub(super) struct TileRange {
    pub(super) first: Option<u32>,
    block: u32,
    count: u32,
}

impl TileRange {
    pub(super) fn sources(&self) -> impl ExactSizeIterator<Item = Option<u32>> {
        (0..self.count).map(|offset| self.first.map(|first| first + offset % self.block))
    }
}

impl PageSize {
    pub(super) fn from_flags(flags: u32) -> Result<Self> {
        const NO_HAZARD: u32 = 1;
        const TWO_MEGABYTES: u32 = 2;
        if flags & !(NO_HAZARD | TWO_MEGABYTES) != 0 {
            return Err(E_NOTIMPL);
        }
        Ok(Self(if flags & TWO_MEGABYTES != 0 { 32 } else { 1 }))
    }

    pub(super) fn pool_pages(self, source: u64, pages: u32) -> Result<u32> {
        let pages = pages.checked_mul(self.0).ok_or(E_INVALIDARG)?;
        if !source.is_multiple_of(u64::from(self.0) * PAGE) {
            return Err(E_INVALIDARG);
        }
        source.checked_add(u64::from(pages) * PAGE).ok_or(E_INVALIDARG)?;
        Ok(pages)
    }

    /// Normalize in memory proportional to the caller's range count. The tile
    /// indices are visited only after checking the entire destination extent.
    pub(super) fn plan(
        self,
        destination: u64,
        ranges: &[PageRange],
        source: u64,
        pages: u32,
    ) -> Result<(Vec<TileRange>, u64)> {
        if destination == 0 || !destination.is_multiple_of(u64::from(self.0) * PAGE) {
            return Err(E_INVALIDARG);
        }
        let mut planned = Vec::new();
        planned.try_reserve_exact(ranges.len()).map_err(|_| E_OUTOFMEMORY)?;
        let mut end = destination;
        for range in ranges {
            if range.kind == 3 {
                // Ignored ranges consume no destination pages.
                continue;
            }
            let count = range.count.checked_mul(self.0).ok_or(E_INVALIDARG)?;
            let block = match range.kind {
                0 => count,
                1 => self.0,
                2 => 0,
                _ => return Err(E_INVALIDARG),
            };
            let first = if range.kind == 2 {
                None
            } else {
                let first = range.source.checked_mul(self.0).ok_or(E_INVALIDARG)?;
                if source == 0 || pages == 0 || first.checked_add(block).is_none_or(|last| last > pages) {
                    return Err(E_INVALIDARG);
                }
                Some(first)
            };
            end = end.checked_add(u64::from(count) * PAGE).ok_or(E_INVALIDARG)?;
            if count > 0 {
                planned.push(TileRange { first, block, count });
            }
        }
        let pool_end = source.checked_add(u64::from(pages) * PAGE).ok_or(E_INVALIDARG)?;
        if destination < end && destination < pool_end && source < end {
            return Err(E_INVALIDARG);
        }
        Ok((planned, end))
    }
}

#[cfg(test)]
#[path = "../../tests/commands/page_mapping_ranges.rs"]
mod tests;
