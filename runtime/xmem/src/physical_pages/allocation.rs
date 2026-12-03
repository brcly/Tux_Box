//! Allocate 64 KiB PFNs inside the title's physical memory classes.
use super::{CLUSTER, FLAGS, PAGE, POOL, Page, PageBacking, Pool, Section, available_memory, relinquished};
use crate::{partitions::TITLE_PAGE_STRIDE, title_memory};
use std::{ops::Range, sync::Arc};
use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY};

pub(super) const TAG: u64 = 0xffff_ff00_0000_0000;
const FIRST: u64 = CLUSTER as u64;

pub(super) fn bandwidth(flags: u64) -> Option<u64> {
    let selector = flags & 0x380;
    (flags & !(TAG | FLAGS | 0x380) == 0
        && matches!(flags & FLAGS, 0 | 0x2000_0000 | FLAGS)
        && matches!(selector, 0 | 0x80 | 0x180 | 0x280 | 0x380))
    .then_some(selector)
}

/// The layout export and allocation use the same boundary, in 4 KiB PFNs.
pub(crate) fn physical_bounds() -> [u64; 2] {
    let standard_pages = title_memory::standard_bandwidth_bytes() / PAGE as u64;
    [FIRST * TITLE_PAGE_STRIDE, (FIRST + standard_pages) * TITLE_PAGE_STRIDE]
}

pub(crate) fn mapped_tag(address: usize, end: usize) -> Option<(u64, usize)> {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let first = address & !(PAGE - 1);
    let tag_at = |at| pool.mappings.get(&at).and_then(|token| pool.pages.get(token)).map(|p| p.tag);
    let tag = tag_at(first)?;
    let next = (first..end).step_by(PAGE).skip(1).find(|&at| tag_at(at) != Some(tag)).unwrap_or(end);
    Some((tag, next))
}

impl Pool {
    pub(super) fn map_clusters(&mut self, at: usize, heads: &[u64]) -> Result<Vec<usize>, u32> {
        let pages = self.expand_clusters(heads)?;
        let size = CLUSTER * PAGE;
        let bytes = size * heads.len();
        if (at..at + bytes).step_by(size).all(|address| !self.mappings.contains_key(&address)) {
            return self.map(at, bytes, &pages);
        }
        let mut previous = Vec::new();
        previous.try_reserve_exact(heads.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for (i, &head) in heads.iter().enumerate() {
            let address = at + i * size;
            let old = self.mappings.get(&address).copied();
            if old != Some(head) && self.has_hold(address, address + size) {
                return Err(windows_sys::Win32::Foundation::ERROR_BUSY);
            }
            previous.push(old);
        }
        let mut invalidated = Vec::new();
        for (i, prior) in previous.iter().enumerate() {
            if *prior == Some(heads[i]) {
                continue;
            }
            let address = at + i * size;
            let change = (|| {
                if prior.is_some() {
                    self.unmap(address, size)?;
                }
                self.map(address, size, &pages[i * CLUSTER..(i + 1) * CLUSTER])
            })();
            match change {
                Ok(mut changed) => invalidated.append(&mut changed),
                Err(error) => {
                    for j in (0..=i).rev() {
                        let address = at + j * size;
                        let mapped = self.mappings.get(&address).copied();
                        if mapped != previous[j] {
                            if mapped.is_some() {
                                self.unmap(address, size)?;
                            }
                            if let Some(head) = previous[j] {
                                let restored = self.expand_clusters(&[head])?;
                                self.map(address, size, &restored)?;
                            }
                        }
                    }
                    return Err(error);
                }
            }
        }
        Ok(invalidated)
    }

    fn expand_clusters(&self, heads: &[u64]) -> Result<Vec<u64>, u32> {
        let mut pages = Vec::new();
        // map checked the byte extent at the guest's 2 MiB page size.
        pages.try_reserve_exact(heads.len() * CLUSTER).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for &first in heads {
            if !first.is_multiple_of(CLUSTER as u64 * TITLE_PAGE_STRIDE) {
                return Err(ERROR_INVALID_PARAMETER);
            }
            for i in 0..CLUSTER as u64 {
                let token = first + i * TITLE_PAGE_STRIDE;
                if !self.pages.get(&token).is_some_and(|p| p.clustered) {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                pages.push(token);
            }
        }
        Ok(pages)
    }

    /// Walk a class once, starting at its rotating cursor. A cluster can
    /// only use an aligned group whose 32 PFNs are all free.
    fn find_tokens(&self, range: Range<u64>, cursor: u64, group: usize, count: usize, found: &mut Vec<u64>) {
        let first = range.start.next_multiple_of(group as u64);
        let next = cursor.next_multiple_of(group as u64);
        let next = if (first..range.end).contains(&next) { next } else { first };
        for candidate in (next..range.end).step_by(group).chain((first..next).step_by(group)) {
            if found.len() == count {
                break;
            }
            let end = candidate + group as u64;
            if end <= range.end && (candidate..end).all(|p| !self.pages.contains_key(&(p * TITLE_PAGE_STRIDE))) {
                found.extend((candidate..end).map(|p| p * TITLE_PAGE_STRIDE));
            }
        }
    }

    pub(super) fn allocate(
        &mut self,
        count: usize,
        clustered: bool,
        bandwidth: u64,
        tag: u64,
    ) -> Result<Vec<u64>, u32> {
        let group = if clustered { CLUSTER } else { 1 };
        let state = title_memory::snapshot();
        let host =
            (available_memory()?.saturating_sub(relinquished()) / PAGE as u64).saturating_sub(self.pages.len() as u64);
        let total =
            usize::try_from((state.limit.saturating_sub(state.used) / PAGE as u64).min(host)).unwrap_or(usize::MAX);
        let count = count.min(total) / group * group;
        if count == 0 {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        let boundary = physical_bounds()[1] / TITLE_PAGE_STRIDE;
        let end = FIRST + state.limit / PAGE as u64;
        let classes = [FIRST..boundary, boundary..end];
        let split = title_memory::has_bandwidth_classes();
        let prefer_optimal = !split || !matches!(bandwidth, 0x80 | 0x180);
        let required = split && matches!(bandwidth, 0x80 | 0x280);
        let optimal_free = state.gpu_limit.saturating_sub(state.gpu_used);
        let standard_used = state.used.saturating_sub(state.gpu_used);
        let standard_free = (state.limit - state.gpu_limit).saturating_sub(standard_used);
        let mut found = Vec::new();
        found.try_reserve_exact(count).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for optimal in [prefer_optimal, !prefer_optimal] {
            let index = usize::from(optimal);
            let free = if !split {
                count
            } else {
                usize::try_from((if optimal { optimal_free } else { standard_free }) / PAGE as u64)
                    .unwrap_or(usize::MAX)
            };
            let wanted = count.min(found.len() + free / group * group);
            self.find_tokens(classes[index].clone(), self.next[index], group, wanted, &mut found);
            if required || found.len() == count || !split {
                break;
            }
        }
        if found.is_empty() {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        self.pages.try_reserve(found.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        let section = Arc::new(Section::new(found.len()));
        let mut optimal_bytes = 0;
        for (i, &token) in found.iter().enumerate() {
            let index = token / TITLE_PAGE_STRIDE;
            let optimal_range = index >= boundary;
            // Series S exposes one PFN range and ignores bandwidth selectors. It still
            // reports a smaller GPU-optimal budget in working-set statistics.
            let optimal = optimal_range && (split || optimal_bytes as u64 + PAGE as u64 <= optimal_free);
            if optimal {
                optimal_bytes += PAGE;
            }
            self.next[usize::from(optimal_range)] = index + 1;
            self.pages.insert(
                token,
                Page {
                    section: Arc::clone(&section),
                    offset: i as u64 * PAGE as u64,
                    tag,
                    clustered,
                    optimal,
                    tile_view: Default::default(),
                    mapped: false,
                    aliases: 0,
                    cpu_views: 0,
                    backing_is_cpu: false,
                    saved: Vec::new(),
                    has_section_data: false,
                    backing: PageBacking::Unbacked,
                },
            );
        }
        title_memory::charge(found.len() * PAGE);
        title_memory::charge_optimal(optimal_bytes);
        title_memory::add_pages(found.len());
        Ok(found)
    }
}
