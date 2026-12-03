//! Queue-ordered aliases of a registered, section-backed 64 KiB page pool.
use super::backing::DeferredKind;
use super::{PAGE, POOL, PageBacking, Pool, shared_pages};
use std::{collections::HashMap, ops::Range, slice};
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED,
};
use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS};

#[repr(C)]
pub(super) struct Batch {
    pub(super) destination: usize,
    pub(super) count: u32,
    pub(super) ranges: *const PageRange,
}

#[repr(C)]
pub(super) struct PageRange {
    pub(super) mode: u32,
    pub(super) source: u32,
    pub(super) count: u32,
}

const _: () = assert!(size_of::<Batch>() == 24 && size_of::<PageRange>() == 12);

/// # Safety
///
/// `pointer` must be null or point to `count` initialized values that stay valid and unchanged for `'a`.
unsafe fn array<'a, T>(pointer: *const T, count: u32) -> Result<&'a [T], u32> {
    if count == 0 {
        return Ok(&[]);
    }
    if pointer.is_null() || !pointer.is_aligned() {
        return Err(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: `pointer` is non-null and aligned (checked above) and holds `count` values that outlive
    // `'a` (`# Safety`): the queue owns the validated native arrays through this synchronous call.
    Ok(unsafe { slice::from_raw_parts(pointer, count as usize) })
}

#[derive(Clone, Copy)]
struct Change {
    at: usize,
    old: Option<u64>,
    new: Option<u64>,
}

impl Pool {
    fn apply_alias(&mut self, at: usize, token: Option<u64>) -> Result<(), u32> {
        let previous = self.mappings.get(&at).copied();
        if previous == token {
            return Ok(());
        }
        let in_private = self.private_span(at).is_some();
        if previous.is_some()
            && let Some(new_token) = token
            && in_private
            && !self.deferred_unmaps.contains_key(&at)
            && !self.has_hold(at, at + PAGE)
            && !matches!(self.pages[&new_token].backing, PageBacking::SharedSection)
        {
            // SAFETY: `at` is mapped and its token changes, so `plan_batch` found it a GPU alias: a committed
            // read-write private page that is never a page's backing (the pool invariants).
            unsafe { self.populate_page_bytes(new_token, at as *mut u8, true) }?;
            if let Some(prev_token) = previous {
                self.pages.get_mut(&prev_token).expect("previous mapping valid").aliases -= 1;
            }
            self.pages.get_mut(&new_token).expect("new token valid").aliases += 1;
            self.set_mapping(at, new_token);
            // A watch over `at` now names the new token's bytes.
            if let Some(prev_token) = previous {
                self.touch(prev_token);
            }
            self.mapped_at(at, new_token);
            return Ok(());
        }
        if previous.is_some() {
            if in_private {
                self.unmap_private_view_range(at, PAGE, false)?;
            } else {
                self.unmap_shared_page(at)?;
            }
        }
        // The view an unmapped page kept for a host import's hold still
        // shows that page here. The queue drained its GPU work before this
        // remap and retires the overlapping imports after it, so release the
        // view now; a section cannot map over it.
        if token.is_some()
            && matches!(self.deferred_unmaps.get(&at), Some(DeferredKind::SectionPlaceholder))
            && let Some((base, extent)) = self.aperture(at)
            && shared_pages::unmap(at).is_ok()
        {
            self.deferred_unmaps.remove(&at);
            self.release_aperture_pages(base, extent, 1);
        }
        if let Some(token) = token {
            let map = |pool: &mut Pool, token| {
                let mut ignored = Vec::new();
                let done = if matches!(pool.pages[&token].backing, PageBacking::SharedSection) {
                    // A section maps only over a plain reservation. A GPU alias
                    // slot that held private memory before is none, and an
                    // import of the alias resolves the token's backing anyway,
                    // so it takes a private copy like any other GPU alias.
                    pool.map_shared_page(at, token)? || pool.map_private_page(at, token, true, &mut ignored)?
                } else {
                    pool.map_private_page(at, token, true, &mut ignored)?
                };
                if done { Ok(()) } else { Err(ERROR_INVALID_ADDRESS) }
            };
            if let Err(error) = map(self, token) {
                if let Some(previous) = previous {
                    map(self, previous)?;
                }
                return Err(error);
            }
        }
        Ok(())
    }

    fn update_aliases(&mut self, updates: &[Change]) -> Result<(), u32> {
        self.gpu_aliases.try_reserve(updates.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        self.mappings.try_reserve(updates.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        let mut tokens = Vec::new();
        tokens.try_reserve(updates.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        let mut done = 0;
        let apply = (|| {
            while let Some(first) = updates.get(done) {
                // Batch contiguous fresh GPU aliases into a single private
                // placeholder allocation when none uses a SharedSection backing.
                if first.old.is_none() && first.new.is_some() {
                    tokens.clear();
                    let mut at = first.at;
                    let region = shared_pages::region(at)?;
                    let region_end = region.BaseAddress.addr() + region.RegionSize;
                    for entry in &updates[done..] {
                        if entry.old.is_some() || entry.at != at || at >= region_end {
                            break;
                        }
                        let Some(token) = entry.new else { break };
                        if matches!(self.pages[&token].backing, PageBacking::SharedSection) {
                            break;
                        }
                        tokens.push(token);
                        at += PAGE;
                    }
                    if tokens.len() > 1 && self.map_private_contiguous(first.at, &tokens, true, &mut Vec::new())? {
                        done += tokens.len();
                        continue;
                    }
                }
                self.apply_alias(first.at, first.new)?;
                done += 1;
            }
            Ok(())
        })();
        if let Err(error) = apply {
            for entry in updates[..done].iter().rev() {
                self.apply_alias(entry.at, entry.old)?;
            }
            return Err(error);
        }
        for entry in updates {
            if entry.new.is_some() {
                self.gpu_aliases.insert(entry.at);
            } else {
                self.gpu_aliases.remove(&entry.at);
            }
        }
        Ok(())
    }

    /// # Safety
    ///
    /// Each batch's `ranges` must be null or hold its `count` ranges, valid through this call.
    unsafe fn plan_batch(&self, batches: &[Batch], source: usize, pages: u32) -> Result<Vec<Change>, u32> {
        let source_end = source.checked_add(pages as usize * PAGE).ok_or(ERROR_INVALID_PARAMETER)?;
        let mut targets = HashMap::new();
        for batch in batches {
            let mut at = batch.destination;
            // SAFETY: `batch.ranges` holds `batch.count` ranges, valid through this call (`# Safety`).
            for range in unsafe { array(batch.ranges, batch.count)? } {
                if range.mode == 3 {
                    continue;
                } // This mode consumes no destination pages.
                if range.mode > 2 || at == 0 || !at.is_multiple_of(PAGE) {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                if range.count == 0 {
                    continue;
                }
                let bytes = range.count as usize * PAGE;
                let end = at.checked_add(bytes).ok_or(ERROR_INVALID_PARAMETER)?;
                if at < source_end && source < end {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                if range.mode != 2 {
                    let n = if range.mode == 0 { range.count } else { 1 };
                    if source == 0
                        || !source.is_multiple_of(PAGE)
                        || range.source.checked_add(n).is_none_or(|last| last > pages)
                    {
                        return Err(ERROR_INVALID_PARAMETER);
                    }
                }
                targets.try_reserve(range.count as usize).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
                for i in 0..range.count {
                    let token = match range.mode {
                        0 | 1 => {
                            let index = if range.mode == 0 { range.source + i } else { range.source };
                            let entry = source + index as usize * PAGE;
                            let token = *self.mappings.get(&entry).ok_or(ERROR_INVALID_ADDRESS)?;
                            if self.pages[&token].mapped {
                                return Err(ERROR_NOT_SUPPORTED);
                            }
                            Some(token)
                        }
                        _ => None,
                    };
                    // Ordered overlapping batch entries leave the final token at the address.
                    targets.insert(at + i as usize * PAGE, token);
                }
                at = end;
            }
        }
        let mut updates = Vec::new();
        updates.try_reserve(targets.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for (at, new) in targets {
            updates.push(Change { at, old: self.mappings.get(&at).copied(), new });
        }
        updates.sort_unstable_by_key(|e| e.at);

        let mut reserved: Range<usize> = 0..0;
        for entry in &updates {
            if entry.old.is_some() {
                if !self.gpu_aliases.contains(&entry.at) && entry.old != entry.new {
                    return Err(ERROR_INVALID_ADDRESS);
                }
            } else if self.private_span(entry.at).is_none()
                && !self.deferred_unmaps.contains_key(&entry.at)
                && !reserved.contains(&entry.at)
            {
                let area = shared_pages::region(entry.at)?;
                if area.State != MEM_RESERVE || area.AllocationProtect != PAGE_NOACCESS {
                    return Err(ERROR_INVALID_ADDRESS);
                }
                let base = area.BaseAddress.addr();
                reserved = base..base + area.RegionSize;
            }
        }
        updates.retain(|e| e.old != e.new);
        Ok(updates)
    }
}

// Private provider ABI. The queue passes its validated page-pool VA, synchronizes
// outstanding GPU uses, and retains the mapping inputs until this returns.
/// # Safety
///
/// `batches` must be null or hold `count` batches, and each batch's `ranges` its `count` ranges, all valid
/// until this returns.
#[unsafe(export_name = "TuxBoxCopyPageMappings")]
pub(super) unsafe extern "system" fn copy_page_mappings(
    count: u32,
    batches: *const Batch,
    source: usize,
    pages: u32,
) -> i32 {
    // SAFETY: `batches` holds `count` batches, each with its ranges, valid until this returns (`# Safety`).
    let result = unsafe {
        array(batches, count).and_then(|batches| {
            let mut pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
            let updates = pool.plan_batch(batches, source, pages)?;
            if updates.is_empty() {
                return Ok(());
            }
            let _mutation = super::backing::MappingMutationGuard::enter();
            pool.update_aliases(&updates)
        })
    };
    match result {
        Ok(()) => 0,
        Err(error) => (0x8007_0000 | (error & 0xffff)).cast_signed(),
    }
}

// A desktop heap imported from a CPU mapping pins the old section pages.
// Reapplying its existing token is safe; a real replacement needs a new heap.
/// # Safety
///
/// `batches` must be null or hold `count` batches, and each batch's `ranges` its `count` ranges, all valid
/// until this returns.
#[unsafe(export_name = "TuxBoxValidatePinnedPageMappings")]
unsafe extern "system" fn validate_pinned_page_mappings(
    count: u32,
    batches: *const Batch,
    source: usize,
    pages: u32,
    start: usize,
    end: usize,
) -> i32 {
    if start >= end {
        return windows_sys::Win32::Foundation::E_INVALIDARG;
    }
    // SAFETY: `batches` holds `count` batches, each with its ranges, valid until this returns (`# Safety`).
    let plan = unsafe {
        array(batches, count)
            .and_then(|batches| POOL.lock().unwrap_or_else(|e| e.into_inner()).plan_batch(batches, source, pages))
    };
    match plan {
        Ok(updates) if updates.iter().any(|entry| entry.at < end && start < entry.at + PAGE) => {
            windows_sys::Win32::Foundation::E_NOTIMPL
        }
        Ok(_) => 0,
        Err(error) => (0x8007_0000 | (error & 0xffff)).cast_signed(),
    }
}
