//! CPU page tokens for Frosty's 64 KiB allocation mode.
use super::shared_pages::{self, Section};
use core::{ffi::c_void, mem::size_of, ptr, slice};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use windows_sys::Win32::Foundation::{
    ERROR_BUSY, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED,
};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PAGE: usize = shared_pages::PAGE;
const CLUSTER: usize = 32;
const FLAGS: u64 = 0x2040_0000;
mod allocation;
mod backing;
mod classes;
mod copy_mappings;
mod cpu_guard;
pub(crate) mod kernel_io;
mod private_alias_veh;
mod private_views;
mod reservations;
mod vram_guard;
pub(super) use allocation::{mapped_tag, physical_bounds};
pub(super) use reservations::{graphics_heaps, record_allocation};
pub(crate) use vram_guard::before_unmap;

pub(super) fn is_live_aperture(at: usize) -> bool {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).aperture_kind(at).is_some()
}
pub(crate) mod section_watch;
pub(crate) mod tracking;
use backing::{DeferredKind, HoldRecord, PageBacking};

struct Page {
    section: Arc<Section>,
    /// Tile imports of this PFN share one view independent of CPU mappings.
    tile_view: std::sync::Weak<shared_pages::TileView>,
    offset: u64,
    tag: u64,
    clustered: bool,
    optimal: bool,
    aliases: usize,
    cpu_views: usize,
    backing_is_cpu: bool,
    has_section_data: bool,
    mapped: bool,
    saved: Vec<u8>,
    backing: PageBacking,
}

#[derive(Clone, Copy)]
pub(super) struct PrivateSpan {
    pub(super) end: usize,
    pub(super) mapped: usize,
    pub(super) deferred: usize,
    /// The OS records writes to this allocation (`MEM_WRITE_WATCH`).
    pub(super) watched: bool,
}

/// Physical page tokens and where they are mapped. Only changed under the
/// `POOL` lock.
///
/// # Invariants
///
/// SAFETY comments call these "the pool invariants":
/// - Every address in `mappings` is page-aligned title memory showing its
///   token's bytes. Inside a `private_views` span it is a committed private
///   page, read-write unless it is a secondary alias, which stays
///   `PAGE_NOACCESS` (`PAGE_READONLY` in `readonly_secondary_aliases`) until a
///   fault promotes it. Outside one it is a committed read-write section view,
///   or `PAGE_READONLY` while `section_watch` has it armed; its first store
///   faults it read-write again.
///   A guest read-only aperture maps its section views read-only for their entire lifetime.
/// - A GPU alias is never a secondary alias, and neither is any page's backing.
/// - `PageBacking::PrivateView(at)` names a mapped, committed read-write page,
///   and `PrivateArena { arena, offset }` a committed read-write slot that
///   lives as long as the `Arc` to its arena.
/// - `Page::saved` is empty or holds exactly `PAGE` bytes.
#[derive(Default)]
struct Pool {
    next: [u64; 2],
    pages: HashMap<u64, Page>,
    mappings: HashMap<usize, u64>,
    /// `mappings` inverted: every address that shows a token. Changed only
    /// through `set_mapping` and `clear_mapping`.
    views_of: HashMap<u64, Vec<usize>>,
    gpu_aliases: HashSet<usize>,
    // Contiguous token batches share one OS view until a partial unmap.
    views: BTreeMap<usize, usize>,
    // Contiguous private anonymous views for single-CPU-view and GPU-alias pages.
    private_views: BTreeMap<usize, PrivateSpan>,
    aperture_kinds: BTreeMap<usize, reservations::Aperture>,
    next_gpu_reservation: u64,
    // Secondary views left `PAGE_NOACCESS` until a CPU fault promotes to `SharedSection`.
    secondary_aliases: HashSet<usize>,
    // Secondary views temporarily populated as `PAGE_READONLY` on a read fault while
    // another alias's canonical span is held and cannot yet be promoted.
    readonly_secondary_aliases: HashSet<usize>,
    // Only split apertures with live views are retained. An empty original
    // reservation is coalesced and may be released directly by the guest.
    apertures: BTreeMap<usize, (usize, usize)>,
    next_hold: u64,
    holds: HashMap<u64, HoldRecord>,
    view_holds: HashMap<usize, usize>,
    arena_holds: HashMap<usize, usize>,
    arena_slabs: Vec<backing::ArenaSlab>,
    deferred_unmaps: HashMap<usize, DeferredKind>,
    tracking: tracking::Tracking,
}

impl Pool {
    /// Records that `at` shows `token`, keeping `views_of` in step.
    fn set_mapping(&mut self, at: usize, token: u64) {
        if let Some(old) = self.mappings.insert(at, token) {
            self.forget_view(old, at);
        }
        self.views_of.entry(token).or_default().push(at);
        vram_guard::view_added(token);
    }

    /// Records that `at` shows nothing, and returns what it showed.
    fn clear_mapping(&mut self, at: usize) -> Option<u64> {
        let token = self.mappings.remove(&at)?;
        self.forget_view(token, at);
        Some(token)
    }

    fn forget_view(&mut self, token: u64, at: usize) {
        vram_guard::view_removed(token, at);
        if let Some(views) = self.views_of.get_mut(&token) {
            views.retain(|&view| view != at);
            if views.is_empty() {
                self.views_of.remove(&token);
            }
        }
    }

    /// Every address that shows `token`.
    pub(super) fn views_of(&self, token: u64) -> &[usize] {
        self.views_of.get(&token).map_or(&[], Vec::as_slice)
    }
}

static POOL: LazyLock<Mutex<Pool>> = LazyLock::new(|| Mutex::new(Pool::default()));

static RETURNED_TO_SYSTEM: AtomicU64 = AtomicU64::new(0);

fn available_memory() -> Result<u64, u32> {
    // The PC's figures: the title may be shown only its partition (`console_memory`).
    let info = crate::console_memory::host_status().ok_or(windows_sys::Win32::Foundation::ERROR_NOT_SUPPORTED)?;
    Ok(info.ullAvailPhys.min(info.ullAvailPageFile))
}

pub(super) fn relinquished() -> u64 {
    RETURNED_TO_SYSTEM.load(Ordering::Acquire)
}

/// The bytes of physical pages the title holds, for the provider's memory log.
#[unsafe(export_name = "TuxBoxPhysicalPageBytes")]
extern "system" fn physical_page_bytes() -> u64 {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.pages.len() as u64 * PAGE as u64
}

/// 64 KiB guest page tokens draw on sixteen ordinary host pages each.
///
/// # Safety
///
/// `output` must be null or writable for seven `u64`s.
#[unsafe(export_name = "XMemGetFreePageStatistics")]
unsafe extern "system" fn free_page_statistics(output: *mut [u64; 7]) -> i32 {
    if output.is_null() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // Report the title ledger's remaining 4 KiB pages rather than host memory.
    // Live physical tokens are already charged to the ledger.
    let snapshot = super::title_memory::snapshot();
    let available = snapshot.limit.saturating_sub(snapshot.used) >> 12;
    // One title memory node, regular pages only. The console repeats the node
    // counters in the second set on a single-pool system. TuxBox owns no
    // standby page list or physically contiguous large-page pool.
    // SAFETY: `output` is non-null (checked above) and writable for seven `u64`s (`# Safety`); the write is
    // unaligned.
    unsafe { output.write_unaligned([0, available, 0, 0, available, 0, 0]) };
    1
}

pub(super) fn relinquish(bytes: u64) -> Result<(), u32> {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let returned = relinquished().checked_add(bytes).ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
    let available = available_memory()?;
    if returned > available.saturating_sub(pool.pages.len() as u64 * PAGE as u64) {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    RETURNED_TO_SYSTEM.store(returned, Ordering::Release);
    Ok(())
}

fn failure(code: u32) -> i32 {
    crate::set_last_error(code);
    0
}

impl Pool {
    fn validate_unmapped(&self, tokens: &[u64]) -> Result<(), u32> {
        let mut seen = HashSet::new();
        seen.try_reserve(tokens.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for token in tokens {
            let page = self.pages.get(token).ok_or(ERROR_INVALID_PARAMETER)?;
            if page.mapped || page.aliases != 0 {
                return Err(ERROR_BUSY);
            }
            if !seen.insert(*token) {
                return Err(ERROR_INVALID_PARAMETER);
            }
        }
        Ok(())
    }

    fn aperture(&self, address: usize) -> Option<(usize, usize)> {
        let (&base, &(bytes, _)) = self.apertures.range(..=address).next_back()?;
        (address - base < bytes).then_some((base, bytes))
    }

    pub(super) fn private_span(&self, at: usize) -> Option<(usize, PrivateSpan)> {
        let (&lo, &span) = self.private_views.range(..=at).next_back()?;
        (at < span.end).then_some((lo, span))
    }

    fn aperture_kind(&self, at: usize) -> Option<reservations::Aperture> {
        let (&base, &kind) = self.aperture_kinds.range(..=at).next_back()?;
        if at >= kind.end {
            return None;
        }
        // A guest releases empty apertures directly with VirtualFree and may
        // obtain a different plain reservation at the same address.
        let live = self.apertures.contains_key(&base)
            || shared_pages::region(base).is_ok_and(|r| {
                r.State == MEM_RESERVE
                    && r.AllocationBase.addr() == base
                    && r.RegionSize == kind.end - base
                    && r.AllocationProtect == windows_sys::Win32::System::Memory::PAGE_NOACCESS
            });
        live.then_some(kind)
    }

    fn view_protection(&self, at: usize) -> u32 {
        if self.aperture_kind(at).is_some_and(|kind| kind.read_only) {
            windows_sys::Win32::System::Memory::PAGE_READONLY
        } else {
            PAGE_READWRITE
        }
    }

    pub(super) fn is_cpu_aperture(&self, at: usize) -> bool {
        let Some((_, kind)) = self.aperture_kinds.range(..=at).next_back() else {
            return false;
        };
        at < kind.end && kind.is_cpu
    }

    // Try the placeholder operations themselves. This avoids keeping records
    // for empty apertures which games can release with plain VirtualFree.
    fn map_shared_page(&mut self, at: usize, token: u64) -> Result<bool, u32> {
        if self.private_span(at).is_some() {
            self.detach_private_slot(at, true)?;
        }
        let existing = self.aperture(at);
        let info = shared_pages::region(at)?;
        if info.State != MEM_RESERVE || info.AllocationProtect != windows_sys::Win32::System::Memory::PAGE_NOACCESS {
            return if existing.is_some() { Err(ERROR_INVALID_ADDRESS) } else { Ok(false) };
        }
        let (base, extent) = existing.unwrap_or((
            info.AllocationBase.addr(),
            info.BaseAddress.addr() + info.RegionSize - info.AllocationBase.addr(),
        ));
        let protection = self.view_protection(at);
        let page = self.pages.get_mut(&token).ok_or(ERROR_INVALID_PARAMETER)?;
        if page.mapped {
            return Err(ERROR_BUSY);
        }
        if !page.saved.is_empty() {
            // SAFETY: the saved copy holds exactly one page, including for read-only aliases.
            unsafe { page.section.write_at(page.offset, page.saved.as_ptr(), PAGE)? };
        }
        if let Err(e) = shared_pages::isolate_page(at, &info) {
            return if existing.is_some() { Err(e) } else { Ok(false) };
        }
        if let Err(e) = page.section.map_range(page.offset, at, PAGE, protection) {
            if existing.is_some() {
                return Err(e);
            }
            // With a full 64 KiB ordinary reservation there is no split to
            // distinguish its type; replacement reports failure without writes.
            if extent == PAGE {
                return Ok(false);
            }
            shared_pages::coalesce(base, extent)?;
            return Err(e);
        }
        page.saved = Vec::new();
        page.has_section_data = true;
        page.aliases += 1;
        page.cpu_views += 1;
        page.backing = PageBacking::SharedSection;
        self.set_section_mapping(at, token);
        self.apertures.entry(base).or_insert((extent, 0)).1 += 1;
        self.mapped_at(at, token);
        Ok(true)
    }

    fn map_contiguous(&mut self, start: usize, tokens: &[u64]) -> Result<bool, u32> {
        if tokens.len() < 2 {
            return Ok(false);
        }
        let first = &self.pages[&tokens[0]];
        let section = first.section.clone();
        let offset = first.offset;
        if !tokens.iter().enumerate().all(|(i, t)| {
            let p = &self.pages[t];
            Arc::ptr_eq(&p.section, &section)
                && p.offset == offset + (i * PAGE) as u64
                && !p.mapped
                && p.saved.is_empty()
        }) {
            return Ok(false);
        }
        let bytes = tokens.len() * PAGE;
        let info = shared_pages::region(start)?;
        if info.State != MEM_RESERVE
            || info.AllocationProtect != windows_sys::Win32::System::Memory::PAGE_NOACCESS
            || start + bytes > info.BaseAddress.addr() + info.RegionSize
        {
            return Ok(false);
        }
        let base = info.AllocationBase.addr();
        let (base, extent) = self.aperture(start).unwrap_or((base, info.BaseAddress.addr() + info.RegionSize - base));
        let protection = self.view_protection(start);
        if shared_pages::isolate_range(start, bytes, &info).is_err() {
            return Ok(false);
        }
        if let Err(e) = section.map_range(offset, start, bytes, protection) {
            // A plain PAGE_NOACCESS reserve cannot be replaced by a section.
            if self.aperture(start).is_none() && start == base && bytes == extent {
                return Ok(false);
            }
            if self.aperture(start).is_none() {
                shared_pages::coalesce(base, extent)?;
            }
            return Err(e);
        }
        self.views.insert(start, start + bytes);
        self.apertures.entry(base).or_insert((extent, 0)).1 += tokens.len();
        for (i, &token) in tokens.iter().enumerate() {
            let p = self.pages.get_mut(&token).expect("map validated every token");
            p.aliases += 1;
            p.cpu_views += 1;
            p.has_section_data = true;
            p.backing = PageBacking::SharedSection;
            self.set_section_mapping(start + i * PAGE, token);
            self.mapped_at(start + i * PAGE, token);
        }
        Ok(true)
    }

    // Restore section-backed fragments around an unmapped interval. Guest
    // aliases retain their original bytes and file offsets on both sides.
    fn unmap_view_range(&mut self, at: usize, bytes: usize) -> Result<bool, u32> {
        let Some((&lo, &hi)) = self.views.range(..=at).next_back() else {
            return Ok(false);
        };
        let end = at + bytes;
        if at >= hi || end > hi {
            return Ok(false);
        }
        let (base, extent) = self.aperture(at).ok_or(ERROR_INVALID_ADDRESS)?;
        if self.has_hold(lo, hi) {
            for va in (at..end).step_by(PAGE) {
                self.clear_page_mapping(va, false);
                self.deferred_unmaps.insert(va, DeferredKind::SectionPlaceholder);
            }
            return Ok(true);
        }
        let first = &self.pages[&self.mappings[&lo]];
        let section = first.section.clone();
        let offset = first.offset;
        shared_pages::unmap(lo)?;
        let mut restored = Vec::new();
        let resize = (|| {
            for (a, b) in [(lo, at), (end, hi)] {
                if a == b {
                    continue;
                }
                shared_pages::isolate_range(a, b - a, &shared_pages::region(a)?)?;
                section.map_range(offset + (a - lo) as u64, a, b - a, self.view_protection(a))?;
                restored.push((a, b));
            }
            Ok(())
        })();
        if let Err(e) = resize {
            for (a, _) in restored {
                shared_pages::unmap(a)?;
            }
            shared_pages::coalesce(lo, hi - lo)?;
            section.map_range(offset, lo, hi - lo, self.view_protection(lo))?;
            return Err(e);
        }
        self.views.remove(&lo);
        self.views.extend(restored);
        for a in (at..end).step_by(PAGE) {
            self.clear_page_mapping(a, false);
        }
        self.release_aperture_pages(base, extent, bytes / PAGE);
        Ok(true)
    }

    fn unmap_shared_page(&mut self, at: usize) -> Result<(), u32> {
        if self.unmap_view_range(at, PAGE)? {
            return Ok(());
        }
        let (base, extent) = self.aperture(at).ok_or(ERROR_INVALID_ADDRESS)?;
        let token = *self.mappings.get(&at).ok_or(ERROR_INVALID_ADDRESS)?;
        if self.has_hold(at, at + PAGE) {
            self.clear_page_mapping(at, false);
            self.deferred_unmaps.insert(at, DeferredKind::SectionPlaceholder);
            return Ok(());
        }
        shared_pages::unmap(at)?;
        if self.apertures[&base].1 == 1 {
            if let Err(error) = shared_pages::coalesce(base, extent) {
                // The failed coalesce left the original placeholder intact.
                // Restore the caller's view before reporting the failure.
                let page = &self.pages[&token];
                page.section.map_range(page.offset, at, PAGE, self.view_protection(at))?;
                return Err(error);
            }
            self.apertures.remove(&base);
        } else {
            self.apertures.get_mut(&base).expect("aperture read above").1 -= 1;
        }
        self.clear_page_mapping(at, false);
        Ok(())
    }

    fn map_cpu_page(&mut self, at: usize, token: u64, invalidated: &mut Vec<usize>) -> Result<bool, u32> {
        match self.pages[&token].backing {
            PageBacking::SharedSection => self.map_shared_page(at, token),
            PageBacking::Unbacked if sections_only() || self.view_protection(at) != PAGE_READWRITE => {
                self.map_shared_page(at, token)
            }
            PageBacking::Unbacked | PageBacking::PrivateView(_) | PageBacking::PrivateArena { .. } => {
                self.map_private_page(at, token, false, invalidated)
            }
        }
    }

    fn map(&mut self, address: usize, bytes: usize, tokens: &[u64]) -> Result<Vec<usize>, u32> {
        if tokens.iter().any(|t| !self.pages.contains_key(t)) {
            return Err(ERROR_INVALID_PARAMETER);
        }
        self.mappings.try_reserve(tokens.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        let read_only = self.view_protection(address) != PAGE_READWRITE;
        let sections = sections_only() || read_only;
        let mut invalidated = if !sections { self.eager_promote_dual_cpu_aliases(address, tokens) } else { Vec::new() };
        if read_only {
            for &token in tokens {
                if matches!(self.pages[&token].backing, PageBacking::PrivateView(_) | PageBacking::PrivateArena { .. })
                {
                    invalidated.extend(self.promote_token_to_section(token)?);
                }
            }
        }
        if !sections && self.map_private_contiguous(address, tokens, false, &mut invalidated)? {
            return Ok(invalidated);
        }
        if tokens.iter().all(|t| match self.pages[t].backing {
            PageBacking::SharedSection => true,
            PageBacking::Unbacked => sections,
            PageBacking::PrivateView(_) | PageBacking::PrivateArena { .. } => false,
        }) && self.map_contiguous(address, tokens)?
        {
            return Ok(invalidated);
        }
        if self.map_cpu_page(address, tokens[0], &mut invalidated)? {
            let (base, extent) = self.aperture(address).expect("a mapped CPU page lies in an aperture");
            for (i, &token) in tokens.iter().enumerate().skip(1) {
                let at = address + i * PAGE;
                let result = if at - base < extent {
                    self.map_cpu_page(at, token, &mut invalidated)
                } else {
                    Err(ERROR_INVALID_ADDRESS)
                };
                if !matches!(result, Ok(true)) {
                    for prior in (0..i).rev() {
                        let prev = address + prior * PAGE;
                        if self.private_span(prev).is_some() {
                            let _ = self.unmap_private_view_range(prev, PAGE, true);
                        } else {
                            let _ = self.unmap_shared_page(prev);
                        }
                    }
                    return Err(result.err().unwrap_or(ERROR_INVALID_ADDRESS));
                }
            }
            return Ok(invalidated);
        }
        self.validate_unmapped(tokens)?;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let mut cursor = address;
        let mut reservation = ptr::null_mut::<c_void>();
        while cursor < address + bytes {
            if matches!(self.deferred_unmaps.get(&cursor), Some(DeferredKind::LegacyCommit)) {
                cursor = cursor.checked_add(PAGE).ok_or(ERROR_INVALID_ADDRESS)?;
                continue;
            }
            // SAFETY: VirtualQuery writes only the specified local structure.
            if unsafe { VirtualQuery(cursor as _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0
                || info.State != MEM_RESERVE
                || (!reservation.is_null() && info.AllocationBase != reservation)
            {
                return Err(ERROR_INVALID_ADDRESS);
            }
            // Newly reserved and previously decommitted pages can form separate
            // VirtualQuery regions within the same reservation.
            reservation = info.AllocationBase;
            cursor = (info.BaseAddress as usize)
                .checked_add(info.RegionSize)
                .filter(|&end| end > cursor)
                .ok_or(ERROR_INVALID_ADDRESS)?;
        }
        if (0..tokens.len()).any(|i| self.mappings.contains_key(&(address + i * PAGE))) {
            return Err(ERROR_BUSY);
        }
        for i in 0..tokens.len() {
            let at = address + i * PAGE;
            if matches!(self.deferred_unmaps.get(&at), Some(DeferredKind::LegacyCommit)) {
                continue;
            }
            // SAFETY: caller owns the reserved range exclusively during this operation.
            if unsafe { VirtualAlloc(at as _, PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
                let err = crate::last_error();
                for prior in 0..i {
                    let prev = address + prior * PAGE;
                    if !matches!(self.deferred_unmaps.get(&prev), Some(DeferredKind::LegacyCommit)) {
                        // SAFETY: `prev` is a page this loop committed above in the title's reservation (the
                        // memory contract), not yet mapped, so nothing reads it.
                        unsafe {
                            VirtualFree(prev as _, PAGE, MEM_DECOMMIT);
                        }
                    }
                }
                return Err(err);
            }
        }
        for (i, &token) in tokens.iter().enumerate() {
            let at = address + i * PAGE;
            let zero = self.deferred_unmaps.contains_key(&at);
            // SAFETY: `at` is committed read-write (above, or still as a held legacy commit) and unmapped
            // (checked above), so no page's backing overlaps it (the pool invariants).
            if let Err(e) = unsafe { self.populate_page_bytes(token, at as *mut u8, zero) } {
                for j in 0..tokens.len() {
                    let p = address + j * PAGE;
                    if !self.deferred_unmaps.contains_key(&p) {
                        // SAFETY: `p` was committed above in the title's reservation (the memory contract)
                        // and is not yet mapped, so nothing reads it.
                        unsafe {
                            VirtualFree(p as _, PAGE, MEM_DECOMMIT);
                        }
                    }
                }
                return Err(e);
            }
        }
        for (i, token) in tokens.iter().enumerate() {
            let at = address + i * PAGE;
            self.deferred_unmaps.remove(&at);
            let page = self.pages.get_mut(token).expect("validated under pool lock");
            page.saved = Vec::new();
            page.mapped = true;
            page.backing = PageBacking::PrivateView(at);
            self.set_mapping(at, *token);
            self.mapped_at(at, *token);
        }
        Ok(invalidated)
    }

    fn unmap(&mut self, address: usize, bytes: usize) -> Result<(), u32> {
        if self.unmap_private_view_range(address, bytes, true)? {
            return Ok(());
        }
        if self.unmap_view_range(address, bytes)? {
            return Ok(());
        }
        if let Some((base, extent)) = self.aperture(address) {
            if address + bytes > base + extent {
                return Err(ERROR_INVALID_ADDRESS);
            }
            let mut entries = Vec::new();
            entries.try_reserve_exact(bytes / PAGE).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            for at in (address..address + bytes).step_by(PAGE) {
                let was_private = self.private_span(at).is_some();
                entries.push((at, *self.mappings.get(&at).ok_or(ERROR_INVALID_ADDRESS)?, was_private));
            }
            for (i, &(at, _, was_private)) in entries.iter().enumerate() {
                let res = if was_private {
                    self.unmap_private_view_range(at, PAGE, true).map(|_| ())
                } else {
                    self.unmap_shared_page(at)
                };
                if let Err(e) = res {
                    for &(prior, token, prior_private) in entries[..i].iter().rev() {
                        if prior_private {
                            let _ = self.map_private_page(prior, token, false, &mut Vec::new());
                        } else {
                            let _ = self.map_shared_page(prior, token);
                        }
                    }
                    return Err(e);
                }
            }
            return Ok(());
        }
        // Take a snapshot of every mapped page before changing the reservation.
        // Allocation or read failure leaves every mapping in place for a retry.
        for at in (address..address + bytes).step_by(PAGE) {
            let token = self.mappings.get(&at).ok_or(ERROR_INVALID_ADDRESS)?;
            let page = self.pages.get_mut(token).expect("mapping owns a live page");
            if !page.mapped {
                // A legacy range cannot span into another reservation's section views.
                return Err(ERROR_INVALID_ADDRESS);
            }
            if page.saved.is_empty() {
                page.saved.try_reserve_exact(PAGE).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
                page.saved.resize(PAGE, 0);
            }
            // SAFETY: Windows checks the guest source range. The owned buffer holds PAGE bytes.
            if unsafe {
                ReadProcessMemory(GetCurrentProcess(), at as _, page.saved.as_mut_ptr().cast(), PAGE, ptr::null_mut())
            } == 0
            {
                return Err(crate::last_error());
            }
        }
        for at in (address..address + bytes).step_by(PAGE) {
            if self.has_hold(at, at + PAGE) {
                self.deferred_unmaps.insert(at, DeferredKind::LegacyCommit);
            // SAFETY: `at` is a page of the title's legacy reservation (the memory contract) whose bytes were
            // saved above; a held page waits in `deferred_unmaps` instead.
            } else if unsafe { VirtualFree(at as _, PAGE, MEM_DECOMMIT) } == 0 {
                return Err(crate::last_error());
            }
            let token = self.clear_mapping(at).expect("validated under pool lock");
            let page = self.pages.get_mut(&token).expect("mapping owns a live page");
            page.mapped = false;
            if matches!(page.backing, PageBacking::PrivateView(v) if v == at) {
                page.backing = PageBacking::Unbacked;
            }
            self.touch(token);
        }
        Ok(())
    }
}

/// TuxBox extension for xcrdapi: write `len` bytes across the 64 KiB physical
/// pages named by `tokens`, starting `offset` bytes into the first page. This
/// is a DirectStorage request whose destination is physical pages (Xbox
/// request option bit 21). Returns 1 on success, 0 with the last error set.
///
/// # Safety
/// `tokens` holds enough readable entries to cover `offset + len` bytes, and
/// `data` holds `len` readable bytes.
#[unsafe(export_name = "TuxBoxWritePhysicalPages")]
pub unsafe extern "system" fn write_pages(
    tokens: *const u64,
    count: usize,
    offset: usize,
    data: *const u8,
    len: usize,
) -> i32 {
    if len == 0 {
        return 1;
    }
    if tokens.is_null() || data.is_null() || offset.checked_add(len).is_none_or(|end| end.div_ceil(PAGE) > count) {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller supplies `count` entries.
    let tokens = unsafe { slice::from_raw_parts(tokens, count) };
    // A page whose bytes live in a GPU copy takes them back first, and its
    // copy is not refreshed until the write has landed.
    let written = &tokens[offset / PAGE..(offset + len).div_ceil(PAGE)];
    vram_guard::kernel_write(written, true);
    // A page at home takes the write in its copy (`write_pages_locked`).
    let reaches = written.iter().map(|&token| vram_guard::Reach { token, title_view: true }).collect();
    vram_guard::kernel_access(reaches, false);
    let (mut offset, mut done) = (offset, 0);
    let result = loop {
        // SAFETY: the caller's contract (`# Safety`), and `tokens` covers the range (checked above).
        match unsafe { write_pages_locked(tokens, offset, data.add(done), len - done) } {
            Ok(result) => break result,
            // A page left its home since the look above: its copy's bytes come in, without the pool's lock,
            // and the write goes on from that page.
            Err(Partial { done: more, token }) => {
                vram_guard::kernel_access(vec![vram_guard::Reach { token, title_view: false }], false);
                offset += more;
                done += more;
            }
        }
    };
    vram_guard::kernel_write(written, false);
    result
}

/// How far `write_pages_locked` got before a page whose bytes are in a GPU
/// copy, not in the page: `token`, at `done` bytes into the write.
struct Partial {
    done: usize,
    token: u64,
}

/// `write_pages` once any copy of the pages has come back.
///
/// # Safety
/// As `write_pages`, with `tokens` covering `offset..offset + len`.
unsafe fn write_pages_locked(tokens: &[u64], offset: usize, data: *const u8, len: usize) -> Result<i32, Partial> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let (mut index, mut within, mut done) = (offset / PAGE, offset % PAGE, 0usize);
    while done < len {
        let chunk = (PAGE - within).min(len - done);
        let token = tokens[index];
        // A page mapped into a legacy reservation holds its live bytes in that
        // private committed copy, not in its section. Write there, or the next
        // unmap saves the stale copy over this write.
        let Some(page) = pool.pages.get_mut(&token) else {
            return Ok(failure(ERROR_INVALID_ADDRESS));
        };
        let dst = match &page.backing {
            PageBacking::PrivateView(at) => Some(*at),
            PageBacking::PrivateArena { arena, offset } => Some(arena.base() + *offset),
            PageBacking::SharedSection | PageBacking::Unbacked => None,
        };
        // SAFETY: `data` has `len` bytes; `chunk` stays inside one page.
        let src = unsafe { data.add(done) };
        let section = matches!(page.backing, PageBacking::SharedSection);
        // SAFETY: `src` holds `chunk` bytes and `within + chunk <= PAGE`.
        let home = section && unsafe { vram_guard::write_home(token, within, src, chunk) };
        if section && !home && vram_guard::copy_holds_bytes(token) {
            return Err(Partial { done, token });
        }
        let Some(page) = pool.pages.get_mut(&token) else {
            return Ok(failure(ERROR_INVALID_ADDRESS));
        };
        if !home {
            if let Some(at) = dst {
                // SAFETY: the live private page/arena is committed read-write.
                unsafe { ptr::copy_nonoverlapping(src, (at + within) as *mut u8, chunk) };
            } else if !page.saved.is_empty() {
                // SAFETY: `saved` holds `PAGE` bytes (the pool invariants) and `within + chunk <= PAGE`;
                // `src` holds `chunk` readable bytes (above).
                unsafe { ptr::copy_nonoverlapping(src, page.saved.as_mut_ptr().add(within), chunk) };
            } else {
                // SAFETY: `src` holds `chunk` readable bytes: `data` holds `len` (`# Safety`) and `done +
                // chunk <= len`.
                if let Err(e) = unsafe { page.section.write_at(page.offset + within as u64, src, chunk) } {
                    return Ok(failure(e));
                }
                page.has_section_data = true;
            }
        }
        // Wherever the bytes went, every watch over this page must look again.
        pool.note_write(token);
        done += chunk;
        index += 1;
        within = 0;
    }
    Ok(1)
}

/// # Safety
/// The count points to a writable SIZE_T. The separate token array has space
/// for the requested number of UINT64 entries.
#[unsafe(export_name = "XMemAllocatePhysicalPages")]
pub unsafe extern "system" fn allocate(flags: u64, count: *mut usize, tokens: *mut u64) -> i32 {
    if count.is_null() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller owns the count for the duration of the call.
    let requested = unsafe { count.read_unaligned() };
    let clustered = flags & FLAGS == 0x2000_0000;
    if clustered && !requested.is_multiple_of(CLUSTER) {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller owns the count. Publish zero on allocation failure.
    unsafe { count.write_unaligned(0) };
    let Some(bandwidth) = allocation::bandwidth(flags) else {
        return failure(ERROR_NOT_SUPPORTED);
    };
    if requested == 0 {
        return 1;
    }
    if tokens.is_null() || requested > isize::MAX as usize / size_of::<u64>() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let allocated = match pool.allocate(requested, clustered, bandwidth, flags & allocation::TAG) {
        Ok(allocated) => allocated,
        Err(error) => return failure(error),
    };
    for (i, &token) in allocated.iter().enumerate() {
        // SAFETY: the result is at most the number of entries supplied.
        unsafe { tokens.add(i).write_unaligned(token) };
    }
    // SAFETY: the caller owns the count for the duration of the call.
    unsafe { count.write_unaligned(allocated.len()) };
    1
}

/// # Safety
/// A nonempty token array must contain count readable, aligned entries.
#[unsafe(export_name = "XMemFreePhysicalPages")]
pub unsafe extern "system" fn free(count: usize, tokens: *const u64) -> i32 {
    if count == 0 {
        return 1;
    }
    if tokens.is_null() || !tokens.is_aligned() || count > isize::MAX as usize / size_of::<u64>() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller supplies the initialized array.
    let tokens = unsafe { slice::from_raw_parts(tokens, count) };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut owners = HashSet::new();
    if owners.try_reserve(count).is_err() {
        return failure(ERROR_NOT_ENOUGH_MEMORY);
    }
    let mut live = 0;
    for &token in tokens {
        let Some(page) = pool.pages.get(&token) else {
            return failure(ERROR_INVALID_PARAMETER);
        };
        if !owners.insert(token) {
            return failure(ERROR_INVALID_PARAMETER);
        }
        // A plain VirtualAlloc reservation is caller-managed. An actual
        // XMem AWE aperture can be automatically unmapped on physical free.
        if page.mapped {
            return failure(ERROR_BUSY);
        }
        live += page.aliases;
    }
    let _mutation = backing::MappingMutationGuard::enter();
    let mut mapped = Vec::new();
    if live > 0 {
        // Removing any PFN underlying a 2 MiB view unmaps that whole guest page.
        // Independent 64 KiB aliases of its other PFNs stay live.
        let mut large_views = HashSet::new();
        for &token in tokens {
            for &at in pool.views_of(token) {
                if pool.aperture_kind(at).is_some_and(|k| k.clustered) {
                    if large_views.try_reserve(1).is_err() {
                        return failure(ERROR_NOT_ENOUGH_MEMORY);
                    }
                    large_views.insert(at & !(CLUSTER * PAGE - 1));
                }
            }
        }
        if mapped.try_reserve_exact(live.saturating_add(large_views.len().saturating_mul(CLUSTER))).is_err() {
            return failure(ERROR_NOT_ENOUGH_MEMORY);
        }
        mapped.extend(pool.mappings.iter().filter_map(|(&at, &token)| {
            (owners.contains(&token) || large_views.contains(&(at & !(CLUSTER * PAGE - 1)))).then_some((at, token))
        }));
        // Releasing a linear pool should require one OS unmap per view.
        // Adjacent guest addresses may belong to different section views.
        mapped.sort_unstable_by_key(|&(address, _)| address);
        let mut first = 0;
        while first < mapped.len() {
            let start = mapped[first].0;
            let mut last = first + 1;
            let result = if let Some((_, span)) = pool.private_span(start) {
                while last < mapped.len() && mapped[last].0 < span.end && mapped[last].0 == mapped[last - 1].0 + PAGE {
                    last += 1;
                }
                pool.unmap_private_view_range(start, (last - first) * PAGE, false)
                    .and_then(|done| if done { Ok(()) } else { Err(ERROR_INVALID_ADDRESS) })
            } else if let Some((_, &limit)) = pool.views.range(..=start).next_back()
                && start < limit
            {
                while last < mapped.len() && mapped[last].0 < limit && mapped[last].0 == mapped[last - 1].0 + PAGE {
                    last += 1;
                }
                pool.unmap_view_range(start, (last - first) * PAGE)
                    .and_then(|done| if done { Ok(()) } else { Err(ERROR_INVALID_ADDRESS) })
            } else {
                pool.unmap_shared_page(start)
            };
            if let Err(error) = result {
                for &(prior, token) in mapped[..first].iter().rev() {
                    if !matches!(pool.map_cpu_page(prior, token, &mut Vec::new()), Ok(true)) {
                        return failure(ERROR_INVALID_ADDRESS);
                    }
                }
                return failure(error);
            }
            first = last;
        }
    }
    if live != 0 {
        let Pool { gpu_aliases, mappings, .. } = &mut *pool;
        gpu_aliases.retain(|address| mappings.contains_key(address));
    }
    let mut optimal = 0;
    for token in tokens {
        vram_guard::token_freed(*token);
        if pool.pages.remove(token).is_some_and(|p| p.optimal) {
            optimal += PAGE;
        }
        pool.touch(*token);
    }
    super::title_memory::release(count * PAGE);
    super::title_memory::release_optimal(optimal);
    super::title_memory::remove_pages(count);
    drop(_mutation);
    drop(pool);
    reservations::reset_pages(mapped.into_iter().map(|(at, _)| at));
    1
}

/// # Safety
/// The caller owns the reservation, serializes access to the range while this
/// call runs, and unmaps before releasing or independently decommitting it.
/// A supplied token array contains count aligned entries outside that range.
#[unsafe(export_name = "XMemMapPhysicalPages")]
pub unsafe extern "system" fn map(address: *mut c_void, count: usize, tokens: *const u64) -> *mut c_void {
    let at = address as usize;
    if at == 0 {
        failure(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    if count == 0 {
        return address;
    }
    super::diagnostics::watch("XMemMapPhysicalPages", at, count.saturating_mul(PAGE), || {
        (if tokens.is_null() { "unmap" } else { "map" }).to_string()
    });
    if !tokens.is_aligned() || count > isize::MAX as usize / size_of::<u64>() {
        failure(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let kind = pool.aperture_kind(at);
    let clustered = kind.is_some_and(|k| k.clustered);
    let page_size = if clustered { CLUSTER * PAGE } else { PAGE };
    let Some(bytes) = count.checked_mul(page_size).filter(|&n| at.checked_add(n).is_some()) else {
        failure(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if !at.is_multiple_of(page_size) || kind.is_some_and(|k| k.clustered && at + bytes > k.end) {
        failure(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let _mutation = backing::MappingMutationGuard::enter();
    let result = if tokens.is_null() {
        pool.unmap(at, bytes).map(|()| Vec::new())
    } else {
        // SAFETY: the caller supplies count readable PFNs, including one per cluster in a large aperture.
        let entries = unsafe { slice::from_raw_parts(tokens, count) };
        if clustered { pool.map_clusters(at, entries) } else { pool.map(at, bytes, entries) }
    };
    match result {
        Ok(invalidated) => {
            if !pool.gpu_aliases.is_empty() {
                for at in (at..at + bytes).step_by(PAGE) {
                    pool.gpu_aliases.remove(&at);
                }
            }
            drop(_mutation);
            drop(pool);
            reservations::reset_range(at, at + bytes);
            backing::notify_backing_invalidated(&invalidated);
            address
        }
        Err(e) => {
            use std::sync::atomic::{AtomicU32, Ordering};
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 64 {
                let (shared_count, max_aliases) = if tokens.is_null() {
                    (0usize, 0usize)
                } else {
                    // SAFETY: `tokens` is non-null, aligned, and holds `count` entries (validated above).
                    let slice = unsafe { slice::from_raw_parts(tokens, count) };
                    let mut shared = 0usize;
                    let mut aliases = 0usize;
                    for t in slice {
                        if let Some(p) = pool.pages.get(t)
                            && matches!(p.backing, PageBacking::SharedSection)
                        {
                            shared += 1;
                            aliases = aliases.max(p.aliases);
                        }
                    }
                    (shared, aliases)
                };
                let span_held = (at..at + bytes)
                    .step_by(PAGE)
                    .any(|va| pool.private_span(va).is_some_and(|(lo, span)| pool.has_hold(lo, span.end)));
                let line = format!(
                    "TuxBox xmem: XMemMapPhysicalPages failed at={at:#x} count={count} unmap={} err={e} shared_tokens={shared_count} max_aliases={max_aliases} span_held={span_held}\n\0",
                    tokens.is_null(),
                );
                // SAFETY: `line` ends in a NUL byte and outlives the call.
                unsafe { windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(line.as_ptr()) };
            }
            failure(e);
            ptr::null_mut()
        }
    }
}

/// Map or unmap individually addressed 64 KiB pages owned by this provider.
///
/// # Safety
/// The caller supplies a nonnull array of `count` aligned page addresses and,
/// if nonnull, `count` aligned page tokens. Arrays must remain readable outside
/// the mapped ranges. The caller must own and serialize access to each range.
#[unsafe(export_name = "XMemMapPhysicalPagesScatter")]
pub unsafe extern "system" fn map_scatter(addresses: *const *mut c_void, count: usize, tokens: *const u64) -> i32 {
    if addresses.is_null() || !addresses.is_aligned() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    if count == 0 {
        return 1;
    }
    if count > isize::MAX as usize / size_of::<usize>() || !tokens.is_aligned() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: The caller supplies separate, initialized arrays of count items.
    let input = unsafe { slice::from_raw_parts(addresses, count) };
    for &page in input {
        super::diagnostics::watch("XMemMapPhysicalPagesScatter", page as usize, PAGE, || {
            (if tokens.is_null() { "unmap" } else { "map" }).to_string()
        });
    }
    let failed_entry = |at: usize, old: Option<u64>, new: Option<u64>, error| {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            let line = format!("TuxBox xmem: scatter mapping failed at {at:#x}, old PFN {old:?}, new PFN {new:?}, {count} entries, error {error}\n\0");
            // SAFETY: `line` ends in a NUL (formatted above) and outlives the call.
            unsafe { windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(line.as_ptr()) };
        });
        failure(error)
    };
    let tokens = if tokens.is_null() {
        None
    } else {
        // SAFETY: `tokens` is non-null here, aligned (checked above) and holds `count` tokens (`# Safety`),
        // and `count` tokens fit in `isize::MAX` bytes (checked above).
        Some(unsafe { slice::from_raw_parts(tokens, count) })
    };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut unique = HashSet::new();
    let mut changes = Vec::new();
    if unique.try_reserve(count).is_err() || changes.try_reserve_exact(count).is_err() {
        return failure(ERROR_NOT_ENOUGH_MEMORY);
    }
    for (index, &address) in input.iter().enumerate() {
        let at = address as usize;
        if at == 0
            || !at.is_multiple_of(PAGE)
            || at.checked_add(PAGE).is_none()
            || pool.aperture_kind(at).is_some_and(|kind| kind.clustered)
            || !unique.insert(at)
        {
            return failure(ERROR_INVALID_PARAMETER);
        }
        let old = pool.mappings.get(&at).copied();
        // NtMapUserPhysicalPagesScatter interprets each zero PFN independently.
        let new = tokens.map(|values| values[index]).filter(|&pfn| pfn != 0);
        if new.is_some_and(|pfn| !pool.pages.contains_key(&pfn)) {
            return failed_entry(at, old, new, ERROR_INVALID_PARAMETER);
        }
        if old == new {
            if old.is_none() && !shared_pages::region(at).is_ok_and(|r| r.State == MEM_RESERVE) {
                return failed_entry(at, old, new, ERROR_INVALID_ADDRESS);
            }
            continue;
        }
        if pool.gpu_aliases.contains(&at) {
            // The GPU aperture is synchronized and checked for live heap imports
            // by its queue. Scatter updates the separate CPU aperture.
            return failed_entry(at, old, new, ERROR_BUSY);
        }
        changes.push((at, old, new));
    }

    // Detach the whole previous set first so a batch can swap two exclusive
    // ordinary-reservation pages without depending on array order. Preserve
    // their contents using the same snapshot/section paths as a normal unmap.
    if changes.is_empty() {
        drop(pool);
        reservations::reset_pages(input.iter().map(|va| va.addr()));
        return 1;
    }
    let _mutation = backing::MappingMutationGuard::enter();
    let mut invalidated = Vec::new();
    let restore = |pool: &mut Pool, done: usize| -> Result<(), u32> {
        for &(at, old, _) in changes[..done].iter().rev() {
            if let Some(old) = old {
                pool.map(at, PAGE, core::slice::from_ref(&old))?;
            }
        }
        Ok(())
    };
    for (index, &(at, old, new)) in changes.iter().enumerate() {
        if old.is_some()
            && let Err(error) = pool.unmap(at, PAGE)
        {
            return failed_entry(at, old, new, restore(&mut pool, index).err().unwrap_or(error));
        }
    }
    for (index, &(at, old, new)) in changes.iter().enumerate() {
        if let Some(new) = new {
            match pool.map(at, PAGE, core::slice::from_ref(&new)) {
                Ok(mut inv) => invalidated.append(&mut inv),
                Err(error) => {
                    for &(prior, _, new) in changes[..index].iter().rev() {
                        if new.is_some()
                            && let Err(rollback) = pool.unmap(prior, PAGE)
                        {
                            return failure(rollback);
                        }
                    }
                    return failed_entry(at, old, Some(new), restore(&mut pool, changes.len()).err().unwrap_or(error));
                }
            }
        }
    }
    drop(_mutation);
    drop(pool);
    reservations::reset_pages(input.iter().map(|va| va.addr()));
    backing::notify_backing_invalidated(&invalidated);
    1
}

/// Whether newly mapped physical pages are backed by their shared section.
///
/// Every mapping of a physical page is the same memory, and a title reads
/// and writes through whichever mapping it likes. With section backing a
/// second mapping needs no promotion, so a host import's hold can never
/// leave it inaccessible (#456). `TUXBOX_XMEM_PRIVATE_VIEWS=1` restores
/// private backing with lazy promotion of second mappings.
pub(super) fn sections_only() -> bool {
    match SECTIONS.load(Ordering::Relaxed) {
        SECTIONS_ON => true,
        SECTIONS_OFF => false,
        _ => {
            let private = std::env::var_os("TUXBOX_XMEM_PRIVATE_VIEWS").is_some_and(|v| v != "0");
            SECTIONS.store(if private { SECTIONS_OFF } else { SECTIONS_ON }, Ordering::Relaxed);
            !private
        }
    }
}

/// Back physical pages mapped from now on with private memory, unless
/// `TUXBOX_XMEM_PRIVATE_VIEWS` chose the backing. Returns nonzero when new
/// pages are now backed privately.
///
/// The D3D12 provider asks for this on a host whose GPU reads other memory
/// after importing a section, or refuses one: it cannot be given a section
/// page as a GPU tile, and every queue page mapping was refused (#656). It
/// imports private memory directly. Pages already mapped keep their section
/// until they are unmapped everywhere.
#[unsafe(export_name = "TuxBoxPreferPrivateBacking")]
pub extern "system" fn prefer_private_backing() -> i32 {
    if std::env::var_os("TUXBOX_XMEM_PRIVATE_VIEWS").is_none() {
        SECTIONS.store(SECTIONS_OFF, Ordering::Relaxed);
    }
    i32::from(!sections_only())
}

const SECTIONS_ON: u8 = 1;
const SECTIONS_OFF: u8 = 2;
static SECTIONS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests choose the backing mode they check and hold this guard for as long
/// as they map pages, since the mode is process-wide.
#[cfg(test)]
pub(crate) fn backing_mode(sections: bool) -> std::sync::MutexGuard<'static, ()> {
    static MODE: Mutex<()> = Mutex::new(());
    let guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    SECTIONS.store(if sections { SECTIONS_ON } else { SECTIONS_OFF }, Ordering::Relaxed);
    guard
}
