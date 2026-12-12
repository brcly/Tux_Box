//! Private anonymous physical backings and lifetime holds for zero-copy GPU imports (#191).
use super::{PAGE, Pool, shared_pages};
use core::ptr;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_FOUND,
    ERROR_NOT_SUPPORTED,
};
use windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackingRun {
    pub address: u64,
    pub bytes: u64,
}

/// Owned private anonymous allocation backing GPU-only alias pages when no
/// live CPU view covers them.
pub(super) struct PrivateArena {
    base: usize,
    bytes: usize,
    /// The OS records writes to this allocation (`MEM_WRITE_WATCH`).
    watched: bool,
}

impl PrivateArena {
    pub(super) fn new(bytes: usize) -> Result<Arc<Self>, u32> {
        if bytes == 0 || !bytes.is_multiple_of(PAGE) {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let flag = shared_pages::watch_flag(super::tracking::enabled());
        // SAFETY: `ptr::null()` asks the OS for a private anonymous region.
        let allocate =
            |flag| unsafe { VirtualAlloc(ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | flag, PAGE_READWRITE) };
        let mut base = allocate(flag);
        let watched = flag != 0 && !base.is_null();
        if base.is_null() && flag != 0 {
            let error = crate::last_error();
            base = allocate(0);
            if base.is_null() {
                crate::set_last_error(error);
            } else {
                shared_pages::watch_refused();
            }
        }
        if base.is_null() {
            return Err(match crate::last_error() {
                0 => ERROR_NOT_ENOUGH_MEMORY,
                error => error,
            });
        }
        Ok(Arc::new(Self { base: base.addr(), bytes, watched }))
    }

    pub(super) fn base(&self) -> usize {
        self.base
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn watched(&self) -> bool {
        self.watched
    }
}

impl Drop for PrivateArena {
    fn drop(&mut self) {
        if self.base != 0 {
            let _mutation = MappingMutationGuard::enter();
            // SAFETY: `self.base` was committed via `VirtualAlloc(MEM_RESERVE | MEM_COMMIT)` above.
            let _ = unsafe { VirtualFree(self.base as _, 0, MEM_RELEASE) };
        }
    }
}

/// Number of 64 KiB pages in one shared private-arena slab (16 MiB).
const ARENA_SLAB_PAGES: usize = 256;

/// Bump-allocated private arena slab shared across unbacked GPU-only pages.
pub(super) struct ArenaSlab {
    pub(super) arena: Arc<PrivateArena>,
    pub(super) next: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackingOrigin {
    IndependentSection(usize),
    PrivateView(usize),
    PrivateArena(usize),
    SharedSection,
}

#[derive(Clone, Default)]
pub(super) enum PageBacking {
    #[default]
    Unbacked,
    PrivateView(usize),
    PrivateArena {
        arena: Arc<PrivateArena>,
        offset: usize,
    },
    SharedSection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeferredKind {
    PrivatePlaceholder,
    SectionPlaceholder,
    LegacyCommit,
}

pub(super) struct HoldRecord {
    section_views: Vec<Arc<shared_pages::TileView>>,
    pub(super) arenas: Vec<Arc<PrivateArena>>,
    /// The pages this hold keeps mapped.
    pub(super) pinned_views: Vec<usize>,
    /// The pages the host import covers, which the GPU can write.
    ///
    /// A hold can keep more pages mapped than the import covers: a private
    /// span is held whole, because the GPU may import it as one host pointer,
    /// but only the pages the import names can be written by the GPU.
    pub(super) import_views: Vec<usize>,
    /// Individual 64 KiB arena page addresses pinned by this hold.
    pub(super) pinned_arena_pages: Vec<usize>,
    /// The pages resolved. Kept for an import, whose release they hear of.
    pub(super) tokens: Vec<u64>,
    /// A host import may live as long as this hold, so the GPU can write the
    /// memory with no CPU store. False for a short read or write by a caller
    /// that notes its own writes.
    pub(super) import: bool,
}

impl super::Page {
    /// A writable view holding the PFN, independent of guest alias protections
    /// and lifetime, and the page's address in it. The view covers the page's
    /// 2 MiB chunk of its section and is shared with the chunk's other pages
    /// (`Section::chunk_view`).
    fn writable_section_view(&mut self) -> Result<(Arc<shared_pages::TileView>, usize), u32> {
        let (view, address) = self.section.chunk_view(self.offset)?;
        self.tile_view = Arc::downgrade(&view);
        Ok((view, address))
    }
}

fn failure(code: u32) -> i32 {
    crate::set_last_error(code);
    0
}

pub(super) type BackingInvalidationCallback = unsafe extern "system" fn(u64, u64);

static BACKING_INVALIDATION_CB: AtomicUsize = AtomicUsize::new(0);

/// Packed mapping-mutation seqlock: low 16 bits count active mutations, upper
/// 48 bits count half-transitions (incremented on both entry and exit).
static MAPPING_STATE: AtomicU64 = AtomicU64::new(0);
const MAPPING_GEN_STEP: u64 = 1 << 16;

/// Marks a mapping or backing-lifetime mutation in flight for lock-free readers.
pub(super) struct MappingMutationGuard;

impl MappingMutationGuard {
    pub(super) fn enter() -> Self {
        MAPPING_STATE.fetch_add(MAPPING_GEN_STEP | 1, Ordering::SeqCst);
        Self
    }
}

impl Drop for MappingMutationGuard {
    fn drop(&mut self) {
        // Active count is >= 1, so adding `(1 << 16) - 1` bumps generation and decrements active count.
        MAPPING_STATE.fetch_add(MAPPING_GEN_STEP - 1, Ordering::SeqCst);
    }
}

/// Address of the process-wide XMem physical mapping seqlock state atomic.
#[unsafe(export_name = "TuxBoxPhysicalMappingState")]
pub extern "system" fn physical_mapping_state() -> *const AtomicU64 {
    &MAPPING_STATE
}

pub(super) fn notify_backing_invalidated(vas: &[usize]) {
    let raw = BACKING_INVALIDATION_CB.load(Ordering::Acquire);
    if raw == 0 || vas.is_empty() {
        return;
    }
    // SAFETY: `raw` was stored from a valid `BackingInvalidationCallback` pointer.
    let cb: BackingInvalidationCallback = unsafe { core::mem::transmute(raw) };
    for &va in vas {
        // SAFETY: `set_backing_invalidation_callback`'s caller promised the callback may be called with a
        // guest range from any thread (its `# Safety`).
        unsafe { cb(va as u64, PAGE as u64) };
    }
}

pub(super) fn trace_backing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TUXBOX_TRACE_XMEM_BACKING").as_deref() == Ok("1"))
}

impl Pool {
    pub(super) fn has_hold(&self, start: usize, end: usize) -> bool {
        (start..end).step_by(PAGE).any(|va| self.view_holds.get(&va).copied().unwrap_or(0) > 0)
    }

    pub(super) fn arena_page_has_hold(&self, page_addr: usize) -> bool {
        self.arena_holds.get(&page_addr).copied().unwrap_or(0) > 0
    }

    fn allocate_arena_slots(&mut self, pages: usize) -> Result<(Arc<PrivateArena>, usize), u32> {
        let mut kept_empty = false;
        self.arena_slabs.retain_mut(|slab| {
            if Arc::strong_count(&slab.arena) == 1 {
                slab.next = 0;
                if kept_empty {
                    return false;
                }
                kept_empty = true;
            }
            true
        });
        if pages > ARENA_SLAB_PAGES {
            let arena = PrivateArena::new(pages * PAGE)?;
            return Ok((arena, 0));
        }
        for slab in &mut self.arena_slabs {
            if slab.next + pages <= ARENA_SLAB_PAGES {
                let offset = slab.next * PAGE;
                slab.next += pages;
                return Ok((Arc::clone(&slab.arena), offset));
            }
        }
        let arena = PrivateArena::new(ARENA_SLAB_PAGES * PAGE)?;
        self.arena_slabs.push(ArenaSlab { arena: Arc::clone(&arena), next: pages });
        Ok((arena, 0))
    }

    /// Resolve a 64 KiB-aligned guest range into canonical `MEM_PRIVATE` host
    /// runs (promoting GPU-alias-only unbacked tokens into a private arena once)
    /// and a `HoldRecord` that keeps every backing live until released.
    pub(super) fn resolve_backings(
        &mut self,
        address: usize,
        bytes: usize,
    ) -> Result<(Vec<BackingRun>, HoldRecord), u32> {
        let Some(end) = address.checked_add(bytes) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        if address == 0 || bytes == 0 || !address.is_multiple_of(PAGE) || !bytes.is_multiple_of(PAGE) {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let count = bytes / PAGE;
        let mut guest_tokens = Vec::new();
        guest_tokens.try_reserve_exact(count).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        let mut mapped_count = 0usize;
        let mut unmapped_count = 0usize;
        for va in (address..end).step_by(PAGE) {
            match self.mappings.get(&va).copied() {
                Some(token) => {
                    mapped_count += 1;
                    guest_tokens.push((va, token));
                }
                None => unmapped_count += 1,
            }
        }
        if mapped_count == 0 {
            let in_xmem_aperture = (address..end).step_by(PAGE).any(|va| {
                self.deferred_unmaps.contains_key(&va) || self.private_span(va).is_some() || self.aperture(va).is_some()
            });
            return Err(if in_xmem_aperture { ERROR_INVALID_ADDRESS } else { ERROR_NOT_FOUND });
        }
        if unmapped_count != 0 {
            return Err(ERROR_INVALID_ADDRESS);
        }

        let mut seen_unbacked = HashSet::new();
        let mut unbacked = Vec::new();
        for &(_, token) in &guest_tokens {
            let page = &self.pages[&token];
            if matches!(page.backing, PageBacking::Unbacked) && seen_unbacked.insert(token) {
                unbacked.push(token);
            }
        }

        if !unbacked.is_empty() {
            let _mutation = MappingMutationGuard::enter();
            let (arena, base_offset) = self.allocate_arena_slots(unbacked.len())?;
            for (slot, &token) in unbacked.iter().enumerate() {
                let page = &self.pages[&token];
                let dst = (arena.base() + base_offset + slot * PAGE) as *mut u8;
                if !page.saved.is_empty() {
                    // SAFETY: `dst` points into a committed `PAGE`-byte arena slot.
                    unsafe { ptr::copy_nonoverlapping(page.saved.as_ptr(), dst, PAGE) };
                } else if page.has_section_data {
                    // SAFETY: `dst` is a committed `PAGE`-byte arena slot (above), and the page has section
                    // data, which `read_into` needs committed (see its `# Safety` for the reserved-section
                    // exception).
                    unsafe { page.section.read_into(page.offset, dst) }?;
                } else {
                    // Recycled slab slots may hold stale bytes from a freed page.
                    // SAFETY: `dst` points into a committed `PAGE`-byte arena slot.
                    unsafe { ptr::write_bytes(dst, 0, PAGE) };
                }
            }
            for (slot, &token) in unbacked.iter().enumerate() {
                let page = self.pages.get_mut(&token).expect("mapped token exists");
                page.saved = Vec::new();
                page.backing =
                    PageBacking::PrivateArena { arena: Arc::clone(&arena), offset: base_offset + slot * PAGE };
                self.touch(token);
            }
        }

        let mut runs: Vec<BackingRun> = Vec::new();
        let mut section_views = Vec::new();
        let mut last_origin: Option<BackingOrigin> = None;
        let mut pinned_views = Vec::new();
        let mut import_set = HashSet::new();
        let mut import_views: Vec<usize> = Vec::new();
        let mut pinned_arena_pages = Vec::new();
        let mut arena_page_set = HashSet::new();
        let mut arenas: Vec<Arc<PrivateArena>> = Vec::new();
        let mut arena_set = HashSet::new();
        for &(va, token) in &guest_tokens {
            let (host, origin) = match &self.pages[&token].backing {
                PageBacking::PrivateView(view_va) => {
                    // Each PrivateSpan is its own VirtualAlloc reservation/VMA. Never merge
                    // adjacent PrivateView pages from separate spans into one host run, or
                    // amdgpu's userptr import rejects the cross-VMA range with E_OUTOFMEMORY.
                    let span_id = self.private_span(*view_va).map_or(*view_va, |(lo, _)| lo);
                    if import_set.insert(*view_va) {
                        pinned_views.push(*view_va);
                        import_views.push(*view_va);
                    }
                    (*view_va as u64, BackingOrigin::PrivateView(span_id))
                }
                PageBacking::PrivateArena { arena, offset } => {
                    let arena_ptr = Arc::as_ptr(arena) as usize;
                    if arena_set.insert(arena_ptr) {
                        arenas.push(Arc::clone(arena));
                    }
                    let page_addr = arena.base() + *offset;
                    if arena_page_set.insert(page_addr) {
                        pinned_arena_pages.push(page_addr);
                    }
                    (page_addr as u64, BackingOrigin::PrivateArena(arena_ptr))
                }
                PageBacking::SharedSection if self.view_protection(va) != PAGE_READWRITE => {
                    let page = self.pages.get_mut(&token).expect("resolve_backings validated this PFN");
                    let (view, host) = page.writable_section_view()?;
                    section_views.push(view);
                    (host as u64, BackingOrigin::IndependentSection(host))
                }
                PageBacking::SharedSection => {
                    if import_set.insert(va) {
                        pinned_views.push(va);
                        import_views.push(va);
                    }
                    (va as u64, BackingOrigin::SharedSection)
                }
                PageBacking::Unbacked => unreachable!("all unbacked tokens received a PrivateArena"),
            };
            if last_origin == Some(origin)
                && let Some(last) = runs.last_mut()
                && last.address + last.bytes == host
            {
                last.bytes += PAGE as u64;
            } else {
                runs.push(BackingRun { address: host, bytes: PAGE as u64 });
            }
            last_origin = Some(origin);
        }
        let tokens = guest_tokens.into_iter().map(|(_, token)| token).collect();
        Ok((
            runs,
            HoldRecord { section_views, arenas, pinned_views, import_views, pinned_arena_pages, tokens, import: true },
        ))
    }

    fn trace_backing_stats(&self) {
        static CALLS: AtomicU64 = AtomicU64::new(0);
        if !trace_backing_enabled() || (CALLS.fetch_add(1, Ordering::Relaxed) & 255) != 0 {
            return;
        }
        static LAST_LOG: Mutex<Option<Instant>> = Mutex::new(None);
        let now = Instant::now();
        {
            let mut last = LAST_LOG.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = *last
                && now.duration_since(prev) < Duration::from_secs(5)
            {
                return;
            }
            *last = Some(now);
        }
        let mut seen_arenas: HashMap<usize, usize> = HashMap::new();
        for page in self.pages.values() {
            if let PageBacking::PrivateArena { arena, .. } = &page.backing {
                seen_arenas.entry(arena.base()).or_insert_with(|| arena.bytes());
            }
        }
        for record in self.holds.values() {
            for arena in &record.arenas {
                seen_arenas.entry(arena.base()).or_insert_with(|| arena.bytes());
            }
        }
        let arena_bytes: usize = seen_arenas.values().sum();
        let page_mib = (self.pages.len() * PAGE) >> 20;
        let view_mib = (self.view_holds.len() * PAGE) >> 20;
        let arena_mib = arena_bytes >> 20;
        let (runs_total, runs_span, runs_arena, runs_own) = self.scan_run_stats();
        let (calls, rebuilds, lock_ns, rebuild_ns, gww_ns, dirty_pages) = self.tracking.take_scan_trace();
        let msg = format!(
            "TuxBox xmem: backing stats pages={} ({} MiB) holds={} view_holds={} ({} MiB) arena_holds={} live_arenas={} ({} MiB) slabs={} deferred={}\n\0",
            self.pages.len(),
            page_mib,
            self.holds.len(),
            self.view_holds.len(),
            view_mib,
            self.arena_holds.len(),
            seen_arenas.len(),
            arena_mib,
            self.arena_slabs.len(),
            self.deferred_unmaps.len(),
        );
        let scan_msg = format!(
            "TuxBox xmem: scan stats runs={} (span={} arena={} own={}) spans={} targets={} scan_5s(calls={} rebuilds={} lock={:.1}ms rebuild={:.1}ms gww={:.1}ms dirty={})\n\0",
            runs_total,
            runs_span,
            runs_arena,
            runs_own,
            self.private_views.len(),
            self.tracking.targets.len(),
            calls,
            rebuilds,
            lock_ns as f64 / 1_000_000.0,
            rebuild_ns as f64 / 1_000_000.0,
            gww_ns as f64 / 1_000_000.0,
            dirty_pages,
        );
        // Pages by backing, and how full the arena slabs are: a slab's slots
        // are bump-allocated and reused only once the whole slab is free.
        let mut kinds = [0usize; 4];
        let mut saved = 0usize;
        let mut in_slabs = 0usize;
        let slab_bases: HashSet<usize> = self.arena_slabs.iter().map(|slab| slab.arena.base()).collect();
        for page in self.pages.values() {
            saved += usize::from(!page.saved.is_empty());
            kinds[match &page.backing {
                PageBacking::SharedSection => 0,
                PageBacking::PrivateView(_) => 1,
                PageBacking::PrivateArena { arena, .. } => {
                    in_slabs += usize::from(slab_bases.contains(&arena.base()));
                    2
                }
                PageBacking::Unbacked => 3,
            }] += 1;
        }
        let slab_used: usize = self.arena_slabs.iter().map(|slab| slab.next).sum();
        let kinds_msg = format!(
            "TuxBox xmem: backing kinds section={} private_view={} arena={} unbacked={} saved_copies={}; slabs: live pages {} \
             of {} slots used, {} slots\n\0",
            kinds[0],
            kinds[1],
            kinds[2],
            kinds[3],
            saved,
            in_slabs,
            slab_used,
            self.arena_slabs.len() * ARENA_SLAB_PAGES,
        );
        // SAFETY: all three strings are nul-terminated.
        unsafe {
            OutputDebugStringA(msg.as_ptr());
            OutputDebugStringA(scan_msg.as_ptr());
            OutputDebugStringA(kinds_msg.as_ptr());
        };
    }

    pub(super) fn commit_hold(&mut self, mut record: HoldRecord) -> Result<u64, u32> {
        if !record.import {
            record.tokens = Vec::new();
        }
        if record.import {
            let tracking = &mut self.tracking;
            tracking.import_views.try_reserve(record.import_views.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            tracking.import_arenas.try_reserve(record.pinned_arena_pages.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            for &va in &record.import_views {
                *tracking.import_views.entry(va).or_insert(0) += 1;
            }
            for &page_addr in &record.pinned_arena_pages {
                *tracking.import_arenas.entry(page_addr).or_insert(0) += 1;
            }
            // The GPU can now write these pages without a CPU store.
            for index in 0..record.tokens.len() {
                self.touch(record.tokens[index]);
            }
        }
        self.next_hold += 1;
        let id = self.next_hold;
        self.holds.try_reserve(1).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        self.view_holds.try_reserve(record.pinned_views.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        self.arena_holds.try_reserve(record.pinned_arena_pages.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for &va in &record.pinned_views {
            *self.view_holds.entry(va).or_insert(0) += 1;
        }
        for &page_addr in &record.pinned_arena_pages {
            *self.arena_holds.entry(page_addr).or_insert(0) += 1;
        }
        self.holds.insert(id, record);
        self.trace_backing_stats();
        Ok(id)
    }

    pub(super) fn release_hold(&mut self, id: u64) -> Option<Vec<Arc<PrivateArena>>> {
        let record = self.holds.remove(&id)?;
        drop(record.section_views);
        if record.import {
            // A watch over these pages is checked once more, and its rearm
            // finds them free of the import.
            for token in &record.tokens {
                self.touch(*token);
            }
            let tracking = &mut self.tracking;
            for va in &record.import_views {
                if let Some(count) = tracking.import_views.get_mut(va) {
                    *count -= 1;
                    if *count == 0 {
                        tracking.import_views.remove(va);
                    }
                }
            }
            for &page_addr in &record.pinned_arena_pages {
                if let Some(count) = tracking.import_arenas.get_mut(&page_addr) {
                    *count -= 1;
                    if *count == 0 {
                        tracking.import_arenas.remove(&page_addr);
                    }
                }
            }
        }
        for &page_addr in &record.pinned_arena_pages {
            if let Some(count) = self.arena_holds.get_mut(&page_addr) {
                *count -= 1;
                if *count == 0 {
                    self.arena_holds.remove(&page_addr);
                }
            }
        }
        let has_deferred = !self.deferred_unmaps.is_empty();
        let mut released_vas = Vec::new();
        let mut unheld_live = Vec::new();
        for &va in &record.pinned_views {
            if let Some(count) = self.view_holds.get_mut(&va) {
                *count -= 1;
                if *count == 0 {
                    self.view_holds.remove(&va);
                    if has_deferred && self.deferred_unmaps.contains_key(&va) {
                        released_vas.push(va);
                    } else if self.mappings.contains_key(&va) && self.private_span(va).is_some() {
                        unheld_live.push(va);
                    }
                }
            }
        }
        if !released_vas.is_empty() || !unheld_live.is_empty() {
            let _mutation = MappingMutationGuard::enter();
            if !released_vas.is_empty() {
                self.flush_deferred_unmaps(&released_vas);
            }
            for va in unheld_live {
                self.mask_released_secondary_alias(va);
            }
        }
        self.trace_backing_stats();
        Some(record.arenas)
    }

    fn flush_deferred_unmaps(&mut self, released_vas: &[usize]) {
        if self.deferred_unmaps.is_empty() || released_vas.is_empty() {
            return;
        }
        let mut section_spans_to_clean: HashMap<usize, usize> = HashMap::new();
        let mut legacy_or_single = Vec::new();
        for &va in released_vas {
            if self.view_holds.contains_key(&va) {
                continue;
            }
            let Some(&kind) = self.deferred_unmaps.get(&va) else {
                continue;
            };
            match kind {
                DeferredKind::LegacyCommit => legacy_or_single.push((va, kind)),
                DeferredKind::SectionPlaceholder => {
                    if let Some((&lo, &hi)) = self.views.range(..=va).next_back()
                        && va < hi
                    {
                        section_spans_to_clean.insert(lo, hi);
                    } else {
                        legacy_or_single.push((va, kind));
                    }
                }
                DeferredKind::PrivatePlaceholder => {
                    if let Some((lo, mut span)) = self.private_span(va) {
                        self.deferred_unmaps.remove(&va);
                        span.deferred -= 1;
                        if span.mapped == 0 && span.deferred == 0 && !self.has_hold(lo, span.end) {
                            if let Some((base, extent)) = self.aperture(lo)
                                && shared_pages::unmap_private_range(lo, span.end - lo).is_ok()
                            {
                                self.private_views.remove(&lo);
                                self.release_aperture_pages(base, extent, (span.end - lo) / PAGE);
                            } else {
                                span.deferred += 1;
                                self.private_views.insert(lo, span);
                                self.deferred_unmaps.insert(va, kind);
                            }
                        } else if shared_pages::decommit_private_range(va, PAGE).is_ok() {
                            self.private_views.insert(lo, span);
                        } else {
                            span.deferred += 1;
                            self.private_views.insert(lo, span);
                            self.deferred_unmaps.insert(va, kind);
                        }
                    }
                }
            }
        }
        for (va, kind) in legacy_or_single {
            if self.view_holds.contains_key(&va) {
                continue;
            }
            match kind {
                DeferredKind::LegacyCommit => {
                    // SAFETY: `va` is a deferred page of a title's legacy reservation (the memory contract)
                    // whose hold is gone (checked above); its bytes were saved when it was unmapped.
                    if unsafe { VirtualFree(va as _, PAGE, MEM_DECOMMIT) } != 0 {
                        self.deferred_unmaps.remove(&va);
                    }
                }
                DeferredKind::SectionPlaceholder => {
                    if let Some((base, extent)) = self.aperture(va)
                        && shared_pages::unmap(va).is_ok()
                    {
                        self.deferred_unmaps.remove(&va);
                        self.release_aperture_pages(base, extent, 1);
                    }
                }
                DeferredKind::PrivatePlaceholder => {}
            }
        }
        for (lo, hi) in section_spans_to_clean {
            if self.has_hold(lo, hi) {
                continue;
            }
            self.reconcile_deferred_section_span(lo, hi);
        }
    }

    pub(super) fn release_aperture_pages(&mut self, base: usize, extent: usize, count: usize) {
        if let Some(entry) = self.apertures.get_mut(&base) {
            if entry.1 <= count {
                if shared_pages::coalesce(base, extent).is_ok() {
                    self.apertures.remove(&base);
                } else {
                    entry.1 = 0;
                }
            } else {
                entry.1 -= count;
            }
        }
    }

    fn reconcile_deferred_section_span(&mut self, lo: usize, hi: usize) {
        let Some((base, extent)) = self.aperture(lo) else {
            return;
        };
        let live_runs = self.collect_live_runs(lo, hi);
        let Some(&first_token) = live_runs.first().and_then(|&(a, _)| self.mappings.get(&a)) else {
            if shared_pages::unmap(lo).is_ok() {
                for va in (lo..hi).step_by(PAGE) {
                    self.deferred_unmaps.remove(&va);
                }
                self.views.remove(&lo);
                self.release_aperture_pages(base, extent, (hi - lo) / PAGE);
            }
            return;
        };
        let section = Arc::clone(&self.pages[&first_token].section);
        let first_offset = self.pages[&first_token].offset;
        let run_base_va = live_runs[0].0;
        if shared_pages::unmap(lo).is_err() {
            return;
        }
        for va in (lo..hi).step_by(PAGE) {
            self.deferred_unmaps.remove(&va);
        }
        self.views.remove(&lo);
        let mut restored_pages = 0usize;
        for &(r_lo, r_hi) in &live_runs {
            let offset = first_offset + u64::try_from(r_lo - run_base_va).expect("64-bit usize");
            if let Ok(info) = shared_pages::region(r_lo)
                && shared_pages::isolate_range(r_lo, r_hi - r_lo, &info).is_ok()
                && section.map_range(offset, r_lo, r_hi - r_lo, self.view_protection(r_lo)).is_ok()
            {
                self.views.insert(r_lo, r_hi);
                restored_pages += (r_hi - r_lo) / PAGE;
            }
        }
        let dropped = (hi - lo) / PAGE - restored_pages;
        if dropped > 0 {
            self.release_aperture_pages(base, extent, dropped);
        }
    }

    pub(super) fn collect_live_runs(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut cur_start: Option<usize> = None;
        for va in (lo..hi).step_by(PAGE) {
            if !self.deferred_unmaps.contains_key(&va) && self.mappings.contains_key(&va) {
                cur_start.get_or_insert(va);
            } else if let Some(start) = cur_start.take() {
                runs.push((start, va));
            }
        }
        if let Some(start) = cur_start {
            runs.push((start, hi));
        }
        runs
    }
}

/// Resolve a 64 KiB-aligned guest range to one contiguous `MEM_PRIVATE` host
/// range and pin its backing until `TuxBoxReleasePhysicalBacking(hold)`.
///
/// # Safety
/// `backing` and `hold` must be writable 8-byte aligned outputs.
#[unsafe(export_name = "TuxBoxAcquirePhysicalBacking")]
pub unsafe extern "system" fn acquire_physical_backing(
    address: u64,
    bytes: u64,
    backing: *mut u64,
    hold: *mut u64,
) -> i32 {
    // A host import pins the page at the title's address, as `acquire_counted`'s does: a page at home
    // leaves it first. There the address maps its copy in video memory, and the GPU reads zeros
    // through a host import of that (run 428: an indirect dispatch's arguments, then a hang).
    if let (Ok(at), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) {
        let reaches = {
            let pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
            super::vram_guard::hold_tokens(&pool, at, at.saturating_add(len))
        };
        super::vram_guard::before_import(&reaches);
    }
    // SAFETY: both output pointers meet acquire_contiguous's contract.
    unsafe { acquire_contiguous(address, bytes, backing, hold, false) }
}

/// Resolve one GPU tile. A section-backed page gets its own held view so a
/// title can replace the CPU mapping while the GPU still uses the old PFN.
///
/// # Safety
/// `backing` and `hold` must be writable 8-byte outputs.
#[unsafe(export_name = "TuxBoxAcquireGpuTileBacking")]
pub unsafe extern "system" fn acquire_gpu_tile(address: u64, bytes: u64, backing: *mut u64, hold: *mut u64) -> i32 {
    if bytes != PAGE as u64 {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: both output pointers meet acquire_contiguous's contract.
    unsafe { acquire_contiguous(address, bytes, backing, hold, true) }
}

/// # Safety
/// Both output pointers must be null or writable. For a tile, bytes is one
/// 64 KiB page.
unsafe fn acquire_contiguous(address: u64, bytes: u64, backing: *mut u64, hold: *mut u64, tile: bool) -> i32 {
    if backing.is_null() || hold.is_null() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    let (Ok(addr), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) else {
        return failure(ERROR_INVALID_PARAMETER);
    };
    let mut pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
    let (runs, mut record) = match pool.resolve_backings(addr, len) {
        Ok(ok) => ok,
        Err(error) => return failure(error),
    };
    if runs.len() != 1 {
        return failure(ERROR_NOT_SUPPORTED);
    }
    let mut host = runs[0].address;
    if tile {
        // The GPU imports the whole private span as one host pointer, so every page of
        // the span must stay mapped and unchanged while the GPU can read it: the pages
        // beside the one asked for are released or re-protected on their own, and the
        // kernel then refuses the submission. The span is the unit that is released,
        // so the hold covers all of it.
        if let Ok(host) = usize::try_from(host)
            && let Some((lo, span)) = pool.private_span(host)
        {
            for page in (lo..span.end).step_by(PAGE) {
                if !record.pinned_views.contains(&page) {
                    record.pinned_views.push(page);
                }
            }
        }
        let token = record.tokens[0];
        let page = pool.pages.get_mut(&token).expect("resolve_backings found this PFN under the pool lock");
        if matches!(page.backing, PageBacking::SharedSection) {
            let (view, address) = match page.writable_section_view() {
                Ok(view) => view,
                Err(error) => return failure(error),
            };
            host = address as u64;
            record.pinned_views.clear();
            record.import_views.clear();
            if record.section_views.is_empty() {
                record.section_views.push(view);
            }
        }
        // A watch at the tile's address names this page (`tracking`).
        if let Ok(at) = usize::try_from(host) {
            pool.note_tile_host(at, token);
        }
    }
    let cookie = match pool.commit_hold(record) {
        Ok(cookie) => cookie,
        Err(error) => return failure(error),
    };
    // SAFETY: `backing` and `hold` are non-null (checked above), aligned and writable (`# Safety`).
    unsafe {
        backing.write_unaligned(host);
        hold.write_unaligned(cookie);
    }
    1
}

/// Resolve a 64 KiB-aligned guest range to an ordered slice of 64 KiB-aligned
/// `MEM_PRIVATE` host runs and pin all backings under a single `hold`.
///
/// # Safety
/// `count` and `hold` must be writable; `runs` must hold `*count` entries on
/// entry when non-null.
#[unsafe(export_name = "TuxBoxAcquirePhysicalBackingRuns")]
pub unsafe extern "system" fn acquire_physical_backing_runs(
    address: u64,
    bytes: u64,
    runs: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
) -> i32 {
    // SAFETY: this export's `# Safety` is `acquire_runs`'s.
    unsafe { acquire_counted(address, bytes, runs, count, hold, true) }
}

/// `TuxBoxAcquirePhysicalBackingRuns` for a caller that reads or writes the
/// memory itself and releases the hold straight away. Two things differ.
///
/// Write watches over the pages stay tracked, which a hold for a host import
/// ends: a caller that writes through this hold calls
/// `TuxBoxNotePhysicalWrite` afterwards.
///
/// A range with unmapped pages is not refused, as long as one page is mapped:
/// a stretch with nothing mapped comes back as a run whose address is zero. A
/// title leaves the large mips of a streamed texture unmapped, and the rest of
/// the texture is still there to read.
///
/// # Safety
/// As `TuxBoxAcquirePhysicalBackingRuns`.
#[unsafe(export_name = "TuxBoxAcquirePhysicalAccess")]
pub unsafe extern "system" fn acquire_physical_access(
    address: u64,
    bytes: u64,
    runs: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
) -> i32 {
    // SAFETY: this export's `# Safety` is `acquire_runs`'s.
    unsafe { acquire_counted(address, bytes, runs, count, hold, false) }
}

/// `acquire_runs` for a caller that may reach the pages through XMem's own
/// views, which a guard on a page whose bytes live in a GPU copy does not
/// cover: until the hold goes the copy is not refreshed (`vram_guard`),
/// since the caller may write through those views. For physical access the
/// copy's bytes come in first and the copy ends. An import does not wait for
/// that: a copy going back runs behind GPU work that may wait for the
/// importing thread, and the import's claim (`TuxBoxVramClaim`) ends the copy
/// in order with the GPU work instead.
///
/// # Safety
/// As `acquire_runs`.
unsafe fn acquire_counted(
    address: u64,
    bytes: u64,
    runs: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
    import: bool,
) -> i32 {
    let Some((guarded, writing)) = usize::try_from(address).ok().zip(usize::try_from(bytes).ok()).map(|(at, len)| {
        let pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
        let span = at.saturating_add(len);
        (super::vram_guard::hold_tokens(&pool, at, span), super::vram_guard::tokens_in(&pool, at, span))
    }) else {
        // SAFETY: the caller's contract.
        return unsafe { acquire_runs(address, bytes, runs, count, hold, import) };
    };
    super::vram_guard::kernel_write(&writing, true);
    if import {
        super::vram_guard::before_import(&guarded);
    } else {
        super::vram_guard::kernel_access(guarded, false);
    }
    // SAFETY: the caller's contract.
    let acquired = unsafe { acquire_runs(address, bytes, runs, count, hold, import) };
    // SAFETY: `hold` is writable (the caller's contract); a failed call left it as it was.
    let cookie = if acquired != 0 { unsafe { hold.read() } } else { 0 };
    super::vram_guard::physical_hold(cookie, writing);
    acquired
}

impl Pool {
    /// `resolve_backings` over the mapped stretches of a range, with a run at
    /// address zero for each stretch where nothing is mapped.
    fn resolve_mapped_backings(&mut self, address: usize, bytes: usize) -> Result<(Vec<BackingRun>, HoldRecord), u32> {
        let whole = self.resolve_backings(address, bytes);
        if !matches!(whole, Err(ERROR_INVALID_ADDRESS)) {
            return whole;
        }
        let end = address + bytes;
        let mut runs: Vec<BackingRun> = Vec::new();
        let mut record = HoldRecord {
            section_views: Vec::new(),
            arenas: Vec::new(),
            pinned_views: Vec::new(),
            import_views: Vec::new(),
            pinned_arena_pages: Vec::new(),
            tokens: Vec::new(),
            import: false,
        };
        let mut at = address;
        while at < end {
            let mapped = self.mappings.contains_key(&at);
            let mut stop = at + PAGE;
            while stop < end && self.mappings.contains_key(&stop) == mapped {
                stop += PAGE;
            }
            if mapped {
                let (found, part) = self.resolve_backings(at, stop - at)?;
                runs.try_reserve(found.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
                runs.extend(found);
                record.section_views.extend(part.section_views);
                record.arenas.extend(part.arenas);
                record.pinned_views.extend(part.pinned_views);
                record.import_views.extend(part.import_views);
                record.pinned_arena_pages.extend(part.pinned_arena_pages);
            } else {
                runs.try_reserve(1).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
                runs.push(BackingRun { address: 0, bytes: (stop - at) as u64 });
            }
            at = stop;
        }
        if runs.iter().all(|run| run.address == 0) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        // Two stretches can share a pinned view or an arena; count each once.
        record.pinned_views.sort_unstable();
        record.pinned_views.dedup();
        record.import_views.sort_unstable();
        record.import_views.dedup();
        record.pinned_arena_pages.sort_unstable();
        record.pinned_arena_pages.dedup();
        record.arenas.sort_unstable_by_key(|arena| arena.base());
        record.arenas.dedup_by_key(|arena| arena.base());
        Ok((runs, record))
    }
}

/// # Safety
///
/// As `TuxBoxAcquirePhysicalBackingRuns`: `count` and `hold` must be null or writable, and `runs`, when
/// non-null, writable for `*count` entries.
unsafe fn acquire_runs(
    address: u64,
    bytes: u64,
    runs: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
    import: bool,
) -> i32 {
    if count.is_null() || hold.is_null() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    let (Ok(addr), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) else {
        return failure(ERROR_INVALID_PARAMETER);
    };
    let mut pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
    let resolved = if import { pool.resolve_backings(addr, len) } else { pool.resolve_mapped_backings(addr, len) };
    let (resolved, mut record) = match resolved {
        Ok(ok) => ok,
        Err(error) => return failure(error),
    };
    record.import = import;
    let Ok(needed) = u32::try_from(resolved.len()) else { return failure(ERROR_INVALID_PARAMETER) };
    // SAFETY: `count` is non-null (checked above) and readable and writable (`# Safety`); the read is
    // unaligned.
    let capacity = unsafe { count.read_unaligned() } as usize;
    // SAFETY: `count` is non-null (checked above) and writable (`# Safety`); the write is unaligned.
    unsafe { count.write_unaligned(needed) };
    if capacity < resolved.len() || runs.is_null() {
        return failure(ERROR_MORE_DATA);
    }
    let cookie = match pool.commit_hold(record) {
        Ok(cookie) => cookie,
        Err(error) => return failure(error),
    };
    for (i, run) in resolved.iter().enumerate() {
        // SAFETY: `runs` is non-null and holds `capacity` entries (`# Safety`), and `i < resolved.len() <=
        // capacity` (checked above).
        unsafe { runs.add(i).write_unaligned(*run) };
    }
    // SAFETY: `hold` is non-null (checked above) and writable (`# Safety`); the write is unaligned.
    unsafe { hold.write_unaligned(cookie) };
    1
}

/// Release a hold obtained from `TuxBoxAcquirePhysicalBacking` or
/// `TuxBoxAcquirePhysicalBackingRuns`.
#[unsafe(export_name = "TuxBoxReleasePhysicalBacking")]
pub extern "system" fn release_physical_backing(hold: u64) {
    if hold == 0 {
        return;
    }
    super::vram_guard::physical_release(hold);
    let arenas = {
        let mut pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.release_hold(hold)
    };
    drop(arenas);
}

/// Read-only check returning `1` when every 64 KiB page in `address..address+bytes`
/// is currently mapped in `Pool` without allocating or pinning any backing.
#[unsafe(export_name = "TuxBoxIsPhysicalBacked")]
pub extern "system" fn is_physical_backed(address: u64, bytes: u64) -> i32 {
    let (Ok(addr), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) else {
        return 0;
    };
    let Some(end) = addr.checked_add(len) else {
        return 0;
    };
    if addr == 0 || len == 0 || !addr.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return 0;
    }
    let pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
    i32::from((addr..end).step_by(PAGE).all(|va| pool.mappings.contains_key(&va)))
}

/// Bytes of `address..address+bytes` by backing, in the order of
/// [`CLASSIFY_KINDS`]: pages with a private CPU view, a private arena, a shared
/// section or no backing yet, pages XMem does not map there, and how many of the
/// backed pages are under a hold (a host import or a transient read).
pub const CLASSIFY_KINDS: usize = 6;

/// Read-only classification of a guest range for profiling. Fails with
/// `ERROR_NOT_FOUND` when no page of the range is XMem's.
///
/// # Safety
/// `output` must be a writable array of [`CLASSIFY_KINDS`] `u64`s.
#[unsafe(export_name = "TuxBoxClassifyPhysicalRange")]
pub unsafe extern "system" fn classify_physical_range(
    address: u64,
    bytes: u64,
    output: *mut [u64; CLASSIFY_KINDS],
) -> i32 {
    let (Ok(addr), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) else {
        return failure(ERROR_INVALID_PARAMETER);
    };
    if output.is_null() || len == 0 {
        return failure(ERROR_INVALID_PARAMETER);
    }
    let start = addr & !(PAGE - 1);
    let Some(end) = addr.checked_add(len).and_then(|end| end.checked_next_multiple_of(PAGE)) else {
        return failure(ERROR_INVALID_PARAMETER);
    };
    let mut kinds = [0u64; CLASSIFY_KINDS];
    let pool = super::POOL.lock().unwrap_or_else(|e| e.into_inner());
    for va in (start..end).step_by(PAGE) {
        let Some(page) = pool.mappings.get(&va).and_then(|token| pool.pages.get(token)) else {
            kinds[4] += PAGE as u64;
            continue;
        };
        let (kind, held) = match &page.backing {
            PageBacking::PrivateView(view) => (0, pool.view_holds.contains_key(view)),
            PageBacking::PrivateArena { arena, offset } => (1, pool.arena_page_has_hold(arena.base() + *offset)),
            PageBacking::SharedSection => (2, page.tile_view.strong_count() != 0 || pool.view_holds.contains_key(&va)),
            PageBacking::Unbacked => (3, false),
        };
        kinds[kind] += PAGE as u64;
        if held {
            kinds[5] += PAGE as u64;
        }
    }
    drop(pool);
    if kinds[4] == (end - start) as u64 {
        return failure(ERROR_NOT_FOUND);
    }
    // SAFETY: `output` is non-null (checked above) and writable for `CLASSIFY_KINDS` `u64`s (`# Safety`).
    unsafe { output.write_unaligned(kinds) };
    1
}

/// Register or clear the callback notified when lazy section promotion retires
/// a held `PrivateArena` backing at one or more guest virtual addresses.
///
/// # Safety
///
/// `callback` must be safe to call with a guest address and length, from any
/// thread, until it is replaced.
#[unsafe(export_name = "TuxBoxSetBackingInvalidationCallback")]
pub unsafe extern "system" fn set_backing_invalidation_callback(callback: Option<BackingInvalidationCallback>) {
    BACKING_INVALIDATION_CB.store(callback.map_or(0, |f| f as usize), Ordering::Release);
}

#[cfg(test)]
#[path = "../tests/physical_backing.rs"]
mod tests;
