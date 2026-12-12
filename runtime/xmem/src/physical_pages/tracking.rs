//! Which physical pages may have been written since a caller last looked?
//!
//! The D3D12 provider keeps a desktop image for every texture the title places
//! in its own memory, and must upload a texture again when the title writes
//! it. Reading and digesting every texture before every batch costs hundreds
//! of milliseconds once tens of thousands are live. XMem owns every mapping of
//! a physical page, so it can say which textures need that check.
//!
//! A caller watches a guest range and gets a cell it reads with one atomic
//! load. Zero means that no CPU write has reached the range's bytes since the
//! caller last rearmed the watch. Otherwise the caller rearms and reads the
//! bytes, in that order.
//!
//! Writes are found by the OS: private views and arenas are allocated with
//! `MEM_WRITE_WATCH`, and a scan asks `GetWriteWatch` which host pages were
//! written and resets them in the same call. That covers every CPU store and
//! kernel write (`ReadFile`, `WriteProcessMemory`) with no fault handler of
//! ours. It does not cover a GPU writing through a host-pointer import, so a
//! page under an import hold is not tracked. Nor is a section-backed page,
//! which has several writable views of which only private memory can be
//! watched, a page in a reservation of the title's own, or memory that is not
//! XMem's. A range with such a page says so in its cell, and its caller checks
//! it every time, as before.
//!
//! A page of an XMem aperture with nothing mapped has no bytes to write. A
//! title leaves the large mips of a streamed texture that way. Such a page
//! does not stop the rest of its range being tracked: the range waits on the
//! address, and a mapping that arrives there marks it written.
//!
//! # Why no write is missed
//!
//! Let a range be clean when its cell is zero. Three rules keep a clean range
//! equal to what its caller last read:
//!
//! 1. *A page is scanned from the moment a clean range depends on it.* A rearm
//!    resolves each page to its host memory and adds that to the scan list
//!    before it returns, so before the caller reads. A page new to the list
//!    has its watch reset then: writes from before the rearm are in the bytes
//!    the caller is about to read, and writes after it are reported by a later
//!    scan, because nothing but a scan resets a listed page.
//! 2. *A scan loses nothing.* `GetWriteWatch` with the reset flag reports and
//!    resets a page in one step, so a store either precedes the reset and is
//!    reported by this scan, or follows it and is reported by the next. Every
//!    range over a reported page is marked written before the scan returns.
//!    The scan and every rearm run under the pool lock, so a rearm cannot
//!    clear a mark that a scan is still delivering.
//! 3. *A range stops being clean before its bytes move.* Whatever changes
//!    where a watched page's bytes live or who else can write them (map,
//!    unmap, alias updates, promotion to a section, a new arena, an import
//!    hold, free) marks every range over that page written under the same
//!    pool lock, and takes the page off the scan list. So does a mapping that
//!    arrives at an address a range waits on. The next rearm resolves the
//!    range again.
//!
//! # Pages under a host import
//!
//! The GPU writes imported memory with no CPU store, so by default a page
//! under an import hold is not tracked. Whether its CPU side can still be
//! watched depends on the host. On some, importing pins the pages once and the
//! OS goes on reporting CPU stores and nothing else. On others every
//! submission touches every imported page for writing, so each scan would
//! report them all, and each reset would make the next submission fault on
//! each page. The provider probes which it is and says so through
//! `TuxBoxWatchHeldPages`. Where the CPU side is watched, a range with a held
//! page carries [`HELD`] in its cell instead of [`UNTRACKED`]: no CPU write
//! reached it, and whether the GPU wrote it is for the provider to say, which
//! records its own GPU writes.
//!
//! # Memory XMem allocated outright
//!
//! Some title allocations are plain committed memory that XMem allocates
//! itself rather than physical pages it maps. Those are allocated with a
//! write watch too and tracked at their own address. The title frees them
//! without telling XMem, so a rearm checks that the region is still the one
//! XMem made, and a scan that the OS refuses marks its ranges written.
//!
//! A rearm clears the mark before the caller reads. A store that lands while
//! the caller reads is therefore not lost: it is after the last reset of its
//! page, so the next scan reports it and the range is read again.
use super::backing::PageBacking;
use super::{PAGE, POOL, Pool};
use core::ffi::c_void;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use windows_sys::Win32::System::Memory::{GetWriteWatch, ResetWriteWatch};

/// Cell bit: a write may have reached the range since its last rearm.
pub const WRITTEN: u32 = 1;
/// Cell bit: a page of the range cannot be tracked, so check it every time.
pub const UNTRACKED: u32 = 2;

/// Cell bit: no CPU write reached the range, but a page of it is under a host
/// import, which the GPU can write. Only set where `TuxBoxWatchHeldPages`
/// allowed it, and never together with [`UNTRACKED`].
pub const HELD: u32 = 4;
/// Cell bit: a page of the range is not monitored by an XMem Watch handle
/// (unmapped outside an empty aperture page, plain XMem allocation, or
/// unbacked/unwatched backing), so cached mappings cannot rely solely on the
/// watch cell for invalidation. Set only alongside [`UNTRACKED`].
pub const UNMONITORED: u32 = 8;

/// Why a rearmed range is not tracked. Zero is tracked.
pub const REASON_UNMAPPED: u32 = 1;
pub const REASON_SECTION: u32 = 2;
pub const REASON_HELD: u32 = 3;
pub const REASON_UNWATCHED: u32 = 4;
pub const REASON_UNBACKED: u32 = 5;
/// Not a refusal: the range is tracked for CPU writes, with a page under a
/// host import. Its cell carries [`HELD`].
pub const REASON_HELD_WATCHED: u32 = 6;

/// The stand-in token of a page of memory XMem allocated outright, which has
/// no physical page token. Real tokens count up from one.
fn plain_token(at: usize) -> u64 {
    !((at / PAGE) as u64)
}

fn plain_page(token: u64) -> Option<usize> {
    (token > u64::MAX / 2).then(|| usize::try_from(!token).expect("64-bit usize") * PAGE)
}

const WRITE_WATCH_FLAG_RESET: u32 = 1;
/// Listed pages of one allocation this many pages apart or closer are scanned
/// as one run, with the pages between them. Each run is a call to the OS,
/// and a batch can have twelve thousand. What the OS reports for the pages
/// between is dropped: no range depends on them.
const BRIDGE: usize = 8 * PAGE;
/// Written host pages taken per `GetWriteWatch` call.
const SCAN_BUFFER: usize = 4096;

/// `TUXBOX_PLACEMENT_WATCH=0` leaves private memory unwatched and refuses
/// every watch, so callers check everything as they did before.
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TUXBOX_PLACEMENT_WATCH").as_deref() != Ok("0"))
}

struct Handle {
    start: usize,
    pages: usize,
    /// The bytes asked for, inside the pages: a write the provider notes
    /// elsewhere on them leaves the range alone.
    bytes: core::ops::Range<usize>,
    /// The exported pointer stays valid when the handle table moves or grows.
    cell: Arc<AtomicU32>,
    /// True after `rearm` found every page watchable (not `UNTRACKED`).
    tracked: bool,
    /// The token of each page at the last rearm, zero where none was mapped.
    tokens: Vec<u64>,
    /// The unmapped addresses of the range it waits on for a mapping.
    waiting: Vec<usize>,
}

impl Handle {
    /// Whether a byte of `span` of `token`'s page is one the range asked for,
    /// wherever the range has that page. Only its first and last pages can
    /// hold bytes it did not ask for, so a scan's marks, which take whole
    /// pages, never walk its tokens: a range can have thousands.
    fn covers(&self, token: u64, span: &core::ops::Range<usize>) -> bool {
        if span.start == 0 && span.end >= PAGE {
            return true;
        }
        let last = self.tokens.len().saturating_sub(1);
        let partial = |index: usize| {
            let page = self.start + index * PAGE;
            let from = self.bytes.start.max(page) - page;
            let to = self.bytes.end.min(page + PAGE).saturating_sub(page);
            from < span.end && span.start < to
        };
        let (first_page, last_page) = (self.tokens.first() == Some(&token), self.tokens.get(last) == Some(&token));
        if !first_page && !last_page {
            // The range watches the token, so it is one of its whole pages.
            return true;
        }
        first_page && partial(0) || last_page && partial(last) || last > 1 && self.tokens[1..last].contains(&token)
    }
}

#[derive(Default)]
struct Watched {
    handles: Vec<u64>,
    /// The host page on the scan list for this token.
    target: Option<usize>,
}

/// A stretch of the scan list inside one OS allocation.
struct Run {
    start: usize,
    bytes: usize,
    /// Index of the first page's token in `Tracking::run_tokens`.
    first: usize,
}

#[derive(Default)]
pub(super) struct ScanTrace {
    calls: AtomicU64,
    rebuilds: AtomicU64,
    lock_ns: AtomicU64,
    rebuild_ns: AtomicU64,
    gww_ns: AtomicU64,
    dirty_pages: AtomicU64,
}

#[derive(Default)]
pub(super) struct Tracking {
    next: u64,
    handles: HashMap<u64, Handle>,
    watched: HashMap<u64, Watched>,
    /// Unmapped aperture pages, and the ranges to mark when one is mapped.
    waiting: HashMap<usize, Vec<u64>>,
    /// The scan list: host page to the token whose bytes it holds.
    pub(super) targets: BTreeMap<usize, u64>,
    /// Listed host pages that are single section views armed by
    /// `section_watch` rather than watched by the OS.
    sections: HashSet<usize>,
    /// `targets` as runs, rebuilt when `stale`.
    runs: Vec<Run>,
    run_tokens: Vec<u64>,
    stale: bool,
    /// Host addresses out of `GetWriteWatch`.
    buffer: Vec<usize>,
    /// Import holds by the host view page or arena base they pin.
    pub(super) import_views: HashMap<usize, usize>,
    pub(super) import_arenas: HashMap<usize, usize>,
    /// Whether pages under an import hold keep their CPU write watch. Unset
    /// until the provider says; a single no is final.
    held_watch: Option<bool>,
    /// Plain memory XMem allocated with a write watch of its own: base to end.
    own: BTreeMap<usize, usize>,
    /// The addresses `TuxBoxAcquireGpuTileBacking` gave out, each to the token
    /// whose bytes a GPU tile reads there. Trusted only while the page still
    /// shows its bytes there (`tile_token`).
    tile_hosts: HashMap<usize, u64>,
    /// The length at which stale `tile_hosts` are dropped next.
    tile_hosts_prune: usize,
    pub(super) scan_trace: ScanTrace,
    #[cfg(test)]
    pub(super) scan_buffer: usize,
    #[cfg(test)]
    pub(super) scan_calls: u64,
    /// Section pages a scan looked at, for tests.
    #[cfg(test)]
    pub(super) section_visits: u64,
}

impl Tracking {
    pub(super) fn take_scan_trace(&self) -> (u64, u64, u64, u64, u64, u64) {
        (
            self.scan_trace.calls.swap(0, Ordering::Relaxed),
            self.scan_trace.rebuilds.swap(0, Ordering::Relaxed),
            self.scan_trace.lock_ns.swap(0, Ordering::Relaxed),
            self.scan_trace.rebuild_ns.swap(0, Ordering::Relaxed),
            self.scan_trace.gww_ns.swap(0, Ordering::Relaxed),
            self.scan_trace.dirty_pages.swap(0, Ordering::Relaxed),
        )
    }

    fn mark(&self, token: u64, bits: u32) {
        self.mark_bytes(token, 0..PAGE, bits);
    }

    /// Marks the ranges with a byte of `span`, by offset into `token`'s page.
    fn mark_bytes(&self, token: u64, span: core::ops::Range<usize>, bits: u32) {
        if let Some(watched) = self.watched.get(&token) {
            for id in &watched.handles {
                if let Some(handle) = self.handles.get(id)
                    && handle.covers(token, &span)
                {
                    handle.cell.fetch_or(bits, Ordering::AcqRel);
                }
            }
        }
    }

    fn drop_target(&mut self, token: u64) {
        if let Some(watched) = self.watched.get_mut(&token)
            && let Some(host) = watched.target.take()
        {
            if self.targets.get(&host) == Some(&token) {
                self.targets.remove(&host);
                if self.sections.remove(&host) {
                    super::section_watch::disarm(token);
                }
            }
            self.stale = true;
        }
    }

    /// Rule 3: the bytes of `token` moved, or something else can write them.
    fn touch(&mut self, token: u64) {
        if self.watched.contains_key(&token) {
            self.mark(token, WRITTEN);
            self.drop_target(token);
        }
    }

    fn stop_waiting(&mut self, id: u64, addresses: &[usize]) {
        for at in addresses {
            if let Some(ids) = self.waiting.get_mut(at) {
                ids.retain(|other| *other != id);
                if ids.is_empty() {
                    self.waiting.remove(at);
                }
            }
        }
    }

    fn token_has_tracked_handle(&self, token: u64) -> bool {
        self.watched.get(&token).is_some_and(|watched| {
            watched.handles.iter().any(|other| self.handles.get(other).is_some_and(|h| h.tracked))
        })
    }

    fn detach(&mut self, id: u64, tokens: &[u64]) {
        for &token in tokens {
            let empty = {
                let Some(watched) = self.watched.get_mut(&token) else { continue };
                watched.handles.retain(|other| *other != id);
                watched.handles.is_empty()
            };
            if empty {
                self.drop_target(token);
                self.watched.remove(&token);
            } else if self.watched.get(&token).is_some_and(|w| w.target.is_some())
                && !self.token_has_tracked_handle(token)
            {
                self.drop_target(token);
            }
        }
    }
}

impl Pool {
    /// Rule 3 for one token. Every change of a token's backing, of a mapping
    /// to it, or of the import holds on its memory calls this.
    pub(super) fn touch(&mut self, token: u64) {
        if !self.tracking.watched.is_empty() {
            self.tracking.touch(token);
        }
    }

    /// Rule 3 for a mapping of `token` that arrived at `at`.
    pub(super) fn mapped_at(&mut self, at: usize, token: u64) {
        if let Some(ids) = self.tracking.waiting.get(&at) {
            for id in ids {
                if let Some(handle) = self.tracking.handles.get(id) {
                    handle.cell.fetch_or(WRITTEN, Ordering::AcqRel);
                }
            }
        }
        self.touch(token);
    }

    /// Empty XMem aperture span containing `at` (decommitted private view or
    /// `PAGE_NOACCESS` placeholder reservation), clipped to the tracked range.
    fn empty_aperture_span(&self, at: usize) -> Option<(usize, usize)> {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS};
        if self.deferred_unmaps.contains_key(&at) {
            return None;
        }
        // A decommitted page of a private view of ours, or a placeholder of
        // an aperture the title reserved through XMem.
        let ours = self.private_span(at).map(|(lo, span)| (lo, span.end));
        let aperture = self.aperture(at).map(|(base, bytes)| (base, base + bytes)).or_else(|| {
            self.aperture_kinds
                .range(..=at)
                .next_back()
                .and_then(|(&lo, kind)| (at < kind.end).then_some((lo, kind.end)))
        });
        let (range_lo, range_hi) = ours.or(aperture)?;
        let info = super::shared_pages::region(at).ok()?;
        let region_lo = info.BaseAddress.addr();
        let region_hi = region_lo.saturating_add(info.RegionSize);
        (info.State == MEM_RESERVE && (ours.is_some() || info.AllocationProtect == PAGE_NOACCESS))
            .then(|| (region_lo.max(range_lo), region_hi.min(range_hi)))
    }

    /// A known writer stored into `token` without the OS seeing a CPU store.
    pub(super) fn note_write(&mut self, token: u64) {
        if !self.tracking.watched.is_empty() {
            self.tracking.mark(token, WRITTEN);
        }
    }

    /// Where a token's bytes live when the OS watches them and only CPU
    /// stores can change them.
    /// Contiguous committed write-watched span XMem allocated around `at`,
    /// clipped to the tracked `own` allocation.
    fn own_region_span(&self, at: usize) -> Option<(usize, usize)> {
        use windows_sys::Win32::System::Memory::MEM_COMMIT;
        let (&base, &end) = self.tracking.own.range(..=at).next_back()?;
        if at >= end || at + PAGE > end {
            return None;
        }
        let info = super::shared_pages::region(at).ok()?;
        let region_start = info.BaseAddress.addr();
        let region_end = region_start.saturating_add(info.RegionSize).min(end);
        if info.State != MEM_COMMIT || info.AllocationBase.addr() != base || region_end < at + PAGE {
            return None;
        }
        let (mut address, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: the outputs are locals for one address. With no reset flag
        // the query changes nothing, and fails on unwatched memory.
        let watched = unsafe {
            GetWriteWatch(0, at as *const c_void, 4096, (&raw mut address).cast(), &mut count, &mut granularity)
        } == 0;
        watched.then(|| (region_start.max(base), region_end))
    }

    /// Where a GPU tile of `token` reads its bytes now: the view of its
    /// section chunk, its arena, or its private view.
    fn tile_host(&self, token: u64) -> Option<usize> {
        let page = self.pages.get(&token)?;
        match &page.backing {
            PageBacking::SharedSection => {
                page.tile_view.upgrade().map(|view| view.address + crate::shared_pages::chunk_within(page.offset))
            }
            PageBacking::PrivateArena { arena, offset } => Some(arena.base() + *offset),
            PageBacking::PrivateView(view) => Some(*view),
            PageBacking::Unbacked => None,
        }
    }

    /// The token whose bytes a GPU tile reads at `at`, while it still does.
    /// A tile's address is XMem's own view or arena, never a title mapping.
    pub(super) fn tile_token(&self, at: usize) -> Option<u64> {
        let &token = self.tracking.tile_hosts.get(&at)?;
        (self.tile_host(token) == Some(at)).then_some(token)
    }

    /// Remembers that a GPU tile of `token` reads its bytes at `host`.
    pub(super) fn note_tile_host(&mut self, host: usize, token: u64) {
        if self.tracking.tile_hosts.len() >= self.tracking.tile_hosts_prune {
            let stale: Vec<usize> =
                self.tracking.tile_hosts.keys().copied().filter(|&at| self.tile_token(at).is_none()).collect();
            for at in stale {
                self.tracking.tile_hosts.remove(&at);
            }
            self.tracking.tile_hosts_prune = (2 * self.tracking.tile_hosts.len()).max(1024);
        }
        self.tracking.tile_hosts.insert(host, token);
    }

    /// Where a token's bytes live when the OS watches them, and whether a host
    /// import lets the GPU write them too.
    fn watch_target(&self, token: u64, at: usize) -> Result<(usize, bool), u32> {
        if let Some(at) = plain_page(token) {
            return self.own_region_span(at).map(|_| (at, false)).ok_or(REASON_UNMAPPED);
        }
        let held_watch = self.tracking.held_watch == Some(true);
        let page = self.pages.get(&token).ok_or(REASON_UNMAPPED)?;
        match &page.backing {
            // A page committed inside the title's own reservation.
            PageBacking::PrivateView(_) if page.mapped => Err(REASON_UNWATCHED),
            PageBacking::PrivateView(view) => {
                let held = self.tracking.import_views.contains_key(view);
                if !self.private_span(*view).is_some_and(|(_, span)| span.watched) {
                    Err(REASON_UNWATCHED)
                } else if held && !held_watch {
                    Err(REASON_HELD)
                } else {
                    Ok((*view, held))
                }
            }
            PageBacking::PrivateArena { arena, offset } => {
                let held = self.tracking.import_arenas.contains_key(&(arena.base() + *offset));
                if !arena.watched() {
                    Err(REASON_UNWATCHED)
                } else if held && !held_watch {
                    Err(REASON_HELD)
                } else {
                    Ok((arena.base() + *offset, held))
                }
            }
            // Only CPU views, none a GPU alias or under an import: CPU stores
            // through them fault, and `section_watch` sees those. A GPU tile
            // reads the page through XMem's own view of its chunk, which
            // stays writable: the GPU's writes there are the provider's to
            // record, so the page is held, and the provider's own CPU writes
            // there are prepared or noted at the tile (`tile_token`).
            PageBacking::SharedSection if super::section_watch::enabled() && self.section_watchable(token, at) => {
                // One key per page, whichever address the watch names.
                let key = self.views_of(token).iter().copied().min().ok_or(REASON_SECTION)?;
                Ok((key, page.tile_view.strong_count() != 0))
            }
            PageBacking::SharedSection => Err(REASON_SECTION),
            PageBacking::Unbacked => Err(REASON_UNBACKED),
        }
    }

    /// Whether a section page can be watched by protecting its views: every
    /// view is a CPU view XMem mapped outside a private span, `at` among
    /// them or the page's GPU tile, with no GPU alias and no import hold on
    /// any of them.
    fn section_watchable(&self, token: u64, at: usize) -> bool {
        let Some(page) = self.pages.get(&token) else { return false };
        let views = self.views_of(token);
        !views.is_empty()
            && views.len() == page.aliases
            && page.aliases == page.cpu_views
            && (views.contains(&at) || self.tile_token(at) == Some(token))
            && views.iter().all(|view| {
                !self.gpu_aliases.contains(view)
                    && !self.view_holds.contains_key(view)
                    && self.private_span(*view).is_none()
                    && self.view_protection(*view) == windows_sys::Win32::System::Memory::PAGE_READWRITE
            })
    }

    #[cfg(test)]
    fn watch(&mut self, start: usize, pages: usize) -> Option<(u64, *const AtomicU32)> {
        self.watch_bytes(start, pages, start..start + pages * PAGE)
    }

    fn watch_bytes(
        &mut self,
        start: usize,
        pages: usize,
        bytes: core::ops::Range<usize>,
    ) -> Option<(u64, *const AtomicU32)> {
        let tracking = &mut self.tracking;
        tracking.handles.try_reserve(1).ok()?;
        tracking.next += 1;
        let id = tracking.next;
        // Nothing is known about the range until its first rearm.
        let cell = Arc::new(AtomicU32::new(WRITTEN | UNTRACKED));
        let pointer = Arc::as_ptr(&cell);
        tracking
            .handles
            .insert(id, Handle { start, pages, bytes, cell, tracked: false, tokens: Vec::new(), waiting: Vec::new() });
        Some((id, pointer))
    }

    fn unwatch(&mut self, id: u64) {
        if let Some(handle) = self.tracking.handles.remove(&id) {
            self.tracking.detach(id, &handle.tokens);
            self.tracking.stop_waiting(id, &handle.waiting);
        }
    }

    /// Resolves the range again, clears its written mark and says why it is
    /// not tracked, or zero. The caller reads the bytes after this returns.
    fn rearm(&mut self, id: u64) -> Option<u32> {
        let handle = self.tracking.handles.get_mut(&id)?;
        let (start, pages) = (handle.start, handle.pages);
        let old_tracked = handle.tracked;
        let mut old = std::mem::take(&mut handle.tokens);
        let mut waiting = std::mem::take(&mut handle.waiting);
        handle.tracked = false;
        self.tracking.stop_waiting(id, &waiting);
        waiting.clear();
        let mut tokens = Vec::new();
        if tokens.try_reserve_exact(pages).is_err() {
            // Out of memory: leave the range as it was, to be checked every time.
            let handle = self.tracking.handles.get_mut(&id)?;
            handle.tracked = old_tracked;
            handle.tokens = old;
            handle.cell.fetch_or(UNTRACKED, Ordering::AcqRel);
            return Some(REASON_UNWATCHED);
        }
        let mut own_span: Option<(usize, usize)> = None;
        tokens.extend((0..pages).map(|i| {
            let at = start + i * PAGE;
            if let Some(&token) = self.mappings.get(&at) {
                return token;
            }
            if let Some(token) = self.tile_token(at) {
                return token;
            }
            if !self.tracking.own.is_empty() {
                if !own_span.is_some_and(|(lo, hi)| at >= lo && at + PAGE <= hi) {
                    own_span = self.own_region_span(at);
                }
                if own_span.is_some_and(|(lo, hi)| at >= lo && at + PAGE <= hi) {
                    return plain_token(at);
                }
            }
            0
        }));
        let (mut reason, mut held, mut unmonitored) = (0, false, false);
        if tokens != old {
            old.retain(|token| !tokens.contains(token));
            self.tracking.detach(id, &old);
        }
        let mut page_targets: Vec<(u64, usize)> = Vec::new();
        let mut drop_tokens: Vec<u64> = Vec::new();
        let mut empty_span: Option<(usize, usize)> = None;
        for (page, &token) in tokens.iter().enumerate() {
            if token == 0 {
                let at = start + page * PAGE;
                // Wait for a mapping where only XMem can bring bytes. Anything
                // else may be memory of the title's own, which is not tracked.
                let is_empty = !self.deferred_unmaps.contains_key(&at) && {
                    if !empty_span.is_some_and(|(lo, hi)| at >= lo && at + PAGE <= hi) {
                        empty_span = self.empty_aperture_span(at);
                    }
                    empty_span.is_some_and(|(lo, hi)| at >= lo && at + PAGE <= hi)
                };
                if is_empty && waiting.try_reserve(1).is_ok() && self.tracking.waiting.try_reserve(1).is_ok() {
                    waiting.push(at);
                    self.tracking.waiting.entry(at).or_default().push(id);
                } else {
                    reason = reason.max(REASON_UNMAPPED);
                    unmonitored = true;
                }
                continue;
            }
            if plain_page(token).is_some() {
                // `own_region_span` already verified this `own` page is committed and write-watched.
                unmonitored = true;
                page_targets.push((token, start + page * PAGE));
                continue;
            }
            match self.watch_target(token, start + page * PAGE) {
                Ok((host, gpu)) => {
                    held |= gpu;
                    page_targets.push((token, host));
                }
                Err(why) => {
                    reason = reason.max(why);
                    if matches!(why, REASON_UNBACKED | REASON_UNWATCHED) {
                        unmonitored = true;
                    }
                    drop_tokens.push(token);
                }
            }
        }
        let watchable = reason == 0;
        let tracking = &mut self.tracking;
        if let Some(handle) = tracking.handles.get_mut(&id) {
            handle.tracked = watchable;
        }
        for &token in &tokens {
            if token == 0 {
                continue;
            }
            let watched = tracking.watched.entry(token).or_default();
            if !watched.handles.contains(&id) {
                watched.handles.push(id);
            }
        }
        if watchable {
            for (token, host) in page_targets {
                let listed = tracking.watched.get(&token).and_then(|w| w.target);
                if listed != Some(host) {
                    tracking.drop_target(token);
                    tracking.drop_target_at(host, token);
                    if let Some(watched) = tracking.watched.get_mut(&token) {
                        watched.target = Some(host);
                    }
                    tracking.targets.insert(host, token);
                    tracking.stale = true;
                    if section_page(&self.pages, token) {
                        // Rule 1 for a section view: protect it and clear its
                        // mark. One the OS will not protect reports written
                        // at every scan.
                        tracking.sections.insert(host);
                        super::section_watch::arm(token, self.views_of.get(&token).map_or(&[], Vec::as_slice));
                        continue;
                    }
                    // Rule 1: drop what was written before now, which the
                    // caller is about to read. No clean range depends on this
                    // page yet: a range over it is clean only while the page
                    // is listed, and it was not.
                    // SAFETY: `host` is a committed page of a watched allocation.
                    unsafe { ResetWriteWatch(host as *const c_void, PAGE) };
                }
            }
        } else {
            for token in drop_tokens {
                tracking.drop_target(token);
            }
            for (token, _) in page_targets {
                if tracking.watched.get(&token).is_some_and(|w| w.target.is_some())
                    && !tracking.token_has_tracked_handle(token)
                {
                    tracking.drop_target(token);
                }
            }
        }
        let handle = self.tracking.handles.get_mut(&id)?;
        handle.tokens = tokens;
        handle.waiting = waiting;
        // A scan or a touch that marked the range ran before this, under the
        // same lock, so the store cannot clear a mark the caller has not seen.
        let (cell, reason) = match (reason, held) {
            (0, false) => (0, 0),
            (0, true) => (HELD, REASON_HELD_WATCHED),
            (reason, _) => (UNTRACKED | if unmonitored { UNMONITORED } else { 0 }, reason),
        };
        handle.cell.store(cell, Ordering::Release);
        Some(reason)
    }

    pub(super) fn scan_run_stats(&self) -> (usize, usize, usize, usize) {
        let mut span = 0usize;
        let mut arena = 0usize;
        let mut own = 0usize;
        for run in &self.tracking.runs {
            if self.private_span(run.start).is_some() {
                span += 1;
            } else if self
                .tracking
                .targets
                .get(&run.start)
                .and_then(|token| self.pages.get(token))
                .is_some_and(|p| matches!(p.backing, PageBacking::PrivateArena { .. }))
            {
                arena += 1;
            } else {
                own += 1;
            }
        }
        (self.tracking.runs.len(), span, arena, own)
    }

    fn rebuild_runs(&mut self) {
        let mut runs: Vec<Run> = std::mem::take(&mut self.tracking.runs);
        let mut run_tokens = std::mem::take(&mut self.tracking.run_tokens);
        runs.clear();
        run_tokens.clear();
        // The end of the OS allocation the current run lies in.
        let mut limit = 0;
        let skip_held_gap = self.tracking.held_watch != Some(true);
        for (&host, &token) in &self.tracking.targets {
            if self.tracking.sections.contains(&host) {
                continue;
            }
            match runs.last_mut() {
                Some(run)
                    if host < limit
                        && host - (run.start + run.bytes) <= BRIDGE
                        && (!skip_held_gap
                            || !(run.start + run.bytes..host).step_by(PAGE).any(|gap| {
                                self.tracking.import_views.contains_key(&gap)
                                    || self.tracking.import_arenas.contains_key(&gap)
                            })) =>
                {
                    // Token zero stands for a page nobody watches.
                    run_tokens.resize(run_tokens.len() + (host - (run.start + run.bytes)) / PAGE, 0);
                    run.bytes = host + PAGE - run.start;
                }
                _ => {
                    limit = match self.private_span(host) {
                        Some((_, span)) => span.end,
                        None => match self.pages.get(&token).map(|page| &page.backing) {
                            Some(PageBacking::PrivateArena { arena, .. }) => arena.base() + arena.bytes(),
                            _ => self
                                .tracking
                                .own
                                .range(..=host)
                                .next_back()
                                .map_or(host + PAGE, |(_, &end)| end.max(host + PAGE)),
                        },
                    };
                    runs.push(Run { start: host, bytes: PAGE, first: run_tokens.len() });
                }
            }
            run_tokens.push(token);
        }
        self.tracking.runs = runs;
        self.tracking.run_tokens = run_tokens;
        self.tracking.stale = false;
    }

    /// Rule 2: marks every range over a host page written since the last scan.
    fn scan_writes(&mut self) {
        let trace = super::backing::trace_backing_enabled();
        if self.tracking.targets.is_empty() {
            return;
        }
        if trace {
            self.tracking.scan_trace.calls.fetch_add(1, Ordering::Relaxed);
        }
        if self.tracking.stale {
            let begin = trace.then(std::time::Instant::now);
            self.rebuild_runs();
            if let Some(begin) = begin {
                self.tracking.scan_trace.rebuilds.fetch_add(1, Ordering::Relaxed);
                self.tracking
                    .scan_trace
                    .rebuild_ns
                    .fetch_add(u64::try_from(begin.elapsed().as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
            }
        }
        let tracking = &mut self.tracking;
        #[cfg(test)]
        let capacity = if tracking.scan_buffer == 0 { SCAN_BUFFER } else { tracking.scan_buffer };
        #[cfg(not(test))]
        let capacity = SCAN_BUFFER;
        if tracking.buffer.len() != capacity {
            tracking.buffer.clear();
            if tracking.buffer.try_reserve_exact(capacity).is_err() {
                // No room to hear what was written: everything may have been.
                for run in &tracking.runs {
                    for token in &tracking.run_tokens[run.first..run.first + run.bytes / PAGE] {
                        tracking.mark(*token, WRITTEN);
                    }
                }
                return;
            }
            tracking.buffer.resize(capacity, 0);
        }
        let mut dirty_pages = 0u64;
        // Only the section pages written since the last scan: each armed
        // token is a section target's (`rearm` arms it, `drop_target` and
        // `drop_target_at` disarm it as it leaves the list).
        super::section_watch::take_written(|token| {
            #[cfg(test)]
            {
                tracking.section_visits += 1;
            }
            tracking.mark(token, WRITTEN);
            dirty_pages += 1;
        });
        let mut buffer = std::mem::take(&mut tracking.buffer);
        let gww_begin = trace.then(std::time::Instant::now);
        for run in &tracking.runs {
            let tokens = &tracking.run_tokens[run.first..run.first + run.bytes / PAGE];
            let end = run.start + run.bytes;
            let mut at = run.start;
            while at < end {
                let mut count = buffer.len();
                let mut granularity = 0u32;
                #[cfg(test)]
                {
                    tracking.scan_calls += 1;
                }
                // SAFETY: `buffer` holds `count` slots, and the run is one
                // stretch of a single write-watched allocation.
                let status = unsafe {
                    GetWriteWatch(
                        WRITE_WATCH_FLAG_RESET,
                        at as *const c_void,
                        end - at,
                        buffer.as_mut_ptr().cast(),
                        &mut count,
                        &mut granularity,
                    )
                };
                if status != 0 {
                    // The OS would not say, so every page may have been written.
                    for token in tokens {
                        tracking.mark(*token, WRITTEN);
                    }
                    break;
                }
                dirty_pages += count as u64;
                let mut last = usize::MAX;
                for &address in &buffer[..count] {
                    let page = (address - run.start) / PAGE;
                    if page != last {
                        tracking.mark(tokens[page], WRITTEN);
                        last = page;
                    }
                }
                // A full buffer was reset only as far as its last address.
                if count < buffer.len() {
                    break;
                }
                at = buffer[count - 1] + (granularity as usize).max(4096);
            }
        }
        if let Some(begin) = gww_begin {
            tracking
                .scan_trace
                .gww_ns
                .fetch_add(u64::try_from(begin.elapsed().as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
            tracking.scan_trace.dirty_pages.fetch_add(dirty_pages, Ordering::Relaxed);
        }
        tracking.buffer = buffer;
    }

    /// The provider's write of `bytes`: ranges over the same pages but none
    /// of those bytes are not marked.
    fn note_bytes(&mut self, bytes: core::ops::Range<usize>) {
        if self.tracking.watched.is_empty() {
            return;
        }
        let start = bytes.start & !(PAGE - 1);
        for va in (start..bytes.end).step_by(PAGE) {
            // The provider notes a GPU write at the tile that made it.
            if let Some(token) = self.mappings.get(&va).copied().or_else(|| self.tile_token(va)) {
                let span = bytes.start.max(va) - va..bytes.end.min(va + PAGE) - va;
                self.tracking.mark_bytes(token, span, WRITTEN);
            }
        }
    }
}

impl Tracking {
    /// Another token last had this host page. Its mapping changed without the
    /// page leaving the list, which rule 3 forbids; drop it all the same.
    fn drop_target_at(&mut self, host: usize, token: u64) {
        if let Some(&other) = self.targets.get(&host)
            && other != token
        {
            self.mark(other, WRITTEN);
            if let Some(watched) = self.watched.get_mut(&other) {
                watched.target = None;
            }
            if self.sections.remove(&host) {
                super::section_watch::disarm(other);
            }
        }
    }
}

fn section_page(pages: &HashMap<u64, super::Page>, token: u64) -> bool {
    pages.get(&token).is_some_and(|page| matches!(page.backing, PageBacking::SharedSection))
}

/// Notes a plain allocation XMem made for the title at `base`. Whatever XMem
/// recorded there before is gone; `watched` records the new one as allocated
/// with a write watch for this module.
pub(crate) fn allocated(base: usize, bytes: usize, watched: bool) {
    let Some(end) = base.checked_add(bytes) else { return };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let tracking = &mut pool.tracking;
    if tracking.own.is_empty() && !watched {
        return;
    }
    let stale: Vec<usize> =
        tracking.own.range(..end).filter(|&(_, &last)| last > base).map(|(&first, _)| first).collect();
    for first in stale {
        tracking.own.remove(&first);
    }
    if watched {
        tracking.own.insert(base, end);
    }
}

/// Whether `at` lies in memory XMem allocated with a write watch of its own,
/// which the title did not ask to have watched and must not query or reset.
pub(crate) fn provider_watched(at: usize) -> bool {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.tracking.own.range(..=at).next_back().is_some_and(|(_, &end)| at < end)
}

/// `MEM_WRITE_WATCH` when XMem's own plain allocations should carry it.
pub(crate) fn plain_watch_flag() -> u32 {
    super::shared_pages::watch_flag(enabled())
}

/// The OS refused a write watch on a plain allocation.
pub(crate) fn plain_watch_refused() {
    super::shared_pages::watch_refused();
}

/// Says whether pages under a host import keep their CPU write watch: nonzero
/// when the host's imports leave the OS write watch alone, so that it reports
/// CPU stores and nothing else. Until this says yes, and for good once it says
/// no, such pages are untracked.
#[unsafe(export_name = "TuxBoxWatchHeldPages")]
pub extern "system" fn watch_held_pages(quiet: i32) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let tracking = &mut pool.tracking;
    let allowed = quiet != 0 && tracking.held_watch != Some(false);
    if tracking.held_watch == Some(allowed) {
        return;
    }
    tracking.held_watch = Some(allowed);
    if !allowed {
        // Held pages leave the scan list at their ranges' next rearm.
        let held: Vec<u64> = tracking.watched.keys().copied().collect();
        for token in held {
            tracking.touch(token);
        }
    } else {
        // Untracked ranges over held pages wake up to rearm as `HELD`.
        for handle in tracking.handles.values() {
            if !handle.tracked {
                handle.cell.fetch_or(WRITTEN, Ordering::AcqRel);
            }
        }
    }
}

fn page_range(address: u64, bytes: u64) -> Option<(usize, usize)> {
    let (address, bytes) = (usize::try_from(address).ok()?, usize::try_from(bytes).ok()?);
    let end = address.checked_add(bytes)?.checked_next_multiple_of(PAGE)?;
    let start = address & !(PAGE - 1);
    (bytes != 0 && start != 0).then_some((start, end))
}

/// `bytes` from `address`, as a range of host addresses.
fn host_range(address: u64, bytes: u64) -> core::ops::Range<usize> {
    let start = usize::try_from(address).expect("64-bit usize");
    start..start + usize::try_from(bytes).expect("64-bit usize")
}

/// Watches `address..address + bytes` for writes. CPU writes and changes of
/// backing are seen by 64 KiB page; a write a caller notes, by byte.
/// Writes the address of the range's cell, which stays readable until the
/// watch is released, and returns the watch, or zero when watching is off.
///
/// The cell holds [`WRITTEN`] and [`UNTRACKED`]. While it is zero, no CPU
/// write has reached the range since `TuxBoxRearmPhysicalWatch` last returned.
/// Marks arrive with `TuxBoxScanPhysicalWrites`, so read the cell after a scan.
///
/// # Safety
/// `cell` must be a writable pointer.
#[unsafe(export_name = "TuxBoxWatchPhysicalRange")]
pub unsafe extern "system" fn watch_physical_range(address: u64, bytes: u64, cell: *mut *const AtomicU32) -> u64 {
    if cell.is_null() || !enabled() {
        return 0;
    }
    let Some((start, end)) = page_range(address, bytes) else { return 0 };
    let exact = host_range(address, bytes);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((id, pointer)) = pool.watch_bytes(start, (end - start) / PAGE, exact) else { return 0 };
    // SAFETY: the caller's output.
    unsafe { cell.write_unaligned(pointer) };
    id
}

/// Clears a watch's written mark and resolves its pages again. Returns zero
/// when every page is tracked, or the reason one is not, and `u32::MAX` for an
/// unknown watch. Call this before reading the bytes, never after: a write
/// that lands during the read then marks the range again.
#[unsafe(export_name = "TuxBoxRearmPhysicalWatch")]
pub extern "system" fn rearm_physical_watch(watch: u64) -> u32 {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.rearm(watch).unwrap_or(u32::MAX)
}

/// Collects the writes the OS saw since the last scan into the cells of the
/// ranges over them. Returns the number of host runs scanned.
#[unsafe(export_name = "TuxBoxScanPhysicalWrites")]
pub extern "system" fn scan_physical_writes() -> u32 {
    let trace = super::backing::trace_backing_enabled();
    let lock_begin = trace.then(std::time::Instant::now);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(begin) = lock_begin {
        pool.tracking
            .scan_trace
            .lock_ns
            .fetch_add(u64::try_from(begin.elapsed().as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    pool.scan_writes();
    u32::try_from(pool.tracking.runs.len()).unwrap_or(u32::MAX)
}

/// Marks every watch with a byte of `address..address + bytes` written,
/// wherever it watches those bytes' pages. For a writer
/// whose stores the OS does not see as CPU writes to this memory. Call it
/// after the write.
#[unsafe(export_name = "TuxBoxNotePhysicalWrite")]
pub extern "system" fn note_physical_write(address: u64, bytes: u64) {
    if page_range(address, bytes).is_some() {
        let bytes = host_range(address, bytes);
        POOL.lock().unwrap_or_else(|e| e.into_inner()).note_bytes(bytes);
    }
}

/// Makes `address..address + bytes` writable by the kernel. A page that XMem
/// watches by protection (`section_watch`) is marked written and left
/// read-write until `TuxBoxFinishKernelWrite` over the same range, since a
/// kernel write into a protected page fails instead of faulting. Call it
/// before a `ReadFile` or `WriteProcessMemory` into title memory, and the
/// other once the write has landed or failed; it does nothing when no page is
/// watched that way.
#[unsafe(export_name = "TuxBoxPrepareKernelWrite")]
pub extern "system" fn prepare_kernel_write(address: u64, bytes: u64) {
    if let Some((start, end)) = page_range(address, bytes) {
        // A page whose bytes live in a GPU copy takes them back first.
        let (tokens, writing) = {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            (super::vram_guard::kernel_tokens(&pool, start, end), super::vram_guard::tokens_in(&pool, start, end))
        };
        super::vram_guard::kernel_write(&writing, true);
        super::vram_guard::kernel_access(tokens, false);
        super::section_watch::release(start, end);
        // A write at a GPU tile's view of a watched section page goes
        // through, since that view is never protected, but no fault reports it.
        if super::section_watch::enabled() {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            for va in (start..end).step_by(PAGE) {
                if let Some(token) = pool.tile_token(va) {
                    super::section_watch::mark(token);
                }
            }
        }
    }
}

/// Ends a kernel write `TuxBoxPrepareKernelWrite` began over the same range.
/// Its pages are reported written by the next scan, which protects them again.
#[unsafe(export_name = "TuxBoxFinishKernelWrite")]
pub extern "system" fn finish_kernel_write(address: u64, bytes: u64) {
    if let Some((start, end)) = page_range(address, bytes) {
        super::section_watch::finish(start, end);
        let writing = super::vram_guard::tokens_in(&POOL.lock().unwrap_or_else(|e| e.into_inner()), start, end);
        super::vram_guard::kernel_write(&writing, false);
    }
}

/// Releases a watch. Its cell must not be read afterwards.
#[unsafe(export_name = "TuxBoxUnwatchPhysicalRange")]
pub extern "system" fn unwatch_physical_range(watch: u64) {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).unwatch(watch);
}

#[cfg(test)]
#[path = "../tests/physical_tracking.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/physical_tracking_bytes.rs"]
mod byte_tests;
