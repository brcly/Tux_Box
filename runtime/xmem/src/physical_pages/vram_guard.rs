//! Guards on the CPU views of physical pages whose bytes live in a GPU copy.
//!
//! TuxBox's D3D12 layer can give a 64 KiB page that GPU tiles use a copy in
//! video memory that the CPU can map (`d3d12::device::heap::vram_tiles`). GPU
//! work then reads and writes only the copy. While it does, every CPU view of
//! the page is inaccessible, so the title cannot read stale bytes or write
//! bytes the GPU would never see:
//!
//! - A touch first copies the copy's bytes into the page, through XMem's own
//!   view of it (the GPU tile's host address, which no title view shows), so
//!   the CPU sees what the GPU wrote. A read leaves the views read-only, a
//!   write gives them their old protection back. Either way the page is
//!   noted touched, and the D3D12 layer ends its copy before more GPU work.
//! - Ending a copy (`TuxBoxVramDemote`) copies it back on the GPU into the
//!   page, unless the CPU has written the page since. Until that copy has
//!   run, a touch of a view still guarded waits for it.
//! - GPU work may still write the copy after the CPU wrote the page. The
//!   page's bytes as the CPU began writing (`Record::base`) tell the two
//!   apart: ending or refreshing such a copy merges by byte, the CPU's
//!   changes from the page and every other byte from the copy. An end
//!   guards the views again and merges once the GPU is done with the copy.
//! - A kernel write into the page, a new view of it, or the page's release
//!   first copy the bytes in and lift the guard the same way.
//!
//! Only section pages qualify, whose tile host is XMem's own view; a page
//! that has a secondary alias does not. The section watch, which protects
//! views read-only to see stores, leaves the views a guard holds to it
//! (`protect_or_defer`); the guard gives them the watch's protection back.
use super::{PAGE, POOL, Pool};
use std::collections::{HashMap, HashSet};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{
    PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, WaitForSingleObject};

mod flush;
mod home;
mod new_view;
mod promote;
pub(crate) use home::before_unmap;
pub(super) use home::write_home;

/// How long a touch waits for a copy back before it goes on regardless.
const WAIT_MS: u32 = 10_000;

#[derive(Clone)]
pub(super) enum State {
    /// Every CPU view is inaccessible; the copy holds the page's bytes.
    Guarded,
    /// The CPU read the page since the copy was made: its views are
    /// read-only, and the page holds the copy's bytes as of that read.
    Read,
    /// The CPU wrote the page: its views have their old protection.
    Written,
    /// The GPU copies the copy back into the page; the event says when.
    Demoting(Arc<OwnedHandle>),
    /// Every CPU view is inaccessible, and the GPU fills the copy from the
    /// page after the GPU work queued before (`TuxBoxVramPromote`); the
    /// event says when. Until then the page holds its own bytes.
    Promoting(Arc<OwnedHandle>),
    /// The copy has the title view's address (`home`): the CPU and the GPU
    /// use it alone.
    Home(home::Home),
}

pub(super) struct Record {
    /// XMem's own view of the page, where the GPU tile reads it.
    pub(super) host: usize,
    /// The CPU's mapping of the copy.
    pub(super) copy: usize,
    /// Each CPU view and the protection it had before the guard.
    pub(super) views: Vec<(usize, PAGE_PROTECTION_FLAGS)>,
    pub(super) state: State,
    /// The page's bytes when the CPU began writing it, while the copy may
    /// still take GPU writes: a byte that differs from it is the CPU's.
    pub(super) base: Option<Box<[u8]>>,
    /// The D3D12 layer asked for the copy to be the page's home
    /// (`TuxBoxVramHome`): once guarded again, the page goes home again.
    pub(super) wants_home: bool,
    /// The GPU's fill of the copy from the page (`TuxBoxVramPromote`), until
    /// it has run: the copy holds nothing of the page before then, so a page
    /// touched meanwhile may not be guarded again.
    pub(super) fill: Option<Arc<OwnedHandle>>,
}

#[derive(Default)]
pub(super) struct Guards {
    pub(super) tokens: HashMap<u64, Record>,
    /// CPU view -> the token it shows.
    pub(super) views: HashMap<usize, u64>,
    /// Tile host -> token.
    pub(super) hosts: HashMap<usize, u64>,
    /// Tile hosts touched since the D3D12 layer last asked.
    touched: Vec<usize>,
    /// Every view guarded at some time, for a fault another thread already
    /// resolved (as in `cpu_guard`).
    known: HashSet<usize>,
    /// Tokens a host import reached (`TuxBoxVramClaim`): GPU work reads them
    /// in host memory, so they may not have a copy.
    claimed: HashSet<u64>,
    /// Tokens a kernel write may be landing in, with how many such writes:
    /// their copies are not refreshed until the writes end.
    kernel_writes: HashMap<u64, u32>,
    /// The tokens of each physical access hold (`TuxBoxAcquirePhysicalAccess`),
    /// counted in `kernel_writes` until it is released.
    physical: HashMap<u64, Vec<u64>>,
    /// Pages whose copy is their home, by title address.
    homes: home::Homes,
}

static GUARDS: Mutex<Option<Guards>> = Mutex::new(None);
static HANDLER: Once = Once::new();
/// Records live; zero lets the pool's hooks skip the lock.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// Touches noted and not yet taken.
static PENDING: AtomicU64 = AtomicU64::new(0);
/// Guards made, refused, touches by reads and writes, waits for a copy back,
/// releases by a kernel write or a pool change.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn lock() -> std::sync::MutexGuard<'static, Option<Guards>> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

fn protect(view: usize, protection: PAGE_PROTECTION_FLAGS) -> Option<PAGE_PROTECTION_FLAGS> {
    let mut old = 0;
    // SAFETY: the view is a page XMem mapped; only its protection changes.
    (unsafe { VirtualProtect(view as _, PAGE, protection, &mut old) } != 0).then_some(old)
}

/// Read-only where `old` allowed writes.
fn read_only(old: PAGE_PROTECTION_FLAGS) -> PAGE_PROTECTION_FLAGS {
    if old == PAGE_READWRITE { PAGE_READONLY } else { old }
}

impl Guards {
    /// Copies the GPU copy into the page through XMem's own view of it.
    fn sync(record: &Record) {
        // SAFETY: both are live mappings of `PAGE` bytes: the copy until the
        // D3D12 layer finishes the record, the host view while its tile holds it.
        unsafe { read_copy(record.copy as *const u8, record.host as *mut u8) };
    }

    /// The CPU begins writing the page, which holds the copy's bytes as of
    /// now: keeps them to tell its writes from the GPU's.
    fn begin_writes(record: &mut Record) {
        // SAFETY: XMem's view maps `PAGE` bytes while its tile holds it.
        record.base = Some(unsafe { core::slice::from_raw_parts(record.host as *const u8, PAGE) }.into());
    }

    /// Once the GPU is done with the copy of a page the CPU wrote, brings in
    /// every byte the CPU did not change. Views are guarded, so no store races.
    fn merge(record: &mut Record) {
        let Some(base) = record.base.take() else { return };
        let mut copy = vec![0u8; PAGE];
        // SAFETY: the copy stays mapped until the D3D12 layer finishes the
        // record, and a `Vec<u8>` of `PAGE` bytes is 16-byte aligned by the allocator.
        unsafe { read_copy(record.copy as *const u8, copy.as_mut_ptr()) };
        // SAFETY: XMem's view maps `PAGE` bytes while its tile holds it.
        let host = unsafe { core::slice::from_raw_parts_mut(record.host as *mut u8, PAGE) };
        for ((page, base), copy) in host.iter_mut().zip(base.iter()).zip(&copy) {
            if *page == *base {
                *page = *copy;
            }
        }
    }

    /// Writes into the copy each byte of the page that the CPU changed since
    /// `base`, and moves `base` on to the page's bytes. The copy's other bytes,
    /// which GPU work may have written since, stay. Each word of the page is
    /// read once, so a store meanwhile on an open page is either brought in
    /// now or differs from `base` next time.
    fn bring_in(record: &mut Record) {
        let Some(base) = record.base.as_mut() else {
            // SAFETY: XMem's view and the copy each map `PAGE` bytes.
            unsafe { core::ptr::copy_nonoverlapping(record.host as *const u8, record.copy as *mut u8, PAGE) };
            Self::begin_writes(record);
            return;
        };
        for (index, was) in base.chunks_exact_mut(8).enumerate() {
            // SAFETY: inside XMem's view of `PAGE` bytes, 8-byte aligned.
            let now = unsafe { (record.host as *const u64).add(index).read_volatile() }.to_ne_bytes();
            if now == *was {
                continue;
            }
            for (byte, (&now, was)) in now.iter().zip(was.iter_mut()).enumerate() {
                if now != *was {
                    // SAFETY: inside the copy's `PAGE` bytes.
                    unsafe { (record.copy as *mut u8).add(index * 8 + byte).write(now) };
                    *was = now;
                }
            }
        }
    }

    fn note_touched(&mut self, host: usize) {
        if !self.touched.contains(&host) {
            self.touched.push(host);
            PENDING.fetch_add(1, Ordering::Release);
        }
    }

    /// Forgets `token`'s record and gives its views their old protection.
    fn remove(&mut self, token: u64) -> Option<Record> {
        if self.tokens.get(&token).is_some_and(|record| matches!(record.state, State::Home(_))) {
            // The guard ends with no copy back: the page takes the copy's bytes.
            home::leave(self, token, home::Why::Finished);
            Self::sync(&self.tokens[&token]);
        }
        let record = self.tokens.remove(&token)?;
        for &(view, old) in &record.views {
            if !matches!(record.state, State::Written) {
                protect(view, old);
            }
            self.views.remove(&view);
        }
        self.hosts.remove(&record.host);
        // A touch not yet taken names a guard that is gone: nothing to demote.
        if let Some(at) = self.touched.iter().position(|&host| host == record.host) {
            self.touched.remove(at);
            PENDING.fetch_sub(1, Ordering::AcqRel);
        }
        LIVE.fetch_sub(1, Ordering::AcqRel);
        Some(record)
    }

    /// The CPU is about to reach `token`'s bytes without a fault, to read
    /// them only with `read`: brings the copy's bytes in first, unless a copy
    /// back is under way, and lifts the guard as a touch would. Returns the
    /// copy back to wait for, if there is one.
    fn release(&mut self, token: u64, read: bool, title_view: bool) -> Option<Arc<OwnedHandle>> {
        // An access through another view (XMem's own, or an independent
        // writable one) sees the page and not the copy: the page leaves its
        // home, guarded, and takes the copy's bytes as below. At the title's
        // address the copy itself is reached.
        if !title_view {
            home::leave(self, token, home::Why::Kernel);
        }
        let record = self.tokens.get_mut(&token)?;
        record.settle();
        match &record.state {
            State::Demoting(event) => return Some(event.clone()),
            State::Home(_) => return None,
            State::Guarded => Self::sync(record),
            // The page holds its bytes: nothing to bring in.
            State::Promoting(_) => {}
            State::Read if read => return None,
            State::Read => {}
            State::Written => return None,
        }
        // Before any view lets a store through.
        if !read {
            Self::begin_writes(record);
        }
        for &(view, old) in &record.views {
            protect(view, if read { read_only(old) } else { old });
        }
        record.state = if read { State::Read } else { State::Written };
        let host = record.host;
        self.note_touched(host);
        COUNTS[5].fetch_add(1, Ordering::Relaxed);
        None
    }
}

/// Copies `PAGE` bytes out of a copy in video memory. The CPU maps that
/// memory write-combined, where plain loads ran at 0.05 GB/s; streaming loads
/// read it a line at a time.
///
/// # Safety
/// `from` and `to` must each be valid for `PAGE` bytes, 16-byte aligned.
unsafe fn read_copy(from: *const u8, to: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: the caller's contract, and SSE4.1 is present.
        unsafe { stream(from, to) };
        return;
    }
    // SAFETY: the caller's contract.
    unsafe { core::ptr::copy_nonoverlapping(from, to, PAGE) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn stream(from: *const u8, to: *mut u8) {
    use core::arch::x86_64::{__m128i, _mm_storeu_si128, _mm_stream_load_si128};
    for at in (0..PAGE).step_by(64) {
        // SAFETY: `at + 64 <= PAGE`, both buffers hold `PAGE` bytes, and `from` is 16-byte aligned.
        unsafe {
            let source = from.add(at).cast::<__m128i>();
            let lines = [0, 1, 2, 3].map(|i| _mm_stream_load_si128(source.add(i).cast_mut()));
            for (i, line) in lines.into_iter().enumerate() {
                _mm_storeu_si128(to.add(at).cast::<__m128i>().add(i), line);
            }
        }
    }
}

/// Whether a guard holds the CPU view `view` at a protection other than its
/// own: no access, or read-only after a read. Other views of the same page,
/// such as XMem's own, are not the guard's.
pub(super) fn holds_view(view: usize) -> bool {
    if LIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let guards = lock();
    let Some(guards) = guards.as_ref() else { return false };
    guards
        .views
        .get(&view)
        .and_then(|token| guards.tokens.get(token))
        .is_some_and(|r| !matches!(r.state, State::Written | State::Home(_)))
}

/// For `section_watch`, which keeps its write watch by protection: gives
/// `views` of `token` `protection`, except those a guard holds, for which it
/// becomes the protection the guard gives back. Under this module's lock, so
/// that a guard cannot begin between the check and the change. Returns
/// whether every view has, or will have, `protection`.
pub(super) fn protect_or_defer(token: u64, views: &[usize], protection: PAGE_PROTECTION_FLAGS) -> bool {
    let mut guards = lock();
    let record = guards
        .as_mut()
        .and_then(|guards| guards.tokens.get_mut(&token))
        .filter(|record| !matches!(record.state, State::Written | State::Home(_)));
    let Some(record) = record else { return super::section_watch::protect_views(views, protection) };
    let mut ok = true;
    for &view in views {
        match record.views.iter_mut().find(|(held, _)| *held == view) {
            Some((_, old)) => *old = protection,
            None => ok &= protect(view, protection).is_some(),
        }
    }
    ok
}

/// Waits for a copy back, then lifts what is left of `token`'s guard.
fn after_copy_back(token: u64, event: &Arc<OwnedHandle>) {
    COUNTS[4].fetch_add(1, Ordering::Relaxed);
    // SAFETY: the event handle is live while `event` is.
    unsafe { WaitForSingleObject(event.as_raw_handle() as HANDLE, WAIT_MS) };
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return };
    if let Some(record) = guards.tokens.get_mut(&token)
        && matches!(&record.state, State::Demoting(e) if Arc::ptr_eq(e, event))
    {
        Guards::merge(record);
        guards.remove(token);
    }
}

/// Guards `token`, shown by XMem's view `host`, with `copy` as the CPU's
/// mapping of its GPU copy, and fills the copy from the page.
///
/// With `fill`, the GPU fills the copy instead, and sets the event once it
/// has (`State::Promoting`).
pub(super) fn guard(
    pool: &Pool,
    guards: &mut Guards,
    host: usize,
    copy: usize,
    fill: Option<Arc<OwnedHandle>>,
) -> Result<(), &'static str> {
    let token = pool.tile_token(host).ok_or("no tile")?;
    if guards.tokens.contains_key(&token) || guards.hosts.contains_key(&host) {
        return Err("already guarded");
    }
    if guards.claimed.contains(&token) {
        return Err("a host import reaches it");
    }
    let page = pool.pages.get(&token).ok_or("no page")?;
    if !matches!(page.backing, super::backing::PageBacking::SharedSection) {
        return Err("not a section page");
    }
    let views = pool.views_of(token);
    if views.contains(&host) {
        return Err("tile host is a title view");
    }
    if views.iter().any(|v| pool.secondary_aliases.contains(v) || pool.readonly_secondary_aliases.contains(v)) {
        return Err("secondary alias");
    }
    let mut list = Vec::new();
    for &view in views {
        if !super::reservations::cpu_reachable(pool, view) {
            continue;
        }
        let Some(old) = protect(view, PAGE_NOACCESS) else {
            for &(view, old) in &list {
                protect(view, old);
            }
            return Err("protect failed");
        };
        if old == PAGE_NOACCESS {
            // Someone else's guard; leave the page to it.
            protect(view, old);
            for &(view, old) in &list {
                protect(view, old);
            }
            return Err("already inaccessible");
        }
        list.push((view, old));
    }
    // No title view can change the page now; a touch waits for this lock.
    let state = match fill.clone() {
        Some(event) => State::Promoting(event),
        None => {
            // SAFETY: XMem's view and the copy each map `PAGE` bytes.
            unsafe { core::ptr::copy_nonoverlapping(host as *const u8, copy as *mut u8, PAGE) };
            State::Guarded
        }
    };
    for &(view, _) in &list {
        guards.views.insert(view, token);
        guards.known.insert(view);
    }
    guards.hosts.insert(host, token);
    guards.tokens.insert(token, Record { host, copy, views: list, state, base: None, wants_home: false, fill });
    guards.touched.reserve(1);
    LIVE.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

/// Pool hook: `token` gains a view at `at`. The new view would show the page
/// unguarded, so the copy's bytes come in and the guard goes.
pub(super) fn view_added(token: u64) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let event = lock().as_mut().and_then(|guards| {
        // A second view cannot show the copy: the page leaves its home first.
        home::leave(guards, token, home::Why::NewView);
        guards.release(token, false, false)
    });
    if let Some(event) = event {
        after_copy_back(token, &event);
    }
}

/// Pool hook: `at` no longer shows `token`.
pub(super) fn view_removed(token: u64, at: usize) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return };
    if guards.views.remove(&at).is_some()
        && let Some(record) = guards.tokens.get_mut(&token)
    {
        record.views.retain(|&(view, _)| view != at);
    }
}

/// Pool hook: `token` is freed. Its bytes no longer matter; the D3D12 layer
/// ends its copy at its next check.
pub(super) fn token_freed(token: u64) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return };
    guards.claimed.remove(&token);
    home::leave(guards, token, home::Why::Freed);
    if let Some(record) = guards.tokens.get_mut(&token) {
        record.state = State::Written;
        let host = record.host;
        guards.note_touched(host);
        guards.remove(token);
    }
}

/// The tokens a kernel access to `start..end` reaches, by title view or by
/// XMem's own view, while any page is guarded.
pub(super) fn kernel_tokens(pool: &Pool, start: usize, end: usize) -> Vec<Reach> {
    if LIVE.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    (start & !(PAGE - 1)..end)
        .step_by(PAGE)
        .filter_map(|at| {
            pool.mappings
                .get(&at)
                .map(|&token| Reach { token, title_view: true })
                .or_else(|| pool.tile_token(at).map(|token| Reach { token, title_view: false }))
        })
        .collect()
}

/// The pages a physical hold over `[start, end)` reaches, as `kernel_tokens`.
/// A hold's run is the title view only where that view is read-write
/// (`Pool::resolve_backings`); elsewhere it is an independent view of the page.
pub(super) fn hold_tokens(pool: &Pool, start: usize, end: usize) -> Vec<Reach> {
    if LIVE.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    (start & !(PAGE - 1)..end)
        .step_by(PAGE)
        .filter_map(|at| {
            pool.mappings
                .get(&at)
                .map(|&token| Reach { token, title_view: pool.view_protection(at) == PAGE_READWRITE })
                .or_else(|| pool.tile_token(at).map(|token| Reach { token, title_view: false }))
        })
        .collect()
}

/// Before a host import of `reaches`: the GPU imports the page, never a copy
/// at the title's address, so each page at home leaves it. Then the guard
/// lifts, as for a kernel write: the copy's bytes come into the page and its
/// views open. The import pins the title's view, and through a view with no
/// access the GPU read zeros (run 452). The copy ends before the next batch
/// (`TuxBoxVramClaim`), merged by byte with what the import writes.
///
/// A page whose copy is going back stays guarded: an import never waits for
/// a copy back, which may run behind GPU work that waits for the importer.
pub(super) fn before_import(reaches: &[Reach]) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut locked = lock();
    let Some(guards) = locked.as_mut() else { return };
    for reach in reaches {
        home::leave(guards, reach.token, home::Why::Import);
        if guards.tokens.get(&reach.token).is_some_and(|record| !matches!(record.state, State::Demoting(_))) {
            let waits = guards.release(reach.token, false, true);
            debug_assert!(waits.is_none(), "only a copy going back is waited for");
        }
    }
}

/// A page a kernel access reaches, and whether at a title view of it, where
/// a page at home shows its copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reach {
    pub(super) token: u64,
    pub(super) title_view: bool,
}

/// What XMem knows of the page the title maps at `address`, for a report:
/// bit 0 mapped, 1 guarded (a record), 2 at home, 3 claimed by a host import,
/// 4 guarded and untouched, 5 read, 6 written, 7 its copy going back, 8 a home
/// wanted, 9 a kernel write in flight, 10 its copy not yet filled. 0 for no page.
#[unsafe(export_name = "TuxBoxVramPageState")]
pub extern "system" fn page_state_export(address: u64) -> u32 {
    let Ok(address) = usize::try_from(address) else { return 0 };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&token) = pool.mappings.get(&(address & !(PAGE - 1))) else { return 0 };
    drop(pool);
    let locked = lock();
    let Some(guards) = locked.as_ref() else { return 1 };
    let mut state = 1;
    if guards.claimed.contains(&token) {
        state |= 1 << 3;
    }
    if guards.kernel_writes.contains_key(&token) {
        state |= 1 << 9;
    }
    if let Some(record) = guards.tokens.get(&token) {
        state |= 1 << 1;
        state |= match record.state {
            State::Home(_) => 1 << 2,
            State::Guarded => 1 << 4,
            State::Read => 1 << 5,
            State::Written => 1 << 6,
            State::Demoting(_) => 1 << 7,
            State::Promoting(_) => 1 << 10,
        };
        if record.wants_home {
            state |= 1 << 8;
        }
    }
    state
}

/// Whether `token`'s bytes are in its GPU copy and not in the page: a write
/// into the page must bring them in first (`kernel_access`). A page at home
/// takes writes in its copy (`write_home`) instead.
pub(super) fn copy_holds_bytes(token: u64) -> bool {
    if LIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    lock().as_ref().and_then(|guards| guards.tokens.get(&token)).is_some_and(|record| match &record.state {
        State::Guarded | State::Read | State::Demoting(_) => true,
        State::Promoting(event) => promote::filled(event),
        State::Written | State::Home(_) => false,
    })
}

/// Before a kernel access to `tokens`, which does not fault, to read only
/// with `read`: the copy's bytes come into each guarded page and its guard
/// goes. Call without the pool lock.
pub(super) fn kernel_access(reaches: Vec<Reach>, read: bool) {
    for Reach { token, title_view } in reaches {
        let event = lock().as_mut().and_then(|guards| guards.release(token, read, title_view));
        if let Some(event) = event {
            after_copy_back(token, &event);
        }
    }
}

/// Guards the 64 KiB page at XMem's view `host` (a GPU tile's address), with
/// `copy` the CPU's mapping of its copy in video memory, which this fills.
/// Returns 1, or 0 when the page cannot be guarded; then nothing changed.
#[unsafe(export_name = "TuxBoxVramGuard")]
pub extern "system" fn guard_export(host: u64, copy: u64) -> i32 {
    install();
    let (Ok(host), Ok(copy)) = (usize::try_from(host), usize::try_from(copy)) else { return 0 };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut guards = lock();
    match guard(&pool, guards.get_or_insert_with(Default::default), host, copy, None) {
        Ok(()) => {
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
            1
        }
        Err(_) => {
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            0
        }
    }
}

fn install() {
    HANDLER.call_once(|| {
        // A guarded view fails a kernel write instead of faulting.
        super::kernel_io::install();
        // SAFETY: the handler only reads the exception record and this module's state.
        unsafe { AddVectoredExceptionHandler(1, Some(fault)) };
    });
}

/// Notes that a host import reaches the title range `address..address +
/// bytes`: its pages may not get copies, and those that have one are
/// reported touched, so the D3D12 layer ends them before GPU work uses the
/// import. Returns how many had a copy.
#[unsafe(export_name = "TuxBoxVramClaim")]
pub extern "system" fn claim_export(address: u64, bytes: u64) -> u32 {
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return 0 };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut guards = lock();
    let guards = guards.get_or_insert_with(Default::default);
    let mut copied = 0;
    for page in (at & !(PAGE - 1)..at.saturating_add(bytes)).step_by(PAGE) {
        let Some(&token) = pool.mappings.get(&page) else { continue };
        if !guards.claimed.insert(token) {
            continue;
        }
        if let Some(host) = guards.tokens.get(&token).map(|record| record.host) {
            guards.note_touched(host);
            copied += 1;
        }
    }
    copied
}

/// The protection the title gave the CPU view at `address`, while a guard
/// holds it at another (no access, or read-only after a read); 0 otherwise.
/// The D3D12 layer asks this where it checks a page's protection, which the
/// guard would otherwise change.
#[unsafe(export_name = "TuxBoxVramProtection")]
pub extern "system" fn protection_export(address: u64) -> u32 {
    if LIVE.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let Ok(at) = usize::try_from(address) else { return 0 };
    let page = at & !(PAGE - 1);
    let guards = lock();
    let Some(guards) = guards.as_ref() else { return 0 };
    let Some(record) = guards.views.get(&page).and_then(|token| guards.tokens.get(token)) else { return 0 };
    if matches!(record.state, State::Written) {
        return 0;
    }
    record.views.iter().find(|(view, _)| *view == page).map_or(0, |&(_, old)| old)
}

/// Whether the copy of the page at tile host `host` holds the page's bytes,
/// which a page the CPU wrote brings in first. 0 when a host import reaches
/// the page, whose copy ends: then the page holds them.
#[unsafe(export_name = "TuxBoxVramCurrent")]
pub extern "system" fn current_export(host: u64) -> i32 {
    let Ok(host) = usize::try_from(host) else { return 0 };
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return 0 };
    let Some(&token) = guards.hosts.get(&host) else { return 0 };
    let record = guards.tokens.get_mut(&token).expect("hosts names a live record");
    record.settle();
    if matches!(record.state, State::Promoting(_)) {
        return 0;
    }
    if matches!(record.state, State::Written) {
        if guards.claimed.contains(&token) {
            return 0;
        }
        Guards::bring_in(record);
    }
    1
}

/// The tokens mapped at `[start, end)`, as `kernel_tokens`, whether or not
/// any page is guarded now.
pub(super) fn tokens_in(pool: &Pool, start: usize, end: usize) -> Vec<u64> {
    (start & !(PAGE - 1)..end)
        .step_by(PAGE)
        .filter_map(|at| pool.mappings.get(&at).copied().or_else(|| pool.tile_token(at)))
        .collect()
}

/// A kernel write into `tokens` begins (`TuxBoxPrepareKernelWrite`) or ends
/// (`TuxBoxFinishKernelWrite`).
pub(super) fn kernel_write(tokens: &[u64], begins: bool) {
    if tokens.is_empty() {
        return;
    }
    let mut guards = lock();
    let guards = guards.get_or_insert_with(Default::default);
    for &token in tokens {
        if begins {
            *guards.kernel_writes.entry(token).or_default() += 1;
        } else if let Some(count) = guards.kernel_writes.get_mut(&token) {
            *count -= 1;
            if *count == 0 {
                guards.kernel_writes.remove(&token);
            }
        }
    }
}

/// A physical access hold `hold` was taken over `tokens`, which
/// `kernel_write` already counts; they are counted until it is released.
/// With no hold (the call failed), they are not counted any more.
pub(super) fn physical_hold(hold: u64, tokens: Vec<u64>) {
    if hold == 0 {
        kernel_write(&tokens, false);
        return;
    }
    if tokens.is_empty() {
        return;
    }
    let mut guards = lock();
    guards.get_or_insert_with(Default::default).physical.insert(hold, tokens);
}

/// The physical access hold `hold` is released.
pub(super) fn physical_release(hold: u64) {
    let tokens = lock().as_mut().and_then(|guards| guards.physical.remove(&hold));
    if let Some(tokens) = tokens {
        kernel_write(&tokens, false);
    }
}

/// Brings the CPU's writes into the copy of the page at tile host `host`,
/// a page the CPU wrote since its guard, and guards its views again, so the
/// copy goes on as the page's bytes. Without `keep`, for a page written too
/// often to keep its copy, it returns 0 instead: the copy ends, and its end
/// (`TuxBoxVramDemote`) guards the page until it merges.
///
/// While a kernel write or a hold on its views (physical access, an import)
/// may write the page through a view no guard covers, neither can happen:
/// the page stays open, and is reported touched again, to be brought in
/// before every batch until it can be guarded. GPU writes to the copy of an
/// open page reach the CPU only once it is guarded again or its copy ends.
///
/// Returns 1 when the copy goes on; 0 for a page the CPU did not write, or
/// one a host import reaches, whose copy must end.
///
/// Views are guarded before the bytes are copied, so a CPU store meanwhile
/// waits for this module's lock and is then brought in like any touch.
#[unsafe(export_name = "TuxBoxVramRefresh")]
pub extern "system" fn refresh_export(host: u64, keep: i32) -> i32 {
    let Ok(host) = usize::try_from(host) else { return 0 };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut locked = lock();
    let Some(guards) = locked.as_mut() else { return 0 };
    let Some(&token) = guards.hosts.get(&host) else { return 0 };
    let record = guards.tokens.get_mut(&token).expect("hosts names a live record");
    record.settle();
    if record.fill.is_some() {
        // Guarded now, the next touch would bring in a copy not yet filled.
        return 0;
    }
    let read = match guards.tokens[&token].state {
        State::Written => false,
        State::Read => true,
        State::Guarded | State::Demoting(_) | State::Promoting(_) | State::Home(_) => return 0,
    };
    if guards.claimed.contains(&token) {
        return 0;
    }
    let guardable = may_guard(&pool, guards, token, host);
    if keep == 0 && guardable {
        return 0;
    }
    if read {
        return guard_read_again(&pool, guards, token, host);
    }
    let list = if guardable { guard_again(&pool, guards, token, host) } else { None };
    let Some(list) = list else {
        Guards::bring_in(guards.tokens.get_mut(&token).expect("checked above"));
        guards.note_touched(host);
        return 1;
    };
    let record = guards.rebook(token, list);
    Guards::bring_in(record);
    record.base = None;
    record.state = State::Guarded;
    if record.wants_home {
        home::enter_again(&pool, guards, token);
    }
    1
}

/// Guards `token`, a page the CPU only read, again. The CPU stored nothing,
/// so nothing is brought in, and GPU writes to the copy since the read stay;
/// a later touch copies them in first, as for any guarded page. Each view
/// keeps the protection it had before its first guard, not the read-only one
/// the read left. A page something unguarded may write ends its copy instead.
fn guard_read_again(pool: &Pool, guards: &mut Guards, token: u64, host: usize) -> i32 {
    let Some(list) = guard_again(pool, guards, token, host) else { return 0 };
    let before: HashMap<usize, PAGE_PROTECTION_FLAGS> = guards.tokens[&token].views.iter().copied().collect();
    let list = list.into_iter().map(|(view, now)| (view, before.get(&view).copied().unwrap_or(now))).collect();
    let record = guards.rebook(token, list);
    record.state = State::Guarded;
    if record.wants_home {
        home::enter_again(pool, guards, token);
    }
    1
}

/// Makes every CPU view of `token`, a page the CPU wrote, inaccessible
/// again, unless something may write it through a view no guard covers: a
/// kernel write, a host import, a hold on a view (physical access, an
/// import), or an alias. Returns each view and its protection; on `None`
/// nothing changed.
fn guard_again(pool: &Pool, guards: &Guards, token: u64, host: usize) -> Option<Vec<(usize, PAGE_PROTECTION_FLAGS)>> {
    if !may_guard(pool, guards, token, host) {
        return None;
    }
    let mut list = Vec::new();
    for &view in pool.views_of(token) {
        if !super::reservations::cpu_reachable(pool, view) {
            continue;
        }
        match protect(view, PAGE_NOACCESS) {
            Some(old) if old != PAGE_NOACCESS => list.push((view, old)),
            other => {
                if let Some(old) = other {
                    protect(view, old);
                }
                for &(view, old) in &list {
                    protect(view, old);
                }
                return None;
            }
        }
    }
    Some(list)
}

/// Whether no writer that a guard does not cover may reach `token`, so that
/// `guard_again` can guard it.
fn may_guard(pool: &Pool, guards: &Guards, token: u64, host: usize) -> bool {
    if guards.kernel_writes.contains_key(&token) || guards.claimed.contains(&token) {
        return false;
    }
    let views = pool.views_of(token);
    !views.contains(&host)
        && !views.iter().any(|v| {
            pool.view_holds.get(v).is_some_and(|&n| n != 0)
                || pool.secondary_aliases.contains(v)
                || pool.readonly_secondary_aliases.contains(v)
        })
}

impl Guards {
    /// `token`'s views are now `list`, guarded by `guard_again`.
    fn rebook(&mut self, token: u64, list: Vec<(usize, PAGE_PROTECTION_FLAGS)>) -> &mut Record {
        let record = self.tokens.get_mut(&token).expect("a live record");
        for &(view, _) in &record.views {
            self.views.remove(&view);
        }
        for &(view, _) in &list {
            self.views.insert(view, token);
            self.known.insert(view);
        }
        record.views = list;
        record
    }
}

/// How many touched pages wait to be taken.
#[unsafe(export_name = "TuxBoxVramPending")]
pub extern "system" fn pending_export() -> u64 {
    PENDING.load(Ordering::Acquire)
}

/// Takes up to `capacity` touched tile hosts into `out`; returns how many.
///
/// # Safety
/// `out` must be writable for `capacity` `u64`s.
#[unsafe(export_name = "TuxBoxVramTouched")]
pub unsafe extern "system" fn touched_export(out: *mut u64, capacity: u32) -> u32 {
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return 0 };
    let count = guards.touched.len().min(capacity as usize);
    for (index, host) in guards.touched.drain(..count).enumerate() {
        // SAFETY: `index < capacity`, and the caller passes that much room.
        unsafe { out.add(index).write(host as u64) };
    }
    PENDING.fetch_sub(count as u64, Ordering::AcqRel);
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Ends the guard of the page at `host` as its copy goes. Returns 1 when the
/// GPU must copy the copy back into the page, and `event` will be set once it
/// has; touches of the page wait for it until `TuxBoxVramFinish`. Returns 0
/// when the CPU wrote the page, or when it has no guard. A page the CPU wrote
/// waits for `event` the same way, then takes in the bytes GPU work wrote and
/// the CPU did not; the copy must stay mapped until `TuxBoxVramFinish`.
#[unsafe(export_name = "TuxBoxVramDemote")]
pub extern "system" fn demote_export(host: u64, event: HANDLE) -> i32 {
    let Ok(host) = usize::try_from(host) else { return 0 };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return 0 };
    let Some(&token) = guards.hosts.get(&host) else { return 0 };
    // The copy goes: the page leaves its home, guarded, and takes the copy back as any guarded page.
    home::leave(guards, token, home::Why::Demoted);
    let record = guards.tokens.get_mut(&token).expect("hosts names a live record");
    match record.state {
        // A copy not yet filled goes back after its fill, on the same queue.
        State::Guarded | State::Read | State::Promoting(_) => {
            let Some(own) = own_event(event) else {
                // Without an event nothing could wait: lift the guard now.
                Guards::sync(record);
                guards.remove(token);
                return 0;
            };
            record.state = State::Demoting(own);
            1
        }
        // GPU work queued before the end may still write the copy: the page
        // is guarded again and takes those writes in once the GPU is done
        // with it (`Guards::merge`), with no copy back over the CPU's writes.
        State::Written if record.base.is_some() => {
            let Some(own) = own_event(event) else {
                guards.remove(token);
                return 0;
            };
            let Some(list) = guard_again(&pool, guards, token, host) else {
                guards.remove(token);
                return 0;
            };
            guards.rebook(token, list).state = State::Demoting(own);
            0
        }
        State::Written | State::Demoting(_) | State::Home(_) => {
            guards.remove(token);
            0
        }
    }
}

/// This module's own handle to the caller's event.
fn own_event(event: HANDLE) -> Option<Arc<OwnedHandle>> {
    let mut own: HANDLE = core::ptr::null_mut();
    // SAFETY: duplicates the caller's live handle into this process.
    let duplicated = unsafe {
        DuplicateHandle(GetCurrentProcess(), event, GetCurrentProcess(), &mut own, 0, 0, DUPLICATE_SAME_ACCESS)
    } != 0;
    // SAFETY: `own` is a new handle this module owns.
    duplicated.then(|| Arc::new(unsafe { OwnedHandle::from_raw_handle(own as _) }))
}

/// Lifts what is left of the guard of the page at `host`, once its copy back
/// has run or when its copy goes without one.
#[unsafe(export_name = "TuxBoxVramFinish")]
pub extern "system" fn finish_export(host: u64) {
    let Ok(host) = usize::try_from(host) else { return };
    let mut guards = lock();
    let Some(guards) = guards.as_mut() else { return };
    if let Some(&token) = guards.hosts.get(&host) {
        if let Some(record) = guards.tokens.get_mut(&token)
            && matches!(record.state, State::Demoting(_))
        {
            Guards::merge(record);
        }
        guards.remove(token);
    }
}

/// Before a kernel read of `address..address + bytes`, such as a
/// `ReadProcessMemory`, which fails instead of faulting on a guarded view.
#[unsafe(export_name = "TuxBoxPrepareKernelRead")]
pub extern "system" fn prepare_kernel_read(address: u64, bytes: u64) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return };
    let tokens = kernel_tokens(&POOL.lock().unwrap_or_else(|e| e.into_inner()), at, at.saturating_add(bytes));
    kernel_access(tokens, true);
}

/// # Safety
/// `out` must be writable for six `u64`s.
#[unsafe(export_name = "TuxBoxVramCounts")]
pub unsafe extern "system" fn counts_export(out: *mut [u64; 6]) {
    let values = core::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    // SAFETY: the caller passes six writable u64s.
    unsafe { out.write(values) };
}

pub(super) unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a valid record for the duration of the call.
    let Some(record) = (unsafe { info.as_ref() }).and_then(|info| unsafe { info.ExceptionRecord.as_ref() }) else {
        return CONTINUE_SEARCH;
    };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || record.ExceptionInformation[0] > 1
        || LIVE.load(Ordering::Acquire) == 0
    {
        return CONTINUE_SEARCH;
    }
    let write = record.ExceptionInformation[0] == 1;
    let page = record.ExceptionInformation[1] & !(PAGE - 1);
    let mut locked = lock();
    let Some(guards) = locked.as_mut() else { return CONTINUE_SEARCH };
    let Some(&token) = guards.views.get(&page) else {
        let lifted = guards.known.contains(&page) && super::private_alias_veh::page_allows_access(page, write);
        return if lifted { CONTINUE_EXECUTION } else { CONTINUE_SEARCH };
    };
    let entry = guards.tokens.get_mut(&token).expect("views names a live record");
    entry.settle();
    let wait = match &entry.state {
        State::Guarded if !write && step_over_flush(info) => return CONTINUE_EXECUTION,
        State::Guarded | State::Promoting(_) => {
            // A copy not yet filled holds nothing the page lacks.
            if matches!(entry.state, State::Guarded) {
                Guards::sync(entry);
            }
            // Before any view lets a store through.
            if write {
                Guards::begin_writes(entry);
            }
            for &(view, old) in &entry.views {
                protect(view, if write { old } else { read_only(old) });
            }
            entry.state = if write { State::Written } else { State::Read };
            None
        }
        State::Read if write => {
            Guards::begin_writes(entry);
            for &(view, old) in &entry.views {
                protect(view, old);
            }
            entry.state = State::Written;
            None
        }
        State::Demoting(event) => Some(event.clone()),
        // A fault on a home page is the title's own protection, or a section watch's.
        State::Read | State::Written | State::Home(_) => {
            return if super::private_alias_veh::page_allows_access(page, write) {
                CONTINUE_EXECUTION
            } else {
                CONTINUE_SEARCH
            };
        }
    };
    if let Some(event) = wait {
        drop(locked);
        after_copy_back(token, &event);
        return CONTINUE_EXECUTION;
    }
    COUNTS[if write { 3 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    let host = entry.host;
    guards.note_touched(host);
    CONTINUE_EXECUTION
}

/// Steps the faulting thread over a cache-line flush (`flush`): true when the
/// instruction at its `Rip` is one.
fn step_over_flush(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes a valid context for the duration of the fault.
    let Some(context) = (unsafe { info.as_ref() }).and_then(|info| unsafe { info.ContextRecord.as_mut() }) else {
        return false;
    };
    // SAFETY: `Rip` is the faulting instruction, on an executable page.
    let Some(length) = flush::flush_len(unsafe { flush::code_at(context.Rip) }) else { return false };
    context.Rip += length as u64;
    flush::note_skipped();
    true
}

#[cfg(test)]
#[path = "../tests/vram_guard.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/vram_promote.rs"]
mod promote_tests;
