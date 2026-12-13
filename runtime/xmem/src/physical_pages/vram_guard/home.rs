//! Homes in video memory for guarded pages (step 3e of
//! `docs/PERFORMANCE_PLAN.md`, route A).
//!
//! A guarded page's copy lives in a `GPU_UPLOAD` heap that the D3D12 layer
//! maps. When the page has one CPU view and nothing else may write it
//! (`may_guard`), the copy can take that view's place: the unix library
//! (`crate::unix_calls`) moves the title's section view aside, to a parking
//! slot, and the copy's mapping onto the title's address. The CPU and the GPU
//! then use one copy of the page, in video memory, with no guard, touch or
//! copy back while it lasts.
//!
//! Anything that would change the title's address, or reach the page other
//! than through it, first sends the page home (`leave`): the copy's mapping
//! goes back into the heap, the parked view returns, and the page is guarded
//! as before, its bytes in the copy. Before XMem unmaps a section view
//! (`before_unmap`), every home page inside it leaves, so Wine never unmaps
//! the driver's memory.
//!
//! While a page is home, the title's address is the copy and the copy's own
//! address in the heap maps nothing: nothing may read or write it there.
use super::{Guards, PAGE, Pool, State, lock, may_guard, protect};
use core::ptr;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA;
use windows_sys::Win32::System::Memory::{
    MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualQuery,
};

/// Where a home page's title view is, and where it is parked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::physical_pages) struct Home {
    pub(in crate::physical_pages) title: usize,
    pub(in crate::physical_pages) park: usize,
}

/// Home pages by title address.
#[derive(Default)]
pub(in crate::physical_pages) struct Homes(BTreeMap<usize, u64>);

/// Home pages live; zero lets `before_unmap` skip the lock.
static LIVE_HOMES: AtomicUsize = AtomicUsize::new(0);
/// Homes made, refused, left, and made again by a refresh.
pub(in crate::physical_pages) static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Pages refused a home, by reason, since the start.
static REFUSED: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Why a page leaves its home.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::physical_pages) enum Why {
    /// Its copy finished with no copy back.
    Finished,
    /// Its copy ends and the GPU copies it back.
    Demoted,
    /// Its title view is unmapped.
    Unmapped,
    /// It gains a second view, which cannot show the copy.
    NewView,
    /// The kernel or XMem reaches it through a view other than the title's.
    Kernel,
    /// Its page is freed.
    Freed,
    /// A host import reaches the page.
    Import,
}

/// `Why`'s names, in its order.
const WHYS: [&str; 7] =
    ["finished", "demoted", "view unmapped", "another view", "kernel or by-token access", "freed", "import"];
/// Homes left since the last report, by `Why`.
static LEFT_FOR: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Parking slots: 64 KiB of reserved, inaccessible address space each, in
/// chunks of `CHUNK`. A slot holds a parked view, or nothing.
struct Parking {
    free: Vec<usize>,
}

const CHUNK: usize = 256 << 20;
static PARKING: Mutex<Parking> = Mutex::new(Parking { free: Vec::new() });

fn take_slot() -> Option<usize> {
    let mut parking = PARKING.lock().unwrap_or_else(|e| e.into_inner());
    if parking.free.is_empty() {
        // SAFETY: a new reservation the OS places; nothing is committed.
        let base = unsafe { VirtualAlloc(core::ptr::null(), CHUNK, MEM_RESERVE, PAGE_NOACCESS) };
        if base.is_null() {
            return None;
        }
        parking.free.extend((0..CHUNK).step_by(PAGE).rev().map(|offset| base.addr() + offset));
    }
    parking.free.pop()
}

fn give_slot(slot: usize) {
    PARKING.lock().unwrap_or_else(|e| e.into_inner()).free.push(slot);
}

fn report(line: &str) {
    let line = format!("TuxBox xmem: video-memory home: {line}\n\0");
    // SAFETY: `line` ends in a NUL and outlives the call.
    unsafe { OutputDebugStringA(line.as_ptr()) };
}

/// Gives `token`, guarded, a home in its copy. On an error nothing changed.
pub(super) fn enter(pool: &Pool, guards: &mut Guards, token: u64) -> Result<(), &'static str> {
    let calls = crate::unix_calls::calls().ok_or("no unix library")?;
    let record = guards.tokens.get(&token).ok_or("not guarded")?;
    if !matches!(record.state, State::Guarded) {
        return Err("not guarded");
    }
    let &[(title, old)] = record.views.as_slice() else { return Err("not one CPU view") };
    if pool.views_of(token).len() != 1 {
        return Err("a view the CPU cannot reach");
    }
    if !may_guard(pool, guards, token, record.host) {
        return Err("another writer");
    }
    let copy = record.copy;
    let park = take_slot().ok_or("no parking")?;
    // SAFETY: the title view is guarded, so a title access waits for this module's lock; the slot is
    // reserved address space only this module uses; the copy's mapping is the D3D12 layer's, given to
    // the guard for as long as the record lives.
    unsafe {
        if calls.move_pages(title, park, PAGE).is_err() {
            give_slot(park);
            return Err("the title view did not move");
        }
        if calls.move_pages(copy, title, PAGE).is_err() {
            if calls.move_pages(park, title, PAGE).is_err() {
                report(&format!("the title view at {title:#x} did not come back from {park:#x}"));
            }
            give_slot(park);
            return Err("the copy did not move");
        }
    }
    let record = guards.tokens.get_mut(&token).expect("checked above");
    record.state = State::Home(Home { title, park });
    guards.homes.0.insert(title, token);
    LIVE_HOMES.fetch_add(1, Ordering::AcqRel);
    // Wine's record and the moved mapping take the title's protection.
    protect(title, old);
    Ok(())
}

/// `token`'s page, guarded again after it left its home, goes back home
/// if it still can (`enter`).
pub(super) fn enter_again(pool: &Pool, guards: &mut Guards, token: u64) {
    if enter(pool, guards, token).is_ok() {
        COUNTS[3].fetch_add(1, Ordering::Relaxed);
    }
}

/// Sends `token` home if it is: the copy's mapping goes back into the heap
/// and the title view returns, guarded, the page's bytes in the copy.
pub(super) fn leave(guards: &mut Guards, token: u64, why: Why) {
    let Some(record) = guards.tokens.get_mut(&token) else { return };
    let State::Home(home) = record.state else { return };
    let calls = crate::unix_calls::calls().expect("a home was made through the unix library");
    // Wine's record first; a title access now waits for this module's lock.
    protect(home.title, PAGE_NOACCESS);
    // SAFETY: as in `enter`, the other way: the title address shows the copy, the slot the title view.
    unsafe {
        if calls.move_pages(home.title, record.copy, PAGE).is_err() {
            report(&format!("the copy at {:#x} did not leave {:#x}", record.copy, home.title));
        }
        if calls.open(record.copy, PAGE).is_err() {
            report(&format!("the copy at {:#x} did not open", record.copy));
        }
        if calls.move_pages(home.park, home.title, PAGE).is_err() {
            report(&format!("the title view at {:#x} did not come back from {:#x}", home.title, home.park));
        }
    }
    give_slot(home.park);
    record.state = State::Guarded;
    guards.homes.0.remove(&home.title);
    LIVE_HOMES.fetch_sub(1, Ordering::AcqRel);
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    LEFT_FOR[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// Writes `len` bytes from `src` at `within` into `token`'s page while it is
/// at home: into its copy, at the title's address, opened for the write and
/// then given its protection back. False when the page is not at home.
///
/// # Safety
/// `src` holds `len` readable bytes, and `within + len <= PAGE`.
pub(in crate::physical_pages) unsafe fn write_home(token: u64, within: usize, src: *const u8, len: usize) -> bool {
    if LIVE_HOMES.load(Ordering::Acquire) == 0 {
        return false;
    }
    // Held through the write, so the page cannot leave its home meanwhile.
    let locked = lock();
    let Some(State::Home(home)) = locked.as_ref().and_then(|guards| guards.tokens.get(&token)).map(|r| r.state.clone())
    else {
        return false;
    };
    let Some(old) = protect(home.title, PAGE_READWRITE) else { return false };
    // SAFETY: the title's address maps the copy's `PAGE` bytes, writable now; `src` holds `len` bytes
    // and `within + len <= PAGE` (`# Safety`).
    unsafe { core::ptr::copy_nonoverlapping(src, (home.title + within) as *mut u8, len) };
    protect(home.title, old);
    true
}

/// The end of the view `view`, which XMem mapped: its pages share its
/// allocation base.
fn view_end(view: usize) -> usize {
    let mut end = view;
    loop {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `VirtualQuery` writes at most the size passed into the local.
        let got = unsafe { VirtualQuery(end as _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.AllocationBase.addr() != view || info.RegionSize == 0 {
            return end;
        }
        end = info.BaseAddress.addr() + info.RegionSize;
    }
}

/// Before XMem unmaps the section view at `view`: every home page inside it
/// leaves, and is reported touched so the D3D12 layer ends its copy, which
/// brings its bytes back into the page.
pub(crate) fn before_unmap(view: usize) {
    if LIVE_HOMES.load(Ordering::Acquire) == 0 {
        return;
    }
    let end = view_end(view).max(view + PAGE);
    let mut locked = lock();
    let Some(guards) = locked.as_mut() else { return };
    let tokens: Vec<u64> = guards.homes.0.range(view..end).map(|(_, &token)| token).collect();
    for token in tokens {
        leave(guards, token, Why::Unmapped);
        let host = guards.tokens[&token].host;
        guards.note_touched(host);
    }
}

/// Guards the page at XMem's view `host` (a GPU tile's address) with `copy`
/// the CPU's mapping of its copy in video memory, as `TuxBoxVramGuard` does,
/// then gives it a home in the copy where it can have one. Returns 2 for a
/// home, 1 for a guard only, 0 when the page cannot be guarded; then nothing
/// changed. While the page is home, nothing may use `copy`.
#[unsafe(export_name = "TuxBoxVramHome")]
pub extern "system" fn home_export(host: u64, copy: u64) -> i32 {
    if super::guard_export(host, copy) == 0 {
        return 0;
    }
    let Ok(host) = usize::try_from(host) else { return 1 };
    let pool = crate::physical_pages::POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut locked = lock();
    let Some(guards) = locked.as_mut() else { return 1 };
    let Some(&token) = guards.hosts.get(&host) else { return 1 };
    if let Some(record) = guards.tokens.get_mut(&token) {
        record.wants_home = true;
    }
    match enter(&pool, guards, token) {
        Ok(()) => {
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
            2
        }
        Err(reason) => {
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
            match refused.iter_mut().find(|(seen, _)| *seen == reason) {
                Some((_, pages)) => *pages += 1,
                None => refused.push((reason, 1)),
            }
            1
        }
    }
}

/// Homes live, then made, refused and left since the last call, into four
/// `u64`s.
///
/// # Safety
/// `out` must be writable for four `u64`s.
#[unsafe(export_name = "TuxBoxVramHomeCounts")]
pub unsafe extern "system" fn counts_export(out: *mut [u64; 4]) {
    let [made, refused, left, again] = core::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let live = LIVE_HOMES.load(Ordering::Acquire) as u64;
    let why: [u64; 7] = core::array::from_fn(|i| LEFT_FOR[i].swap(0, Ordering::Relaxed));
    if why.iter().any(|&n| n != 0) {
        let parts: Vec<String> = WHYS.iter().zip(why).map(|(name, n)| format!("{name} {n}")).collect();
        let races = crate::unix_calls::calls().map_or(0, crate::unix_calls::UnixCalls::races);
        report(&format!(
            "homes left for: {}; back home after a refresh: {again}; moved-from addresses taken first: {races}",
            parts.join(", ")
        ));
    }
    if live != 0 {
        report_windows();
    }
    // SAFETY: the caller passes four writable u64s.
    unsafe { out.write([live, made, refused, left]) };
}

/// Reports how home pages fall in the windows the D3D12 layer imports for
/// GPU tiles (`gpu_tiles::shared_window`): a whole view of up to 256 MiB, or
/// the 2 MiB cluster around a page of a larger one. A host import pins every
/// page of its window, so a page's host memory can be freed only once no
/// import of its window is left: a window wholly at home could let all of
/// its memory go.
fn report_windows() {
    const WHOLE_VIEW: usize = 256 << 20;
    const CLUSTER: usize = 2 << 20;
    let hosts: Vec<usize> = {
        let locked = lock();
        let Some(guards) = locked.as_ref() else { return };
        guards.tokens.values().filter(|r| matches!(r.state, State::Home(_))).map(|r| r.host).collect()
    };
    let mut clusters: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for &host in &hosts {
        *clusters.entry(host & !(CLUSTER - 1)).or_default() += 1;
    }
    let whole_clusters = clusters.values().filter(|&&pages| pages * PAGE == CLUSTER).count();
    let mut views: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut windows: std::collections::HashMap<(usize, usize), usize> = std::collections::HashMap::new();
    for &host in &hosts {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `VirtualQuery` writes at most the size passed into the local.
        if unsafe { VirtualQuery(host as _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            continue;
        }
        let base = info.AllocationBase.addr();
        let end = *views.entry(base).or_insert_with(|| view_end(base));
        let window = if end - base <= WHOLE_VIEW {
            (base, end - base)
        } else {
            let start = (host & !(CLUSTER - 1)).max(base);
            (start, (start + CLUSTER).min(end) - start)
        };
        *windows.entry(window).or_default() += 1;
    }
    let (mut whole, mut whole_bytes, mut partial, mut partial_home) = (0usize, 0usize, 0usize, 0usize);
    for (&(_, bytes), &pages) in &windows {
        if pages * PAGE >= bytes {
            whole += 1;
            whole_bytes += bytes;
        } else {
            partial += 1;
            partial_home += pages;
        }
    }
    report(&format!(
        "home windows: {whole} wholly at home ({} MiB), {partial} partly ({} MiB of their pages at home); \
         2 MiB clusters wholly at home: {whole_clusters} of {} ({} MiB)",
        whole_bytes >> 20,
        (partial_home * PAGE) >> 20,
        clusters.len(),
        whole_clusters * (CLUSTER >> 20)
    ));
    let refused: Vec<String> = REFUSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(reason, pages)| format!("{reason} {pages}"))
        .collect();
    report(&format!("homes refused so far, by reason: {}", refused.join(", ")));
}

/// Where the CPU reaches the copy of the page at tile host `host` now: the
/// title's address while it is the page's home, else its own mapping; 0 for
/// a page with no copy. A page may leave its home at any time, after which
/// the title's address shows it guarded, so a read or write there is still
/// the page's.
#[unsafe(export_name = "TuxBoxVramAddress")]
pub extern "system" fn address_export(host: u64) -> u64 {
    let Ok(host) = usize::try_from(host) else { return 0 };
    let locked = lock();
    let Some(guards) = locked.as_ref() else { return 0 };
    let Some(record) = guards.hosts.get(&host).and_then(|token| guards.tokens.get(token)) else { return 0 };
    match record.state {
        State::Home(home) => home.title as u64,
        State::Guarded | State::Read | State::Written | State::Demoting(_) | State::Promoting(_) => record.copy as u64,
    }
}

/// Reads (`write` 0) or writes `bytes` bytes of `buffer` at `offset` in the
/// copy of the page at tile host `host`, under this module's lock, so the
/// copy cannot move meanwhile: at the title's address while it is the page's
/// home, opened for the access and then given its protection back, else in
/// its heap. A page the CPU wrote brings its writes into the copy first, as
/// `TuxBoxVramCurrent` does.
///
/// Returns 2 at home, where the copy alone holds the page's bytes; 1 in its
/// heap; 0 when the page has no copy, a host import reaches it, or the range
/// leaves the page.
///
/// # Safety
/// `buffer` is valid for `bytes` bytes, readable, and writable unless `write`.
#[unsafe(export_name = "TuxBoxVramCopyAccess")]
pub unsafe extern "system" fn copy_access_export(
    host: u64,
    offset: u64,
    buffer: *mut u8,
    bytes: u64,
    write: i32,
) -> i32 {
    let (Ok(host), Ok(offset), Ok(bytes)) = (usize::try_from(host), usize::try_from(offset), usize::try_from(bytes))
    else {
        return 0;
    };
    if offset.checked_add(bytes).is_none_or(|end| end > PAGE) {
        return 0;
    }
    let mut locked = lock();
    let Some(guards) = locked.as_mut() else { return 0 };
    let Some(&token) = guards.hosts.get(&host) else { return 0 };
    let claimed = guards.claimed.contains(&token);
    let record = guards.tokens.get_mut(&token).expect("hosts names a live record");
    record.settle();
    let (at, home) = match &record.state {
        // The copy is not filled yet: the page holds the bytes.
        State::Promoting(_) => return 0,
        State::Home(home) => (home.title, true),
        State::Written if claimed => return 0,
        State::Written => {
            Guards::bring_in(record);
            (record.copy, false)
        }
        State::Guarded | State::Read | State::Demoting(_) => (record.copy, false),
    };
    let old = if home {
        let Some(old) = protect(at, PAGE_READWRITE) else { return 0 };
        Some(old)
    } else {
        None
    };
    // SAFETY: `at` maps the copy's `PAGE` bytes, writable now, while the lock is held;
    // `offset + bytes <= PAGE`, and `buffer` holds `bytes` bytes (`# Safety`).
    unsafe {
        if write != 0 {
            ptr::copy_nonoverlapping(buffer.cast_const(), (at + offset) as *mut u8, bytes);
        } else {
            ptr::copy_nonoverlapping((at + offset) as *const u8, buffer, bytes);
        }
    }
    if let Some(old) = old {
        protect(at, old);
    }
    if home { 2 } else { 1 }
}
