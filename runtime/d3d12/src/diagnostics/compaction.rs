//! `TUXBOX_TRACE_AS_COMPACTION=1`: check the acceleration-structure compaction
//! handshake for the title's compaction race (docs/fork-ray-tracing.md, "Known
//! gaps"): the title asks for a structure's compacted size (list slot 118), reads
//! it a frame or two later without checking that it arrived, sizes a place by it
//! and has the structure copied there (slot 119, COMPACT). A stale size makes
//! the copy overrun its neighbours; TuxBox compacts in place when source and
//! destination both live in the title's structure pool.
//!
//! For every COMPACT copy this logs the backing kinds, the size the title can
//! read from its own memory now, whether that size was asked for in the same
//! command list (it cannot have arrived), and the first other live structure
//! that starts inside `[destination, destination + size)`. Each copy's size slot
//! is read again two seconds later; a changed value means the title sized the
//! place with a stale number. Off by default; zero cost beyond one env check.
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

static ENABLED: LazyLock<bool> =
    LazyLock::new(|| std::env::var("TUXBOX_TRACE_AS_COMPACTION").is_ok_and(|v| !v.is_empty() && v != "0"));

pub(crate) fn enabled() -> bool {
    *ENABLED
}

#[derive(Clone, Copy)]
struct Request {
    slot: u64,
    list: usize,
    at: Instant,
}

struct Pending {
    slot: u64,
    seen: u64,
    source: u64,
    destination: u64,
    at: Instant,
}

#[derive(Default)]
struct State {
    /// Latest size request per guest structure address.
    requests: HashMap<u64, Request>,
    pending: VecDeque<Pending>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Mutex::default);
static COPIES: AtomicU64 = AtomicU64::new(0);
static FLAGGED: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);
const RECHECK_AFTER: Duration = Duration::from_secs(2);
const MAX_REQUESTS: usize = 1 << 16;
const MAX_PENDING: usize = 4096;

/// Read a u64 of title memory only when the page is committed and readable.
fn read_title_u64(va: u64) -> Option<u64> {
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    if va == 0 || !va.is_multiple_of(8) {
        return None;
    }
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQuery only reads the address space's description into `mbi`.
    if unsafe { VirtualQuery(Some(va as _), &mut mbi, size_of_val(&mbi)) } == 0
        || mbi.State != MEM_COMMIT
        || mbi.Protect.0 & (PAGE_GUARD.0 | PAGE_NOACCESS.0) != 0
        || mbi.Protect.0 == 0
        || (mbi.BaseAddress as u64).saturating_add(mbi.RegionSize as u64) < va.saturating_add(8)
    {
        return None;
    }
    // SAFETY: the page holding all eight bytes is committed and readable.
    Some(unsafe { std::ptr::read_volatile(va as *const u64) })
}

fn should_log(n: u64) -> bool {
    n <= 64 || n.is_power_of_two()
}

/// Slot 118: `count` sizes for `sources` go to `slot_base + 8 * i`.
pub(crate) fn note_request(list: usize, slot_base: u64, sources: &[u64]) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.requests.len() + sources.len() > MAX_REQUESTS {
        state.requests.clear();
    }
    for (i, &source) in sources.iter().enumerate() {
        state.requests.insert(source, Request { slot: slot_base + 8 * i as u64, list, at: now });
    }
    recheck(&mut state, now);
}

/// Slot 119 with COMPACT. `first_inside(lo, hi)` returns the first other live
/// structure whose guest address lies in `(lo, hi)`.
pub(crate) fn note_copy(
    list: usize,
    source: u64,
    destination: u64,
    source_kind: &str,
    destination_kind: &str,
    first_inside: impl Fn(u64, u64) -> Option<u64>,
) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    let n = COPIES.fetch_add(1, Ordering::Relaxed) + 1;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    recheck(&mut state, now);
    let request = state.requests.get(&source).copied();
    let seen = request.and_then(|r| read_title_u64(r.slot));
    let same_list = request.is_some_and(|r| r.list == list);
    let overlap =
        seen.filter(|&size| size != 0).and_then(|size| first_inside(destination, destination.saturating_add(size)));
    let in_place = source_kind == "pool" && destination_kind == "pool";
    let problems: Vec<&str> = [
        (request.is_none(), "no size request seen"),
        (request.is_some() && seen.is_none(), "size slot unreadable"),
        (seen == Some(0), "size reads 0"),
        (same_list, "size asked in this same list"),
        (overlap.is_some(), "another structure starts inside the sized place"),
    ]
    .into_iter()
    .filter_map(|(hit, why)| hit.then_some(why))
    .collect();
    let flagged = !problems.is_empty();
    let f = if flagged { FLAGGED.fetch_add(1, Ordering::Relaxed) + 1 } else { FLAGGED.load(Ordering::Relaxed) };
    if should_log(n) || (flagged && should_log(f)) {
        super::log(&format!(
            "AS compaction copy #{n} src={source:#x} dst={destination:#x} backing={source_kind}->{destination_kind}{} title_size={} asked_ago_ms={} {}{}",
            if in_place { " (in place)" } else { "" },
            seen.map_or_else(|| "?".into(), |s| s.to_string()),
            request.map_or_else(|| "-".into(), |r| now.duration_since(r.at).as_millis().to_string()),
            overlap.map_or_else(String::new, |g| format!("overlaps={g:#x} ")),
            if flagged { format!("<-- {}", problems.join("; ")) } else { String::from("ok") },
        ));
    }
    if let (Some(r), Some(seen)) = (request, seen) {
        if state.pending.len() >= MAX_PENDING {
            state.pending.pop_front();
        }
        state.pending.push_back(Pending { slot: r.slot, seen, source, destination, at: now });
    }
    if n.is_multiple_of(512) {
        super::log(&format!(
            "AS compaction summary: copies={n} flagged={} stale_sizes={}",
            FLAGGED.load(Ordering::Relaxed),
            STALE.load(Ordering::Relaxed),
        ));
    }
}

/// Copies at least two seconds old: did their size slot change afterwards?
fn recheck(state: &mut State, now: Instant) {
    while let Some(p) = state.pending.front() {
        if now.duration_since(p.at) < RECHECK_AFTER {
            break;
        }
        let p = state.pending.pop_front().expect("front exists");
        if let Some(later) = read_title_u64(p.slot)
            && later != p.seen
        {
            let n = STALE.fetch_add(1, Ordering::Relaxed) + 1;
            if should_log(n) {
                super::log(&format!(
                    "AS compaction STALE SIZE #{n} src={:#x} dst={:#x}: title sized the copy with {} but the slot now holds {}{}",
                    p.source,
                    p.destination,
                    p.seen,
                    later,
                    if later > p.seen {
                        " (the real structure is larger: an in-place copy overran its place)"
                    } else {
                        ""
                    },
                ));
            }
        }
    }
}

/// First guest address in a sorted `published` snapshot that lies strictly
/// inside `(lo, hi)`.
pub(crate) fn first_published_inside(published: &[(u64, u64)], lo: u64, hi: u64) -> Option<u64> {
    let start = published.partition_point(|&(guest, _)| guest <= lo);
    published.get(start).map(|&(guest, _)| guest).filter(|&guest| guest < hi)
}

#[cfg(test)]
#[path = "../tests/diagnostics_compaction.rs"]
mod tests;
