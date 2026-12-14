//! With `TUXBOX_LOCK_STATS=1`, time the waits for and holds of the arena
//! `tables` lock by call site, and break down `gpu_table`'s path under the
//! write lock; both are logged about every 5 s. This found a full heap's
//! evictions holding the write lock for most of each frame.
#![allow(missing_docs, clippy::cast_possible_truncation)]

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Default, Clone, Copy)]
struct Stat {
    count: u64,
    wait_ns: u64,
    hold_ns: u64,
    max_hold_ns: u64,
}

static STATS: Mutex<Option<HashMap<(&'static str, u32, bool), Stat>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("TUXBOX_LOCK_STATS").is_some_and(|v| v == "1"));
    *ON
}

// Recording threads visit these paths for every table. Keep clock reads
// and writes to shared cache lines out of the lock when tracing is off.
pub(super) fn stamp() -> Option<Instant> {
    enabled().then(Instant::now)
}

pub(super) fn count(counter: &AtomicU64, value: u64) {
    if enabled() {
        counter.fetch_add(value, Ordering::Relaxed);
    }
}

pub(super) fn elapsed(counter: &AtomicU64, since: Option<Instant>) {
    if let Some(since) = since {
        counter.fetch_add(nanos(since.elapsed()), Ordering::Relaxed);
    }
}

fn start() -> &'static Instant {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now)
}

pub(super) struct Timed<G> {
    pub(super) guard: G,
    since: Option<Instant>,
    wait_ns: u64,
    at: &'static Location<'static>,
    write: bool,
}

impl<G> Timed<G> {
    pub(super) fn new(guard: G, asked: Option<Instant>, at: &'static Location<'static>, write: bool) -> Self {
        let since = asked.map(|_| Instant::now());
        let wait_ns = since.zip(asked).map_or(0, |(held, start)| nanos(held.duration_since(start)));
        Self { guard, since, wait_ns, at, write }
    }
}

impl<G: Deref> Deref for Timed<G> {
    type Target = G::Target;
    fn deref(&self) -> &G::Target {
        &self.guard
    }
}

impl<G: DerefMut> DerefMut for Timed<G> {
    fn deref_mut(&mut self) -> &mut G::Target {
        &mut self.guard
    }
}

impl<G> Drop for Timed<G> {
    fn drop(&mut self) {
        let Some(since) = self.since else { return };
        let hold = nanos(since.elapsed());
        let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
        let map = stats.get_or_insert_with(HashMap::new);
        let s = map.entry((self.at.file(), self.at.line(), self.write)).or_default();
        s.count += 1;
        s.wait_ns += self.wait_ns;
        s.hold_ns += hold;
        s.max_hold_ns = s.max_hold_ns.max(hold);
        let now = start().elapsed().as_millis() as u64;
        if now < NEXT.load(Ordering::Relaxed) {
            return;
        }
        NEXT.store(now + 5000, Ordering::Relaxed);
        let mut all: Vec<_> = map.drain().collect();
        drop(stats);
        crate::diagnostics::log(&slow_report());
        all.sort_by_key(|(_, s)| std::cmp::Reverse(s.hold_ns + s.wait_ns));
        for ((file, line, write), s) in all.iter().take(8) {
            crate::diagnostics::log(&format!(
                "arena lock {}:{line} {}: {} times, waited {:.1} ms, held {:.1} ms (max {:.2} ms)",
                file.rsplit(['/', '\\']).next().unwrap_or(file),
                if *write { "write" } else { "read" },
                s.count,
                s.wait_ns as f64 / 1e6,
                s.hold_ns as f64 / 1e6,
                s.max_hold_ns as f64 / 1e6
            ));
        }
    }
}

// What `gpu_table`'s path under the write lock did, since the last report.
pub(super) static SLOW_FOUND: AtomicU64 = AtomicU64::new(0);
pub(super) static SLOW_DIRECT: AtomicU64 = AtomicU64::new(0);
pub(super) static SLOW_FRESH: AtomicU64 = AtomicU64::new(0);
pub(super) static ALLOC_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static INLINE_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static COPIED: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static LENGTH: AtomicU64 = AtomicU64::new(0);

/// `elapsed` in nanoseconds, saturating.
pub(super) fn nanos(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

pub(super) fn slow_report() -> String {
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    format!(
        "gpu_table slow path: found {} direct {} fresh {}; alloc {:.1} ms; inline {:.1} ms, records copied {} unchanged {}, table length sum {}",
        take(&SLOW_FOUND),
        take(&SLOW_DIRECT),
        take(&SLOW_FRESH),
        take(&ALLOC_NS) as f64 / 1e6,
        take(&INLINE_NS) as f64 / 1e6,
        take(&COPIED),
        take(&SKIPPED),
        take(&LENGTH),
    )
}
