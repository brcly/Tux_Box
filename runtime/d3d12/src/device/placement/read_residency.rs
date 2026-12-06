//! Keep resident only the textures bindless programs actually read.
//!
//! A program that indexes the resource heap can reach every view in it, so a
//! batch with one counts every texture there as used: each is given memory and
//! checked against title memory before the batch runs. In ProjectScarlett's
//! story intro that is about 32,000 textures and 8.6 GB; video memory fills,
//! textures spill to system memory and the GPU slows to seconds a frame.
//!
//! Unless `TUXBOX_READ_RESIDENCY=0`, such a program's root carries the heap
//! bitmap and its translation notes, in the bitmap's read half, the host heap
//! index of each image view it takes from the heap (`tuxbox_dxbc::heap_writes`). After
//! the batch the bits stamp the textures read with the current frame and the
//! wall time. A batch whose heap reach came only from such programs then
//! gathers, from that reach, only textures read within the last [`WINDOW`]
//! frames and within the last [`WINDOW_MS`] milliseconds of wall time. Others
//! stay as they are until a program reads one: that read finds the image
//! unbacked or stale, and the next batch backs and refreshes it.
//!
//! Every index a heap can hold has its own bit: a D3D12 heap holds at most a
//! million descriptors. The read half's bit 0 marks an index past them, which
//! names no view, such as a lane that bound a view it never reads.
use super::Texture;
use std::cell::Cell;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Frames a read keeps a texture gathered.
pub(super) const WINDOW: u64 = 120;

/// Milliseconds a read keeps a texture gathered. The frame window alone is an
/// unreliable unit of wall time: a world that presented one frame every few
/// seconds would hold everything it read for minutes, and every batch would
/// then gather the whole scene. Wall time bounds the kept set at any frame
/// rate. `TUXBOX_READ_RESIDENCY_WINDOW_MS` overrides it; `0` keeps the frame
/// window alone.
static WINDOW_MS: LazyLock<u64> = LazyLock::new(|| {
    std::env::var("TUXBOX_READ_RESIDENCY_WINDOW_MS").ok().and_then(|text| text.trim().parse().ok()).unwrap_or(10_000)
});

/// The process start read stamps measure from. Monotonic, so a clock
/// correction can neither hold textures gathered nor drop them early.
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Millis since [`START`] plus one, so a read in the first millisecond still
/// stamps a nonzero time and zero keeps meaning never read.
fn millis() -> u64 {
    stamp_ms(START.elapsed())
}

fn stamp_ms(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX).saturating_add(1)
}

/// When a bindless program last read a texture: the frame plus one and
/// [`millis`]. Zero in either means never.
#[derive(Default)]
pub(super) struct ReadStamp {
    frame: AtomicU64,
    at: AtomicU64,
}

/// Whether a read stamped at `stamp` millis is within `window_ms` of `now_ms`.
/// A zero stamp means never read; a zero window drops the time bound, not the
/// frame bound. A stamp newer than `now_ms` counts until it ages past.
fn within_ms(stamp: u64, now_ms: u64, window_ms: u64) -> bool {
    stamp != 0 && (window_ms == 0 || now_ms.saturating_sub(stamp) <= window_ms)
}

pub(crate) fn enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var("TUXBOX_READ_RESIDENCY").ok().as_deref().map(str::trim) != Some("0"));
    *ENABLED
}

fn frame() -> u64 {
    super::FRAME.load(Ordering::Relaxed)
}

/// `stamp` is a frame plus one, so zero means never.
fn within(stamp: u64, now: u64) -> bool {
    stamp != 0 && now.saturating_sub(stamp - 1) <= WINDOW
}

/// A program bound a view at an index past every heap's last.
pub(super) fn note_past_heaps() {
    STATS.past.fetch_add(1, Ordering::Relaxed);
    report();
}

pub(super) fn note_read(texture: &Texture) {
    texture.read.frame.store(frame() + 1, Ordering::Relaxed);
    texture.read.at.store(millis(), Ordering::Relaxed);
    STATS.marked.fetch_add(1, Ordering::Relaxed);
    report();
}

/// Count the descriptors visited by one submission locally. Publish after the
/// descriptor-map lock has been released so reporting never blocks a descriptor writer.
#[derive(Default)]
pub(super) struct Gather {
    kept: Cell<u64>,
    kept_bytes: Cell<u64>,
    left: Cell<u64>,
    left_bytes: Cell<u64>,
}

impl Gather {
    pub(super) fn keep(&self, texture: &Texture) -> bool {
        let kept = within(texture.read.frame.load(Ordering::Relaxed), frame())
            && within_ms(texture.read.at.load(Ordering::Relaxed), millis(), *WINDOW_MS);
        if kept {
            self.kept.set(self.kept.get() + 1);
            self.kept_bytes.set(self.kept_bytes.get() + texture.size);
        } else {
            self.left.set(self.left.get() + 1);
            self.left_bytes.set(self.left_bytes.get() + texture.size);
        }
        kept
    }
}

impl Drop for Gather {
    fn drop(&mut self) {
        if self.kept.get() == 0 && self.left.get() == 0 {
            return;
        }
        STATS.kept.fetch_add(self.kept.get(), Ordering::Relaxed);
        STATS.kept_bytes.fetch_add(self.kept_bytes.get(), Ordering::Relaxed);
        STATS.left.fetch_add(self.left.get(), Ordering::Relaxed);
        STATS.left_bytes.fetch_add(self.left_bytes.get(), Ordering::Relaxed);
        report();
    }
}

#[derive(Default)]
struct Stats {
    kept: AtomicU64,
    kept_bytes: AtomicU64,
    left: AtomicU64,
    left_bytes: AtomicU64,
    marked: AtomicU64,
    past: AtomicU64,
}

static STATS: LazyLock<Stats> = LazyLock::new(Stats::default);
/// When the counts were last logged, and milliseconds after it the next log is due.
static SINCE: LazyLock<Instant> = LazyLock::new(Instant::now);
static NEXT: AtomicU64 = AtomicU64::new(REPORT_MS);
const REPORT_MS: u64 = 5000;

/// Log accumulated descriptor visits and GPU feedback every few seconds.
fn report() {
    let now = u64::try_from(SINCE.elapsed().as_millis()).unwrap_or(u64::MAX);
    let due = NEXT.load(Ordering::Relaxed);
    if now < due || NEXT.compare_exchange(due, now + REPORT_MS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
    let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    crate::diagnostics::log(&format!(
        "read residency {:.1}s: kept {} views ({:.1} MiB), left out {} ({:.1} MiB), textures read {}, indices past the heaps {}",
        Duration::from_millis(now + REPORT_MS - due).as_secs_f64(),
        take(&STATS.kept),
        mib(take(&STATS.kept_bytes)),
        take(&STATS.left),
        mib(take(&STATS.left_bytes)),
        take(&STATS.marked),
        take(&STATS.past),
    ));
}

#[cfg(test)]
#[path = "../../tests/device/placement/read_residency.rs"]
mod tests;
