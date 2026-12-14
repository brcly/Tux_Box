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
//! A texture placed within the last [`PLACED_MS`] milliseconds counts as read,
//! unless it lies over remapped pages, which the host can stage only between
//! batches of an idle queue.
//! The title places streamed textures by the hundred a frame, shortly before
//! it draws with them; gathered only after a read, each would be sampled
//! unbacked, as zeros, by its first draws. In a cutscene, where nearly every
//! frame is a new shot, that showed black faces and missing walls.
//!
//! A heap walk leaves a view out without touching its texture where the
//! texture's address is not in [`Recent`], the textures a read or placement
//! stamped within the windows. Touching each texture of a whole heap cost the
//! submit thread a tenth of its time in ProjectScarlett's world (run 393).
//!
//! Every index a heap can hold has its own bit: a D3D12 heap holds at most a
//! million descriptors. The read half's bit 0 marks an index past them, which
//! names no view, such as a lane that bound a view it never reads.
pub(super) mod idle;

use super::descriptors::Narrow;
use super::{Texture, lock};
use std::cell::Cell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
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

/// Milliseconds a placement counts as a read, so the batches after it gather
/// the texture before a program samples it. `TUXBOX_READ_RESIDENCY_PLACED_MS`
/// overrides it; `0` turns the presumption off.
static PLACED_MS: LazyLock<u64> = LazyLock::new(|| {
    std::env::var("TUXBOX_READ_RESIDENCY_PLACED_MS").ok().and_then(|text| text.trim().parse().ok()).unwrap_or(3_000)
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
/// [`millis`]. Zero in either means never. `placed` is the [`millis`] the
/// texture was placed at, zero for one stamped otherwise.
#[derive(Default)]
pub(super) struct ReadStamp {
    frame: AtomicU64,
    at: AtomicU64,
    placed: AtomicU64,
    /// The [`millis`] of the last read noted in [`Recent`], zero for none.
    noted: AtomicU64,
}

impl ReadStamp {
    /// The stamp of a texture placed now.
    pub(super) fn placed() -> Self {
        Self::placed_at(millis())
    }

    pub(super) fn placed_at(at: u64) -> Self {
        Self { placed: AtomicU64::new(at), ..Self::default() }
    }

    #[cfg(test)]
    pub(super) fn set_placed_for_test(&self, at: u64) {
        self.placed.store(at, Ordering::Relaxed);
    }
}

/// Whether a gather at `frame` and `now_ms` keeps the texture `stamp`
/// belongs to: read within both windows, or placed within `placed_ms`.
fn kept(stamp: &ReadStamp, frame: u64, now_ms: u64, window_ms: u64, placed_ms: u64) -> bool {
    let read = within(stamp.frame.load(Ordering::Relaxed), frame)
        && within_ms(stamp.at.load(Ordering::Relaxed), now_ms, window_ms);
    read || (placed_ms != 0 && within_ms(stamp.placed.load(Ordering::Relaxed), now_ms, placed_ms))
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
    if let Some(until) = read_at(&texture.read, frame(), millis(), *WINDOW_MS) {
        pend(texture, until);
    }
    STATS.marked.fetch_add(1, Ordering::Relaxed);
    report();
}

/// Stamps a read at `frame` and `at` millis. Returns the millis until which
/// [`Recent`] must hold the texture where the read is to be noted there: the
/// first, and then one each [`SLACK_MS`], which lengthens what it holds.
pub(super) fn read_at(stamp: &ReadStamp, frame: u64, at: u64, window_ms: u64) -> Option<u64> {
    stamp.frame.store(frame + 1, Ordering::Relaxed);
    stamp.at.store(at, Ordering::Relaxed);
    let noted = stamp.noted.load(Ordering::Relaxed);
    if noted != 0 && at.saturating_sub(noted) < SLACK_MS {
        return None;
    }
    stamp.noted.store(at, Ordering::Relaxed);
    Some(at.saturating_add(window_ms).saturating_add(SLACK_MS))
}

/// Notes a texture just made in [`Recent`] for its placement presumption.
pub(super) fn placed(texture: Arc<Texture>) -> Arc<Texture> {
    note_placed(&texture, texture.read.placed.load(Ordering::Relaxed));
    texture
}

/// Counts the texture as placed now, so the next batches gather it.
pub(super) fn place_again(texture: &Texture) {
    let at = millis();
    texture.read.placed.store(at, Ordering::Relaxed);
    note_placed(texture, at);
}

fn note_placed(texture: &Texture, at: u64) {
    if *PLACED_MS != 0 {
        pend(texture, at.saturating_add(*PLACED_MS));
    }
}

/// Milliseconds a read stamp may run ahead of the one [`Recent`] last noted.
pub(super) const SLACK_MS: u64 = 100;

/// Milliseconds between prunes of [`Recent`].
const PRUNE_MS: u64 = 250;

/// The textures, by address, whose stamps may keep them gathered, each with
/// the [`millis`] after which its stamps cannot. Where it lacks a texture,
/// [`kept`] is false for it; an address it holds after its texture went may
/// name another, which is then checked in full.
#[derive(Default)]
pub(super) struct Recent {
    until: HashMap<usize, u64, BuildHasherDefault<AddressHasher>>,
    pruned: u64,
    generation: u64,
}

impl Recent {
    pub(super) fn note(&mut self, address: usize, until: u64) {
        let held = self.until.entry(address).or_insert_with(|| {
            self.generation += 1;
            0
        });
        *held = (*held).max(until);
    }

    /// Drops what has run out at `now` millis, once each [`PRUNE_MS`].
    pub(super) fn prune(&mut self, now: u64) {
        if now.saturating_sub(self.pruned) >= PRUNE_MS {
            self.pruned = now;
            let before = self.until.len();
            self.until.retain(|_, until| *until >= now);
            if self.until.len() != before {
                self.generation += 1;
            }
        }
    }

    pub(super) fn may_have(&self, address: usize) -> bool {
        self.until.contains_key(&address)
    }
}

/// Texture and page addresses are distinct and aligned. A wide multiply,
/// folded, moves every bit of one into the low bits a table's bucket is
/// picked by: page addresses share their low 16.
#[derive(Default)]
pub(super) struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte) ^ self.0.rotate_left(8));
        }
    }

    #[allow(clippy::cast_possible_truncation, reason = "the halves of the 128-bit product are folded on purpose")]
    fn write_u64(&mut self, value: u64) {
        let wide = u128::from(value) * 0x9e37_79b9_7f4a_7c15;
        self.0 = (wide as u64) ^ ((wide >> 64) as u64);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Notes waiting for the next gather, which takes [`RECENT`]; a read never waits for a walk.
static PENDING: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
static RECENT: LazyLock<Mutex<Recent>> = LazyLock::new(Mutex::default);

fn pend(texture: &Texture, until: u64) {
    lock(&PENDING).push((std::ptr::from_ref(texture).addr(), until));
}

/// [`RECENT`] brought up to date, or none without a wall-time window: the
/// frame window alone can hold a texture for any time.
fn recent() -> Option<MutexGuard<'static, Recent>> {
    if *WINDOW_MS == 0 {
        return None;
    }
    let mut recent = lock(&RECENT);
    let pending = std::mem::take(&mut *lock(&PENDING));
    for (address, until) in pending {
        recent.note(address, until);
    }
    recent.prune(millis());
    Some(recent)
}

/// Count the descriptors visited by one submission locally. Publish after the
/// descriptor-map lock has been released so reporting never blocks a descriptor writer.
#[derive(Default)]
pub(super) struct Gather {
    unread: Cell<u64>,
    kept: Cell<u64>,
    kept_bytes: Cell<u64>,
    left: Cell<u64>,
    left_bytes: Cell<u64>,
}

impl Gather {
    /// Runs `gather` with this residency's narrowing, none when it is off.
    /// [`RECENT`] is held only for the walk.
    pub(super) fn narrowed<R>(&self, gather: impl FnOnce(Option<Narrow<'_, Texture>>) -> R) -> R {
        if !enabled() {
            return gather(None);
        }
        let recent = recent();
        let maybe = |texture: *const Texture| recent.as_ref().is_none_or(|recent| recent.may_have(texture.addr()));
        let keep = |texture: &Texture| self.keep(texture);
        let index = recent.as_ref().map(|recent| (recent.generation, &self.unread));
        gather(Some(Narrow { maybe: &maybe, keep: &keep, index }))
    }

    pub(super) fn keep(&self, texture: &Texture) -> bool {
        // A texture over remapped pages is staged by the host only once its
        // queue has retired (`page_remap::can_stage`); presuming a read would
        // stage it at batches that cannot, so it waits for a real read.
        let placed_ms = if texture.mapped_pages().is_some() { 0 } else { *PLACED_MS };
        let kept = kept(&texture.read, frame(), millis(), *WINDOW_MS, placed_ms);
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
        if self.kept.get() == 0 && self.left.get() == 0 && self.unread.get() == 0 {
            return;
        }
        STATS.unread.fetch_add(self.unread.get(), Ordering::Relaxed);
        STATS.kept.fetch_add(self.kept.get(), Ordering::Relaxed);
        STATS.kept_bytes.fetch_add(self.kept_bytes.get(), Ordering::Relaxed);
        STATS.left.fetch_add(self.left.get(), Ordering::Relaxed);
        STATS.left_bytes.fetch_add(self.left_bytes.get(), Ordering::Relaxed);
        report();
    }
}

#[derive(Default)]
struct Stats {
    unread: AtomicU64,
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
        "read residency {:.1}s: kept {} views ({:.1} MiB), left out {} ({:.1} MiB) and {} unread unvisited, textures read {}, indices past the heaps {}",
        Duration::from_millis(now + REPORT_MS - due).as_secs_f64(),
        take(&STATS.kept),
        mib(take(&STATS.kept_bytes)),
        take(&STATS.left),
        mib(take(&STATS.left_bytes)),
        take(&STATS.unread),
        take(&STATS.marked),
        take(&STATS.past),
    ));
}

#[cfg(test)]
#[path = "../../tests/device/placement/read_residency.rs"]
mod tests;
