//! Give back the memory under placed images no batch has used for a while.
//!
//! An image is given memory at its first use and kept it for as long as the
//! title kept its texture. In ProjectScarlett's world 1.1 GB of the 5.3 GB of
//! card memory under placed images, and 0.3 GB of system memory, was under
//! images no batch had used for 120 frames, about a minute (run 399), while
//! the card was full.
//!
//! Title memory holds everything in an image that nothing renders to or
//! writes through a view and that no batch wrote by a copy: its contents are
//! only ever uploaded. Once no batch has used such an image for [`WINDOW`]
//! frames and [`IDLE_MS`] of wall time, and no bindless program has read it
//! within the read windows, its tiles are mapped to NULL in a binding ordered
//! after all work queued so far and before all later work (`gpu_order`), and
//! it is left unbacked, as before its first use. The next batch that uses it
//! backs it and uploads it again: its record of what was uploaded goes with
//! the memory. A bindless read in between finds it unbacked, as it would an
//! image never used, and the batch after backs it (see the module above).
//!
//! The sweep also lets go of such images in pool heaps it drains
//! (`tile_pool`), used or not, up to [`DRAIN_BYTES`] at a time: their next use
//! backs them in a fuller heap and uploads them again, and the emptied heaps
//! go back to the driver.
//!
//! While the card is short of the reserve sampled images leave free
//! (`budget`), new images go to system memory: in ProjectScarlett's world up
//! to 4.3 GB of them (run 422), a second copy of title memory in host RAM,
//! which the GPU then reads over the bus. So the sweep also lets go, oldest
//! first, of card images no batch has used for [`PRESSURE_FRAMES`] frames and
//! [`PRESSURE_MS`], until the reserve is free again, and of every such image
//! in system memory, whose next use finds room on the card.
//!
//! Images in use every frame never qualify, and a spill while the card is
//! briefly full kept them in system memory for good: in ProjectScarlett's
//! world 108 to 370 sampled images (179 to 215 MiB) that frames used, with
//! 0.7 to 1.7 GB of the card free (runs 595 and 596). So once the card has
//! room, the sweep also lets go of system images still in use, most recently
//! used first, up to that room and [`BACK_BYTES`] a sweep. The next batch that
//! uses one backs it on the card and uploads it again, as for any image let
//! go; a bindless program's batch gathers the images it read lately first.
//!
//! The sweep runs under the submissions lock, before a batch looks at any
//! image's memory, so no batch is between backing an image and running.
use super::super::residency::Backing;
use super::super::{Images, Submissions, Texture, lock};
use super::{WINDOW, frame, kept, millis};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use windows::Win32::Graphics::Direct3D12::*;

/// Milliseconds of wall time no batch may have used an image before its
/// memory goes: the frame window alone would let it go after four seconds at
/// 30 frames a second. `TUXBOX_IDLE_IMAGE_MS` overrides it; `0` keeps every
/// image's memory.
static IDLE_MS: LazyLock<u64> = LazyLock::new(|| {
    std::env::var("TUXBOX_IDLE_IMAGE_MS").ok().and_then(|text| text.trim().parse().ok()).unwrap_or(30_000)
});

/// Milliseconds between sweeps.
const SWEEP_MS: u64 = 1_000;

/// Images one sweep lets go, at most: each is a call to the driver, made
/// with the submissions lock held.
const LIMIT: usize = 1_024;

/// Bytes of images in draining heaps one sweep lets go, at most: the batches
/// that use them next upload them again.
const DRAIN_BYTES: u64 = 128 << 20;

struct Sweeper {
    /// The [`millis`] of the last sweep.
    last: u64,
    /// The frame current at each sweep within [`IDLE_MS`], and the one before.
    history: VecDeque<(u64, u64)>,
    /// Memory that was under images let go, until their binding has run.
    retiring: Vec<(ID3D12Fence, u64, Vec<Backing>)>,
}

static SWEEPER: Mutex<Sweeper> = Mutex::new(Sweeper { last: 0, history: VecDeque::new(), retiring: Vec::new() });

/// Images let go, and the card and system bytes under them: idle ones, ones
/// in draining heaps, and ones let go while the card was short.
static IDLE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DRAINED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static PRESSED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BACK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Frames, and milliseconds of wall time, no batch may have used an image
/// before it goes while the card is short.
pub(super) const PRESSURE_FRAMES: u64 = 8;
const PRESSURE_MS: u64 = 3_000;
/// Card memory freed past the shortfall, so sweeps don't hover at its edge.
const PRESSURE_MARGIN: u64 = 256 << 20;
/// Bytes of system images one sweep sends back to the card, at most: their
/// next batches upload them again.
const BACK_BYTES: u64 = 64 << 20;

/// An image that may go while the card is short: when a batch last used it
/// (`Order::used`), and the card and system bytes under it.
#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub(super) used: u64,
    pub(super) card: u64,
    pub(super) system: u64,
}

/// The frame current at `at`: the newest noted at or before it.
pub(super) fn frame_at(history: &VecDeque<(u64, u64)>, at: u64) -> Option<u64> {
    history.iter().rev().find(|&&(noted, _)| noted <= at).map(|&(_, frame)| frame)
}

/// Which of `candidates` go while the card is `short` bytes from its
/// reserve: only ones unused since `before` and for [`PRESSURE_FRAMES`],
/// oldest first; those on the card until `short` is covered, and every one in
/// system memory. At most `limit`.
pub(super) fn under_pressure(
    candidates: &[Candidate],
    frame: u64,
    before: u64,
    short: u64,
    limit: usize,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&index| {
            let used = candidates[index].used;
            used <= before && used.saturating_add(PRESSURE_FRAMES) <= frame
        })
        .collect();
    order.sort_by_key(|&index| candidates[index].used);
    let mut covered = 0;
    let mut picked = Vec::new();
    for index in order {
        if picked.len() == limit {
            break;
        }
        let candidate = &candidates[index];
        if candidate.system > 0 {
            picked.push(index);
        } else if candidate.card > 0 && covered < short {
            covered += candidate.card;
            picked.push(index);
        }
    }
    picked
}

/// Which of `candidates` in system memory go so that their next use backs
/// them on the card, which has `room` bytes free past its reserve: most
/// recently used first, while their bytes fit in `room` less
/// [`PRESSURE_MARGIN`] and in `cap`.
pub(super) fn back_to_card(candidates: &[Candidate], room: u64, cap: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).filter(|&index| candidates[index].system > 0).collect();
    order.sort_by_key(|&index| core::cmp::Reverse(candidates[index].used));
    let mut left = room.saturating_sub(PRESSURE_MARGIN).min(cap);
    let mut picked = Vec::new();
    for index in order {
        // An image with tiles on the card too comes back whole.
        let bytes = candidates[index].system + candidates[index].card;
        if bytes > left {
            continue;
        }
        left -= bytes;
        picked.push(index);
    }
    picked
}

/// Notes that `frame` is current at `now` and returns the frame that was
/// current `idle_ms` before it, once the history reaches back that far.
pub(super) fn idle_before(history: &mut VecDeque<(u64, u64)>, now: u64, frame: u64, idle_ms: u64) -> Option<u64> {
    history.push_back((now, frame));
    let cutoff = now.checked_sub(idle_ms)?;
    // The newest sample at or before the cutoff stays, with all after it.
    while history.get(1).is_some_and(|&(at, _)| at <= cutoff) {
        history.pop_front();
    }
    history.front().filter(|&&(at, _)| at <= cutoff).map(|&(_, frame)| frame)
}

/// Whether a texture last used in frame `used - 1` (`Order::used`, zero for
/// never) is idle at `frame`: unused for [`WINDOW`] frames, and since `before`.
pub(super) fn idle(used: u64, frame: u64, before: u64) -> bool {
    used <= before && used.saturating_add(WINDOW) <= frame
}

/// Whether the memory under `texture` may go now, to be filled again from
/// title memory at its next use.
fn refillable(texture: &Texture, unpublished: &[Range<u64>]) -> bool {
    let range = texture.range();
    texture.residency.may_let_go()
        && !texture.deferred.load(Ordering::Acquire)
        // A refresh of an image under another's unpublished write waits for
        // the publication, and the image would be used unfilled till then.
        && !unpublished.iter().any(|write| write.start < range.end && range.start < write.end)
}

/// Whether no batch or bindless read has used `texture` lately.
fn unused(texture: &Texture, frame: u64, before: u64, now: u64) -> bool {
    !kept(&texture.read, frame, now, *super::WINDOW_MS, *super::PLACED_MS)
        && idle(lock(&texture.order).used, frame, before)
}

/// Let go of the memory under idle images, at most once a [`SWEEP_MS`].
/// Called with the submissions lock held, as `submissions`.
pub(in crate::device::placement) fn sweep(device: &ID3D12Device, images: &Images, submissions: Option<&Submissions>) {
    let idle_ms = *IDLE_MS;
    if idle_ms == 0 || !super::enabled() {
        return;
    }
    let now = millis();
    let (before, recent) = {
        let mut sweeper = lock(&SWEEPER);
        if sweeper.last != 0 && now.saturating_sub(sweeper.last) < SWEEP_MS {
            return;
        }
        sweeper.last = now;
        let before = idle_before(&mut sweeper.history, now, frame(), idle_ms);
        (before, frame_at(&sweeper.history, now.saturating_sub(PRESSURE_MS)))
    };
    let Some(before) = before else { return };
    let writes = submissions.map_or(&[][..], |submissions| &submissions.writes[..]);
    // As a CPU flush does: an image at any address may share a remapped write's pages.
    if writes.iter().any(|write| write.remapped) {
        return;
    }
    let unpublished: Vec<_> = writes.iter().map(|write| write.range.clone()).collect();
    let frame = frame();
    // Releasing an image takes the map's lock, so none may be dropped under it.
    let live: Vec<_> = lock(&images.map).values().flatten().filter_map(|alias| alias.texture.upgrade()).collect();
    let refillable: Vec<_> = live.iter().filter(|texture| refillable(texture, &unpublished)).collect();
    let idle: Vec<_> = refillable
        .iter()
        .filter(|texture| unused(texture, frame, before, now))
        .take(LIMIT)
        .map(|t| (*t).clone())
        .collect();
    count(&IDLE, &let_go(device, &idle));
    super::super::tile_pool::drain();
    let mut room = DRAIN_BYTES;
    let draining: Vec<_> = refillable
        .iter()
        .filter(|texture| texture.residency.draining())
        .take_while(|texture| {
            room = room.saturating_sub(u64::from(texture.residency.backed_tiles()) * super::super::residency::TILE);
            room != 0
        })
        .take(LIMIT)
        .map(|t| (*t).clone())
        .collect();
    count(&DRAINED, &let_go(device, &draining));
    let Some(recent) = recent else { return };
    let meter = super::super::budget::Meter::new(device);
    let short = meter.shortfall().map_or(0, |short| if short == 0 { 0 } else { short + PRESSURE_MARGIN });
    let mut pressed = Vec::new();
    let mut candidates = Vec::new();
    let mut spilled = Vec::new();
    let mut spilled_textures = Vec::new();
    for texture in &refillable {
        let (card, system) = match texture.residency.place() {
            super::super::residency::Place::Card(bytes) => (bytes, 0),
            super::super::residency::Place::System(bytes) => (0, bytes),
            super::super::residency::Place::Committed | super::super::residency::Place::Unbacked(_) => continue,
        };
        let candidate = Candidate { used: lock(&texture.order).used, card, system };
        if system > 0 {
            spilled.push(candidate);
            spilled_textures.push((*texture).clone());
        }
        if kept(&texture.read, frame, now, *super::WINDOW_MS, *super::PLACED_MS) {
            continue;
        }
        candidates.push(candidate);
        pressed.push((*texture).clone());
    }
    let picked: Vec<_> = under_pressure(&candidates, frame, recent, short, LIMIT)
        .into_iter()
        .map(|index| pressed[index].clone())
        .collect();
    count(&PRESSED, &let_go(device, &picked));
    // Room is measured before the images just let go are backed again, so a
    // sweep never sends back more than the card held free.
    let room = if short == 0 { meter.room().0.unwrap_or(0) } else { 0 };
    let back: Vec<_> = back_to_card(&spilled, room, BACK_BYTES)
        .into_iter()
        .take(LIMIT)
        .map(|index| spilled_textures[index].clone())
        .collect();
    count(&BACK, &let_go(device, &back));
}

fn count(counters: &[AtomicU64; 3], gone: &Gone) {
    for (counter, value) in counters.iter().zip([gone.images as u64, gone.card, gone.system]) {
        counter.fetch_add(value, Ordering::Relaxed);
    }
}

/// What one call let go: images, and bytes of card and of system memory.
#[derive(Debug, Default, PartialEq)]
pub(in crate::device::placement) struct Gone {
    pub(in crate::device::placement) images: usize,
    pub(in crate::device::placement) card: u64,
    pub(in crate::device::placement) system: u64,
}

/// Take the memory from under each of `textures` that `Residency::may_let_go`
/// allows and map its tiles to NULL, in one binding. Its next use backs it
/// and uploads every mip again.
pub(in crate::device::placement) fn let_go(device: &ID3D12Device, textures: &[Arc<Texture>]) -> Gone {
    let mut taken = Vec::new();
    for texture in textures {
        let Some((tiles, backing)) = texture.residency.let_go() else { continue };
        forget(texture);
        taken.push((texture.native.clone(), tiles, backing));
    }
    let mut gone = Gone { images: taken.len(), ..Gone::default() };
    if taken.is_empty() {
        return gone;
    }
    for (.., backing) in &taken {
        let (bytes, system) = backing.bytes();
        *if system { &mut gone.system } else { &mut gone.card } += bytes;
    }
    let bound = crate::device::gpu_order::bind(device, |queue| {
        for (native, tiles, _) in &taken {
            let flag = D3D12_TILE_RANGE_FLAG_NULL;
            // SAFETY: the queue and image are live, and every pointer is to a local; one region in tile order
            // covers the image's tiles, the packed mips included.
            unsafe {
                queue.UpdateTileMappings(
                    native,
                    1,
                    Some(&D3D12_TILED_RESOURCE_COORDINATE::default()),
                    Some(&D3D12_TILE_REGION_SIZE { NumTiles: *tiles, ..Default::default() }),
                    None,
                    1,
                    Some(&flag),
                    None,
                    Some(tiles),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        }
        Ok(())
    });
    let memory = taken.into_iter().map(|(.., backing)| backing).collect();
    match bound {
        Ok((fence, value)) => {
            let mut sweeper = lock(&SWEEPER);
            // SAFETY: each fence is live; the call only reads its value.
            sweeper.retiring.retain(|(fence, value, _)| unsafe { fence.GetCompletedValue() } < *value);
            sweeper.retiring.push((fence, value, memory));
        }
        // The images are unbacked all the same, and each is mapped again
        // before work uses it.
        Err(error) => crate::diagnostics::log(&format!("idle placed images: unmapping failed {:?}", error.code())),
    }
    gone
}

/// The texture's record of what its image holds goes with the memory, so its
/// next refresh uploads every mip and its next gather copies every page.
fn forget(texture: &Texture) {
    lock(&texture.contents).previous.fill(None);
    *lock(&texture.gathered) = None;
    texture.stable.store(0, Ordering::Release);
    texture.noted.store(true, Ordering::Release);
}

/// The images let go so far and the memory that was under them.
pub(in crate::device::placement) fn text() -> String {
    let text = |counters: &[AtomicU64; 3]| {
        let [images, card, system] = counters.each_ref().map(|counter| counter.load(Ordering::Relaxed));
        format!("{images} ({} MiB card, {} MiB system)", card >> 20, system >> 20)
    };
    format!(
        "{} idle, {} in draining heaps, {} with the card short and {} back to the card let go",
        text(&IDLE),
        text(&DRAINED),
        text(&PRESSED),
        text(&BACK)
    )
}

#[cfg(test)]
#[path = "../../../tests/device/placement/idle.rs"]
mod tests;
