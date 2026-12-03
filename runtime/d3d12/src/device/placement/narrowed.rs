//! With `TUXBOX_CHECK_NARROWED=1`, test the textures a batch is taken not to
//! write.
//!
//! A program's image stores are traced to the table slots they go through, and
//! the other writable textures it can reach are only read. Were that wrong for
//! one, the GPU's texels would never reach title memory, with no error to show
//! it. This copies back the textures with a writable view in what a batch only
//! reads, as if they were written, and has the publication worker compare each
//! with what it last held. Nothing is stored. A difference is logged: some
//! batch wrote the texture and was not counted.
//!
//! It costs the copies the tracing saves, and a digest of each. It finds only
//! what the run does, and nothing of a texture that another batch's unfinished
//! publication covers, or whose memory changed meanwhile: those are counted as
//! skipped.
use super::writeback::Readback;
use super::{Digest, PendingWrite, Texture, lock};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use windows::core::Result;

const WINDOW: Duration = Duration::from_secs(5);
const LINES: u64 = 64;

pub(super) fn enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("TUXBOX_CHECK_NARROWED").as_deref() == Ok("1"));
    *ENABLED
}

/// What each mip of each checked texture held when the batch was submitted.
pub(super) type Held = Vec<Vec<Option<Digest>>>;

/// The textures of `doubted` to check with this batch, which writes `writes`,
/// and what their mips hold.
pub(super) fn choose(
    doubted: Vec<Arc<Texture>>,
    writes: &[Arc<Texture>],
    pending: &[PendingWrite],
) -> (Vec<Arc<Texture>>, Held) {
    let mut seen: HashSet<*const Texture> = writes.iter().map(Arc::as_ptr).collect();
    let mut chosen = Vec::new();
    for texture in doubted {
        if !seen.insert(Arc::as_ptr(&texture)) {
            continue;
        }
        let range = texture.range();
        // Its own or an alias's write may still be on its way to memory.
        let pending = pending.iter().map(|write| &write.range).any(|write| super::overlaps(write, &range))
            || writes.iter().any(|write| super::overlaps(&write.range(), &range));
        if pending {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
        } else {
            chosen.push(texture);
        }
    }
    let held = chosen
        .iter()
        .map(|texture| {
            // A mip with no memory is not read back as anything.
            let first = texture.residency.first() as usize;
            let previous = &lock(&texture.contents).previous;
            previous.iter().enumerate().map(|(level, digest)| digest.filter(|_| level >= first)).collect()
        })
        .collect();
    if !chosen.is_empty() {
        BATCHES.fetch_add(1, Ordering::Relaxed);
        CHOSEN.fetch_add(chosen.len() as u64, Ordering::Relaxed);
    }
    window();
    (chosen, held)
}

static BATCHES: AtomicU64 = AtomicU64::new(0);
static CHOSEN: AtomicU64 = AtomicU64::new(0);
static MIPS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// What a mip's image says about a batch that should have left it alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Verdict {
    Same,
    Changed,
    Unknown,
}

/// Compares a mip's image, laid out as title memory in `tiled`, with what it
/// `held`. `valid` says which bytes the image covers, when that is not all of
/// them; the memory is then read for the rest, and must still be what was held.
pub(super) fn judge(
    tiled: &[u8],
    valid: Option<&dyn Fn(usize) -> bool>,
    held: Option<Digest>,
    memory: impl FnOnce() -> Option<Vec<u8>>,
) -> Verdict {
    let Some(held) = held else { return Verdict::Unknown };
    let Some(valid) = valid else {
        return if Digest::of(tiled) == held { Verdict::Same } else { Verdict::Changed };
    };
    match memory() {
        Some(memory) if memory.len() == tiled.len() && Digest::of(&memory) == held => {
            let same = tiled.iter().zip(&memory).enumerate().all(|(at, (image, memory))| !valid(at) || image == memory);
            if same { Verdict::Same } else { Verdict::Changed }
        }
        _ => Verdict::Unknown,
    }
}

/// Compares the textures of a finished copy. A failure is only logged.
pub(super) fn complete(readback: &Readback, held: &Held) {
    let result: Result<()> = readback.images(|index, texture, level, tiled, valid| {
        let mip = &texture.mips[level];
        let verdict = judge(tiled, valid, held[index][level], || {
            readback.snapshot(index, texture.address + mip.source.start, tiled.len())
        });
        match verdict {
            Verdict::Same => _ = MIPS.fetch_add(1, Ordering::Relaxed),
            Verdict::Unknown => _ = SKIPPED.fetch_add(1, Ordering::Relaxed),
            Verdict::Changed => report(texture, level),
        }
    });
    if let Err(error) = result {
        crate::diagnostics::log(&format!("narrowed write check failed: {:?}", error.code()));
    }
    window();
}

fn report(texture: &Arc<Texture>, level: usize) {
    MIPS.fetch_add(1, Ordering::Relaxed);
    let count = CHANGED.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= LINES || count.is_power_of_two() {
        let desc = &texture.desc;
        crate::diagnostics::log(&format!(
            "narrowed write check: texture {:#x} {}x{}x{} format={} layout={:#x} mip {level} was changed and no batch is counted as writing it (#{count})",
            texture.address, desc.Width, desc.Height, desc.DepthOrArraySize, desc.Format.0, desc.Layout.0,
        ));
    }
}

fn window() {
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let mut next = lock(&NEXT);
    // The first at once, for a run that ends soon after.
    if next.is_some_and(|next| now < next) {
        return;
    }
    *next = Some(now + WINDOW);
    drop(next);
    crate::diagnostics::log(&format!(
        "narrowed write check: batches copied={} textures chosen={} mips compared={} changed={} skipped={}, in all",
        BATCHES.load(Ordering::Relaxed),
        CHOSEN.load(Ordering::Relaxed),
        MIPS.load(Ordering::Relaxed),
        CHANGED.load(Ordering::Relaxed),
        SKIPPED.load(Ordering::Relaxed),
    ));
}

#[cfg(test)]
#[path = "../../tests/device/placement/narrowed.rs"]
mod tests;
