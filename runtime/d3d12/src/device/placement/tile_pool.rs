//! Texture memory in 64 KiB tiles from a few large heaps.
//!
//! vkd3d-proton sub-allocates a heap below 2 MiB from a 16 MiB chunk of its
//! own, and gives a chunk back to the driver only once every heap in it is
//! gone. With a heap of its own for each small texture, textures that come and
//! go leave most chunks holding one live heap: memory the heaps freed stays
//! allocated on the card, and later textures go to system memory instead.
//!
//! A reserved image maps each of its tiles on its own, so the tiles of a small
//! image can come from any free tiles of a larger heap. Pool heaps are 32 MiB,
//! which vkd3d allocates on their own and frees at once. A mapping's tiles go
//! back to the pool when the last holder of them drops, after any queued work
//! that names the image has let go (`Held`).
//!
//! A heap goes back only once all its tiles are free, and the images left
//! spread over most heaps: after idle images let go of theirs, ProjectScarlett
//! held 753 MiB of card tiles in 93 heaps, 2.2 GB of them free (run 400). So
//! each sweep marks the emptiest heaps past what the used tiles need, and one
//! spare, as draining (`drain`): new mappings take no tiles from them while
//! another heap has room, and the sweep lets go of the images in them that it
//! can fill again from title memory (`read_residency::idle`). A draining heap
//! goes back as soon as its last tiles do.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Heap};
use windows::core::Result;

/// Tiles in one pool heap: 32 MiB, above vkd3d's 2 MiB sub-allocation limit.
pub(super) const HEAP_TILES: u32 = 512;

/// Mappings of fewer tiles than this take pool tiles. A larger one, 2 MiB or
/// more, gets a heap of its own, which vkd3d does not sub-allocate.
pub(super) const POOLED_BELOW: u32 = 32;

/// `TUXBOX_TILE_POOL=0` gives every mapping a heap of its own, as before.
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| super::residency::parse(std::env::var("TUXBOX_TILE_POOL").ok().as_deref()))
}

/// The free tiles of one heap as sorted, merged runs of `(start, count)`.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FreeTiles {
    runs: Vec<(u32, u32)>,
    free: u32,
    total: u32,
}

impl FreeTiles {
    pub(super) fn new(total: u32) -> Self {
        Self { runs: if total == 0 { Vec::new() } else { vec![(0, total)] }, free: total, total }
    }

    pub(super) fn free(&self) -> u32 {
        self.free
    }

    pub(super) fn all_free(&self) -> bool {
        self.free == self.total
    }

    /// Take `count` tiles: one run where one is large enough (the smallest
    /// such, to keep large runs whole), otherwise the lowest runs in turn.
    /// `None` when fewer are free.
    pub(super) fn take(&mut self, count: u32) -> Option<Vec<(u32, u32)>> {
        if count == 0 || count > self.free {
            return None;
        }
        let fit = self.runs.iter().enumerate().filter(|(_, run)| run.1 >= count).min_by_key(|(_, run)| run.1);
        let taken = if let Some((index, &(start, length))) = fit {
            if length == count {
                self.runs.remove(index);
            } else {
                self.runs[index] = (start + count, length - count);
            }
            vec![(start, count)]
        } else {
            let mut taken = Vec::new();
            let mut left = count;
            while left > 0 {
                let (start, length) = self.runs[0];
                let part = length.min(left);
                taken.push((start, part));
                if part == length {
                    self.runs.remove(0);
                } else {
                    self.runs[0] = (start + part, length - part);
                }
                left -= part;
            }
            taken
        };
        self.free -= count;
        Some(taken)
    }

    /// Return runs `take` handed out, merging them with their neighbours.
    pub(super) fn give(&mut self, runs: &[(u32, u32)]) {
        for &(start, count) in runs {
            if count == 0 {
                continue;
            }
            let at = self.runs.partition_point(|run| run.0 < start);
            self.runs.insert(at, (start, count));
            self.free += count;
            // Merge with the run after, then with the run before.
            if at + 1 < self.runs.len() && self.runs[at].0 + self.runs[at].1 == self.runs[at + 1].0 {
                self.runs[at].1 += self.runs[at + 1].1;
                self.runs.remove(at + 1);
            }
            if at > 0 && self.runs[at - 1].0 + self.runs[at - 1].1 == self.runs[at].0 {
                self.runs[at - 1].1 += self.runs[at].1;
                self.runs.remove(at);
            }
        }
    }
}

struct Slot {
    id: u64,
    heap: ID3D12Heap,
    free: FreeTiles,
    /// Shared with the `Tiles` taken from it.
    draining: Arc<AtomicBool>,
}

/// The pool heaps of one kind of memory.
pub(super) struct Pool {
    slots: Vec<Slot>,
    next: u64,
}

impl Pool {
    const fn new() -> Self {
        Self { slots: Vec::new(), next: 0 }
    }
}

/// Heaps in a pool, their tiles, and the tiles no mapping holds.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Usage {
    heaps: u64,
    tiles: u64,
    free: u64,
}

impl Usage {
    fn of<'a>(heaps: impl IntoIterator<Item = &'a FreeTiles>) -> Self {
        heaps.into_iter().fold(Self::default(), |usage, heap| Self {
            heaps: usage.heaps + 1,
            tiles: usage.tiles + u64::from(heap.total),
            free: usage.free + u64::from(heap.free),
        })
    }

    fn text(&self) -> String {
        let mib = |tiles: u64| (tiles * super::residency::TILE) >> 20;
        format!("{} heaps {} MiB, {} MiB free", self.heaps, mib(self.tiles), mib(self.free))
    }
}

/// Which heaps to drain, given the tiles each has in use: all but the fullest
/// that hold every used tile, and one spare for the next mappings.
pub(super) fn draining(used: &[u32]) -> Vec<bool> {
    let total: u32 = used.iter().sum();
    let keep = total.div_ceil(HEAP_TILES) as usize + 1;
    let mut order: Vec<usize> = (0..used.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(used[index]));
    let mut draining = vec![false; used.len()];
    for &index in order.iter().skip(keep) {
        draining[index] = true;
    }
    draining
}

/// Mark the heaps each pool should drain, and clear the others.
pub(super) fn drain() {
    for pool in [&CARD, &SYSTEM] {
        let pool = super::lock(pool);
        let used: Vec<u32> = pool.slots.iter().map(|slot| slot.free.total - slot.free.free()).collect();
        for (slot, draining) in pool.slots.iter().zip(draining(&used)) {
            slot.draining.store(draining, Ordering::Relaxed);
        }
    }
}

/// The ledger's pool line: card, then system memory.
pub(super) fn text() -> String {
    let usage = |pool: &Mutex<Pool>| {
        let pool = super::lock(pool);
        let draining = pool.slots.iter().filter(|slot| slot.draining.load(Ordering::Relaxed)).count();
        format!("{}, {draining} draining", Usage::of(pool.slots.iter().map(|slot| &slot.free)).text())
    };
    format!("tile pools: card {}; system {}", usage(&CARD), usage(&SYSTEM))
}

static CARD: Mutex<Pool> = Mutex::new(Pool::new());
static SYSTEM: Mutex<Pool> = Mutex::new(Pool::new());

/// Tiles one mapping took from a pool heap. They go back when this drops.
pub(super) struct Tiles {
    pool: &'static Mutex<Pool>,
    id: u64,
    heap: ID3D12Heap,
    runs: Vec<(u32, u32)>,
    draining: Arc<AtomicBool>,
}

impl Tiles {
    /// Whether the heap they are in is draining.
    pub(super) fn draining(&self) -> bool {
        self.draining.load(Ordering::Relaxed)
    }

    pub(super) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    pub(super) fn runs(&self) -> &[(u32, u32)] {
        &self.runs
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        let mut pool = super::lock(self.pool);
        let Some(index) = pool.slots.iter().position(|slot| slot.id == self.id) else { return };
        pool.slots[index].free.give(&self.runs);
        // Keep one empty heap for the next textures; give the others back,
        // and a draining one at once.
        let slot = &pool.slots[index];
        if slot.free.all_free()
            && (slot.draining.load(Ordering::Relaxed)
                || pool.slots.iter().filter(|slot| slot.free.all_free()).count() > 1)
        {
            pool.slots.remove(index);
        }
    }
}

/// `count` tiles from the card or system pool, adding a heap made by `make`
/// when no heap has that many free.
pub(super) fn take(
    device: &ID3D12Device,
    count: u32,
    system: bool,
    make: impl FnOnce(&ID3D12Device, u64, bool) -> Result<ID3D12Heap>,
) -> Result<Arc<Tiles>> {
    let source = if system { &SYSTEM } else { &CARD };
    let mut pool = super::lock(source);
    let index = match fullest(&pool, count) {
        Some(index) => index,
        None => {
            let heap = make(device, u64::from(HEAP_TILES) * super::residency::TILE, system)?;
            let id = pool.next;
            pool.next += 1;
            let draining = Arc::default();
            pool.slots.push(Slot { id, heap, free: FreeTiles::new(HEAP_TILES), draining });
            pool.slots.len() - 1
        }
    };
    let runs = pool.slots[index].free.take(count).ok_or(windows::Win32::Foundation::E_OUTOFMEMORY)?;
    Ok(Arc::new(Tiles::of(source, &pool.slots[index], runs)))
}

impl Tiles {
    fn of(pool: &'static Mutex<Pool>, slot: &Slot, runs: Vec<(u32, u32)>) -> Self {
        Self { pool, id: slot.id, heap: slot.heap.clone(), runs, draining: slot.draining.clone() }
    }
}

/// Tiles of `heap` no pool slot holds, draining or not, for tests that must
/// not race a sweep's `drain`.
#[cfg(test)]
pub(super) fn detached(heap: ID3D12Heap, runs: Vec<(u32, u32)>, draining: bool) -> Arc<Tiles> {
    Arc::new(Tiles { pool: &CARD, id: u64::MAX, heap, runs, draining: Arc::new(AtomicBool::new(draining)) })
}

/// `count` free tiles of a card heap the pool already holds, or `None`. They
/// are card memory taken before, so using them leaves the card no fuller.
pub(super) fn take_held(count: u32) -> Option<Arc<Tiles>> {
    let mut pool = super::lock(&CARD);
    let index = fullest(&pool, count)?;
    let runs = pool.slots[index].free.take(count)?;
    Some(Arc::new(Tiles::of(&CARD, &pool.slots[index], runs)))
}

/// The fullest heap with `count` free tiles, so emptier heaps can drain and
/// go back: one not draining, or else the fullest draining one, which stops
/// draining rather than a new heap being made beside it.
fn fullest(pool: &Pool, count: u32) -> Option<usize> {
    let heaps = pool.slots.iter().map(|slot| (slot.draining.load(Ordering::Relaxed), slot.free.free()));
    let index = pick(heaps, count)?;
    pool.slots[index].draining.store(false, Ordering::Relaxed);
    Some(index)
}

/// Of heaps given as whether each drains and its free tiles, the one `fullest`
/// takes `count` tiles from.
pub(super) fn pick(heaps: impl Iterator<Item = (bool, u32)>, count: u32) -> Option<usize> {
    heaps.enumerate().filter(|(_, (_, free))| *free >= count).min_by_key(|(_, heap)| *heap).map(|(index, _)| index)
}

#[cfg(test)]
#[path = "../../tests/device/placement/tile_pool.rs"]
mod tests;
