//! Aliased placed images share one GPU tile for each physical page.
//!
//! The title maps the same physical pages under several images: in
//! ProjectScarlett's transient pools, full-screen render targets and small
//! textures take turns on the same pages (run 495). On the console they are
//! one memory. Each placed image here had tiles of its own, so a switch
//! between aliases cost a scatter of the last writer into the pages, a gather
//! of the next image out of them, and a lease between the queues that used
//! them: render targets were gathered again 6–10 times a frame (run 492).
//!
//! An image is a reserved resource with 64 KiB tiles, as the pages are. Tile
//! *t* of an image maps the shared tile of the page under console byte
//! offset *t* × 64 KiB of the texture (`slots`). Two images of one
//! description over the same pages then hold the same bytes, as on the
//! console. An alias of another layout reads bytes whose order the host
//! chooses, where the console would show its own order: contents a title must
//! clear or discard before use on either. Tiles past the texture's pages, or
//! over a page the title left unmapped, are the image's own.
//!
//! A shared tile lives while an image maps it (`Store` keeps it weakly).
//! `TUXBOX_SHARED_TILES=1` turns this on (docs/PERFORMANCE_PLAN.md, Step 3f).
use super::residency::Piece;
use super::tile_pool::Tiles;
use super::{Texture, gpu_writes, lock, tracking};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

/// `TUXBOX_SHARED_TILES=1` maps eligible images through shared tiles.
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TUXBOX_SHARED_TILES").is_ok_and(|value| value.trim() == "1"))
}

/// The physical page under each 64 KiB of `texture`, when it can share
/// tiles: shared tiles are on, its bytes follow the title's GPU pages, and it
/// starts on a page, so that tile *t* covers page *t*. Writers must defer
/// their scatter (`TUXBOX_DEFER_SCATTER=1`).
pub(super) fn pages_of<'a>(texture: &Texture, pages: &'a mut Vec<Option<u64>>) -> Option<&'a [Option<u64>]> {
    // Writers leave their pages behind (`ahead`); without that every write
    // would scatter, and every read gather, through the shared tiles.
    if !enabled() || !super::ahead::enabled() {
        return None;
    }
    let offset = texture.queue_offset() + texture.range().start % 65536;
    if !offset.is_multiple_of(65536) {
        return None;
    }
    // Reuse the allocation only. A remap can change every page.
    pages.clear();
    super::queue_copies::gpu_hosts_into(texture, pages)?;
    Some(pages)
}

/// What one tile of an image maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Slot {
    /// The shared tile of the physical page at this host address.
    Page(u64),
    /// A tile of the image's own.
    Private,
}

/// The slot of each of an image's `tiles`: tile *t* takes `pages[t]`, the
/// page under console byte offset *t* × 64 KiB of a texture that starts on a
/// page. The rest are the image's own.
pub(super) fn slots(tiles: u32, pages: &[Option<u64>]) -> Vec<Slot> {
    (0..tiles as usize).map(|tile| pages.get(tile).copied().flatten().map_or(Slot::Private, Slot::Page)).collect()
}

/// The coordinate of tile `tile` in the order a region from the first tile
/// takes them: each unpacked mip's tiles row by row, then the packed tail.
/// `standard` holds each unpacked mip's size in tiles and `tail` the packed
/// tiles, for an image of one array slice. `None` past the last tile.
pub(super) fn coordinate(
    standard: &[(u32, u16, u16)],
    tail: u32,
    tile: u32,
) -> Option<D3D12_TILED_RESOURCE_COORDINATE> {
    let mut left = tile;
    for (mip, &(width, height, depth)) in standard.iter().enumerate() {
        let plane = width * u32::from(height);
        let count = plane * u32::from(depth);
        if left < count {
            return Some(D3D12_TILED_RESOURCE_COORDINATE {
                X: left % width,
                Y: left % plane / width,
                Z: left / plane,
                Subresource: u32::try_from(mip).expect("at most 16 mips"),
            });
        }
        left -= count;
    }
    (left < tail).then(|| D3D12_TILED_RESOURCE_COORDINATE {
        X: left,
        Subresource: u32::try_from(standard.len()).expect("at most 16 mips"),
        ..Default::default()
    })
}

/// One page's tile on the card.
pub(super) struct Shared {
    tiles: Arc<Tiles>,
    /// The tile holds its page's newest bytes, in the layout of the image
    /// that put them there: that image wrote it, a gather filled it, or its
    /// scatter left the page as the tile is, and nothing wrote the page since.
    current: AtomicBool,
    /// `gpu_writes::begin` when it became current: a buffer store the provider
    /// recorded over the page since makes the page newer.
    since: AtomicU64,
    /// CPU writes and remaps of the page, armed when the tile becomes current.
    watch: Option<tracking::Watch>,
}

impl Shared {
    /// Whether the pool heap the tile is in is draining (`tile_pool::drain`).
    pub(super) fn draining(&self) -> bool {
        self.tiles.draining()
    }

    pub(super) fn heap(&self) -> &ID3D12Heap {
        self.tiles.heap()
    }

    fn offset(&self) -> u32 {
        self.tiles.runs()[0].0
    }

    /// The tile now holds the page's newest bytes, from GPU work or a copy
    /// recorded at `seen` (`gpu_writes::begin`). Its watch is armed past the
    /// provider's own note of that copy.
    pub(super) fn make_current(&self, seen: u64) {
        if let Some(watch) = &self.watch {
            watch.arm_for_gather();
        }
        self.since.store(seen, Ordering::Release);
        self.current.store(true, Ordering::Release);
    }

    /// Something other than the images over the tile made the page newer.
    pub(super) fn make_stale(&self) {
        self.current.store(false, Ordering::Release);
    }

    /// Whether the tile still holds the page's newest bytes, as far as the
    /// CPU goes; buffer stores are asked of `gpu_writes` by the caller.
    fn holds_newest(&self) -> bool {
        self.current.load(Ordering::Acquire)
            && self
                .watch
                .as_ref()
                .is_some_and(|watch| matches!(watch.state(), tracking::State::Clean | tracking::State::Held))
    }
}

/// The shared tiles of one device, by page.
#[derive(Default)]
pub(super) struct Store(Mutex<HashMap<u64, Weak<Shared>>>);

impl Store {
    /// The tile of `page`, made from `make`'s one tile when no image maps it.
    pub(super) fn tile(&self, page: u64, make: impl FnOnce() -> Result<Arc<Tiles>>) -> Result<Arc<Shared>> {
        let mut tiles = lock(&self.0);
        if let Some(shared) = tiles.get(&page).and_then(Weak::upgrade) {
            return Ok(shared);
        }
        let shared = Arc::new(Shared {
            tiles: make()?,
            current: AtomicBool::new(false),
            since: AtomicU64::new(0),
            watch: tracking::Watch::new(page, 65536),
        });
        tiles.insert(page, Arc::downgrade(&shared));
        if tiles.len().is_power_of_two() {
            tiles.retain(|_, tile| tile.strong_count() > 0);
        }
        Ok(shared)
    }

    /// Pages with a live tile.
    #[cfg(test)]
    pub(super) fn live(&self) -> usize {
        lock(&self.0).values().filter(|tile| tile.strong_count() > 0).count()
    }
}

/// Every device's store, by device.
static STORES: Mutex<Vec<(usize, &'static Store)>> = Mutex::new(Vec::new());

/// The store of `device`'s shared tiles. A device's tiles live in its own
/// heaps, so each device has a store; one is made, and kept, per device.
pub(super) fn store(device: &ID3D12Device) -> &'static Store {
    let key = device.as_raw() as usize;
    let mut stores = lock(&STORES);
    if let Some((_, store)) = stores.iter().find(|(known, _)| *known == key) {
        return store;
    }
    let store: &'static Store = Box::leak(Box::default());
    stores.push((key, store));
    store
}

fn shared(pieces: &[Piece]) -> impl Iterator<Item = &Shared> {
    pieces.iter().filter_map(|piece| match piece {
        Piece::Shared(tile) => Some(tile.as_ref()),
        Piece::Own(_) | Piece::Pooled(_) => None,
    })
}

/// Whether `texture` is its pages' current copy through its shared tiles:
/// every page under it has one, each holds the page's newest bytes, and no
/// buffer store the provider recorded reached the texture since. Bytes an
/// alias left there count: on the console the aliases are one memory. Its
/// tiles of its own past the pages must have been filled once.
pub(super) fn current(texture: &Texture) -> bool {
    // Every read of every batch asks, so the tiles are looked at in place.
    let look = |pieces: &[Piece]| {
        let count = shared(pieces).count();
        if count == 0
            || count < usize::try_from(texture.size.div_ceil(65536)).expect("64-bit usize")
            || !shared(pieces).all(Shared::holds_newest)
        {
            return None;
        }
        let private = count != pieces.len();
        Some((private, shared(pieces).map(|tile| tile.since.load(Ordering::Acquire)).min().unwrap_or(0)))
    };
    let Some(Some((private, mut seen))) = texture.residency.with_pieces(look) else { return false };
    if private && lock(&texture.gathered).is_none() && !texture.residency.was_written() {
        return false;
    }
    let now = gpu_writes::begin();
    !gpu_writes::written_any_since_moving(core::slice::from_ref(&texture.range()), &mut seen, now)
}

/// After GPU work or a copy recorded at `seen` filled the image's shared
/// tiles: they hold their pages' newest bytes.
pub(super) fn filled(pieces: &[Piece], seen: u64) {
    for tile in shared(pieces) {
        tile.make_current(seen);
    }
}

/// After a gather recorded at `seen` filled `texture`'s shared tiles. A tile
/// that held its page's newest bytes in an alias's layout now holds them in
/// this texture's, which the alias reads as other bytes: counted, since a
/// read that finds every tile current gathers nothing (`current`).
pub(super) fn gathered(texture: &Texture, seen: u64) {
    let Some(pieces) = texture.residency.shared_backing() else { return };
    if shared(&pieces).any(Shared::holds_newest) {
        static OVERWRITTEN: AtomicU64 = AtomicU64::new(0);
        let count = OVERWRITTEN.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 8 || count.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "shared tiles: gather #{count} over tiles an alias holds current ({}x{} format {} at {:#x})",
                texture.desc.Width, texture.desc.Height, texture.desc.Format.0, texture.address
            ));
        }
    }
    filled(&pieces, seen);
}

/// A texture without shared tiles wrote `pages`: the shared tiles of those
/// pages no longer hold their newest bytes.
pub(super) fn written_elsewhere(pages: &[Option<u64>]) {
    let stores = lock(&STORES);
    for (_, store) in stores.iter() {
        let tiles = lock(&store.0);
        for page in pages.iter().flatten() {
            if let Some(tile) = tiles.get(page).and_then(Weak::upgrade) {
                tile.make_stale();
            }
        }
    }
}

/// A run of an image's tiles over consecutive tiles of one heap.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Run {
    /// Which heap, as an index into the caller's list.
    pub(super) heap: usize,
    pub(super) first: u32,
    pub(super) offset: u32,
    pub(super) count: u32,
}

/// Merge `placements`, the heap index and heap tile of each image tile in
/// order, into runs where both advance together.
pub(super) fn runs(placements: &[(usize, u32)]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (tile, &(heap, offset)) in (0u32..).zip(placements) {
        match runs.last_mut() {
            Some(run) if run.heap == heap && run.first + run.count == tile && run.offset + run.count == offset => {
                run.count += 1;
            }
            _ => runs.push(Run { heap, first: tile, offset, count: 1 }),
        }
    }
    runs
}

/// What an image mapped through `map` holds until the GPU is done with it.
pub(super) struct Mapped {
    pub(super) shared: Vec<Arc<Shared>>,
    pub(super) private: Option<Arc<Tiles>>,
}

/// Map every tile of `native`, an image of one array slice with tiling
/// `standard` and `tail` (see `coordinate`), by `slots`: a page's slot to its
/// shared tile from `store`, made by `make` when new, and the private slots to
/// `private`'s tiles in order. The binding goes on the device's binding queue,
/// which work queued later waits for.
pub(super) fn map(
    device: &ID3D12Device,
    native: &ID3D12Resource,
    (standard, tail): (&[(u32, u16, u16)], u32),
    slots: &[Slot],
    store: &Store,
    make: impl Fn() -> Result<Arc<Tiles>>,
    private: Option<Arc<Tiles>>,
) -> Result<Mapped> {
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut heap_index = |heap: &ID3D12Heap| match heaps.iter().position(|known| known.as_raw() == heap.as_raw()) {
        Some(index) => index,
        None => {
            heaps.push(heap.clone());
            heaps.len() - 1
        }
    };
    let mut own = private.iter().flat_map(|tiles| tiles.runs().iter().flat_map(|&(start, count)| start..start + count));
    let mut shared = Vec::new();
    let mut placements = Vec::with_capacity(slots.len());
    for slot in slots {
        let placement = match *slot {
            Slot::Page(page) => {
                let tile = store.tile(page, &make)?;
                let placement = (heap_index(tile.heap()), tile.offset());
                shared.push(tile);
                placement
            }
            Slot::Private => {
                let tiles = private.as_ref().ok_or(windows::Win32::Foundation::E_INVALIDARG)?;
                let offset = own.next().ok_or(windows::Win32::Foundation::E_INVALIDARG)?;
                (heap_index(tiles.heap()), offset)
            }
        };
        placements.push(placement);
    }
    let runs = runs(&placements);
    let mut starts = Vec::with_capacity(runs.len());
    for run in &runs {
        starts.push(coordinate(standard, tail, run.first).ok_or(windows::Win32::Foundation::E_INVALIDARG)?);
    }
    crate::device::gpu_order::bind(device, |queue| {
        for (index, heap) in heaps.iter().enumerate() {
            let mine: Vec<usize> = (0..runs.len()).filter(|&run| runs[run].heap == index).collect();
            let coordinates: Vec<_> = mine.iter().map(|&run| starts[run]).collect();
            let sizes: Vec<_> = mine
                .iter()
                .map(|&run| D3D12_TILE_REGION_SIZE { NumTiles: runs[run].count, ..Default::default() })
                .collect();
            let offsets: Vec<u32> = mine.iter().map(|&run| runs[run].offset).collect();
            let counts: Vec<u32> = mine.iter().map(|&run| runs[run].count).collect();
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; mine.len()];
            let count = u32::try_from(mine.len()).expect("a batch of runs");
            // SAFETY: each region starts at a tile of the image and covers as
            // many tiles as its range of `heap` holds.
            unsafe {
                queue.UpdateTileMappings(
                    native,
                    count,
                    Some(coordinates.as_ptr()),
                    Some(sizes.as_ptr()),
                    heap,
                    count,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        }
        Ok(())
    })?;
    Ok(Mapped { shared, private })
}

#[cfg(test)]
#[path = "../../tests/device/placement/shared_tiles.rs"]
mod tests;
