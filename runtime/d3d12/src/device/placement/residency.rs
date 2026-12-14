//! Give a placed texture's desktop image memory only when GPU work first uses it.
//!
//! A title creates a view over most guest textures long before it draws with
//! them, and many it never draws with at all. A committed image for each holds
//! graphics memory from the moment the view exists (#292). A reserved image
//! holds none until its tiles are mapped, which happens on the upload queue
//! ahead of the first batch, copy or upload that touches it: every GPU use of a
//! placed texture passes through `submit` or a CPU write flush, and both back
//! the image first. Only the mips the title holds are mapped (see `mips`); a
//! read of another returns zero.
use super::{Images, Texture, budget, lock, mips};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Result;

pub(super) const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// An image and the heap mapped under it. A mapping holds no reference to its
/// heap, so queued work that names a reserved image has to hold both.
pub(super) struct Held {
    _image: ID3D12Resource,
    _heaps: Option<Arc<Vec<Piece>>>,
}

/// Memory under part of a reserved image: a heap of its own, or tiles from a
/// pool heap (`tile_pool`), which go back to the pool when the last holder
/// drops.
#[derive(Clone)]
pub(super) enum Piece {
    Own(ID3D12Heap),
    Pooled(Arc<super::tile_pool::Tiles>),
    /// The tile of one physical page, which images over that page share
    /// (`shared_tiles`).
    Shared(Arc<super::shared_tiles::Shared>),
}

impl Piece {
    fn heap(&self) -> &ID3D12Heap {
        match self {
            Self::Own(heap) => heap,
            Self::Pooled(tiles) => tiles.heap(),
            Self::Shared(tile) => tile.heap(),
        }
    }
}

#[derive(Clone)]
pub(super) enum Residency {
    /// Created with its own memory.
    Committed,
    /// Reserved; `backing` is set once tiles are mapped. Held by views of the
    /// same image, which share the backing they map.
    Reserved {
        tiles: u32,
        backing: Arc<Mutex<Option<Backing>>>,
        /// Set once GPU work writes the image, which then needs every mip.
        whole: Arc<AtomicBool>,
        /// Cached first mapped mip (`u32::MAX` while unbacked).
        mapped_first: Arc<AtomicU32>,
        /// `Images::generation` when `first_needed` last showed no growth needed.
        checked_gen: Arc<AtomicU64>,
        /// The image's description, where the next texture of it may take it.
        recycle: Option<super::recycle::Key>,
        /// Set once a batch may have written the image, whose contents title
        /// memory may then not hold.
        written: Arc<AtomicBool>,
    },
}

/// The heaps under a reserved image: one, and one more each time larger mips
/// are mapped later.
pub(super) struct Backing {
    /// Shared with the work that holds them (`hold`), which takes them all
    /// for every image a batch reads.
    heaps: Arc<Vec<Piece>>,
    /// The first mip with memory.
    first: u32,
    /// Tiles with memory.
    tiles: u32,
    system: bool,
    /// The pages an image mapped through shared tiles was mapped over.
    pages: Option<Vec<Option<u64>>>,
}

impl Backing {
    /// The bytes mapped, and whether any of them are in system memory.
    pub(super) fn bytes(&self) -> (u64, bool) {
        (u64::from(self.tiles) * TILE, self.system)
    }
}

/// One run of tiles to map: a standard mip as a box, or the packed tail.
#[derive(Debug, PartialEq)]
pub(super) struct Region {
    pub(super) subresource: u32,
    pub(super) tiles: u32,
    pub(super) shape: Option<(u32, u16, u16)>,
}

/// The tiles that take an image from mips `mapped` onwards to mips `first`
/// onwards. `standard` holds each unpacked mip's size in tiles and `tail` the
/// packed mips' tile count, which are mapped with the first request.
pub(super) fn regions(standard: &[(u32, u16, u16)], tail: u32, first: u32, mapped: Option<u32>) -> Vec<Region> {
    let count = u32::try_from(standard.len()).expect("at most 16 mips");
    let end = mapped.map_or(count, |mapped| mapped.min(count));
    let mut regions: Vec<_> = (first.min(count)..end)
        .map(|subresource| {
            let (width, height, depth) = standard[subresource as usize];
            Region {
                subresource,
                tiles: width * u32::from(height) * u32::from(depth),
                shape: Some((width, height, depth)),
            }
        })
        .collect();
    if mapped.is_none() && tail != 0 {
        regions.push(Region { subresource: count, tiles: tail, shape: None });
    }
    regions
}

/// The card memory mapping `tiles` adds when the card pool holds no free tiles
/// for them: a heap of their own, or a whole new pool heap, whose other tiles
/// later images take without a charge.
pub(super) fn card_charge(tiles: u32, pooled: bool) -> u64 {
    if pooled { u64::from(super::tile_pool::HEAP_TILES) * TILE } else { u64::from(tiles) * TILE }
}

/// Where an image's memory is, with its size where the image was reserved.
#[derive(Debug, PartialEq)]
pub(super) enum Place {
    Committed,
    Unbacked(u64),
    Card(u64),
    System(u64),
}

/// `TUXBOX_LAZY_TEXTURES=0` creates every placed image committed, as before.
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse(std::env::var("TUXBOX_LAZY_TEXTURES").ok().as_deref()))
}

pub(super) fn parse(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

static CREATED: AtomicU64 = AtomicU64::new(0);
static CREATED_BYTES: AtomicU64 = AtomicU64::new(0);
static BACKED: AtomicU64 = AtomicU64::new(0);
static BACKED_BYTES: AtomicU64 = AtomicU64::new(0);

fn report(event: &str, count: u64) {
    if count <= 4 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "lazy placed textures after {event} #{count}: {} reserved ({} MiB), {} backed ({} MiB)",
            CREATED.load(Ordering::Relaxed),
            CREATED_BYTES.load(Ordering::Relaxed) >> 20,
            BACKED.load(Ordering::Relaxed),
            BACKED_BYTES.load(Ordering::Relaxed) >> 20,
        ));
    }
}

/// A reserved image for `host`, or `None` where the driver can't reserve one
/// (1D and multi-planar images, 3D below tiled tier 3, some formats). The
/// caller then creates it committed. A dropped texture's image of the same
/// description is taken from `pool` before a new one is made.
pub(super) fn reserve(
    device: &ID3D12Device,
    host: &D3D12_RESOURCE_DESC,
    clear: Option<&D3D12_CLEAR_VALUE>,
    pool: &super::recycle::Pool,
) -> Option<(ID3D12Resource, Residency)> {
    if !enabled() || host.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        return None;
    }
    let desc = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..*host };
    let recycle = super::recycle::Key::of(&desc, clear);
    if let Some((native, tiles)) = recycle.and_then(|key| pool.take(key)) {
        return Some((native, Residency::reserved(tiles, recycle)));
    }
    let mut native: Option<ID3D12Resource> = None;
    // SAFETY: D3D12 only borrows the input structures during creation.
    let created = unsafe {
        device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, clear.map(core::ptr::from_ref), &mut native)
    };
    let native = match (created, native) {
        (Ok(()), Some(native)) => native,
        (result, _) => {
            static REFUSED: AtomicU64 = AtomicU64::new(0);
            let count = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
            if count <= 8 || count.is_power_of_two() {
                crate::diagnostics::log(&format!(
                    "placed texture created committed, reserved image refused (#{count}): {}x{}x{} format={} dimension={} mips={} samples={} flags={:#x}: {:?}",
                    host.Width,
                    host.Height,
                    host.DepthOrArraySize,
                    host.Format.0,
                    host.Dimension.0,
                    host.MipLevels,
                    host.SampleDesc.Count,
                    host.Flags.0,
                    result.err().map(|e| e.code()),
                ));
            }
            return None;
        }
    };
    let mut tiles = 0u32;
    // SAFETY: only the total tile count is requested.
    unsafe { device.GetResourceTiling(&native, Some(&mut tiles), None, None, None, 0, core::ptr::null_mut()) };
    if tiles == 0 {
        return None;
    }
    CREATED_BYTES.fetch_add(u64::from(tiles) * TILE, Ordering::Relaxed);
    report("reservation", CREATED.fetch_add(1, Ordering::Relaxed) + 1);
    Some((native, Residency::reserved(tiles, recycle)))
}

/// A heap of `bytes` for a reserved image, on the card or in system memory.
pub(super) fn heap(device: &ID3D12Device, bytes: u64, system: bool) -> Result<ID3D12Heap> {
    let properties = if system {
        // vkd3d-proton puts a system-pool heap on the card all the same when
        // it has no CPU access, so this one asks for write-combined access.
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        }
    } else {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        }
    };
    let desc =
        D3D12_HEAP_DESC { SizeInBytes: bytes, Properties: properties, Alignment: TILE, Flags: D3D12_HEAP_FLAG_NONE };
    let mut created: Option<ID3D12Heap> = None;
    // SAFETY: D3D12 only borrows the description during creation.
    unsafe { device.CreateHeap(&desc, &mut created)? };
    let created: ID3D12Heap =
        created.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_POINTER))?;
    crate::device::charges::heap(&created, crate::device::charges::Category::Residency);
    Ok(created)
}

/// The tile shapes of an image's unpacked mips and the packed tail's tiles.
pub(super) fn tiling(device: &ID3D12Device, native: &ID3D12Resource) -> (Vec<(u32, u16, u16)>, u32) {
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    // SAFETY: the description is a COM result of a live resource.
    let mut count = u32::from(unsafe { native.GetDesc() }.MipLevels);
    let mut mips = vec![D3D12_SUBRESOURCE_TILING::default(); count as usize];
    // SAFETY: `mips` holds the `count` entries asked for.
    unsafe {
        device.GetResourceTiling(native, None, Some(&mut packed), None, Some(&mut count), 0, mips.as_mut_ptr());
    }
    mips.truncate(count.min(u32::from(packed.NumStandardMips)) as usize);
    let standard = mips.iter().map(|mip| (mip.WidthInTiles, mip.HeightInTiles, mip.DepthInTiles)).collect();
    (standard, packed.NumTilesForPackedMips)
}

impl Residency {
    /// A reserved image of `tiles` tiles with no memory yet.
    fn reserved(tiles: u32, recycle: Option<super::recycle::Key>) -> Self {
        Self::Reserved {
            tiles,
            backing: Arc::new(Mutex::default()),
            whole: Arc::new(AtomicBool::new(false)),
            mapped_first: Arc::new(AtomicU32::new(u32::MAX)),
            checked_gen: Arc::new(AtomicU64::new(u64::MAX)),
            recycle,
            written: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Note that a batch may write the image.
    pub(super) fn note_written(&self) {
        if let Self::Reserved { written, .. } = self {
            written.store(true, Ordering::Release);
        }
    }

    /// Whether `let_go` may take the memory from under the image: a backed
    /// reserved image only one texture holds, which nothing renders to or
    /// writes through a view (it has a `recycle` key) and no batch wrote.
    pub(super) fn may_let_go(&self) -> bool {
        matches!(self, Self::Reserved { backing, mapped_first, written, recycle: Some(_), .. }
            if Arc::strong_count(backing) == 1
                && !written.load(Ordering::Acquire)
                && mapped_first.load(Ordering::Acquire) != u32::MAX)
    }

    /// Whether any of the image's memory is in a draining pool heap
    /// (`tile_pool::drain`).
    pub(super) fn draining(&self) -> bool {
        let Self::Reserved { backing, .. } = self else { return false };
        lock(backing).as_ref().is_some_and(|backing| {
            backing.heaps.iter().any(|piece| match piece {
                Piece::Pooled(tiles) => tiles.draining(),
                Piece::Shared(tile) => tile.draining(),
                Piece::Own(_) => false,
            })
        })
    }

    /// Take the memory from under an image `may_let_go` allows, leaving it
    /// unbacked as before its first use. Returns its tile count and the
    /// memory. The caller maps the tiles to NULL ahead of any later work and
    /// keeps the memory until that binding has run.
    pub(super) fn let_go(&self) -> Option<(u32, Backing)> {
        if !self.may_let_go() {
            return None;
        }
        let Self::Reserved { tiles, backing, mapped_first, checked_gen, .. } = self else { return None };
        let taken = lock(backing).take()?;
        mapped_first.store(u32::MAX, Ordering::Release);
        checked_gen.store(u64::MAX, Ordering::Release);
        BACKED_BYTES.fetch_sub(taken.bytes().0, Ordering::Relaxed);
        Some((*tiles, taken))
    }

    /// For the last texture holding a reserved image that can be handed on:
    /// its key and tile count, and the memory under it, taken out.
    pub(super) fn reusable(&self) -> Option<(super::recycle::Key, u32, Option<Backing>)> {
        let Self::Reserved { tiles, backing, recycle: Some(key), .. } = self else {
            return None;
        };
        // Textures that share an image share its residency (`Texture::shared`).
        if Arc::strong_count(backing) != 1 {
            return None;
        }
        Some((*key, *tiles, lock(backing).take()))
    }

    pub(super) fn place(&self) -> Place {
        match self {
            Self::Committed => Place::Committed,
            Self::Reserved { tiles, backing, .. } => match lock(backing).as_ref() {
                None => Place::Unbacked(u64::from(*tiles) * TILE),
                Some(backing) => {
                    let bytes = u64::from(backing.tiles) * TILE;
                    if backing.system { Place::System(bytes) } else { Place::Card(bytes) }
                }
            },
        }
    }

    /// The first mip with memory; 0 for an image not yet backed.
    pub(super) fn first(&self) -> u32 {
        match self {
            Self::Committed => 0,
            Self::Reserved { backing, .. } => lock(backing).as_ref().map_or(0, |backing| backing.first),
        }
    }

    /// Whether the image has GPU memory: committed, or a reserved image that
    /// GPU work has used. A reserved image nothing has used yet holds no copy
    /// of its guest bytes, and its first use fills it.
    pub(super) fn backed(&self) -> bool {
        match self {
            Self::Committed => true,
            Self::Reserved { mapped_first, .. } => mapped_first.load(Ordering::Acquire) != u32::MAX,
        }
    }

    /// Tiles with memory; `u32::MAX` for a committed image. A count that grew
    /// gave mips memory with no copy of their bytes yet.
    pub(super) fn backed_tiles(&self) -> u32 {
        match self {
            Self::Committed => u32::MAX,
            Self::Reserved { backing, .. } => lock(backing).as_ref().map_or(0, |backing| backing.tiles),
        }
    }

    /// Reserved bytes left without memory in a backed image.
    pub(super) fn left_out(&self) -> u64 {
        match self {
            Self::Committed => 0,
            Self::Reserved { tiles, backing, .. } => {
                lock(backing).as_ref().map_or(0, |backing| u64::from(tiles - backing.tiles) * TILE)
            }
        }
    }

    /// Ask for every mip from the next mapping on.
    pub(super) fn need_whole(&self) {
        if let Self::Reserved { whole, .. } = self {
            whole.store(true, Ordering::Release);
        }
    }

    /// Fast lock-free check whether this image could need tile mapping at `images_gen`.
    pub(super) fn needs_check(&self, images_gen: u64) -> bool {
        match self {
            Self::Committed => false,
            Self::Reserved { mapped_first, whole, checked_gen, .. } => {
                let first = mapped_first.load(Ordering::Acquire);
                if first == 0 {
                    return false;
                }
                if first == u32::MAX || whole.load(Ordering::Acquire) {
                    return true;
                }
                checked_gen.load(Ordering::Acquire) != images_gen
            }
        }
    }

    /// Record that `first_needed` at `images_gen` required no additional tile mapping.
    pub(super) fn mark_checked(&self, images_gen: u64) {
        if let Self::Reserved { checked_gen, .. } = self {
            checked_gen.store(images_gen, Ordering::Release);
        }
    }

    /// Whether mapping from mip `first` would add memory.
    fn can_grow(&self, first: u32) -> bool {
        match self {
            Self::Committed => false,
            Self::Reserved { backing, whole, .. } => lock(backing)
                .as_ref()
                .is_none_or(|backing| backing.first != 0 && (first < backing.first || whole.load(Ordering::Relaxed))),
        }
    }

    /// Give a reserved image's mips from `first` onwards memory, in system
    /// memory if `room` has no space for them. Work queued after it, on any
    /// queue, waits for the binding (`gpu_order`). Returns whether it mapped
    /// anything.
    pub(super) fn map(
        &self,
        device: &ID3D12Device,
        native: &ID3D12Resource,
        flags: D3D12_RESOURCE_FLAGS,
        first: u32,
        room: &mut budget::Room,
    ) -> Result<bool> {
        let Self::Reserved { tiles: total, backing, whole, mapped_first, checked_gen, .. } = self else {
            return Ok(false);
        };
        let first = if whole.load(Ordering::Relaxed) { 0 } else { first };
        let mut backing = lock(backing);
        let mapped = backing.as_ref().map(|backing| backing.first);
        if mapped.is_some_and(|mapped| first >= mapped) {
            return Ok(false);
        }
        // A whole image takes one region, packed mips included.
        let (list, first) = if first == 0 && mapped.is_none() {
            (vec![Region { subresource: 0, tiles: *total, shape: None }], 0)
        } else {
            let (standard, tail) = tiling(device, native);
            let first = first.min(u32::try_from(standard.len()).expect("at most 16 mips"));
            (regions(&standard, tail, first, mapped), first)
        };
        let tiles: u32 = list.iter().map(|region| region.tiles).sum();
        if tiles == 0 {
            if let Some(backing) = backing.as_mut() {
                backing.first = first;
                mapped_first.store(first, Ordering::Release);
                checked_gen.store(u64::MAX, Ordering::Release);
            }
            return Ok(false);
        }
        let bytes = u64::from(tiles) * TILE;
        let pooled = tiles < super::tile_pool::POOLED_BELOW && super::tile_pool::enabled();
        // Free tiles the card pool holds cost no room.
        let held = pooled.then(|| super::tile_pool::take_held(tiles)).flatten();
        let mut system = held.is_none() && room.spill(card_charge(tiles, pooled), flags);
        let piece = if let Some(held) = held {
            Piece::Pooled(held)
        } else if pooled {
            match super::tile_pool::take(device, tiles, system, heap) {
                Ok(tiles) => Piece::Pooled(tiles),
                // A driver that refuses the system heap keeps the image on the card.
                Err(_) if system => {
                    system = false;
                    Piece::Pooled(super::tile_pool::take(device, tiles, false, heap)?)
                }
                Err(error) => return Err(error),
            }
        } else {
            match system.then(|| heap(device, bytes, true)) {
                Some(Ok(created)) => Piece::Own(created),
                // A driver that refuses the system heap keeps the image on the card.
                _ => {
                    system = false;
                    Piece::Own(heap(device, bytes, false)?)
                }
            }
        };
        let starts: Vec<_> = list
            .iter()
            .map(|region| D3D12_TILED_RESOURCE_COORDINATE { Subresource: region.subresource, ..Default::default() })
            .collect();
        let sizes: Vec<_> = list
            .iter()
            .map(|region| {
                let (width, height, depth) = region.shape.unwrap_or_default();
                D3D12_TILE_REGION_SIZE {
                    NumTiles: region.tiles,
                    UseBox: region.shape.is_some().into(),
                    Width: width,
                    Height: height,
                    Depth: depth,
                }
            })
            .collect();
        // Heap ranges in the order the regions' tiles take them: one from offset
        // zero for a heap of its own, the pool's runs otherwise.
        let runs = match &piece {
            Piece::Own(_) => vec![(0, tiles)],
            Piece::Pooled(pooled) => pooled.runs().to_vec(),
            // `map_shared` alone maps shared tiles.
            Piece::Shared(_) => return Err(windows::Win32::Foundation::E_UNEXPECTED.into()),
        };
        let range_flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
        let offsets: Vec<u32> = runs.iter().map(|run| run.0).collect();
        let counts: Vec<u32> = runs.iter().map(|run| run.1).collect();
        let bound = crate::device::gpu_order::bind(device, |queue| {
            // SAFETY: `list` matching coordinates and sizes, and ranges of the
            // piece's heap that hold exactly their tiles between them.
            unsafe {
                queue.UpdateTileMappings(
                    native,
                    u32::try_from(list.len()).expect("a batch of regions"),
                    Some(starts.as_ptr()),
                    Some(sizes.as_ptr()),
                    piece.heap(),
                    u32::try_from(runs.len()).expect("a heap's runs"),
                    Some(range_flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            Ok(())
        });
        match backing.as_mut() {
            Some(backing) => {
                Arc::make_mut(&mut backing.heaps).push(piece);
                backing.first = first;
                backing.tiles += tiles;
                backing.system |= system;
            }
            None => {
                *backing = Some(Backing { heaps: Arc::new(vec![piece]), first, tiles, system, pages: None });
                report("first use", BACKED.fetch_add(1, Ordering::Relaxed) + 1);
            }
        }
        mapped_first.store(first, Ordering::Release);
        checked_gen.store(u64::MAX, Ordering::Release);
        if system {
            budget::spilled(bytes);
        }
        BACKED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        bound?;
        Ok(true)
    }
}

impl Residency {
    /// The shared tiles under the image, and whether it has tiles of its own
    /// too. `None` when it maps no shared tile.
    /// The pieces under a backed reserved image, looked at under its lock.
    pub(super) fn with_pieces<R>(&self, look: impl FnOnce(&[Piece]) -> R) -> Option<R> {
        let Self::Reserved { backing, .. } = self else { return None };
        lock(backing).as_ref().map(|backing| look(&backing.heaps))
    }

    pub(super) fn shared_tiles(&self) -> Option<(Vec<Arc<super::shared_tiles::Shared>>, bool)> {
        let Self::Reserved { backing, .. } = self else { return None };
        let backing = lock(backing);
        let heaps = &backing.as_ref()?.heaps;
        let shared: Vec<_> = heaps
            .iter()
            .filter_map(|piece| if let Piece::Shared(tile) = piece { Some(tile.clone()) } else { None })
            .collect();
        let private = heaps.iter().any(|piece| !matches!(piece, Piece::Shared(_)));
        (!shared.is_empty()).then_some((shared, private))
    }

    /// Whether the image maps shared tiles over pages other than `pages`: the
    /// title has mapped other pages under it since.
    pub(super) fn shared_over_other_pages(&self, pages: &[Option<u64>]) -> bool {
        let Self::Reserved { backing, .. } = self else { return false };
        lock(backing).as_ref().and_then(|backing| backing.pages.as_deref()).is_some_and(|mapped| mapped != pages)
    }

    /// Take an image's shared mapping from under it, leaving it unbacked, so
    /// that its next backing maps the tiles of the pages under it now. Its
    /// next binding is ordered after all work queued before, and queued work
    /// that names the image holds what it mapped (`Held`).
    pub(super) fn release_shared(&self) {
        let Self::Reserved { backing, mapped_first, checked_gen, .. } = self else { return };
        let mut backing = lock(backing);
        if backing.as_ref().is_some_and(|backing| backing.pages.is_some())
            && let Some(taken) = backing.take()
        {
            mapped_first.store(u32::MAX, Ordering::Release);
            checked_gen.store(u64::MAX, Ordering::Release);
            BACKED_BYTES.fetch_sub(taken.bytes().0, Ordering::Relaxed);
        }
    }

    /// Whether a batch may have written the image (`note_written`).
    pub(super) fn was_written(&self) -> bool {
        matches!(self, Self::Reserved { written, .. } if written.load(Ordering::Acquire))
    }

    /// Map a whole reserved image through shared tiles (`shared_tiles`): tile
    /// *t* on the tile of `pages[t]`, the page under console byte offset *t* ×
    /// 64 KiB, and the rest on tiles of its own. `None` when the image cannot
    /// take them: not reserved, already mapped, of several array slices or
    /// samples, with more tiles of its own than one pool heap holds, or a
    /// sampled image the card has no `room` for. The caller then maps it as
    /// before, which puts such an image in system memory.
    pub(super) fn map_shared(
        &self,
        device: &ID3D12Device,
        native: &ID3D12Resource,
        desc: &D3D12_RESOURCE_DESC,
        pages: &[Option<u64>],
        room: &mut budget::Room,
    ) -> Result<Option<()>> {
        use super::shared_tiles::{self, Slot};
        let Self::Reserved { tiles: total, backing, whole, mapped_first, checked_gen, .. } = self else {
            return Ok(None);
        };
        let one_slice = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || desc.DepthOrArraySize == 1;
        if !one_slice || desc.SampleDesc.Count != 1 {
            return Ok(None);
        }
        let mut backing = lock(backing);
        if backing.is_some() {
            return Ok(None);
        }
        let slots = shared_tiles::slots(*total, pages);
        let own = u32::try_from(slots.iter().filter(|slot| **slot == Slot::Private).count()).unwrap_or(u32::MAX);
        if own >= super::tile_pool::HEAP_TILES || room.spill(card_charge(*total, false), desc.Flags) {
            return Ok(None);
        }
        let (standard, tail) = tiling(device, native);
        let private = (own != 0).then(|| super::tile_pool::take(device, own, false, heap)).transpose()?;
        let make = || super::tile_pool::take(device, 1, false, heap);
        let store = shared_tiles::store(device);
        let mapped = shared_tiles::map(device, native, (&standard, tail), &slots, store, make, private)?;
        let mut heaps: Vec<Piece> = mapped.shared.into_iter().map(Piece::Shared).collect();
        heaps.extend(mapped.private.map(Piece::Pooled));
        *backing = Some(Backing {
            heaps: Arc::new(heaps),
            first: 0,
            tiles: *total,
            system: false,
            pages: Some(pages.to_vec()),
        });
        whole.store(true, Ordering::Release);
        mapped_first.store(0, Ordering::Release);
        checked_gen.store(u64::MAX, Ordering::Release);
        report("first use", BACKED.fetch_add(1, Ordering::Relaxed) + 1);
        BACKED_BYTES.fetch_add(u64::from(*total) * TILE, Ordering::Relaxed);
        Ok(Some(()))
    }
}

impl Texture {
    /// What queued work must keep until the GPU has finished with this image.
    pub(super) fn hold(&self) -> Held {
        Held { _image: self.native.clone(), _heaps: self.held_heaps() }
    }

    /// The batch keeps the image alive. Each recording still needs its
    /// own snapshot of the heaps mapped under it at the time.
    pub(super) fn held_heaps(&self) -> Option<Arc<Vec<Piece>>> {
        match &self.residency {
            Residency::Committed => None,
            Residency::Reserved { backing, .. } => lock(backing).as_ref().map(|backing| backing.heaps.clone()),
        }
    }
}

impl super::upload::Transfer {
    /// Back every reserved image in `textures` before work that uses them.
    /// Later uploads and the guest queue's wait for them are ordered after it.
    pub(super) fn back(
        &mut self,
        device: &ID3D12Device,
        images: &Images,
        textures: &[std::sync::Arc<Texture>],
    ) -> Result<()> {
        if let Some(error) = self.failed {
            return Err(error.into());
        }
        // An image whose pages the title remapped takes the tiles of the new
        // pages (`shared_tiles`).
        for texture in textures {
            if texture.residency.shared_tiles().is_some()
                && super::shared_tiles::pages_of(texture)
                    .is_some_and(|pages| texture.residency.shared_over_other_pages(&pages))
            {
                texture.residency.release_shared();
            }
        }
        let generation = images.generation.load(Ordering::Acquire);
        if !textures.iter().any(|texture| texture.residency.needs_check(generation)) {
            return Ok(());
        }
        let out_of_memory = |_| windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY);
        let mut wanted = Vec::new();
        wanted.try_reserve(textures.len()).map_err(out_of_memory)?;
        {
            let images_map = lock(&images.map);
            let generation = images.generation.load(Ordering::Acquire);
            for texture in textures {
                if !texture.residency.needs_check(generation) {
                    continue;
                }
                let first = mips::first_needed(&images_map, texture);
                if texture.residency.can_grow(first) {
                    wanted.push((texture, first));
                } else {
                    texture.residency.mark_checked(generation);
                }
            }
        }
        if wanted.is_empty() {
            return Ok(());
        }
        let mut mapped = Vec::new();
        mapped.try_reserve(wanted.len()).map_err(out_of_memory)?;
        let mut room = self.meter.get_or_insert_with(|| budget::Meter::new(device)).room();
        // A failure still has to cover the mappings queued before it.
        let result = wanted.into_iter().try_for_each(|(texture, first)| {
            let flags = texture.desc.Flags;
            let shared = match super::shared_tiles::pages_of(texture) {
                Some(pages) => {
                    texture.residency.map_shared(device, &texture.native, &texture.desc, &pages, &mut room)?.is_some()
                }
                None => false,
            };
            if shared || texture.residency.map(device, &texture.native, flags, first, &mut room)? {
                // Newly mapped mips hold nothing yet, whatever the write watch says.
                texture.noted.store(true, Ordering::Release);
                mapped.push(texture);
            }
            Ok(())
        });
        if mapped.is_empty() {
            return result;
        }
        let tick = self.tick()?;
        // The title can release an image before the queue has mapped it.
        self.keep(tick, super::upload::Pending::Mapping(mapped.iter().map(|texture| texture.hold()).collect()))?;
        if let Err(error) = crate::device::gpu_order::queue_signal(&self.queue, &self.fence, tick) {
            self.failed = Some(error.code());
            return Err(error);
        }
        for texture in mapped {
            let mut order = lock(&texture.order);
            order.uploaded = order.uploaded.max(tick);
        }
        result
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/residency.rs"]
mod tests;
