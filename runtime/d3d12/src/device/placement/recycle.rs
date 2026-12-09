//! Give the reserved image of a dropped placed texture to the next texture of
//! its description.
//!
//! The title places and drops streamed textures by the hundred each frame.
//! Each took a new reserved image, and vkd3d-proton new views of it, and both
//! were destroyed when the texture went: about 370 views a second. At that
//! rate title draws read destroyed images, an MMU fault (Xid 13) in the packed
//! mip tail of an image dropped seconds to a minute before, while no
//! descriptor named it (ProjectScarlett runs 249–253). With every destroyed
//! view kept alive, a ten-minute run had none (run 254).
//!
//! So an image that only the dropped texture held, and that no GPU work can
//! write, comes here instead. Its tiles are mapped to NULL in a binding ordered
//! after all work queued so far and before all later work (`gpu_order`), and
//! the next texture of the same description takes it, with the views
//! vkd3d-proton keeps for it. A mapping holds no reference to its heap, so the
//! memory that was under the image is kept until that binding has run.
//!
//! Past the limit the image that has waited longest is destroyed, not the one
//! just dropped: in run 255 new drops were destroyed once the pool filled, and
//! one of them was read 17 s later (Xid 13), while views destroyed eight
//! minutes after their drop were never read (run 254).
use super::lock;
use super::residency::Backing;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::*;

/// Images waiting here, at most. Past it the oldest is destroyed.
const KEPT: usize = 16384;
/// Dropped images unmapped by one binding: a binding waits for all GPU work
/// queued before it, so they are gathered rather than unmapped one by one.
const BATCH: usize = 64;

/// The description an image was created with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    dimension: i32,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    format: i32,
    samples: (u32, u32),
    layout: i32,
    flags: i32,
}

impl Key {
    /// The key of an image created from `desc` with no clear value, if it can
    /// be handed on: nothing renders to it or writes it through a UAV, so
    /// every use leaves it in the same layout and its contents are only ever
    /// uploaded.
    pub(super) fn of(desc: &D3D12_RESOURCE_DESC, clear: Option<&D3D12_CLEAR_VALUE>) -> Option<Self> {
        let written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        (clear.is_none() && (desc.Flags & written).0 == 0).then_some(Self {
            dimension: desc.Dimension.0,
            width: desc.Width,
            height: desc.Height,
            depth: desc.DepthOrArraySize,
            mips: desc.MipLevels,
            format: desc.Format.0,
            samples: (desc.SampleDesc.Count, desc.SampleDesc.Quality),
            layout: desc.Layout.0,
            flags: desc.Flags.0,
        })
    }
}

struct Dropped {
    key: Key,
    native: ID3D12Resource,
    tiles: u32,
    backing: Option<Backing>,
}

#[derive(Default)]
struct Inner {
    /// Dropped images whose unmapping is not queued yet.
    pending: Vec<Dropped>,
    /// Unmapped images, oldest first, each with its place in `order` and its
    /// tile count.
    ready: HashMap<Key, VecDeque<(u64, ID3D12Resource, u32)>>,
    /// The key of every image unmapped here, oldest first. Entries of images
    /// since taken are skipped, and dropped when `order` grows past twice the
    /// images waiting.
    order: VecDeque<(u64, Key)>,
    /// The place in `order` of the next image unmapped.
    next: u64,
    /// Images pending or ready.
    count: usize,
    /// Memory that was under unmapped images, until their binding has run.
    retiring: Vec<(ID3D12Fence, u64, Vec<Backing>)>,
}

impl Inner {
    fn retire(&mut self) {
        // SAFETY: each fence is live; the call only reads its value.
        self.retiring.retain(|(fence, value, _)| unsafe { fence.GetCompletedValue() } < *value);
    }

    /// Destroy the unmapped image that has waited longest; false if none has.
    /// The newest of a key is taken first, so the oldest left is at its front.
    fn evict(&mut self) -> bool {
        while let Some((place, key)) = self.order.pop_front() {
            let Some(images) = self.ready.get_mut(&key) else { continue };
            if images.front().is_some_and(|(first, ..)| *first == place) {
                images.pop_front();
                if images.is_empty() {
                    self.ready.remove(&key);
                }
                self.count -= 1;
                return true;
            }
        }
        false
    }

    fn take(&mut self, key: Key) -> Option<(ID3D12Resource, u32)> {
        let images = self.ready.get_mut(&key)?;
        let (_, native, tiles) = images.pop_back()?;
        if images.is_empty() {
            self.ready.remove(&key);
        }
        self.count -= 1;
        Some((native, tiles))
    }
}

/// The images of one device's dropped placed textures.
pub(super) struct Pool {
    inner: Mutex<Inner>,
    limit: usize,
    batch: usize,
}

impl Default for Pool {
    fn default() -> Self {
        Self { inner: Mutex::default(), limit: KEPT, batch: BATCH }
    }
}

static REUSED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);

fn report(event: &str, count: u64) {
    if count <= 4 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "recycled placed images after {event} #{count}: {} dropped here, {} reused, {} destroyed past the limit",
            DROPPED.load(Ordering::Relaxed),
            REUSED.load(Ordering::Relaxed),
            DESTROYED.load(Ordering::Relaxed),
        ));
    }
}

fn device_of(native: &ID3D12Resource) -> Option<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: the resource is live; the call only writes an interface to `device`.
    unsafe { native.GetDevice(&mut device) }.ok()?;
    device
}

impl Pool {
    /// Keep the image of a dropped texture, which held it alone, with the
    /// memory under it. Past the limit the oldest image here is destroyed, or
    /// this one if none is unmapped yet.
    pub(super) fn put(&self, key: Key, native: ID3D12Resource, tiles: u32, backing: Option<Backing>) {
        let batch = {
            let mut inner = lock(&self.inner);
            inner.retire();
            if inner.count >= self.limit {
                let kept = inner.evict();
                drop(inner);
                report("destruction", DESTROYED.fetch_add(1, Ordering::Relaxed) + 1);
                if !kept {
                    return;
                }
                inner = lock(&self.inner);
            }
            inner.count += 1;
            inner.pending.push(Dropped { key, native, tiles, backing });
            DROPPED.fetch_add(1, Ordering::Relaxed);
            if inner.pending.len() < self.batch {
                return;
            }
            std::mem::take(&mut inner.pending)
        };
        self.unmap(batch);
    }

    /// An unmapped image for `key`, if one waits here, and its tile count.
    /// Its unmapping is queued, so any binding that maps it runs after.
    pub(super) fn take(&self, key: Key) -> Option<(ID3D12Resource, u32)> {
        let batch = {
            let mut inner = lock(&self.inner);
            if let Some(found) = inner.take(key) {
                drop(inner);
                report("reuse", REUSED.fetch_add(1, Ordering::Relaxed) + 1);
                return Some(found);
            }
            if !inner.pending.iter().any(|dropped| dropped.key == key) {
                return None;
            }
            std::mem::take(&mut inner.pending)
        };
        self.unmap(batch);
        let found = lock(&self.inner).take(key)?;
        report("reuse", REUSED.fetch_add(1, Ordering::Relaxed) + 1);
        Some(found)
    }

    /// Map every tile of `batch` to NULL in one binding, and keep the images
    /// for reuse. Images whose binding failed are destroyed.
    fn unmap(&self, batch: Vec<Dropped>) {
        let Some(device) = batch.first().and_then(|dropped| device_of(&dropped.native)) else {
            lock(&self.inner).count -= batch.len();
            return;
        };
        let bound = crate::device::gpu_order::bind(&device, |queue| {
            for dropped in &batch {
                let flag = D3D12_TILE_RANGE_FLAG_NULL;
                // SAFETY: the queue and image are live, and every pointer is to a local; one region in tile
                // order covers the image's tiles, the packed mips included.
                unsafe {
                    queue.UpdateTileMappings(
                        &dropped.native,
                        1,
                        Some(&D3D12_TILED_RESOURCE_COORDINATE::default()),
                        Some(&D3D12_TILE_REGION_SIZE { NumTiles: dropped.tiles, ..Default::default() }),
                        None,
                        1,
                        Some(&flag),
                        None,
                        Some(&dropped.tiles),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
            }
            Ok(())
        });
        let mut inner = lock(&self.inner);
        match bound {
            Ok((fence, value)) => {
                let mut memory = Vec::new();
                for Dropped { key, native, tiles, backing } in batch {
                    let place = inner.next;
                    inner.next += 1;
                    inner.ready.entry(key).or_default().push_back((place, native, tiles));
                    inner.order.push_back((place, key));
                    memory.extend(backing);
                }
                if inner.order.len() > 2 * inner.count + self.batch {
                    let mut order: Vec<_> = inner
                        .ready
                        .iter()
                        .flat_map(|(key, images)| images.iter().map(|(place, ..)| (*place, *key)))
                        .collect();
                    order.sort_unstable_by_key(|(place, _)| *place);
                    inner.order = order.into();
                }
                if !memory.is_empty() {
                    inner.retiring.push((fence, value, memory));
                }
            }
            Err(error) => {
                inner.count -= batch.len();
                drop(inner);
                crate::diagnostics::log(&format!(
                    "recycled placed images: unmapping {} failed {:?}",
                    batch.len(),
                    error.code()
                ));
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/recycle.rs"]
mod tests;
