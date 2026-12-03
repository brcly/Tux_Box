//! Mapped upload buffers and host storage for Xbox acceleration structures.
use super::{Device, shader_cache::source_digest};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, Once, Weak};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
use windows::core::{IUnknown, Interface, Result};

mod buffers;
pub(crate) use buffers::{
    empty_instance_buffer, fill_upload, geometry_upload, instance_buffer, private_scratch, scratch_buffer,
};
mod guest_memory;
mod inline_geometry;
pub(crate) mod instance_fixup;
pub(crate) use guest_memory::reserved_instances;
mod lifetime;
mod native_normals;
mod scene_view;
pub(crate) use inline_geometry::{NativeBuild, copy_geometry, inline_geometry, set_inline_instances};
pub(crate) use scene_view::SceneView;
pub(crate) use scene_view::{inline_scene, inline_scene_address, scene_view_address};
mod rebuild;
pub(super) use rebuild::upload_buffer;

type Index = Mutex<BTreeMap<(Kind, u64), Vec<Arc<Buffer>>>>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(PartialOrd, Ord, PartialEq, Eq, Clone, Copy)]
enum Kind {
    Upload,
    Structure,
    Default,
}

struct Buffer {
    // None for a pool in guest memory, whose structures all have private storage.
    native: Option<ID3D12Resource>,
    start: u64,
    bytes: u64,
    kind: Kind,
    // Recording chooses a backing for new commands. Submission publishes the
    // address captured by each write in guest execution order.
    targets: Mutex<BTreeMap<u64, Option<ID3D12Resource>>>,
    // Upper bounds for the most recently submitted writes to each suballocation.
    sizes: Mutex<BTreeMap<u64, u64>>,
    // Guest-memory pools only: the result space reserved at each structure.
    extents: Mutex<BTreeMap<u64, u64>>,
    mappings: Arc<Mutex<Mappings>>,
}

impl Buffer {
    /// The pool's own native buffer, which a guest-memory pool lacks.
    fn storage(&self) -> Result<&ID3D12Resource> {
        self.native.as_ref().ok_or_else(|| E_NOTIMPL.into())
    }
}

#[derive(Default)]
struct Mappings {
    addresses: BTreeMap<u64, u64>,
    resources: BTreeMap<u64, ID3D12Resource>,
    tlas_deps: BTreeMap<u64, Arc<[ID3D12Resource]>>,
    // Only addresses changed while preparing the current queue batch.
    previous: BTreeMap<u64, (Option<u64>, Option<ID3D12Resource>)>,
    previous_sizes: Vec<(Weak<Buffer>, u64, Option<u64>)>,
    previous_tlas_deps: Vec<(u64, Option<Arc<[ID3D12Resource]>>)>,
    pending_retire_snapshots: Vec<Arc<[ID3D12Resource]>>,
    snapshot: Option<Arc<[(u64, u64)]>>,
    keep: Option<Arc<[ID3D12Resource]>>,
    table: Option<instance_fixup::Table>,
}

impl Mappings {
    fn dirty(&mut self) {
        self.snapshot = None;
        self.keep = None;
        self.table = None;
    }

    fn snapshot(&mut self) -> Arc<[(u64, u64)]> {
        self.snapshot
            .get_or_insert_with(|| self.addresses.iter().map(|(&guest, &native)| (guest, native)).collect())
            .clone()
    }

    fn keep(&mut self) -> Arc<[ID3D12Resource]> {
        self.keep.get_or_insert_with(|| self.resources.values().cloned().collect()).clone()
    }
}

/// Storage a recording took from a structure in a title's own memory, for a
/// new structure written over it. Lists recorded before still use it.
pub(crate) struct Released {
    /// The title's address of the structure that held the storage.
    pub(crate) guest: u64,
    pub(crate) native: u64,
    pub(crate) storage: ID3D12Resource,
}

pub(super) struct Registration {
    buffer: Arc<Buffer>,
    index: Weak<Index>,
    geometry: Weak<Mutex<inline_geometry::Geometry>>,
    retired: Weak<lifetime::RetirementQueue>,
}

pub(crate) fn is_structure(resource: &super::Resource) -> bool {
    resource.state.blas_buffer.as_ref().is_some_and(|r| r.buffer.kind == Kind::Structure)
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut evicted = Vec::new();
        let mut evicted_snapshots = Vec::new();
        if self.buffer.kind == Kind::Structure {
            if let Some(geo) = self.geometry.upgrade() {
                lock(&geo).release(&self.buffer);
            }
            let targets = lock(&self.buffer.targets);
            let mut mappings = lock(&self.buffer.mappings);
            for (&address, backing) in targets.iter() {
                mappings.previous.remove(&address);
                if backing.is_some() && mappings.addresses.remove(&address).is_some() {
                    mappings.resources.remove(&address);
                    mappings.dirty();
                }
                if let Some(res) = backing {
                    evicted.push(res.clone());
                }
            }
            let end = self.buffer.start.saturating_add(self.buffer.bytes);
            let stale_tlas: Vec<u64> =
                mappings.tlas_deps.range(self.buffer.start..end).map(|(&addr, _)| addr).collect();
            for addr in stale_tlas {
                if let Some(snap) = mappings.tlas_deps.remove(&addr) {
                    evicted_snapshots.push(snap);
                }
            }
            if let Some(native) = &self.buffer.native {
                evicted.push(native.clone());
            }
        }
        if let Some(index) = self.index.upgrade() {
            let mut index = lock(&index);
            if let Some(entries) = index.get_mut(&(self.buffer.kind, self.buffer.start)) {
                entries.retain(|b| !Arc::ptr_eq(b, &self.buffer));
                if entries.is_empty() {
                    index.remove(&(self.buffer.kind, self.buffer.start));
                }
            }
        }
        if self.buffer.kind == Kind::Structure {
            lock(&self.buffer.mappings).dirty();
        }
        if let Some(retired) = self.retired.upgrade() {
            retired.retire_resources(evicted);
            retired.retire_snapshots(evicted_snapshots);
        }
    }
}

#[derive(Default)]
pub(super) struct Buffers {
    pub(super) views: Arc<super::placement::DescriptorMap<SceneView>>,
    /// Console-format structures for the title's ray walks.
    console: super::console_heap::ConsoleHeap,
    index: Arc<Index>,
    geometry: Arc<Mutex<inline_geometry::Geometry>>,
    builder: Mutex<Option<rebuild::Builder>>,
    fixup: Mutex<Option<instance_fixup::Kernel>>,
    empty_instances: Mutex<Option<ID3D12Resource>>,
    mappings: Arc<Mutex<Mappings>>,
    submission: Mutex<()>,
    guest_pools: Mutex<BTreeMap<u64, Arc<Buffer>>>,
    retired: Arc<lifetime::RetirementQueue>,
}

impl Buffers {
    pub(super) fn register(
        &self,
        resource: &ID3D12Resource,
        heap: D3D12_HEAP_TYPE,
        desc: &D3D12_RESOURCE_DESC,
        initial: D3D12_RESOURCE_STATES,
    ) -> Option<Registration> {
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            return None;
        }
        let kind = if initial == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE {
            Kind::Structure
        } else if heap == D3D12_HEAP_TYPE_UPLOAD {
            Kind::Upload
        } else if heap == D3D12_HEAP_TYPE_DEFAULT {
            Kind::Default
        } else {
            return None;
        };
        // SAFETY: `resource` is a live resource; the call only reads its GPU address.
        let start = unsafe { resource.GetGPUVirtualAddress() };
        let buffer = Arc::new(Buffer {
            native: Some(resource.clone()),
            start,
            bytes: desc.Width,
            kind,
            targets: Mutex::default(),
            sizes: Mutex::default(),
            extents: Mutex::default(),
            mappings: self.mappings.clone(),
        });
        lock(&self.index).entry((kind, start)).or_default().push(buffer.clone());
        if kind == Kind::Structure {
            // The fixup table leaves this range out of the unbacked ones.
            lock(&self.mappings).dirty();
        }
        Some(Registration {
            buffer,
            index: Arc::downgrade(&self.index),
            geometry: Arc::downgrade(&self.geometry),
            retired: Arc::downgrade(&self.retired),
        })
    }

    /// Title memory that holds structures only through private storage: the
    /// guest-memory pools, less any registered structure resource inside one.
    /// An instance naming an address there that no mapping covers would make
    /// the host traverse raw title memory. Sorted [start, end) ranges.
    fn unbacked_ranges(&self) -> Vec<(u64, u64)> {
        let pools: Vec<_> =
            lock(&self.guest_pools).values().map(|pool| (pool.start, pool.start.saturating_add(pool.bytes))).collect();
        let registered: Vec<_> = lock(&self.index)
            .iter()
            .filter(|((kind, _), _)| *kind == Kind::Structure)
            .flat_map(|(_, group)| group)
            .filter(|buf| buf.native.is_some())
            .map(|buf| (buf.start, buf.start.saturating_add(buf.bytes)))
            .collect();
        subtract(pools, &registered)
    }

    fn find(&self, address: u64, kind: Kind) -> Result<Arc<Buffer>> {
        let index = lock(&self.index);
        let covering = || {
            index
                .range((kind, 0)..=(kind, address))
                .rev()
                .flat_map(|(_, group)| group)
                .filter(|buf| address - buf.start < buf.bytes)
        };
        // A registered resource's native address can fall inside a guest
        // allocation's CPU range; the resource names that address.
        let registered = covering().any(|buf| buf.native.is_some());
        let mut candidates = covering().filter(|buf| buf.native.is_some() == registered);
        let result = candidates.next().cloned().ok_or(E_INVALIDARG)?;
        if candidates.next().is_some() {
            return Err(E_NOTIMPL.into()); // ambiguous overlapping placed resources
        }
        Ok(result)
    }
}

/// `pools` less `registered`, sorted and merged.
fn subtract(mut pools: Vec<(u64, u64)>, registered: &[(u64, u64)]) -> Vec<(u64, u64)> {
    pools.sort_unstable();
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(pools.len());
    for (start, end) in pools {
        match ranges.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => ranges.push((start, end)),
        }
    }
    for &(cut_start, cut_end) in registered {
        ranges = ranges
            .into_iter()
            .flat_map(|(start, end)| [(start, end.min(cut_start)), (start.max(cut_end), end)])
            .filter(|(start, end)| start < end)
            .collect();
    }
    ranges
}

/// # Safety
/// The controlling unknown must belong to a live guest device.
unsafe fn guest(owner: &IUnknown) -> &Device {
    // SAFETY: the caller passes a live guest device's controlling unknown (`# Safety`), and a `Device` begins
    // with that interface, so the cast names the device.
    unsafe { &*owner.as_raw().cast::<Device>() }
}

/// The console-format structures of `owner`'s device, and its native device.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn console(owner: &IUnknown) -> (&super::console_heap::ConsoleHeap, &ID3D12Device) {
    // SAFETY: `owner` is the controlling guest device (`# Safety`), as `guest` requires.
    let device = unsafe { guest(owner) };
    (&device.state.blas.console, &device.native)
}

/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn has_relocations(owner: &IUnknown) -> bool {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    !lock(&unsafe { guest(owner) }.state.blas.mappings).addresses.is_empty()
}

/// # Safety
/// The owner must be the list's controlling TuxBox device. Addresses map only
/// while the original guest AS resource is alive.
pub(crate) unsafe fn relocated(owner: &IUnknown) -> Arc<[(u64, u64)]> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    lock(&unsafe { guest(owner) }.state.blas.mappings).snapshot()
}

/// Snapshot of all currently published structure guest addresses, sorted for
/// compaction overlap checks (`TUXBOX_TRACE_AS_COMPACTION`).
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn published(owner: &IUnknown) -> Vec<(u64, u64)> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let registry = &unsafe { guest(owner) }.state.blas;
    let index = lock(&registry.index);
    let mappings = lock(&registry.mappings);
    let mut entries: Vec<(u64, u64)> = mappings.addresses.iter().map(|(&guest, &native)| (guest, native)).collect();
    for ((kind, _), group) in index.iter() {
        if *kind != Kind::Structure {
            continue;
        }
        for buffer in group {
            if buffer.native.is_some() {
                for &guest in lock(&buffer.sizes).keys() {
                    if !mappings.addresses.contains_key(&guest) {
                        entries.push((guest, guest));
                    }
                }
            }
        }
    }
    entries.sort_unstable_by_key(|&(guest, _)| guest);
    entries.dedup_by_key(|entry| entry.0);
    entries
}

/// Whether an instance naming `address` would make the host traverse title
/// memory that holds no structure: it lies in a guest-memory pool and no
/// mapping covers it.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn unbacked(owner: &IUnknown, address: u64, relocated: &[(u64, u64)]) -> bool {
    relocated.binary_search_by_key(&address, |&(guest, _)| guest).is_err()
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest`
        // requires.
        && unsafe { guest(owner) }
            .state
            .blas
            .find(address, Kind::Structure)
            .is_ok_and(|pool| pool.native.is_none())
}

/// Return the address visible to commands at this point in submission order.
/// The owner must be the controlling guest device.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device.
pub(crate) unsafe fn submitted_address(owner: &IUnknown, address: u64) -> u64 {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    lock(&unsafe { guest(owner) }.state.blas.mappings).addresses.get(&address).copied().unwrap_or(address)
}

/// Whether the structure at `address` lies in a title's own memory, whose
/// storage is published when a build is recorded rather than when it is
/// submitted.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn published_when_recorded(owner: &IUnknown, address: u64) -> bool {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    unsafe { guest(owner) }.state.blas.find(address, Kind::Structure).is_ok_and(|pool| pool.native.is_none())
}

pub(crate) struct MappingSubmission<'a> {
    blas: &'a Buffers,
    mappings: &'a Mutex<Mappings>,
    _submission: MutexGuard<'a, ()>,
}

/// Serialize address publication in the same order as host queue submissions.
/// The owner must remain the controlling guest device for the guard's lifetime.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device. It must outlive the returned guard.
pub(crate) unsafe fn begin_submission(owner: &IUnknown) -> MappingSubmission<'_> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let registry = &unsafe { guest(owner) }.state.blas;
    MappingSubmission { blas: registry, mappings: &registry.mappings, _submission: lock(&registry.submission) }
}

impl MappingSubmission<'_> {
    pub(crate) fn commit(self) {
        let retired_snapshots = {
            let mut maps = lock(self.mappings);
            maps.previous.clear();
            maps.previous_sizes.clear();
            maps.previous_tlas_deps.clear();
            std::mem::take(&mut maps.pending_retire_snapshots)
        };
        self.blas.retired.retire_snapshots(retired_snapshots);
        self.blas.retired.reap();
    }
}

impl Drop for MappingSubmission<'_> {
    fn drop(&mut self) {
        let mut maps = lock(self.mappings);
        for (pool, address, old) in maps.previous_sizes.drain(..).rev() {
            if let Some(pool) = pool.upgrade() {
                let mut sizes = lock(&pool.sizes);
                if let Some(bytes) = old {
                    sizes.insert(address, bytes);
                } else {
                    sizes.remove(&address);
                }
            }
        }
        if !maps.previous.is_empty() {
            for (address, (old, old_res)) in std::mem::take(&mut maps.previous) {
                if let Some(native) = old {
                    maps.addresses.insert(address, native);
                } else {
                    maps.addresses.remove(&address);
                }
                if let Some(resource) = old_res {
                    maps.resources.insert(address, resource);
                } else {
                    maps.resources.remove(&address);
                }
            }
            maps.dirty();
        }
        if !maps.previous_tlas_deps.is_empty() {
            let prev = std::mem::take(&mut maps.previous_tlas_deps);
            lifetime::rollback_tlas_deps(&mut maps.tlas_deps, prev);
        }
        maps.pending_retire_snapshots.clear();
    }
}

/// Publish the address written by a recorded AS command, including an older
/// list replayed after the same guest location was promoted to private storage.
/// The owner must be the controlling guest device.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device.
pub(crate) unsafe fn publish_destination(
    owner: &IUnknown,
    address: u64,
    native: u64,
    storage: Option<&ID3D12Resource>,
    bytes: Option<u64>,
) {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let registry = &unsafe { guest(owner) }.state.blas;
    let pool = registry.find(address, Kind::Structure).ok();
    let mut mappings = lock(&registry.mappings);
    if let Some(pool) = pool {
        let mut sizes = lock(&pool.sizes);
        let old = sizes.get(&address).copied();
        if old != bytes {
            mappings.previous_sizes.push((Arc::downgrade(&pool), address, old));
            if let Some(bytes) = bytes {
                sizes.insert(address, bytes);
            } else {
                sizes.remove(&address);
            }
        }
    }
    publish_address(&mut mappings, address, native, storage);
}

/// Make `address` resolve to `native` for the commands submitted from here on.
fn publish_address(mappings: &mut Mappings, address: u64, native: u64, storage: Option<&ID3D12Resource>) {
    let old = mappings.addresses.get(&address).copied();
    let old_res = mappings.resources.get(&address).cloned();
    let same_res = old_res.as_ref() == storage;
    if old.unwrap_or(address) == native && same_res {
        return;
    }
    mappings.previous.entry(address).or_insert((old, old_res));
    if address == native {
        mappings.addresses.remove(&address);
        mappings.resources.remove(&address);
    } else {
        mappings.addresses.insert(address, native);
        if let Some(res) = storage {
            mappings.resources.insert(address, res.clone());
        } else {
            mappings.resources.remove(&address);
        }
    }
    mappings.dirty();
}

/// Withdraw the structure at `address` when the list that writes a new
/// structure over it is submitted, unless a later recording has since given
/// the address other storage.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn publish_release(owner: &IUnknown, address: u64, native: u64) {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `submitted_address`
    // requires.
    if unsafe { submitted_address(owner, address) } == native {
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as
        // `publish_destination` requires.
        unsafe { publish_destination(owner, address, address, None, None) };
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as
        // `bind_tlas_dependencies` requires.
        unsafe { bind_tlas_dependencies(owner, address, false) };
    }
}

/// Keep `address` resolving to the storage a list recorded for it, after a
/// later recording gave the address new storage. Commands submitted before
/// that recording's list still mean the structure the storage holds. Its size
/// is still the one last submitted.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn publish_recorded(owner: &IUnknown, address: u64, native: u64, storage: Option<&ID3D12Resource>) {
    publish_address(
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest`
        // requires.
        &mut lock(&unsafe { guest(owner) }.state.blas.mappings),
        address,
        native,
        storage,
    );
}

/// Pin the current private BLAS storage snapshot to `tlas` while it remains live,
/// or clear `tlas`'s snapshot when `pin_current` is false, retiring any prior
/// snapshot on submission commit.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn bind_tlas_dependencies(owner: &IUnknown, tlas: u64, pin_current: bool) {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let mut maps = lock(&unsafe { guest(owner) }.state.blas.mappings);
    let next = pin_current.then(|| maps.keep()).filter(|keep| !keep.is_empty());
    let Mappings { tlas_deps, previous_tlas_deps, pending_retire_snapshots, .. } = &mut *maps;
    lifetime::replace_tlas_dep(tlas_deps, previous_tlas_deps, pending_retire_snapshots, tlas, next);
}

/// Propagate `source_guest`'s pinned BLAS snapshot to `dest_guest` on TLAS copy.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn copy_tlas_dependencies(owner: &IUnknown, source_guest: u64, dest_guest: u64) {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let mut maps = lock(&unsafe { guest(owner) }.state.blas.mappings);
    let Mappings { tlas_deps, previous_tlas_deps, pending_retire_snapshots, .. } = &mut *maps;
    lifetime::copy_tlas_dep(tlas_deps, previous_tlas_deps, pending_retire_snapshots, source_guest, dest_guest);
}

/// # Safety
/// The owner must identify the list's controlling TuxBox device.
pub(crate) unsafe fn resolve(owner: &IUnknown, address: u64) -> Result<Option<ID3D12Resource>> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let buffer = match unsafe { guest(owner) }.state.blas.find(address, Kind::Structure) {
        Ok(buffer) => buffer,
        // An unregistered address can be a native resource owned outside the
        // guest provider. Overlapping registered resources are different: the
        // backing cannot be chosen safely, so preserve the ambiguity error.
        Err(error) if error.code() == E_INVALIDARG => return Ok(None),
        Err(error) => return Err(error),
    };
    let result = lock(&buffer.targets).get(&address).and_then(Clone::clone);
    Ok(result)
}

/// The storage a build at `address` with `bytes` of result space writes to,
/// or None when the address is native. A title's own memory, which no
/// resource names, gets private storage. `in_place` says that the build is an
/// update of the structure already there. New storage in title memory gets
/// `reserve` bytes if that is more, so that a later, larger build stays there.
///
/// # Safety
/// The owner must identify the list's controlling TuxBox device.
pub(crate) unsafe fn build_destination(
    owner: &IUnknown,
    address: u64,
    bytes: u64,
    reserve: u64,
    in_place: bool,
) -> Result<Option<(ID3D12Resource, Vec<Released>)>> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let device = unsafe { guest(owner) };
    let registry = &device.state.blas;
    let pool = match registry.structure_pool(address) {
        Ok(pool) => pool,
        Err(error) if error.code() == E_INVALIDARG => return Ok(None),
        Err(error) => return Err(error),
    };
    if pool.native.is_some() {
        let storage = lock(&pool.targets).get(&address).and_then(Clone::clone);
        return Ok(storage.map(|storage| (storage, Vec::new())));
    }
    let extent = if in_place { guest_memory::updated_extent(&lock(&pool.extents), address, bytes) } else { bytes };
    // Published once the build is recorded, so a refused build leaves none.
    guest_memory::target(&device.native, registry, &pool, address, extent, bytes, reserve, false)
        .map(|(storage, _, released)| Some((storage, released)))
}

/// Publish the storage of a build recorded at `address`, if a title's own
/// memory holds it.
///
/// # Safety
/// The owner must identify the list's controlling TuxBox device.
pub(crate) unsafe fn publish_built(owner: &IUnknown, address: u64) {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    unsafe { guest(owner) }.state.blas.publish_built(address);
}

/// Make scene instances that name `address` inactive after the build there
/// was refused, if a title's own memory holds it. The storage a copy would
/// otherwise read is returned, for the recording list to keep.
///
/// # Safety
/// The owner must identify the list's controlling TuxBox device.
pub(crate) unsafe fn publish_refused(owner: &IUnknown, address: u64, reason: &str) -> Option<Released> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    unsafe { guest(owner) }.state.blas.publish_refused(address, reason)
}

/// Storage for a structure the host builds in place of one the title holds
/// at `address`, where the title's own structure spans `extent` bytes and
/// the host's needs `capacity`. Unlike `build_destination` this never leaves
/// the address to the host as it is: the host's structure can be larger than
/// the title's, and the title packs neighbours right after it. Returns the
/// storage and its address.
///
/// # Safety
/// The owner must identify the list's controlling TuxBox device.
pub(crate) unsafe fn replacement_destination(
    owner: &IUnknown,
    address: u64,
    extent: u64,
    capacity: u64,
) -> Result<(ID3D12Resource, u64, Vec<Released>)> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let device = unsafe { guest(owner) };
    let registry = &device.state.blas;
    let pool = registry.structure_pool_in(address, true)?;
    // The extent comes from the title's bytes; it cannot pass its allocation.
    let extent = extent.min(pool.start + pool.bytes - address);
    if pool.native.is_some() {
        target(&device.native, registry, &pool, address, extent, capacity)
    } else {
        guest_memory::target(&device.native, registry, &pool, address, extent, capacity, 0, true)
    }
}

struct Upload {
    buffer: Arc<Buffer>,
    offset: usize,
}

impl Upload {
    fn bytes(&self, len: usize) -> Result<Vec<u8>> {
        let end = self.offset.checked_add(len).filter(|&v| (v as u64) <= self.buffer.bytes).ok_or(E_INVALIDARG)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| E_OUTOFMEMORY)?;
        bytes.resize(len, 0);
        let range = D3D12_RANGE { Begin: self.offset, End: end };
        let mut ptr = core::ptr::null_mut();
        // SAFETY: restrict the mapping to the validated suballocation extent. Nested
        // Map/Unmap preserves existing guest uploads and their flush ranges.
        let native = self.buffer.storage()?;
        // SAFETY: `native` is a live buffer; mapping subresource 0 only writes the CPU address to `ptr`.
        unsafe { native.Map(0, Some(&range), Some(&mut ptr)) }?;
        let mut copied = 0;
        // SAFETY: `ptr` maps the buffer through `end`, checked against its size above, and `bytes` holds
        // `len` writable bytes; ReadProcessMemory reports a fault instead of raising it.
        let copied_ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                ptr.cast::<u8>().wrapping_add(self.offset).cast(),
                bytes.as_mut_ptr().cast(),
                len,
                Some(&mut copied),
            )
        };
        // SAFETY: `native` was mapped above; this ends that mapping.
        unsafe { native.Unmap(0, Some(&D3D12_RANGE::default())) };
        copied_ok?;
        if copied != len {
            return Err(E_INVALIDARG.into());
        }
        Ok(bytes)
    }
}

impl Upload {
    fn snapshot(&self, guest_capacity: u64) -> Result<(Vec<u8>, u64)> {
        let header = self.bytes(64)?;
        let length = usize::try_from(u64::from_le_bytes(header[32..40].try_into().expect("an 8-byte range")))
            .map_err(|_| E_INVALIDARG)?;
        let guest_bytes = u64::from_le_bytes(header[40..48].try_into().expect("an 8-byte range"));
        if length < 64 || guest_bytes.checked_add(64) != Some(length as u64) || guest_bytes > guest_capacity {
            return Err(E_INVALIDARG.into());
        }
        let bytes = self.bytes(length)?;
        if bytes[..64] != header {
            return Err(E_INVALIDARG.into());
        }
        Ok((bytes, guest_bytes))
    }
}

pub(crate) struct Input {
    upload: Upload,
    snapshot: Mutex<(Vec<u8>, inline_geometry::Normals, u64)>,
    source: ID3D12Resource,
    destination: ID3D12Resource,
    guest_destination: u64,
    native_destination: u64,
    guest_capacity: u64,
    host_capacity: u64,
}

impl Input {
    /// Refresh the native source when the title rewrites a recorded upload
    /// after recording. The guest observes the contents at queue submission.
    ///
    /// # Safety
    /// The owner must be the controlling device that recorded the list.
    pub(crate) unsafe fn prepare(&self, owner: &IUnknown) -> Result<()> {
        let mut previous = lock(&self.snapshot);
        let (bytes, _) = self.upload.snapshot(self.guest_capacity)?;
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest`
        // requires.
        let registry = &unsafe { guest(owner) }.state.blas;
        let pool = registry.find(self.guest_destination, Kind::Structure)?;
        let storage = (self.native_destination != self.guest_destination).then_some(&self.destination);
        if previous.0 == bytes {
            // SAFETY: `owner` is the device that recorded the list (`# Safety`), as `bind_tlas_dependencies`
            // and `publish_destination` require.
            unsafe {
                bind_tlas_dependencies(owner, self.guest_destination, false);
                publish_destination(owner, self.guest_destination, self.native_destination, storage, Some(previous.2))
            };
            inline_geometry::set_decoded(registry, &pool, self.native_destination, &previous.1);
            return Ok(());
        }
        let src = self.upload.buffer.start + self.upload.offset as u64;
        let dst = self.guest_destination;
        let triangles = crate::commands::serialized_blas::decode_for_build(&bytes).map_err(|e| {
            failure(src, dst, "updated triangle decoder", e, Some(&bytes));
            E_NOTIMPL
        })?;
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest`
        // requires.
        let mut builder_guard = lock(&unsafe { guest(owner) }.state.blas.builder);
        let builder = builder_guard.as_mut().ok_or(E_INVALIDARG)?;
        let (updated, compacted) = builder
            .build(&triangles)
            .inspect_err(|e| failure(src, dst, "updated native build", e.code(), Some(&bytes)))?;
        if compacted > self.host_capacity {
            failure(src, dst, "updated compacted size exceeds backing", compacted, Some(&bytes));
            return Err(E_NOTIMPL.into());
        }
        builder
            .replace(&self.source, updated)
            .inspect_err(|e| failure(src, dst, "updated source replacement", e.code(), Some(&bytes)))?;
        drop(builder_guard);
        let normals = Arc::new(inline_geometry::decoded(&triangles));
        // SAFETY: `owner` is the device that recorded the list (`# Safety`), as `bind_tlas_dependencies` and
        // `publish_destination` require.
        unsafe {
            bind_tlas_dependencies(owner, self.guest_destination, false);
            publish_destination(owner, self.guest_destination, self.native_destination, storage, Some(compacted))
        };
        inline_geometry::set_decoded(registry, &pool, self.native_destination, &normals);
        *previous = (bytes, normals, compacted);
        Ok(())
    }
}

pub(crate) struct Rebuilt {
    pub input: Input,
    pub source: ID3D12Resource,
    pub destination: ID3D12Resource,
    pub destination_address: u64,
    pub released: Vec<Released>,
}

// Failed inputs are bounded, opt-in diagnostics for examining additional console
// geometry layouts. A trace alone never writes title data to disk.
fn failure(src: u64, dst: u64, stage: &str, why: impl std::fmt::Debug, bytes: Option<&[u8]>) {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    static CAPTURE_BYTES: Mutex<usize> = Mutex::new(0);
    static TRACE: LazyLock<bool> = LazyLock::new(|| std::env::var("TUXBOX_TRACE_RAYTRACING").as_deref() == Ok("1"));
    static CAPTURE: LazyLock<Option<std::path::PathBuf>> =
        LazyLock::new(|| std::env::var_os("TUXBOX_CAPTURE_BLAS").map(Into::into));
    if (!*TRACE && CAPTURE.is_none()) || COUNT.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    let digest = bytes.and_then(source_digest);
    crate::diagnostics::log_once(&Once::new(), || {
        format!(
            "Xbox BLAS {stage} failed {why:?}, source {src:#x}, destination {dst:#x}, bytes {}, SHA-256 {}",
            bytes.map_or(0, <[u8]>::len),
            digest.as_deref().unwrap_or("unavailable")
        )
    });
    if let (Some(folder), Some(bytes), Some(digest)) = (&*CAPTURE, bytes, digest) {
        let mut written = lock(&CAPTURE_BYTES);
        if bytes.len() <= 256 * 1024 * 1024 - *written
            && let Ok(mut file) = std::fs::File::create_new(folder.join(format!("{digest}.blas")))
        {
            *written += bytes.len();
            if let Err(error) = file.write_all(bytes) {
                crate::diagnostics::log_once(&Once::new(), || format!("Xbox BLAS capture failed: {error}"));
            }
        }
    }
}

/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn deserialize(owner: &IUnknown, src: u64, dst: u64) -> Result<Rebuilt> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let device = unsafe { guest(owner) };
    let registry = &device.state.blas;
    let buffer =
        registry.find(src, Kind::Upload).inspect_err(|e| failure(src, dst, "source lookup", e.code(), None))?;
    let upload = Upload { offset: usize::try_from(src - buffer.start).expect("64-bit usize"), buffer };
    let buffer =
        registry.structure_pool(dst).inspect_err(|e| failure(src, dst, "destination lookup", e.code(), None))?;
    let (snapshot, guest_bytes) = upload
        .snapshot(buffer.bytes - (dst - buffer.start))
        .inspect_err(|e| failure(src, dst, "upload header", e.code(), None))?;
    let triangles = crate::commands::serialized_blas::decode_for_build(&snapshot).map_err(|e| {
        failure(src, dst, "triangle decoder", e, Some(&snapshot));
        E_NOTIMPL
    })?;
    let mut builder = lock(&registry.builder);
    if builder.is_none() {
        *builder = Some(rebuild::Builder::new(&device.native)?);
    }
    let (source, compacted) = builder
        .as_mut()
        .expect("builder created above")
        .build(&triangles)
        .inspect_err(|e| failure(src, dst, "native build", e.code(), Some(&snapshot)))?;
    drop(builder);
    let (destination, destination_address, released) =
        target(&device.native, registry, &buffer, dst, guest_bytes, compacted)
            .inspect_err(|e| failure(src, dst, "placement", e.code(), Some(&snapshot)))?;
    static TRACE: LazyLock<bool> = LazyLock::new(|| std::env::var("TUXBOX_TRACE_RAYTRACING").as_deref() == Ok("1"));
    static FIRST: Once = Once::new();
    if *TRACE {
        crate::diagnostics::log_once(&FIRST, || {
            format!(
                "rebuilt Xbox BLAS {} at {dst:#x}: {} triangles, {guest_bytes} guest bytes, {compacted} compacted host bytes, host VA {destination_address:#x}",
                source_digest(&snapshot).unwrap_or_default(),
                triangles.len()
            )
        });
    }
    let normals = Arc::new(inline_geometry::decoded(&triangles));
    inline_geometry::set_decoded(registry, &buffer, destination_address, &normals);
    Ok(Rebuilt {
        input: Input {
            upload,
            snapshot: Mutex::new((snapshot, normals, compacted)),
            source: source.clone(),
            destination: destination.clone(),
            guest_destination: dst,
            native_destination: destination_address,
            guest_capacity: guest_bytes,
            host_capacity: guest_bytes.max(compacted),
        },
        source,
        destination,
        destination_address,
        released,
    })
}

fn target(
    device: &ID3D12Device,
    registry: &Buffers,
    buffer: &Arc<Buffer>,
    address: u64,
    guest_bytes: u64,
    bytes: u64,
) -> Result<(ID3D12Resource, u64, Vec<Released>)> {
    let Some(native) = &buffer.native else {
        // A copy's result size is unknown while recording; reserve only the
        // structure alignment so no live neighbour is released.
        let extent = guest_bytes.max(u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT));
        return guest_memory::target(device, registry, buffer, address, extent, bytes.max(guest_bytes), 0, true);
    };
    let mut targets = lock(&buffer.targets);
    if let Some(Some(existing)) = targets.get(&address) {
        // SAFETY: `existing` is a live resource; the call only reads its description.
        let capacity = unsafe { existing.GetDesc() }.Width;
        if bytes > capacity {
            crate::diagnostics::recording_error(format_args!(
                "reused BLAS at {address:#x} needs {bytes} host bytes, backing holds {capacity}"
            ));
            return Err(E_NOTIMPL.into());
        }
        // A pool address can be repopulated with a different cooked mesh.
        // Keep its native address stable for previously recorded consumers.
        // SAFETY: `existing` is a live resource; the call only reads its GPU address.
        return Ok((existing.clone(), unsafe { existing.GetGPUVirtualAddress() }, Vec::new()));
    }
    if bytes <= guest_bytes {
        targets.insert(address, None);
        return Ok((native.clone(), address, Vec::new()));
    }
    // A committed buffer already consumes whole placement-alignment units.
    // Expose that space for later meshes reusing the same guest address.
    let capacity =
        bytes.checked_next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)).ok_or(E_INVALIDARG)?;
    let resource = rebuild::as_buffer(device, capacity)?;
    // SAFETY: `resource` is a live resource; the call only reads its GPU address.
    let host = unsafe { resource.GetGPUVirtualAddress() };
    targets.insert(address, Some(resource.clone()));
    Ok((resource, host, Vec::new()))
}

/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn copy_dest(
    owner: &IUnknown,
    dst: u64,
    source: &ID3D12Resource,
) -> Result<(ID3D12Resource, u64, Vec<Released>)> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let device = unsafe { guest(owner) };
    let registry = &device.state.blas;
    let buffer = registry.structure_pool(dst)?;
    // A previously relocated address must keep serving recorded consumers.
    // New copies receive backing as large as the source backing, so replayed
    // builds at the source can safely change its contents.
    if buffer.native.is_some()
        && let Some(backing) = lock(&buffer.targets).get(&dst).and_then(Clone::clone)
    {
        // SAFETY: `backing` is a live resource; the call only reads its GPU address.
        return Ok((backing.clone(), unsafe { backing.GetGPUVirtualAddress() }, Vec::new()));
    }
    target(
        &device.native,
        registry,
        &buffer,
        dst,
        0,
        // SAFETY: `source` is a live resource; the call only reads its description.
        unsafe { source.GetDesc() }.Width,
    )
}

/// Take the storage of the structure at `address` in a title's own memory, as
/// a write over it that the host cannot run would. None when it has none, or a
/// resource holds the address.
///
/// # Safety
/// The owner must identify the list's controlling TuxBox device.
pub(crate) unsafe fn withdraw(owner: &IUnknown, address: u64) -> Option<Released> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    guest_memory::withdraw(&unsafe { guest(owner) }.state.blas, address)
}

/// Retain a direct source while a recorded copy references it. Unregistered
/// addresses give us neither a lifetime nor a safe bound for private storage.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device.
pub(crate) unsafe fn direct_source(owner: &IUnknown, address: u64) -> Result<ID3D12Resource> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let pool = unsafe { guest(owner) }.state.blas.find(address, Kind::Structure)?;
    pool.storage().cloned()
}

/// Bound the copy against the submitted source. A registered native pool also
/// bounds an external writer even if this provider did not record its build.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device.
pub(crate) unsafe fn submitted_size(owner: &IUnknown, address: u64, native: u64) -> Option<u64> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let pool = unsafe { guest(owner) }.state.blas.find(address, Kind::Structure).ok()?;
    let size = lock(&pool.sizes).get(&address).copied();
    size.or_else(|| (address == native).then(|| pool.bytes - (address - pool.start)))
}

/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn upload_range(owner: &IUnknown, address: u64) -> Result<(ID3D12Resource, u64, u64)> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let buffer = unsafe { guest(owner) }.state.blas.find(address, Kind::Upload)?;
    let offset = address - buffer.start;
    Ok((buffer.storage()?.clone(), offset, buffer.bytes - offset))
}

/// The guest device owns the returned buffer. Report ambiguity separately from a
/// native address registered outside the guest provider.
///
/// # Safety
///
/// `owner` must be the controlling unknown of a live guest device.
pub(crate) unsafe fn default_instances(owner: &IUnknown, address: u64) -> Result<(ID3D12Resource, u64)> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let buffer = unsafe { guest(owner) }.state.blas.find(address, Kind::Default)?;
    Ok((buffer.storage()?.clone(), buffer.bytes - (address - buffer.start)))
}

#[cfg(test)]
#[path = "../tests/device/blas/unbacked_ranges.rs"]
mod tests;
