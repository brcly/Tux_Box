//! Acceleration structures a title builds into memory it allocated itself.
//!
//! A console GPU address is the CPU address, so a title can build a structure
//! anywhere in its own committed memory, with no resource naming the range.
//! The host cannot place a structure there. Each such allocation gets a pool
//! without native storage: every structure in it is built into private
//! device-local storage and published under its guest address, like an
//! oversized structure in a registered pool.
use super::{Buffer, Buffers, Kind, Released, lock, rebuild};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
};
use windows::core::Result;

/// The committed private or mapped allocation holding `address`, as its
/// reserved base and size. Module images are never structure memory. With
/// `reserved`, the address itself need not be committed: a console title
/// names a structure by its address in the view the GPU uses, which the CPU
/// may never touch.
fn allocation(address: u64, reserved: bool) -> Option<(u64, u64)> {
    let query = |at: u64| {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        let size = size_of_val(&region);
        // SAFETY: the query writes at most the size passed into the local `MEMORY_BASIC_INFORMATION`, for any
        // address.
        (unsafe { VirtualQuery(Some(at as _), &mut region, size) } != 0).then_some(region)
    };
    let region = query(address)?;
    let committed = region.State == MEM_COMMIT;
    if !(committed || (reserved && region.State == MEM_RESERVE))
        || !(region.Type == MEM_PRIVATE || region.Type == MEM_MAPPED)
    {
        return None;
    }
    let base = region.AllocationBase.addr() as u64;
    // Later commits inside the same reservation stay in one pool.
    let mut end = base;
    while let Some(next) = query(end).filter(|r| r.AllocationBase.addr() as u64 == base) {
        end = next.BaseAddress.addr() as u64 + next.RegionSize as u64;
    }
    (end > address).then_some((base, end - base))
}

/// Guest ranges of earlier structures that a structure at `start` spanning
/// `bytes` overwrites. Each extent is the result size the title reserved.
pub(super) fn overlapping(extents: &BTreeMap<u64, u64>, start: u64, bytes: u64) -> Vec<u64> {
    let end = start.saturating_add(bytes);
    extents
        .range(..end)
        .filter(|&(&other, &length)| other != start && other.saturating_add(length) > start)
        .map(|(&other, _)| other)
        .collect()
}

/// The space an update in place takes at `address`. `bytes` is the host's size
/// for a full build, which only bounds it: the title updates a structure where
/// it lies, so the result takes what the structure already reserves there. For
/// a compacted copy that is less, and the title packs the next one after it.
pub(super) fn updated_extent(extents: &BTreeMap<u64, u64>, address: u64, bytes: u64) -> u64 {
    extents.get(&address).map_or(bytes, |&reserved| reserved.min(bytes))
}

impl Buffers {
    /// The structure pool covering `address`, adding one for a committed guest
    /// allocation that no registered resource covers.
    pub(super) fn structure_pool(&self, address: u64) -> Result<Arc<Buffer>> {
        self.structure_pool_in(address, false)
    }

    /// As `structure_pool`; with `reserved`, an address that is reserved but
    /// not committed also gets a pool.
    pub(super) fn structure_pool_in(&self, address: u64, reserved: bool) -> Result<Arc<Buffer>> {
        match self.find(address, Kind::Structure) {
            Err(error) if error.code() == E_INVALIDARG => (),
            found => return found,
        }
        let mut pools = lock(&self.guest_pools);
        match self.find(address, Kind::Structure) {
            Err(error) if error.code() == E_INVALIDARG => (),
            found => return found,
        }
        let (start, bytes) = allocation(address, reserved).ok_or(E_INVALIDARG)?;
        let pool = Arc::new(Buffer {
            native: None,
            start,
            bytes,
            kind: Kind::Structure,
            targets: Mutex::default(),
            sizes: Mutex::default(),
            extents: Mutex::default(),
            mappings: self.mappings.clone(),
        });
        let mut index = lock(&self.index);
        // A pool left from a released allocation at this base is stale.
        if let Some(stale) = pools.insert(start, pool.clone())
            && let Some(entries) = index.get_mut(&(Kind::Structure, start))
        {
            entries.retain(|b| !Arc::ptr_eq(b, &stale));
        }
        index.entry((Kind::Structure, start)).or_default().push(pool.clone());
        drop(index);
        drop(pools);
        // The fixup table's unbacked ranges now include this allocation.
        lock(&self.mappings).dirty();
        note_pool(start, bytes);
        Ok(pool)
    }
}

fn note_pool(start: u64, bytes: u64) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 8 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "acceleration structures in guest memory (pool #{count}): allocation {start:#x}+{bytes:#x}, private storage per structure"
        ));
    }
}

/// How many instances to leave room for at the address of a scene of `count`.
///
/// A list records the host address of a scene's storage. The console's list
/// holds the title's address, so one recorded before a rebuild reads what was
/// built there by the time it runs. It can only do so here if the rebuild
/// writes the same storage. Scenes grow as a title streams in its world.
pub(crate) fn reserved_instances(count: u32) -> u32 {
    count
        .max(MIN_RESERVED / GROWTH)
        .saturating_mul(GROWTH)
        .clamp(count, D3D12_RAYTRACING_MAX_INSTANCES_PER_TOP_LEVEL_ACCELERATION_STRUCTURE.max(count))
}

const GROWTH: u32 = 4;
const MIN_RESERVED: u32 = 2048;

/// Bytes to allocate for a structure of `capacity` bytes with room for `reserve`.
fn storage_width(capacity: u64, reserve: u64) -> Option<u64> {
    capacity.max(reserve).checked_next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))
}

/// Lists recorded before the move still hold the old storage's address and
/// are refused once a list that writes the new storage was submitted.
fn note_moved_scene(address: u64, old: &ID3D12Resource, needed: u64, width: u64) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 16 || count.is_power_of_two() {
        // SAFETY: `old` is a live resource; the call only reads its description.
        let held = unsafe { old.GetDesc() }.Width;
        crate::diagnostics::log(&format!(
            "scene at {address:#x} outgrew its storage (#{count}): needs {needed:#x}, had {held:#x}, moved to {width:#x}"
        ));
    }
}

/// Private storage of at least `capacity` bytes for a structure written into
/// a guest-memory pool at `address`, where the title reserved `extent` bytes.
/// Storage too small for a rewrite is replaced. An extent never covers more
/// than the title reserved, so a live neighbour is never released.
///
/// The storage this takes from the structure at `address` and from the older
/// structures the new one covers is returned. Lists recorded earlier and
/// submitted later still use it, so the recording list keeps it alive, and
/// only that list's submission withdraws the older structures' addresses.
pub(super) fn target(
    device: &ID3D12Device,
    registry: &Buffers,
    pool: &Arc<Buffer>,
    address: u64,
    extent: u64,
    capacity: u64,
    reserve: u64,
    publish: bool,
) -> Result<(ID3D12Resource, u64, Vec<Released>)> {
    if pool.native.is_some() || extent == 0 || capacity == 0 {
        return Err(E_INVALIDARG.into());
    }
    registry.retired.reap();
    let mut evicted = Vec::new();
    let resource = {
        let mut targets = lock(&pool.targets);
        let mut extents = lock(&pool.extents);
        let reusable = targets
            .get(&address)
            .and_then(Clone::clone)
            // SAFETY: the resource is live; the call only reads its description.
            .filter(|existing| unsafe { existing.GetDesc() }.Width >= capacity);
        for other in overlapping(&extents, address, extent) {
            extents.remove(&other);
            if let Some(Some(old)) = targets.remove(&other) {
                evicted.push((other, old));
            }
        }
        let resource = match reusable {
            Some(existing) => existing,
            None => {
                let width = storage_width(capacity, reserve).ok_or(E_INVALIDARG)?;
                let (resource, width) = match rebuild::as_buffer(device, width) {
                    Ok(resource) => (resource, width),
                    // Room to grow is not worth refusing the build for.
                    Err(_) if reserve > capacity => {
                        let width = storage_width(capacity, 0).ok_or(E_INVALIDARG)?;
                        (rebuild::as_buffer(device, width)?, width)
                    }
                    Err(error) => return Err(error),
                };
                if let Some(Some(old)) = targets.insert(address, Some(resource.clone())) {
                    if reserve != 0 {
                        note_moved_scene(address, &old, capacity, width);
                    }
                    evicted.push((address, old));
                }
                note_storage(width.cast_signed());
                note_range("placed", address, &resource);
                resource
            }
        };
        extents.insert(address, extent);
        if publish {
            publish_locked(
                pool,
                address,
                // SAFETY: the resource is live; the call only reads its GPU address.
                unsafe { resource.GetGPUVirtualAddress() },
                Some(&resource),
            );
        }
        resource
    };
    if !evicted.is_empty() {
        let mut geometry = lock(&registry.geometry);
        for (guest, old) in &evicted {
            note_range("taken from", *guest, old);
            // SAFETY: the resource is live; the call only reads its GPU address.
            geometry.forget(pool, unsafe { old.GetGPUVirtualAddress() });
            // SAFETY: the resource is live; the call only reads its description.
            note_storage(-unsafe { old.GetDesc() }.Width.cast_signed());
        }
    }
    // SAFETY: the resource is live; the call only reads its GPU address.
    let native = unsafe { resource.GetGPUVirtualAddress() };
    let released = evicted
        .into_iter()
        .map(|(guest, storage)| Released {
            guest,
            // SAFETY: the resource is live; the call only reads its GPU address.
            native: unsafe { storage.GetGPUVirtualAddress() },
            storage,
        })
        .collect();
    Ok((resource, native, released))
}

/// Take the storage of the structure at `address` in a guest-memory pool, for
/// a write there that cannot run. As with `target`, the recording list keeps
/// the storage alive and its submission withdraws the address.
pub(super) fn withdraw(registry: &Buffers, address: u64) -> Option<Released> {
    let pool = registry.find(address, Kind::Structure).ok().filter(|pool| pool.native.is_none())?;
    let storage = {
        let mut targets = lock(&pool.targets);
        lock(&pool.extents).remove(&address);
        targets.remove(&address).flatten()?
    };
    // SAFETY: the resource is live; the call only reads its GPU address.
    let native = unsafe { storage.GetGPUVirtualAddress() };
    note_range("taken from", address, &storage);
    lock(&registry.geometry).forget(&pool, native);
    // SAFETY: the resource is live; the call only reads its description.
    note_storage(-unsafe { storage.GetDesc() }.Width.cast_signed());
    Some(Released { guest: address, native, storage })
}

/// With TUXBOX_TRACE_RAYTRACING=1, the host range of each structure's storage,
/// to match against a GPU page fault. Storage taken from a structure stays
/// alive until the lists that use it complete.
fn note_range(event: &str, guest: u64, storage: &ID3D12Resource) {
    static TRACE: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_TRACE_RAYTRACING").as_deref() == Ok("1"));
    if *TRACE {
        // SAFETY: the resource is live; the call only reads its GPU address.
        let start = unsafe { storage.GetGPUVirtualAddress() };
        // SAFETY: the resource is live; the call only reads its description.
        let end = start + unsafe { storage.GetDesc() }.Width;
        crate::diagnostics::log(&format!("AS storage {start:#x}..{end:#x} {event} {guest:#x}"));
    }
}

// Publish storage when a command writing it is recorded rather than when it
// is submitted. A scene can be submitted before the list that builds one of
// its structures, when that list waits for a title fence; its instances must
// still reach this storage, never the guest address.
fn publish_locked(pool: &Buffer, address: u64, native: u64, storage: Option<&ID3D12Resource>) {
    let mut mappings = lock(&pool.mappings);
    let addr_changed = mappings.addresses.insert(address, native) != Some(native);
    let res_changed = match storage {
        Some(resource) => {
            let changed = mappings.resources.get(&address) != Some(resource);
            if changed {
                mappings.resources.insert(address, resource.clone());
            }
            changed
        }
        None => mappings.resources.remove(&address).is_some(),
    };
    if addr_changed || res_changed {
        mappings.dirty();
    }
}

impl Buffers {
    /// Publish the storage a recorded build chose for `address` in a title's
    /// own memory. Other pools publish at submission.
    pub(super) fn publish_built(&self, address: u64) {
        let Ok(pool) = self.find(address, Kind::Structure) else { return };
        if pool.native.is_some() {
            return;
        }
        let storage = lock(&pool.targets).get(&address).and_then(Clone::clone);
        if let Some(storage) = storage {
            publish_locked(
                &pool,
                address,
                // SAFETY: the resource is live; the call only reads its GPU address.
                unsafe { storage.GetGPUVirtualAddress() },
                Some(&storage),
            );
        }
    }

    /// A build at `address` in a title's own memory was refused. Publish no
    /// structure there: instances that name it become inactive instead of
    /// reaching storage nothing was built into, or the guest address. The
    /// storage goes as with `withdraw`: a copy or an update of the structure,
    /// or a query of its size, would read it as one that was built.
    pub(super) fn publish_refused(&self, address: u64, reason: &str) -> Option<Released> {
        let pool = self.structure_pool(address).ok().filter(|pool| pool.native.is_none())?;
        publish_locked(&pool, address, 0, None);
        let released = withdraw(self, address);
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 16 || count.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "acceleration structure build at {address:#x} refused ({reason}, #{count}); scene instances that use it are inactive"
            ));
        }
        released
    }
}

/// Total private storage held for guest-memory structures, logged as it grows.
fn note_storage(change: i64) {
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static REPORTED: AtomicU64 = AtomicU64::new(0);
    let total = if change >= 0 {
        TOTAL.fetch_add(change.cast_unsigned(), Ordering::Relaxed) + change.cast_unsigned()
    } else {
        TOTAL.fetch_sub(change.unsigned_abs(), Ordering::Relaxed) - change.unsigned_abs()
    };
    let mib = total >> 20;
    let step = mib.checked_ilog2().map_or(0, |bit| 1u64 << bit);
    if step != 0 && REPORTED.fetch_max(step, Ordering::Relaxed) < step {
        crate::diagnostics::log(&format!("acceleration structures in guest memory hold {mib} MiB of private storage"));
    }
}

#[cfg(test)]
#[path = "../../tests/device/blas/guest_memory.rs"]
mod tests;
