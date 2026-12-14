//! A writable Xbox descriptor arena can exceed the shader-visible heap limit.
//! Store all native descriptors in CPU heaps and materialize bounded root
//! tables in a shader-visible heap when the command list references them.
mod authored;
mod detached;
mod leases;
mod lookup;
mod spans;
mod staging;
pub(crate) use leases::DescriptorLeases;
pub(crate) use leases::PendingSubmissions;
use spans::FreeSpans;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Result;

use super::title_memory::GuestMemory;
mod history;
mod index_map;
mod lock_stats;
mod strides;
pub(crate) use index_map::index_map;

#[derive(Default)]
pub(crate) struct Registry {
    // Read on every descriptor copy by every recording thread; written only
    // when a heap comes or goes.
    arenas: RwLock<BTreeMap<usize, Weak<Arena>>>,
    count: std::sync::atomic::AtomicUsize,
    next_version: AtomicU64,
    identity_map: Mutex<Option<ID3D12Resource>>,
    // Views the API replaced in inline arenas (see `history`), made with the
    // first such arena. `None` if its heap could not be created.
    history: std::sync::OnceLock<Option<history::History>>,
}
impl Registry {
    pub(crate) fn find(&self, address: usize) -> Option<Arc<Arena>> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let entries = self.arenas.read().unwrap_or_else(|e| e.into_inner());
        let arena = entries.range(..=address).next_back()?.1.upgrade()?;
        (address - arena.base() < arena.count as usize * arena.guest_stride()).then_some(arena)
    }
    pub(super) fn copy_source(&self, handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let Some(arena) = self.find(handle.ptr) else {
            return handle;
        };
        if arena.inline
            && (handle.ptr - arena.base()).is_multiple_of(arena.guest_stride())
            && let Some(source) = arena.resolve_inline(arena.inline_record(handle.ptr))
        {
            return source;
        }
        arena.cpu(handle.ptr)
    }

    /// Copy from the host handle `copy_source` finds for `handle`, which
    /// cannot be replaced until `copy` returns (`Arena::copy_record`).
    pub(super) fn with_copy_source<R>(
        &self,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
        copy: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> R,
    ) -> R {
        let Some(arena) = self.find(handle.ptr) else {
            return copy(handle);
        };
        let mut copy = Some(copy);
        if arena.inline && (handle.ptr - arena.base()).is_multiple_of(arena.guest_stride()) {
            let mut copied = None;
            let record = arena.inline_record(handle.ptr);
            arena.copy_record(record, |from| copied = copy.take().map(|copy| copy(from)));
            if let Some(copied) = copied {
                return copied;
            }
        }
        (copy.take().expect("not called above"))(arena.cpu(handle.ptr))
    }
}

// Only the opaque record lives in guest-writable memory. The host descriptor
// stays in a CPU-only heap and is never edited by the guest's 32-byte copies.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct InlineDescriptor {
    source: usize,
    version: u64,
    reserved: [u64; 2],
}
pub(super) const INLINE_BYTES: usize = size_of::<InlineDescriptor>();
/// A full shader-visible heap evicts until this share of it is free again.
const EVICTION_RESERVE_FRACTION: u32 = 16;

/// Fence completion oracle used for non-blocking retirement of in-flight batches.
#[derive(Clone)]
pub(crate) enum RetireFence {
    Native(ID3D12Fence),
    #[cfg(test)]
    Mock(Arc<AtomicU64>),
}

impl RetireFence {
    fn completed_value(&self) -> u64 {
        match self {
            // SAFETY: the fence is live; the call only reads its value.
            Self::Native(fence) => unsafe { fence.GetCompletedValue() },
            #[cfg(test)]
            Self::Mock(value) => value.load(Ordering::Acquire),
        }
    }
}

struct TableEntry {
    id: u64,
    slot: u32,
    // Shared with `Arena::pins`, so submission can pin and unpin a table
    // without taking the `tables` lock that eviction holds.
    pins: Arc<AtomicU32>,
    direct_pinned: bool,
    /// This table's time in `Tables::lru`, changed only under the write lock.
    last_used: u64,
    /// Its latest use, which a lookup under the read lock moves forward. The
    /// LRU set catches up when eviction reaches the table (`evict_until`).
    used: AtomicU64,
}

impl TableEntry {
    fn pinned(&self) -> bool {
        self.pins.load(Ordering::Acquire) != 0
    }
}

fn unpin(pins: &AtomicU32) {
    let previous = pins.try_update(Ordering::AcqRel, Ordering::Acquire, |n| Some(n.saturating_sub(1)));
    debug_assert!(previous.is_ok_and(|n| n > 0));
}

struct InFlightBatch {
    fence: RetireFence,
    value: u64,
    pins: Vec<Arc<AtomicU32>>,
}

/// The bytes between two views of a visible heap of `descriptors`, whose
/// tracked range is `bytes` long. A paged heap can have a descriptor more than
/// its range, the null view, so its arena says.
pub(crate) fn view_stride(bytes: usize, descriptors: u32, arena: Option<&Arena>) -> usize {
    arena.map_or(bytes / descriptors.max(1) as usize, |arena| arena.stride)
}

/// Displaced host view metadata collected under `tables` and dropped after releasing the lock.
#[derive(Default)]
struct RetiredViews {
    imported: Vec<super::views::DescriptorBacking>,
    placed: Vec<super::placement::PlacedView>,
    scenes: Vec<super::blas::SceneView>,
}

#[derive(Default)]
struct Tables {
    used: u32,
    free: FreeSpans,
    ranges: BTreeMap<(u32, u32), TableEntry>,
    // No range in `ranges` is longer than this, so one that overlaps a slot
    // starts at most this far before it.
    longest: u32,
    // Every resident table by (last use, key): eviction takes the oldest
    // unpinned one without scanning all of them.
    lru: BTreeSet<(u64, (u32, u32))>,
    by_id: HashMap<u64, (u32, u32)>,
    next_id: u64,
    // Atomic so that a lookup under the read lock can take a use time.
    tick: AtomicU64,
    direct: index_map::Direct,
    resident_records: BTreeMap<usize, InlineDescriptor>,
}

/// Tables evicted and entries visited by one allocation, for the slow-path log.
#[derive(Default)]
struct EvictionCost {
    evicted: u32,
    visited: u32,
}

impl Tables {
    /// The tables of a new heap. With `keep_first` slot 0 is never given out
    /// (the free spans only ever hold slots that were allocated), so it keeps
    /// the null view `Arena::create` writes there.
    fn starting(keep_first: bool) -> Self {
        Self { used: u32::from(keep_first), ..Self::default() }
    }

    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn alloc_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// Non-blocking scan across all queued submissions (queues share an arena
    /// and can retire out of order).
    fn retire_completed(&self, arena: &Arena) {
        arena.retire_completed();
    }

    /// Insert a new resident table.
    fn insert_entry(&mut self, arena: &Arena, key: (u32, u32), entry: TableEntry) {
        arena.pins.lock().unwrap_or_else(|e| e.into_inner()).insert(entry.id, entry.pins.clone());
        self.by_id.insert(entry.id, key);
        self.lru.insert((entry.last_used, key));
        self.longest = self.longest.max(key.1);
        self.ranges.insert(key, entry);
    }

    /// Record a use of a resident table.
    fn touch(&mut self, key: (u32, u32), tick: u64) {
        if let Some(entry) = self.ranges.get_mut(&key) {
            self.lru.remove(&(entry.last_used, key));
            entry.last_used = tick;
            entry.used.store(tick, Ordering::Relaxed);
            self.lru.insert((tick, key));
        }
    }

    /// Remove a resident table from every index.
    fn remove_entry(&mut self, arena: &Arena, key: (u32, u32)) -> Option<TableEntry> {
        let entry = self.ranges.remove(&key)?;
        self.lru.remove(&(entry.last_used, key));
        self.by_id.remove(&entry.id);
        arena.pins.lock().unwrap_or_else(|e| e.into_inner()).remove(&entry.id);
        Some(entry)
    }

    fn try_alloc_contiguous(&mut self, limit: u32, length: u32) -> Option<u32> {
        if let Some(slot) = self.free.alloc(length) {
            return Some(slot);
        }
        let end = self.used.checked_add(length).filter(|&end| end <= limit)?;
        let slot = self.used;
        self.used = end;
        Some(slot)
    }

    /// Slots free for new tables: released spans plus the never-used tail.
    fn room(&self, arena: &Arena) -> u32 {
        self.free.free_slots().saturating_add(arena.limit.saturating_sub(self.used))
    }

    fn allocate_contiguous(&mut self, arena: &Arena, length: u32, retired: &mut RetiredViews) -> Result<u32> {
        if let Some(slot) = self.try_alloc_contiguous(arena.limit, length) {
            return Ok(slot);
        }
        self.retire_completed(arena);
        if let Some(slot) = self.try_alloc_contiguous(arena.limit, length) {
            return Ok(slot);
        }
        let started = Instant::now();
        let mut cost = EvictionCost::default();
        // The oldest tables are often still pinned by work the GPU has not
        // finished, and every eviction pass walks past them first. Evicting just
        // enough for this table made each of the next allocations repeat that
        // walk; leaving a reserve free lets one walk serve many tables.
        let reserve = (arena.limit / EVICTION_RESERVE_FRACTION).max(length);
        let result = self
            .evict_until(arena, retired, &mut cost, |tables| {
                (tables.room(arena) >= reserve).then(|| tables.try_alloc_contiguous(arena.limit, length)).flatten()
            })
            .or_else(|| self.try_alloc_contiguous(arena.limit, length));
        self.log_slow_eviction("table", length, started.elapsed(), &cost);
        if result.is_none() {
            self.log_exhausted(arena, length);
        }
        result.ok_or_else(|| E_OUTOFMEMORY.into())
    }

    /// Evict tables from the oldest use until `done` succeeds. Pinned tables
    /// are skipped in one pass over the use order, so a request that needs
    /// many evictions does not rescan the tables it already passed.
    /// The pass clears the view tracking of every table it evicted at once,
    /// before it returns and so before anything writes the freed slots.
    fn evict_until<T>(
        &mut self,
        arena: &Arena,
        retired: &mut RetiredViews,
        cost: &mut EvictionCost,
        done: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<T> {
        let mut freed = Vec::new();
        let found = self.evict_oldest(arena, cost, &mut freed, done);
        arena.clear_host_tracking_spans(&freed, retired);
        found
    }

    /// `evict_until`'s walk, which leaves the evicted slots' view tracking
    /// in `freed`.
    fn evict_oldest<T>(
        &mut self,
        arena: &Arena,
        cost: &mut EvictionCost,
        freed: &mut Vec<(u32, u32)>,
        mut done: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<T> {
        let mut cursor: Option<(u64, (u32, u32))> = None;
        loop {
            let next = match cursor {
                None => self.lru.iter().next().copied(),
                Some(after) => {
                    self.lru.range((std::ops::Bound::Excluded(after), std::ops::Bound::Unbounded)).next().copied()
                }
            };
            let (used, key) = next?;
            cost.visited += 1;
            let entry = &self.ranges[&key];
            // Used under the read lock since it was queued: it goes back in
            // its place, and this pass meets it again only if it gets there.
            let latest = entry.used.load(Ordering::Relaxed);
            if latest > used {
                self.touch(key, latest);
                cursor = Some((used, key));
                continue;
            }
            if entry.pinned() || entry.direct_pinned {
                cursor = Some((used, key));
                continue;
            }
            cost.evicted += 1;
            let victim = self.remove_entry(arena, key).expect("victim key exists");
            self.release_untracked(arena, victim.slot, key.1);
            freed.push((victim.slot, key.1));
            if let Some(value) = done(self) {
                return Some(value);
            }
            cursor = Some((used, key));
        }
    }

    /// Return an evicted table's shader-visible slots to the free spans.
    fn release_slots(&mut self, arena: &Arena, slot: u32, len: u32, retired: &mut RetiredViews) {
        self.release_untracked(arena, slot, len);
        arena.clear_host_tracking(slot, len, retired);
    }

    /// `release_slots` but for the slots' view tracking, which the caller clears.
    fn release_untracked(&mut self, arena: &Arena, slot: u32, len: u32) {
        if arena.inline && !self.resident_records.is_empty() {
            let start = slot as usize;
            let end = start + len as usize;
            self.resident_records.extract_if(start..end, |_, _| true).for_each(drop);
        }
        self.free.free(slot, len, &mut self.used);
    }

    /// With diagnostic logging, report an allocation whose evictions were costly.
    fn log_slow_eviction(&self, what: &str, needed: u32, elapsed: Duration, cost: &EvictionCost) {
        if cost.evicted <= 64 && elapsed < Duration::from_millis(20) {
            return;
        }
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "descriptor {what} eviction (#{n}): needed={needed} evicted={} visited={} tables={} largest_span={} took {:.1} ms",
                cost.evicted,
                cost.visited,
                self.ranges.len(),
                self.free.largest_span(),
                elapsed.as_secs_f64() * 1000.0,
            ));
        }
    }

    fn ensure_direct_capacity(&mut self, arena: &Arena, needed: u32, retired: &mut RetiredViews) -> Result<()> {
        let has_space = |tables: &Self| {
            u64::from(tables.free.free_slots()) + u64::from(arena.limit.saturating_sub(tables.used))
                >= u64::from(needed)
        };
        if has_space(self) {
            return Ok(());
        }
        self.retire_completed(arena);
        if has_space(self) {
            return Ok(());
        }
        let started = Instant::now();
        let mut cost = EvictionCost::default();
        let result = self.evict_until(arena, retired, &mut cost, |tables| has_space(tables).then_some(()));
        self.log_slow_eviction("index map", needed, started.elapsed(), &cost);
        if result.is_none() {
            self.log_exhausted(arena, needed);
            return Err(E_OUTOFMEMORY.into());
        }
        Ok(())
    }

    fn log_exhausted(&self, arena: &Arena, needed: u32) {
        let limit = arena.limit;
        let pinned = self.ranges.values().filter(|entry| entry.pinned()).count();
        let direct_pinned = self.ranges.values().filter(|entry| entry.direct_pinned).count();
        let free_slots = self.free.free_slots();
        let largest_span = self.free.largest_span();
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "descriptor arena exhausted: used={} limit={} tables={} pinned={} direct_pinned={} in_flight_batches={} free_slots={} largest_span={} needed={}",
                self.used,
                limit,
                self.ranges.len(),
                pinned,
                direct_pinned,
                arena.in_flight.lock().unwrap_or_else(|e| e.into_inner()).len(),
                free_slots,
                largest_span,
                needed
            ));
        }
    }
}

/// The most views the host takes in one shader-visible heap.
pub(super) fn most_visible_views(device: &ID3D12Device) -> u32 {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: the feature data is a local of the size passed.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut options).cast(),
            u32::try_from(size_of_val(&options)).expect("a small record"),
        )
    }
    .map_or(1_000_000, |_| options.MaxViewDescriptorHeapSize.max(1_000_000))
}

// What each map knows about the views in one CPU heap, forgotten with it.
struct ChunkViews {
    imported: super::placement::DescriptorRange<super::views::DescriptorBacking>,
    placed: super::placement::DescriptorRange<super::placement::PlacedView>,
    scenes: super::placement::DescriptorRange<super::blas::SceneView>,
    _strides: super::placement::DescriptorRange<u32>,
}

impl ChunkViews {
    fn new(owner: &super::Device, heap: &ID3D12DescriptorHeap, desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> Option<Self> {
        let device = &owner.native;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        Some(Self {
            imported: owner.state.imported_views.heap(device, heap, desc, kind)?,
            placed: owner.state.placements.views.heap(device, heap, desc, kind)?,
            scenes: owner.state.blas.views.heap(device, heap, desc, kind)?,
            _strides: owner.state.view_strides.heap(device, heap, desc, kind)?,
        })
    }
}

struct NativeArena {
    _memory: GuestMemory,
    // The maps are shared by every chunk; the first chunk's ranges reach them.
    imported: super::placement::DescriptorRange<super::views::DescriptorBacking>,
    placed: super::placement::DescriptorRange<super::placement::PlacedView>,
    scenes: super::placement::DescriptorRange<super::blas::SceneView>,
    _strides: super::placement::DescriptorRange<u32>,
    _later_chunks: Vec<ChunkViews>,
    _staging: Vec<ID3D12DescriptorHeap>,
    visible: ID3D12DescriptorHeap,
    device: ID3D12Device,
    visible_cpu_start: usize,
    visible_gpu_start: u64,
    staging: staging::Chunks,
}

pub(crate) struct Arena {
    base_address: usize,
    native: Option<NativeArena>,
    registry: Arc<Registry>,
    stride: usize,
    count: u32,
    // Visible slots for tables and indices. A shader-visible heap keeps its
    // first slot a null view, and has one more, which holds a null view for
    // indices without a slot.
    limit: u32,
    inline: bool,
    authored: authored::Authored,
    // Guest ranges can overlap. Keep stable slots for every table that has
    // been referenced; a CPU descriptor update is published to each alias.
    tables: RwLock<Tables>,
    strides: Mutex<strides::Strides>,
    // Submissions add and retire batches here without the `tables` lock, so
    // ExecuteCommandLists never waits for a table allocation's evictions.
    in_flight: Mutex<VecDeque<InFlightBatch>>,
    // Pin counts of resident tables by id, shared with their entries.
    pins: Mutex<HashMap<u64, Arc<AtomicU32>>>,
}

impl Drop for Arena {
    fn drop(&mut self) {
        let mut entries = self.registry.arenas.write().unwrap_or_else(|e| e.into_inner());
        if entries.get(&self.base()).is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self)) {
            entries.remove(&self.base());
            self.registry.count.store(entries.len(), Ordering::Release);
        }
    }
}

/// Concurrent recording threads often need the same table or view map
/// for only one lookup. Give its owner a short chance to finish before
/// parking. A heap walk can take much longer, so bound the retries.
pub(super) fn descriptor_lock<G>(
    mut attempt: impl FnMut() -> std::sync::TryLockResult<G>,
    wait: impl FnOnce() -> std::sync::LockResult<G>,
) -> G {
    for shift in 0..6 {
        match attempt() {
            Ok(guard) => return guard,
            Err(std::sync::TryLockError::Poisoned(error)) => return error.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        for _ in 0..1 << shift {
            std::hint::spin_loop();
        }
    }
    wait().unwrap_or_else(|error| error.into_inner())
}

impl Arena {
    /// The tables for a lookup that changes none of them.
    #[track_caller]
    fn tables(&self) -> lock_stats::Timed<RwLockReadGuard<'_, Tables>> {
        let at = std::panic::Location::caller();
        let asked = lock_stats::stamp();
        let guard = descriptor_lock(|| self.tables.try_read(), || self.tables.read());
        lock_stats::Timed::new(guard, asked, at, false)
    }

    /// The tables for an allocation, eviction or write.
    #[track_caller]
    fn tables_mut(&self) -> lock_stats::Timed<RwLockWriteGuard<'_, Tables>> {
        let at = std::panic::Location::caller();
        let asked = lock_stats::stamp();
        let guard = descriptor_lock(|| self.tables.try_write(), || self.tables.write());
        lock_stats::Timed::new(guard, asked, at, true)
    }

    pub(super) fn create(owner: &super::Device, desc: &D3D12_DESCRIPTOR_HEAP_DESC, limit: u32) -> Result<Arc<Self>> {
        let registry = &owner.state.descriptor_arenas;
        let device = &owner.native;
        let cpu = D3D12_DESCRIPTOR_HEAP_DESC { Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, ..*desc };
        let shader_visible = desc.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        // A shader-visible arena keeps slot 0 (`Tables::starting`) on top of the
        // slots asked for; a heap of the host's largest size gives up a slot for
        // it and one for the null view.
        let limit = if shader_visible { limit.saturating_add(1).min(most_visible_views(device) - 1) } else { limit };
        let gpu = D3D12_DESCRIPTOR_HEAP_DESC { NumDescriptors: limit + 1, ..*desc };
        let most = super::host_profile::cpu_view_heap();
        // Only a shader-visible arena keeps a separate visible heap; otherwise
        // the CPU heap is the one the guest's handles must reach in one piece.
        let (chunk, staging) = staging::create_chunks(desc.NumDescriptors, shader_visible, |count| {
            if most.is_some_and(|most| count > most) {
                return Err(E_OUTOFMEMORY.into());
            }
            let chunk = D3D12_DESCRIPTOR_HEAP_DESC { NumDescriptors: count, ..cpu };
            // SAFETY: `device` is live, and the description is a local.
            unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&chunk) }
        })?;
        if staging.len() > 1 {
            crate::diagnostics::log(&format!(
                "descriptor arena: host refused one {}-descriptor CPU heap; using {} of {chunk}",
                desc.NumDescriptors,
                staging.len()
            ));
        }
        let visible = if shader_visible {
            // SAFETY: `device` is live, and the description is a local.
            unsafe { device.CreateDescriptorHeap(&gpu)? }
        } else {
            staging[0].clone()
        };
        // SAFETY: the device is live; the call only reads a constant.
        let stride = unsafe { device.GetDescriptorHandleIncrementSize(desc.Type) } as usize;
        let inline = owner.state.device11_queue && stride >= INLINE_BYTES && stride.is_multiple_of(INLINE_BYTES);
        let guest_stride = if inline { INLINE_BYTES } else { stride };
        if inline {
            registry.history.get_or_init(|| history::History::new(owner).ok());
        }
        let bytes = guest_stride.checked_mul(desc.NumDescriptors as usize).ok_or(E_OUTOFMEMORY)?;
        let memory = GuestMemory::allocate(bytes, 0x0480_0004)?;
        let base_address = memory.address;
        // The title's allocator need not clear what it returns. A slot nobody
        // has written must read as no descriptor: leftover bytes there are
        // neither an authored record nor an empty one, and a table that spans
        // such a slot would be refused whole.
        // SAFETY: the allocation above is `bytes` long and owned by this arena.
        unsafe { core::ptr::write_bytes(base_address as *mut u8, 0, bytes) };
        // SAFETY: the heap is live; the call only reads its start.
        let visible_cpu_start = unsafe { visible.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let visible_gpu_start = if desc.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE {
            // SAFETY: the heap is live; the call only reads its start.
            unsafe { visible.GetGPUDescriptorHandleForHeapStart() }.ptr
        } else {
            0
        };
        let starts = staging
            .iter()
            // SAFETY: the heap is live; the call only reads its start.
            .map(|heap| unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr)
            .collect();
        let mut views = staging
            .iter()
            .enumerate()
            .map(|(index, heap)| {
                let held = chunk
                    .min(desc.NumDescriptors - u32::try_from(index).expect("a heap index of a 32-bit count") * chunk);
                ChunkViews::new(owner, heap, &D3D12_DESCRIPTOR_HEAP_DESC { NumDescriptors: held, ..cpu })
                    .ok_or(E_INVALIDARG)
            })
            .collect::<core::result::Result<Vec<_>, _>>()?
            .into_iter();
        let first = views.next().ok_or(E_INVALIDARG)?;
        let arena = Arc::new(Self {
            base_address,
            native: Some(NativeArena {
                _memory: memory,
                imported: first.imported,
                placed: first.placed,
                scenes: first.scenes,
                _strides: first._strides,
                _later_chunks: views.collect(),
                _staging: staging,
                visible,
                device: device.clone(),
                visible_cpu_start,
                visible_gpu_start,
                staging: staging::Chunks { starts, chunk },
            }),
            registry: registry.clone(),
            stride,
            count: desc.NumDescriptors,
            limit,
            inline,
            authored: authored::Authored::default(),
            // A translated program reads slot 0 for a heap index at or past the
            // index map's count (`tb_heap_index`), and a root table whose base
            // was never set starts there too. Keep it a null view, so such a
            // read finds nothing rather than whatever table or index took it.
            tables: RwLock::new(Tables::starting(shader_visible)),
            strides: Mutex::default(),
            in_flight: Mutex::default(),
            pins: Mutex::default(),
        });
        if shader_visible {
            let null = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: visible_cpu_start + limit as usize * stride };
            arena.null_view(null, &mut RetiredViews::default());
            let first = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: visible_cpu_start };
            arena.null_view(first, &mut RetiredViews::default());
        }
        let mut entries = registry.arenas.write().unwrap_or_else(|e| e.into_inner());
        entries.insert(arena.base(), Arc::downgrade(&arena));
        registry.count.store(entries.len(), Ordering::Release);
        Ok(arena)
    }

    pub(crate) fn slot_count(&self) -> u32 {
        self.count
    }

    /// The slots of the visible heap that can hold a view, the kept slot 0 included.
    pub(crate) fn visible_slots(&self) -> u32 {
        self.limit
    }

    pub(crate) fn guest_stride(&self) -> usize {
        if self.inline { INLINE_BYTES } else { self.stride }
    }

    pub(crate) fn base(&self) -> usize {
        self.base_address
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        address
            .checked_sub(self.base() as u64)
            .is_some_and(|offset| offset < u64::from(self.count) * self.guest_stride() as u64)
    }

    pub(crate) fn visible(&self) -> &ID3D12DescriptorHeap {
        &self.native.as_ref().expect("native descriptor arena").visible
    }

    pub(crate) fn cpu(&self, address: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = (address - self.base()) / self.guest_stride();
        let ptr = match &self.native {
            Some(native) => native.staging.handle(u32::try_from(slot).expect("a slot of a 32-bit heap"), self.stride),
            None => 0x3000_0000 + slot * self.stride,
        };
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr }
    }

    /// The native handle of the view the title holds at `address` in this
    /// arena: where the view was created, wherever the title copied it since.
    pub(crate) fn view(&self, address: usize) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if !self.contains(address as u64) || !(address - self.base()).is_multiple_of(self.guest_stride()) {
            return None;
        }
        if self.inline { self.resolve_inline(self.inline_record(address)) } else { Some(self.cpu(address)) }
    }

    fn inline_record(&self, address: usize) -> InlineDescriptor {
        // The arena owns this committed memory. Bounds are checked by callers
        // for the whole record, and the title synchronizes descriptor writes.
        // SAFETY: callers pass a slot of this arena (`find`, stride-aligned), and each slot holds a whole
        // record (`inline` needs `stride >= INLINE_BYTES`) in the arena's committed memory; the read is
        // unaligned.
        unsafe { (address as *const InlineDescriptor).read_unaligned() }
    }

    pub(super) fn author(&self, address: usize, count: u32) {
        let guest_stride = self.guest_stride();
        if !self.inline
            || !self.contains(address as u64)
            || !(address - self.base()).is_multiple_of(guest_stride)
            || count as usize > self.count as usize - (address - self.base()) / guest_stride
        {
            return;
        }
        for slot in 0..count as usize {
            let source = address + slot * guest_stride;
            let mut versions = self.authored.slot(source);
            let version = self.registry.next_version.fetch_add(1, Ordering::Relaxed) + 1;
            versions.insert(source, version);
            let record = InlineDescriptor { source, version, reserved: [0; 2] };
            // The caller validated the destination span through the heap API.
            // SAFETY: the checks above put each slot inside this arena's committed memory, and each slot
            // holds a whole record; the write is unaligned.
            unsafe { (source as *mut InlineDescriptor).write_unaligned(record) };
        }
    }

    fn resolve_inline(&self, record: InlineDescriptor) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if record.source == 0 || record.version == 0 {
            return None;
        }
        let source = self.registry.find(record.source)?;
        let versions = source.authored.slot(record.source);
        if versions.get(&record.source) == Some(&record.version) {
            return Some(source.cpu(record.source));
        }
        drop(versions);
        // A copy of a view the API has replaced since.
        self.registry.history.get()?.as_ref()?.find(record.source, record.version)
    }

    /// Copy the view `record` names with `copy`, which cannot be replaced
    /// until the copy returns. `preserve` takes the slot's version lock
    /// before the slot is written, and the history keeps its entry locked
    /// while it is copied from. False when the record names no view, or none
    /// any more.
    fn copy_record(&self, record: InlineDescriptor, copy: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE)) -> bool {
        if record.source == 0 || record.version == 0 {
            return false;
        }
        let Some(source) = self.registry.find(record.source) else {
            return false;
        };
        {
            let versions = source.authored.slot(record.source);
            if versions.get(&record.source) == Some(&record.version) {
                copy(source.cpu(record.source));
                return true;
            }
        }
        // A copy of a view the API has replaced since.
        self.registry
            .history
            .get()
            .and_then(Option::as_ref)
            .is_some_and(|history| history.copy_kept(record.source, record.version, copy))
    }

    fn copy_native_view(
        &self,
        to: D3D12_CPU_DESCRIPTOR_HANDLE,
        from: D3D12_CPU_DESCRIPTOR_HANDLE,
        retired: &mut RetiredViews,
    ) {
        let Some(native) = &self.native else {
            return;
        };
        let stride = self.stride;
        retired.imported.extend(native.imported.copy_to_deferred(stride, to.ptr, from.ptr, 1));
        retired.placed.extend(native.placed.copy_to_deferred(stride, to.ptr, from.ptr, 1));
        retired.scenes.extend(native.scenes.copy_to_deferred(stride, to.ptr, from.ptr, 1));
        self.write_view(native, to, from);
    }

    fn write_view(&self, native: &NativeArena, to: D3D12_CPU_DESCRIPTOR_HANDLE, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        crate::diagnostics::display::copy_texture_views(to.ptr, from.ptr, 1, self.stride);
        // SAFETY: `to` is a slot of this arena's live visible heap, and `from` a live descriptor its caller
        // found.
        unsafe { native.device.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    // An empty record has no resource. Use a valid null SRV rather than
    // copying an uninitialized host descriptor.
    fn null_view(&self, to: D3D12_CPU_DESCRIPTOR_HANDLE, retired: &mut RetiredViews) {
        let Some(native) = &self.native else {
            return;
        };
        retired.imported.extend(native.imported.clear_deferred(self.stride, to.ptr, 1));
        retired.placed.extend(native.placed.clear_deferred(self.stride, to.ptr, 1));
        retired.scenes.extend(native.scenes.clear_deferred(self.stride, to.ptr, 1));
        Self::write_null(native, to);
    }

    fn write_null(native: &NativeArena, to: D3D12_CPU_DESCRIPTOR_HANDLE) {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        let null = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        crate::diagnostics::display::texture_view(to.ptr, None, None);
        // SAFETY: `to` is a slot of this arena's live visible heap, and `null` a local view description.
        unsafe { native.device.CreateShaderResourceView(None, Some(&null), to) };
    }

    fn copy(&self, src: u32, dst: u32, count: u32, retired: &mut RetiredViews) {
        let Some(native) = &self.native else {
            return;
        };
        // The visible heap is one piece; the CPU heaps may not be.
        for (slot, length) in native.staging.runs(src, count) {
            self.copy_run(native, slot, dst + (slot - src), length, retired);
        }
    }

    fn copy_run(&self, native: &NativeArena, src: u32, dst: u32, count: u32, retired: &mut RetiredViews) {
        let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: native.staging.handle(src, self.stride) };
        let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: native.visible_cpu_start + dst as usize * self.stride };
        retired.imported.extend(native.imported.copy_to_deferred(self.stride, to.ptr, from.ptr, count));
        retired.placed.extend(native.placed.copy_to_deferred(self.stride, to.ptr, from.ptr, count));
        retired.scenes.extend(native.scenes.copy_to_deferred(self.stride, to.ptr, from.ptr, count));
        crate::diagnostics::display::copy_texture_views(to.ptr, from.ptr, count, self.stride);
        // SAFETY: `from` is a run of this arena's staging heaps and `to` the same run of its visible heap
        // (`staging.runs` keeps a run in one piece), both live while the arena is.
        unsafe { native.device.CopyDescriptorsSimple(count, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// `clear_host_tracking` for many `(slot, count)` spans, each map once.
    fn clear_host_tracking_spans(&self, spans: &[(u32, u32)], retired: &mut RetiredViews) {
        let Some(native) = &self.native else {
            return;
        };
        if spans.is_empty() {
            return;
        }
        let handles = || -> Vec<(usize, u32)> {
            spans.iter().map(|&(slot, count)| (native.visible_cpu_start + slot as usize * self.stride, count)).collect()
        };
        retired.imported.extend(native.imported.clear_spans_deferred(self.stride, &mut handles()));
        retired.placed.extend(native.placed.clear_spans_deferred(self.stride, &mut handles()));
        retired.scenes.extend(native.scenes.clear_spans_deferred(self.stride, &mut handles()));
        if crate::diagnostics::display::trace_views() {
            for &(slot, count) in spans {
                let dst = native.visible_cpu_start + slot as usize * self.stride;
                for i in 0..count as usize {
                    crate::diagnostics::display::texture_view(dst + i * self.stride, None, None);
                }
            }
        }
    }

    fn clear_host_tracking(&self, slot: u32, count: u32, retired: &mut RetiredViews) {
        let Some(native) = &self.native else {
            return;
        };
        let dst = native.visible_cpu_start + slot as usize * self.stride;
        retired.imported.extend(native.imported.clear_deferred(self.stride, dst, count));
        retired.placed.extend(native.placed.clear_deferred(self.stride, dst, count));
        retired.scenes.extend(native.scenes.clear_deferred(self.stride, dst, count));
        if crate::diagnostics::display::trace_views() {
            for i in 0..count as usize {
                crate::diagnostics::display::texture_view(dst + i * self.stride, None, None);
            }
        }
    }

    fn pin_ids(&self, ids: &[u64]) {
        let pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        for &id in ids {
            if let Some(count) = pins.get(&id) {
                count.fetch_add(1, Ordering::AcqRel);
            } else {
                debug_assert!(false, "pin_ids called for non-resident table id {id}");
            }
        }
    }

    fn unpin_ids(&self, ids: impl IntoIterator<Item = u64>) {
        let pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        for id in ids {
            if let Some(count) = pins.get(&id) {
                unpin(count);
            } else {
                debug_assert!(false, "unpin_ids called for unknown table id {id}");
            }
        }
    }

    /// Release the pins of every batch whose fence has completed. Takes only
    /// the in-flight lock: the pins are shared with the resident entries.
    fn retire_completed(&self) {
        let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < in_flight.len() {
            let completed = in_flight[i].fence.completed_value();
            if completed != u64::MAX && completed >= in_flight[i].value {
                let batch = in_flight.swap_remove_back(i).expect("in-flight index valid");
                for pins in &batch.pins {
                    unpin(pins);
                }
            } else {
                i += 1;
            }
        }
    }

    fn push_in_flight(&self, fence: RetireFence, value: u64, ids: Vec<u64>) {
        // The submitted tables are pinned, so every id is resident.
        let pins: Vec<_> = {
            let pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
            ids.iter().filter_map(|id| pins.get(id).cloned()).collect()
        };
        debug_assert_eq!(pins.len(), ids.len());
        self.retire_completed();
        self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).push_back(InFlightBatch { fence, value, pins });
    }

    pub(crate) fn publish(&self, address: usize, count: u32) {
        let first = u32::try_from((address - self.base()) / self.guest_stride()).expect("a slot of a 32-bit heap");
        let end = first.saturating_add(count);
        if end > self.count || count == 0 {
            return;
        }
        if self.publish_present(first..end) {
            return;
        }
        let mut retired = RetiredViews::default();
        {
            let mut tables = self.tables_mut();
            let tables = &mut *tables;
            if tables.direct.is_resident() {
                let missing = tables.direct.missing_in_range(first..end);
                if missing > 0 && tables.ensure_direct_capacity(self, missing, &mut retired).is_err() {
                    tables.direct.set_exhausted();
                } else {
                    let Tables { direct, free, used, .. } = tables;
                    direct.publish_resident(self, first..end, free, used, &mut retired);
                }
            } else {
                tables.direct.record_written(first..end);
            }
            let Tables { ranges, resident_records, longest, .. } = tables;
            // Only tables that start less than the longest table's length
            // before `first` can reach it. Walking every table made each
            // descriptor write cost as much as the whole table set.
            let low = first.saturating_sub(*longest);
            for (&(start, length), entry) in ranges.range((low, 0)..(end, 0)) {
                let resident = entry.slot;
                let lo = start.max(first);
                let hi = (start + length).min(end);
                if lo < hi {
                    let destination = resident + lo - start;
                    self.copy(lo, destination, hi - lo, &mut retired);
                    if self.inline {
                        for slot in destination..destination + hi - lo {
                            resident_records.remove(&(slot as usize));
                        }
                    }
                }
            }
        }
        drop(retired);
    }

    /// A descriptor write that changes no table state, copied under the read
    /// lock so that draws recorded on other threads do not wait for it: the
    /// index map holds a slot for every written index, and none of those
    /// slots holds a record an inline table resolved there. `false` leaves
    /// the write to `publish`'s path under the write lock.
    ///
    /// An inline table's slot that holds a resolved record keeps the view
    /// that record names. `author` gave the written cell a new version, so
    /// the table's next lookup sees its record change and resolves it again.
    /// Most of the title's writes land under tables it used before, and
    /// dropping their records took the write lock for each (run 523).
    fn publish_present(&self, range: std::ops::Range<u32>) -> bool {
        let mut retired = RetiredViews::default();
        {
            let tables = self.tables();
            let low = range.start.saturating_sub(tables.longest);
            let overlaps: Vec<(u32, u32, u32)> = tables
                .ranges
                .range((low, 0)..(range.end, 0))
                .filter_map(|(&(start, length), entry)| {
                    let lo = start.max(range.start);
                    let hi = (start + length).min(range.end);
                    (lo < hi).then(|| (lo, entry.slot + lo - start, hi - lo))
                })
                .collect();
            let held = |slot: u32| self.inline && tables.resident_records.contains_key(&(slot as usize));
            if tables.direct.any_slot_in(range.clone(), held) {
                return false;
            }
            if !tables.direct.copy_present(self, range, &mut retired) {
                return false;
            }
            for (lo, destination, count) in overlaps {
                let mut run: Option<u32> = None;
                for i in 0..=count {
                    match (i < count && !held(destination + i), run) {
                        (true, None) => run = Some(i),
                        (false, Some(first)) => {
                            self.copy(lo + first, destination + first, i - first, &mut retired);
                            run = None;
                        }
                        _ => {}
                    }
                }
            }
        }
        drop(retired);
        true
    }
}

// Keep the logical slot and publish descriptor writes after the host call.
pub(super) struct Write {
    arena: Option<Arc<Arena>>,
    address: usize,
    // The console buffer stride of the new view (0 when it has none).
    stride: std::cell::Cell<u32>,
}
impl Write {
    pub(super) fn new(registry: &Registry, handle: &mut D3D12_CPU_DESCRIPTOR_HANDLE) -> Self {
        let address = handle.ptr;
        let arena = registry.find(address);
        if let Some(a) = &arena {
            // A record the title copied may still name the view being replaced.
            a.preserve(address, 1);
            *handle = a.cpu(address);
        }
        Self { arena, address, stride: std::cell::Cell::new(0) }
    }

    pub(super) fn set_stride(&self, stride: u32) {
        self.stride.set(stride);
    }
}
impl Drop for Write {
    fn drop(&mut self) {
        if let Some(arena) = &self.arena {
            // Every write replaces the slot's stride, so a later view of another
            // kind does not inherit one.
            arena.set_strides(self.address, &[self.stride.get()]);
            arena.author(self.address, 1);
            arena.publish(self.address, 1);
        }
    }
}

#[cfg(test)]
#[path = "../tests/device/descriptor_paging.rs"]
mod tests;

/// The host CPU handle that holds the view a guest CPU handle names, in
/// whichever arena it lives, or the handle itself outside every arena.
///
/// # Safety
/// `device` is a live provider device.
pub(crate) unsafe fn host_handle(
    device: *mut core::ffi::c_void,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: `device` is a live provider device (`# Safety`).
    let device = unsafe { &*device.cast::<super::Device>() };
    device.state.descriptor_arenas.copy_source(handle)
}
