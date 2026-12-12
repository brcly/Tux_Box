//! Translate absolute guest indices for shaders using ResourceDescriptorHeap.
//! Entries never move once published; an index without one reads the null view
//! after the last slot. Ordinary root tables can share contiguous
//! entries or keep their own aliases when the guest table overlaps other ranges.
use super::{Arena, FreeSpans, INLINE_BYTES, InlineDescriptor, RetiredViews, Tables};
use crate::device::{Device, blas::upload_buffer};
use std::{collections::BTreeMap, ops::Range};
use windows::Win32::Foundation::{E_OUTOFMEMORY, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface, Result};

enum Upload {
    Native {
        native: ID3D12Resource,
        address: usize,
    },
    #[cfg(test)]
    Mock(Vec<u32>),
}

impl Upload {
    fn new(device: &ID3D12Device, count: u32) -> Result<Self> {
        let native = upload_buffer(device, (1 + u64::from(count)) * 4)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: `native` is a live upload buffer, and `data` a local the call fills.
        unsafe { native.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data))? };
        if data.is_null() {
            return Err(E_POINTER.into());
        }
        // Word 0 is the slot count, 0 for the identity map: a translation
        // reads slot 0 for an index past it rather than past the buffer.
        // SAFETY: `data` is the mapped upload buffer, at least 4 bytes; the CPU only writes it.
        unsafe { data.cast::<u32>().write_volatile(count) };
        Ok(Self::Native { native, address: data.addr() })
    }

    fn set(&mut self, logical: usize, resident: u32) {
        match self {
            Self::Native { address, .. } => {
                // CPU writes are serialized by the arena lock. The resource stays
                // mapped for its lifetime; no CPU read from write-combined memory.
                // SAFETY: the buffer holds `1 + count` words and `logical < count` (`new` counts to it, and
                // `assign` indexes `slots`, `count` long, first); it stays mapped while this lives.
                unsafe { (*address as *mut u32).add(1 + logical).write_volatile(resident) };
            }
            #[cfg(test)]
            Self::Mock(words) => words[1 + logical] = resident,
        }
    }

    fn native_resource(&self) -> &ID3D12Resource {
        match self {
            Self::Native { native, .. } => native,
            #[cfg(test)]
            Self::Mock(_) => unreachable!("mock upload has no ID3D12Resource"),
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        match self {
            // SAFETY: `new` mapped the buffer, and this releases that mapping once.
            Self::Native { native, .. } => unsafe { native.Unmap(0, None) },
            #[cfg(test)]
            Self::Mock(_) => {}
        }
    }
}

/// Records in one watched chunk of the heap: 64 KiB of them.
pub(super) const CHUNK_RECORDS: usize = (64 << 10) / INLINE_BYTES;

/// Whether a write may have reached one chunk of the heap's records since a
/// refresh last read it. `take` answers and arms the watch again in one step,
/// before the records are read, so a write during the read is seen next time.
pub(crate) trait ChunkWatch: Send + Sync {
    fn take(&self) -> bool;
}

impl ChunkWatch for crate::device::placement::BytesWatch {
    fn take(&self) -> bool {
        crate::device::placement::BytesWatch::take(self)
    }
}

type MakeWatch = Box<dyn Fn(u64, u64) -> Option<Box<dyn ChunkWatch>> + Send + Sync>;

/// A watch per chunk of the heap's records, made at the first refresh. A
/// chunk XMem cannot watch has none and is read every time.
struct Watches {
    make: MakeWatch,
    chunks: Option<Vec<Option<Box<dyn ChunkWatch>>>>,
}

impl Default for Watches {
    fn default() -> Self {
        let make: MakeWatch = Box::new(|address, bytes| {
            crate::device::placement::BytesWatch::new(address, bytes)
                .map(|watch| Box::new(watch) as Box<dyn ChunkWatch>)
        });
        Self { make, chunks: None }
    }
}

impl Watches {
    /// Which chunks of `count` records at `base` a refresh reads: those a
    /// write may have reached, every one the first time, and every chunk
    /// without a watch. Their watches are armed again first.
    fn written(&mut self, base: usize, count: usize) -> Vec<bool> {
        let chunks = count.div_ceil(CHUNK_RECORDS);
        let Some(watches) = &self.chunks else {
            let made = (0..chunks)
                .map(|chunk| {
                    let first = chunk * CHUNK_RECORDS;
                    let records = CHUNK_RECORDS.min(count - first);
                    let watch = (self.make)((base + first * INLINE_BYTES) as u64, (records * INLINE_BYTES) as u64);
                    watch.inspect(|watch| {
                        watch.take();
                    })
                })
                .collect();
            self.chunks = Some(made);
            return vec![true; chunks];
        };
        watches.iter().map(|watch| watch.as_ref().is_none_or(|watch| watch.take())).collect()
    }
}

struct Resident {
    upload: Upload,
    // Which chunks of the heap's records the title may have written since a
    // refresh last read them.
    watches: Watches,
    slots: Vec<u32>,
    // The index each slot was last given to, `u32::MAX` for none.
    owners: Vec<u32>,
    // Indices with a slot, in the order they got one.
    mapped: Vec<u32>,
    // Indices whose slot holds a view resolved from a record the title copied
    // there with ordinary stores, with that record. A bit per index says which;
    // an entry without its bit is left over. Each refresh compares every copy,
    // so the records sit by index, in the order the title's own are read: kept
    // in a hash map, each lookup missed the cache (run 394).
    copies: Vec<InlineDescriptor>,
    copied: Vec<u64>,
}

/// What one refresh of an index map changed.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Refresh {
    /// Records naming another descriptor, whose view the slot now holds.
    pub(crate) copies: usize,
    /// Empty records, whose slot now holds a null view.
    pub(crate) cleared: usize,
    /// Records naming a descriptor the title has written again since it
    /// copied the record. The slot keeps its view.
    pub(crate) stale: usize,
    /// Bytes that are not a record. The slot keeps its view.
    pub(crate) unresolved: usize,
}

impl Arena {
    /// Visit each published guest slot at the CPU view that holds its current descriptor.
    pub(crate) fn visit_published(&self, mut visit: impl FnMut(u32, D3D12_CPU_DESCRIPTOR_HANDLE)) {
        let tables = self.tables();
        if let Some(resident) = &tables.direct.resident {
            let start = self.native.as_ref().expect("a live descriptor arena").visible_cpu_start;
            for &slot in &resident.mapped {
                let ptr = start + resident.slots[slot as usize] as usize * self.stride;
                visit(slot, D3D12_CPU_DESCRIPTOR_HANDLE { ptr });
            }
        } else {
            for (&first, &end) in &tables.direct.written {
                for slot in first..end {
                    if let Some(view) = self.view(self.base() + slot as usize * self.guest_stride()) {
                        visit(slot, view);
                    }
                }
            }
        }
    }

    pub(crate) fn check_index_capacity(&self) -> Result<()> {
        if self.tables().direct.exhausted {
            return Err(E_OUTOFMEMORY.into());
        }
        Ok(())
    }

    /// Follow records the title copied into the heap with ordinary stores.
    /// The map fills an index's slot when the API writes that index, but a
    /// title can also copy a 32-byte record over it, from a CPU heap or from
    /// another index. Root tables resolve such records each time they are
    /// bound. Resolve a mapped index's record the same way before work that
    /// can read it runs.
    /// Where a program that indexes this heap with guest index `logical`
    /// finds the view: its resident slot when the arena keeps an index map
    /// (`None` if it has none), the index itself otherwise, as `tb_heap_index`.
    pub(crate) fn resident_slot(&self, logical: u32) -> Option<u32> {
        let tables = self.tables();
        match tables.direct.resident.as_ref() {
            Some(resident) => resident.slots.get(logical as usize).copied().filter(|&slot| slot != u32::MAX),
            None => Some(logical),
        }
    }

    /// The guest index whose view resident slot `slot` holds, the reverse of
    /// [`Self::resident_slot`]: the index last given the slot, if it still
    /// has it, or the slot itself without an index map.
    pub(crate) fn guest_slot(&self, slot: u32) -> Option<u32> {
        let tables = self.tables();
        match tables.direct.resident.as_ref() {
            Some(resident) => resident
                .owners
                .get(slot as usize)
                .copied()
                .filter(|&index| resident.slots.get(index as usize) == Some(&slot)),
            None => Some(slot),
        }
    }

    pub(crate) fn refresh_index_map(&self) -> Refresh {
        let mut refresh = Refresh::default();
        if !self.inline {
            return refresh;
        }
        let mut retired = RetiredViews::default();
        {
            let mut tables = self.tables_mut();
            let Some(resident) = tables.direct.resident.as_mut() else {
                return refresh;
            };
            let base = self.base();
            // Only the bytes at an index decide whether its slot is current,
            // so a chunk no write reached since the last read still is
            // (`Watches`). Its watch is armed again before the read.
            let written = resident.watches.written(base, self.count as usize);
            let changed: Vec<(u32, InlineDescriptor)> = resident
                .mapped
                .iter()
                .filter(|&&i| written[i as usize / CHUNK_RECORDS])
                .filter_map(|&i| {
                    let address = base + i as usize * INLINE_BYTES;
                    let record = self.inline_record(address);
                    let current = if resident.is_copy(i) {
                        resident.copies.get(i as usize) == Some(&record)
                    } else {
                        // The slot holds the view the API wrote at this index.
                        record.source == address
                    };
                    (!current).then_some((i, record))
                })
                .collect();
            let start = self.native.as_ref().map(|native| native.visible_cpu_start);
            for (i, record) in changed {
                let to = start.map(|start| D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: start + resident.slots[i as usize] as usize * self.stride,
                });
                if self.copy_record(record, |from| {
                    if let Some(to) = to {
                        self.copy_native_view(to, from, &mut retired);
                    }
                }) {
                    refresh.copies += 1;
                } else if record == InlineDescriptor::default() {
                    if let Some(to) = to {
                        self.null_view(to, &mut retired);
                    }
                    refresh.cleared += 1;
                } else if let Some(source) = self.registry.find(record.source)
                    && (record.source - source.base()).is_multiple_of(source.guest_stride())
                {
                    // Only the descriptor written there now can be resolved.
                    refresh.stale += 1;
                } else {
                    // A table spanning these bytes is refused rather than guessed.
                    refresh.unresolved += 1;
                }
                resident.note_copy(i, record);
            }
        }
        drop(retired);
        refresh
    }
}

impl Resident {
    fn new(mut upload: Upload, count: u32, null: u32) -> Result<Self> {
        // A new buffer's words are 0, and slot 0 holds a view.
        for i in 0..count as usize {
            upload.set(i, null);
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(count as usize).map_err(|_| E_OUTOFMEMORY)?;
        slots.resize(count as usize, u32::MAX);
        let mut copied = Vec::new();
        copied.try_reserve_exact((count as usize).div_ceil(64)).map_err(|_| E_OUTOFMEMORY)?;
        copied.resize((count as usize).div_ceil(64), 0);
        Ok(Self {
            upload,
            watches: Watches::default(),
            slots,
            owners: Vec::new(),
            mapped: Vec::new(),
            copies: Vec::new(),
            copied,
        })
    }

    fn assign(&mut self, i: usize, slot: u32) {
        let index = u32::try_from(i).expect("a slot index of a 32-bit count");
        if self.slots[i] == u32::MAX {
            self.mapped.push(index);
        }
        let at = slot as usize;
        if self.owners.len() <= at {
            self.owners.resize(at + 1, u32::MAX);
        }
        self.owners[at] = index;
        self.slots[i] = slot;
        self.upload.set(i, slot);
    }

    fn is_copy(&self, i: u32) -> bool {
        self.copied[i as usize / 64] >> (i % 64) & 1 != 0
    }

    fn note_copy(&mut self, i: u32, record: InlineDescriptor) {
        self.copied[i as usize / 64] |= 1 << (i % 64);
        let at = i as usize;
        if self.copies.len() <= at {
            self.copies.resize(at + 1, InlineDescriptor::default());
        }
        self.copies[at] = record;
    }

    // The API wrote index i: its slot holds that view again.
    fn forget_copy(&mut self, i: u32) {
        if self.is_copy(i) {
            self.copied[i as usize / 64] &= !(1 << (i % 64));
        }
    }

    fn missing_in(&self, range: Range<u32>) -> u32 {
        let missing =
            self.slots[range.start as usize..range.end as usize].iter().filter(|&&slot| slot == u32::MAX).count();
        u32::try_from(missing).expect("at most the range's length")
    }

    fn copy(
        &mut self,
        arena: &Arena,
        range: Range<u32>,
        free: &mut FreeSpans,
        used: &mut u32,
        retired: &mut RetiredViews,
    ) {
        let mut run = None;
        for i in range.clone() {
            self.forget_copy(i);
            let mut slot = self.slots[i as usize];
            if slot == u32::MAX {
                slot = free.alloc(1).unwrap_or_else(|| {
                    let next = *used;
                    debug_assert!(next < arena.limit);
                    *used += 1;
                    next
                });
                self.assign(i as usize, slot);
            }
            match run {
                Some((first, physical)) if slot == physical + (i - first) => {}
                previous => {
                    if let Some((first, physical)) = previous {
                        arena.copy(first, physical, i - first, retired);
                    }
                    run = Some((i, slot));
                }
            }
        }
        if let Some((first, physical)) = run {
            arena.copy(first, physical, range.end - first, retired);
        }
    }
}

#[derive(Default)]
pub(super) struct Direct {
    // Remember descriptors written before a shader first indexes the heap.
    written: BTreeMap<u32, u32>,
    resident: Option<Resident>,
    exhausted: bool,
}

impl Direct {
    pub(super) fn is_resident(&self) -> bool {
        self.resident.is_some()
    }

    pub(super) fn set_exhausted(&mut self) {
        self.exhausted = true;
    }

    pub(super) fn missing_in_range(&self, range: Range<u32>) -> u32 {
        self.resident.as_ref().map_or(0, |resident| resident.missing_in(range))
    }

    /// Whether `held` is true of a slot the map gives an index of `range`.
    pub(super) fn any_slot_in(&self, range: Range<u32>, held: impl Fn(u32) -> bool) -> bool {
        self.resident.as_ref().is_some_and(|resident| {
            resident.slots[range.start as usize..range.end as usize].iter().any(|&slot| slot != u32::MAX && held(slot))
        })
    }

    pub(super) fn publish_resident(
        &mut self,
        arena: &Arena,
        range: Range<u32>,
        free: &mut FreeSpans,
        used: &mut u32,
        retired: &mut RetiredViews,
    ) {
        if let Some(resident) = &mut self.resident {
            resident.copy(arena, range, free, used, retired);
        }
    }

    /// Copy a written range into its resident slots without changing the map:
    /// only where every index already has a slot and none is a followed copy
    /// (`Resident::copy` would change the map for those). `false` leaves the
    /// work to `publish_resident` under the write lock.
    pub(super) fn copy_present(&self, arena: &Arena, range: Range<u32>, retired: &mut RetiredViews) -> bool {
        let Some(resident) = &self.resident else {
            return false;
        };
        if resident.missing_in(range.clone()) != 0 || range.clone().any(|i| resident.is_copy(i)) {
            return false;
        }
        let mut run: Option<(u32, u32)> = None;
        for i in range.clone() {
            let slot = resident.slots[i as usize];
            match run {
                Some((first, physical)) if slot == physical + (i - first) => {}
                previous => {
                    if let Some((first, physical)) = previous {
                        arena.copy(first, physical, i - first, retired);
                    }
                    run = Some((i, slot));
                }
            }
        }
        if let Some((first, physical)) = run {
            arena.copy(first, physical, range.end - first, retired);
        }
        true
    }

    pub(super) fn record_written(&mut self, mut range: Range<u32>) {
        if let Some((&lo, &hi)) = self.written.range(..=range.start).next_back() {
            if range.end <= hi {
                return;
            }
            if range.start <= hi {
                range.start = lo;
                self.written.remove(&lo);
            }
        }
        while let Some((&lo, &hi)) = self.written.range(range.start..=range.end).next() {
            self.written.remove(&lo);
            range.end = range.end.max(hi);
        }
        self.written.insert(range.start, range.end);
    }

    pub(super) fn contiguous(&self, first: u32, count: u32) -> Option<u32> {
        let slots = &self.resident.as_ref()?.slots[first as usize..(first + count) as usize];
        let (&start, rest) = slots.split_first()?;
        (start != u32::MAX
            && rest
                .iter()
                .enumerate()
                .all(|(i, &s)| u32::try_from(i + 1).ok().and_then(|i| start.checked_add(i)) == Some(s)))
        .then_some(start)
    }
}

/// # Safety
/// The owner must be the controlling unknown of the live guest device.
pub(crate) unsafe fn index_map(owner: &IUnknown, arena: Option<&Arena>) -> Result<ID3D12Resource> {
    // SAFETY: `owner` is the controlling unknown of the live guest device (`# Safety`), a `Device` proxy.
    let device = unsafe { &*owner.as_raw().cast::<Device>() };
    let Some(arena) = arena else {
        let mut identity = device.state.descriptor_arenas.identity_map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = identity.as_ref() {
            return Ok(buffer.clone());
        }
        let buffer = Upload::new(&device.native, 0)?.native_resource().clone();
        *identity = Some(buffer.clone());
        return Ok(buffer);
    };
    // Every command list that binds the heap asks for its map, made long
    // before: the read lock does not hold back other threads' lookups.
    {
        let tables = arena.tables();
        if tables.direct.exhausted {
            return Err(E_OUTOFMEMORY.into());
        }
        if let Some(resident) = &tables.direct.resident {
            return Ok(resident.upload.native_resource().clone());
        }
    }
    let mut retired = RetiredViews::default();
    let result = (|| -> Result<ID3D12Resource> {
        let mut tables = arena.tables_mut();
        if tables.direct.exhausted {
            return Err(E_OUTOFMEMORY.into());
        }
        if let Some(resident) = &tables.direct.resident {
            return Ok(resident.upload.native_resource().clone());
        }

        let resident = Resident::new(Upload::new(&device.native, arena.count)?, arena.count, arena.limit)?;
        activate_with_resident(arena, &mut tables, resident, &mut retired)?;
        Ok(tables.direct.resident.as_ref().expect("activated resident map").upload.native_resource().clone())
    })();
    drop(retired);
    result
}

fn activate_with_resident(
    arena: &Arena,
    tables: &mut Tables,
    mut resident: Resident,
    retired: &mut RetiredViews,
) -> Result<()> {
    // Adopt longest ranges first so shorter overlapping aliases that add zero
    // new slots stay unpinned and reclaimable.
    let mut keys: Vec<(u32, u32)> = tables.ranges.keys().copied().collect();
    keys.sort_by_key(|&(first, count)| (std::cmp::Reverse(count), first));
    let mut adopted_keys = Vec::new();
    for key in keys {
        let (first, count) = key;
        let entry = tables.ranges.get_mut(&key).expect("range key exists");
        let mut adopted = false;
        for i in 0..count {
            if resident.slots[(first + i) as usize] == u32::MAX {
                resident.assign((first + i) as usize, entry.slot + i);
                adopted = true;
            }
        }
        if adopted && !entry.direct_pinned {
            entry.direct_pinned = true;
            adopted_keys.push(key);
        }
    }
    let missing: u32 = tables.direct.written.iter().map(|(&first, &end)| resident.missing_in(first..end)).sum();
    if missing > 0
        && let Err(error) = tables.ensure_direct_capacity(arena, missing, retired)
    {
        for key in adopted_keys {
            if let Some(entry) = tables.ranges.get_mut(&key) {
                entry.direct_pinned = false;
            }
        }
        return Err(error);
    }
    let Tables { direct, free, used, .. } = tables;
    for (&first, &end) in &direct.written {
        resident.copy(arena, first..end, free, used, retired);
    }
    direct.resident = Some(resident);
    direct.written.clear();
    Ok(())
}

#[cfg(test)]
impl Tables {
    /// The map's word for a guest index, which is what a shader reads.
    pub(super) fn map_word(&self, logical: u32) -> u32 {
        match &self.direct.resident.as_ref().expect("active map").upload {
            Upload::Mock(words) => words[1 + logical as usize],
            Upload::Native { .. } => unreachable!("tests have no host device"),
        }
    }
}

#[cfg(test)]
pub(super) fn activate_for_test(arena: &Arena, tables: &mut Tables, retired: &mut RetiredViews) -> Result<()> {
    let resident = Resident::new(Upload::Mock(vec![0; 1 + arena.count as usize]), arena.count, arena.limit)?;
    activate_with_resident(arena, tables, resident, retired)
}

#[cfg(test)]
pub(super) fn watch_chunks_for_test(
    arena: &Arena,
    make: impl Fn(u64, u64) -> Option<Box<dyn ChunkWatch>> + Send + Sync + 'static,
) {
    let mut tables = arena.tables_mut();
    let resident = tables.direct.resident.as_mut().expect("an active index map");
    resident.watches = Watches { make: Box::new(make), chunks: None };
}
