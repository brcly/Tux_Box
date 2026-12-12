//! The process's Windows address space by kind, for the memory ledger.
//!
//! The ledger's other lines account for the title's pages, the driver's
//! allocations (`charges`) and the provider's own heap. What remains of the
//! process commit belongs to something else in the Windows process: Wine's
//! heaps, vkd3d-proton, or a mapping. This walks every region once: committed
//! private, mapped and image memory, private memory by the size of the
//! allocation it belongs to, and the largest private allocations.
//!
//! Each private allocation is also put down to an owner: the title (XMem
//! made it), a Windows heap (the process heap holds the provider's own Rust
//! allocations), or none of those: memory a DLL took straight from
//! `VirtualAlloc`, such as Wine's, vkd3d-proton's or the title's own.
use std::collections::BTreeSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Memory::{
    GetProcessHeap, GetProcessHeaps, HeapLock, HeapUnlock, HeapWalk, MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE,
    MEMORY_BASIC_INFORMATION, PROCESS_HEAP_ENTRY, VirtualQuery,
};
use windows::core::{s, w};

/// Who made a private allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Owner {
    Title,
    ProcessHeap,
    OtherHeap,
    /// Taken from `VirtualAlloc` by something other than XMem or a heap.
    Outside,
}

/// Committed bytes by region kind, and private ones by allocation size.
#[derive(Default, Debug, PartialEq)]
pub(super) struct Regions {
    pub(super) private: u64,
    pub(super) mapped: u64,
    pub(super) image: u64,
    /// Private bytes in allocations under 1 MiB, under 64 MiB, and larger.
    pub(super) by_size: [u64; 3],
    /// Private bytes by `Owner`, in its declaration order.
    pub(super) by_owner: [u64; 4],
    /// The largest private allocations outside the title and the heaps:
    /// (base, committed bytes).
    pub(super) largest: Vec<(usize, u64)>,
}

/// Committed regions as (allocation base, kind, committed bytes), summed by
/// allocation. `regions` yields (allocation base, kind, state, size), and
/// `owner` names who made the private allocation at a base.
pub(super) fn tally(
    regions: impl Iterator<Item = (usize, u32, u32, u64)>,
    keep: usize,
    owner: impl Fn(usize) -> Owner,
) -> Regions {
    let mut out = Regions::default();
    let mut allocations: std::collections::BTreeMap<usize, u64> = Default::default();
    for (base, kind, state, size) in regions {
        if state != MEM_COMMIT.0 {
            continue;
        }
        match kind {
            k if k == MEM_PRIVATE.0 => {
                out.private += size;
                *allocations.entry(base).or_default() += size;
            }
            k if k == MEM_MAPPED.0 => out.mapped += size,
            k if k == MEM_IMAGE.0 => out.image += size,
            _ => {}
        }
    }
    for &bytes in allocations.values() {
        let bucket = if bytes < 1 << 20 {
            0
        } else if bytes < 64 << 20 {
            1
        } else {
            2
        };
        out.by_size[bucket] += bytes;
    }
    let mut largest = Vec::new();
    for (base, bytes) in allocations {
        let who = owner(base);
        out.by_owner[who as usize] += bytes;
        if who == Owner::Outside {
            largest.push((base, bytes));
        }
    }
    largest.sort_unstable_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    largest.truncate(keep);
    out.largest = largest;
    out
}

/// Every region of this process's address space.
fn walk() -> impl Iterator<Item = (usize, u32, u32, u64)> {
    let mut address = 0usize;
    std::iter::from_fn(move || {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `info` is a writable record of the size passed.
        let filled =
            unsafe { VirtualQuery(Some(address as *const _), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if filled == 0 || info.RegionSize == 0 {
            return None;
        }
        address = (info.BaseAddress as usize).checked_add(info.RegionSize)?;
        Some((info.AllocationBase as usize, info.Type.0, info.State.0, info.RegionSize as u64))
    })
}

/// The allocations behind each heap of the process.
#[derive(Default)]
pub(super) struct HeapBases {
    pub(super) process: BTreeSet<usize>,
    pub(super) other: BTreeSet<usize>,
    pub(super) heaps: usize,
    /// How long the heaps were locked for the walk.
    pub(super) walked: Duration,
    /// Whether some heap had more regions and large blocks than were kept.
    pub(super) truncated: bool,
}

/// A heap block at least this big may be its own allocation.
const LARGE_BLOCK: u32 = 64 << 10;
const REGION: u16 = 0x1;
const BUSY: u16 = 0x4;

/// Walk every heap of the process for the allocations its regions and large
/// blocks live in. Each heap is locked while it is walked, so nothing here
/// may allocate from it then: entries go into room reserved beforehand.
pub(super) fn heap_bases() -> HeapBases {
    let mut handles = [HANDLE::default(); 256];
    // SAFETY: `handles` is a writable array of the length the call is given.
    let count = (unsafe { GetProcessHeaps(&mut handles) } as usize).min(handles.len());
    // SAFETY: no arguments; the process heap lives as long as the process.
    let process = unsafe { GetProcessHeap() }.ok();
    let mut out = HeapBases { heaps: count, ..Default::default() };
    let mut entries: Vec<(usize, bool)> = Vec::with_capacity(1 << 16);
    let started = Instant::now();
    for &heap in &handles[..count] {
        let is_process = Some(heap) == process;
        // SAFETY: `heap` came from GetProcessHeaps just now.
        if unsafe { HeapLock(heap) }.is_err() {
            continue;
        }
        let mut entry = PROCESS_HEAP_ENTRY::default();
        // SAFETY: `entry` starts zeroed, as the first HeapWalk call expects, and is only passed back.
        while unsafe { HeapWalk(heap, &mut entry) }.is_ok() {
            let wanted = entry.wFlags & REGION != 0 || (entry.wFlags & BUSY != 0 && entry.cbData >= LARGE_BLOCK);
            if !wanted {
                continue;
            }
            if entries.len() == entries.capacity() {
                out.truncated = true;
                break;
            }
            entries.push((entry.lpData as usize, is_process));
        }
        // SAFETY: this thread locked `heap` above.
        let _ = unsafe { HeapUnlock(heap) };
    }
    out.walked = started.elapsed();
    for (data, is_process) in entries {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `info` is a writable record of the size passed.
        if unsafe { VirtualQuery(Some(data as *const _), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0 {
            let base = info.AllocationBase as usize;
            if is_process {
                out.process.insert(base)
            } else {
                out.other.insert(base)
            };
        }
    }
    out
}

/// The base of every private allocation XMem made for the title.
fn title_bases() -> BTreeSet<usize> {
    // SAFETY: the name and signature match XMem's export, which writes up to
    // `capacity` bases and returns how many there are.
    unsafe {
        let Some(symbol) =
            windows::Win32::System::LibraryLoader::GetModuleHandleW(w!("xmem.dll")).ok().and_then(|module| {
                windows::Win32::System::LibraryLoader::GetProcAddress(module, s!("TuxBoxTitleAllocationBases"))
            })
        else {
            return BTreeSet::new();
        };
        let bases: unsafe extern "system" fn(*mut usize, usize) -> usize = core::mem::transmute(symbol);
        let mut out = vec![0usize; bases(core::ptr::null_mut(), 0) + 64];
        let count = bases(out.as_mut_ptr(), out.len()).min(out.len());
        out.truncate(count);
        out.into_iter().collect()
    }
}

/// Walking the heaps stops every allocating thread, so it is redone at most
/// this often; the ledger reuses the last walk in between.
const HEAP_WALK_EVERY: Duration = Duration::from_secs(30);

/// The ledger's line for the address space.
pub(super) fn text() -> String {
    static HEAPS: Mutex<Option<(Instant, std::sync::Arc<HeapBases>)>> = Mutex::new(None);
    let heaps = {
        let mut last = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        match last.as_ref() {
            Some((at, heaps)) if at.elapsed() < HEAP_WALK_EVERY => heaps.clone(),
            _ => last.insert((Instant::now(), std::sync::Arc::new(heap_bases()))).1.clone(),
        }
    };
    let title = title_bases();
    let owner = |base| {
        if title.contains(&base) {
            Owner::Title
        } else if heaps.process.contains(&base) {
            Owner::ProcessHeap
        } else if heaps.other.contains(&base) {
            Owner::OtherHeap
        } else {
            Owner::Outside
        }
    };
    let r = tally(walk(), 8, owner);
    let mib = |b: u64| b >> 20;
    let largest: Vec<String> = r.largest.iter().map(|&(base, bytes)| format!("{base:#x} {}", mib(bytes))).collect();
    // Wine cuts a debug string after a few hundred characters: two lines.
    format!(
        "region ledger: private {} MiB (<1M {}, <64M {}, larger {}): title {}, process heap {}, other heaps {} ({} \
         heaps), outside heaps {}; mapped {} MiB, image {} MiB; heap walk {} ms{}\nregion ledger (cont.): largest \
         outside heaps {}",
        mib(r.private),
        mib(r.by_size[0]),
        mib(r.by_size[1]),
        mib(r.by_size[2]),
        mib(r.by_owner[Owner::Title as usize]),
        mib(r.by_owner[Owner::ProcessHeap as usize]),
        mib(r.by_owner[Owner::OtherHeap as usize]),
        heaps.heaps,
        mib(r.by_owner[Owner::Outside as usize]),
        mib(r.mapped),
        mib(r.image),
        heaps.walked.as_millis(),
        if heaps.truncated { " (truncated)" } else { "" },
        largest.join(", "),
    )
}

#[cfg(test)]
#[path = "../../tests/device/placement/regions.rs"]
mod tests;
