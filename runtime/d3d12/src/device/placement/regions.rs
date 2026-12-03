//! The process's Windows address space by kind, for the memory ledger.
//!
//! The ledger's other lines account for the title's pages, the driver's
//! allocations (`charges`) and the provider's own heap. What remains of the
//! process commit belongs to something else in the Windows process: Wine's
//! heaps, vkd3d-proton, or a mapping. This walks every region once: committed
//! private, mapped and image memory, private memory by the size of the
//! allocation it belongs to, and the largest private allocations.
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
};

/// Committed bytes by region kind, and private ones by allocation size.
#[derive(Default, Debug, PartialEq)]
pub(super) struct Regions {
    pub(super) private: u64,
    pub(super) mapped: u64,
    pub(super) image: u64,
    /// Private bytes in allocations under 1 MiB, under 64 MiB, and larger.
    pub(super) by_size: [u64; 3],
    /// The largest private allocations: (base, committed bytes).
    pub(super) largest: Vec<(usize, u64)>,
}

/// Committed regions as (allocation base, kind, committed bytes), summed by
/// allocation. `regions` yields (allocation base, kind, state, size).
pub(super) fn tally(regions: impl Iterator<Item = (usize, u32, u32, u64)>, keep: usize) -> Regions {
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
    let mut largest: Vec<(usize, u64)> = allocations.into_iter().collect();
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

/// The ledger's line for the address space.
pub(super) fn text() -> String {
    let r = tally(walk(), 6);
    let mib = |b: u64| b >> 20;
    let largest: Vec<String> = r.largest.iter().map(|&(base, bytes)| format!("{base:#x} {}", mib(bytes))).collect();
    format!(
        "region ledger: private {} MiB (<1M {}, <64M {}, larger {}), mapped {} MiB, image {} MiB; largest private {}",
        mib(r.private),
        mib(r.by_size[0]),
        mib(r.by_size[1]),
        mib(r.by_size[2]),
        mib(r.mapped),
        mib(r.image),
        largest.join(", ")
    )
}

#[cfg(test)]
#[path = "../../tests/device/placement/regions.rs"]
mod tests;
