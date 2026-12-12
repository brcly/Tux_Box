//! Identify XMem graphics reservations across page maps and address reuse.
use super::{PAGE, POOL, shared_pages};
pub(crate) mod graphics_heaps;
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS};

#[derive(Clone, Copy)]
pub(super) struct Aperture {
    pub(super) end: usize,
    pub(super) is_cpu: bool,
    pub(super) clustered: bool,
    pub(super) read_only: bool,
    /// The title's CPU may read and write the pages mapped here: a
    /// mappable reservation (XMEM_MAPPABLE), graphics or not.
    pub(super) cpu_access: bool,
    pub(super) gpu_id: u64,
}

/// A new reservation supersedes any old XMem apertures at the same address.
/// Win32 VirtualFree can release them without going through XMem.
pub(crate) fn record_allocation(
    base: usize,
    bytes: usize,
    aperture: Option<(usize, bool)>,
    profile: u64,
    allocation_type: u32,
    protect: u32,
) {
    let Some(end) = base.checked_add(aperture.map_or(bytes, |(extent, _)| extent)) else { return };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut retired = Vec::new();
    while let Some((&lo, &old)) = pool.aperture_kinds.range(..end).next_back() {
        if old.end <= base {
            break;
        }
        pool.aperture_kinds.remove(&lo);
        retired.push((lo, old.end));
    }
    if let Some((_, is_cpu)) = aperture {
        // Any graphics reservation is GPU address space, whether or not the
        // CPU can map it (XMEM_MAPPABLE, 0x20). ProjectScarlett reserves its
        // streamed GPU space as graphics only and fills it with queue page
        // mappings alone. A CPU-intended canonical backing view with both
        // flags is GPU-addressable too.
        let gpu_id = if matches!(profile & 7, 3 | 7)
            && let Some(id) = pool.next_gpu_reservation.checked_add(1)
        {
            pool.next_gpu_reservation = id;
            id
        } else {
            0
        };
        let clustered = allocation_type & 0x2040_0000 == 0x2000_0000;
        let read_only = protect & 0xff == windows_sys::Win32::System::Memory::PAGE_READONLY;
        let cpu_access = is_cpu || profile & 0x20 != 0;
        pool.aperture_kinds.insert(base, Aperture { end, is_cpu, clustered, read_only, cpu_access, gpu_id });
    }
    drop(pool);
    if let Some(callback) = reset_callback() {
        for (start, end) in retired {
            callback(start as u64, (end - start) as u64);
        }
    }
}

/// A nonzero ID names the lifetime of a single mappable graphics reservation
/// containing the entire requested byte range. Mapping and unmapping physical
/// pages inside it preserves this ID.
#[unsafe(export_name = "TuxBoxQueryGpuReservation")]
pub extern "system" fn query(address: u64, bytes: u64) -> u64 {
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return 0 };
    let Some(end) = at.checked_add(bytes).filter(|_| bytes != 0) else { return 0 };
    // XMem retains the original extent while its placeholder is split into
    // live mappings. The title must unmap these before calling VirtualFree.
    // Ask about the last page. A query reports the region from the page it
    // names onward, and Wine finds its end by scanning each page's flags:
    // from the base of a reservation many gigabytes long that took long
    // enough, repeated for every tile of a page buffer, to stall a frame for
    // seconds. One reservation from `base` to `end` is still all there when
    // its last page is reserved, belongs to an allocation at `base`, and the
    // region it is in ends at `end`.
    verified(&POOL, at, end, |last, base, end| {
        shared_pages::region(last).is_ok_and(|info| {
            info.State == MEM_RESERVE
                && info.AllocationProtect == PAGE_NOACCESS
                && info.AllocationBase.addr() == base
                && info.BaseAddress.addr().checked_add(info.RegionSize) == Some(end)
        })
    })
}

/// The ID of the graphics reservation holding `at..end`, or 0. `alive(last,
/// base, end)` asks the system whether the reservation is still all there.
/// It runs without the pool lock: the call goes to Wine, and every thread
/// recording a root view in GPU memory asks. Under the lock these queries
/// took up to 5 s of every 5 s across ProjectScarlett's threads, waiting on
/// each other and on every other XMem call. The record is checked again
/// afterwards, and looked up anew if it changed meanwhile.
pub(super) fn verified(
    pool: &std::sync::Mutex<super::Pool>,
    at: usize,
    end: usize,
    alive: impl Fn(usize, usize, usize) -> bool,
) -> u64 {
    loop {
        let (base, record) = {
            let pool = pool.lock().unwrap_or_else(|e| e.into_inner());
            let Some((&base, &record)) = pool.aperture_kinds.range(..=at).next_back() else { return 0 };
            if record.gpu_id == 0 || end > record.end {
                return 0;
            }
            if pool.apertures.contains_key(&base) {
                return record.gpu_id;
            }
            (base, record)
        };
        let live = alive(record.end - PAGE, base, record.end);
        let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
        match pool.aperture_kinds.get_mut(&base) {
            Some(now) if now.gpu_id == record.gpu_id && now.end == record.end => {
                if live {
                    return record.gpu_id;
                }
                // Once a release has been observed, even an identical plain
                // Win32 reservation at the old VA cannot revive the ID.
                now.gpu_id = 0;
                return 0;
            }
            _ => {}
        }
    }
}

/// `1` when a page in `address..address+bytes` shows physical memory that
/// the title's CPU can also reach: some address showing it lies in a
/// mappable reservation, or outside every XMem reservation. A GPU write to
/// such memory must reach it before the CPU reads it. `0` otherwise,
/// including for pages XMem has not mapped.
#[unsafe(export_name = "TuxBoxHasCpuView")]
pub extern "system" fn has_cpu_view_export(address: u64, bytes: u64) -> i32 {
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return 1 };
    let Some(end) = at.checked_add(bytes) else { return 1 };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(has_cpu_view(&pool, at, end))
}

pub(super) fn has_cpu_view(pool: &super::Pool, at: usize, end: usize) -> bool {
    (at & !(PAGE - 1)..end)
        .step_by(PAGE)
        .filter_map(|page| pool.mappings.get(&page))
        .any(|&token| pool.views_of(token).iter().any(|&view| cpu_reachable(pool, view)))
}

/// Whether the title's CPU can reach `view`: it lies outside every recorded
/// reservation or in a mappable one. Only the pool is asked, not the system.
pub(super) fn cpu_reachable(pool: &super::Pool, view: usize) -> bool {
    pool.aperture_kinds
        .range(..=view)
        .next_back()
        .filter(|(_, kind)| view < kind.end)
        .is_none_or(|(_, kind)| kind.cpu_access)
}

type Reset = extern "system" fn(u64, u64);
static RESET: AtomicUsize = AtomicUsize::new(0);

/// The callback receives title mapping changes after the changes are visible
/// and the pool mutex has been released. Physical backing promotions alone do
/// not change which pages the title mapped.
///
/// # Safety
/// A supplied callback must accept calls from any thread and remain live for
/// the lifetime of this provider.
#[unsafe(export_name = "TuxBoxSetGpuMappingResetCallback")]
pub unsafe extern "system" fn set_reset(callback: Option<Reset>) {
    RESET.store(callback.map_or(0, |f| f as usize), Ordering::Release);
}

fn reset_callback() -> Option<Reset> {
    let raw = RESET.load(Ordering::Acquire);
    // SAFETY: the nonzero value came from a function pointer in set_reset,
    // whose caller guarantees that the callback stays live.
    (raw != 0).then(|| unsafe { core::mem::transmute::<usize, Reset>(raw) })
}

pub(super) fn reset_range(start: usize, end: usize) {
    let Some(callback) = reset_callback() else { return };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let overlaps = pool.aperture_kinds.range(..end).rev().take_while(|(_, record)| record.end > start);
    let ranges: Vec<_> = overlaps
        .filter(|(_, record)| record.gpu_id != 0)
        .map(|(&lo, record)| (lo.max(start), record.end.min(end)))
        .collect();
    drop(pool);
    for (lo, hi) in ranges {
        callback(lo as u64, (hi - lo) as u64);
    }
}

pub(super) fn reset_pages(pages: impl Iterator<Item = usize>) {
    if RESET.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut pages = pages.peekable();
    while let Some(start) = pages.next() {
        let mut end = start + PAGE;
        while pages.next_if_eq(&end).is_some() {
            end += PAGE;
        }
        reset_range(start, end);
    }
}

#[cfg(test)]
#[path = "../tests/reservations.rs"]
mod tests;
