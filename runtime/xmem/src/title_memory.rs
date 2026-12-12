//! Process-wide accounting for allocations from the selected retail title partition.

mod committed;

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) use committed::{forget_free_range, forget_virtual, tracks_virtual, virtual_allocation};

struct Budget {
    title: u64,
    optimal: u64,
    bandwidth_classes: bool,
}

// Retail profiles from the GDK's "Configuring memory for your title and dev kit".
// Standalone DLL callers get the GDK default memory mode on the Series X.
static BUDGET: LazyLock<Budget> = LazyLock::new(|| {
    let (title, optimal, bandwidth_classes) = match std::env::var("TUXBOX_TITLE_MEMORY_PROFILE").as_deref() {
        Ok("series-s-standard") => (7998, 7904, false),
        Ok("series-s-advanced") => (8572, 8032, false),
        Ok("series-x-advanced") => (13312, 10208, true),
        _ => (10208, 10208, false),
    };
    Budget { title: title << 20, optimal: optimal << 20, bandwidth_classes }
});

pub(super) fn has_bandwidth_classes() -> bool {
    BUDGET.bandwidth_classes
}

pub(super) fn standard_bandwidth_bytes() -> u64 {
    if BUDGET.bandwidth_classes { BUDGET.title - BUDGET.optimal } else { 0 }
}

static USED: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static GPU_USED: AtomicU64 = AtomicU64::new(0);
static PHYSICAL_PAGES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
pub(super) struct Snapshot {
    pub(super) limit: u64,
    pub(super) used: u64,
    pub(super) peak: u64,
    pub(super) gpu_limit: u64,
    pub(super) gpu_used: u64,
    /// Live 64 KiB physical pages owned by the title.
    pub(super) physical_pages: u32,
}

pub(super) fn snapshot() -> Snapshot {
    let (bytes, optimal) = committed::current();
    snapshot_with_virtual(bytes, optimal)
}

/// The timer is cancelled under the loader lock. Skip a busy sample so an
/// interrupted allocation never keeps DLL teardown waiting for its mutex.
pub(super) fn history_snapshot() -> Option<Snapshot> {
    let (bytes, optimal) = committed::try_current()?;
    Some(snapshot_with_virtual(bytes, optimal))
}

fn snapshot_with_virtual(bytes: u64, optimal: u64) -> Snapshot {
    let used = USED.load(Ordering::Acquire).saturating_add(bytes);
    raise_peak(used);
    Snapshot {
        limit: BUDGET.title,
        used,
        peak: PEAK.load(Ordering::Acquire),
        gpu_limit: BUDGET.optimal,
        gpu_used: if BUDGET.title == BUDGET.optimal {
            used
        } else {
            GPU_USED.load(Ordering::Acquire).saturating_add(optimal)
        },
        physical_pages: u32::try_from(PHYSICAL_PAGES.load(Ordering::Acquire)).unwrap_or(u32::MAX),
    }
}

/// Charge bytes the title now owns.
pub(super) fn charge(bytes: usize) {
    let bytes = bytes as u64;
    if bytes == 0 {
        return;
    }
    let total = USED.fetch_add(bytes, Ordering::AcqRel).saturating_add(bytes);
    committed::check_peak(total);
}

/// Release bytes the title returned.
pub(super) fn release(bytes: usize) {
    subtract(&USED, bytes as u64);
}

/// Charge bytes that are also part of the GPU-optimal class. The desktop
/// provider treats graphics placements and device allocations as that class;
/// the console's actual page classes are not observable here.
pub(super) fn charge_optimal(bytes: usize) {
    add(&GPU_USED, bytes as u64);
}

pub(super) fn release_optimal(bytes: usize) {
    subtract(&GPU_USED, bytes as u64);
}

pub(super) fn add_pages(count: usize) {
    add(&PHYSICAL_PAGES, count as u64);
}

pub(super) fn remove_pages(count: usize) {
    subtract(&PHYSICAL_PAGES, count as u64);
}

fn add(counter: &AtomicU64, value: u64) {
    if value != 0 {
        counter.fetch_add(value, Ordering::AcqRel);
    }
}

fn subtract(counter: &AtomicU64, value: u64) {
    if value == 0 {
        return;
    }
    // A caller can release memory that was never charged (for example a raw
    // HeapAlloc pointer passed to XMemFreeDefault); never wrap the ledger.
    let _ = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |current| Some(current.saturating_sub(value)));
}

fn raise_peak(total: u64) {
    let mut peak = PEAK.load(Ordering::Acquire);
    while total > peak {
        match PEAK.compare_exchange_weak(peak, total, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(observed) => peak = observed,
        }
    }
}

/// For the provider's memory log: all memory the title holds through XMem,
/// and the share of it that is ordinary committed virtual memory. The rest of
/// the process's private commit belongs to Wine, the provider or the driver.
///
/// # Safety
///
/// `out` must be valid for writing two u64s.
#[unsafe(export_name = "TuxBoxTitleMemoryBytes")]
pub(crate) unsafe extern "system" fn title_memory_bytes(out: *mut [u64; 2]) {
    let (virtual_bytes, _) = committed::current();
    let used = USED.load(Ordering::Acquire).saturating_add(virtual_bytes);
    // SAFETY: the caller passes a writable [u64; 2] (`# Safety`).
    unsafe { out.write([used, virtual_bytes]) };
}

/// For the provider's region ledger: the allocation base of every private
/// allocation XMem made for the title. Writes up to `capacity` bases into
/// `out` and returns how many there are, so a caller can retry with room.
///
/// # Safety
///
/// `out` must be valid for writing `capacity` usizes, or null with `capacity` 0.
#[unsafe(export_name = "TuxBoxTitleAllocationBases")]
pub(crate) unsafe extern "system" fn title_allocation_bases(out: *mut usize, capacity: usize) -> usize {
    let mut bases = Vec::new();
    committed::bases(&mut bases);
    crate::virtual_memory::title_bases(&mut bases);
    crate::pools::bases(&mut bases);
    bases.sort_unstable();
    bases.dedup();
    if !out.is_null() {
        let written = bases.len().min(capacity);
        // SAFETY: the caller's `out` holds `capacity` usizes (`# Safety`), and `written <= capacity`.
        unsafe { core::ptr::copy_nonoverlapping(bases.as_ptr(), out, written) };
    }
    bases.len()
}

#[cfg(test)]
#[path = "tests/title_memory.rs"]
mod tests;
