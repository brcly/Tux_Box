//! Bytes the provider's own code holds on the heap, for the memory ledger.
//!
//! The ledger's driver figures (`device::charges`) leave out what the
//! provider keeps for itself: pipeline recipes, shader bytes, copies of title
//! data. Every Rust allocation here goes through this counter, which adds
//! one relaxed atomic per allocation and free.
//!
//! Counting follows the same gate as the ledger that reads it: `TUXBOX_LOG`,
//! which the launcher sets before the process starts. It is the only reader
//! of `held()`, so with no `TUXBOX_LOG` the allocator forwards to the system
//! heap without touching the counter at all — the per-allocation atomics are
//! not free on the title's hot path.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);

/// Whether the ledger counts allocations. Read once; the launcher sets
/// `TUXBOX_LOG` before the process starts, and the value cannot change mid-run.
fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TUXBOX_LOG").is_some())
}

// SAFETY: every call forwards to `System` with the same layout; the counter
// only records sizes when the meter is on.
unsafe impl GlobalAlloc for Counting {
    /// # Safety
    ///
    /// As `GlobalAlloc::alloc`.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's `layout` meets `GlobalAlloc::alloc`'s contract, which `System` shares.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() && counting() {
            HELD.fetch_add(layout.size(), Ordering::Relaxed);
        }
        pointer
    }

    /// # Safety
    ///
    /// As `GlobalAlloc::alloc_zeroed`.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's `layout` meets `GlobalAlloc::alloc_zeroed`'s contract, which `System` shares.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() && counting() {
            HELD.fetch_add(layout.size(), Ordering::Relaxed);
        }
        pointer
    }

    /// # Safety
    ///
    /// As `GlobalAlloc::dealloc`.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` came from this allocator, so from `System`, with `layout` (the caller's
        // contract).
        unsafe { System.dealloc(pointer, layout) };
        if counting() {
            HELD.fetch_sub(layout.size(), Ordering::Relaxed);
        }
    }

    /// # Safety
    ///
    /// As `GlobalAlloc::realloc`.
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: `pointer` came from this allocator, so from `System`, with `layout`, and `size` meets
        // `realloc`'s contract (the caller's).
        let moved = unsafe { System.realloc(pointer, layout, size) };
        if !moved.is_null() && counting() {
            HELD.fetch_add(size, Ordering::Relaxed);
            HELD.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        moved
    }
}

// Miri runs allocations itself; through this wrapper it trips over std's Windows allocator header
// reads, which only Miri's aliasing model rejects.
#[cfg_attr(not(miri), global_allocator)]
static ALLOCATOR: Counting = Counting;

/// Bytes the provider holds on the heap now, or zero while the meter is off
/// (no `TUXBOX_LOG`).
pub(crate) fn held() -> usize {
    HELD.load(Ordering::Relaxed)
}

#[cfg(test)]
#[path = "tests/heap_meter.rs"]
mod tests;
