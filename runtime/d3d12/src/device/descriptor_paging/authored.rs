//! The version of each view the API wrote into an inline arena, by slot.
//!
//! A copy from a slot holds that slot's lock while it copies, and `preserve`
//! takes it before the host writes the slot, so a record never resolves to a
//! view being replaced. The slots are split over [`STRIPES`] locks: with one
//! lock for the whole heap, every recording thread's descriptor copies waited
//! for each other (run 521: a contended mutex was the title's recording
//! threads' hottest function).
use super::INLINE_BYTES;
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

/// How many locks the slots are split over. Neighbouring slots fall under
/// different ones.
pub(super) const STRIPES: usize = 64;

pub(crate) struct Authored([Mutex<HashMap<usize, u64>>; STRIPES]);

impl Default for Authored {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Mutex::default()))
    }
}

impl Authored {
    fn index(slot: usize) -> usize {
        (slot / INLINE_BYTES) % STRIPES
    }

    /// The versions under the lock of the slot at address `slot`, among them
    /// that slot's.
    pub(super) fn slot(&self, slot: usize) -> MutexGuard<'_, HashMap<usize, u64>> {
        self.0[Self::index(slot)].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The same without waiting, for tests that look at which locks a copy holds.
    #[cfg(test)]
    pub(super) fn try_slot(&self, slot: usize) -> Option<MutexGuard<'_, HashMap<usize, u64>>> {
        self.0[Self::index(slot)].try_lock().ok()
    }
}
