//! Slots for a new inline table, with an eviction pass's view tracking
//! cleared while the tables lock is free.
//!
//! A pass frees a sixteenth of the visible heap at once, ~9,500 tables, and
//! clearing their slots' tracked views was half of the 730 ms per 5 s the
//! passes held the write lock, with every recording thread waiting (run 524).
//! The evicted slots are this thread's until their tracking is cleared: they
//! join the free spans only after, so no other table can take them before.
use super::*;

#[cfg(test)]
thread_local! {
    /// Called as an eviction pass clears its slots' view tracking.
    pub(super) static ON_CLEAR: std::cell::Cell<Option<fn(&Arena)>> = const { std::cell::Cell::new(None) };
}

impl Arena {
    /// `length` contiguous slots for a new table, which no record vouches for.
    pub(super) fn fresh_slots(&self, length: u32, retired: &mut RetiredViews) -> Result<u32> {
        let freed = {
            let mut tables = self.tables_mut();
            if let Some(slot) = tables.try_alloc_contiguous(self.limit, length) {
                return Ok(tables.unvouched(self, slot, length));
            }
            tables.retire_completed(self);
            if let Some(slot) = tables.try_alloc_contiguous(self.limit, length) {
                return Ok(tables.unvouched(self, slot, length));
            }
            tables.evict_detached(self, length)
        };
        #[cfg(test)]
        if let Some(hook) = ON_CLEAR.get() {
            hook(self);
        }
        self.clear_host_tracking_spans(&freed, retired);
        let mut tables = self.tables_mut();
        let tables = &mut *tables;
        for &(slot, count) in &freed {
            tables.free.free(slot, count, &mut tables.used);
        }
        // Another thread may have taken the room meanwhile: the pass under
        // the lock evicts again.
        let slot = match tables.try_alloc_contiguous(self.limit, length) {
            Some(slot) => slot,
            None => tables.allocate_contiguous(self, length, retired)?,
        };
        Ok(tables.unvouched(self, slot, length))
    }
}

impl Tables {
    /// `slot`, after dropping any record of an earlier table there.
    fn unvouched(&mut self, arena: &Arena, slot: u32, length: u32) -> u32 {
        if arena.inline && !self.resident_records.is_empty() {
            let range = slot as usize..(slot + length) as usize;
            self.resident_records.extract_if(range, |_, _| true).for_each(drop);
        }
        slot
    }

    /// Evict the least recently used unpinned tables until the free room and
    /// the evicted slots together reach the reserve, and return the evicted
    /// slots without freeing them.
    fn evict_detached(&mut self, arena: &Arena, length: u32) -> Vec<(u32, u32)> {
        let reserve = (arena.limit / EVICTION_RESERVE_FRACTION).max(length);
        let mut room = self.room(arena);
        let mut freed = Vec::new();
        let mut cursor: Option<(u64, (u32, u32))> = None;
        while room < reserve {
            let next = match cursor {
                None => self.lru.iter().next().copied(),
                Some(after) => {
                    self.lru.range((std::ops::Bound::Excluded(after), std::ops::Bound::Unbounded)).next().copied()
                }
            };
            let Some((used, key)) = next else { break };
            cursor = Some((used, key));
            let entry = &self.ranges[&key];
            // Used under the read lock since it was queued: it goes back in
            // its place, and this pass meets it again only if it gets there.
            let latest = entry.used.load(Ordering::Relaxed);
            if latest > used {
                self.touch(key, latest);
                continue;
            }
            if entry.pinned() || entry.direct_pinned {
                continue;
            }
            let victim = self.remove_entry(arena, key).expect("victim key exists");
            if arena.inline && !self.resident_records.is_empty() {
                let start = victim.slot as usize;
                self.resident_records.extract_if(start..start + key.1 as usize, |_, _| true).for_each(drop);
            }
            freed.push((victim.slot, key.1));
            room += key.1;
        }
        freed
    }
}
