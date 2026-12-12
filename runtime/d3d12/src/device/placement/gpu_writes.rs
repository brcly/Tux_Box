//! Which title memory the GPU may have written.
//!
//! A buffer the title places in its own memory is imported as a host pointer,
//! and the GPU writes it with no CPU store, which no OS write watch sees. A
//! placed texture over pages under such an import is therefore checked on the
//! provider's own records. Every import of title memory is made by
//! `heap::import_buffer_with_heap`, which notes the buffer's range here for
//! as long as the import lives, and every command that can write memory
//! leaves a record in its list's `WrittenRanges`.
//!
//! Those records were made for label waits and do not always name the buffer
//! written, so each import says how far they can be trusted for it
//! ([`Reach`]):
//!
//! - A draw, a dispatch or a ray-tracing command records only that it may
//!   write something. Such a command writes a buffer through an
//!   unordered-access view, which the buffer's flags must allow. A batch with
//!   such a record is taken to write every imported buffer that allows it.
//! - A copy into a buffer records the destination's guest range when its
//!   proxy knows its guest address, which a buffer placed with a layout
//!   (slot 133) does. A buffer placed without one (slot 44) does not: a copy
//!   into it records an unknown write, or a range at the host's address. A
//!   batch with any record at all is taken to write every such buffer.
//!
//! `WrittenRanges` keeps the ranges it was given even when an unknown write
//! is recorded beside them. Should it lose some (it holds a bounded number),
//! the batch is taken to write every imported buffer.
//!
//! Either way only bytes count: a texture that shares 64 KiB pages with an
//! imported buffer, and so its hold, but none of its bytes, is not touched.
//!
//! A batch's writes happen when the GPU gets to them. They stay in flight
//! until the batch's fence completes, and a texture they overlap is checked on
//! every refresh until then, and once more after: a completion is given the
//! next value of a counter when a refresh first sees it, and each texture
//! remembers the counter at its last check. A check that began before a
//! completion was seen has a lower value and is repeated.
use core::ops::Range;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

/// Finished batches remembered. A texture not checked since an older one is
/// taken as written.
const FINISHED: usize = 64;

/// Which recorded writes can reach an imported buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in super::super) enum Reach {
    /// Only writes that name its guest range.
    Named,
    /// Those, and any write through a view nobody resolved.
    Unordered,
    /// Any recorded write: copies into it do not name its guest range.
    Unnamed,
}

struct Batch {
    /// Names the batch to its [`Submitting`]; zero for a test's.
    id: u64,
    ranges: Vec<Range<u64>>,
    /// A command of the batch may have written through a view nobody
    /// resolved.
    unknown: bool,
    /// `ranges` is incomplete.
    lost: bool,
    /// What `fence` reaches when the batch is done. `None` once seen done.
    fence: Option<(ID3D12Fence, u64)>,
    /// The counter value given when a refresh saw the batch done.
    done: u64,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Batch {}

#[derive(Default)]
struct Writes {
    counter: u64,
    in_flight: Vec<Batch>,
    finished: VecDeque<Batch>,
    /// Batches that finished at or below this were forgotten.
    forgotten: u64,
    /// The last [`Submitting`] given out.
    next_id: u64,
    /// Imported buffers a write that names no range can reach, while their
    /// import lives.
    /// Each carries its number in the order noted (`imports`).
    writable: Vec<(Range<u64>, Reach, Weak<dyn Send + Sync>, u64)>,
    /// How many imports have been noted.
    imports: u64,
    /// `writable` as sorted, disjoint ranges per reach, rebuilt when `stale`.
    unnamed: Vec<Range<u64>>,
    unordered: Vec<Range<u64>>,
    named: Vec<Range<u64>>,
    stale: bool,
}

#[cfg(not(test))]
static WRITES: Mutex<Option<Writes>> = Mutex::new(None);

// Each test thread has a record of its own: tests that submit real batches
// run beside the ones that stage writes here.
#[cfg(test)]
thread_local! {
    static WRITES: Mutex<Option<Writes>> = const { Mutex::new(None) };
}

/// Moves on after any change that can make `written_since` true where it
/// was false: a new import, a new batch, or batches seen finished.
#[cfg(not(test))]
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Each test thread has a record of its own (`WRITES`), and so a generation.
#[cfg(test)]
thread_local! {
    static GENERATION: std::sync::atomic::AtomicU64 = const { std::sync::atomic::AtomicU64::new(0) };
}

/// While this stays the same, `written_since` answers as before for a check
/// that began at the same counter.
pub(super) fn generation() -> u64 {
    #[cfg(not(test))]
    return GENERATION.load(std::sync::atomic::Ordering::Acquire);
    #[cfg(test)]
    GENERATION.with(|generation| generation.load(std::sync::atomic::Ordering::Acquire))
}

fn moved_on() {
    #[cfg(not(test))]
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    #[cfg(test)]
    GENERATION.with(|generation| generation.fetch_add(1, std::sync::atomic::Ordering::AcqRel));
}

/// Runs `f` on the record.
fn with<R>(f: impl FnOnce(&mut Option<Writes>) -> R) -> R {
    #[cfg(not(test))]
    return f(&mut WRITES.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(test)]
    WRITES.with(|writes| f(&mut writes.lock().unwrap_or_else(|e| e.into_inner())))
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn merged(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

fn any_overlaps(merged: &[Range<u64>], range: &Range<u64>) -> bool {
    let after = merged.partition_point(|other| other.end <= range.start);
    merged.get(after).is_some_and(|other| other.start < range.end)
}

impl Writes {
    fn merge(&mut self) {
        self.writable.retain(|(_, _, import, _)| import.strong_count() != 0);
        let of = |reach| self.writable.iter().filter(|entry| entry.1 == reach).map(|entry| entry.0.clone()).collect();
        self.unnamed = merged(of(Reach::Unnamed));
        self.unordered = merged(of(Reach::Unordered));
        self.named = merged(of(Reach::Named));
        self.stale = false;
    }

    fn wrote(&self, batch: &Batch, range: &Range<u64>) -> bool {
        batch.ranges.iter().any(|written| overlaps(written, range))
            || any_overlaps(&self.unnamed, range)
            || (batch.unknown || batch.lost) && any_overlaps(&self.unordered, range)
            || batch.lost && any_overlaps(&self.named, range)
    }
}

/// Whether a live import covers any of `range`: the GPU can then read or
/// write title memory there without a CPU access.
pub(super) fn any_import_overlaps(range: &Range<u64>) -> bool {
    let mut found = false;
    with(|writes| {
        if let Some(writes) = writes.as_ref() {
            // The range first: each import's count sits in its own allocation,
            // and most of a long list lies elsewhere (run 394).
            found = writes.writable.iter().any(|(r, _, import, _)| overlaps(r, range) && import.strong_count() != 0);
        }
    });
    found
}

/// The live imports noted after the first `seen`, and how many have been
/// noted in all, which is `seen` for the next call.
pub(super) fn imports_since(seen: u64) -> (Vec<Range<u64>>, u64) {
    with(|writes| {
        let Some(writes) = writes.as_ref() else { return (Vec::new(), seen) };
        // `writable` stays in the order noted.
        let after = writes.writable.partition_point(|entry| entry.3 <= seen);
        let live = writes.writable[after..].iter().filter(|(_, _, import, _)| import.strong_count() != 0);
        (live.map(|entry| entry.0.clone()).collect(), writes.imports)
    })
}

/// Notes an imported buffer at `range`, which the GPU can write for as long
/// as `import` lives.
pub(in super::super) fn writable<T: Send + Sync + 'static>(range: Range<u64>, reach: Reach, import: &Arc<T>) {
    with(|writes| {
        let writes = writes.get_or_insert_default();
        if writes.writable.len() >= 4096 && !writes.stale {
            // Drop the imports that have gone before the list grows further.
            writes.merge();
        }
        let owner = Arc::downgrade(import);
        writes.imports += 1;
        let number = writes.imports;
        writes.writable.push((range, reach, owner, number));
        writes.stale = true;
        moved_on();
    })
}

/// A batch's writes, in flight from before its lists are executed: the queue
/// can run them, and a label after them release another queue, before the
/// submitting thread gets back. They are done once [`Self::submitted`] has
/// named the batch's fence and it has been reached. One dropped without a
/// fence stays in flight, as its lists may have reached the GPU.
#[must_use]
pub(crate) struct Submitting(u64);

/// Notes a batch about to be executed with write records: the `ranges` they
/// name, which are incomplete when `lost`, and whether one was `unknown`.
pub(crate) fn submitting(ranges: &[Range<u64>], lost: bool, unknown: bool) -> Submitting {
    with(|writes| {
        let writes = writes.get_or_insert_default();
        writes.next_id += 1;
        let id = writes.next_id;
        writes.in_flight.push(Batch { id, ranges: ranges.to_vec(), unknown, lost, fence: None, done: u64::MAX });
        moved_on();
        Submitting(id)
    })
}

impl Submitting {
    /// The batch's writes are done when `fence` reaches `value`.
    pub(crate) fn submitted(self, fence: &ID3D12Fence, value: u64) {
        with(|writes| {
            if let Some(batch) =
                writes.as_mut().and_then(|writes| writes.in_flight.iter_mut().find(|batch| batch.id == self.0))
            {
                batch.fence = Some((fence.clone(), value));
            }
        })
    }
}

/// Starts a refresh: batches whose fence has completed are finished from here
/// on. Returns the counter for `Seen`.
pub(super) fn begin() -> u64 {
    with(|writes| {
        let Some(writes) = writes.as_mut() else { return 0 };
        if writes.stale {
            writes.merge();
        }
        let mut index = 0;
        while index < writes.in_flight.len() {
            let batch = &writes.in_flight[index];
            let done = match &batch.fence {
                // A lost device reports `u64::MAX`.
                // SAFETY: the fence is a live COM object.
                Some((fence, value)) => (unsafe { fence.GetCompletedValue() }) >= *value,
                // Not yet given a fence (`Submitting`), or a test's batch
                // until the test ends it.
                None => batch.done != u64::MAX,
            };
            if !done {
                index += 1;
                continue;
            }
            let mut batch = writes.in_flight.swap_remove(index);
            writes.counter += 1;
            batch.done = writes.counter;
            batch.fence = None;
            writes.finished.push_back(batch);
            if writes.finished.len() > FINISHED
                && let Some(old) = writes.finished.pop_front()
            {
                writes.forgotten = old.done;
            }
            moved_on();
        }
        writes.counter
    })
}

/// Whether the GPU may have written `range` since a check that began at
/// counter `seen`, or may yet: a batch in flight, or one that finished later.
pub(super) fn written_since(range: &Range<u64>, seen: u64) -> bool {
    with(|writes| {
        let Some(writes) = writes.as_ref() else { return false };
        seen < writes.forgotten
            || writes.in_flight.iter().any(|batch| writes.wrote(batch, range))
            || writes
                .finished
                .iter()
                .rev()
                .take_while(|batch| batch.done > seen)
                .any(|batch| writes.wrote(batch, range))
    })
}

/// [`written_since`] for a check made at every batch. When nothing wrote
/// `ranges` up to `now`, this check's [`begin`], `seen` moves on to `now`: the
/// next check need not look further back. Without that, an image nobody writes
/// is taken as written once `FINISHED` batches have finished since its gather.
pub(super) fn written_any_since_moving(ranges: &[Range<u64>], seen: &mut u64, now: u64) -> bool {
    if ranges.iter().any(|range| written_since(range, *seen)) {
        return true;
    }
    *seen = (*seen).max(now);
    false
}

/// Pending buffer stores can reach a remapped texture through another VA.
pub(super) fn completed() -> bool {
    begin();
    with(|writes| writes.as_ref().is_none_or(|writes| writes.in_flight.is_empty()))
}

#[cfg(test)]
pub(super) fn reset() {
    with(|writes| *writes = None);
    moved_on();
}

/// A batch in flight with no fence to wait for, which `finish` ends.
#[cfg(test)]
pub(super) fn submitted_for_test(ranges: &[Range<u64>], unknown: bool) {
    with(|writes| {
        let writes = writes.get_or_insert_default();
        writes.in_flight.push(Batch {
            id: 0,
            ranges: ranges.to_vec(),
            unknown,
            lost: false,
            fence: None,
            done: u64::MAX,
        });
        moved_on();
    })
}

/// The test batches are done at the next `begin`.
#[cfg(test)]
pub(super) fn finish() {
    with(|writes| {
        for batch in &mut writes.get_or_insert_default().in_flight {
            batch.done = 0;
        }
    })
}

#[cfg(test)]
#[path = "../../tests/device/placement/gpu_writes.rs"]
mod tests;

#[cfg(test)]
pub(super) fn writable_for_test(range: Range<u64>, reach: Reach) {
    with(|writes| {
        let writes = writes.get_or_insert_default();
        let list = match reach {
            Reach::Unnamed => &mut writes.unnamed,
            Reach::Unordered => &mut writes.unordered,
            Reach::Named => &mut writes.named,
        };
        list.push(range);
        list.sort_unstable_by_key(|range| range.start);
        moved_on();
    })
}
