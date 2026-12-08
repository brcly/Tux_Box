//! The buffer uses of a descriptor map's views, kept up to date as views
//! change, so that a batch reads what its heaps reach without collecting it.
//!
//! ProjectScarlett's heaps hold ~180,000 buffer views in its world, ~100,000
//! distinct uses, and the title rewrites some of them between every two
//! batches. Collecting the uses at each batch took ~80 ms. Each registered
//! heap here counts the uses of its views instead, and a batch takes a shared
//! reference to those counts.
use crate::device::shader_buffers::BufferUse;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// How many views in a heap have each use.
pub(crate) type Counts = BTreeMap<BufferUse, u32>;

#[derive(Default)]
pub(super) struct Noted {
    /// The uses of each view that has any.
    handles: BTreeMap<usize, Vec<BufferUse>>,
    /// Registered heaps by their first handle.
    heaps: BTreeMap<usize, Heap>,
}

struct Heap {
    end: usize,
    counts: Arc<Counts>,
    writes: u64,
}

impl Heap {
    fn add(&mut self, uses: &[BufferUse]) {
        let counts = Arc::make_mut(&mut self.counts);
        for used in uses {
            *counts.entry(*used).or_insert(0) += 1;
            self.writes += u64::from(used.writes());
        }
    }

    fn take(&mut self, uses: &[BufferUse]) {
        let counts = Arc::make_mut(&mut self.counts);
        for used in uses {
            if let Some(count) = counts.get_mut(used) {
                *count -= 1;
                if *count == 0 {
                    counts.remove(used);
                }
                self.writes -= u64::from(used.writes());
            }
        }
    }
}

/// The uses a batch's heap ranges reach: whole heaps by reference, and the
/// views of any part of a range no whole heap covers.
#[derive(Default)]
pub(crate) struct Reach {
    pub(crate) heaps: Vec<Arc<Counts>>,
    pub(crate) loose: BTreeSet<BufferUse>,
    pub(crate) write: bool,
}

impl Reach {
    /// Every use from `first` up to `end`, a use possibly more than once.
    pub(crate) fn range(&self, first: BufferUse, end: BufferUse) -> impl Iterator<Item = &BufferUse> {
        self.heaps
            .iter()
            .flat_map(move |counts| counts.range(first..end).map(|(used, _)| used))
            .chain(self.loose.range(first..end))
    }
}

impl Noted {
    fn heap_of(&mut self, handle: usize) -> Option<&mut Heap> {
        self.heaps.range_mut(..=handle).next_back().map(|(_, heap)| heap).filter(|heap| handle < heap.end)
    }

    /// The view at `handle` now has `uses`; none removes it.
    pub(super) fn set(&mut self, handle: usize, uses: Vec<BufferUse>) {
        self.remove(handle);
        if uses.is_empty() {
            return;
        }
        if let Some(heap) = self.heap_of(handle) {
            heap.add(&uses);
        }
        self.handles.insert(handle, uses);
    }

    pub(super) fn remove(&mut self, handle: usize) {
        if let Some(uses) = self.handles.remove(&handle)
            && let Some(heap) = self.heap_of(handle)
        {
            heap.take(&uses);
        }
    }

    pub(super) fn remove_range(&mut self, range: Range<usize>) {
        let gone: Vec<_> = self.handles.extract_if(range, |_, _| true).collect();
        for (handle, uses) in gone {
            if let Some(heap) = self.heap_of(handle) {
                heap.take(&uses);
            }
        }
    }

    pub(super) fn add_heap(&mut self, range: Range<usize>) {
        let mut heap = Heap { end: range.end, counts: Arc::default(), writes: 0 };
        for uses in self.handles.range(range.clone()).map(|(_, uses)| uses) {
            heap.add(uses);
        }
        self.heaps.insert(range.start, heap);
    }

    pub(super) fn remove_heap(&mut self, range: Range<usize>) {
        if self.heaps.get(&range.start).is_some_and(|heap| heap.end == range.end) {
            self.heaps.remove(&range.start);
        }
    }

    pub(super) fn handles(&self, range: Range<usize>) -> impl Iterator<Item = usize> + '_ {
        self.handles.range(range).map(|(&handle, _)| handle)
    }

    /// What the views in `ranges`, which must not overlap, reach.
    pub(super) fn reach(&self, ranges: &[Range<usize>]) -> Reach {
        let mut reach = Reach::default();
        let loose = |from: usize, to: usize, reach: &mut Reach| {
            if from < to {
                for uses in self.handles.range(from..to).map(|(_, uses)| uses) {
                    reach.write |= uses.iter().any(|used| used.writes());
                    reach.loose.extend(uses.iter().copied());
                }
            }
        };
        for range in ranges {
            let mut at = range.start;
            let first = self.heaps.range(..=range.start).next_back().map_or(range.start, |(&start, _)| start);
            for (&start, heap) in self.heaps.range(first..range.end).filter(|(_, heap)| heap.end > range.start) {
                if start >= range.start && heap.end <= range.end {
                    loose(at, start, &mut reach);
                    reach.write |= heap.writes != 0;
                    reach.heaps.push(heap.counts.clone());
                    at = heap.end;
                }
            }
            loose(at, range.end, &mut reach);
        }
        reach
    }
}
