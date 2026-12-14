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

/// An eviction can remove tens of thousands of single-use entries under
/// the views write lock. Only allocate when a view also has a counter.
#[derive(Default)]
pub(crate) enum BufferUses {
    #[default]
    Empty,
    One(BufferUse),
    Many(Vec<BufferUse>),
}

impl BufferUses {
    pub(super) fn push(&mut self, used: BufferUse) {
        match self {
            Self::Empty => *self = Self::One(used),
            Self::One(first) => *self = Self::Many(vec![*first, used]),
            Self::Many(uses) => uses.push(used),
        }
    }

    pub(super) fn as_slice(&self) -> &[BufferUse] {
        match self {
            Self::Empty => &[],
            Self::One(used) => std::slice::from_ref(used),
            Self::Many(uses) => uses,
        }
    }
}

impl Extend<BufferUse> for BufferUses {
    fn extend<T: IntoIterator<Item = BufferUse>>(&mut self, iter: T) {
        for used in iter {
            self.push(used);
        }
    }
}

#[derive(Default)]
pub(super) struct Noted {
    /// The uses of each view that has any.
    handles: BTreeMap<usize, BufferUses>,
    /// Registered heaps by their first handle.
    heaps: BTreeMap<usize, Heap>,
}

struct Heap {
    end: usize,
    counts: Arc<Counts>,
    writes: u64,
    pending: Vec<Edit>,
}

enum Edit {
    Add(BufferUse),
    Take(BufferUse),
}

impl Heap {
    /// A recording thread often rewrites a few views while submission still
    /// reads the counts. Keep those edits in order until the reader lets go
    /// or another batch asks for the heap. Bound the backlog for a long reader.
    fn update(&mut self, uses: &[BufferUse], edit: fn(BufferUse) -> Edit) {
        const MAX_PENDING: usize = 4096;
        let changes = uses.iter().copied().map(edit);
        if Arc::strong_count(&self.counts) > 1 && self.pending.len() + uses.len() <= MAX_PENDING {
            self.pending.extend(changes);
        } else {
            self.apply(changes);
        }
    }

    fn apply(&mut self, changes: impl Iterator<Item = Edit>) {
        let counts = Arc::make_mut(&mut self.counts);
        for change in self.pending.drain(..).chain(changes) {
            match change {
                Edit::Add(used) => {
                    *counts.entry(used).or_insert(0) += 1;
                    self.writes += u64::from(used.writes());
                }
                Edit::Take(used) => Self::take(counts, &mut self.writes, used),
            }
        }
    }

    fn take(counts: &mut Counts, writes: &mut u64, used: BufferUse) {
        if let Some(count) = counts.get_mut(&used) {
            *count -= 1;
            if *count == 0 {
                counts.remove(&used);
            }
            *writes -= u64::from(used.writes());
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
    fn heap_of(heaps: &mut BTreeMap<usize, Heap>, handle: usize) -> Option<&mut Heap> {
        heaps.range_mut(..=handle).next_back().map(|(_, heap)| heap).filter(|heap| handle < heap.end)
    }

    /// The view at `handle` now has `uses`; none removes it.
    pub(super) fn set(&mut self, handle: usize, uses: BufferUses) {
        self.remove(handle);
        if !uses.as_slice().is_empty() {
            self.insert(handle, uses);
        }
    }

    /// Add the nonempty uses of a previously untracked handle.
    pub(super) fn insert(&mut self, handle: usize, uses: BufferUses) {
        if let Some(heap) = Self::heap_of(&mut self.heaps, handle) {
            heap.update(uses.as_slice(), Edit::Add);
        }
        self.handles.insert(handle, uses);
    }

    pub(super) fn remove(&mut self, handle: usize) {
        if let Some(uses) = self.handles.remove(&handle)
            && let Some(heap) = Self::heap_of(&mut self.heaps, handle)
        {
            heap.update(uses.as_slice(), Edit::Take);
        }
    }

    pub(super) fn remove_range(&mut self, range: Range<usize>) {
        if self.handles.is_empty() {
            return;
        }
        let gone = self.handles.extract_if(range.clone(), |_, _| true);
        // Evictions usually clear a run inside one heap. Borrow its counts
        // once unless a reader or earlier edits require the ordered update path.
        if let Some((&start, heap)) = self.heaps.range_mut(..range.end).next_back()
            && start <= range.start
            && range.end <= heap.end
            && heap.pending.is_empty()
            && let Some(counts) = Arc::get_mut(&mut heap.counts)
        {
            for (_, uses) in gone {
                for &used in uses.as_slice() {
                    Heap::take(counts, &mut heap.writes, used);
                }
            }
            return;
        }
        for (handle, uses) in gone {
            if let Some(heap) = Self::heap_of(&mut self.heaps, handle) {
                heap.update(uses.as_slice(), Edit::Take);
            }
        }
    }

    pub(super) fn add_heap(&mut self, range: Range<usize>) {
        let mut heap = Heap { end: range.end, counts: Arc::default(), writes: 0, pending: Vec::new() };
        for uses in self.handles.range(range.clone()).map(|(_, uses)| uses) {
            heap.update(uses.as_slice(), Edit::Add);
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
    pub(super) fn reach(&mut self, ranges: &[Range<usize>]) -> Reach {
        let mut reach = Reach::default();
        let loose = |from: usize, to: usize, reach: &mut Reach| {
            if from < to {
                for uses in self.handles.range(from..to).map(|(_, uses)| uses.as_slice()) {
                    reach.write |= uses.iter().any(|used| used.writes());
                    reach.loose.extend(uses.iter().copied());
                }
            }
        };
        for range in ranges {
            let mut at = range.start;
            let first = self.heaps.range(..=range.start).next_back().map_or(range.start, |(&start, _)| start);
            for (&start, heap) in self.heaps.range_mut(first..range.end).filter(|(_, heap)| heap.end > range.start) {
                if start >= range.start && heap.end <= range.end {
                    loose(at, start, &mut reach);
                    if !heap.pending.is_empty() {
                        heap.apply(std::iter::empty());
                    }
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
