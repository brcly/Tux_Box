//! The distinct views of each registered heap, counted as views change, so
//! that a batch reaching most of a heap visits each distinct view once rather
//! than every descriptor.
//!
//! ProjectScarlett's batches reach ~75,000 placed views of ~1,500 textures in
//! its world (run 362), mostly through programs that index a whole heap.
//! Walking them took ~5 ms a batch, and every later step went through one
//! texture per view. Each registered heap here counts its views by identity
//! (`DescriptorMap::distinct`) and keeps one of each.
use std::cell::{Ref, RefCell};
use std::collections::BTreeMap;
use std::ops::Range;

/// What makes two views the same for a batch: here, the texture a placed view
/// names and whether it is writable.
pub(crate) type Identity = (usize, bool);

pub(super) struct Distinct<V> {
    /// Registered heaps by their first handle.
    heaps: BTreeMap<usize, Heap<V>>,
}

impl<V> Default for Distinct<V> {
    fn default() -> Self {
        Self { heaps: BTreeMap::new() }
    }
}

type Views<V> = BTreeMap<Identity, (V, u32)>;

struct Candidates<V> {
    generation: u64,
    views: Views<V>,
}

pub(super) struct Heap<V> {
    pub(super) end: usize,
    /// One view of each identity, and how many views in the heap have it.
    pub(super) views: Views<V>,
    // Protected by the descriptor map's distinct-heap lock. A gather
    // borrows several heaps at once, but updates one shortlist at a time.
    candidates: RefCell<Option<Candidates<V>>>,
}

impl<V: Clone> Heap<V> {
    fn add(&mut self, identity: Identity, view: &V) {
        let entry = self.views.entry(identity).or_insert_with(|| (view.clone(), 0));
        entry.1 += 1;
        if let Some(candidates) = self.candidates.get_mut() {
            // A descriptor rewrite can introduce an already recent texture.
            // Let the ordinary read check decide for every new identity.
            if entry.1 == 1 {
                candidates.views.insert(identity, entry.clone());
            } else if let Some((_, count)) = candidates.views.get_mut(&identity) {
                *count = entry.1;
            }
        }
    }

    /// Exclude only read-only identities known absent from the recent set.
    /// A new address there invalidates the exclusions for every heap.
    pub(super) fn candidates(&self, generation: u64, maybe: impl Fn(&V) -> bool) -> Ref<'_, Views<V>> {
        let mut cached = self.candidates.borrow_mut();
        if cached.as_ref().is_none_or(|c| c.generation != generation) {
            let views = self
                .views
                .iter()
                .filter(|(id, (view, _))| id.1 || maybe(view))
                .map(|(&id, entry)| (id, entry.clone()))
                .collect();
            *cached = Some(Candidates { generation, views });
        }
        drop(cached);
        Ref::map(self.candidates.borrow(), |c| &c.as_ref().expect("initialized for this generation").views)
    }
}

impl<V> Heap<V> {
    fn take(&mut self, identity: Identity) {
        if let Some((_, count)) = self.views.get_mut(&identity) {
            *count -= 1;
            if let Some(candidates) = self.candidates.get_mut() {
                if *count == 0 {
                    candidates.views.remove(&identity);
                } else if let Some((_, kept)) = candidates.views.get_mut(&identity) {
                    *kept = *count;
                }
            }
            if *count == 0 {
                self.views.remove(&identity);
            }
        }
    }
}

impl<V> Distinct<V> {
    fn heap_of(&mut self, handle: usize) -> Option<&mut Heap<V>> {
        self.heaps.range_mut(..=handle).next_back().map(|(_, heap)| heap).filter(|heap| handle < heap.end)
    }

    /// The view at `handle`, which had `identity`, is gone.
    pub(super) fn take(&mut self, handle: usize, identity: Identity) {
        if let Some(heap) = self.heap_of(handle) {
            heap.take(identity);
        }
    }

    pub(super) fn remove_heap(&mut self, range: Range<usize>) {
        if self.heaps.get(&range.start).is_some_and(|heap| heap.end == range.end) {
            self.heaps.remove(&range.start);
        }
    }

    /// The registered heaps that overlap `range`, by their ranges.
    pub(super) fn overlapping(&self, range: Range<usize>) -> impl Iterator<Item = (Range<usize>, &Heap<V>)> {
        let first = self.heaps.range(..=range.start).next_back().map_or(range.start, |(&start, _)| start);
        self.heaps
            .range(first..range.end)
            .filter(move |(_, heap)| heap.end > range.start)
            .map(|(&start, heap)| (start..heap.end, heap))
    }
}

impl<V: Clone> Distinct<V> {
    /// The view at `handle` now has `identity`.
    pub(super) fn add(&mut self, handle: usize, identity: Identity, view: &V) {
        if let Some(heap) = self.heap_of(handle) {
            heap.add(identity, view);
        }
    }

    /// Registers `range`, counting the `views` already in it.
    pub(super) fn add_heap<'a>(&mut self, range: Range<usize>, views: impl Iterator<Item = (Identity, &'a V)>)
    where
        V: 'a,
    {
        let mut heap = Heap { end: range.end, views: BTreeMap::new(), candidates: RefCell::default() };
        for (identity, view) in views {
            heap.add(identity, view);
        }
        self.heaps.insert(range.start, heap);
    }
}
