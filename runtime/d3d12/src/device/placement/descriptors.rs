//! Track only descriptors with additional guest state, such as placed SRVs and stencil DSVs.
use super::lock;
use crate::device::descriptor_paging::descriptor_lock;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    ops::Range,
    sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak},
    time::{Duration, Instant},
};

mod distinct;
mod noted;
use noted::BufferUses;
pub(crate) use noted::Reach;
use windows::Win32::Graphics::Direct3D12::*;

pub(crate) type Views<T> = DescriptorMap<Weak<T>>;
pub(crate) type HeapViews<T> = DescriptorRange<Weak<T>>;

/// The second field keeps values replaced in a descriptor slot alive for
/// [`RETIRE_GRACE`]. A descriptor write is immediate on the CPU timeline, but
/// command lists that already reference the old descriptor may still be
/// running on the GPU. On the console the old view names guest memory that
/// stays mapped; here its backing (an imported buffer or placed texture) would
/// be released under the running dispatch, an SM MMU fault (Xid 13).
///
/// The third field holds the buffer uses the fourth finds in each value, by
/// handle and summed per heap (`noted`). It changes only with the first
/// field's lock held.
///
/// The first field is read-locked by walks and by copies that move no
/// tracked view, which the title's recording threads make by the hundred
/// thousand a second (run 523); anything that changes it takes it for writing.
///
/// The fifth field counts the views of each heap by the identity the sixth
/// finds in each value (`distinct`), under the same lock.
pub(crate) struct DescriptorMap<V>(
    RwLock<BTreeMap<usize, V>>,
    Mutex<VecDeque<(Instant, V)>>,
    Mutex<noted::Noted>,
    fn(&V, &mut BufferUses),
    Mutex<distinct::Distinct<V>>,
    Option<fn(&V) -> distinct::Identity>,
);

fn shared<T>(value: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    descriptor_lock(|| value.try_read(), || value.read())
}

fn exclusive<T>(value: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    descriptor_lock(|| value.try_write(), || value.write())
}

const RETIRE_GRACE: Duration = Duration::from_secs(3);

impl<V: 'static> Default for DescriptorMap<V> {
    fn default() -> Self {
        Self::noting(|_, _| {})
    }
}

impl<V: 'static> DescriptorMap<V> {
    /// A map that keeps the buffer uses `uses` finds in its values.
    pub(crate) fn noting(uses: fn(&V, &mut BufferUses)) -> Self {
        Self(Default::default(), Default::default(), Default::default(), uses, Default::default(), None)
    }

    fn identity(&self, value: &V) -> Option<distinct::Identity> {
        self.5.map(|identity| identity(value))
    }

    fn uses(&self, value: &V) -> BufferUses {
        let mut uses = BufferUses::default();
        (self.3)(value, &mut uses);
        uses
    }

    /// The views held for reading, as a walk over them holds them.
    #[cfg(test)]
    pub(crate) fn reading(&self) -> impl Drop + '_ {
        shared(&self.0)
    }

    /// What the views in `ranges` reach.
    pub(crate) fn reach(&self, ranges: &[Range<usize>]) -> Reach {
        let _views = shared(&self.0);
        lock(&self.2).reach(&coalesce(ranges))
    }

    /// Hold replaced values until in-flight GPU work has finished with them.
    fn retire(&self, replaced: impl IntoIterator<Item = V>) {
        // Dropped outside the lock: a backing's Drop takes other registries' locks.
        drop(self.retire_deferred(replaced));
    }

    fn retire_deferred(&self, replaced: impl IntoIterator<Item = V>) -> Vec<V> {
        let mut queue = lock(&self.1);
        // Timestamp under the lock so concurrent writers append in time order.
        let now = Instant::now();
        queue.extend(replaced.into_iter().map(|v| (now, v)));
        // Check the front once per write and visit each expired view only once.
        let expired = queue.iter().take_while(|(at, _)| now.duration_since(*at) >= RETIRE_GRACE).count();
        queue.drain(..expired).map(|(_, v)| v).collect()
    }

    /// Remove host view tracking for an evicted visible descriptor span,
    /// returning any expired retired entries for the caller to drop outside external locks.
    pub(crate) fn clear_deferred(&self, stride: usize, dst: usize, count: u32) -> Vec<V> {
        if count == 0 || stride == 0 {
            return Vec::new();
        }
        let Some(end) = (count as usize).checked_mul(stride).and_then(|span| dst.checked_add(span)) else {
            return Vec::new();
        };
        // Null views clear all three tracking maps. An untracked slot
        // need not wait for a reader walking the heap.
        if count == 1 && !shared(&self.0).contains_key(&dst) {
            return Vec::new();
        }
        let removed: Vec<V> = {
            let mut views = exclusive(&self.0);
            if views.is_empty() {
                return Vec::new();
            }
            lock(&self.2).remove_range(dst..end);
            let mut distinct = lock(&self.4);
            views
                .extract_if(dst..end, |_, _| true)
                .map(|(handle, v)| {
                    if let Some(identity) = self.identity(&v) {
                        distinct.take(handle, identity);
                    }
                    v
                })
                .collect()
        };
        if removed.is_empty() { Vec::new() } else { self.retire_deferred(removed) }
    }

    /// `clear_deferred` for many `(first handle, count)` spans at once, in any
    /// order: the locks are taken once, and adjacent spans clear as one range.
    /// An eviction pass frees thousands of tables, mostly next to each other.
    pub(crate) fn clear_spans_deferred(&self, stride: usize, spans: &mut Vec<(usize, u32)>) -> Vec<V> {
        spans.retain(|(_, count)| *count != 0);
        if spans.is_empty() || stride == 0 {
            return Vec::new();
        }
        let ranges: Vec<Range<usize>> =
            spans.iter().map(|&(dst, count)| dst..dst.saturating_add(count as usize * stride)).collect();
        let ranges = coalesce(&ranges);
        let slots: usize = ranges.iter().map(|range| range.len().div_ceil(stride)).sum();
        let removed: Vec<V> = {
            let mut views = exclusive(&self.0);
            if views.is_empty() {
                return Vec::new();
            }
            let mut noted = lock(&self.2);
            let mut distinct = self.5.map(|identity| (identity, lock(&self.4)));
            // Avoid repeatedly moving the retired views as the vector grows.
            // A sparse map can hold far fewer views than the evicted spans.
            let mut removed = Vec::with_capacity(slots.min(views.len()));
            for range in ranges {
                noted.remove_range(range.clone());
                removed.extend(views.extract_if(range, |_, _| true).map(|(handle, v)| {
                    if let Some((identity, index)) = &mut distinct {
                        index.take(handle, identity(&v));
                    }
                    v
                }));
            }
            removed
        };
        if removed.is_empty() { Vec::new() } else { self.retire_deferred(removed) }
    }
}

pub(crate) struct DescriptorRange<V> {
    views: Arc<DescriptorMap<V>>,
    pub(crate) range: Range<usize>,
}

impl<V: 'static> DescriptorRange<V> {
    #[allow(dead_code)]
    pub(crate) fn clear(&self, stride: usize, dst: usize, count: u32) {
        drop(self.clear_deferred(stride, dst, count));
    }

    pub(crate) fn clear_deferred(&self, stride: usize, dst: usize, count: u32) -> Vec<V> {
        self.views.clear_deferred(stride, dst, count)
    }

    pub(crate) fn clear_spans_deferred(&self, stride: usize, spans: &mut Vec<(usize, u32)>) -> Vec<V> {
        self.views.clear_spans_deferred(stride, spans)
    }
}

impl<V: Clone + 'static> DescriptorRange<V> {
    /// Capture one native slot while the caller still holds its source version.
    pub(crate) fn capture(&self, src: usize) -> Option<V> {
        self.views.lookup(src)
    }

    /// Publish a new table's private native slots with one write lock. A slot
    /// can occur more than once when active ranges overlap. Apply in copy order.
    pub(crate) fn publish_slots(&self, slots: Vec<(usize, Option<V>)>) -> Vec<V> {
        if slots.iter().all(|(_, value)| value.is_none()) {
            let views = shared(&self.views.0);
            if views.is_empty() || slots.iter().all(|(handle, _)| !views.contains_key(handle)) {
                return Vec::new();
            }
        }
        let mut replaced = Vec::new();
        {
            let mut views = exclusive(&self.views.0);
            for (handle, value) in slots {
                if let Some(old) = self.views.replace(&mut views, handle, value) {
                    replaced.push(old);
                }
            }
        }
        if replaced.is_empty() { Vec::new() } else { self.views.retire_deferred(replaced) }
    }

    pub(crate) fn copy_to_deferred(&self, stride: usize, dst: usize, src: usize, count: u32) -> Vec<V> {
        self.views.copy_deferred(stride, std::iter::once((dst, count)), std::iter::once((src, count)))
    }
}

impl<V> Drop for DescriptorRange<V> {
    fn drop(&mut self) {
        let mut views = exclusive(&self.views.0);
        let mut noted = lock(&self.views.2);
        noted.remove_range(self.range.clone());
        noted.remove_heap(self.range.clone());
        drop(noted);
        lock(&self.views.4).remove_heap(self.range.clone());
        views.extract_if(self.range.clone(), |_, _| true).for_each(drop);
    }
}

impl<T: 'static> Views<T> {
    pub(crate) fn get(&self, handle: usize) -> Option<Arc<T>> {
        shared(&self.0).get(&handle)?.upgrade()
    }

    pub(crate) fn set(&self, handle: usize, value: Option<&Arc<T>>) {
        self.store(handle, value.map(Arc::downgrade));
    }

    pub(crate) fn preceding(&self, address: usize) -> Option<Arc<T>> {
        shared(&self.0).range(..=address).next_back()?.1.upgrade()
    }

    /// Up to `limit` live entries at or below `address`, nearest first.
    pub(crate) fn preceding_entries(&self, address: usize, limit: usize) -> Vec<Arc<T>> {
        shared(&self.0).range(..=address).rev().filter_map(|(_, entry)| entry.upgrade()).take(limit).collect()
    }

    pub(crate) fn remove_if(&self, handle: usize, value: *const T) {
        let mut entries = exclusive(&self.0);
        if entries.get(&handle).is_some_and(|entry| entry.as_ptr() == value) {
            if let Some(identity) = entries.remove(&handle).and_then(|entry| self.identity(&entry)) {
                lock(&self.4).take(handle, identity);
            }
            lock(&self.2).remove(handle);
        }
    }
}

pub(crate) struct PlacedView<T = super::Texture> {
    texture: Weak<T>,
    writable: bool,
}

impl<T> PlacedView<T> {
    pub(crate) fn texture(&self) -> Option<Arc<T>> {
        self.texture.upgrade()
    }
}

/// How `gather` narrows the reach only noting programs have (`read_residency`).
pub(crate) struct Narrow<'a, T> {
    /// Whether the texture at an address may have been read lately. A view of
    /// one that cannot have been is left out without its texture being touched.
    pub(crate) maybe: &'a dyn Fn(*const T) -> bool,
    /// Whether a texture that may have been read lately was.
    pub(crate) keep: &'a dyn Fn(&T) -> bool,
    /// A generation of the recent address set and the count of unread views.
    /// Without a stable address set each walk checks every identity.
    pub(super) index: Option<(u64, &'a std::cell::Cell<u64>)>,
}

impl<T> Clone for Narrow<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Narrow<'_, T> {}

impl<T> Clone for PlacedView<T> {
    fn clone(&self) -> Self {
        Self { texture: self.texture.clone(), writable: self.writable }
    }
}

/// Sort `ranges` and join those that overlap or touch.
fn coalesce(ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut sorted: Vec<_> = ranges.iter().filter(|r| r.start < r.end).cloned().collect();
    sorted.sort_unstable_by_key(|r| r.start);
    let mut joined: Vec<Range<usize>> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match joined.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => joined.push(range),
        }
    }
    joined
}

/// The parts of `ranges` outside `covered`. Both are coalesced.
fn outside(ranges: &[Range<usize>], covered: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    for range in ranges {
        let mut start = range.start;
        let first = covered.partition_point(|c| c.end <= start);
        for c in covered[first..].iter().take_while(|c| c.start < range.end) {
            if start < c.start {
                parts.push(start..c.start);
            }
            start = start.max(c.end);
        }
        if start < range.end {
            parts.push(start..range.end);
        }
    }
    parts
}

impl<T: 'static> DescriptorMap<PlacedView<T>> {
    /// The placed textures with a writable view in `read` outside `sampled`:
    /// what `gather` takes as only read where a view could write it.
    pub(crate) fn doubted(&self, sampled: &[Range<usize>], read: &[Range<usize>]) -> Vec<Arc<T>> {
        let read = outside(&coalesce(read), &coalesce(sampled));
        let views = shared(&self.0);
        read.iter()
            .flat_map(|heap| views.range(heap.clone()))
            .filter(|(_, view)| view.writable)
            .filter_map(|(_, view)| view.texture.upgrade())
            .collect()
    }

    pub(crate) fn set(&self, handle: usize, texture: Option<&Arc<T>>, writable: bool) {
        self.store(handle, texture.map(|t| PlacedView { texture: Arc::downgrade(t), writable }));
    }

    /// The writable views in `ranges`, by handle in ascending order: the
    /// textures a batch's heap write bitmaps can name (`heap_writes`).
    pub(crate) fn writable(&self, ranges: &[Range<usize>], out: &mut Vec<(usize, Arc<T>)>) {
        let views = shared(&self.0);
        for heap in &coalesce(ranges) {
            out.extend(
                views
                    .range(heap.clone())
                    .filter(|(_, view)| view.writable)
                    .filter_map(|(&handle, view)| Some((handle, view.texture.upgrade()?))),
            );
        }
    }

    /// The placed textures viewed in the participating heaps of a batch.
    /// A writable view in `sampled` is a write. Every view in `read` is a
    /// read: the batch cannot write through those ranges.
    ///
    /// Every list of a batch that indexes a heap directly names the whole
    /// heap, so the ranges repeat. Each descriptor is visited once.
    /// `fed` is reach only programs that note their reads have (`read_residency`):
    /// with `narrow`, a view there joins the batch only where `keep` says its
    /// texture was read lately. Otherwise it is a read reach like `read`.
    ///
    /// Where one list reaches most of a registered heap, only the rest of the
    /// heap is walked, and that list takes the heap's distinct views whose
    /// count the walk did not use up (`distinct`): each texture comes once
    /// there, not once a view. Elsewhere it comes once a view.
    pub(crate) fn gather(
        &self,
        sampled: &[Range<usize>],
        read: &[Range<usize>],
        fed: &[Range<usize>],
        narrow: Option<Narrow<'_, T>>,
        reads: &mut Vec<Arc<T>>,
        writes: &mut Vec<Arc<T>>,
    ) {
        if sampled.is_empty() && read.is_empty() && fed.is_empty() {
            return;
        }
        let sampled = coalesce(sampled);
        // A writable view sampled elsewhere is still written there.
        let read = outside(&coalesce(read), &sampled);
        let mut reached = sampled.clone();
        reached.extend(read.iter().cloned());
        let reached = coalesce(&reached);
        // Reach the noted programs share with others is not narrowed.
        let fed = outside(&coalesce(fed), &reached);
        let lists = [sampled, read, fed];
        let mut emit = |list: usize, view: &PlacedView<T>| -> bool {
            // Upgrading a view's texture writes its count: a walk of a whole
            // heap touches every texture there, though narrowing keeps few.
            let narrowed = narrow.filter(|_| list == 2 && !view.writable);
            if let Some(narrow) = narrowed
                && !(narrow.maybe)(view.texture.as_ptr())
            {
                if let Some((_, unread)) = narrow.index {
                    unread.set(unread.get() + 1);
                }
                return false;
            }
            let Some(texture) = view.texture.upgrade() else { return false };
            match list {
                0 if view.writable => writes.push(texture),
                0 | 1 => reads.push(texture),
                _ if narrowed.is_none_or(|narrow| (narrow.keep)(&texture)) => reads.push(texture),
                _ => return false,
            }
            true
        };
        let views = shared(&self.0);
        let distinct = lock(&self.4);
        let all = coalesce(&lists.concat());
        // The registered heaps one list reaches most of, with that list. A
        // map made without identities counts nothing.
        let mut whole: Vec<(Range<usize>, usize, &distinct::Heap<PlacedView<T>>)> = Vec::new();
        for range in all.iter().filter(|_| self.5.is_some()) {
            for (heap, counted) in distinct.overlapping(range.clone()) {
                if whole.last().is_some_and(|(last, ..)| last.start == heap.start) {
                    continue;
                }
                let inside = lists.iter().map(|list| covered(list, &heap));
                let Some((list, most)) = inside.enumerate().max_by_key(|&(_, most)| most) else { continue };
                if most * 2 > heap.end - heap.start {
                    whole.push((heap, list, counted));
                }
            }
        }
        let heaps: Vec<Range<usize>> = whole.iter().map(|(heap, ..)| heap.clone()).collect();
        for (list, ranges) in lists.iter().enumerate() {
            for range in outside(ranges, &heaps) {
                for (_, view) in views.range(range) {
                    emit(list, view);
                }
            }
        }
        for (heap, chosen, counted) in &whole {
            // The rest of the heap: the other lists' parts, then what no list reaches.
            let mut walked: HashMap<distinct::Identity, u32> = HashMap::new();
            let mut walk = |range: Range<usize>, list: Option<usize>| {
                for (_, view) in views.range(range) {
                    if let Some(identity) = self.identity(view) {
                        *walked.entry(identity).or_default() += 1;
                    }
                    if let Some(list) = list {
                        emit(list, view);
                    }
                }
            };
            for (list, ranges) in lists.iter().enumerate().filter(|(list, _)| list != chosen) {
                for range in within(ranges, heap) {
                    walk(range, Some(list));
                }
            }
            for range in outside(std::slice::from_ref(heap), &all) {
                walk(range, None);
            }
            // A read takes a texture once, whether its views are writable or not.
            let mut last = None;
            let candidates = narrow.filter(|_| *chosen == 2).and_then(|narrow| {
                let (generation, unread) = narrow.index?;
                let kept = counted.candidates(generation, |view| (narrow.maybe)(view.texture.as_ptr()));
                // Identities entirely outside this list have already been
                // accounted for in the walk of the other ranges.
                let outside = walked
                    .iter()
                    .filter(|(id, n)| {
                        !kept.contains_key(id) && counted.views.get(id).is_some_and(|(_, count)| count == *n)
                    })
                    .count();
                unread.set(unread.get() + (counted.views.len() - kept.len() - outside) as u64);
                Some(kept)
            });
            for (identity, (view, count)) in candidates.as_deref().unwrap_or(&counted.views) {
                if *count <= walked.get(identity).copied().unwrap_or(0) || (*chosen != 0 && last == Some(identity.0)) {
                    continue;
                }
                if emit(*chosen, view) {
                    last = Some(identity.0);
                }
            }
        }
    }
}

/// The parts of `ranges`, which are coalesced, inside `heap`.
fn within(ranges: &[Range<usize>], heap: &Range<usize>) -> Vec<Range<usize>> {
    let first = ranges.partition_point(|range| range.end <= heap.start);
    ranges[first..]
        .iter()
        .take_while(|range| range.start < heap.end)
        .map(|range| range.start.max(heap.start)..range.end.min(heap.end))
        .collect()
}

/// How much of `heap` the coalesced `ranges` cover.
fn covered(ranges: &[Range<usize>], heap: &Range<usize>) -> usize {
    within(ranges, heap).iter().map(|range| range.end - range.start).sum()
}

impl<T: 'static> DescriptorMap<PlacedView<T>> {
    /// A map that counts each registered heap's views by texture and
    /// writability (`distinct`), for `gather`.
    pub(crate) fn placed() -> Self {
        Self { 5: Some(|view| (view.texture.as_ptr().addr(), view.writable)), ..Self::default() }
    }
}

impl<V: Clone + 'static> DescriptorMap<V> {
    /// Every value in `ranges`: what `visit_noted` must agree with.
    #[cfg(test)]
    pub(in crate::device) fn visit(&self, ranges: &[Range<usize>], mut f: impl FnMut(&V)) {
        let views = shared(&self.0);
        for range in coalesce(ranges) {
            for (_, view) in views.range(range) {
                f(view);
            }
        }
    }

    /// Each value in `ranges` with buffer uses, outside `covered`.
    pub(in crate::device) fn visit_noted(
        &self,
        ranges: &[Range<usize>],
        covered: &[Range<usize>],
        mut f: impl FnMut(&V),
    ) {
        let views = shared(&self.0);
        let noted = lock(&self.2);
        for range in outside(&coalesce(ranges), &coalesce(covered)) {
            for handle in noted.handles(range) {
                if let Some(view) = views.get(&handle) {
                    f(view);
                }
            }
        }
    }

    pub(in crate::device) fn entries(&self, range: Range<usize>) -> Vec<(usize, V)> {
        shared(&self.0).range(range).map(|(&handle, value)| (handle, value.clone())).collect()
    }

    pub(crate) fn lookup(&self, handle: usize) -> Option<V> {
        shared(&self.0).get(&handle).cloned()
    }

    pub(crate) fn store(&self, handle: usize, value: Option<V>) {
        let old = self.replace(&mut exclusive(&self.0), handle, value);
        if old.is_some() {
            self.retire(old);
        }
    }

    fn replace(&self, views: &mut BTreeMap<usize, V>, handle: usize, value: Option<V>) -> Option<V> {
        let uses = value.as_ref().map(|value| self.uses(value)).unwrap_or_default();
        let identity = value.as_ref().and_then(|value| Some((self.identity(value)?, value)));
        if let Some((identity, value)) = identity {
            lock(&self.4).add(handle, identity, value);
        }
        let old = if let Some(value) = value { views.insert(handle, value) } else { views.remove(&handle) };
        // A fresh slot has no previous buffer uses. The views write lock
        // keeps the index in step with this replacement.
        if old.is_some() {
            lock(&self.2).set(handle, uses);
        } else if !uses.as_slice().is_empty() {
            lock(&self.2).insert(handle, uses);
        }
        if let Some(identity) = old.as_ref().and_then(|old| self.identity(old)) {
            lock(&self.4).take(handle, identity);
        }
        old
    }

    pub(crate) fn heap(
        self: &Arc<Self>,
        device: &ID3D12Device,
        native: &ID3D12DescriptorHeap,
        desc: &D3D12_DESCRIPTOR_HEAP_DESC,
        kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) -> Option<DescriptorRange<V>> {
        if desc.Type != kind {
            return None;
        }
        // SAFETY: the heap is live; the call only reads its start.
        let start = unsafe { native.GetCPUDescriptorHandleForHeapStart() }.ptr;
        // SAFETY: the device is live; the call only reads a constant.
        let stride = unsafe { device.GetDescriptorHandleIncrementSize(desc.Type) } as usize;
        Some(self.as_heap(start..start + stride * desc.NumDescriptors as usize))
    }

    /// The views in `range`, held as one heap.
    pub(crate) fn as_heap(self: &Arc<Self>, range: Range<usize>) -> DescriptorRange<V> {
        let views = exclusive(&self.0);
        lock(&self.2).add_heap(range.clone());
        let identified = views.range(range.clone()).filter_map(|(_, view)| Some((self.identity(view)?, view)));
        lock(&self.4).add_heap(range.clone(), identified);
        DescriptorRange { views: self.clone(), range }
    }

    pub(crate) fn copy(
        &self,
        stride: usize,
        destinations: impl Iterator<Item = (usize, u32)> + Clone,
        sources: impl Iterator<Item = (usize, u32)> + Clone,
    ) {
        drop(self.copy_deferred(stride, destinations, sources));
    }

    /// Whether no slot the copy reads or writes holds a view of this map.
    fn untracked(
        &self,
        stride: usize,
        destinations: impl Iterator<Item = (usize, u32)>,
        sources: impl Iterator<Item = (usize, u32)>,
    ) -> bool {
        let views = shared(&self.0);
        let touched = |(at, count): (usize, u32)| {
            if count == 1 && stride != 0 {
                views.contains_key(&at)
            } else {
                views.range(at..at + count as usize * stride).next().is_some()
            }
        };
        views.is_empty() || !(destinations.into_iter().any(touched) || sources.into_iter().any(touched))
    }

    pub(crate) fn copy_deferred(
        &self,
        stride: usize,
        destinations: impl Iterator<Item = (usize, u32)> + Clone,
        sources: impl Iterator<Item = (usize, u32)> + Clone,
    ) -> Vec<V> {
        // Most copies move a view this map does not track over one it does
        // not track either, found with the views shared: the title's
        // recording threads and the submit thread's walks read them at once.
        if self.untracked(stride, destinations.clone(), sources.clone()) {
            return Vec::new();
        }
        let mut replaced = Vec::new();
        let mut views = exclusive(&self.0);
        if views.is_empty() {
            return Vec::new();
        }
        // The source and destination descriptor counts match, but their range
        // boundaries need not. Null size arrays default to one slot per range.
        let mut dst = destinations.filter(|(_, count)| *count > 0);
        let mut src = sources.filter(|(_, count)| *count > 0);
        let mut d = dst.next();
        let mut s = src.next();
        let mut copied = Vec::new();
        while let (Some((to, left)), Some((from, available))) = (d, s) {
            let count = left.min(available);
            // A single descriptor has one handle. Replacing it directly
            // avoids extracting and reinserting a range under the write
            // lock. Capture the source first, including for a self-copy.
            if left == 1 && available == 1 && stride != 0 {
                let value = views.get(&from).cloned();
                if (value.is_some() || views.contains_key(&to))
                    && let Some(old) = self.replace(&mut views, to, value)
                {
                    replaced.push(old);
                }
                d = dst.next();
                s = src.next();
                continue;
            }
            let span = count as usize * stride;
            copied.extend(views.range(from..from + span).map(|(&key, value)| (to + (key - from), value.clone())));
            // Most copies move a view this map does not track over one it does
            // not track either: the maps' other locks are left alone, as every
            // recording thread's copies took each of them (run 521).
            if copied.is_empty() && views.range(to..to + span).next().is_none() {
                d = if count == left { dst.next() } else { Some((to + span, left - count)) };
                s = if count == available { src.next() } else { Some((from + span, available - count)) };
                continue;
            }
            let mut distinct = lock(&self.4);
            replaced.extend(views.extract_if(to..to + span, |_, _| true).map(|(handle, v)| {
                if let Some(identity) = self.identity(&v) {
                    distinct.take(handle, identity);
                }
                v
            }));
            let mut noted = lock(&self.2);
            noted.remove_range(to..to + span);
            for (handle, value) in &copied {
                noted.set(*handle, self.uses(value));
                if let Some(identity) = self.identity(value) {
                    distinct.add(*handle, identity, value);
                }
            }
            drop(noted);
            drop(distinct);
            views.extend(copied.drain(..));
            d = if count == left { dst.next() } else { Some((to + span, left - count)) };
            s = if count == available { src.next() } else { Some((from + span, available - count)) };
        }
        drop(views);
        if replaced.is_empty() { Vec::new() } else { self.retire_deferred(replaced) }
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/descriptors.rs"]
mod tests;
