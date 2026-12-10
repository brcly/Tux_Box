//! Track only descriptors with additional guest state, such as placed SRVs and stencil DSVs.
use super::lock;
use crate::device::shader_buffers::BufferUse;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    ops::Range,
    sync::{Arc, Mutex, Weak},
    time::{Duration, Instant},
};

mod distinct;
mod noted;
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
/// The fifth field counts the views of each heap by the identity the sixth
/// finds in each value (`distinct`), under the same lock.
pub(crate) struct DescriptorMap<V>(
    Mutex<BTreeMap<usize, V>>,
    Mutex<VecDeque<(Instant, V)>>,
    Mutex<noted::Noted>,
    fn(&V, &mut Vec<BufferUse>),
    Mutex<distinct::Distinct<V>>,
    Option<fn(&V) -> distinct::Identity>,
);

const RETIRE_GRACE: Duration = Duration::from_secs(3);

impl<V: 'static> Default for DescriptorMap<V> {
    fn default() -> Self {
        Self::noting(|_, _| {})
    }
}

impl<V: 'static> DescriptorMap<V> {
    /// A map that keeps the buffer uses `uses` finds in its values.
    pub(crate) fn noting(uses: fn(&V, &mut Vec<BufferUse>)) -> Self {
        Self(Default::default(), Default::default(), Default::default(), uses, Default::default(), None)
    }

    fn identity(&self, value: &V) -> Option<distinct::Identity> {
        self.5.map(|identity| identity(value))
    }

    fn uses(&self, value: &V) -> Vec<BufferUse> {
        let mut uses = Vec::new();
        (self.3)(value, &mut uses);
        uses
    }

    /// What the views in `ranges` reach.
    pub(crate) fn reach(&self, ranges: &[Range<usize>]) -> Reach {
        let _views = lock(&self.0);
        lock(&self.2).reach(&coalesce(ranges))
    }

    /// Hold replaced values until in-flight GPU work has finished with them.
    fn retire(&self, replaced: impl IntoIterator<Item = V>) {
        // Dropped outside the lock: a backing's Drop takes other registries' locks.
        drop(self.retire_deferred(replaced));
    }

    fn retire_deferred(&self, replaced: impl IntoIterator<Item = V>) -> Vec<V> {
        let now = Instant::now();
        let mut queue = lock(&self.1);
        queue.extend(replaced.into_iter().map(|v| (now, v)));
        let keep = queue.partition_point(|(at, _)| now.duration_since(*at) >= RETIRE_GRACE);
        queue.drain(..keep).map(|(_, v)| v).collect()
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
        let removed: Vec<V> = {
            let mut views = lock(&self.0);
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
}

impl<V: Clone + 'static> DescriptorRange<V> {
    pub(crate) fn copy_to_deferred(&self, stride: usize, dst: usize, src: usize, count: u32) -> Vec<V> {
        self.views.copy_deferred(stride, std::iter::once((dst, count)), std::iter::once((src, count)))
    }
}

impl<V> Drop for DescriptorRange<V> {
    fn drop(&mut self) {
        let mut views = lock(&self.views.0);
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
        lock(&self.0).get(&handle)?.upgrade()
    }

    pub(crate) fn set(&self, handle: usize, value: Option<&Arc<T>>) {
        self.store(handle, value.map(Arc::downgrade));
    }

    pub(crate) fn preceding(&self, address: usize) -> Option<Arc<T>> {
        lock(&self.0).range(..=address).next_back()?.1.upgrade()
    }

    /// Up to `limit` live entries at or below `address`, nearest first.
    pub(crate) fn preceding_entries(&self, address: usize, limit: usize) -> Vec<Arc<T>> {
        lock(&self.0).range(..=address).rev().filter_map(|(_, entry)| entry.upgrade()).take(limit).collect()
    }

    pub(crate) fn remove_if(&self, handle: usize, value: *const T) {
        let mut entries = lock(&self.0);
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
        let views = lock(&self.0);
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
        let views = lock(&self.0);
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
        narrow: Option<&dyn Fn(&T) -> bool>,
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
            let Some(texture) = view.texture.upgrade() else { return false };
            match list {
                0 if view.writable => writes.push(texture),
                0 | 1 => reads.push(texture),
                _ if view.writable || narrow.is_none_or(|keep| keep(&texture)) => reads.push(texture),
                _ => return false,
            }
            true
        };
        let views = lock(&self.0);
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
            for (identity, (view, count)) in &counted.views {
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
        let views = lock(&self.0);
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
        let views = lock(&self.0);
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
        lock(&self.0).range(range).map(|(&handle, value)| (handle, value.clone())).collect()
    }

    pub(crate) fn lookup(&self, handle: usize) -> Option<V> {
        lock(&self.0).get(&handle).cloned()
    }

    pub(crate) fn store(&self, handle: usize, value: Option<V>) {
        let old = {
            let mut views = lock(&self.0);
            lock(&self.2).set(handle, value.as_ref().map(|value| self.uses(value)).unwrap_or_default());
            let identity = value.as_ref().and_then(|value| Some((self.identity(value)?, value)));
            if let Some((identity, value)) = identity {
                lock(&self.4).add(handle, identity, value);
            }
            let old = if let Some(value) = value { views.insert(handle, value) } else { views.remove(&handle) };
            if let Some(identity) = old.as_ref().and_then(|old| self.identity(old)) {
                lock(&self.4).take(handle, identity);
            }
            old
        };
        if old.is_some() {
            self.retire(old);
        }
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
        let views = lock(&self.0);
        lock(&self.2).add_heap(range.clone());
        let identified = views.range(range.clone()).filter_map(|(_, view)| Some((self.identity(view)?, view)));
        lock(&self.4).add_heap(range.clone(), identified);
        DescriptorRange { views: self.clone(), range }
    }

    pub(crate) fn copy(
        &self,
        stride: usize,
        destinations: impl Iterator<Item = (usize, u32)>,
        sources: impl Iterator<Item = (usize, u32)>,
    ) {
        drop(self.copy_deferred(stride, destinations, sources));
    }

    pub(crate) fn copy_deferred(
        &self,
        stride: usize,
        destinations: impl Iterator<Item = (usize, u32)>,
        sources: impl Iterator<Item = (usize, u32)>,
    ) -> Vec<V> {
        let mut replaced = Vec::new();
        let mut views = lock(&self.0);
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
            let span = count as usize * stride;
            copied.extend(views.range(from..from + span).map(|(&key, value)| (to + (key - from), value.clone())));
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
