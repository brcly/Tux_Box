//! Which unpublished GPU writes overlap a texture.
//!
//! A submission asks this of every texture it views, and a title's cache
//! flush of every live texture: tens of thousands of them, against as many as
//! a few thousand writes waiting for publication. Comparing each texture with
//! each write took 23 ms a batch in a story load. The writes are sorted once
//! instead, and each texture looks only at those that can overlap it.
use core::ops::Range;

pub(super) struct Overlaps {
    /// Ranges by start, with their place in the caller's list.
    sorted: Vec<(Range<u64>, usize)>,
    /// The largest end among `sorted[..=i]`.
    reach: Vec<u64>,
}

impl Overlaps {
    pub(super) fn new<'a>(ranges: impl Iterator<Item = &'a Range<u64>>) -> Self {
        let mut sorted: Vec<_> = ranges.cloned().enumerate().map(|(index, range)| (range, index)).collect();
        sorted.sort_unstable_by_key(|(range, _)| range.start);
        let mut furthest = 0;
        let reach = sorted
            .iter()
            .map(|(range, _)| {
                furthest = furthest.max(range.end);
                furthest
            })
            .collect();
        Self { sorted, reach }
    }

    /// The places in the caller's list of the ranges that overlap `range`.
    pub(super) fn of<'a>(&'a self, range: &'a Range<u64>) -> impl Iterator<Item = usize> + 'a {
        // Ranges that start before `range` ends, walked back for as long as
        // one of those not yet seen can still reach past its start.
        let before = self.sorted.partition_point(|(other, _)| other.start < range.end);
        (0..before)
            .rev()
            .take_while(move |&i| self.reach[i] > range.start)
            .filter(move |&i| self.sorted[i].0.end > range.start)
            .map(move |i| self.sorted[i].1)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/pending.rs"]
mod tests;
