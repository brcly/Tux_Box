//! Fence-backed retirement for private BLAS storage and TLAS dependency snapshots.
use super::lock;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};

#[allow(dead_code)]
enum RetiredItem {
    Resource(ID3D12Resource),
    Snapshot(Arc<[ID3D12Resource]>),
}

struct RetiredStorage {
    _item: RetiredItem,
    fences: Vec<(ID3D12Fence, u64)>,
}

/// Retains superseded private AS buffers and TLAS-pinned snapshots until all
/// queues that had in-flight work at retirement time reach their markers.
#[derive(Default)]
pub(in crate::device::blas) struct RetirementQueue {
    entries: Mutex<VecDeque<RetiredStorage>>,
}

impl RetirementQueue {
    /// Defer releasing `resources` until every currently pending queue finishes.
    pub(super) fn retire_resources(&self, resources: impl IntoIterator<Item = ID3D12Resource>) {
        let mut iter = resources.into_iter().peekable();
        if iter.peek().is_none() {
            return;
        }
        let fences = crate::commands::queue_trace::pending_fences();
        if fences.is_empty() {
            drop(iter);
            return;
        }
        let entries: Vec<_> = iter
            .map(|resource| RetiredStorage { _item: RetiredItem::Resource(resource), fences: fences.clone() })
            .collect();
        lock(&self.entries).extend(entries);
    }

    /// Defer releasing `snapshots` until every currently pending queue finishes.
    pub(super) fn retire_snapshots(&self, snapshots: impl IntoIterator<Item = Arc<[ID3D12Resource]>>) {
        let entries: Vec<_> = snapshots.into_iter().filter(|s| !s.is_empty()).collect();
        if entries.is_empty() {
            return;
        }
        let fences = crate::commands::queue_trace::pending_fences();
        if fences.is_empty() {
            drop(entries);
            return;
        }
        let queued: Vec<_> = entries
            .into_iter()
            .map(|snapshot| RetiredStorage { _item: RetiredItem::Snapshot(snapshot), fences: fences.clone() })
            .collect();
        lock(&self.entries).extend(queued);
    }

    /// Release any retired resources or snapshots whose queue fences completed.
    pub(super) fn reap(&self) {
        let mut to_drop = Vec::new();
        {
            let mut retired = lock(&self.entries);
            if retired.is_empty() {
                return;
            }
            let mut remaining = VecDeque::with_capacity(retired.len());
            while let Some(entry) = retired.pop_front() {
                let ready = entry.fences.iter().all(|(fence, value)| {
                    // SAFETY: `fence` stays valid for the lifetime of the retired entry.
                    let done = unsafe { fence.GetCompletedValue() };
                    done >= *value || done == u64::MAX
                });
                if ready {
                    to_drop.push(entry);
                } else {
                    remaining.push_back(entry);
                }
            }
            *retired = remaining;
        }
        drop(to_drop);
    }
}

/// Replace `tlas`'s dependency snapshot, queuing any previous snapshot for
/// retirement and recording the transition for submission rollback.
pub(in crate::device::blas) fn replace_tlas_dep<T: Clone>(
    deps: &mut BTreeMap<u64, T>,
    previous: &mut Vec<(u64, Option<T>)>,
    retired: &mut Vec<T>,
    tlas: u64,
    next: Option<T>,
) {
    let old = match next {
        Some(value) => deps.insert(tlas, value),
        None => deps.remove(&tlas),
    };
    if let Some(ref prev) = old {
        retired.push(prev.clone());
    }
    previous.push((tlas, old));
}

/// Propagate `source`'s dependency snapshot to `dest` on TLAS clone/compact.
pub(in crate::device::blas) fn copy_tlas_dep<T: Clone>(
    deps: &mut BTreeMap<u64, T>,
    previous: &mut Vec<(u64, Option<T>)>,
    retired: &mut Vec<T>,
    source: u64,
    dest: u64,
) {
    let copied = deps.get(&source).cloned();
    replace_tlas_dep(deps, previous, retired, dest, copied);
}

/// Replay TLAS dependency transitions in reverse after a failed submission.
pub(in crate::device::blas) fn rollback_tlas_deps<T>(deps: &mut BTreeMap<u64, T>, previous: Vec<(u64, Option<T>)>) {
    for (tlas, old) in previous.into_iter().rev() {
        if let Some(prev) = old {
            deps.insert(tlas, prev);
        } else {
            deps.remove(&tlas);
        }
    }
}
