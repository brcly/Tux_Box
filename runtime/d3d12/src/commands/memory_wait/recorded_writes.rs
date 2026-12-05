//! Label writes that are still to run: recorded in a list no queue has taken
//! yet, or given to a queue in a batch that has not run.
//!
//! A title can submit the list that waits on a label well before the list
//! that writes it: ProjectScarlett submits its compute lists first, and the
//! lists that write their labels with the rest of the frame. When a frame
//! takes longer than a queue is held for a label, releasing those waits runs
//! the compute work before the work it waits for. A write that is still to
//! run is coming, so a wait holds for it.
//!
//! A hold whose writes are only in batches on queues TuxBox itself holds for
//! each other's work would never end: each gated queue freezes the stream
//! carrying the write the other waits for, and the title's own ordering has
//! no such cycle (`held.rs` names the class). `held_in_cycle` tells the
//! worker to release those waits through the usual stall path.
use super::Comparison;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The label writes of one recording, alive while they can still run: until
/// the list is reset, rejected or destroyed, or the batch it went in has run.
#[derive(Default)]
pub(in crate::commands) struct LabelWrites {
    /// The batch the list was submitted in, once it was.
    batch: OnceLock<Arc<Batch>>,
}

struct Batch {
    /// The queue that runs it.
    queue: usize,
    /// Whether it has run.
    done: Box<dyn Fn() -> bool + Send + Sync>,
}

struct Write {
    list: Weak<LabelWrites>,
    address: u64,
    value: u64,
}

struct Writes {
    writes: Vec<Write>,
    /// The length at which the writes of lists that are gone are dropped next.
    prune_at: usize,
    /// The lists of batches that have not run. A title can reset a list as
    /// soon as it has submitted it, so the recording no longer keeps these.
    running: Vec<Arc<LabelWrites>>,
}

impl Writes {
    /// Let go of the lists whose batch has run.
    fn retire(&mut self) {
        self.running.retain(|list| list.batch.get().is_some_and(|batch| !(batch.done)()));
    }
}

const PRUNE: usize = 64;

static STILL_TO_RUN: Mutex<Writes> = Mutex::new(Writes { writes: Vec::new(), prune_at: PRUNE, running: Vec::new() });

/// Note a label write `list` has recorded.
pub(in crate::commands) fn note(list: &Arc<LabelWrites>, address: u64, value: u64) {
    let mut still = STILL_TO_RUN.lock().unwrap_or_else(|e| e.into_inner());
    if still.writes.len() >= still.prune_at {
        still.writes.retain(|write| write.list.strong_count() != 0);
        // Twice what is left, so that recording a write stays cheap.
        still.prune_at = (2 * still.writes.len()).max(PRUNE);
    }
    still.writes.push(Write { list: Arc::downgrade(list), address, value });
}

/// `queue` was given `lists` in one batch. `done` tells when that batch has run.
pub(in crate::commands) fn submitted(
    lists: Vec<Arc<LabelWrites>>,
    queue: usize,
    done: impl Fn() -> bool + Send + Sync + 'static,
) {
    if lists.is_empty() {
        return;
    }
    let batch = Arc::new(Batch { queue, done: Box::new(done) });
    let mut still = STILL_TO_RUN.lock().unwrap_or_else(|e| e.into_inner());
    still.retire();
    for list in lists {
        // Set once: a recording hands its writes over when it is submitted.
        let _ = list.batch.set(batch.clone());
        still.running.push(list);
    }
}

/// Whether a write that satisfies a wait held on `queue` is still to run.
pub(super) fn coming(address: u64, comparison: Comparison, target: u64, queue: usize) -> bool {
    let mut still = STILL_TO_RUN.lock().unwrap_or_else(|e| e.into_inner());
    still.retire();
    still.writes.iter().any(|write| {
        write.address == address
            && comparison.matches(write.value, target)
            && write.list.upgrade().is_some_and(|list| match list.batch.get() {
                // Recorded, and no queue has it yet.
                None => true,
                // A queue runs what it is given in order. What the waiting
                // queue got before the wait has run, and what it got after
                // cannot run until the wait ends: neither is worth holding for.
                Some(batch) => batch.queue != queue && !(batch.done)(),
            })
    })
}

/// A wait a worker holds: the queue its gated wait freezes, and the word.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::commands) struct Hold {
    /// The queue whose stream the wait gates.
    pub(in crate::commands) queue: usize,
    /// The queue's type, for reports.
    pub(in crate::commands) kind: i32,
    pub(in crate::commands) address: u64,
    pub(in crate::commands) comparison: Comparison,
    pub(in crate::commands) target: u64,
}

/// The queues holding batches that carry a write satisfying the word, whose
/// batch has not run. A write recorded but given to no queue yet is the
/// title's to submit: it belongs to no queue's freeze.
fn carriers(address: u64, comparison: Comparison, target: u64, queue: usize) -> Vec<usize> {
    let mut still = STILL_TO_RUN.lock().unwrap_or_else(|e| e.into_inner());
    still.retire();
    let mut found: Vec<usize> = Vec::new();
    for write in &still.writes {
        if write.address != address || !comparison.matches(write.value, target) {
            continue;
        }
        let Some(list) = write.list.upgrade() else { continue };
        let Some(batch) = list.batch.get() else { continue };
        if batch.queue != queue && !(batch.done)() && !found.contains(&batch.queue) {
            found.push(batch.queue);
        }
    }
    found
}

/// Whether a wait on `queue` would hold forever: every batch carrying a
/// satisfying write is on a queue frozen behind a hold whose own writes come
/// only from frozen queues, closing back on the waiting queue. The gated
/// queues freeze each other's streams; the title's ordering has no such
/// cycle, so TuxBox's own holds made it and must undo it.
pub(in crate::commands) fn held_in_cycle(
    address: u64,
    comparison: Comparison,
    target: u64,
    queue: usize,
    holds: &[Hold],
) -> bool {
    let carriers = carriers(address, comparison, target, queue);
    !carriers.is_empty() && carriers.iter().all(|carrier| frozen(*carrier, queue, holds, &mut vec![queue]))
}

/// Whether `carrier`'s pending work stays frozen: a hold on it keeps its
/// stream from running the batch, and every write that would release that
/// hold is itself frozen, or comes back to `origin`, closing the cycle.
fn frozen(carrier: usize, origin: usize, holds: &[Hold], visited: &mut Vec<usize>) -> bool {
    let Some(hold) = holds.iter().find(|hold| hold.queue == carrier) else {
        // Nothing of TuxBox's freezes this queue: its batch runs.
        return false;
    };
    if visited.contains(&carrier) {
        // The chain comes back on itself: no way out through it.
        return true;
    }
    visited.push(carrier);
    let carriers = carriers(hold.address, hold.comparison, hold.target, hold.queue);
    // A hold with no carrier releases on its own; its queue then runs on.
    !carriers.is_empty() && carriers.iter().all(|next| *next == origin || frozen(*next, origin, holds, visited))
}

/// Where every write that would satisfy a held wait is, for a stall report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::commands) struct WriterStates {
    /// Satisfying writes recorded in a list no queue has taken yet: the
    /// submitter has not reached `label_writes_submitted`, so the write is
    /// "coming" to `coming` but is a carrier to nobody.
    pub unsubmitted: usize,
    /// Each distinct queue whose pending batch carries a satisfying write,
    /// with whether TuxBox's own holds freeze it.
    pub carriers: Vec<(usize, bool)>,
}

/// Classify every write that would satisfy the wait held on `queue`: those
/// recorded in a list no queue has taken yet (`unsubmitted`), and the queues
/// whose pending batches carry one (`carriers`), each with whether TuxBox's
/// holds freeze it. `held_in_cycle` skips the unsubmitted writes and so can
/// never fire when the submitter is blocked before it submits; this report
/// tells that apart from a carrier stuck on something TuxBox does not hold.
pub(in crate::commands) fn writer_states(
    address: u64,
    comparison: Comparison,
    target: u64,
    queue: usize,
    holds: &[Hold],
) -> WriterStates {
    // First pass, under one lock: classify the satisfying writes. `frozen`
    // locks this record again below, so the lock is dropped before it runs.
    let (unsubmitted, carrier_ids) = {
        let mut still = STILL_TO_RUN.lock().unwrap_or_else(|e| e.into_inner());
        still.retire();
        let mut unsubmitted = 0;
        let mut carrier_ids: Vec<usize> = Vec::new();
        for write in &still.writes {
            if write.address != address || !comparison.matches(write.value, target) {
                continue;
            }
            let Some(list) = write.list.upgrade() else { continue };
            match list.batch.get() {
                // Recorded, and no queue has it yet.
                None => unsubmitted += 1,
                Some(batch) if batch.queue != queue && !(batch.done)() => {
                    if !carrier_ids.contains(&batch.queue) {
                        carrier_ids.push(batch.queue);
                    }
                }
                // This queue's own wait is ahead of it, or the batch has run.
                Some(_) => {}
            }
        }
        (unsubmitted, carrier_ids)
    };
    // Second pass: whether TuxBox's holds freeze each carrier, walked the
    // same way `held_in_cycle` walks it from the waiting queue.
    let waiting = queue;
    let carriers =
        carrier_ids.into_iter().map(|carrier| (carrier, frozen(carrier, waiting, holds, &mut vec![waiting]))).collect();
    WriterStates { unsubmitted, carriers }
}

#[cfg(test)]
#[path = "../../tests/commands/recorded_writes.rs"]
mod tests;
