//! Which queue work can finish without anything submitted later.
use std::collections::{HashMap, VecDeque};

/// A queue's wait for a fence value. Its work up to order value `before`
/// can finish on its own; what follows starts once the fence gets there.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Gate {
    pub(crate) fence: usize,
    pub(crate) value: u64,
    pub(crate) before: u64,
    at: u64,
}

/// A submitted signal, and when it was submitted on its queue.
struct Signal {
    value: u64,
    queue: usize,
    at: u64,
}

/// The queue of the binds. Its signals never wait behind a gate.
pub(crate) const BINDS: usize = 0;

/// The gates each queue has not passed yet, and the signals that may open
/// them. Queues and fences are keyed by their address.
#[derive(Default)]
pub(crate) struct Graph {
    gates: HashMap<usize, VecDeque<Gate>>,
    signals: HashMap<usize, Vec<Signal>>,
    /// Orders gates and signals across all queues.
    clock: u64,
}

impl Graph {
    pub(crate) fn wait(&mut self, queue: usize, fence: usize, value: u64, before: u64) {
        self.clock += 1;
        self.gates.entry(queue).or_default().push_back(Gate { fence, value, before, at: self.clock });
    }

    pub(crate) fn signal(&mut self, queue: usize, fence: usize, value: u64) {
        self.clock += 1;
        self.signals.entry(fence).or_default().push(Signal { value, queue, at: self.clock });
    }

    /// Forgets the signals of `fence` it has already passed.
    pub(crate) fn passed(&mut self, fence: usize, completed: u64) {
        if let Some(signals) = self.signals.get_mut(&fence) {
            signals.retain(|signal| signal.value > completed);
            if signals.is_empty() {
                self.signals.remove(&fence);
            }
        }
    }

    /// Whether a signal submitted on `queue` at `at` runs without a later
    /// submission: no gate its queue has not passed was submitted before it.
    fn free(&self, queue: usize, at: u64) -> bool {
        queue == BINDS || self.gates.get(&queue).and_then(VecDeque::front).is_none_or(|gate| gate.at > at)
    }

    /// Passes every gate that opens without a later submission: its fence
    /// has reached the value, or a free signal will take it there.
    pub(crate) fn settle(&mut self, completed: impl Fn(usize) -> u64) {
        loop {
            let open: Vec<usize> = self
                .gates
                .iter()
                .filter_map(|(&queue, gates)| {
                    let gate = gates.front()?;
                    let met = completed(gate.fence) >= gate.value
                        || self.signals.get(&gate.fence).is_some_and(|signals| {
                            signals
                                .iter()
                                .any(|signal| signal.value >= gate.value && self.free(signal.queue, signal.at))
                        });
                    met.then_some(queue)
                })
                .collect();
            if open.is_empty() {
                break;
            }
            for queue in open {
                if let Some(gates) = self.gates.get_mut(&queue) {
                    gates.pop_front();
                    if gates.is_empty() {
                        self.gates.remove(&queue);
                    }
                }
            }
        }
        let fences: Vec<usize> = self.signals.keys().copied().collect();
        for fence in fences {
            self.passed(fence, completed(fence));
        }
    }

    /// The first gate `queue` has not passed, as of the last `settle`.
    pub(crate) fn gate(&self, queue: usize) -> Option<&Gate> {
        self.gates.get(&queue).and_then(VecDeque::front)
    }

    /// Whether any gate or signal still names `fence`.
    pub(crate) fn names(&self, fence: usize) -> bool {
        self.signals.contains_key(&fence) || self.gates.values().flatten().any(|gate| gate.fence == fence)
    }
}
