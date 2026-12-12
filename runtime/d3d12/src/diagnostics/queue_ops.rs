//! The queue operations TuxBox issues through `gpu_order`: how many of each
//! kind, from which line, and the CPU time they take inside vkd3d-proton and
//! waiting for `gpu_order`'s lock. Logged every 10 s with
//! `TUXBOX_QUEUE_TIME=1`. A submission puts several fence signals and waits
//! around the title's lists; each is a separate operation for vkd3d-proton,
//! whose share of the submitting thread is the question this answers.
use std::collections::HashMap;
use std::panic::Location;
use std::sync::Mutex;
use std::time::Instant;

/// What kind of queue operation a count is for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Op {
    /// `ExecuteCommandLists`, with the order fence's signal after it.
    Execute,
    /// A fence signal queued on a queue.
    Signal,
    /// A fence wait queued on a queue.
    Wait,
    /// A wait for the newest tile binding, added before another operation.
    BindingWait,
    /// A fence signalled from the CPU. Its lock time includes waiting for
    /// running tile bindings first.
    CpuSignal,
    /// Tile bindings queued; the call is the time to queue them.
    Bind,
    /// A CPU signal held until a running binding finished, charged to the
    /// line that queued the binding.
    SignalHeld,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Self::Execute => "execute",
            Self::Signal => "signal",
            Self::Wait => "wait",
            Self::BindingWait => "binding wait",
            Self::CpuSignal => "cpu signal",
            Self::Bind => "bind",
            Self::SignalHeld => "signal held by bind",
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Debug)]
pub(crate) struct Cost {
    pub(crate) count: u64,
    /// Inside the operation itself.
    pub(crate) call_ns: u64,
    /// Waiting for `gpu_order`'s lock before it.
    pub(crate) lock_ns: u64,
}

/// One window's operations by kind and by the line that issued them.
#[derive(Default)]
pub(crate) struct Window {
    pub(crate) by_site: HashMap<(Op, &'static Location<'static>), Cost>,
}

impl Window {
    pub(crate) fn add(&mut self, op: Op, site: &'static Location<'static>, lock_ns: u64, call_ns: u64) {
        let cost = self.by_site.entry((op, site)).or_default();
        cost.count += 1;
        cost.call_ns += call_ns;
        cost.lock_ns += lock_ns;
    }

    /// Totals by kind, most first.
    pub(crate) fn by_op(&self) -> Vec<(Op, Cost)> {
        let mut totals: HashMap<Op, Cost> = HashMap::new();
        for ((op, _), cost) in &self.by_site {
            let total = totals.entry(*op).or_default();
            total.count += cost.count;
            total.call_ns += cost.call_ns;
            total.lock_ns += cost.lock_ns;
        }
        let mut totals: Vec<_> = totals.into_iter().collect();
        totals.sort_by(|a, b| b.1.count.cmp(&a.1.count).then(a.0.name().cmp(b.0.name())));
        totals
    }

    /// A line of totals, then the busiest sites, each line short enough for
    /// Wine's debug output.
    pub(crate) fn lines(&self, seconds: f64, sites: usize) -> Vec<String> {
        let ms = |ns: u64| ns as f64 / 1e6;
        let mut lines = Vec::new();
        let mut line = format!("queue ops {seconds:.1}s:");
        for (op, cost) in self.by_op() {
            line.push_str(&format!(
                " {} {} ({:.0} ms, lock {:.0} ms);",
                op.name(),
                cost.count,
                ms(cost.call_ns),
                ms(cost.lock_ns)
            ));
        }
        lines.push(line);
        let mut busiest: Vec<_> = self.by_site.iter().collect();
        busiest.sort_by(|a, b| b.1.count.cmp(&a.1.count).then(b.1.call_ns.cmp(&a.1.call_ns)));
        for ((op, site), cost) in busiest.into_iter().take(sites) {
            let file = site.file().rsplit(['/', '\\']).next().unwrap_or(site.file());
            lines.push(format!(
                "queue ops site {}:{} {}: {} ({:.0} ms, lock {:.0} ms)",
                file,
                site.line(),
                op.name(),
                cost.count,
                ms(cost.call_ns),
                ms(cost.lock_ns)
            ));
        }
        lines
    }
}

const REPORT_SECONDS: f64 = 10.0;
const SITES: usize = 16;

static WINDOW: Mutex<Option<(Instant, Window)>> = Mutex::new(None);

/// The time now, when operations are being counted.
pub(crate) fn clock() -> Option<Instant> {
    super::queue_time::enabled().then(Instant::now)
}

/// Counts one operation that asked for the lock at `asked`, held it from
/// `locked` and finished its call at `done`.
pub(crate) fn count(op: Op, site: &'static Location<'static>, asked: Option<Instant>, locked: Instant, done: Instant) {
    let Some(asked) = asked else { return };
    let ns =
        |from: Instant, to: Instant| u64::try_from(to.saturating_duration_since(from).as_nanos()).unwrap_or(u64::MAX);
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (start, ops) = window.get_or_insert_with(|| (asked, Window::default()));
    ops.add(op, site, ns(asked, locked), ns(locked, done));
    let seconds = done.saturating_duration_since(*start).as_secs_f64();
    if seconds >= REPORT_SECONDS {
        let lines = ops.lines(seconds, SITES);
        *window = None;
        drop(window);
        for line in lines {
            super::log(&line);
        }
    }
}

#[cfg(test)]
#[path = "../tests/diagnostics/queue_ops.rs"]
mod tests;
