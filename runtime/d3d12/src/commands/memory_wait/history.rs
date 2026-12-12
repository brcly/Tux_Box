//! Which lists wrote or waited on each label, and which addresses the title
//! waits on, so the log can explain a stalled wait.
use super::*;

struct Seen {
    order: u64,
    list: usize,
    fate: Fate,
    labels: Vec<Label>,
}

/// The most recent lists that wrote or waited on a label, oldest first.
static HISTORY: std::sync::Mutex<std::collections::VecDeque<Seen>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(in crate::commands) fn note_list(list: usize, fate: Fate, labels: &[Label]) {
    if labels.is_empty() {
        return;
    }
    static ORDER: AtomicU64 = AtomicU64::new(0);
    let mut history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    if history.len() >= 4096 {
        history.pop_front();
    }
    history.push_back(Seen { order: ORDER.fetch_add(1, Ordering::Relaxed), list, fate, labels: labels.to_vec() });
}

fn fate(seen: &Seen) -> String {
    match seen.fate {
        Fate::Submitted(kind) => format!("submitted to a type {kind} queue"),
        Fate::Dropped(status) => format!("rejected at Close ({status:#010x})"),
    }
}

/// Say which lists should have satisfied a stalled wait, and which waits stand
/// before it: the one waiting and the one writing.
pub(super) fn explain(address: u64, comparison: Comparison, target: u64) {
    if let Some(state) = crate::device::vram_tiles::page_state(address) {
        crate::diagnostics::log(&format!("stalled label {address:#x}: XMem page state {state:#b}"));
    }
    let history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    let mut found = 0;
    for seen in history.iter() {
        for (at, label) in seen.labels.iter().enumerate() {
            let matches = label.address == address
                && match label.wait {
                    None => comparison.matches(label.value, target),
                    Some((_, cmp)) => cmp == comparison && label.value == target,
                };
            if !matches || found >= 6 {
                continue;
            }
            found += 1;
            let earlier: Vec<_> = seen.labels[..at]
                .iter()
                .filter_map(|l| match l.wait {
                    Some((true, cmp)) => Some(format!("{:#x}{}{:#x}", l.address, cmp.symbol(), l.value)),
                    _ => None,
                })
                .collect();
            crate::diagnostics::log(&format!(
                "stalled label {address:#x} {} {target:#x}: {} by list {:#x} (order {}), {}, after waits [{}]",
                comparison.symbol(),
                if label.wait.is_some() { "waited" } else { "written" },
                seen.list,
                seen.order,
                fate(seen),
                earlier.join(" "),
            ));
        }
    }
    if !history.iter().any(|seen| {
        seen.labels.iter().any(|l| l.wait.is_none() && l.address == address && comparison.matches(l.value, target))
    }) {
        crate::diagnostics::log(&format!(
            "stalled label {address:#x} {} {target:#x}: no submitted or rejected list writes it",
            comparison.symbol(),
        ));
    }
}

/// Guest addresses the title has waited on, so writes to them can be logged.
static WAITED: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Log the first waits on each address, then each power of two.
pub(super) fn trace_wait(
    address: u64,
    comparison: Comparison,
    target: u64,
    value: u64,
    list_type: i32,
    mid_list: bool,
) {
    let mut waited = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    let count = if let Some((_, count)) = waited.iter_mut().find(|(known, _)| *known == address) {
        *count += 1;
        *count
    } else if waited.len() < 256 {
        waited.push((address, 1));
        1
    } else {
        return;
    };
    drop(waited);
    if count <= 4 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "memory wait trace #{count} address={address:#x} op={} target={target:#x} value={value:#x} list_type={list_type} mid_list={mid_list}",
            comparison.symbol()
        ));
    }
}

/// Report a guest command that writes a waited-on address.
pub(in crate::commands) fn trace_write(source: &str, address: u64, bytes: u64, value: u64) {
    let hit = WAITED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|(waited, _)| address < waited.saturating_add(8) && *waited < address.saturating_add(bytes));
    if hit {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 32 || count.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "memory wait write #{count} {source} address={address:#x} bytes={bytes:#x} value={value:#x}"
            ));
        }
    }
}
