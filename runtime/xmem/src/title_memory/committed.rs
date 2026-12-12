//! Ordinary title virtual reservations can be decommitted or released through
//! Win32. Reconcile host page states before publishing usage or a new peak.
use crate::shared_pages::region;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, MemoryRegionInfo, QueryVirtualMemoryInformation, WIN32_MEMORY_REGION_INFORMATION,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

#[derive(Clone)]
struct Span {
    range: Range<usize>,
    optimal: bool,
}

struct Reservation {
    end: usize,
    protection: u32,
    // An XMem reservation owns its entire extent. In an external reservation
    // only subranges explicitly committed through XMem belong to this ledger.
    spans: Vec<Span>,
    used: u64,
    optimal: u64,
}

static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());
static VIRTUAL_USED: AtomicU64 = AtomicU64::new(0);

fn private_region(address: usize) -> Option<WIN32_MEMORY_REGION_INFORMATION> {
    let mut info = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: the call only inspects the address in this process and fills the local output record.
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            GetCurrentProcess(),
            address as _,
            MemoryRegionInfo,
            (&raw mut info).cast(),
            size_of_val(&info),
            core::ptr::null_mut(),
        )
    };
    // Win32 packs the mapped-file, image, pagefile, physical and direct-mapped
    // flags in bits 1..5. Wine can leave all flags clear for private memory.
    // SAFETY: Flags is the u32 representation of the initialized union.
    (ok != 0 && !info.AllocationBase.is_null() && unsafe { info.Anonymous.Flags } & 0x3e == 0).then_some(info)
}

impl Reservation {
    fn assign(&mut self, range: Range<usize>, optimal: bool) {
        if self.spans.iter().any(|s| s.optimal == optimal && s.range.start <= range.start && s.range.end >= range.end) {
            return;
        }
        let mut next = Vec::with_capacity(self.spans.len() + 2);
        for s in &self.spans {
            if s.range.end <= range.start || s.range.start >= range.end {
                next.push(s.clone());
                continue;
            }
            if s.range.start < range.start {
                next.push(Span { range: s.range.start..range.start, optimal: s.optimal });
            }
            if s.range.end > range.end {
                next.push(Span { range: range.end..s.range.end, optimal: s.optimal });
            }
        }
        next.push(Span { range, optimal });
        next.sort_unstable_by_key(|s| s.range.start);
        next.dedup_by(|right, left| {
            if left.optimal == right.optimal && left.range.end == right.range.start {
                left.range.end = right.range.end;
                true
            } else {
                false
            }
        });
        self.spans = next;
    }

    fn matches(&self, base: usize, info: &WIN32_MEMORY_REGION_INFORMATION) -> bool {
        info.AllocationBase.addr() == base
            && info.AllocationProtect == self.protection
            && info.RegionSize == self.end - base
    }

    fn sample(&mut self, base: usize, info: &WIN32_MEMORY_REGION_INFORMATION) -> bool {
        if !self.matches(base, info) {
            return false;
        }
        if let [span] = self.spans.as_slice()
            && span.range == (base..self.end)
        {
            self.used = info.CommitSize as u64;
            self.optimal = if span.optimal { self.used } else { 0 };
            return true;
        }
        let mut at = base;
        let mut spans = self.spans.iter().peekable();
        let (mut used, mut optimal) = (0, 0);
        while at < self.end {
            let Ok(info) = region(at) else { return false };
            let Some(end) = at.checked_add(info.RegionSize) else { return false };
            if info.AllocationBase.addr() != base
                || info.AllocationProtect != self.protection
                || end <= at
                || end > self.end
            {
                return false;
            }
            while let Some(span) = spans.peek() {
                if span.range.start >= end {
                    break;
                }
                if info.State == MEM_COMMIT {
                    let bytes = span.range.end.min(end).saturating_sub(span.range.start.max(at)) as u64;
                    used += bytes;
                    if span.optimal {
                        optimal += bytes;
                    }
                }
                if span.range.end > end {
                    break;
                }
                spans.next();
            }
            at = end;
        }
        self.used = used;
        self.optimal = optimal;
        true
    }
}

fn refresh(all: &mut BTreeMap<usize, Reservation>) -> (u64, u64) {
    let (mut used, mut optimal) = (0, 0);
    all.retain(|&base, r| {
        let live = private_region(base).is_some_and(|info| r.sample(base, &info));
        if live {
            used += r.used;
            optimal += r.optimal;
        }
        live
    });
    VIRTUAL_USED.store(used, Ordering::Release);
    (used, optimal)
}

pub(super) fn current() -> (u64, u64) {
    refresh(&mut RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(super) fn try_current() -> Option<(u64, u64)> {
    let mut all = RESERVATIONS.try_lock().ok()?;
    Some(refresh(&mut all))
}

pub(super) fn check_peak(nonvirtual: u64) {
    let cached = VIRTUAL_USED.load(Ordering::Acquire);
    if cached == 0 {
        super::raise_peak(nonvirtual);
    } else if nonvirtual + cached > super::PEAK.load(Ordering::Acquire) {
        let (live, _) = current();
        super::raise_peak(super::USED.load(Ordering::Acquire) + live);
    }
}

fn record(address: usize, bytes: usize, flags: u32, aperture: bool, optimal: bool) {
    let mut all = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    // Replacing a placeholder can return a mapped section. Its physical tokens
    // are already in the nonvirtual ledger and must never be charged here.
    if aperture {
        if flags & MEM_RESERVE != 0
            && let Some(stale) = all.remove(&address)
        {
            VIRTUAL_USED.fetch_sub(stale.used, Ordering::AcqRel);
        }
        return;
    }
    let Some(info) = private_region(address) else { return };
    let base = info.AllocationBase.addr();
    let Some(end) = base.checked_add(info.RegionSize) else { return };
    let cached = VIRTUAL_USED.load(Ordering::Acquire);
    let entry = all.entry(base).or_insert_with(|| Reservation {
        end,
        protection: info.AllocationProtect,
        spans: Vec::new(),
        used: 0,
        optimal: 0,
    });
    // A fresh reserve starts a new lifetime even when it has the same shape.
    // A commit can also be the first observation of a replacement Win32 reservation.
    if flags & MEM_RESERVE != 0 || !entry.matches(base, &info) {
        entry.end = end;
        entry.protection = info.AllocationProtect;
        entry.spans.clear();
    }
    let previous = entry.used;
    if flags & MEM_RESERVE != 0 {
        entry.assign(base..entry.end, optimal);
    } else if let Some(end) = address.checked_add(bytes).and_then(|v| v.checked_next_multiple_of(4096)) {
        entry.assign(address..end.min(entry.end), optimal);
    }
    if !entry.sample(base, &info) {
        all.remove(&base);
        VIRTUAL_USED.store(cached - previous, Ordering::Release);
        return;
    }
    let estimate = cached - previous + entry.used;
    VIRTUAL_USED.store(estimate, Ordering::Release);
    let fixed = super::USED.load(Ordering::Acquire);
    if fixed + estimate > super::PEAK.load(Ordering::Acquire) {
        let (live, _) = refresh(&mut all);
        super::raise_peak(fixed + live);
    }
}

/// A query can observe a release before the next working-set sample.
pub(crate) fn forget_free_range(start: usize, bytes: usize) {
    let mut all = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let mut end = start.saturating_add(bytes);
    while let Some((&base, r)) = all.range(..end).next_back() {
        if r.end <= start {
            break;
        }
        // A racing allocator can claim a range after the caller's query.
        if region(base.max(start)).is_ok_and(|r| r.State == windows_sys::Win32::System::Memory::MEM_FREE) {
            let stale = all.remove(&base).expect("the reservation is locked");
            VIRTUAL_USED.fetch_sub(stale.used, Ordering::AcqRel);
        }
        end = base;
    }
}

pub(crate) fn tracks_virtual(base: usize) -> bool {
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&base)
}

/// A fresh provider reservation at this address supersedes any unobserved
/// Win32 release of an earlier XMemVirtualAlloc reservation.
/// The base of every reservation made through `XMemVirtualAlloc`.
pub(super) fn bases(out: &mut Vec<usize>) {
    out.extend(RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).keys());
}

pub(crate) fn forget_virtual(base: usize) {
    let mut all = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(stale) = all.remove(&base) {
        VIRTUAL_USED.fetch_sub(stale.used, Ordering::AcqRel);
    }
}

pub(crate) fn virtual_allocation(address: usize, bytes: usize, flags: u32, aperture: bool, optimal: bool) {
    // Successful Win32 allocation calls can leave last-error untouched. Internal
    // probing of the region after the end of address space must not replace it.
    let saved = crate::last_error();
    record(address, bytes, flags, aperture, optimal);
    crate::set_last_error(saved);
}
