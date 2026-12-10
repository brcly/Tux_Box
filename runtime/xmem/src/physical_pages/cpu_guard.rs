//! Guards on the CPU views of physical pages whose bytes the GPU holds
//! elsewhere for now.
//!
//! TuxBox's D3D12 layer can leave a texture's image newer than the pages
//! under it until something else needs them. In its check mode it asks XMem
//! to make every CPU-reachable view of those pages inaccessible meanwhile. A
//! touch lifts the guard on that memory and is counted, so a CPU read of
//! stale bytes shows up instead of passing silently. The touch still sees the
//! old bytes: a fault handler cannot wait for the GPU.
use super::{PAGE, POOL, Pool};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once};
use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, VirtualProtect};

#[derive(Default)]
pub(super) struct Guards {
    /// View page -> the token it shows.
    views: HashMap<usize, u64>,
    /// Token -> its guarded views and their earlier protection.
    tokens: HashMap<u64, Vec<(usize, PAGE_PROTECTION_FLAGS)>>,
    /// Every view guarded at some time. A touch lifts the guard on all its
    /// token's views at once, so another thread's fault on one of them can
    /// reach the handler after that and must run again.
    known: HashSet<usize>,
}

static GUARDS: Mutex<Option<Guards>> = Mutex::new(None);
static HANDLER: Once = Once::new();
/// Tokens guarded, views left unguarded because they are held, touches, and
/// the address of the last touch.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Guards each CPU-reachable view of the tokens mapped over `at..end`.
/// `protect` makes a view inaccessible and returns its old protection.
pub(super) fn guard(
    pool: &Pool,
    guards: &mut Guards,
    at: usize,
    end: usize,
    mut protect: impl FnMut(usize) -> Option<PAGE_PROTECTION_FLAGS>,
) {
    for page in (at & !(PAGE - 1)..end).step_by(PAGE) {
        let Some(&token) = pool.mappings.get(&page) else { continue };
        if guards.tokens.contains_key(&token) {
            continue;
        }
        let mut list = Vec::new();
        for &view in pool.views_of(token) {
            if !super::reservations::cpu_reachable(pool, view) {
                continue;
            }
            // A held view is in use by someone who already has its bytes.
            if pool.view_holds.contains_key(&view) {
                COUNTS[1].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if let Some(old) = protect(view) {
                list.push((view, old));
                guards.views.insert(view, token);
                guards.known.insert(view);
            }
        }
        if !list.is_empty() {
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
            guards.tokens.insert(token, list);
        }
    }
}

/// Lifts the guard on `token`, giving each view back its protection.
pub(super) fn lift(guards: &mut Guards, token: u64, mut restore: impl FnMut(usize, PAGE_PROTECTION_FLAGS)) {
    if let Some(views) = guards.tokens.remove(&token) {
        for (view, old) in views {
            restore(view, old);
            guards.views.remove(&view);
        }
    }
}

/// The token a touch of `address` lifts the guard on, if it is guarded.
pub(super) fn touched(guards: &Guards, address: usize) -> Option<u64> {
    guards.views.get(&(address & !(PAGE - 1))).copied()
}

fn restore(view: usize, old: PAGE_PROTECTION_FLAGS) {
    let mut was = 0;
    // SAFETY: the view is a page XMem mapped; only its protection changes.
    unsafe { VirtualProtect(view as _, PAGE, old, &mut was) };
}

#[unsafe(export_name = "TuxBoxGuardCpuViews")]
pub extern "system" fn guard_export(address: u64, bytes: u64) {
    HANDLER.call_once(|| {
        // SAFETY: the handler only reads the exception record and this module's state.
        unsafe { AddVectoredExceptionHandler(1, Some(fault)) };
    });
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut guards = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    guard(&pool, guards.get_or_insert_with(Default::default), at, at.saturating_add(bytes), |view| {
        let mut old = 0;
        // SAFETY: the view is a page XMem mapped; only its protection changes.
        (unsafe { VirtualProtect(view as _, PAGE, PAGE_NOACCESS, &mut old) } != 0).then_some(old)
    });
}

#[unsafe(export_name = "TuxBoxUnguardCpuViews")]
pub extern "system" fn unguard_export(address: u64, bytes: u64) {
    let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else { return };
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut guards = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(guards) = guards.as_mut() else { return };
    for page in (at & !(PAGE - 1)..at.saturating_add(bytes)).step_by(PAGE) {
        if let Some(&token) = pool.mappings.get(&page) {
            lift(guards, token, restore);
        }
    }
}

/// # Safety
/// `out` must be writable for four `u64`s.
#[unsafe(export_name = "TuxBoxCpuGuardCounts")]
pub unsafe extern "system" fn counts_export(out: *mut [u64; 4]) {
    let values = core::array::from_fn(|i| {
        if i == 3 { COUNTS[3].load(Ordering::Relaxed) } else { COUNTS[i].swap(0, Ordering::Relaxed) }
    });
    // SAFETY: the caller passes four writable u64s.
    unsafe { out.write(values) };
}

unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a valid record for the duration of the call.
    let Some(record) = (unsafe { info.as_ref() }).and_then(|info| unsafe { info.ExceptionRecord.as_ref() }) else {
        return CONTINUE_SEARCH;
    };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let address = record.ExceptionInformation[1];
    let mut guards = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(guards) = guards.as_mut() else { return CONTINUE_SEARCH };
    let Some(token) = touched(guards, address) else {
        // Another thread's touch may have lifted this view's guard after
        // this fault was raised; then the access can simply run again.
        let write = record.ExceptionInformation[0] == 1;
        let lifted = record.ExceptionInformation[0] <= 1
            && guards.known.contains(&(address & !(PAGE - 1)))
            && super::private_alias_veh::page_allows_access(address, write);
        return if lifted { CONTINUE_EXECUTION } else { CONTINUE_SEARCH };
    };
    lift(guards, token, restore);
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    COUNTS[3].store(address as u64, Ordering::Relaxed);
    CONTINUE_EXECUTION
}

#[cfg(test)]
#[path = "../tests/cpu_guard.rs"]
mod tests;
