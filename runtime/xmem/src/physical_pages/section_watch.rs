//! A write watch for section-backed physical pages, kept by page protection.
//!
//! The OS keeps `MEM_WRITE_WATCH` only for private memory, so a page backed
//! by its shared section (#464) has no watch, and the D3D12 provider digests
//! every texture over one before every batch (#472). Where every view of such
//! a page is a CPU view XMem mapped, XMem can watch it itself: all its views
//! are made `PAGE_READONLY` while it is listed, and the first store through
//! any of them faults into [`fault`], which marks the page written and makes
//! every view read-write again. A scan reports the
//! marked pages and protects them again.
//!
//! The same three rules as the OS watch hold (see `tracking`):
//!
//! - A page is armed (protected, mark cleared) when a rearm lists it, before
//!   the caller reads.
//! - Taking a mark and protecting again happen under one lock, which the fault
//!   handler also takes before it marks and unprotects, so a store either
//!   precedes the take and is reported now, or faults after it and is reported
//!   by the next scan.
//! - Anything that changes the page's mappings or holds drops it from the scan
//!   list, which disarms it here and leaves the view read-write.
//!
//! Only CPU stores fault. A kernel write into a protected view (`ReadFile`,
//! `WriteProcessMemory`) fails instead of faulting, so XMem's own kernel
//! writers call [`release`] over their destination first and [`finish`] once
//! the write has landed. Pages between the two stay open through every scan
//! and arm, and are reported written until the write is finished; the watch is
//! opt-in (`TUXBOX_XMEM_SECTION_WATCH=1`) until runs show the title makes no
//! such writes of its own.
use super::PAGE;
use core::ffi::c_void;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, Once};
use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};

struct Armed {
    /// Every view of the page. A store through any of them changes it.
    views: Vec<usize>,
    /// The views are `PAGE_READONLY` now.
    protected: bool,
    /// A store reached the page since it was last armed or taken.
    written: bool,
}

#[derive(Default)]
struct Registry {
    /// Armed pages by the token whose bytes they show.
    pages: HashMap<u64, Armed>,
    /// Each armed view to its token.
    views: HashMap<usize, u64>,
    /// Tokens marked written since the last scan, each once, so that a scan
    /// looks at those and not at every armed page.
    written: Vec<u64>,
    /// Tokens the OS would not protect, written at every scan until disarmed.
    refused: HashSet<u64>,
    /// Views a kernel write may be landing in, with how many such writes.
    kernel: HashMap<usize, u32>,
}

/// Whether a kernel write may be landing in any of `views`.
fn in_kernel_write(kernel: &HashMap<usize, u32>, views: &[usize]) -> bool {
    !kernel.is_empty() && views.iter().any(|view| kernel.contains_key(view))
}

impl Registry {
    /// Marks the armed page of `token` written, listing it for the next scan.
    fn note(&mut self, token: u64) -> Option<&mut Armed> {
        let entry = self.pages.get_mut(&token)?;
        if !entry.written {
            entry.written = true;
            self.written.push(token);
        }
        Some(entry)
    }
}

static ARMED: Mutex<Option<Registry>> = Mutex::new(None);

const UNKNOWN: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(UNKNOWN);
static HANDLER: Once = Once::new();

/// Whether section-backed pages are watched by protection.
pub(super) fn enabled() -> bool {
    match MODE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let on = std::env::var_os("TUXBOX_XMEM_SECTION_WATCH").is_some_and(|v| v != "0");
            MODE.store(if on { ON } else { OFF }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
pub(crate) fn set_enabled(on: bool) {
    MODE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

fn protect(host: usize, protection: PAGE_PROTECTION_FLAGS) -> bool {
    let mut old = 0;
    // SAFETY: `host` is a committed page of a read-write section view XMem
    // mapped, and only its protection changes.
    unsafe { VirtualProtect(host as *const c_void, PAGE, protection, &mut old) != 0 }
}

fn writable(host: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, VirtualQuery,
    };
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `info` is a local of the size passed; the query reads no title memory.
    let got = unsafe { VirtualQuery(host as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    got != 0 && info.State == MEM_COMMIT && matches!(info.Protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
}

fn install_handler() {
    HANDLER.call_once(|| {
        // The secondary-alias handler takes the pool lock for every access
        // violation. Installed first, it runs after this one, so a store into
        // an armed page by a thread holding the pool lock never reaches it.
        super::private_views::ensure_secondary_alias_veh();
        // A protected view fails a kernel write instead of faulting.
        super::kernel_io::install();
        // SAFETY: `fault` has the handler signature and lives as long as the
        // process: the title imports xmem, so it is never unloaded.
        unsafe { AddVectoredExceptionHandler(1, Some(fault)) };
    });
}

/// Gives every view of `token` `protection`, unless a video-memory guard
/// holds the page (`vram_guard`): then the guard gives it back when it ends.
fn protect_all(token: u64, views: &[usize], protection: PAGE_PROTECTION_FLAGS) -> bool {
    super::vram_guard::protect_or_defer(token, views, protection)
}

/// Gives every view in `views` `protection`. Every view, even after one
/// fails: a view left open would miss stores.
pub(super) fn protect_views(views: &[usize], protection: PAGE_PROTECTION_FLAGS) -> bool {
    let mut ok = true;
    for &view in views {
        ok &= protect(view, protection);
    }
    ok
}

/// Protects every view of `token` and clears its mark. False if the OS
/// refused, in which case the page is not armed and must be checked every
/// time.
pub(super) fn arm(token: u64, views: &[usize]) -> bool {
    install_handler();
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    let registry = armed.get_or_insert_with(Registry::default);
    if registry.pages.try_reserve(1).is_err() || registry.views.try_reserve(views.len()).is_err() {
        registry.refused.insert(token);
        return false;
    }
    for &view in views {
        registry.views.insert(view, token);
    }
    if in_kernel_write(&registry.kernel, views) {
        // Protecting it would fail the write; it is written once that lands.
        registry.pages.insert(token, Armed { views: views.to_vec(), protected: false, written: false });
        registry.note(token);
        registry.refused.remove(&token);
        return true;
    }
    registry.pages.insert(token, Armed { views: views.to_vec(), protected: true, written: false });
    if protect_all(token, views, PAGE_READONLY) {
        registry.refused.remove(&token);
        return true;
    }
    if let Some(entry) = registry.pages.remove(&token) {
        protect_all(token, &entry.views, PAGE_READWRITE);
        for view in entry.views {
            registry.views.remove(&view);
        }
    }
    registry.refused.insert(token);
    false
}

/// Leaves every view of `token` read-write and unwatched.
pub(super) fn disarm(token: u64) {
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(registry) = armed.as_mut() else { return };
    registry.refused.remove(&token);
    if let Some(entry) = registry.pages.remove(&token) {
        if entry.protected {
            protect_all(token, &entry.views, PAGE_READWRITE);
        }
        for view in entry.views {
            registry.views.remove(&view);
        }
    }
}

/// Visits each token written since it was armed or last taken, and arms it
/// again: the pages marked since the last call, not every armed page. A page
/// the OS will not protect, now or when it was armed, is visited every time,
/// and a page a kernel write may be landing in is visited and left open.
pub(super) fn take_written(mut visit: impl FnMut(u64)) {
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(registry) = armed.as_mut() else { return };
    let mut again = Vec::new();
    for token in std::mem::take(&mut registry.written) {
        let Some(entry) = registry.pages.get_mut(&token) else { continue };
        if !entry.written {
            continue;
        }
        if in_kernel_write(&registry.kernel, &entry.views) {
            again.push(token);
            visit(token);
            continue;
        }
        entry.written = false;
        entry.protected = protect_all(token, &entry.views, PAGE_READONLY);
        if !entry.protected {
            protect_all(token, &entry.views, PAGE_READWRITE);
            entry.written = true;
            again.push(token);
        }
        visit(token);
    }
    registry.written = again;
    for &token in &registry.refused {
        visit(token);
    }
}

/// Marks every armed page with a view in `[start, end)` written and leaves
/// all its views read-write until [`finish`] over the same range, so a kernel
/// write can land.
pub(crate) fn release(start: usize, end: usize) {
    if MODE.load(Ordering::Relaxed) != ON {
        return;
    }
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    let registry = armed.get_or_insert_with(Registry::default);
    let mut host = start & !(PAGE - 1);
    while host < end {
        let writes = registry.kernel.entry(host).or_default();
        *writes = writes.saturating_add(1);
        if let Some(&token) = registry.views.get(&host)
            && let Some(entry) = registry.note(token)
            && entry.protected
        {
            protect_all(token, &entry.views, PAGE_READWRITE);
            entry.protected = false;
        }
        host += PAGE;
    }
}

/// Ends a kernel write [`release`] began over `[start, end)`. Each page it
/// opened stays written until the next scan, which reports it and protects it
/// again once no other kernel write may be landing in it.
pub(crate) fn finish(start: usize, end: usize) {
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(registry) = armed.as_mut() else { return };
    let mut host = start & !(PAGE - 1);
    while host < end {
        if let Some(writes) = registry.kernel.get_mut(&host) {
            *writes -= 1;
            if *writes == 0 {
                registry.kernel.remove(&host);
            }
            // The write may have landed after a scan reported the page.
            if let Some(&token) = registry.views.get(&host) {
                registry.note(token);
            }
        }
        host += PAGE;
    }
}

/// Marks `token` written if it is armed, for a write that reaches it through
/// a view XMem does not protect (a GPU tile's).
pub(super) fn mark(token: u64) {
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(registry) = armed.as_mut() {
        registry.note(token);
    }
}

/// # Safety
///
/// Only the OS calls this, as a vectored exception handler, with the pointers
/// it documents for one.
pub(super) unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    if info.is_null() {
        return CONTINUE_SEARCH;
    }
    // SAFETY: `info` is non-null, and the OS passes a vectored handler a valid `EXCEPTION_POINTERS`.
    let record = unsafe { (*info).ExceptionRecord };
    if record.is_null() {
        return CONTINUE_SEARCH;
    }
    // SAFETY: `record` is non-null and is the OS's record of this fault, alive while the handler runs.
    let record = unsafe { &*record };
    // Only stores (ExceptionInformation[0] == 1) can come from an armed page.
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || record.ExceptionInformation[0] != 1
    {
        return CONTINUE_SEARCH;
    }
    let host = record.ExceptionInformation[1] & !(PAGE - 1);
    // A video-memory guard holds the view: its handler brings the copy in and
    // gives the views this watch's protection back, and the store faults here
    // again if they are still read-only. It is asked here too, since it may
    // have passed the store on just before a refresh guarded the page again
    // (`vram_guard::refresh_export`); then no handler would take it.
    let held = || {
        // SAFETY: the OS's pointers for this fault, passed on as it gave them.
        super::vram_guard::holds_view(host) && unsafe { super::vram_guard::fault(info) } == CONTINUE_EXECUTION
    };
    if held() {
        return CONTINUE_EXECUTION;
    }
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    // Marked before unprotecting: a store that gets through is already reported.
    let entry = armed.as_mut().and_then(|registry| {
        let token = *registry.views.get(&host)?;
        Some((token, registry.note(token)?))
    });
    let Some((token, entry)) = entry else {
        drop(armed);
        // Disarmed between the fault and now: the view is read-write again,
        // and the store succeeds when it runs again.
        return if writable(host) || held() { CONTINUE_EXECUTION } else { CONTINUE_SEARCH };
    };
    if entry.protected {
        // Open every view: the page is written, so no later store matters
        // until the next scan protects them again.
        if !protect_all(token, &entry.views, PAGE_READWRITE) {
            return CONTINUE_SEARCH;
        }
        entry.protected = false;
    }
    // Another thread may have unprotected it between the fault and now; the
    // store succeeds when it runs again either way.
    CONTINUE_EXECUTION
}

#[cfg(test)]
pub(crate) fn is_protected(host: usize) -> bool {
    let armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    armed
        .as_ref()
        .and_then(|registry| registry.pages.get(registry.views.get(&host)?))
        .is_some_and(|entry| entry.protected)
}
