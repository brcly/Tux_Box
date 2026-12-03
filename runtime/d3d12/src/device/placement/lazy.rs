//! Which GPU-written textures can wait to be published.
//!
//! A texture the GPU writes is copied back into title memory after the batch,
//! in case something reads it there. In ProjectScarlett, at the scene where
//! the title stalls, that is about 265 render targets and 2-3 GB every five
//! seconds, nearly all named by heap write bitmaps; a sampled run saw the
//! title touch none of them. Publishing such a texture only when something
//! reads it would save that work.
//!
//! Some readers do not go through the CPU and could not ask for it:
//!
//! - An imported buffer over the texture's bytes lets the GPU read title
//!   memory directly.
//! - Another placed image over the same bytes is built from title memory, so
//!   it needs the GPU's bytes there.
//!
//! A texture either reaches is published as now, as is one that shares a page
//! with another placed image. The others are deferred, unless
//! `TUXBOX_LAZY_PUBLICATION=0`: their pages are made
//! inaccessible, and the first access to one faults into [`handler`], which
//! reads the texture back, publishes it and gives the pages back. With
//! `count` nothing is deferred; what would be is tallied.
use super::heap_writes::Copier;
use super::writeback::{Readback, Spares};
use super::{Texture, lock};
use core::ffi::c_void;
use core::ops::Range;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Once, Weak};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_COPY, ID3D12Device};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, VirtualProtect};

/// Why a texture must be published now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reason {
    /// An imported buffer covers some of its bytes.
    Import,
    /// Another live placed image overlaps its range.
    Alias,
    /// Another live placed image has bytes in one of its pages. Deferring
    /// protects whole pages, so reading or publishing that image would fault
    /// and publish this one every time.
    Page,
    /// A page-table update can expose these bytes through a different VA.
    PageTable,
}

/// `TUXBOX_LAZY_PUBLICATION`: deferring unless `0`; `count` tallies what
/// would be deferred and publishes everything.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Count,
    On,
}

pub(super) fn mode() -> Mode {
    static MODE: LazyLock<Mode> = LazyLock::new(|| match std::env::var("TUXBOX_LAZY_PUBLICATION").ok().as_deref() {
        Some("count") => Mode::Count,
        Some("0") => Mode::Off,
        _ => Mode::On,
    });
    *MODE
}

/// Whether `range` must be published now: `others` are the ranges of the
/// other live placed images near it, and `imported` says whether an import
/// covers any of a range.
pub(super) fn choose(
    range: &Range<u64>,
    others: impl Iterator<Item = Range<u64>>,
    imported: impl Fn(&Range<u64>) -> bool,
) -> Option<Reason> {
    let pages = pages_of(range);
    if imported(&pages) {
        return Some(Reason::Import);
    }
    let mut reason = None;
    for other in others {
        if other.start < range.end && range.start < other.end {
            return Some(Reason::Alias);
        }
        if other.start < pages.end && pages.start < other.end {
            reason = Some(Reason::Page);
        }
    }
    reason
}

/// A placed image no larger than this could start below a texture and still
/// reach it; the alias search looks no further back.
const LARGEST: u64 = 1 << 31;

/// Whether `texture` must be published now.
pub(super) fn reason(texture: &Arc<Texture>) -> Option<Reason> {
    if texture.has_page_table() {
        return Some(Reason::PageTable);
    }
    let range = texture.address..texture.address.saturating_add(texture.size);
    let others = texture.images.upgrade().map(|images| {
        let map = lock(&images.map);
        // To the end of its last page: an image starting there shares it.
        map.range(range.start.saturating_sub(LARGEST)..pages_of(&range).end)
            .flat_map(|(_, aliases)| aliases.iter())
            .filter_map(|alias| alias.texture.upgrade())
            .filter(|other| !Arc::ptr_eq(other, texture))
            .map(|other| other.address..other.address.saturating_add(other.size))
            .collect::<Vec<_>>()
    });
    choose(&range, others.unwrap_or_default().into_iter(), |pages| {
        super::gpu_writes::any_import_overlaps(pages) || overlaps_userptr(pages)
    })
}

struct Tally {
    since: Instant,
    deferred: (u64, u64),
    import: (u64, u64),
    alias: (u64, u64),
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);
static WINDOWS: AtomicU64 = AtomicU64::new(0);

/// With `count`, note what `written` would publish now and what it would
/// defer, and log the totals about every five seconds.
pub(super) fn count(written: &[Arc<Texture>]) {
    if mode() != Mode::Count || written.is_empty() {
        return;
    }
    let mut tally = lock(&TALLY);
    let now = Instant::now();
    let tally = tally.get_or_insert_with(|| Tally { since: now, deferred: (0, 0), import: (0, 0), alias: (0, 0) });
    for texture in written {
        let slot = match reason(texture) {
            None => &mut tally.deferred,
            Some(Reason::Import) => &mut tally.import,
            Some(Reason::Alias | Reason::Page | Reason::PageTable) => &mut tally.alias,
        };
        slot.0 += 1;
        slot.1 += texture.size;
    }
    if now.duration_since(tally.since) >= Duration::from_secs(5) {
        let window = WINDOWS.fetch_add(1, Ordering::Relaxed) + 1;
        let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        crate::diagnostics::log(&format!(
            "lazy publication (count) window {window} {:.1}s: would defer {} textures ({:.1} MiB); publish now \
             {} for an import ({:.1} MiB), {} for an alias or remappable pages ({:.1} MiB)",
            now.duration_since(tally.since).as_secs_f64(),
            tally.deferred.0,
            mib(tally.deferred.1),
            tally.import.0,
            mib(tally.import.1),
            tally.alias.0,
            mib(tally.alias.1),
        ));
        *tally = Tally { since: now, deferred: (0, 0), import: (0, 0), alias: (0, 0) };
    }
}

pub(super) const PAGE: u64 = 4096;
/// `PAGE` as a step and a length.
const PAGE_BYTES: usize = 4096;

/// The pages `range` touches.
pub(super) fn pages_of(range: &Range<u64>) -> Range<u64> {
    range.start / PAGE * PAGE..range.end.div_ceil(PAGE) * PAGE
}

/// Pages made inaccessible, each with how many deferred ranges hold it and
/// its protection before the first did.
#[derive(Default)]
pub(super) struct Pages {
    held: BTreeMap<u64, (u32, u32)>,
}

impl Pages {
    /// Hold every page of `range`; `protect` makes a page inaccessible and
    /// returns what it was. If one refuses, `restore` gives the pages this
    /// call protected their old protection back and nothing is held.
    /// `restore` sets a protection and returns the one it replaced.
    pub(super) fn protect(
        &mut self,
        range: Range<u64>,
        mut protect: impl FnMut(u64) -> Option<u32>,
        mut restore: impl FnMut(u64, u32) -> Option<u32>,
    ) -> bool {
        let mut done = Vec::new();
        for page in range.step_by(PAGE_BYTES) {
            if let Some(entry) = self.held.get_mut(&page) {
                entry.0 += 1;
                done.push(page);
                continue;
            }
            // A page the title already closed remains its own. Holding it would
            // close it again at publication even if the title reopened it.
            let Some(old) = protect(page).filter(|&old| old != PAGE_NOACCESS.0) else {
                for page in done {
                    if let Some((page, now)) = self.drop_hold(page, &mut restore) {
                        let _ = restore(page, now);
                    }
                }
                return false;
            };
            self.held.insert(page, (1, old));
            done.push(page);
        }
        true
    }

    /// Let go of every page of `range`; `restore` gives a page its old
    /// protection once nothing holds it. Returns the pages whose protection
    /// the title changed while they were held, with that protection, to be set
    /// again once the caller is done with title memory.
    pub(super) fn release(
        &mut self,
        range: Range<u64>,
        mut restore: impl FnMut(u64, u32) -> Option<u32>,
    ) -> Vec<(u64, u32)> {
        range.step_by(PAGE_BYTES).filter_map(|page| self.drop_hold(page, &mut restore)).collect()
    }

    fn drop_hold(&mut self, page: u64, restore: &mut impl FnMut(u64, u32) -> Option<u32>) -> Option<(u64, u32)> {
        let entry = self.held.get_mut(&page)?;
        entry.0 -= 1;
        if entry.0 != 0 {
            return None;
        }
        let old = entry.1;
        self.held.remove(&page);
        // A page that is no longer inaccessible had its protection changed by
        // the title while held, such as a page it closed and opened again.
        let now = restore(page, old)?;
        (now != PAGE_NOACCESS.0).then_some((page, now))
    }

    pub(super) fn covers(&self, address: u64) -> bool {
        self.held.contains_key(&(address / PAGE * PAGE))
    }
}

/// Live `OpenExistingHeapFromAddress*` userptr extents whose 4 KiB pages
/// must stay accessible (`PAGE_READWRITE`) while any native `ID3D12Heap`
/// reference exists: Linux `amdgpu` HMM validation rejects a command stream
/// with `-EPERM` if any page of a bound userptr BO is `PAGE_NOACCESS`.
#[derive(Default)]
struct UserptrRanges {
    ranges: BTreeMap<(u64, u64), u32>,
    max_span: u64,
}

impl UserptrRanges {
    fn insert(&mut self, range: Range<u64>) {
        if range.start >= range.end {
            return;
        }
        let span = range.end - range.start;
        self.max_span = self.max_span.max(span);
        *self.ranges.entry((range.start, range.end)).or_insert(0) += 1;
    }

    fn remove(&mut self, range: &Range<u64>) {
        let key = (range.start, range.end);
        if let Some(count) = self.ranges.get_mut(&key) {
            if *count > 1 {
                *count -= 1;
            } else {
                self.ranges.remove(&key);
                if self.ranges.is_empty() {
                    self.max_span = 0;
                }
            }
        }
    }

    fn overlaps(&self, query: &Range<u64>) -> bool {
        if query.start >= query.end || self.ranges.is_empty() {
            return false;
        }
        let lo = query.start.saturating_sub(self.max_span);
        self.ranges.range((lo, 0)..(query.end, 0)).any(|(&(start, end), _)| start < query.end && query.start < end)
    }
}

/// A deferred texture and what publishing it on demand needs.
struct Held {
    texture: Weak<Texture>,
    pages: Range<u64>,
    device: ID3D12Device,
}

#[derive(Default)]
struct State {
    pages: Pages,
    held: Vec<Held>,
    userptr: UserptrRanges,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Mutex::default);

/// Keeps an imported userptr page range pinned out of `PAGE_NOACCESS` until
/// its native `ID3D12Heap` is destroyed.
pub(in super::super) struct UserptrPin(Option<Range<u64>>);

impl Drop for UserptrPin {
    fn drop(&mut self) {
        if let Some(range) = self.0.take() {
            lock(&STATE).userptr.remove(&range);
        }
    }
}

fn overlaps_userptr(range: &Range<u64>) -> bool {
    mode() == Mode::On && lock(&STATE).userptr.overlaps(range)
}

/// Record `range` as an active userptr import and publish/release any deferred
/// placed textures covering its pages before the host imports it.
pub(in super::super) fn pin_userptr(range: Range<u64>) -> UserptrPin {
    if range.start >= range.end || mode() != Mode::On {
        return UserptrPin(None);
    }
    pin_userptr_inner(range, true)
}

#[cfg(test)]
pub(in super::super) fn pin_userptr_for_test(range: Range<u64>) -> UserptrPin {
    pin_userptr_inner(range, true)
}

#[cfg(test)]
pub(in super::super) fn is_userptr_pinned(range: &Range<u64>) -> bool {
    lock(&STATE).userptr.overlaps(&pages_of(range))
}

fn pin_userptr_inner(range: Range<u64>, release_deferred: bool) -> UserptrPin {
    let pages = pages_of(&range);
    let mut targets: Vec<(Arc<Texture>, ID3D12Device)> = Vec::new();
    {
        let mut state = lock(&STATE);
        state.userptr.insert(pages.clone());
        if release_deferred {
            let mut index = 0;
            while index < state.held.len() {
                let overlaps = {
                    let held = &state.held[index];
                    held.pages.start < pages.end && pages.start < held.pages.end
                };
                if !overlaps {
                    index += 1;
                    continue;
                }
                if let Some(texture) = state.held[index].texture.upgrade() {
                    let held = &state.held[index];
                    targets.push((texture, held.device.clone()));
                    index += 1;
                } else {
                    let dead = state.held.swap_remove(index);
                    // Nothing writes these pages back: the title's protection returns at once.
                    drop(Reopen(state.pages.release(dead.pages, set_protection)));
                }
            }
        }
    }
    if !targets.is_empty() {
        let nested = PUBLISHING.with(|flag| flag.replace(true));
        for (texture, device) in targets {
            if !nested
                && texture.deferred.load(Ordering::Acquire)
                && let Err(error) = publish_now(&texture, &device)
            {
                static FAILED: Once = Once::new();
                crate::diagnostics::log_once(&FAILED, || {
                    format!("lazy publication: publishing a deferred texture before import failed: {error:?}")
                });
            }
            release(&texture);
        }
        PUBLISHING.with(|flag| flag.set(nested));
    }
    UserptrPin(Some(pages))
}

fn set_protection(page: u64, protection: u32) -> Option<u32> {
    let mut old = PAGE_PROTECTION_FLAGS(0);
    // SAFETY: only the page's protection changes; the page lies in title memory a placed texture covers.
    unsafe { VirtualProtect(page as *const c_void, PAGE_BYTES, PAGE_PROTECTION_FLAGS(protection), &mut old) }
        .ok()
        .map(|()| old.0)
}

/// Leave `texture` unpublished until something touches its pages. False if
/// they could not be protected, in which case the caller publishes it now.
pub(super) fn defer(texture: &Arc<Texture>, device: &ID3D12Device) -> bool {
    install_handler();
    let mut state = lock(&STATE);
    if texture.deferred.load(Ordering::Acquire) {
        // Already deferred: its pages are still protected, and the GPU's
        // newest bytes are what an access will read back.
        return true;
    }
    let pages = pages_of(&(texture.address..texture.address.saturating_add(texture.size)));
    if state.userptr.overlaps(&pages) {
        return false;
    }
    let protected = state.pages.protect(pages.clone(), |page| set_protection(page, PAGE_NOACCESS.0), set_protection);
    if !protected {
        return false;
    }
    texture.deferred.store(true, Ordering::Release);
    state.held.push(Held { texture: Arc::downgrade(texture), pages, device: device.clone() });
    true
}

/// Protections the title set on a deferred texture's pages while they were
/// held. They are set again when this drops, after the provider is done with
/// title memory, so that a publication sees the pages as they were when it
/// was deferred.
#[derive(Default)]
pub(super) struct Reopen(Vec<(u64, u32)>);

impl Drop for Reopen {
    fn drop(&mut self) {
        for &(page, protection) in &self.0 {
            let _ = set_protection(page, protection);
        }
    }
}

/// Give a deferred texture's pages back, before the provider writes or reads
/// its title memory or when the texture goes. Title memory then still holds
/// what it held when the texture was deferred. Keep the result until done
/// with title memory.
pub(super) fn release(texture: &Texture) -> Reopen {
    if !texture.deferred.swap(false, Ordering::AcqRel) {
        return Reopen::default();
    }
    let mut state = lock(&STATE);
    let target = core::ptr::from_ref(texture);
    let Some(index) = state.held.iter().position(|held| held.texture.as_ptr() == target) else {
        return Reopen::default();
    };
    let held = state.held.swap_remove(index);
    Reopen(state.pages.release(held.pages, set_protection))
}

fn install_handler() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        // SAFETY: `handler` has the handler signature and lives as long as the process.
        unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    });
}

thread_local!(static PUBLISHING: core::cell::Cell<bool> = const { core::cell::Cell::new(false) });

/// The first access to a deferred texture's pages: publish every deferred
/// texture on the page, give their pages back and retry the access.
unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CONTINUE: i32 = -1;
    const SEARCH: i32 = 0;
    // SAFETY: the system passes a valid record for the exception being dispatched.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode.0.cast_unsigned() != 0xc000_0005 || record.NumberParameters < 2 {
        return SEARCH;
    }
    let address = record.ExceptionInformation[1] as u64;
    let targets: Vec<(Weak<Texture>, ID3D12Device)> = {
        let state = lock(&STATE);
        if !state.pages.covers(address) {
            return SEARCH;
        }
        let page = address / PAGE * PAGE;
        state
            .held
            .iter()
            .filter(|held| held.pages.contains(&page))
            .map(|held| (held.texture.clone(), held.device.clone()))
            .collect()
    };
    // A publication that faults on another deferred page is not published
    // again from inside itself: its pages are only given back.
    let nested = PUBLISHING.with(|flag| flag.replace(true));
    for (texture, device) in targets {
        let Some(texture) = texture.upgrade() else { continue };
        // Logged at powers of two: what touched a deferred texture's pages.
        {
            static ON_ACCESS: AtomicU64 = AtomicU64::new(0);
            let n = ON_ACCESS.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                let pc = record.ExceptionAddress as u64;
                let mut base = core::ptr::null_mut();
                // SAFETY: only looks up the module holding `pc`.
                unsafe {
                    windows::Win32::System::Diagnostics::Debug::RtlPcToFileHeader(pc as *const c_void, &mut base)
                };
                let mut name = [0u16; 260];
                // SAFETY: `name` is a writable buffer of its length.
                let len = unsafe {
                    windows::Win32::System::LibraryLoader::GetModuleFileNameW(
                        Some(windows::Win32::Foundation::HMODULE(base)),
                        &mut name,
                    )
                } as usize;
                let module = String::from_utf16_lossy(&name[..len]);
                let module = module.rsplit(['\\', '/']).next().unwrap_or("?").to_owned();
                crate::diagnostics::log(&format!(
                    "lazy publication: {n} published on access (last {:#x}, {} bytes, write {}, from {module}+{:#x}, nested {nested})",
                    texture.address,
                    texture.size,
                    record.ExceptionInformation[0],
                    pc.wrapping_sub(base as u64)
                ));
            }
        }
        if !nested && let Err(error) = publish_now(&texture, &device) {
            static FAILED: Once = Once::new();
            crate::diagnostics::log_once(&FAILED, || {
                format!("lazy publication: publishing a deferred texture on access failed: {error:?}")
            });
        }
        // Published or not, the access goes ahead with the pages open.
        release(&texture);
    }
    PUBLISHING.with(|flag| flag.set(nested));
    CONTINUE
}

/// Read `texture` back on a copy queue of its own and publish it now. The
/// readback parts are the copy queue's own too: a queue's spares hold lists
/// of that queue's type, and a direct list on a copy queue is invalid.
fn publish_now(texture: &Arc<Texture>, device: &ID3D12Device) -> windows::core::Result<()> {
    static COPIER: Mutex<Option<(Copier, Arc<Spares>)>> = Mutex::new(None);
    let mut copier = lock(&COPIER);
    let (copier, spares) = match copier.as_mut() {
        Some(parts) => parts,
        None => copier.insert((Copier::new(device)?, Arc::default())),
    };
    let readback = Readback::record(device, D3D12_COMMAND_LIST_TYPE_COPY, core::slice::from_ref(texture), spares)?;
    let result = copier.run("CPU access readback", &readback.list).and_then(|()| readback.complete());
    readback.recycle();
    result
}

#[cfg(test)]
#[path = "../../tests/device/placement/lazy.rs"]
mod tests;
