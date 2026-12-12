//! Skip the check of a placed texture that nothing wrote.
//!
//! A refresh used to digest every viewed texture to learn that the title had
//! changed none of them. XMem can say which textures a CPU write may have
//! reached: it allocates private memory with an OS write watch, and gives each
//! watched range a cell to read with one atomic load. A refresh asks XMem once
//! to collect what the OS saw (`scan`), then digests only the textures whose
//! cell is set, and the ones XMem cannot track: pages under a host import,
//! which the GPU can write, section-backed pages, and memory that is not
//! XMem's. The digest still decides what is uploaded.
//!
//! The order that keeps a write from being missed is XMem's to explain
//! (`xmem/src/physical_pages/tracking.rs`). This side keeps one rule: rearm
//! the watch, and clear the texture's own note, before reading the bytes. A
//! write that lands during the read then sets one of them again, and the next
//! refresh reads the texture once more.
//!
//! A texture over pages that are under a host import is a case of its own.
//! The GPU writes such pages with no CPU store. Where the host's imports
//! leave the OS write watch alone (`host_profile::quiet_imports` probes it),
//! XMem goes on watching the CPU side and marks the watch `Held`; whether the
//! GPU wrote the texture is then asked of `gpu_writes`, the provider's own
//! record. Elsewhere such a texture is checked every time.
//!
//! `TUXBOX_PLACEMENT_WATCH=0` turns this off, in XMem too, and every viewed
//! texture is digested as before.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::core::{s, w};

type WatchRange = unsafe extern "system" fn(u64, u64, *mut *const AtomicU32) -> u64;
type Rearm = unsafe extern "system" fn(u64) -> u32;
type Scan = unsafe extern "system" fn() -> u32;
type Note = unsafe extern "system" fn(u64, u64);
type Unwatch = unsafe extern "system" fn(u64);
type WatchHeld = unsafe extern "system" fn(i32);

/// XMem's write-tracking exports.
#[derive(Clone, Copy)]
pub(in super::super) struct Exports {
    pub(in super::super) watch: WatchRange,
    pub(in super::super) rearm: Rearm,
    pub(in super::super) scan: Scan,
    pub(in super::super) note: Note,
    pub(in super::super) unwatch: Unwatch,
    /// `TuxBoxWatchHeldPages`, which an older XMem lacks.
    pub(in super::super) watch_held: Option<WatchHeld>,
}

fn lookup() -> Option<Exports> {
    if std::env::var("TUXBOX_PLACEMENT_WATCH").as_deref() == Ok("0") {
        return None;
    }
    // SAFETY: the names and signatures are XMem's write-tracking exports.
    unsafe {
        let module = GetModuleHandleW(w!("xmem.dll")).ok()?;
        type Symbol = unsafe extern "system" fn() -> isize;
        Some(Exports {
            watch: core::mem::transmute::<Symbol, WatchRange>(GetProcAddress(module, s!("TuxBoxWatchPhysicalRange"))?),
            rearm: core::mem::transmute::<Symbol, Rearm>(GetProcAddress(module, s!("TuxBoxRearmPhysicalWatch"))?),
            scan: core::mem::transmute::<Symbol, Scan>(GetProcAddress(module, s!("TuxBoxScanPhysicalWrites"))?),
            note: core::mem::transmute::<Symbol, Note>(GetProcAddress(module, s!("TuxBoxNotePhysicalWrite"))?),
            unwatch: core::mem::transmute::<Symbol, Unwatch>(GetProcAddress(module, s!("TuxBoxUnwatchPhysicalRange"))?),
            watch_held: GetProcAddress(module, s!("TuxBoxWatchHeldPages"))
                .map(|symbol| core::mem::transmute::<Symbol, WatchHeld>(symbol)),
        })
    }
}

#[cfg(test)]
thread_local! {
    /// A fake for the calling test's thread only, as `heap::backing::TEST_EXPORTS`.
    pub(in super::super) static TEST_EXPORTS: core::cell::Cell<Option<Exports>> = const { core::cell::Cell::new(None) };
}

fn exports() -> Option<Exports> {
    #[cfg(test)]
    if let Some(exports) = TEST_EXPORTS.get() {
        return Some(exports);
    }
    // The title links XMem, so it is loaded before the first device exists.
    static EXPORTS: OnceLock<Option<Exports>> = OnceLock::new();
    *EXPORTS.get_or_init(lookup)
}

/// How many scans have begun. A scan runs under `SCANNING`.
static SCANNED: AtomicU64 = AtomicU64::new(0);
static SCANNING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
thread_local! {
    /// A test's choice of `TUXBOX_PLACEMENT_LAZY_FLUSH`, for its thread.
    pub(in super::super) static TEST_LAZY_FLUSH: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

fn lazy_flush() -> bool {
    #[cfg(test)]
    if TEST_LAZY_FLUSH.get() {
        return true;
    }
    static LAZY: OnceLock<bool> = OnceLock::new();
    *LAZY.get_or_init(|| std::env::var("TUXBOX_PLACEMENT_LAZY_FLUSH").as_deref() == Ok("1"))
}

/// How many submissions have refreshed, and the count at the last scan made
/// for a title's cache flush.
static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static FLUSH_SCANNED: AtomicU64 = AtomicU64::new(u64::MAX);

/// Why a refresh runs, with the scan count as it arrived, before it waited
/// for its turn.
#[derive(Clone, Copy)]
pub(super) enum Arrival {
    /// A submission, which must see every write the title made before it.
    Submit(u64),
    /// The title flushed its CPU cache. The refresh takes upload work off the
    /// next submission, which checks everything again whatever happens here.
    Flush(u64),
    /// Only textures that were noted written are refreshed.
    Noted,
}

thread_local! {
    /// The scan count as this thread's submission began, while it lasts
    /// (`scan_for_submission`).
    static SUBMISSION: core::cell::Cell<Option<u64>> = const { core::cell::Cell::new(None) };
}

pub(super) fn arrival() -> Arrival {
    Arrival::Submit(SUBMISSION.get().unwrap_or_else(|| SCANNED.load(Ordering::Acquire)))
}

/// A submission's own scan, made before the provider reads title memory for
/// it: the descriptor heaps' index maps first, then placement's plans.
pub(crate) struct SubmissionScan(Option<u64>);

impl Drop for SubmissionScan {
    fn drop(&mut self) {
        SUBMISSION.set(self.0);
    }
}

/// Brings XMem's marks of the title's CPU writes made before this submission,
/// once. While the result lives, `arrival` on this thread answers with this
/// scan's arrival, so the submission's plans find the scan done rather than
/// asking the OS about every watched allocation again. The title's thread is
/// inside the submission meanwhile, and another thread's stores are not
/// ordered before it.
pub(crate) fn scan_for_submission() -> SubmissionScan {
    let start = SCANNED.load(Ordering::Acquire);
    scan_since(Arrival::Submit(start));
    SubmissionScan(SUBMISSION.replace(Some(start)))
}

pub(super) fn arrival_of_flush() -> Arrival {
    Arrival::Flush(SCANNED.load(Ordering::Acquire))
}

/// `scan` for a refresh that arrived at `arrival`. A scan that began after the
/// refresh arrived has seen every write the title made before submitting it,
/// so a refresh that waited behind another queue's does not scan again.
/// `Some(0)` then.
///
/// A title can flush its cache hundreds of times between two submissions,
/// and a scan asks the OS about every watched allocation. With
/// `TUXBOX_PLACEMENT_LAZY_FLUSH=1` only the first flush after a submission
/// scans. What the others leave unseen, the next submission's scan finds, and
/// uploads itself. That is later than the flush asked for: a batch already
/// submitted, and held behind a label wait, can run after the flush and
/// before that upload. So it is off unless asked for.
pub(super) fn scan_since(arrival: Arrival) -> Option<u32> {
    let exports = exports()?;
    let arrival = match arrival {
        Arrival::Submit(arrival) => {
            SUBMITTED.fetch_add(1, Ordering::AcqRel);
            arrival
        }
        Arrival::Flush(arrival) => {
            let submitted = SUBMITTED.load(Ordering::Acquire);
            if lazy_flush() && FLUSH_SCANNED.swap(submitted, Ordering::AcqRel) == submitted {
                return Some(0);
            }
            arrival
        }
        Arrival::Noted => return Some(0),
    };
    let _turn = SCANNING.lock().unwrap_or_else(|e| e.into_inner());
    if SCANNED.load(Ordering::Acquire) != arrival {
        return Some(0);
    }
    SCANNED.fetch_add(1, Ordering::AcqRel);
    // SAFETY: the export takes no arguments.
    Some(unsafe { (exports.scan)() })
}

/// Tells XMem whether this host's imports leave the OS write watch alone, so
/// that pages under an import hold can keep their CPU write watch.
/// `quiet` is only asked where XMem tracks writes, and XMem is only told when
/// the answer is new.
pub(in super::super) fn watch_held_pages(quiet: impl FnOnce() -> bool) {
    static TOLD: AtomicU32 = AtomicU32::new(0);
    let Some(watch_held) = exports().and_then(|exports| exports.watch_held) else { return };
    let quiet = quiet();
    if TOLD.swap(1 + u32::from(quiet), Ordering::AcqRel) != 1 + u32::from(quiet) {
        // SAFETY: the export takes a flag.
        unsafe { watch_held(quiet.into()) };
    }
}

/// Tells every watch over `address..address + bytes` that the range was
/// written. For writes of ours that go around the title's own stores. Call it
/// after the write.
pub(super) fn note(address: u64, bytes: u64) {
    if let Some(exports) = exports() {
        // SAFETY: the export takes any range.
        unsafe { (exports.note)(address, bytes) };
    }
}

/// Cell bit: a write may have reached this watched range since the last rearm.
const CELL_WRITTEN: u32 = 1;
/// Cell bit: a page of the range cannot be tracked, with no write or state
/// change since the last `rearm`.
const CELL_UNTRACKED: u32 = 2;

/// XMem's watch on one texture's guest range.
pub(super) struct Watch {
    id: u64,
    cell: *const AtomicU32,
    last_reason: AtomicU32,
    unwatch: Unwatch,
    rearm: Rearm,
}

// SAFETY: the cell is an atomic that XMem keeps alive until `unwatch`.
unsafe impl Send for Watch {}
// SAFETY: as for `Send` above: the cell is an atomic XMem keeps alive until `unwatch`.
unsafe impl Sync for Watch {}

/// What a watch's cell says, as of the last scan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum State {
    /// No write can have reached the range since the last rearm.
    Clean,
    /// No CPU write reached it, but a page is under a host import, which the
    /// GPU can write.
    Held,
    /// A write may have reached it, or XMem cannot track it.
    Check,
}

/// Why XMem does not track a range, as `TuxBoxRearmPhysicalWatch` returns it.
pub(super) const UNMAPPED: u32 = 1;
pub(super) const SECTION: u32 = 2;
pub(super) const HELD: u32 = 3;
pub(super) const UNBACKED: u32 = 5;
/// Tracked for CPU writes, with a page under a host import.
pub(super) const HELD_WATCHED: u32 = 6;
const CELL_UNMONITORED: u32 = 8;

impl Watch {
    pub(super) fn new(address: u64, bytes: u64) -> Option<Self> {
        let exports = exports()?;
        let mut cell = core::ptr::null();
        // SAFETY: `cell` is a writable output.
        let id = unsafe { (exports.watch)(address, bytes, &mut cell) };
        (id != 0 && !cell.is_null()).then_some(Self {
            id,
            cell,
            last_reason: AtomicU32::new(0),
            unwatch: exports.unwatch,
            rearm: exports.rearm,
        })
    }

    pub(super) fn state(&self) -> State {
        // SAFETY: the cell lives until this watch is dropped.
        match unsafe { &*self.cell }.load(Ordering::Acquire) {
            0 => State::Clean,
            4 => State::Held,
            _ => State::Check,
        }
    }

    /// Whether every page in this watch is monitored by XMem (clean, held, or
    /// `SharedSection` / `empty_aperture_page`) with no `WRITTEN` or
    /// `UNMONITORED` flag, so cached `BackingRun`s stay valid while `WRITTEN`
    /// remains unset.
    pub(super) fn mapping_cacheable(&self) -> bool {
        // SAFETY: the cell lives until this watch is dropped.
        matches!(unsafe { &*self.cell }.load(Ordering::Acquire), 0 | 2 | 4)
    }

    /// Whether a write is all the cell says: XMem tracks every page of the
    /// range, and nothing but a write (or a host import over it) is marked.
    pub(super) fn written_only(&self) -> bool {
        // SAFETY: the cell lives until this watch is dropped.
        let raw = unsafe { &*self.cell }.load(Ordering::Acquire);
        raw & !4 == CELL_WRITTEN
    }

    /// Arm the watch for a queue gather before the GPU reads its pages.
    pub(super) fn arm_for_gather(&self) {
        // Clean and held watches are already monitoring CPU writes and remaps.
        // A concurrent mark stays set for the next gather.
        if self.state() == State::Check {
            self.rearm();
        }
    }

    /// Clears the written mark. Returns `(reason, was_written)`: zero reason
    /// when the range is tracked (or why not), and whether `WRITTEN` was set
    /// before clearing. The caller reads the bytes after this, never before.
    ///
    /// When the range is already `UNTRACKED` without `WRITTEN` for an
    /// XMem-managed reason (`HELD`, `SECTION`, or `UNBACKED`), any state change
    /// that could make it watchable sets `WRITTEN`, so a redundant XMem `rearm`
    /// call can be skipped.
    pub(super) fn rearm(&self) -> (u32, bool) {
        // SAFETY: the cell lives until this watch is dropped.
        let raw = unsafe { &*self.cell }.load(Ordering::Acquire);
        let written = (raw & CELL_WRITTEN) != 0;
        let cached = self.last_reason.load(Ordering::Acquire);
        if (raw & !CELL_UNMONITORED) == CELL_UNTRACKED && matches!(cached, HELD | SECTION | UNBACKED) {
            return (cached, false);
        }
        // SAFETY: the watch is live.
        let reason = unsafe { (self.rearm)(self.id) };
        self.last_reason.store(reason, Ordering::Release);
        (reason, written)
    }
}

/// A watch over guest bytes that are not a texture's, such as a descriptor
/// heap's records.
pub(crate) struct BytesWatch(Watch);

impl BytesWatch {
    pub(crate) fn new(address: u64, bytes: u64) -> Option<Self> {
        Watch::new(address, bytes).map(Self)
    }

    /// Whether a write may have reached the bytes since the last `take`, as of
    /// the last scan. A watch that says so is armed again here, so read the
    /// bytes after this, never before: a write during the read is seen next
    /// time. A range XMem cannot track is always written.
    pub(crate) fn take(&self) -> bool {
        if self.0.state() == State::Clean {
            return false;
        }
        self.0.rearm();
        true
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        // SAFETY: the watch is released once, and its cell is not read again.
        unsafe { (self.unwatch)(self.id) };
    }
}
