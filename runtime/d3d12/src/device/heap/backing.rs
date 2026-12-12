//! The host memory behind a range of XMem physical pages.
//!
//! amdgpu imports only private anonymous memory as a host pointer (#191).
//! XMem can give each physical page one private backing and leave its other
//! addresses as GPU-only aliases. A GPU import of an alias must then use the
//! backing, so that every alias and the CPU see the same memory.
//!
//! The backing must also stay mapped for as long as an import of it exists.
//! RADV passes every live buffer with each submission, so one import whose
//! host pages are gone makes the kernel refuse every later submission with
//! `EFAULT`, and the device is lost. The importer therefore holds the backing
//! until its native heap is released.
//!
//! XMem provides both through two exports:
//!
//! ```text
//! BOOL TuxBoxAcquirePhysicalBacking(UINT64 address, UINT64 bytes, UINT64* backing, UINT64* hold);
//! void TuxBoxReleasePhysicalBacking(UINT64 hold);
//! ```
//!
//! For a 64 KiB-aligned range, `TuxBoxAcquirePhysicalBacking` writes the start
//! of the contiguous host range that holds the same bytes, which may equal
//! `address`, and a hold. When a range spans pages whose backings are not
//! contiguous, `TuxBoxAcquirePhysicalBackingRuns` (when exported) returns one
//! hold covering an ordered list of 64 KiB-aligned piece runs that can be bound
//! together via a reserved buffer and `UpdateTileMappings`. While a hold lives,
//! XMem keeps those host ranges mapped to private memory, even if the title
//! unmaps, remaps or frees the pages. What it contains after a remap does not
//! matter: the queue retires imports of remapped pages. Acquire fails with
//! `ERROR_NOT_FOUND` when the range holds no XMem physical page; the importer
//! then uses the address itself, as it does without the exports. Any other
//! failure fails the import.
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use windows::Win32::Foundation::{
    E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_ADDRESS, ERROR_MORE_DATA,
    ERROR_NOT_FOUND, ERROR_NOT_SUPPORTED, GetLastError,
};
use windows::Win32::System::Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::{HRESULT, Result, s, w};

const INLINE_RUNS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct BackingRun {
    pub(in super::super) address: u64,
    pub(in super::super) bytes: u64,
}

type Acquire = unsafe extern "system" fn(u64, u64, *mut u64, *mut u64) -> i32;
type AcquireRuns = unsafe extern "system" fn(u64, u64, *mut BackingRun, *mut u32, *mut u64) -> i32;
type Release = unsafe extern "system" fn(u64);
type IsBacked = unsafe extern "system" fn(u64, u64) -> i32;
type QueryGpuReservation = unsafe extern "system" fn(u64, u64) -> u64;
type Classify = unsafe extern "system" fn(u64, u64, *mut [u64; CLASSIFY_KINDS]) -> i32;

/// Kinds `TuxBoxClassifyPhysicalRange` reports, in its order: private CPU
/// view, private arena, shared section, unbacked, not mapped, held.
pub(in super::super) const CLASSIFY_KINDS: usize = 6;
type SetInvalidationCallback = unsafe extern "system" fn(Option<unsafe extern "system" fn(u64, u64)>);
type MappingStateFn = unsafe extern "system" fn() -> *const AtomicU64;
type PrepareWrite = unsafe extern "system" fn(u64, u64);

/// Low 16 bits of `TuxBoxPhysicalMappingState` count active mapping mutations.
pub(in super::super) const MAPPING_ACTIVE_MASK: u64 = 0xffff;

#[derive(Clone, Copy)]
pub(in super::super) struct Exports {
    acquire: Acquire,
    acquire_tile: Option<Acquire>,
    acquire_runs: Option<AcquireRuns>,
    release: Release,
    is_backed: Option<IsBacked>,
    reservation: Option<QueryGpuReservation>,
    classify: Option<Classify>,
    /// `TuxBoxAcquirePhysicalAccess`: runs under a hold that XMem does not
    /// take for a host import, for the provider's own short reads and writes.
    access: Option<AcquireRuns>,
    mapping_state: Option<MappingStateFn>,
    /// `TuxBoxPrepareKernelWrite` and `TuxBoxFinishKernelWrite`: keep a
    /// section page XMem watches by protection writable while a write that
    /// does not fault into XMem lands.
    kernel_write: Option<(PrepareWrite, PrepareWrite)>,
    /// `TuxBoxIsGraphicsHeap`: whether a range lies in a committed graphics
    /// heap XMem made of its own pages.
    graphics_heap: Option<IsBacked>,
}

impl Exports {
    #[cfg(test)]
    pub(in super::super) fn new(acquire: Acquire, release: Release) -> Self {
        Self {
            acquire,
            acquire_tile: None,
            acquire_runs: None,
            release,
            is_backed: None,
            reservation: None,
            classify: None,
            access: None,
            mapping_state: None,
            kernel_write: None,
            graphics_heap: None,
        }
    }

    /// With `TuxBoxAcquirePhysicalAccess` too.
    #[cfg(test)]
    pub(in super::super) fn with_access(
        acquire: Acquire,
        acquire_runs: AcquireRuns,
        access: AcquireRuns,
        release: Release,
    ) -> Self {
        Self { access: Some(access), ..Self::with_runs(acquire, acquire_runs, release) }
    }

    /// With `TuxBoxAcquirePhysicalAccess` and `TuxBoxPhysicalMappingState`.
    #[cfg(test)]
    pub(in super::super) fn with_access_and_state(
        acquire: Acquire,
        acquire_runs: AcquireRuns,
        access: AcquireRuns,
        release: Release,
        mapping_state: MappingStateFn,
    ) -> Self {
        Self {
            access: Some(access),
            mapping_state: Some(mapping_state),
            ..Self::with_runs(acquire, acquire_runs, release)
        }
    }

    /// With `TuxBoxIsGraphicsHeap` too.
    #[cfg(test)]
    pub(in super::super) fn with_graphics_heap(self, graphics_heap: IsBacked) -> Self {
        Self { graphics_heap: Some(graphics_heap), ..self }
    }

    /// With `TuxBoxPrepareKernelWrite` and `TuxBoxFinishKernelWrite` too.
    #[cfg(test)]
    pub(in super::super) fn with_kernel_write(self, prepare: PrepareWrite, finish: PrepareWrite) -> Self {
        Self { kernel_write: Some((prepare, finish)), ..self }
    }

    #[cfg(test)]
    pub(in super::super) fn with_runs(acquire: Acquire, acquire_runs: AcquireRuns, release: Release) -> Self {
        Self {
            acquire,
            acquire_tile: None,
            acquire_runs: Some(acquire_runs),
            release,
            is_backed: None,
            reservation: None,
            classify: None,
            access: None,
            mapping_state: None,
            kernel_write: None,
            graphics_heap: None,
        }
    }
}

fn lookup() -> Option<Exports> {
    // SAFETY: names match the XMem physical-backing exports documented above.
    unsafe {
        let module = GetModuleHandleW(w!("xmem.dll")).ok()?;
        let acquire = GetProcAddress(module, s!("TuxBoxAcquirePhysicalBacking"))?;
        let acquire_runs = GetProcAddress(module, s!("TuxBoxAcquirePhysicalBackingRuns"))
            .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, AcquireRuns>(symbol));
        let release = GetProcAddress(module, s!("TuxBoxReleasePhysicalBacking"))?;
        let is_backed = GetProcAddress(module, s!("TuxBoxIsPhysicalBacked"))
            .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, IsBacked>(symbol));
        let classify = GetProcAddress(module, s!("TuxBoxClassifyPhysicalRange"))
            .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, Classify>(symbol));
        if let Some(register) = GetProcAddress(module, s!("TuxBoxSetBackingInvalidationCallback")) {
            let set_cb: SetInvalidationCallback =
                core::mem::transmute::<unsafe extern "system" fn() -> isize, SetInvalidationCallback>(register);
            set_cb(Some(crate::commands::page_mapping::retire_from_xmem));
        }
        if let Some(register) = GetProcAddress(module, s!("TuxBoxSetGpuMappingResetCallback")) {
            let set_cb: SetInvalidationCallback =
                core::mem::transmute::<unsafe extern "system" fn() -> isize, SetInvalidationCallback>(register);
            set_cb(Some(crate::commands::page_mapping::reset_from_xmem));
        }
        Some(Exports {
            acquire: core::mem::transmute::<unsafe extern "system" fn() -> isize, Acquire>(acquire),
            acquire_tile: GetProcAddress(module, s!("TuxBoxAcquireGpuTileBacking"))
                .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, Acquire>(symbol)),
            acquire_runs,
            release: core::mem::transmute::<unsafe extern "system" fn() -> isize, Release>(release),
            is_backed,
            reservation: GetProcAddress(module, s!("TuxBoxQueryGpuReservation")).map(|symbol| {
                core::mem::transmute::<unsafe extern "system" fn() -> isize, QueryGpuReservation>(symbol)
            }),
            classify,
            access: GetProcAddress(module, s!("TuxBoxAcquirePhysicalAccess"))
                .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, AcquireRuns>(symbol)),
            mapping_state: GetProcAddress(module, s!("TuxBoxPhysicalMappingState"))
                .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, MappingStateFn>(symbol)),
            kernel_write: GetProcAddress(module, s!("TuxBoxPrepareKernelWrite"))
                .zip(GetProcAddress(module, s!("TuxBoxFinishKernelWrite")))
                .map(|(prepare, finish)| {
                    (
                        core::mem::transmute::<unsafe extern "system" fn() -> isize, PrepareWrite>(prepare),
                        core::mem::transmute::<unsafe extern "system" fn() -> isize, PrepareWrite>(finish),
                    )
                }),
            graphics_heap: GetProcAddress(module, s!("TuxBoxIsGraphicsHeap"))
                .map(|symbol| core::mem::transmute::<unsafe extern "system" fn() -> isize, IsBacked>(symbol)),
        })
    }
}

/// Asks XMem to back physical pages mapped from now on with private memory
/// (`TuxBoxPreferPrivateBacking`). True when it now does; false when XMem
/// lacks the export or `TUXBOX_XMEM_PRIVATE_VIEWS=0` keeps sections.
pub(in super::super) fn prefer_private_backing() -> bool {
    type Prefer = unsafe extern "system" fn() -> i32;
    // SAFETY: a NUL-terminated literal names XMem, which the title links, and
    // the export takes no arguments and returns a flag.
    unsafe {
        let Ok(module) = GetModuleHandleW(w!("xmem.dll")) else { return false };
        let Some(symbol) = GetProcAddress(module, s!("TuxBoxPreferPrivateBacking")) else { return false };
        core::mem::transmute::<unsafe extern "system" fn() -> isize, Prefer>(symbol)() != 0
    }
}

/// Tests that share the fake XMem's state, which is process-wide, hold this.
#[cfg(test)]
pub(in super::super) static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
thread_local! {
    /// A fake XMem for the calling test's thread only: tests on other threads
    /// run GPU work whose imports must not meet it.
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

/// Keeps an XMem backing mapped. Drop it only after the native heap.
pub(in super::super) struct Hold {
    release: Release,
    cookie: u64,
}

impl Drop for Hold {
    fn drop(&mut self) {
        // SAFETY: the cookie came from the matching acquire and is released once.
        unsafe { (self.release)(self.cookie) };
    }
}

/// Where to import a guest range from.
pub(super) struct Backing {
    pub(super) address: u64,
    pub(super) hold: Option<Hold>,
}

/// Contiguous or piece-wise private host backing behind a guest range.
pub(super) enum AcquiredBacking {
    Contiguous(Backing),
    Scattered { runs: Vec<BackingRun>, hold: Hold },
}

fn log_redirect(base: u64, address: u64) {
    if address != base {
        static REDIRECTED: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&REDIRECTED, || "game memory is imported through its XMem backing".into());
    }
}

/// `holes` allows runs at address zero, which `TuxBoxAcquirePhysicalAccess`
/// returns for the stretches of a range where nothing is mapped.
fn acquire_runs_list(
    acquire_runs: AcquireRuns,
    release: Release,
    base: u64,
    size: u64,
    holes: bool,
) -> Result<Option<AcquiredBacking>> {
    let mut inline = [BackingRun { address: 0, bytes: 0 }; INLINE_RUNS];
    let mut overflow = Vec::new();
    let mut count = u32::try_from(inline.len()).expect("a short inline list");
    let mut cookie = 0u64;
    // SAFETY: `inline` has `count` writable `BackingRun` slots.
    let slice = if unsafe { (acquire_runs)(base, size, inline.as_mut_ptr(), &mut count, &mut cookie) } != 0 {
        &inline[..]
    } else {
        // SAFETY: it only reads the calling thread's error code.
        let error = unsafe { GetLastError() };
        if error == ERROR_NOT_FOUND {
            return Ok(None);
        }
        if !matches!(error, ERROR_MORE_DATA | ERROR_INSUFFICIENT_BUFFER)
            || count <= u32::try_from(inline.len()).expect("a short inline list")
        {
            return Err(HRESULT::from_win32(error.0).into());
        }
        if u64::from(count) > size / 65536 {
            return Err(E_INVALIDARG.into());
        }
        overflow.try_reserve_exact(count as usize).map_err(|_| E_OUTOFMEMORY)?;
        overflow.resize(count as usize, BackingRun { address: 0, bytes: 0 });
        // SAFETY: `overflow` has `count` writable `BackingRun` slots.
        if unsafe { (acquire_runs)(base, size, overflow.as_mut_ptr(), &mut count, &mut cookie) } == 0 {
            // SAFETY: it only reads the calling thread's error code.
            let retry_error = unsafe { GetLastError() };
            return if retry_error == ERROR_NOT_FOUND {
                Ok(None)
            } else {
                Err(HRESULT::from_win32(retry_error.0).into())
            };
        }
        &overflow[..]
    };
    let hold = Hold { release, cookie };
    let used = count as usize;
    if used == 0 || used > slice.len() {
        return Err(E_INVALIDARG.into());
    }
    let slice = &slice[..used];
    let mut total = 0u64;
    for run in slice {
        if (run.address == 0 && !holes)
            || !run.address.is_multiple_of(65536)
            || run.bytes == 0
            || !run.bytes.is_multiple_of(65536)
            || run.address.checked_add(run.bytes).is_none()
        {
            return Err(E_INVALIDARG.into());
        }
        total = total.checked_add(run.bytes).ok_or(E_INVALIDARG)?;
    }
    if total != size {
        return Err(E_INVALIDARG.into());
    }
    if slice.len() == 1 {
        let address = slice[0].address;
        log_redirect(base, address);
        return Ok(Some(AcquiredBacking::Contiguous(Backing { address, hold: Some(hold) })));
    }
    let mut runs = Vec::new();
    runs.try_reserve_exact(slice.len()).map_err(|_| E_OUTOFMEMORY)?;
    runs.extend_from_slice(slice);
    static SCATTERED: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&SCATTERED, || "game memory is imported through non-contiguous XMem backings".into());
    Ok(Some(AcquiredBacking::Scattered { runs, hold }))
}

/// Resolve `base..base + size` to contiguous or piece-wise host memory for the GPU.
pub(super) fn acquire_backing(base: u64, size: u64) -> Result<AcquiredBacking> {
    acquire_for(base, size, false)
}

/// Acquire the physical page itself so a subsequent XMem remap of the
/// source VA cannot change what this GPU tile maps.
pub(super) fn acquire_tile(base: u64) -> Result<AcquiredBacking> {
    acquire_for(base, super::gpu_tiles::TILE_BYTES, true)
}

/// Compare GPU backing identities using the same held view as a mapped tile.
/// A section-backed PFN can have a different host address in each CPU mapping.
pub(in crate::device) fn gpu_page_identity(page: u64) -> Result<Option<(u64, Option<Hold>)>> {
    match acquire_tile(page) {
        Ok(AcquiredBacking::Contiguous(backing)) => {
            if backing.hold.is_none() && super::unbacked_reservation_page(page) {
                Ok(None)
            } else {
                Ok(Some((backing.address, backing.hold)))
            }
        }
        Ok(AcquiredBacking::Scattered { .. }) => Err(E_INVALIDARG.into()),
        Err(error) if error.code() == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0) => Ok(None),
        Err(error) => Err(error),
    }
}

fn acquire_for(base: u64, size: u64, tile: bool) -> Result<AcquiredBacking> {
    let identity = || AcquiredBacking::Contiguous(Backing { address: base, hold: None });
    let Some(exports) = exports() else { return Ok(identity()) };
    let acquire =
        if tile { exports.acquire_tile.ok_or(windows::Win32::Foundation::E_NOTIMPL)? } else { exports.acquire };
    let (mut address, mut cookie) = (0u64, 0u64);
    // SAFETY: both outputs are writable locals.
    if unsafe { acquire(base, size, &mut address, &mut cookie) } != 0 {
        let hold = Hold { release: exports.release, cookie };
        if address == 0 || !address.is_multiple_of(65536) {
            return Err(E_INVALIDARG.into());
        }
        log_redirect(base, address);
        return Ok(AcquiredBacking::Contiguous(Backing { address, hold: Some(hold) }));
    }
    // SAFETY: it only reads the calling thread's error code.
    let error = unsafe { GetLastError() };
    if error == ERROR_NOT_FOUND {
        return Ok(identity());
    }
    if !tile
        && error == ERROR_NOT_SUPPORTED
        && let Some(acquire_runs) = exports.acquire_runs
    {
        return acquire_runs_list(acquire_runs, exports.release, base, size, false)
            .map(|found| found.unwrap_or_else(identity));
    }
    Err(HRESULT::from_win32(error.0).into())
}

/// Resolve `base..base + size` to a single contiguous host backing range.
#[cfg(test)]
pub(super) fn acquire(base: u64, size: u64) -> Result<Backing> {
    match acquire_backing(base, size)? {
        AcquiredBacking::Contiguous(backing) => Ok(backing),
        AcquiredBacking::Scattered { .. } => Err(windows::Win32::Foundation::E_NOTIMPL.into()),
    }
}

fn acquired_runs(base: u64, size: u64) -> Result<Option<(Vec<BackingRun>, Hold)>> {
    match acquire_backing(base, size)? {
        AcquiredBacking::Contiguous(Backing { hold: None, .. }) => Ok(None),
        AcquiredBacking::Contiguous(Backing { address, hold: Some(hold) }) => {
            Ok(Some((vec![BackingRun { address, bytes: size }], hold)))
        }
        AcquiredBacking::Scattered { runs, hold } => Ok(Some((runs, hold))),
    }
}

/// Process-wide XMem physical mapping seqlock state, if exported.
pub(in super::super) fn mapping_state() -> Option<&'static AtomicU64> {
    let get = exports()?.mapping_state?;
    // SAFETY: XMem exports a static atomic whose lifetime covers D3D12.
    let ptr = unsafe { get() };
    // SAFETY: the pointer is non-null here and is XMem's static atomic, alive as long as D3D12 is.
    (!ptr.is_null()).then(|| unsafe { &*ptr })
}

/// Resolved host backing runs covering `start..end`.
#[derive(Clone)]
pub(in super::super) struct RunMap {
    start: u64,
    end: u64,
    runs: Vec<BackingRun>,
}

impl RunMap {
    /// Identity host mapping covering `address..address + bytes` (for non-XMem ranges).
    pub(in super::super) fn identity(address: u64, bytes: usize) -> Result<Self> {
        let end = address.checked_add(bytes as u64).ok_or(E_INVALIDARG)?;
        Ok(Self { start: address, end, runs: vec![BackingRun { address, bytes: bytes as u64 }] })
    }

    /// Whether every page of `address..address + bytes`, which must lie in the
    /// resolved range, is mapped.
    pub(in super::super) fn mapped(&self, address: u64, bytes: usize) -> bool {
        let end = address.saturating_add(bytes as u64);
        let mut cursor = self.start;
        self.runs.iter().all(|run| {
            let (from, to) = (cursor, cursor.saturating_add(run.bytes));
            cursor = to;
            run.address != 0 || to <= address || end <= from
        })
    }

    /// Visits the host pieces of `address..address + bytes`, which must lie in
    /// the resolved range, in guest order: `f(host, offset, len)`, with
    /// `offset` relative to `address`. Stops at the first error.
    pub(in super::super) fn visit<E>(
        &self,
        address: u64,
        bytes: usize,
        mut f: impl FnMut(u64, usize, usize) -> core::result::Result<(), E>,
    ) -> Option<core::result::Result<(), E>> {
        let end = address.checked_add(bytes as u64)?;
        if address < self.start || end > self.end {
            return None;
        }
        let mut guest_cursor = self.start;
        for run in &self.runs {
            let guest_next = guest_cursor.checked_add(run.bytes)?;
            let copy_lo = guest_cursor.max(address);
            let copy_hi = guest_next.min(end);
            if copy_lo < copy_hi {
                if run.address == 0 {
                    // Nothing is mapped here; see `mapped`.
                    return None;
                }
                let len = usize::try_from(copy_hi - copy_lo).expect("64-bit usize");
                let offset = usize::try_from(copy_lo - address).expect("64-bit usize");
                if let Err(error) = f(run.address + (copy_lo - guest_cursor), offset, len) {
                    return Some(Err(error));
                }
            }
            if guest_next >= end {
                break;
            }
            guest_cursor = guest_next;
        }
        Some(Ok(()))
    }
}

/// A guest range resolved once to the XMem host runs that hold its bytes. The
/// runs stay mapped to the same memory while this lives.
pub(in super::super) struct GuestRuns {
    map: RunMap,
    _hold: Hold,
}

impl GuestRuns {
    pub(in super::super) fn map(&self) -> &RunMap {
        &self.map
    }

    /// Whether every page of `address..address + bytes`, which must lie in the
    /// resolved range, is mapped.
    pub(in super::super) fn mapped(&self, address: u64, bytes: usize) -> bool {
        self.map.mapped(address, bytes)
    }

    /// Visits the host pieces of `address..address + bytes`, which must lie in
    /// the resolved range, in guest order: `f(host, offset, len)`, with
    /// `offset` relative to `address`. Stops at the first error.
    pub(in super::super) fn visit<E>(
        &self,
        address: u64,
        bytes: usize,
        f: impl FnMut(u64, usize, usize) -> core::result::Result<(), E>,
    ) -> Option<core::result::Result<(), E>> {
        self.map.visit(address, bytes, f)
    }
}

/// Resolve the 64 KiB pages around `address..address + bytes` with one XMem
/// call. `Ok(None)` when they are not XMem's; an error when XMem refuses them,
/// for example because one of them is not mapped.
pub(in super::super) fn guest_runs(address: u64, bytes: usize) -> Result<Option<GuestRuns>> {
    match guest_runs_mapped(address, bytes)? {
        Some(runs) if runs.map.runs.iter().any(|run| run.address == 0) => {
            Err(HRESULT::from_win32(ERROR_INVALID_ADDRESS.0).into())
        }
        runs => Ok(runs),
    }
}

/// `guest_runs` that accepts unmapped pages, where XMem can say which they
/// are, as long as one page is mapped. Ask `GuestRuns::mapped` before visiting
/// a part of the range.
pub(in super::super) fn guest_runs_mapped(address: u64, bytes: usize) -> Result<Option<GuestRuns>> {
    let end = address.checked_add(bytes as u64).ok_or(E_INVALIDARG)?;
    let start = address & !0xffff;
    let end = end.checked_next_multiple_of(65536).ok_or(E_INVALIDARG)?;
    // The caller reads or writes these runs itself and lets go at once. Say
    // so where XMem can hear it: a hold for a host import ends write tracking
    // of the pages, since the GPU can write them.
    let runs = match exports().and_then(|exports| Some((exports.access?, exports.release))) {
        Some((access, release)) => match acquire_runs_list(access, release, start, end - start, true)? {
            Some(AcquiredBacking::Contiguous(Backing { address, hold: Some(hold) })) => {
                Some((vec![BackingRun { address, bytes: end - start }], hold))
            }
            Some(AcquiredBacking::Scattered { runs, hold }) => Some((runs, hold)),
            _ => None,
        },
        None => acquired_runs(start, end - start)?,
    };
    Ok(runs.map(|(runs, hold)| GuestRuns { map: RunMap { start, end, runs }, _hold: hold }))
}

fn visit_xmem_runs(address: u64, bytes: usize, f: impl FnMut(u64, usize, usize) -> Result<()>) -> Option<Result<()>> {
    if bytes == 0 {
        return Some(Ok(()));
    }
    match guest_runs(address, bytes) {
        Ok(Some(runs)) => Some(runs.visit(address, bytes, f).unwrap_or_else(|| Err(E_INVALIDARG.into()))),
        Ok(None) => None,
        Err(error) => Some(Err(error)),
    }
}

pub(in super::super) fn is_backed_range(start: u64, end: u64) -> bool {
    if end <= start {
        return false;
    }
    let page_start = start & !0xffff;
    let Some(page_end) = end.checked_next_multiple_of(65536) else {
        return false;
    };
    let Some(exports) = exports() else {
        return false;
    };
    if let Some(is_backed) = exports.is_backed {
        // SAFETY: xmem exports `TuxBoxIsPhysicalBacked` with this signature, and it takes only an address
        // range.
        return unsafe { is_backed(page_start, page_end - page_start) != 0 };
    }
    matches!(acquired_runs(page_start, page_end - page_start), Ok(Some(_)))
}

/// Whether `address` is in an XMem graphics reservation, on a page XMem has
/// not mapped: memory that is reserved and so never committed. XMem answers
/// from its own records. Asking Wine instead is slow there: a VirtualQuery
/// inside a reservation scans every page's flags up to the reservation's
/// end, ~114 µs a call in ProjectScarlett's reservations of 4 GiB and more
/// against under 1 µs near their end, and its threads ask for every view.
pub(crate) fn unmapped_gpu_page(address: u64) -> bool {
    const PAGE: u64 = 0x10000;
    let page = address & !(PAGE - 1);
    gpu_reservation(page, PAGE) != 0 && !is_backed_range(page, page + PAGE)
}

/// Whether the page at `address` is the GPU reservation's: one XMem has not
/// mapped (`unmapped_gpu_page`), or one of a committed graphics heap XMem
/// made of its own pages. The title's CPU uses such a heap too, but its
/// textures follow their pages through page buffers, and a view of its
/// buffers must do the same: a host import of the page could not be ordered
/// against those images within a batch (`remapped::conflicts_in_batch`).
pub(crate) fn gpu_page(address: u64) -> bool {
    let page = address & !0xffff;
    let in_heap = exports().and_then(|exports| exports.graphics_heap).is_some_and(|in_heap| {
        // SAFETY: XMem's export takes two integers and only reads its heap list.
        unsafe { in_heap(page, 0x10000) != 0 }
    });
    in_heap || unmapped_gpu_page(address)
}

/// Who reaches a buffer made over title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    /// Only GPU work.
    Gpu,
    /// The CPU too, through the buffer's own mapping (`Map`), as a memory
    /// wait reads its word. A reserved buffer has no such mapping.
    Mapped,
}

/// `gpu_page` for a buffer reached by `access`: a page the CPU maps is the
/// reservation's only where XMem has not mapped it, since a graphics heap's
/// page must then be imported.
pub(crate) fn gpu_page_for(address: u64, access: Access) -> bool {
    match access {
        Access::Gpu => gpu_page(address),
        Access::Mapped => unmapped_gpu_page(address),
    }
}

/// Identity of the live XMem reservation that owns this GPU-mappable range.
pub(crate) fn gpu_reservation(address: u64, bytes: u64) -> u64 {
    let Some(query) = exports().and_then(|exports| exports.reservation) else { return 0 };
    // SAFETY: the XMem query takes two integers and only inspects its reservation map.
    unsafe { query(address, bytes) }
}

/// Why guest bytes could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Unread {
    /// XMem refused the range, with this error: `ERROR_INVALID_ADDRESS` when
    /// a page of it is not mapped.
    Xmem(HRESULT),
    /// The read failed at this host address.
    At(u64),
}

pub(super) fn read_host(host: u64, dst: &mut [u8]) -> core::result::Result<(), Unread> {
    super::gpu_tiles::vram_tiles::before_kernel_read(host, dst.len());
    let mut got = 0usize;
    // SAFETY: ReadProcessMemory fails instead of faulting on an inaccessible address, and writes at most
    // `dst.len()` bytes into `dst`, with `got` a local.
    let read = unsafe {
        ReadProcessMemory(GetCurrentProcess(), host as *const _, dst.as_mut_ptr().cast(), dst.len(), Some(&mut got))
    };
    if read.is_err() || got != dst.len() {
        return Err(Unread::At(host));
    }
    Ok(())
}

pub(in super::super) fn try_read_xmem_bytes(address: u64, dst: &mut [u8]) -> Option<bool> {
    try_read_xmem(address, dst).map(|res| res.is_ok())
}

fn try_read_xmem(address: u64, dst: &mut [u8]) -> Option<core::result::Result<(), Unread>> {
    if dst.is_empty() {
        return Some(Ok(()));
    }
    let runs = match guest_runs(address, dst.len()) {
        Ok(Some(runs)) => runs,
        Ok(None) => return None,
        Err(error) => return Some(Err(Unread::Xmem(error.code()))),
    };
    Some(
        runs.visit(address, dst.len(), |host, offset, len| read_host(host, &mut dst[offset..offset + len]))
            .unwrap_or(Err(Unread::Xmem(E_INVALIDARG))),
    )
}

/// Reads guest bytes through their XMem backing, or at `address` when XMem
/// does not own it, and says why a read failed.
pub(in super::super) fn read_guest(address: u64, dst: &mut [u8]) -> core::result::Result<(), Unread> {
    if let Some(result) = try_read_xmem(address, dst) {
        return result;
    }
    if dst.is_empty() {
        return Ok(());
    }
    read_host(address, dst)
}

pub(in super::super) fn read_guest_bytes(address: u64, dst: &mut [u8]) -> bool {
    read_guest(address, dst).is_ok()
}

/// Bytes of the range by XMem backing, in the order of [`CLASSIFY_KINDS`].
/// `None` when the range is not XMem's or XMem cannot say.
pub(in super::super) fn classify_range(address: u64, bytes: u64) -> Option<[u64; CLASSIFY_KINDS]> {
    let classify = exports()?.classify?;
    let mut kinds = [0; CLASSIFY_KINDS];
    // SAFETY: `kinds` is a writable array of the size the export writes.
    (unsafe { classify(address, bytes, &mut kinds) } != 0).then_some(kinds)
}

#[cfg(test)]
thread_local! {
    /// How often the calling test's thread took the operating system's write.
    pub(in super::super) static NATIVE_WRITES: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

pub(in super::super) fn write_host_slice(host_addr: u64, slice: &[u8]) -> Result<()> {
    #[cfg(test)]
    NATIVE_WRITES.set(NATIVE_WRITES.get() + 1);
    // WriteProcessMemory does not fault, so XMem's handler never sees this
    // write: a section page it watches by protection stays read-only, and the
    // write fails with ERROR_NOACCESS. Open the page first, as a kernel write,
    // and keep it open until the write is done.
    let mut written = 0usize;
    let result = as_kernel_write(host_addr, slice.len(), || {
        // SAFETY: WriteProcessMemory fails instead of faulting, and `host_addr` is title memory backing a guest
        // page, where no Rust value lives; `slice` is readable and `written` a local.
        unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                host_addr as *const _,
                slice.as_ptr().cast(),
                slice.len(),
                Some(&mut written),
            )
        }
    });
    result?;
    if written != slice.len() {
        return Err(E_FAIL.into());
    }
    Ok(())
}

/// Runs `write`, which stores `bytes` at `host_addr` in the host memory
/// behind XMem pages, as a kernel write (`TuxBoxPrepareKernelWrite` and
/// `TuxBoxFinishKernelWrite`). Such a store reaches the page past the views
/// XMem protects, so no fault tells XMem of it: a page whose bytes live in a
/// video-memory copy takes them back first, and the copy takes the write
/// before GPU work reads it again.
pub(in super::super) fn as_kernel_write<R>(host_addr: u64, bytes: usize, write: impl FnOnce() -> R) -> R {
    let kernel_write = exports().and_then(|exports| exports.kernel_write).filter(|_| bytes != 0);
    if let Some((prepare, _)) = kernel_write {
        // SAFETY: XMem's export, with plain integer arguments.
        unsafe { prepare(host_addr, bytes as u64) };
    }
    let result = write();
    if let Some((_, finish)) = kernel_write {
        // SAFETY: XMem's export, with plain integer arguments.
        unsafe { finish(host_addr, bytes as u64) };
    }
    result
}

pub(in super::super) fn try_write_xmem_bytes(address: u64, src: &[u8]) -> Option<Result<()>> {
    match visit_xmem_runs(address, src.len(), |host_addr, buf_off, len| {
        write_host_slice(host_addr, &src[buf_off..buf_off + len])
    }) {
        Some(Err(err)) if err.code() == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0) => {
            let end = address.checked_add(src.len() as u64)?;
            let page_start = address & !0xffff;
            let page_end = end.checked_next_multiple_of(65536)?;
            for page in (page_start..page_end).step_by(65536) {
                let copy_lo = page.max(address);
                let copy_hi = (page + 65536).min(end);
                let slice = &src[usize::try_from(copy_lo - address).expect("64-bit usize")
                    ..usize::try_from(copy_hi - address).expect("64-bit usize")];
                match acquired_runs(page, 65536) {
                    Ok(Some((runs, _hold))) => {
                        if let Some(run) = runs.first()
                            && let Err(err) = write_host_slice(run.address + (copy_lo - page), slice)
                        {
                            return Some(Err(err));
                        }
                    }
                    Err(e) if e.code() == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0) => continue,
                    Ok(None) => continue,
                    Err(other) => return Some(Err(other)),
                }
            }
            Some(Ok(()))
        }
        other => other,
    }
}

#[cfg(test)]
#[path = "../../tests/device/heap_backing.rs"]
mod tests;
