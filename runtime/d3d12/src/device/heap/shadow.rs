//! A copy of game memory the GPU can read, for hosts whose imports of the game's
//! section views do not reach the real pages (see the host profile).
//!
//! CPU writes are copied in before each submission. GPU writes stay in the copy:
//! the CPU and other addresses of the same pages do not see them.
//!
//! From pull request #200 by DrArroway.
use super::{ImportedHeap, trace_import_failure};
use crate::commands::page_mapping::ImportPin;
use crate::device::placement::{Digest, Hasher, guarded_copy_available, guarded_copy_read};
use core::ffi::c_void;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, Weak};
use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device3, ID3D12Device13};
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS,
    PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery,
};
use windows::core::Result;

const MAX_SHADOW_BYTES: usize = 1 << 30;
const PAGE_STEP: usize = 4096;
const CHUNK_BYTES: usize = 64;
const BLOCK_BYTES: usize = 65536;
const STRIPE_BLOCKS: usize = 8;
const PARALLEL_THRESHOLD_BLOCKS: usize = 16;

struct ShadowState {
    baseline: Vec<u8>,
    block_digests: Vec<Digest>,
}

/// Private anonymous host copy of committed section-backed guest pages.
/// On drivers such as RADV that restrict `VK_EXT_external_memory_host` to
/// anonymous userptr pages, `OpenExistingHeapFromAddress*` imports this buffer
/// while CPU modifications in non-retired pages are mirrored before submit.
pub(super) struct ShadowPages {
    guest_base: u64,
    shadow_base: usize,
    size: usize,
    pin_live: Arc<AtomicBool>,
    retired: AtomicBool,
    state: UnsafeCell<ShadowState>,
    /// The copy and its baseline, both host memory (`charges`).
    _charge: crate::device::charges::Charge,
}

// SAFETY: `ShadowState` is initialized in `ShadowPages::new` and mutated only
// inside `sync_shadow_imports()` while holding `SYNC_WORK`. Workers operate
// strictly on disjoint `(target_idx, block_start..block_end)` stripes extracted
// while `live` keeps every `Arc<ShadowPages>` alive, preventing `Drop` races.
unsafe impl Send for ShadowPages {}
// SAFETY: as for `Send` above: the state is only changed under `SYNC_WORK`, on stripes no two workers share.
unsafe impl Sync for ShadowPages {}

#[derive(Clone, Copy)]
struct ShadowTarget {
    guest_base: u64,
    shadow_base: usize,
    size: usize,
    baseline_ptr: *mut u8,
    digests_ptr: *mut Digest,
}

// SAFETY: `ShadowTarget` pointers address `ShadowState` buffers owned by
// `live: Vec<Arc<ShadowPages>>` across the parallel dispatch inside `SYNC_WORK`,
// and workers only mutate disjoint `[block_start..block_end)` elements.
unsafe impl Send for ShadowTarget {}
// SAFETY: as for `Send` above: workers only change disjoint elements of buffers `live` keeps alive.
unsafe impl Sync for ShadowTarget {}

#[derive(Clone, Copy)]
struct Stripe {
    target_idx: usize,
    block_start: usize,
    block_end: usize,
}

struct AllocGuard(usize);
impl Drop for AllocGuard {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: `self.0` is the allocation `VirtualAlloc` made for this guard, released once here.
            let _ = unsafe { VirtualFree(self.0 as _, 0, MEM_RELEASE) };
        }
    }
}

impl Drop for ShadowPages {
    fn drop(&mut self) {
        if self.shadow_base != 0 {
            // SAFETY: `shadow_base` was allocated by `VirtualAlloc(MEM_RESERVE | MEM_COMMIT)`
            // and outlives `ImportedHeap::native` (declared earlier in `ImportedHeap`).
            let _ = unsafe { VirtualFree(self.shadow_base as _, 0, MEM_RELEASE) };
        }
    }
}

impl ShadowPages {
    fn new(guest_base: u64, size: usize, pin_live: Arc<AtomicBool>) -> Result<Arc<Self>> {
        if size == 0 || size > MAX_SHADOW_BYTES {
            return Err(E_INVALIDARG.into());
        }
        let mut baseline = Vec::new();
        baseline.try_reserve_exact(size).map_err(|_| E_OUTOFMEMORY)?;
        let block_count = size.div_ceil(BLOCK_BYTES);
        let mut block_digests = Vec::new();
        block_digests.try_reserve_exact(block_count).map_err(|_| E_OUTOFMEMORY)?;
        // SAFETY: `None` base asks the OS for an anonymous private region of `size` bytes.
        let shadow_ptr = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if shadow_ptr.is_null() {
            return Err(E_OUTOFMEMORY.into());
        }
        let mut guard = AllocGuard(shadow_ptr.addr());
        if !is_guest_readable(guest_base, size) {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: `is_guest_readable` confirmed `guest_base..guest_base + size` is committed and
        // readable, and `shadow_ptr` holds `size` writable bytes.
        let guest = unsafe { core::slice::from_raw_parts(guest_base as *const u8, size) };
        baseline.extend_from_slice(guest);
        // SAFETY: `shadow_ptr` holds `size` writable bytes, and `baseline` was just filled with `size` bytes.
        unsafe { core::ptr::copy_nonoverlapping(baseline.as_ptr(), shadow_ptr.cast(), size) };
        block_digests.extend(baseline.chunks(BLOCK_BYTES).map(Digest::of));
        let shadow_base = guard.0;
        guard.0 = 0;
        Ok(Arc::new(Self {
            guest_base,
            shadow_base,
            size,
            pin_live,
            retired: AtomicBool::new(false),
            state: UnsafeCell::new(ShadowState { baseline, block_digests }),
            _charge: crate::device::charges::host(crate::device::charges::Category::Shadow, 2 * size as u64),
        }))
    }

    fn ptr(&self) -> *const c_void {
        self.shadow_base as _
    }

    fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    /// Extract disjoint-stripe access pointers for the active sync batch.
    ///
    /// # Safety
    /// Caller must hold `SYNC_WORK` exclusively and keep `self` alive until all
    /// parallel stripe workers finish.
    unsafe fn target(&self) -> ShadowTarget {
        // SAFETY: exclusive coordinator access while `SYNC_WORK` is held and before workers run.
        let state = unsafe { &mut *self.state.get() };
        ShadowTarget {
            guest_base: self.guest_base,
            shadow_base: self.shadow_base,
            size: self.size,
            baseline_ptr: state.baseline.as_mut_ptr(),
            digests_ptr: state.block_digests.as_mut_ptr(),
        }
    }
}

fn guarded_digest_guest(source: *const u8, bytes: usize) -> Option<Digest> {
    let mut hasher = Hasher::new();
    // SAFETY: only called when `guarded_copy_available()` confirmed the VEH is installed.
    unsafe { hasher.update_guest(source, bytes) }.then(|| hasher.finish())
}

impl ShadowTarget {
    /// Synchronize one 64 KiB block `b` against its cached digest and baseline.
    ///
    /// # Safety
    /// Caller must hold `SYNC_WORK`, keep the owning `ShadowPages` alive, and
    /// ensure no other worker accesses block `b` of this shadow.
    unsafe fn sync_block(&self, b: usize, scratch: &mut Vec<u8>, guarded: bool) {
        let start = b * BLOCK_BYTES;
        let end = (start + BLOCK_BYTES).min(self.size);
        let len = end - start;
        let guest_ptr = (usize::try_from(self.guest_base).expect("64-bit usize") + start) as *const u8;
        // SAFETY: `b < block_count` and no other worker accesses `digests_ptr.add(b)`.
        let block_digest = unsafe { &mut *self.digests_ptr.add(b) };
        let copy_and_update = |guest: &[u8], block_digest: &mut Digest| {
            // SAFETY: `[start..end)` is within `0..self.size` and exclusive to block `b`.
            let baseline = unsafe { core::slice::from_raw_parts_mut(self.baseline_ptr.add(start), len) };
            // SAFETY: `start..start + len` lies in the shadow's `size` bytes and belongs to block `b` alone.
            let shadow = unsafe { core::slice::from_raw_parts_mut((self.shadow_base + start) as *mut u8, len) };
            diff_copy_chunks(guest, baseline, shadow);
            *block_digest = Digest::of(guest);
        };
        if guarded {
            let Some(digest) = guarded_digest_guest(guest_ptr, len) else {
                return;
            };
            if digest == *block_digest {
                return;
            }
            scratch.resize(len, 0);
            // SAFETY: `scratch` is uniquely owned with length `len`; `guarded` confirms VEH is active.
            if !unsafe { guarded_copy_read(scratch, guest_ptr) } {
                return;
            }
            copy_and_update(scratch, block_digest);
        } else {
            if !is_guest_readable(self.guest_base + start as u64, len) {
                return;
            }
            // SAFETY: `is_guest_readable` confirmed committed readable memory for `[start..end)`.
            let guest = unsafe { core::slice::from_raw_parts(guest_ptr, len) };
            if Digest::of(guest) == *block_digest {
                return;
            }
            copy_and_update(guest, block_digest);
        }
    }
}

/// True when `base..base+size` is fully committed `PAGE_READWRITE` and contains
/// at least one section-backed (`MEM_MAPPED`) sub-region.
pub(super) fn contains_mapped_pages(base: u64, size: u64) -> bool {
    let Some(end) = base.checked_add(size) else {
        return false;
    };
    if size == 0 {
        return false;
    }
    let mut cursor = base;
    let mut saw_mapped = false;
    while cursor < end {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `VirtualQuery` only inspects virtual memory attributes.
        if unsafe { VirtualQuery(Some(cursor as _), &mut region, size_of_val(&region)) } == 0 {
            return false;
        }
        super::gpu_tiles::vram_tiles::title_protection(cursor, &mut region);
        if region.State != MEM_COMMIT || region.Protect != PAGE_READWRITE {
            return false;
        }
        if region.Type == MEM_MAPPED {
            saw_mapped = true;
        }
        let Some(next) = (region.BaseAddress as u64).checked_add(region.RegionSize as u64) else {
            return false;
        };
        if next <= cursor {
            return false;
        }
        cursor = next;
    }
    saw_mapped
}

pub(in crate::device) fn is_guest_readable(address: u64, size: usize) -> bool {
    let Some(end) = address.checked_add(size as u64) else {
        return false;
    };
    if size == 0 {
        return true;
    }
    let mut cursor = address;
    while cursor < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `VirtualQuery` only inspects the process memory map.
        let queried = unsafe { VirtualQuery(Some(cursor as _), &mut info, size_of_val(&info)) };
        if queried != 0 {
            super::gpu_tiles::vram_tiles::title_protection(cursor, &mut info);
        }
        let protect = info.Protect.0;
        if queried == 0 || info.State != MEM_COMMIT || protect & PAGE_GUARD.0 != 0 || protect & 0xff == PAGE_NOACCESS.0
        {
            return false;
        }
        let Some(next) = (info.BaseAddress as u64).checked_add(info.RegionSize as u64) else {
            return false;
        };
        if next <= cursor {
            return false;
        }
        cursor = next;
    }
    true
}

/// Skip unchanged 4 KiB pages, then sync only 64-byte chunks where CPU memory
/// diverged from `baseline`, leaving any GPU-written chunks in `shadow` intact.
fn diff_copy_chunks(guest: &[u8], baseline: &mut [u8], shadow: &mut [u8]) -> usize {
    let mut copied = 0usize;
    for ((gp, bp), sp) in guest.chunks(PAGE_STEP).zip(baseline.chunks_mut(PAGE_STEP)).zip(shadow.chunks_mut(PAGE_STEP))
    {
        if gp == &*bp {
            continue;
        }
        for ((g, b), s) in gp.chunks(CHUNK_BYTES).zip(bp.chunks_mut(CHUNK_BYTES)).zip(sp.chunks_mut(CHUNK_BYTES)) {
            if g != &*b {
                s.copy_from_slice(g);
                b.copy_from_slice(g);
                copied += g.len();
            }
        }
    }
    copied
}

struct ActiveJob {
    targets_ptr: usize,
    targets_len: usize,
    stripes_ptr: usize,
    stripes_len: usize,
    steal_chunk: usize,
    guarded: bool,
    remaining: usize,
}

#[derive(Default)]
struct DispatchState {
    generation: u64,
    active: Option<ActiveJob>,
}

struct ShadowSyncPool {
    workers: AtomicUsize,
    next: AtomicUsize,
    state: Mutex<DispatchState>,
    wake: Condvar,
    done: Condvar,
}

static SYNC_POOL: OnceLock<&'static ShadowSyncPool> = OnceLock::new();

impl ShadowSyncPool {
    fn global() -> &'static Self {
        SYNC_POOL.get_or_init(|| {
            let target = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 12));
            let pool: &'static ShadowSyncPool = Box::leak(Box::new(Self {
                workers: AtomicUsize::new(1),
                next: AtomicUsize::new(0),
                state: Mutex::new(DispatchState::default()),
                wake: Condvar::new(),
                done: Condvar::new(),
            }));
            for _ in 1..target {
                if std::thread::Builder::new()
                    .name("TuxBox shadow sync".into())
                    .spawn(move || pool.worker_loop())
                    .is_ok()
                {
                    pool.workers.fetch_add(1, Ordering::Release);
                }
            }
            pool
        })
    }

    fn worker_loop(&self) {
        let mut seen_gen = 0u64;
        let mut scratch = Vec::new();
        loop {
            let (targets_ptr, targets_len, stripes_ptr, stripes_len, steal_chunk, guarded) = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                while state.generation == seen_gen {
                    state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                seen_gen = state.generation;
                let job = state.active.as_ref().expect("active job for generation");
                (job.targets_ptr, job.targets_len, job.stripes_ptr, job.stripes_len, job.steal_chunk, job.guarded)
            };
            // SAFETY: `dispatch` keeps `targets` and `stripes` alive until `remaining == 0`.
            let targets = unsafe { core::slice::from_raw_parts(targets_ptr as *const ShadowTarget, targets_len) };
            // SAFETY: `dispatch` keeps `stripes` alive until `remaining == 0`, and it holds `stripes_len`
            // entries.
            let stripes = unsafe { core::slice::from_raw_parts(stripes_ptr as *const Stripe, stripes_len) };
            self.run_worker(targets, stripes, steal_chunk, guarded, &mut scratch);
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let job = state.active.as_mut().expect("active job until remaining hits zero");
            job.remaining -= 1;
            if job.remaining == 0 {
                self.done.notify_all();
            }
        }
    }

    fn run_worker(
        &self,
        targets: &[ShadowTarget],
        stripes: &[Stripe],
        steal_chunk: usize,
        guarded: bool,
        scratch: &mut Vec<u8>,
    ) {
        loop {
            let start = self.next.fetch_add(steal_chunk, Ordering::Relaxed);
            if start >= stripes.len() {
                break;
            }
            let end = (start + steal_chunk).min(stripes.len());
            for stripe in &stripes[start..end] {
                let target = &targets[stripe.target_idx];
                for b in stripe.block_start..stripe.block_end {
                    // SAFETY: stripes cover disjoint `(target_idx, b)` pairs while `SYNC_WORK`
                    // and `live` hold exclusive active access to every shadow in `targets`.
                    unsafe { target.sync_block(b, scratch, guarded) };
                }
            }
        }
    }

    fn dispatch(&self, targets: &[ShadowTarget], stripes: &[Stripe], guarded: bool, caller_scratch: &mut Vec<u8>) {
        let workers = self.workers.load(Ordering::Acquire);
        let steal_chunk = (stripes.len() / (workers * 16)).clamp(1, 32);
        self.next.store(0, Ordering::Release);
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.generation += 1;
            state.active = Some(ActiveJob {
                targets_ptr: targets.as_ptr().addr(),
                targets_len: targets.len(),
                stripes_ptr: stripes.as_ptr().addr(),
                stripes_len: stripes.len(),
                steal_chunk,
                guarded,
                remaining: workers,
            });
        }
        self.wake.notify_all();
        self.run_worker(targets, stripes, steal_chunk, guarded, caller_scratch);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let active = state.active.as_mut().expect("active job present");
        active.remaining -= 1;
        while state.active.as_ref().expect("active job present").remaining > 0 {
            state = self.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.active = None;
    }
}

#[derive(Default)]
struct SyncScratch {
    live: Vec<Arc<ShadowPages>>,
    targets: Vec<ShadowTarget>,
    stripes: Vec<Stripe>,
    caller_scratch: Vec<u8>,
}

static SYNC_WORK: LazyLock<Mutex<SyncScratch>> = LazyLock::new(Default::default);
static SHADOWS: LazyLock<Mutex<Vec<Weak<ShadowPages>>>> = LazyLock::new(Default::default);
static SHADOW_COUNT: AtomicU32 = AtomicU32::new(0);

pub(crate) fn has_shadow_imports() -> bool {
    SHADOW_COUNT.load(Ordering::Acquire) != 0
}

fn register(shadow: &Arc<ShadowPages>) {
    let mut shadows = SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
    shadows.retain(|weak| weak.strong_count() != 0);
    shadows.push(Arc::downgrade(shadow));
    SHADOW_COUNT.store(u32::try_from(shadows.len()).unwrap_or(u32::MAX), Ordering::Release);
}

/// Synchronize CPU writes into all active anonymous shadow heaps before GPU
/// command-list submission. Zero-lock fast path when no shadows exist.
pub(crate) fn sync_shadow_imports() {
    if SHADOW_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut work = SYNC_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let work = &mut *work;
    work.live.clear();
    work.targets.clear();
    work.stripes.clear();
    {
        let mut shadows = SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
        shadows.retain(|weak| weak.strong_count() != 0);
        work.live.extend(shadows.iter().filter_map(Weak::upgrade));
        SHADOW_COUNT.store(u32::try_from(shadows.len()).unwrap_or(u32::MAX), Ordering::Release);
    }
    let mut any_retired = false;
    let mut total_blocks = 0usize;
    for shadow in work.live.iter() {
        if shadow.retired.load(Ordering::Acquire) {
            any_retired = true;
            continue;
        }
        if !shadow.pin_live.load(Ordering::Acquire) {
            shadow.retired.store(true, Ordering::Release);
            any_retired = true;
            continue;
        }
        let target_idx = work.targets.len();
        // SAFETY: `SYNC_WORK` is locked exclusively and `work.live` keeps `shadow` alive.
        work.targets.push(unsafe { shadow.target() });
        let blocks = shadow.size.div_ceil(BLOCK_BYTES);
        total_blocks += blocks;
        let mut block_start = 0usize;
        while block_start < blocks {
            let block_end = (block_start + STRIPE_BLOCKS).min(blocks);
            work.stripes.push(Stripe { target_idx, block_start, block_end });
            block_start = block_end;
        }
    }
    if !work.stripes.is_empty() {
        let guarded = guarded_copy_available();
        if total_blocks <= PARALLEL_THRESHOLD_BLOCKS || work.stripes.len() <= 1 {
            for stripe in &work.stripes {
                let target = &work.targets[stripe.target_idx];
                for b in stripe.block_start..stripe.block_end {
                    // SAFETY: `SYNC_WORK` gives exclusive single-thread access to every block here.
                    unsafe { target.sync_block(b, &mut work.caller_scratch, guarded) };
                }
            }
        } else {
            ShadowSyncPool::global().dispatch(&work.targets, &work.stripes, guarded, &mut work.caller_scratch);
        }
    }
    work.targets.clear();
    work.stripes.clear();
    work.live.clear();
    if work.live.capacity() > 4096 {
        work.live.shrink_to_fit();
    }
    if work.targets.capacity() > 4096 {
        work.targets.shrink_to_fit();
    }
    if work.stripes.capacity() > 8192 {
        work.stripes.shrink_to_fit();
    }
    if any_retired {
        let mut shadows = SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
        shadows.retain(|weak| weak.upgrade().is_some_and(|s| !s.is_retired()));
        SHADOW_COUNT.store(u32::try_from(shadows.len()).unwrap_or(u32::MAX), Ordering::Release);
    }
}

fn log_first_mirror() {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&LOGGED, || {
        "game memory is copied for the GPU: this host cannot import it directly".into()
    });
}

pub(super) fn open_shadow_sized(
    device: &ID3D12Device13,
    backing: super::backing::Backing,
    size: u64,
    pin: ImportPin,
    source: &'static str,
) -> Result<Arc<ImportedHeap>> {
    let len = usize::try_from(size).map_err(|_| E_INVALIDARG)?;
    let shadow = ShadowPages::new(backing.address, len, pin.live_flag())?;
    // SAFETY: the shadow is this object's own committed allocation of `shadow.size` bytes, alive while the
    // heap is.
    let native = unsafe { device.OpenExistingHeapFromAddress1(shadow.ptr(), shadow.size) }.inspect_err(|e| {
        trace_import_failure(source, "sized-shadow", size, e.code());
    })?;
    register(&shadow);
    log_first_mirror();
    Ok(Arc::new(ImportedHeap::shadowed(native, pin, shadow, backing)?))
}

pub(super) fn open_shadow_legacy(
    host: &ID3D12Device3,
    backing: super::backing::Backing,
    size: u64,
    pin: ImportPin,
    source: &'static str,
) -> Result<Arc<ImportedHeap>> {
    let len = usize::try_from(size).map_err(|_| E_INVALIDARG)?;
    let shadow = ShadowPages::new(backing.address, len, pin.live_flag())?;
    // SAFETY: the shadow is this object's own committed allocation of `shadow.size` bytes, alive while the
    // heap is.
    let native = unsafe { host.OpenExistingHeapFromAddress(shadow.ptr()) }.inspect_err(|e| {
        trace_import_failure(source, "legacy-shadow", size, e.code());
    })?;
    register(&shadow);
    log_first_mirror();
    Ok(Arc::new(ImportedHeap::shadowed(native, pin, shadow, backing)?))
}

pub(super) fn open_shadow_piece(
    device: &ID3D12Device13,
    address: u64,
    size: u64,
    pin_live: Arc<AtomicBool>,
    parent: &Arc<super::BackingGuard>,
    source: &'static str,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Heap> {
    let len = usize::try_from(size).map_err(|_| E_INVALIDARG)?;
    let shadow = ShadowPages::new(address, len, pin_live)?;
    // SAFETY: the shadow is this object's own committed allocation of `shadow.size` bytes, alive while the
    // heap is.
    let native = unsafe { device.OpenExistingHeapFromAddress1(shadow.ptr(), shadow.size) }.inspect_err(|e| {
        trace_import_failure(source, "scattered-shadow", size, e.code());
    })?;
    let guard = super::BackingGuard::with_parent(Arc::clone(&shadow), parent);
    super::attach_heap_guard(&native, &guard)?;
    register(&shadow);
    log_first_mirror();
    Ok(native)
}

#[cfg(test)]
#[path = "../../tests/device/heap_shadow.rs"]
mod tests;
