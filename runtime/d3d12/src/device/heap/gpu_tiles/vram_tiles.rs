//! Video-memory copies of the physical pages GPU tiles use.
//!
//! Every byte of title memory the GPU uses is host memory, so a title shader
//! reaches it over PCIe: stores 59x and atomics 23-85x slower than in video
//! memory (`docs/PERFORMANCE_PLAN.md`, step 3d). With `TUXBOX_VRAM_TILES=1`, a
//! 64 KiB page that a GPU tile uses for the first time gets a copy in a
//! `GPU_UPLOAD` heap, video memory the CPU can map, and every GPU tile of the
//! page binds the copy instead (`PageSlot`). GPU work then reads and writes
//! only the copy.
//!
//! The page and its copy stay one: XMem makes every CPU view of the page
//! inaccessible while the copy lives (`TuxBoxVramGuard`, which also fills
//! the copy). A CPU touch copies the copy's bytes into the page through the
//! mapping, then lets the access go on, so the CPU never reads stale bytes;
//! the page is then noted touched. Before the next batch, before a queue held
//! at a label wait goes on, and every few milliseconds, the D3D12 layer ends
//! the copies of touched pages (`take_demotions`): each of their tiles binds
//! the host page again, after a GPU copy of the copy back into it unless the
//! CPU wrote the page meanwhile. A page that a host import of the title's
//! memory reaches (`claim_guest`) goes the same way, and neither kind gets a
//! copy again.
//!
//! A page the CPU wrote keeps its copy instead: XMem brings the writes in
//! (`TuxBoxVramRefresh`) and guards the page again, up to `REFRESHES` times
//! in `REFRESH_WINDOW`; after that its copy ends. While something may write
//! the page through a view no guard covers, the page stays open, its writes
//! brought in before every batch, until it can be guarded or ended.
//!
//! GPU work may still write the copy of a page the CPU wrote. XMem merges
//! such a page by byte when its copy ends or is refreshed, so an ended copy
//! stays mapped until its `Demotion` finishes, after the GPU is done with it.
use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, Weak};
use windows::Win32::Foundation::{CloseHandle, HANDLE};

/// Tiles in one video-memory heap.
const SLAB_TILES: u32 = 512;
const SLAB_BYTES: u64 = SLAB_TILES as u64 * TILE_BYTES;

type Guard = unsafe extern "system" fn(u64, u64) -> i32;
type Pending = unsafe extern "system" fn() -> u64;
type Touched = unsafe extern "system" fn(*mut u64, u32) -> u32;
type Demote = unsafe extern "system" fn(u64, HANDLE) -> i32;
pub(crate) type Finish = unsafe extern "system" fn(u64);
type Counts = unsafe extern "system" fn(*mut [u64; 6]);
type KernelRead = unsafe extern "system" fn(u64, u64);
type Claim = unsafe extern "system" fn(u64, u64) -> u32;
type Protection = unsafe extern "system" fn(u64) -> u32;
type Current = unsafe extern "system" fn(u64) -> i32;
type Refresh = unsafe extern "system" fn(u64, i32) -> i32;
type Home = unsafe extern "system" fn(u64, u64) -> i32;
type Access = unsafe extern "system" fn(u64, u64, *mut u8, u64, i32) -> i32;
type HomeCounts = unsafe extern "system" fn(*mut [u64; 4]);
type Promote = unsafe extern "system" fn(u64, u64, HANDLE) -> i32;

#[derive(Clone, Copy)]
pub(crate) struct Exports {
    guard: Guard,
    pending: Pending,
    touched: Touched,
    demote: Demote,
    finish: Finish,
    counts: Counts,
    kernel_read: KernelRead,
    claim: Claim,
    protection: Protection,
    current: Current,
    refresh: Refresh,
    /// XMem's homes in video memory (step 3e), where it has them.
    pub(crate) home: Option<(Home, Access, HomeCounts)>,
    /// XMem's guard for a page whose tiles already bind it, where it has it.
    promote: Option<Promote>,
}

fn exports() -> Option<Exports> {
    #[cfg(test)]
    if let Some(exports) = TEST_EXPORTS.get() {
        return Some(exports);
    }
    static EXPORTS: std::sync::LazyLock<Option<Exports>> = std::sync::LazyLock::new(|| {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        use windows::core::{s, w};
        // SAFETY: the names match XMem's exports and their signatures.
        unsafe {
            let module = GetModuleHandleW(w!("xmem.dll")).ok()?;
            type Symbol = unsafe extern "system" fn() -> isize;
            Some(Exports {
                guard: core::mem::transmute::<Symbol, Guard>(GetProcAddress(module, s!("TuxBoxVramGuard"))?),
                pending: core::mem::transmute::<Symbol, Pending>(GetProcAddress(module, s!("TuxBoxVramPending"))?),
                touched: core::mem::transmute::<Symbol, Touched>(GetProcAddress(module, s!("TuxBoxVramTouched"))?),
                demote: core::mem::transmute::<Symbol, Demote>(GetProcAddress(module, s!("TuxBoxVramDemote"))?),
                finish: core::mem::transmute::<Symbol, Finish>(GetProcAddress(module, s!("TuxBoxVramFinish"))?),
                counts: core::mem::transmute::<Symbol, Counts>(GetProcAddress(module, s!("TuxBoxVramCounts"))?),
                kernel_read: core::mem::transmute::<Symbol, KernelRead>(GetProcAddress(
                    module,
                    s!("TuxBoxPrepareKernelRead"),
                )?),
                claim: core::mem::transmute::<Symbol, Claim>(GetProcAddress(module, s!("TuxBoxVramClaim"))?),
                protection: core::mem::transmute::<Symbol, Protection>(GetProcAddress(
                    module,
                    s!("TuxBoxVramProtection"),
                )?),
                current: core::mem::transmute::<Symbol, Current>(GetProcAddress(module, s!("TuxBoxVramCurrent"))?),
                refresh: core::mem::transmute::<Symbol, Refresh>(GetProcAddress(module, s!("TuxBoxVramRefresh"))?),
                home: (|| {
                    Some((
                        core::mem::transmute::<Symbol, Home>(GetProcAddress(module, s!("TuxBoxVramHome"))?),
                        core::mem::transmute::<Symbol, Access>(GetProcAddress(module, s!("TuxBoxVramCopyAccess"))?),
                        core::mem::transmute::<Symbol, HomeCounts>(GetProcAddress(module, s!("TuxBoxVramHomeCounts"))?),
                    ))
                })(),
                promote: GetProcAddress(module, s!("TuxBoxVramPromote"))
                    .map(|symbol| core::mem::transmute::<Symbol, Promote>(symbol)),
            })
        }
    });
    *EXPORTS
}

#[cfg(test)]
thread_local! {
    /// Stand-ins for XMem's exports, for the calling test's thread.
    pub(crate) static TEST_EXPORTS: core::cell::Cell<Option<Exports>> = const { core::cell::Cell::new(None) };
}

#[cfg(test)]
impl Exports {
    pub(crate) fn new(guard: Guard, pending: Pending, touched: Touched, demote: Demote, finish: Finish) -> Self {
        unsafe extern "system" fn counts(out: *mut [u64; 6]) {
            // SAFETY: the caller passes six writable u64s.
            unsafe { out.write([0; 6]) };
        }
        unsafe extern "system" fn kernel_read(_: u64, _: u64) {}
        unsafe extern "system" fn claim(_: u64, _: u64) -> u32 {
            0
        }
        unsafe extern "system" fn protection(_: u64) -> u32 {
            0
        }
        unsafe extern "system" fn current(_: u64) -> i32 {
            1
        }
        unsafe extern "system" fn refresh(_: u64, _: i32) -> i32 {
            0
        }
        Self {
            guard,
            pending,
            touched,
            demote,
            finish,
            counts,
            kernel_read,
            claim,
            protection,
            current,
            refresh,
            home: None,
            promote: None,
        }
    }

    /// These stand-ins with `promote` for XMem's `TuxBoxVramPromote`.
    pub(crate) fn with_promote(self, promote: Promote) -> Self {
        Self { promote: Some(promote), ..self }
    }

    /// These stand-ins with `claim` for XMem's `TuxBoxVramClaim`.
    pub(crate) fn with_claim(self, claim: Claim) -> Self {
        Self { claim, ..self }
    }
}

/// Whether pages get copies: `TUXBOX_VRAM_TILES=1` and XMem can guard them.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_VRAM_TILES").as_deref() == Ok("1"));
    (*ON || cfg!(test)) && exports().is_some()
}

/// Whether a copy becomes its page's home where XMem can make it one:
/// `TUXBOX_VRAM_HOME=1` (step 3e). The CPU then uses the copy at the title's
/// address, with no guard, and nothing here may use the copy's own mapping.
fn homes() -> Option<Home> {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("TUXBOX_VRAM_HOME").as_deref() == Ok("1"));
    exports()?.home.filter(|_| *ON || cfg!(test)).map(|(home, _, _)| home)
}

fn budget() -> u64 {
    #[cfg(test)]
    if let Some(bytes) = tests::BUDGET.get() {
        return bytes;
    }
    static MIB: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
        std::env::var("TUXBOX_VRAM_TILES_MIB").ok().and_then(|text| text.parse().ok()).unwrap_or(2048)
    });
    *MIB << 20
}

/// Copies made, refused by XMem, and ended for a CPU touch, for a host
/// import, and for room; copies refreshed; tiles left on the host because the
/// budget was spent; copies made again for pages left alone (`take_promotions`).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// How long the CPU leaves a page alone after its copy ended before it may
/// get one again. A page the title wrote during loading stays in host memory
/// otherwise, where GPU work reads and writes it many times slower (run 583:
/// the pool the costliest compute shaders write). Short enough that such a
/// page gets its copy while loading, before new pages fill the budget: at
/// 30 s, run 585 found no room left.
pub(crate) const QUIET: std::time::Duration = std::time::Duration::from_secs(5);

/// How many times one page may be guarded again within `REFRESH_WINDOW`
/// before its copy ends instead: a page the CPU writes that often costs more
/// in faults than its GPU reads from host memory. It may not stay open with
/// its copy, since the CPU would never see what GPU work writes there.
const REFRESHES: u32 = 4;
const REFRESH_WINDOW: std::time::Duration = std::time::Duration::from_secs(10);
static USED: AtomicU64 = AtomicU64::new(0);

/// One video-memory heap cut into tile slots, a buffer over all of it for
/// copies, and the CPU's mapping of that buffer.
pub(crate) struct Slab {
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
    mapped: usize,
    free: Mutex<Vec<u32>>,
}

// SAFETY: D3D12 objects are free-threaded; `mapped` is an address.
unsafe impl Send for Slab {}
// SAFETY: as above.
unsafe impl Sync for Slab {}

impl Slab {
    fn new(device: &ID3D12Device) -> windows::core::Result<Arc<Self>> {
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: SLAB_BYTES,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: the description and output are locals.
        unsafe { device.CreateHeap(&heap_desc, &mut heap)? };
        let heap = heap.ok_or(E_POINTER)?;
        crate::device::charges::heap(&heap, crate::device::charges::Category::TileCopies);
        let buffer = placed_buffer(device, &heap, 0, SLAB_BYTES, D3D12_RESOURCE_FLAG_NONE)?;
        let mut mapped = core::ptr::null_mut();
        // SAFETY: the buffer is live and lies in a CPU-visible heap; `mapped` is a local.
        unsafe { buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut mapped))? };
        Ok(Arc::new(Self { heap, buffer, mapped: mapped.addr(), free: Mutex::new((0..SLAB_TILES).rev().collect()) }))
    }
}

/// A buffer of `bytes` placed at `offset` in `heap`. A heap imported from
/// host memory takes only buffers with `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER`.
pub(crate) fn placed_buffer(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    offset: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: the heap is live and holds `offset..offset + bytes`; the description and output are locals.
    unsafe { device.CreatePlacedResource(heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    buffer.ok_or_else(|| E_POINTER.into())
}

/// A page's copy: a tile slot of a slab. The host tile it copies stays held.
pub(crate) struct Copy {
    slab: Arc<Slab>,
    slot: u32,
    host: GpuTile,
}

impl Copy {
    /// The CPU's mapping of the copy in its heap.
    fn mapped(&self) -> usize {
        self.slab.mapped + usize::try_from(u64::from(self.slot) * TILE_BYTES).expect("64-bit usize")
    }

    /// The slab buffer and the copy's offset in it.
    pub(crate) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.slab.buffer, u64::from(self.slot) * TILE_BYTES)
    }

    /// The host tile's heap and the page's offset in it.
    pub(crate) fn host(&self) -> (&ID3D12Heap, u64) {
        (self.host.host_heap(), u64::from(self.host.offset) * TILE_BYTES)
    }

    /// The slab's heap and the copy's index in it, in tiles.
    pub(super) fn bound(&self) -> (ID3D12Heap, u32) {
        (self.slab.heap.clone(), self.slot)
    }
}

impl Drop for Copy {
    fn drop(&mut self) {
        self.slab.free.lock().unwrap_or_else(|e| e.into_inner()).push(self.slot);
        USED.fetch_sub(TILE_BYTES, Ordering::AcqRel);
    }
}

/// What every GPU tile of one host page shares: the page's copy while it has
/// one. Ending the copy here ends it for every tile at once.
pub(crate) struct PageSlot {
    host: u64,
    /// A tile of the host page, for a copy made after the first tile.
    tile: GpuTile,
    copy: Mutex<Option<Arc<Copy>>>,
}

impl PageSlot {
    pub(crate) fn copy(&self) -> Option<Arc<Copy>> {
        self.copy.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

// A full pool can stay fully bound for thousands of batches. Once all
// candidates have been exhausted, only dropping a slot reference can make
// another copy idle. CPU touches and host claims are independent of this.
static CHECK_IDLE: AtomicBool = AtomicBool::new(true);

/// All clones of an attached tile share one hold. Fields drop in order, so
/// the slot count has fallen before a concurrent scan sees the notification.
pub(super) struct Attachment {
    pub(super) slot: Arc<PageSlot>,
    _released: Released,
}

struct Released;

impl Drop for Released {
    fn drop(&mut self) {
        CHECK_IDLE.store(true, Ordering::Release);
    }
}

#[derive(Default)]
struct Registry {
    slots: HashMap<u64, Weak<PageSlot>>,
    /// Slots with a copy, by host page, in the order made.
    active: HashMap<u64, (u64, Arc<PageSlot>)>,
    made: u64,
    /// Host pages with no copy now: since when their copy ended, or `None`
    /// for those that may not have one again (XMem refused it).
    never: HashMap<u64, Option<std::time::Instant>>,
    /// Recent refreshes of each page's copy: since when, and how many.
    refreshes: HashMap<u64, (std::time::Instant, u32)>,
    slabs: HashMap<usize, Vec<Arc<Slab>>>,
}

static REGISTRY: std::sync::LazyLock<Mutex<Registry>> = std::sync::LazyLock::new(Default::default);

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Gives `tile` its page's slot, and the page a copy if this is its first
/// tile and there is room.
pub(crate) fn attach(device: &ID3D12Device, mut tile: GpuTile) -> GpuTile {
    if !enabled() {
        return tile;
    }
    let host = tile.address;
    let mut registry = registry();
    if let Some(slot) = registry.slots.get(&host).and_then(Weak::upgrade) {
        tile.slot = Some(Arc::new(Attachment { slot, _released: Released }));
        return tile;
    }
    let slot = Arc::new(PageSlot { host, tile: GpuTile { slot: None, ..tile.clone() }, copy: Mutex::new(None) });
    if registry.slots.len() == registry.slots.capacity() {
        registry.slots.retain(|_, slot| slot.strong_count() != 0);
    }
    registry.slots.insert(host, Arc::downgrade(&slot));
    if !registry.never.contains_key(&host) && USED.load(Ordering::Acquire) + TILE_BYTES <= budget() {
        match make_copy(&mut registry, device, &tile) {
            Ok(Some(copy)) => {
                *slot.copy.lock().unwrap_or_else(|e| e.into_inner()) = Some(copy);
                registry.made += 1;
                let order = registry.made;
                registry.active.insert(host, (order, slot.clone()));
                COUNTS[0].fetch_add(1, Ordering::Relaxed);
            }
            Ok(None) => {
                registry.never.insert(host, None);
                COUNTS[1].fetch_add(1, Ordering::Relaxed);
            }
            Err(error) => {
                static FAILED: std::sync::Once = std::sync::Once::new();
                crate::diagnostics::log_once(&FAILED, || format!("video-memory tiles: no slab: {error}"));
                registry.never.insert(host, None);
            }
        }
    } else if !registry.never.contains_key(&host) {
        COUNTS[6].fetch_add(1, Ordering::Relaxed);
    }
    tile.slot = Some(Arc::new(Attachment { slot, _released: Released }));
    tile
}

fn make_copy(
    registry: &mut Registry,
    device: &ID3D12Device,
    tile: &GpuTile,
) -> windows::core::Result<Option<Arc<Copy>>> {
    let exports = exports().ok_or(E_NOTIMPL)?;
    let copy = new_copy(registry, device, tile)?;
    let made = match homes() {
        // SAFETY: XMem's export, with the tile's host address and the copy's mapping.
        Some(home) => unsafe { home(tile.address, copy.mapped() as u64) },
        // SAFETY: as above.
        None => unsafe { (exports.guard)(tile.address, copy.mapped() as u64) },
    };
    if made == 0 {
        return Ok(None);
    }
    Ok(Some(copy))
}

/// A copy of `tile`'s page in a free slot of a slab, not yet filled.
fn new_copy(registry: &mut Registry, device: &ID3D12Device, tile: &GpuTile) -> windows::core::Result<Arc<Copy>> {
    let slabs = registry.slabs.entry(device.as_raw().addr()).or_default();
    let found = slabs.iter().find_map(|slab| {
        let slot = slab.free.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
        Some((slab.clone(), slot))
    });
    let (slab, slot) = match found {
        Some(found) => found,
        None => {
            let slab = Slab::new(device)?;
            let slot = slab.free.lock().unwrap_or_else(|e| e.into_inner()).pop().ok_or(E_OUTOFMEMORY)?;
            slabs.push(slab.clone());
            (slab, slot)
        }
    };
    USED.fetch_add(TILE_BYTES, Ordering::AcqRel);
    Ok(Arc::new(Copy { slab, slot, host: GpuTile { slot: None, ..tile.clone() } }))
}

/// Notes that GPU work reaches the title range `base..base + bytes` in host
/// memory, or that something reads it there: a host import, a fence label or
/// a query result. XMem lets its pages have no copy from now on, and reports
/// those with one touched, so their copies end before the next batch.
pub(crate) fn claim_guest(base: u64, bytes: u64) {
    if !enabled() {
        return;
    }
    let Some(exports) = exports() else { return };
    // SAFETY: XMem's export, with plain integers.
    let copied = unsafe { (exports.claim)(base, bytes) };
    crate::diagnostics::watch("vram claim", base, bytes, || format!("copies ended {copied}"));
    COUNTS[3].fetch_add(u64::from(copied), Ordering::Relaxed);
}

/// A batch of copies ended together, and what their copy back needs until
/// it has run.
pub(crate) struct Demotion {
    pub(crate) slots: Vec<Arc<PageSlot>>,
    /// The copies and whether each goes back to its page on the GPU.
    pub(crate) copies: Vec<(Arc<Copy>, bool)>,
    event: HANDLE,
}

// SAFETY: the event is a kernel handle, usable from any thread.
unsafe impl Send for Demotion {}

impl Demotion {
    pub(crate) fn event(&self) -> HANDLE {
        self.event
    }

    /// The copies that end with no copy back, whose pages the CPU wrote:
    /// XMem merges each into its page (`TuxBoxVramFinish`), with the export
    /// that does it. `None` when every copy goes back on the GPU.
    pub(crate) fn merges(&self) -> Option<(Finish, Vec<u64>)> {
        let hosts: Vec<u64> =
            self.copies.iter().filter(|(_, back)| !*back).map(|(copy, _)| copy.host.address).collect();
        if hosts.is_empty() {
            return None;
        }
        Some((exports()?.finish, hosts))
    }
}

impl Drop for Demotion {
    fn drop(&mut self) {
        if let Some(exports) = exports() {
            for (copy, _) in &self.copies {
                // SAFETY: XMem's export, with a host address.
                unsafe { (exports.finish)(copy.host.address) };
            }
        }
        // SAFETY: the event is this demotion's own handle.
        let _ = unsafe { CloseHandle(self.event) };
        self.slots.clear();
        CHECK_IDLE.store(true, Ordering::Release);
    }
}

/// Whether a demotion has work: touched pages, claims, or copies over the
/// budget.
pub(crate) fn wanted() -> bool {
    if !enabled() || USED.load(Ordering::Acquire) == 0 {
        return false;
    }
    // SAFETY: XMem's export takes nothing.
    exports().is_some_and(|exports| unsafe { (exports.pending)() } != 0)
        || (CHECK_IDLE.load(Ordering::Acquire) && USED.load(Ordering::Acquire) + 64 * TILE_BYTES > budget())
}

/// Ends the copies of pages the CPU touched, that a host import reached, or,
/// near the budget, that no tile uses: tells XMem, and takes each copy out of
/// its slot, so every tile binds the host page from now on. The caller binds
/// the slots' tiles again after the copies back, then sets the event once
/// both have run (`ID3D12Fence::SetEventOnCompletion`).
pub(crate) fn take_demotions() -> windows::core::Result<Option<Demotion>> {
    if !enabled() || USED.load(Ordering::Acquire) == 0 {
        return Ok(None);
    }
    let exports = exports().ok_or(E_NOTIMPL)?;
    let mut hosts = Vec::new();
    loop {
        let mut chunk = [0u64; 256];
        // SAFETY: the chunk has room for its length.
        let count = unsafe { (exports.touched)(chunk.as_mut_ptr(), 256) } as usize;
        hosts.extend_from_slice(&chunk[..count]);
        if count < chunk.len() {
            break;
        }
    }
    let mut registry = registry();
    // A page the CPU wrote keeps its copy with the writes brought in, and is
    // guarded again, unless it was written too often lately: then its copy
    // ends, as soon as XMem can guard it until the merge.
    let now = std::time::Instant::now();
    let mut refreshed = 0u64;
    hosts.retain(|&host| {
        if !registry.active.contains_key(&host) {
            return true;
        }
        let entry = registry.refreshes.entry(host).or_insert((now, 0));
        if now.duration_since(entry.0) > REFRESH_WINDOW {
            *entry = (now, 0);
        }
        let keep = entry.1 < REFRESHES;
        // SAFETY: XMem's export, with a host address.
        if unsafe { (exports.refresh)(host, i32::from(keep)) } == 0 {
            return true;
        }
        entry.1 += u32::from(keep);
        refreshed += 1;
        false
    });
    COUNTS[5].fetch_add(refreshed, Ordering::Relaxed);
    if registry.refreshes.len() > 2 * registry.active.len() + 1024 {
        let Registry { refreshes, active, .. } = &mut *registry;
        refreshes.retain(|host, _| active.contains_key(host));
    }
    let touched = hosts.len();
    for &host in &hosts {
        registry.never.insert(host, Some(now));
        registry.refreshes.remove(&host);
    }
    // Near the budget, the oldest copies no tile holds make room.
    let mut spare = 0;
    // Consume the notification under the registry lock, before counting
    // references. A release during the search requests another pass.
    if USED.load(Ordering::Acquire) + 64 * TILE_BYTES > budget() && CHECK_IDLE.swap(false, Ordering::AcqRel) {
        let mut idle: Vec<_> = registry
            .active
            .iter()
            .filter(|(_, (_, slot))| Arc::strong_count(slot) == 1)
            .map(|(&host, &(order, _))| (order, host))
            .collect();
        idle.sort_unstable();
        if idle.len() > 256 {
            CHECK_IDLE.store(true, Ordering::Release);
        }
        for (_, host) in idle.into_iter().take(256) {
            hosts.push(host);
            spare += 1;
        }
    }
    let mut slots = Vec::new();
    for host in hosts {
        if let Some((_, slot)) = registry.active.remove(&host) {
            slots.push(slot);
        }
    }
    drop(registry);
    COUNTS[2].fetch_add(touched as u64, Ordering::Relaxed);
    COUNTS[4].fetch_add(spare, Ordering::Relaxed);
    if slots.is_empty() {
        return Ok(None);
    }
    // SAFETY: a new unnamed manual-reset event.
    let event = unsafe { windows::Win32::System::Threading::CreateEventW(None, true, false, None)? };
    let mut copies = Vec::with_capacity(slots.len());
    for slot in &slots {
        // XMem first: from here a touch of a page still guarded waits for the
        // copy back instead of reading the page.
        let Some(copy) = slot.copy.lock().unwrap_or_else(|e| e.into_inner()).take() else { continue };
        // SAFETY: XMem's export, with a host address and a live event.
        let back = unsafe { (exports.demote)(slot.host, event) } != 0;
        copies.push((copy, back));
    }
    Ok(Some(Demotion { slots, copies, event }))
}

/// Copies made again for pages left alone, which GPU work may still write
/// in host memory: the caller fills each on the GPU from its page, after the
/// work queued before, then binds the slots' tiles to the copies, and sets
/// the event once both have run. XMem holds touches of a page that early to
/// the page itself.
pub(crate) struct Promotion {
    pub(crate) slots: Vec<Arc<PageSlot>>,
    event: HANDLE,
}

// SAFETY: the event is a kernel handle, usable from any thread.
unsafe impl Send for Promotion {}

impl Promotion {
    pub(crate) fn event(&self) -> HANDLE {
        self.event
    }
}

impl Drop for Promotion {
    fn drop(&mut self) {
        // SAFETY: the event is this promotion's own handle.
        let _ = unsafe { CloseHandle(self.event) };
        self.slots.clear();
        CHECK_IDLE.store(true, Ordering::Release);
    }
}

/// Whether pages whose copy ended may get one again: XMem has the guard for it.
pub(crate) fn promotes() -> bool {
    enabled() && exports().is_some_and(|exports| exports.promote.is_some())
}

/// Gives a copy again, up to a batch and within the budget, to each page
/// whose copy ended at least `quiet` ago and whose tiles live; forgets the
/// others, which get one at their next first tile.
pub(crate) fn take_promotions(
    device: &ID3D12Device,
    quiet: std::time::Duration,
) -> windows::core::Result<Option<Promotion>> {
    const BATCH: usize = 256;
    let Some(promote) = exports().and_then(|exports| exports.promote).filter(|_| enabled()) else {
        return Ok(None);
    };
    let now = std::time::Instant::now();
    let mut registry = registry();
    // A quarter of the budget stays for pages' first tiles: run 584 spent it
    // all here, and new pages stayed in host memory.
    let room = ((budget() / 4 * 3).saturating_sub(USED.load(Ordering::Acquire)) / TILE_BYTES).saturating_sub(64);
    let due: Vec<u64> = registry
        .never
        .iter()
        .filter(|(_, ended)| ended.is_some_and(|ended| now.duration_since(ended) >= quiet))
        .map(|(&host, _)| host)
        .collect();
    let mut slots = Vec::new();
    for host in due {
        let Some(slot) = registry.slots.get(&host).and_then(Weak::upgrade) else {
            registry.never.remove(&host);
            continue;
        };
        if slots.len() < BATCH.min(usize::try_from(room).unwrap_or(usize::MAX)) && slot.copy().is_none() {
            slots.push(slot);
        }
    }
    if slots.is_empty() {
        return Ok(None);
    }
    // SAFETY: a new unnamed manual-reset event.
    let event = unsafe { windows::Win32::System::Threading::CreateEventW(None, true, false, None)? };
    let mut promotion = Promotion { slots: Vec::with_capacity(slots.len()), event };
    for slot in slots {
        let host = slot.host;
        let copy = new_copy(&mut registry, device, &slot.tile)?;
        // SAFETY: XMem's export, with the tile's host address, the copy's mapping and a live event.
        if unsafe { promote(host, copy.mapped() as u64, event) } == 0 {
            registry.never.insert(host, None);
            continue;
        }
        *slot.copy.lock().unwrap_or_else(|e| e.into_inner()) = Some(copy);
        registry.never.remove(&host);
        registry.made += 1;
        let order = registry.made;
        registry.active.insert(host, (order, slot.clone()));
        promotion.slots.push(slot);
    }
    COUNTS[7].fetch_add(promotion.slots.len() as u64, Ordering::Relaxed);
    Ok((!promotion.slots.is_empty()).then_some(promotion))
}

/// A demotion's copies back into the host pages, recorded, and what they use.
pub(crate) struct CopiesBack {
    pub(crate) list: ID3D12GraphicsCommandList,
    _allocator: ID3D12CommandAllocator,
    _hosts: Vec<ID3D12Resource>,
}

/// Records the copies back `demotion` needs, for a direct queue; `None` when
/// the CPU wrote every one of its pages.
pub(crate) fn copies_back(native: &ID3D12Device, demotion: &Demotion) -> windows::core::Result<Option<CopiesBack>> {
    let backs: Vec<_> = demotion.copies.iter().filter(|(_, back)| *back).map(|(copy, _)| copy.clone()).collect();
    record_copies(native, &backs, false)
}

/// Records the fills of `promotion`'s copies from their pages, for a direct
/// queue; `None` when it has none.
pub(crate) fn copies_in(native: &ID3D12Device, promotion: &Promotion) -> windows::core::Result<Option<CopiesBack>> {
    let copies: Vec<_> = promotion.slots.iter().filter_map(|slot| slot.copy()).collect();
    record_copies(native, &copies, true)
}

/// Records a copy of each of `copies` from its page with `into_copy`, else back into it.
fn record_copies(
    native: &ID3D12Device,
    copies: &[Arc<Copy>],
    into_copy: bool,
) -> windows::core::Result<Option<CopiesBack>> {
    if copies.is_empty() {
        return Ok(None);
    }
    // SAFETY: the device is live; the calls take values and return new objects.
    let (allocator, list) = unsafe {
        let allocator: ID3D12CommandAllocator = native.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList =
            native.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        (allocator, list)
    };
    let mut hosts = Vec::with_capacity(copies.len());
    for copy in copies {
        let (heap, offset) = copy.host();
        let host = placed_buffer(native, heap, offset, TILE_BYTES, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)?;
        let (slab, at) = copy.source();
        // SAFETY: the list is open; both buffers are live and hold a whole tile at these offsets.
        unsafe {
            if into_copy {
                list.CopyBufferRegion(slab, at, &host, 0, TILE_BYTES);
            } else {
                list.CopyBufferRegion(&host, 0, slab, at, TILE_BYTES);
            }
        }
        hosts.push(host);
    }
    // SAFETY: the list was recorded above on this thread.
    unsafe { list.Close()? };
    Ok(Some(CopiesBack { list, _allocator: allocator, _hosts: hosts }))
}

/// How many of the host `pages` have a video-memory copy.
pub(crate) fn copied_among(pages: &HashSet<u64>) -> usize {
    let registry = registry();
    pages.iter().filter(|page| registry.active.contains_key(page)).count()
}

/// Logs the copies every five seconds, when the log is on.
pub(crate) fn report() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if !enabled() || !crate::diagnostics::logging() {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|at| now.duration_since(at) < std::time::Duration::from_secs(5)) {
        return;
    }
    *last = Some(now);
    drop(last);
    let mut xmem = [0u64; 6];
    if let Some(exports) = exports() {
        // SAFETY: the output has room for six values.
        unsafe { (exports.counts)(&mut xmem) };
    }
    let [made, refused, touched, claimed, spare, refreshed, over, promoted] =
        core::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let (live, never, on_host) = {
        let registry = registry();
        let held = registry.slots.values().filter(|slot| slot.strong_count() != 0).count();
        (registry.active.len(), registry.never.len(), held.saturating_sub(registry.active.len()))
    };
    crate::diagnostics::log(&format!(
        "video-memory tiles: {live} live, {} MiB; made {made}, refused {refused}; refreshed {refreshed}; ended for a touch {touched}, a host import {claimed}, room {spare}; made again {promoted}; without a copy {never}; over budget {over}; held tiles on the host {on_host}",
        USED.load(Ordering::Acquire) >> 20,
    ));
    crate::diagnostics::log(&format!(
        "video-memory tiles, XMem: guarded {}, refused {}, read touches {}, write touches {}, waits {}, releases {}",
        xmem[0], xmem[1], xmem[2], xmem[3], xmem[4], xmem[5]
    ));
    if let Some((_, _, counts)) = exports().and_then(|exports| exports.home) {
        let mut homes = [0u64; 4];
        // SAFETY: the output has room for four values.
        unsafe { counts(&mut homes) };
        crate::diagnostics::log(&format!(
            "video-memory homes: {} live; made {}, refused {}, left {}",
            homes[0], homes[1], homes[2], homes[3]
        ));
    }
}

/// Before a `ReadProcessMemory` of title memory, which fails instead of
/// faulting on a view XMem guards: the copy's bytes come into the page first.
pub(crate) fn before_kernel_read(address: u64, bytes: usize) {
    if USED.load(Ordering::Acquire) != 0
        && let Some(exports) = exports()
    {
        // SAFETY: XMem's export, with plain integers.
        unsafe { (exports.kernel_read)(address, bytes as u64) };
    }
}

/// Gives `info`, which `VirtualQuery` filled for `address`, the protection
/// the title set on that page where a copy's guard changed it, so a check of
/// title memory sees what the title would. The region shrinks to the page.
pub(crate) fn title_protection(address: u64, info: &mut windows::Win32::System::Memory::MEMORY_BASIC_INFORMATION) {
    if USED.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(exports) = exports() else { return };
    // SAFETY: XMem's export, with a plain integer.
    let old = unsafe { (exports.protection)(address) };
    if old == 0 {
        return;
    }
    let page = address & !(TILE_BYTES - 1);
    let base = (info.BaseAddress as u64).max(page);
    info.BaseAddress = base as *mut _;
    info.RegionSize = usize::try_from(page + TILE_BYTES - base).expect("64-bit usize");
    info.Protect = windows::Win32::System::Memory::PAGE_PROTECTION_FLAGS(old);
}

/// XMem's state bits for the page the title maps at `address`
/// (`TuxBoxVramPageState`), for a report; `None` without the export.
pub(crate) fn page_state(address: u64) -> Option<u32> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    type PageState = unsafe extern "system" fn(u64) -> u32;
    // SAFETY: looks up an export of a module this process loaded; its signature is XMem's.
    let state = unsafe {
        let module = GetModuleHandleW(windows::core::w!("xmem.dll")).ok()?;
        core::mem::transmute::<unsafe extern "system" fn() -> isize, PageState>(GetProcAddress(
            module,
            windows::core::s!("TuxBoxVramPageState"),
        )?)
    };
    // SAFETY: XMem's export, with a plain integer.
    Some(unsafe { state(address) })
}

/// Where a tile write went besides the host page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wrote {
    /// The page has no copy.
    Nowhere,
    /// Into the page's copy in its heap; the host page needs the bytes too.
    Copy,
    /// Into the copy at the title's address, the page's home: the host page,
    /// out of date until the page leaves its home, does not.
    Home,
}

/// A tile's bytes, read from its page's copy while it holds them: until the
/// CPU writes the page, after which the page itself does.
pub(crate) fn read(tile: &GpuTile, offset: u64, out: &mut [u8]) -> bool {
    let Some(copy) = tile.page_slot().and_then(|slot| slot.copy()) else { return false };
    let Some(exports) = exports() else { return false };
    if let Some((_, access, _)) = exports.home {
        // SAFETY: XMem's export reads `out.len()` bytes of the copy into `out` under its lock,
        // wherever the copy is; the caller checked the range is within the tile.
        return unsafe { access(copy.host.host_address(), offset, out.as_mut_ptr(), out.len() as u64, 0) } != 0;
    }
    // SAFETY: XMem's export, with a plain integer.
    if unsafe { (exports.current)(copy.host.host_address()) } == 0 {
        return false;
    }
    // SAFETY: `offset + out.len()` is within the tile (checked by the caller), and the copy is mapped.
    unsafe {
        core::ptr::copy_nonoverlapping(
            (copy.mapped() + usize::try_from(offset).expect("64-bit usize")) as *const u8,
            out.as_mut_ptr(),
            out.len(),
        );
    }
    true
}

/// Writes into a tile's page's copy too, while it has one.
pub(crate) fn write(tile: &GpuTile, offset: u64, bytes: &[u8]) -> Wrote {
    let Some(copy) = tile.page_slot().and_then(|slot| slot.copy()) else { return Wrote::Nowhere };
    if let Some((_, access, _)) = exports().and_then(|exports| exports.home) {
        // SAFETY: XMem's export copies `bytes.len()` bytes out of `bytes` into the copy under its lock,
        // wherever the copy is; the caller checked the range is within the tile.
        let wrote =
            unsafe { access(copy.host.host_address(), offset, bytes.as_ptr().cast_mut(), bytes.len() as u64, 1) };
        return match wrote {
            2 => Wrote::Home,
            1 => Wrote::Copy,
            _ => Wrote::Nowhere,
        };
    }
    // SAFETY: `offset + bytes.len()` is within the tile (checked by the caller), and the copy is mapped.
    unsafe {
        core::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (copy.mapped() + usize::try_from(offset).expect("64-bit usize")) as *mut u8,
            bytes.len(),
        );
    }
    Wrote::Copy
}

#[cfg(test)]
#[path = "../../../tests/device/heap_vram_tiles.rs"]
mod tests;
