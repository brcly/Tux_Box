//! Ends the video-memory copies of pages (`device::vram_tiles`) in every
//! buffer that binds them.
//!
//! Before each batch, before a queue held at a label wait goes on, and every
//! few milliseconds on a thread of its own, the copies of pages the CPU
//! touched, that a host import reached, or that make room are ended: one
//! binding on the device's binding queue (`gpu_order`) copies each copy back
//! into its page unless the CPU wrote the page, then binds every tile of
//! those pages to the host page again. That binding waits for the GPU work
//! queued before it, which may still write the copies, and all work queued
//! after it waits for it. XMem holds touches of the pages still guarded
//! until it has run.
//!
//! A page whose copy ended and that the CPU then leaves alone for a while
//! gets a copy again (`promote_vram`): the same binding fills it from the
//! page on the GPU, after the work queued before, then binds every tile of
//! the page to it.
//!
//! Every bind into these buffers runs under the state lock, so no tile binds
//! an ended copy after the scan here. Two kinds of bind are outside the
//! buffers' tiles at that time, and are bound again too: a queue's live bind
//! that has not published yet, and the tiles of a buffer whose mapping went
//! while a recording still holds its native resource.
use super::*;
use crate::device::vram_tiles;
use std::collections::HashSet;
use windows::core::Interface;

/// Each device's mapping state, for the thread and for a queue released
/// from a label wait, which knows only the native device.
static STATES: Mutex<Vec<(ID3D12Device, Weak<Mutex<State>>)>> = Mutex::new(Vec::new());

/// Buffers whose mapping went while their native resource, which a
/// recording may still hold, binds a page's copy. They are bound again with
/// the rest when that copy ends, and forgotten once nothing else holds them.
static ORPHANS: Mutex<Vec<Orphan>> = Mutex::new(Vec::new());

struct Orphan {
    native: ID3D12Resource,
    tiles: Arc<Mutex<Vec<Option<GpuTile>>>>,
}

// SAFETY: D3D12 objects are free-threaded, and the tiles are behind a mutex.
unsafe impl Send for Orphan {}

/// Whether a tile of `tiles` must be bound again when its page's copy ends,
/// or, where pages get copies again, when one begins.
fn binds_copy(tiles: &[Option<GpuTile>]) -> bool {
    let promotes = vram_tiles::promotes();
    tiles.iter().flatten().any(|tile| tile.page_slot().is_some_and(|slot| promotes || slot.copy().is_some()))
}

impl Drop for BufferMapping {
    fn drop(&mut self) {
        if !vram_tiles::enabled() || !binds_copy(&self.tiles.lock().unwrap_or_else(|e| e.into_inner())) {
            return;
        }
        let mut orphans = ORPHANS.lock().unwrap_or_else(|e| e.into_inner());
        orphans.push(Orphan { native: self.native.clone(), tiles: self.tiles.clone() });
    }
}

/// Whether `native` has no reference but the one passed.
fn held_only_here(native: &ID3D12Resource) -> bool {
    let raw = native.as_raw();
    // SAFETY: `native` is live; the added reference is released at once.
    unsafe {
        let unknown = &native.vtable().base__.base__.base__.base__;
        let count = (unknown.AddRef)(raw);
        (unknown.Release)(raw);
        count <= 2
    }
}

/// Forgets the orphans nothing else holds or that bind no copy now.
fn prune_orphans() {
    let mut orphans = ORPHANS.lock().unwrap_or_else(|e| e.into_inner());
    if orphans.is_empty() {
        return;
    }
    orphans.retain(|orphan| {
        !held_only_here(&orphan.native) && binds_copy(&orphan.tiles.lock().unwrap_or_else(|e| e.into_inner()))
    });
}

/// Demotions whose copies back and bindings the GPU has yet to run.
static RUNNING: Mutex<Vec<Running>> = Mutex::new(Vec::new());

struct Running {
    fence: ID3D12Fence,
    value: u64,
    _change: Change,
    _copies: Option<vram_tiles::CopiesBack>,
}

/// What a binding changes: copies that end, or copies made again.
enum Change {
    Demotion(#[allow(dead_code, reason = "held until the GPU has run it")] vram_tiles::Demotion),
    Promotion(#[allow(dead_code, reason = "held until the GPU has run it")] vram_tiles::Promotion),
}

// SAFETY: D3D12 objects are free-threaded, and a demotion is `Send`.
unsafe impl Send for Running {}

/// Drops the demotions the GPU has run, which lifts XMem's last guards on
/// their pages and frees their copies' slots.
fn reap() {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner()).retain(|running| {
        // SAFETY: the fence is live; the call only reads its value.
        let done = unsafe { running.fence.GetCompletedValue() };
        done < running.value
    });
}

impl Buffers {
    /// Before a batch on `device`: ends the copies that must end first.
    pub(in crate::commands) fn vram_before_batch(&self, device: &Device) -> Result<()> {
        if !vram_tiles::enabled() {
            return Ok(());
        }
        register(&device.native, &self.state);
        if vram_tiles::wanted() {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).demote_vram(&device.native)?;
        }
        vram_tiles::report();
        Ok(())
    }
}

fn register(native: &ID3D12Device, state: &Arc<Mutex<State>>) {
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    if states.iter().any(|(_, known)| known.as_ptr() == Arc::as_ptr(state)) {
        return;
    }
    states.retain(|(_, known)| known.strong_count() != 0);
    states.push((native.clone(), Arc::downgrade(state)));
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let spawned = std::thread::Builder::new().name("tuxbox-vram-tiles".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(2));
                if let Err(error) = demote_everywhere() {
                    static FAILED: std::sync::Once = std::sync::Once::new();
                    crate::diagnostics::log_once(&FAILED, || format!("video-memory tiles: demotion failed: {error}"));
                }
                vram_tiles::report();
            }
        });
        if let Err(error) = spawned {
            crate::diagnostics::log(&format!("video-memory tiles: no demotion thread: {error}"));
        }
    });
}

/// Ends the copies that must end, on every device.
fn demote_everywhere() -> Result<()> {
    reap();
    prune_orphans();
    let promote = promotions_due();
    if !promote && !vram_tiles::wanted() {
        return Ok(());
    }
    let states: Vec<_> = STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|(native, state)| Some((native.clone(), state.upgrade()?)))
        .collect();
    for (native, state) in states {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        if vram_tiles::wanted() {
            state.demote_vram(&native)?;
        }
        if promote {
            state.promote_vram(&native)?;
        }
    }
    Ok(())
}

/// Whether to look for pages to give copies again: a few times a second.
fn promotions_due() -> bool {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if !vram_tiles::promotes() {
        return false;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|at| now.duration_since(at) < std::time::Duration::from_millis(250)) {
        return false;
    }
    *last = Some(now);
    true
}

/// Before a queue held at a label wait goes on: the CPU may have touched
/// pages that the work behind the wait reaches.
pub(crate) fn before_release(native: &ID3D12Device) -> Result<()> {
    if !vram_tiles::enabled() || !vram_tiles::wanted() {
        return Ok(());
    }
    let key = native.as_raw();
    let states: Vec<_> = STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(at, _)| at.as_raw() == key)
        .filter_map(|(_, state)| state.upgrade())
        .collect();
    for state in states {
        state.lock().unwrap_or_else(|e| e.into_inner()).demote_vram(native)?;
    }
    Ok(())
}

impl State {
    /// Ends the copies `vram_tiles::take_demotions` picks, and binds every
    /// tile of their pages to the host page again after the copies back.
    pub(super) fn demote_vram(&mut self, native: &ID3D12Device) -> Result<()> {
        reap();
        let Some(demotion) = vram_tiles::take_demotions()? else { return Ok(()) };
        let ended: HashSet<usize> = demotion.slots.iter().map(|slot| Arc::as_ptr(slot).addr()).collect();
        let rebinds = self.tiles_of(native, &ended);
        let back = vram_tiles::copies_back(native, &demotion)?;
        let merge = demotion.merges().map(|(finish, hosts)| Merge::new(native, finish, hosts)).transpose()?;
        let bound = crate::device::gpu_order::bind(native, |queue| {
            if let Some(vram_tiles::CopiesBack { list, .. }) = &back {
                let lists = [Some(windows::core::Interface::cast::<ID3D12CommandList>(list)?)];
                // SAFETY: the closed list runs once, on a queue of its type.
                unsafe { queue.ExecuteCommandLists(&lists) };
            }
            if let Some(merge) = &merge {
                merge.order(queue)?;
            }
            for (resource, binds) in &rebinds {
                let binds: Vec<_> = binds.iter().map(|(index, tile)| (*index, Some(tile))).collect();
                update_tiles(queue, resource, &binds, D3D12_TILE_MAPPING_FLAG_NONE);
            }
            Ok(())
        });
        // The queue may wait for the merge whether or not the rest ran.
        if let Some(merge) = merge {
            merge.start();
        }
        // No `tiles_changed`: each tile still shows the same host page, and
        // what keys on the generation caches host pages, not bound heaps.
        let (fence, value) = match bound {
            Ok(bound) => bound,
            Err(error) => {
                // Nothing will set the event: let touches go on.
                // SAFETY: the event is the demotion's live handle.
                let _ = unsafe { windows::Win32::System::Threading::SetEvent(demotion.event()) };
                return Err(error);
            }
        };
        // SAFETY: the fence is live, and the event is the demotion's live handle.
        if let Err(error) = unsafe { fence.SetEventOnCompletion(value, demotion.event()) } {
            crate::device::gpu_order::finish(&fence, value)?;
            // SAFETY: as above.
            let _ = unsafe { windows::Win32::System::Threading::SetEvent(demotion.event()) };
            crate::diagnostics::log(&format!("video-memory tiles: no completion event: {error}"));
        }
        RUNNING.lock().unwrap_or_else(|e| e.into_inner()).push(Running {
            fence,
            value,
            _change: Change::Demotion(demotion),
            _copies: back,
        });
        Ok(())
    }

    /// Gives copies again to pages left alone (`vram_tiles::take_promotions`):
    /// fills each from its page on the GPU after the work queued before,
    /// then binds every tile of those pages to the copy.
    pub(super) fn promote_vram(&mut self, native: &ID3D12Device) -> Result<()> {
        let Some(promotion) = vram_tiles::take_promotions(native, vram_tiles::QUIET)? else { return Ok(()) };
        let begun: HashSet<usize> = promotion.slots.iter().map(|slot| Arc::as_ptr(slot).addr()).collect();
        let rebinds = self.tiles_of(native, &begun);
        let fill = vram_tiles::copies_in(native, &promotion)?;
        let bound = crate::device::gpu_order::bind(native, |queue| {
            if let Some(vram_tiles::CopiesBack { list, .. }) = &fill {
                let lists = [Some(windows::core::Interface::cast::<ID3D12CommandList>(list)?)];
                // SAFETY: the closed list runs once, on a queue of its type.
                unsafe { queue.ExecuteCommandLists(&lists) };
            }
            for (resource, binds) in &rebinds {
                let binds: Vec<_> = binds.iter().map(|(index, tile)| (*index, Some(tile))).collect();
                update_tiles(queue, resource, &binds, D3D12_TILE_MAPPING_FLAG_NONE);
            }
            Ok(())
        });
        // Until the event is set, XMem leaves touches of these pages to the
        // pages themselves; a page touched meanwhile is ended or refreshed.
        let (fence, value) = bound?;
        // SAFETY: the fence is live, and the event is the promotion's live handle.
        if let Err(error) = unsafe { fence.SetEventOnCompletion(value, promotion.event()) } {
            crate::device::gpu_order::finish(&fence, value)?;
            // SAFETY: as above.
            let _ = unsafe { windows::Win32::System::Threading::SetEvent(promotion.event()) };
            crate::diagnostics::log(&format!("video-memory tiles: no completion event: {error}"));
        }
        RUNNING.lock().unwrap_or_else(|e| e.into_inner()).push(Running {
            fence,
            value,
            _change: Change::Promotion(promotion),
            _copies: fill,
        });
        Ok(())
    }

    /// Every tile that binds one of `slots`' pages, by buffer: in the
    /// buffers, in those whose mapping went while a recording may hold them,
    /// and in live binds that have not published yet.
    fn tiles_of(
        &mut self,
        native: &ID3D12Device,
        slots: &HashSet<usize>,
    ) -> Vec<(ID3D12Resource, Vec<(u32, GpuTile)>)> {
        let mut rebinds = Vec::new();
        for buffer in self.buffers.iter().filter_map(Weak::upgrade) {
            let tiles = buffer.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let binds: Vec<(u32, GpuTile)> = (0u32..)
                .zip(tiles.iter())
                .filter_map(|(index, tile)| {
                    let tile = tile.as_ref()?;
                    slots.contains(&Arc::as_ptr(tile.page_slot()?).addr()).then(|| (index, tile.clone()))
                })
                .collect();
            if !binds.is_empty() {
                rebinds.push((buffer.native.clone(), binds));
            }
        }
        // Buffers whose mapping went.
        let device = native.as_raw();
        for orphan in ORPHANS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let mut owner: Option<ID3D12Device> = None;
            // SAFETY: the resource is live; the call returns its device.
            if unsafe { orphan.native.GetDevice(&mut owner) }.is_err()
                || owner.is_none_or(|owner| owner.as_raw() != device)
            {
                continue;
            }
            let tiles = orphan.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let binds: Vec<(u32, GpuTile)> = (0u32..)
                .zip(tiles.iter())
                .filter_map(|(index, tile)| {
                    let tile = tile.as_ref()?;
                    slots.contains(&Arc::as_ptr(tile.page_slot()?).addr()).then(|| (index, tile.clone()))
                })
                .collect();
            if !binds.is_empty() {
                rebinds.push((orphan.native.clone(), binds));
            }
        }
        // Binds still on their way to the buffers' tiles.
        for (buffer, index, tile) in self.copy_binds_of(slots) {
            match rebinds.iter_mut().find(|(native, _)| native.as_raw() == buffer.native.as_raw()) {
                Some((_, binds)) if binds.iter().any(|(at, _)| *at == index) => {}
                Some((_, binds)) => binds.push((index, tile)),
                None => rebinds.push((buffer.native.clone(), vec![(index, tile)])),
            }
        }
        rebinds
    }
}

/// The merge of copies that end with no copy back, ordered in a binding.
///
/// XMem merges such a copy into its page on the CPU (`TuxBoxVramFinish`)
/// once the GPU is done with the copy. Work after the binding reads the
/// page, through the rebound tiles or a host import, so the merge must land
/// first: the binding signals `ready` when the GPU work before it is done,
/// then waits for `merged`, which a worker signals from the CPU after the
/// merge. Merging at the demotion's reap instead left a window in which GPU
/// work read the page without the GPU's writes (runs 427–444).
struct Merge {
    ready: ID3D12Fence,
    merged: ID3D12Fence,
    finish: vram_tiles::Finish,
    hosts: Vec<u64>,
    /// Whether the binding queue signals `ready` and waits for `merged`.
    ordered: core::cell::Cell<bool>,
}

// SAFETY: D3D12 fences are free-threaded; the export takes plain integers.
unsafe impl Send for Merge {}

impl Merge {
    fn new(native: &ID3D12Device, finish: vram_tiles::Finish, hosts: Vec<u64>) -> Result<Self> {
        // SAFETY: the device is live, and the calls take values only.
        let (ready, merged) =
            unsafe { (native.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, native.CreateFence(0, D3D12_FENCE_FLAG_NONE)?) };
        Ok(Self { ready, merged, finish, hosts, ordered: core::cell::Cell::new(false) })
    }

    /// On the binding queue, before the tiles bind the host pages again.
    fn order(&self, queue: &ID3D12CommandQueue) -> Result<()> {
        // SAFETY: the queue and fences are live; the calls take values.
        unsafe {
            queue.Signal(&self.ready, 1)?;
            queue.Wait(&self.merged, 1)?;
        }
        self.ordered.set(true);
        Ok(())
    }

    /// Hands the merge to the worker, which signals `merged` in every case.
    /// A merge the binding does not wait for is left to the reap.
    fn start(self) {
        if !self.ordered.get() {
            // SAFETY: the fence is live; the CPU signal takes a value.
            let _ = unsafe { self.merged.Signal(1) };
            return;
        }
        static WORKER: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<Merge>>> = std::sync::OnceLock::new();
        let sender = WORKER.get_or_init(|| {
            let (sender, receiver) = std::sync::mpsc::channel::<Merge>();
            let spawned = std::thread::Builder::new().name("tuxbox-vram-merge".into()).spawn(move || {
                for merge in receiver {
                    merge.run();
                }
            });
            if let Err(error) = spawned {
                crate::diagnostics::log(&format!("video-memory tiles: no merge thread: {error}"));
            }
            Mutex::new(sender)
        });
        if let Err(std::sync::mpsc::SendError(merge)) = sender.lock().unwrap_or_else(|e| e.into_inner()).send(self) {
            merge.run();
        }
    }

    fn run(self) {
        match crate::device::gpu_order::finish(&self.ready, 1) {
            Ok(()) => {
                for &host in &self.hosts {
                    // SAFETY: XMem's export, with a tile host address.
                    unsafe { (self.finish)(host) };
                }
            }
            Err(error) => crate::diagnostics::log(&format!("video-memory tiles: merge wait failed: {error}")),
        }
        // SAFETY: the fence is live; the CPU signal takes a value.
        if let Err(error) = unsafe { self.merged.Signal(1) } {
            crate::diagnostics::log(&format!("video-memory tiles: merge signal failed: {error}"));
        }
    }
}

/// A live bind of a page's copy into one tile of a buffer.
pub(super) struct CopyBind {
    buffer: Weak<BufferMapping>,
    index: u32,
    tile: GpuTile,
}

impl State {
    /// Notes the binds in `live` that bound a page's copy, or, where pages
    /// get copies again, any page with a slot. They reach the buffers' tiles
    /// only when they publish, after the queue runs them; a copy that ends or
    /// begins before then must have them bound again too.
    pub(super) fn note_copy_binds(&mut self, live: &[(Arc<BufferMapping>, Vec<(u32, Option<&GpuTile>)>)]) {
        let promotes = vram_tiles::promotes();
        if self.copy_binds.len() >= 1024 && self.copy_binds.len() == self.copy_binds.capacity() {
            // Those published since are in the buffers' tiles.
            self.copy_binds.retain(|bind| {
                bind.tile.page_slot().is_some_and(|slot| promotes || slot.copy().is_some())
                    && bind.buffer.upgrade().is_some_and(|buffer| {
                        let tiles = buffer.tiles.lock().unwrap_or_else(|e| e.into_inner());
                        tiles[bind.index as usize]
                            .as_ref()
                            .is_none_or(|tile| tile.host_address() != bind.tile.host_address())
                    })
            });
        }
        for (buffer, binds) in live {
            for &(index, tile) in binds {
                let Some(tile) = tile else { continue };
                if tile.page_slot().is_some_and(|slot| promotes || slot.copy().is_some()) {
                    self.copy_binds.push(CopyBind { buffer: Arc::downgrade(buffer), index, tile: tile.clone() });
                }
            }
        }
    }

    /// The live binds of `slots`, whose copies end or begin, that are still
    /// the newest mapping of their page, to bind again; forgets them, and
    /// those of other pages with no copy unless pages get copies again.
    fn copy_binds_of(&mut self, slots: &HashSet<usize>) -> Vec<(Arc<BufferMapping>, u32, GpuTile)> {
        let promotes = vram_tiles::promotes();
        let mut again = Vec::new();
        let reservations = &self.reservations;
        self.copy_binds.retain(|bind| {
            let Some(buffer) = bind.buffer.upgrade() else { return false };
            let Some(slot) = bind.tile.page_slot() else { return false };
            if !slots.contains(&Arc::as_ptr(slot).addr()) {
                return promotes || slot.copy().is_some();
            }
            let va = buffer.range.start + u64::from(bind.index) * PAGE;
            let newest = reservations
                .get(&buffer.reservation)
                .and_then(|record| record.pages.get(&va))
                .and_then(Option::as_ref)
                .is_some_and(|tile| tile.host_address() == bind.tile.host_address());
            if newest {
                again.push((buffer, bind.index, bind.tile.clone()));
            }
            false
        });
        again
    }
}

#[cfg(test)]
#[path = "../../../tests/commands/page_mapping_vram.rs"]
mod tests;
