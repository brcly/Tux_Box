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

fn binds_copy(tiles: &[Option<GpuTile>]) -> bool {
    tiles.iter().flatten().any(|tile| tile.page_slot().is_some_and(|slot| slot.copy().is_some()))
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
    _demotion: vram_tiles::Demotion,
    _back: Option<vram_tiles::CopiesBack>,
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
    if !vram_tiles::wanted() {
        return Ok(());
    }
    let states: Vec<_> = STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|(native, state)| Some((native.clone(), state.upgrade()?)))
        .collect();
    for (native, state) in states {
        state.lock().unwrap_or_else(|e| e.into_inner()).demote_vram(&native)?;
    }
    Ok(())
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
        let mut rebinds = Vec::new();
        for buffer in self.buffers.iter().filter_map(Weak::upgrade) {
            let tiles = buffer.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let binds: Vec<(u32, GpuTile)> = (0u32..)
                .zip(tiles.iter())
                .filter_map(|(index, tile)| {
                    let tile = tile.as_ref()?;
                    ended.contains(&Arc::as_ptr(tile.page_slot()?).addr()).then(|| (index, tile.clone()))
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
                    ended.contains(&Arc::as_ptr(tile.page_slot()?).addr()).then(|| (index, tile.clone()))
                })
                .collect();
            if !binds.is_empty() {
                rebinds.push((orphan.native.clone(), binds));
            }
        }
        // Binds still on their way to the buffers' tiles.
        for (buffer, index, tile) in self.ended_copy_binds(&ended) {
            match rebinds.iter_mut().find(|(native, _)| native.as_raw() == buffer.native.as_raw()) {
                Some((_, binds)) if binds.iter().any(|(at, _)| *at == index) => {}
                Some((_, binds)) => binds.push((index, tile)),
                None => rebinds.push((buffer.native.clone(), vec![(index, tile)])),
            }
        }
        let back = vram_tiles::copies_back(native, &demotion)?;
        let bound = crate::device::gpu_order::bind(native, |queue| {
            if let Some(vram_tiles::CopiesBack { list, .. }) = &back {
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
            _demotion: demotion,
            _back: back,
        });
        Ok(())
    }
}

/// A live bind of a page's copy into one tile of a buffer.
pub(super) struct CopyBind {
    buffer: Weak<BufferMapping>,
    index: u32,
    tile: GpuTile,
}

impl State {
    /// Notes the binds in `live` that bound a page's copy. They reach the
    /// buffers' tiles only when they publish, after the queue runs them; a
    /// copy that ends before then must have them bound again too.
    pub(super) fn note_copy_binds(&mut self, live: &[(Arc<BufferMapping>, Vec<(u32, Option<&GpuTile>)>)]) {
        if self.copy_binds.len() >= 1024 && self.copy_binds.len() == self.copy_binds.capacity() {
            // Those published since are in the buffers' tiles.
            self.copy_binds.retain(|bind| {
                bind.tile.page_slot().is_some_and(|slot| slot.copy().is_some())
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
                if tile.page_slot().is_some_and(|slot| slot.copy().is_some()) {
                    self.copy_binds.push(CopyBind { buffer: Arc::downgrade(buffer), index, tile: tile.clone() });
                }
            }
        }
    }

    /// The live copy binds of `ended` slots that are still the newest
    /// mapping of their page, to bind again; forgets those whose copy ended.
    fn ended_copy_binds(&mut self, ended: &HashSet<usize>) -> Vec<(Arc<BufferMapping>, u32, GpuTile)> {
        let mut again = Vec::new();
        let reservations = &self.reservations;
        self.copy_binds.retain(|bind| {
            let Some(buffer) = bind.buffer.upgrade() else { return false };
            let Some(slot) = bind.tile.page_slot() else { return false };
            if !ended.contains(&Arc::as_ptr(slot).addr()) {
                return slot.copy().is_some();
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
