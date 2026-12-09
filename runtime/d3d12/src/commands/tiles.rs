//! Queue tile mapping. Both queue generations share these two slots.
//! A rejected mapping poisons the queue. The next submit or present returns
//! that error instead of drawing with the old tiles.

use super::{Queue, parent};
use crate::device;
use core::{ffi::c_void, slice};
use std::sync::atomic::Ordering;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Diagnostics::Debug::OutputDebugStringA;
use windows::core::{HRESULT, PCSTR};

fn mapping_flags(flags: D3D12_TILE_MAPPING_FLAGS) -> Result<(), HRESULT> {
    if flags.0 & !D3D12_TILE_MAPPING_FLAG_NO_HAZARD.0 != 0 { Err(E_NOTIMPL) } else { Ok(()) }
}

fn regions(
    count: u32,
    coordinates: *const D3D12_TILED_RESOURCE_COORDINATE,
    sizes: *const D3D12_TILE_REGION_SIZE,
) -> Result<(), HRESULT> {
    if count == 0 {
        return Err(E_INVALIDARG);
    }
    if count > 1 && (coordinates.is_null() || sizes.is_null()) {
        return Err(E_INVALIDARG);
    }
    Ok(())
}

fn ranges(count: u32, flags: *const D3D12_TILE_RANGE_FLAGS, offsets: *const u32, heap: bool) -> Result<(), HRESULT> {
    if count == 0 {
        return Err(E_INVALIDARG);
    }
    if flags.is_null() {
        return if heap && !offsets.is_null() { Ok(()) } else { Err(E_INVALIDARG) };
    }
    // SAFETY: the guest supplies one flag per range and keeps the array alive.
    let rows = unsafe { slice::from_raw_parts(flags, count as usize) };
    let mut needs_offset = false;
    for flag in rows {
        if flag.0 & !7 != 0 {
            return Err(E_NOTIMPL);
        }
        if flag.0.count_ones() > 1 {
            return Err(E_INVALIDARG);
        }
        if !heap && flag.0 != D3D12_TILE_RANGE_FLAG_NULL.0 {
            return Err(E_INVALIDARG);
        }
        if flag.0 == D3D12_TILE_RANGE_FLAG_NONE.0 || flag.0 == D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE.0 {
            needs_offset = true;
        }
    }
    if needs_offset && offsets.is_null() { Err(E_INVALIDARG) } else { Ok(()) }
}

fn is_reserved(resource: &ID3D12Resource) -> Result<bool, HRESULT> {
    let mut properties = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: `resource` is live, and `properties` a local the call fills.
    match unsafe { resource.GetHeapProperties(Some(core::ptr::from_mut(&mut properties)), None) } {
        Err(error) if error.code() == E_INVALIDARG => Ok(true),
        Ok(()) => Ok(false),
        Err(error) => Err(error.code()),
    }
}

/// Runs the title's own tile operation `op` in the order of all tile
/// bindings (`device::gpu_order`), after its queue's earlier work. A queue
/// held at a wait for a signal not queued yet cannot be waited for; the
/// operation then runs on the queue itself, unordered against the others.
fn ordered(queue: &Queue, op: impl Fn(&ID3D12CommandQueue)) -> Result<(), HRESULT> {
    // SAFETY: the queue retains its controlling guest device (`commands` module docs).
    let device = unsafe { &*parent(&queue.parent).cast::<device::Device>() };
    let bound = device::gpu_order::bind_after(&device.native, &queue.native, |bind| {
        op(bind);
        Ok(())
    })
    .map_err(|error| error.code())?;
    if bound.is_none() {
        static HELD: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&HELD, || {
            "title tile mapping on a queue held at a wait; it runs unordered against other queues".to_owned()
        });
        op(&queue.native);
    }
    Ok(())
}

fn poison(queue: &Queue, error: HRESULT, detail: &str) {
    let _ = queue.state.placement.error.compare_exchange(HRESULT(0).0, error.0, Ordering::AcqRel, Ordering::Acquire);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let message = format!("Project TuxBox: tile mapping failed {detail} ({:#010x})\n\0", error.0);
        // SAFETY: the message is NUL-terminated and lives until the call returns.
        unsafe { OutputDebugStringA(PCSTR(message.as_ptr())) };
    });
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn update(
    queue: &Queue,
    resource: *mut c_void,
    region_count: u32,
    coordinates: *const D3D12_TILED_RESOURCE_COORDINATE,
    sizes: *const D3D12_TILE_REGION_SIZE,
    heap: *mut c_void,
    range_count: u32,
    range_flags: *const D3D12_TILE_RANGE_FLAGS,
    offsets: *const u32,
    counts: *const u32,
    flags: D3D12_TILE_MAPPING_FLAGS,
) {
    let mut submitted = queue.state.submission.lock().unwrap_or_else(|e| e.into_inner());
    if queue.state.placement.error.load(Ordering::Acquire) < 0 {
        return;
    }
    let owner = parent(&queue.parent);
    let outcome = (|| {
        mapping_flags(flags)?;
        regions(region_count, coordinates, sizes)?;
        ranges(range_count, range_flags, offsets, !heap.is_null())?;
        // SAFETY: `resource` is null or a live guest resource (the proxy contract), and `owner` the queue's
        // device.
        let resource = unsafe { device::resource_proxy(resource, owner) }.ok_or(E_INVALIDARG)?;
        match is_reserved(&resource.native)? {
            true => {}
            false => return Err(E_INVALIDARG),
        }
        let heap = if heap.is_null() {
            None
        } else {
            // SAFETY: `heap` is a live guest heap (the proxy contract), and `owner` the queue's device.
            Some(unsafe { device::memory_heap(heap, owner) }.ok_or(E_INVALIDARG)?)
        };
        // SAFETY: the arrays hold the counts `regions` and `ranges` checked above (the proxy contract), and
        // the resource and heap are live.
        ordered(queue, |on| unsafe {
            on.UpdateTileMappings(
                &resource.native,
                region_count,
                (!coordinates.is_null()).then_some(coordinates),
                (!sizes.is_null()).then_some(sizes),
                heap,
                range_count,
                (!range_flags.is_null()).then_some(range_flags),
                (!offsets.is_null()).then_some(offsets),
                (!counts.is_null()).then_some(counts),
                flags,
            );
        })
    })();
    if let Err(error) = outcome {
        poison(queue, error, "UpdateTileMappings");
        return;
    }
    *submitted = super::page_mapping::QueueActivity::Work;
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn copy(
    queue: &Queue,
    destination: *mut c_void,
    destination_coordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
    source: *mut c_void,
    source_coordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
    size: *const D3D12_TILE_REGION_SIZE,
    flags: D3D12_TILE_MAPPING_FLAGS,
) {
    let mut submitted = queue.state.submission.lock().unwrap_or_else(|e| e.into_inner());
    if queue.state.placement.error.load(Ordering::Acquire) < 0 {
        return;
    }
    let owner = parent(&queue.parent);
    let outcome = (|| {
        mapping_flags(flags)?;
        if destination_coordinate.is_null() || source_coordinate.is_null() || size.is_null() {
            return Err(E_INVALIDARG);
        }
        // SAFETY: `destination` is null or a live guest resource (the proxy contract), and `owner` the
        // queue's device.
        let destination = unsafe { device::resource_proxy(destination, owner) }.ok_or(E_INVALIDARG)?;
        // SAFETY: `source` is null or a live guest resource (the proxy contract), and `owner` the queue's
        // device.
        let source = unsafe { device::resource_proxy(source, owner) }.ok_or(E_INVALIDARG)?;
        if !is_reserved(&destination.native)? || !is_reserved(&source.native)? {
            return Err(E_INVALIDARG);
        }
        // SAFETY: the coordinates and size are non-null (checked above) and valid (the proxy contract), and
        // both resources are live.
        ordered(queue, |on| unsafe {
            on.CopyTileMappings(
                &destination.native,
                destination_coordinate,
                &source.native,
                source_coordinate,
                size,
                flags,
            );
        })
    })();
    if let Err(error) = outcome {
        poison(queue, error, "CopyTileMappings");
        return;
    }
    *submitted = super::page_mapping::QueueActivity::Work;
}

#[cfg(test)]
#[path = "../tests/commands/tiles.rs"]
mod tests;
