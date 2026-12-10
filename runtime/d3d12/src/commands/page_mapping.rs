//! Queue-ordered changes to the Series GPU page table. CPU aliases continue
//! to be owned by XMem and are independent of these operations.
use super::{Queue, parent};
use crate::device::Device;
use core::{ptr, slice};
use std::sync::atomic::Ordering;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HRESULT, Result};

mod buffers;
mod companion;
mod order;
mod pending;
pub(super) use order::{QueueActivity, checkpoint, guest_gate_open, note_guest_gate};
mod page_windows;
mod pins;
mod ranges;
mod reset;
mod retirement;
pub(crate) mod texture;
pub(crate) use buffers::{
    BufferMapping, Buffers, FixedPlacement, PendingBindings, TextureBacking, generations, update_tiles,
    vram_before_release,
};
pub(crate) use pins::{GPU_APERTURE, ImportPin, retire_from_xmem};
pub(crate) use reset::reset_from_xmem;
pub(super) use retirement::Retirement;
pub(crate) use texture::TexturePages;

const PAGE: u64 = 65536;
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PageRange {
    kind: u32,
    source: u32,
    count: u32,
}

#[repr(C)]
pub(super) struct Batch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}
const _: () = assert!(size_of::<PageRange>() == 12 && size_of::<Batch>() == 24);

struct Mapping {
    destination: u64,
    end: u64,
    ranges: Vec<ranges::TileRange>,
}

/// # Safety
///
/// Each input batch describes a readable array of its stated number of ranges.
unsafe fn submit(queue: &Queue, batches: &[Batch], source: u64, pages: u32, flags: u32) -> Result<()> {
    if !matches!(queue.state.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COPY) {
        return Err(E_NOTIMPL.into());
    }
    let size = ranges::PageSize::from_flags(flags)?;
    let pages = size.pool_pages(source, pages)?;
    let mut mappings = Vec::new();
    mappings.try_reserve_exact(batches.len()).map_err(|_| E_OUTOFMEMORY)?;
    for batch in batches {
        let ranges = if batch.count == 0 {
            &[]
        } else {
            if batch.ranges.is_null() {
                return Err(E_INVALIDARG.into());
            }
            // SAFETY: the non-null array holds count input records for the call.
            unsafe { slice::from_raw_parts(batch.ranges, batch.count as usize) }
        };
        let (ranges, end) = size.plan(batch.destination, ranges, source, pages)?;
        if end != batch.destination {
            mappings.push(Mapping { destination: batch.destination, end, ranges });
        }
    }
    let mut submitted = queue.state.submission.lock().unwrap_or_else(|e| e.into_inner());
    HRESULT(queue.state.placement.error.load(Ordering::Acquire)).ok()?;
    // SAFETY: the queue retains its controlling guest device in parent (commands module contract).
    let device = unsafe { parent(&queue.parent).cast::<Device>().as_ref() }.ok_or(E_INVALIDARG)?;
    if !mappings.is_empty() && !crate::device::supports_gpu_tiles(device) {
        return Err(E_NOTIMPL.into());
    }
    // Textures ahead of the pages under these addresses land before the
    // pages change.
    let ranges: Vec<_> = mappings.iter().map(|m| m.destination..m.end).collect();
    crate::device::placement::publish_before_remap(device, &queue.native, &queue.state.placement, &ranges)?;
    let hazard = if flags & 1 == 0 { D3D12_TILE_MAPPING_FLAG_NONE } else { D3D12_TILE_MAPPING_FLAG_NO_HAZARD };
    device.state.gpu_mappings.apply(device, queue, &mappings, source, pages, hazard, &mut submitted)?;
    Ok(())
}

fn status(result: Result<()>) -> HRESULT {
    result.map_or_else(|error| error.code(), |()| S_OK)
}

/// # Safety
///
/// The proxy contract. The range array is readable for count entries.
pub(super) unsafe extern "system" fn copy(
    queue: &Queue,
    destination: u64,
    count: u32,
    ranges: *const PageRange,
    source: u64,
    pages: u32,
    flags: u32,
) -> HRESULT {
    let batch = Batch { destination, count, ranges };
    // SAFETY: the caller supplied the range array under the slot contract.
    status(unsafe { submit(queue, slice::from_ref(&batch), source, pages, flags) })
}

/// # Safety
///
/// The proxy contract.
pub(super) unsafe extern "system" fn clear(queue: &Queue, destination: u64, pages: u32, flags: u32) -> HRESULT {
    if pages == 0 {
        return E_INVALIDARG;
    }
    let range = PageRange { kind: 2, source: 0, count: pages };
    // SAFETY: the one range is a live local for the call.
    unsafe { copy(queue, destination, 1, ptr::from_ref(&range), 0, 0, flags) }
}

/// # Safety
///
/// The proxy contract. Batches and their range arrays are readable for their stated counts.
pub(super) unsafe extern "system" fn copy_batch(
    queue: &Queue,
    count: u32,
    batches: *const Batch,
    source: u64,
    pages: u32,
    flags: u32,
) -> HRESULT {
    if count == 0 || batches.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the non-null batch array and nested range arrays satisfy the slot contract.
    status(unsafe { submit(queue, slice::from_raw_parts(batches, count as usize), source, pages, flags) })
}
