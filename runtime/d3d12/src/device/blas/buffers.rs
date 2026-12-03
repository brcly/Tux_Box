//! Scratch, instance and upload buffers the builds use.

use super::{guest, lock, rebuild};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Result};

/// Device-local scratch of `bytes` for a build whose own scratch the host
/// cannot reach.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn private_scratch(owner: &IUnknown, bytes: u64) -> Result<ID3D12Resource> {
    rebuild::buffer(
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest`
        // requires.
        &unsafe { guest(owner) }.native,
        bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
}

/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn instance_buffer(owner: &IUnknown, bytes: u64) -> Result<ID3D12Resource> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    rebuild::upload_buffer(&unsafe { guest(owner) }.native, bytes)
}

/// An upload buffer holding `data`: geometry the CPU decoded from a format
/// the host cannot build from.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn geometry_upload(owner: &IUnknown, data: &[u8]) -> Result<ID3D12Resource> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let buffer = rebuild::upload_buffer(&unsafe { guest(owner) }.native, data.len() as u64)?;
    let mut mapped = core::ptr::null_mut();
    // SAFETY: `buffer` is a live buffer; mapping subresource 0 only writes the CPU address to `mapped`.
    unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))? };
    // SAFETY: the mapping spans at least `data.len()` bytes.
    unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len()) };
    // SAFETY: `buffer` was mapped above; this ends that mapping.
    unsafe { buffer.Unmap(0, None) };
    Ok(buffer)
}

/// Write `data` at the start of an upload buffer at least that large.
pub(crate) fn fill_upload(buffer: &ID3D12Resource, data: &[u8]) -> Result<()> {
    // SAFETY: `buffer` is a live resource; the call only reads its description.
    if unsafe { buffer.GetDesc() }.Width < data.len() as u64 {
        return Err(E_INVALIDARG.into());
    }
    let mut mapped = core::ptr::null_mut();
    // SAFETY: `buffer` is a live buffer; mapping subresource 0 only writes the CPU address to `mapped`.
    unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))? };
    // SAFETY: the mapping spans at least `data.len()` bytes.
    unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len()) };
    // SAFETY: `buffer` was mapped above; this ends that mapping.
    unsafe { buffer.Unmap(0, None) };
    Ok(())
}

/// Scratch space for a build whose title gives none.
///
/// # Safety
/// The owner must identify the controlling guest device.
pub(crate) unsafe fn scratch_buffer(owner: &IUnknown, bytes: u64) -> Result<ID3D12Resource> {
    rebuild::buffer(
        // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest`
        // requires.
        &unsafe { guest(owner) }.native,
        bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
}

/// Empty TLASes still need a valid root SRV; no ray can index an instance.
/// Committed upload memory starts zeroed and is read-only to every list.
///
/// # Safety
/// The owner must be the live controlling guest device.
pub(crate) unsafe fn empty_instance_buffer(owner: &IUnknown) -> Result<ID3D12Resource> {
    // SAFETY: `owner` is the controlling unknown of a live guest device (`# Safety`), as `guest` requires.
    let device = unsafe { guest(owner) };
    let mut empty = lock(&device.state.blas.empty_instances);
    if let Some(buffer) = empty.as_ref() {
        return Ok(buffer.clone());
    }
    let bytes = size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64;
    let buffer = rebuild::upload_buffer(&device.native, bytes)?;
    *empty = Some(buffer.clone());
    Ok(buffer)
}
