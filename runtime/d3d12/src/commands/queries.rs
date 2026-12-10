//! Xbox graphics-list query slots 28–30 and queue clock slots 16–17.
use super::{List, Queue, Recording, parent, recording};
use crate::device::{queries::range, resource_proxy};
use core::ffi::c_void;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HRESULT, Interface};

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn query<const BEGIN: bool>(
    list: &List,
    object: *mut c_void,
    kind: D3D12_QUERY_TYPE,
    index: u32,
) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    // SAFETY: `object` is null or a live guest query heap (the proxy contract), and the device is the list's
    // device (commands module docs).
    let heap = unsafe { range(object, parent(&list.parent), kind, index, 1) };
    let Some((heap, _)) = heap else {
        state.error = E_INVALIDARG;
        return;
    };
    if BEGIN {
        if kind == D3D12_QUERY_TYPE_TIMESTAMP {
            state.error = E_INVALIDARG;
            return;
        }
        state.active_queries = state.active_queries.saturating_add(1);
        // SAFETY: `heap` is a live native query heap, and the list's native list is open.
        unsafe { state.native().BeginQuery(heap, kind, index) };
    } else {
        if kind != D3D12_QUERY_TYPE_TIMESTAMP {
            state.active_queries = state.active_queries.saturating_sub(1);
        }
        // SAFETY: `heap` is a live native query heap, and the list's native list is open.
        unsafe { state.native().EndQuery(heap, kind, index) };
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn resolve(
    list: &List,
    object: *mut c_void,
    kind: D3D12_QUERY_TYPE,
    start: u32,
    count: u32,
    destination: *mut c_void,
    offset: u64,
) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    let owner = parent(&list.parent);
    // SAFETY: `object` is null or a live guest query heap (the proxy contract), and `owner` the list's device
    // (commands module docs).
    let heap = unsafe { range(object, owner, kind, start, count) };
    // SAFETY: `destination` is null or a live guest resource (the proxy contract), and `owner` the list's
    // device (commands module docs).
    let dst = unsafe { resource_proxy(destination, owner) };
    let (Some((heap, stride)), Some(dst)) = (heap, dst) else {
        state.error = E_INVALIDARG;
        return;
    };
    let guest_offset = offset;
    let bytes = u64::from(count) * stride;
    let Some(offset) = super::compute::buffer_offset(dst, offset, bytes) else {
        state.error = E_INVALIDARG;
        return;
    };
    if !offset.is_multiple_of(8) {
        state.error = E_INVALIDARG;
        return;
    }
    if let Some(base) = dst.state.guest_address() {
        // The title's CPU reads query results in host memory.
        crate::device::vram_tiles::claim_guest(base.saturating_add(guest_offset), bytes);
        state.record_write(base.saturating_add(guest_offset), bytes);
    } else {
        state.record_unknown_write();
    }
    // SAFETY: `heap` and the destination are live native objects, and the list's native list is open.
    unsafe { state.native().ResolveQueryData(heap, kind, start, count, &dst.native, offset) };
}

// A Series timestamp packet writes the queue clock directly to title memory.
// Desktop D3D12 exposes the same clock through a timestamp query and resolve.
pub(super) fn timestamp(list: &List, state: &mut Recording, address: u64) -> windows::core::Result<()> {
    const SLOTS: u32 = 256;
    // SAFETY: `parent(&list.parent)` is the list's device (commands module docs).
    let (resource, gpu) = unsafe { crate::device::command_buffer_address(parent(&list.parent), address, 8)? };
    let resource = resource.ok_or(E_INVALIDARG)?;
    // SAFETY: `resource` is a live buffer; the call only reads its address.
    let offset = gpu.checked_sub(unsafe { resource.GetGPUVirtualAddress() }).ok_or(E_INVALIDARG)?;
    super::raytracing::retain(state, &[&resource])?;
    if state.timestamp_page.as_ref().is_none_or(|(_, next)| *next >= SLOTS) {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the list's native list is live, and `device` a local `Option` the call fills.
        unsafe { state.native().GetDevice(&mut device)? };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: the description is a local, and `heap` a local `Option` the call fills.
        unsafe {
            device.ok_or(E_INVALIDARG)?.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: SLOTS, NodeMask: 0 },
                &mut heap,
            )?
        };
        let heap = heap.ok_or(E_INVALIDARG)?;
        let mut keep = state.resources.lock().unwrap_or_else(|e| e.into_inner());
        keep.try_reserve(1).map_err(|_| windows::Win32::Foundation::E_OUTOFMEMORY)?;
        keep.push(heap.clone().into());
        drop(keep);
        state.timestamp_page = Some((heap, 0));
    }
    let (heap, index) = {
        let (heap, next) = state.timestamp_page.as_mut().expect("timestamp page set above");
        let index = *next;
        *next += 1;
        (heap.clone(), index)
    };
    // The title's CPU reads timestamps in host memory.
    crate::device::vram_tiles::claim_guest(address, 8);
    state.record_write(address, 8);
    super::memory_wait::trace_write("timestamp", address, 8, 0);
    // SAFETY: `heap` is this list's live timestamp heap and `resource` the buffer retained above, and the
    // native list is open.
    unsafe {
        state.native().EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, index);
        state.native().ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, index, 1, &resource, offset);
    }
    Ok(())
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn frequency(queue: &Queue, hz: *mut u64) -> HRESULT {
    if hz.is_null() {
        return E_INVALIDARG;
    }
    let host = &queue.native;
    // SAFETY: `hz` is non-null (checked above) and writable (the proxy contract), and `host` is the queue's
    // live native queue.
    unsafe { (host.vtable().GetTimestampFrequency)(host.as_raw(), hz) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn calibrate(queue: &Queue, gpu: *mut u64, cpu: *mut u64) -> HRESULT {
    if gpu.is_null() || cpu.is_null() {
        return E_INVALIDARG;
    }
    let host = &queue.native;
    // SAFETY: `gpu` and `cpu` are non-null (checked above) and writable (the proxy contract), and `host` is
    // the queue's live native queue.
    unsafe { (host.vtable().GetClockCalibration)(host.as_raw(), gpu, cpu) }
}
