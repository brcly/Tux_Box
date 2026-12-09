//! Whether the adapter's host-pointer imports leave the OS write watch alone.
//!
//! XMem watches the title's memory for CPU writes with `MEM_WRITE_WATCH`, so
//! that an unwritten placed texture need not be read again. Buffers in the
//! same memory are imported as host pointers. On one kind of host an import
//! pins its pages once, and afterwards the watch reports CPU stores and
//! nothing else. On another every submission takes every imported page for
//! writing, whether its commands use the import or not, so the watch reports
//! them all each time. Only the first kind can keep the CPU write watch on
//! imported pages.
//!
//! The probe imports a watched page, resets its watch and submits a copy that
//! does not touch it. A page the watch then reports was marked by the
//! submission.
use core::ffi::c_void;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, ResetWriteWatch, VIRTUAL_ALLOCATION_TYPE,
    VirtualAlloc, VirtualFree,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, Result};

const BYTES: usize = 65536;
const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
/// A driver that never finishes a 16-byte copy must not hang the title.
const WAIT_MILLISECONDS: u32 = 5000;

/// True only when the probe ran to its end and the import stayed quiet.
pub(super) fn run(device: &ID3D12Device) -> bool {
    // SAFETY: a fresh private allocation of our own.
    let memory = unsafe { VirtualAlloc(None, BYTES, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
    if memory.is_null() {
        return false;
    }
    let mut abandoned = false;
    let quiet = probe(device, memory, &mut abandoned).unwrap_or(false);
    // A copy that may still be running keeps its heap, and the heap its memory.
    if !abandoned {
        // SAFETY: the import is released and nothing else knows the address.
        let _ = unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }
    quiet
}

fn written(memory: *mut c_void) -> Option<usize> {
    let mut pages = [core::ptr::null_mut(); BYTES / 4096];
    let (mut count, mut granularity) = (pages.len(), 0u32);
    // SAFETY: `pages` has `count` slots; no reset flag, so nothing changes.
    let status =
        unsafe { GetWriteWatch(0, memory, BYTES, Some(pages.as_mut_ptr()), Some(&mut count), Some(&mut granularity)) };
    (status == 0).then_some(count)
}

fn buffer() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
    let properties = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: a plain 16-byte buffer.
    unsafe {
        device.CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &buffer(), state, None, &mut resource)?
    };
    resource.ok_or_else(|| windows::Win32::Foundation::E_POINTER.into())
}

fn probe(device: &ID3D12Device, memory: *mut c_void, abandoned: &mut bool) -> Result<bool> {
    // Written once, as a page of the title's is before it is imported.
    // SAFETY: the allocation is ours and BYTES long.
    unsafe { core::ptr::write_bytes(memory.cast::<u8>(), 0x11, BYTES) };
    let host: ID3D12Device3 = device.cast()?;
    // SAFETY: the memory stays allocated while the heap can be used.
    let Ok(heap) = (unsafe { host.OpenExistingHeapFromAddress::<ID3D12Heap>(memory) }) else {
        return Ok(false);
    };
    let source = committed(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let target = committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)?;
    let kind = D3D12_COMMAND_LIST_TYPE_COPY;
    // SAFETY: a private copy queue, allocator, list and fence on a live device.
    let (queue, allocator, list, fence) = unsafe {
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        (queue, allocator, list, fence)
    };
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: this holds the only copy of the handle.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
    // SAFETY: an unnamed manual-reset event.
    let event = Event(unsafe { CreateEventW(None, true, false, None)? });
    // SAFETY: both buffers hold 16 bytes, and neither is in the import.
    let commands = unsafe {
        fence.SetEventOnCompletion(1, event.0)?;
        list.CopyBufferRegion(&target, 0, &source, 0, 16);
        list.Close()?;
        list.cast::<ID3D12CommandList>()?
    };
    // SAFETY: the allocation is watched and ours.
    if unsafe { ResetWriteWatch(memory, BYTES) } != 0 || written(memory) != Some(0) {
        return Ok(false);
    }
    // SAFETY: the list is closed and its resources are held here.
    let finished = unsafe {
        crate::device::gpu_order::execute(&queue, || queue.ExecuteCommandLists(&[Some(commands)])).is_ok()
            && crate::device::gpu_order::queue_signal(&queue, &fence, 1).is_ok()
            && WaitForSingleObject(event.0, WAIT_MILLISECONDS) == WAIT_OBJECT_0
    };
    if !finished {
        *abandoned = true;
        core::mem::forget((heap, source, target, queue, allocator, list, fence, event));
        return Ok(false);
    }
    let quiet = written(memory) == Some(0);
    // A CPU store must still be reported, or the watch says nothing at all.
    // SAFETY: inside the allocation.
    unsafe { memory.cast::<u8>().add(5 * 4096).write_volatile(1) };
    Ok(quiet && written(memory) == Some(1))
}
