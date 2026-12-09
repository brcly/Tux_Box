//! New page buffers bind their tiles without a CPU wait (`TileBinds`).
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

fn test_device() -> Option<ID3D12Device> {
    let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
    let mut device: Option<ID3D12Device> = None;
    let mut index = 0;
    while device.is_none()
        && let Ok(adapter) = unsafe { factory.EnumAdapters1(index) }
    {
        index += 1;
        if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 == 0) {
            let _ = unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) };
        }
    }
    device
}

struct Shared<T>(T);
// SAFETY: D3D12 devices and resources are free-threaded.
unsafe impl<T> Send for Shared<T> {}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_new_buffers_tile_bindings_leave_the_wait_to_the_queue_that_uses_them() {
    let Some(device) = test_device() else { return };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 65536,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }.unwrap();
    // A queue is busy until the test lets it go, and the binding waits for
    // it. The wait is not the order's to see, so the queue's work looks like
    // it will finish on its own.
    let busy: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    unsafe { busy.Wait(&gate, 1) }.unwrap();
    crate::device::gpu_order::execute(&busy, || ()).unwrap();
    let shared = std::sync::Arc::new(Shared((device, super::super::TileBinds::default(), buffer.unwrap())));
    let (done, returned) = std::sync::mpsc::channel();
    let worker = {
        let shared = std::sync::Arc::clone(&shared);
        std::thread::spawn(move || {
            let (device, binds, buffer) = &shared.0;
            let _ = done.send(super::super::bind_new_tiles(device, binds, buffer, &[(0, None)]).is_ok());
        })
    };
    // A title render thread binds a page buffer for each new address view.
    // Waiting here for the queue stalled it, and every thread behind its lock.
    let bound = returned.recv_timeout(std::time::Duration::from_secs(5));
    unsafe { gate.Signal(1) }.unwrap();
    worker.join().unwrap();
    assert_eq!(bound, Ok(true), "binding a new buffer's tiles waited for the busy queue");
    let (_, binds, _) = &shared.0;
    let (fence, value) = binds.0.lock().unwrap().clone().expect("a noted binding");
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    unsafe { fence.SetEventOnCompletion(value, event) }.unwrap();
    unsafe { WaitForSingleObject(event, 5000) };
    unsafe { CloseHandle(event) }.unwrap();
    assert!(unsafe { fence.GetCompletedValue() } >= value, "the noted binding never finished");
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_queue_ordered_after_tile_bindings_runs_only_once_they_are_done() {
    let Some(device) = test_device() else { return };
    let bound: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let binds = super::super::TileBinds::default();
    binds.note(&bound, 1);
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let after: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    assert!(binds.order(&queue).unwrap());
    unsafe { queue.Signal(&after, 1) }.unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert_eq!(unsafe { after.GetCompletedValue() }, 0, "the queue ran before the bindings were done");
    unsafe { bound.Signal(1) }.unwrap();
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    unsafe { after.SetEventOnCompletion(1, event) }.unwrap();
    unsafe { WaitForSingleObject(event, 5000) };
    unsafe { CloseHandle(event) }.unwrap();
    assert_eq!(unsafe { after.GetCompletedValue() }, 1);
    // Bindings that are done hold nothing.
    assert!(!binds.order(&queue).unwrap());
}
