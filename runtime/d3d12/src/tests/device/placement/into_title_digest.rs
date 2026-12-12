use super::*;
use crate::device::placement::digest::Digest;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

fn hardware_device() -> Option<ID3D12Device> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut index = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 != 0) {
            continue;
        }
        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok() {
            return device;
        }
    }
    None
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let state = match kind {
        D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
        _ => D3D12_RESOURCE_STATE_COMMON,
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let mut out: Option<ID3D12Resource> = None;
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.unwrap();
    out.unwrap()
}

/// What the GPU digests equals the CPU's digest, at offsets and lengths
/// that end inside a word, a block and a chunk.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn the_gpu_digest_of_a_mip_equals_the_cpus() {
    let Some(device) = hardware_device() else { return };
    let kernel = Kernel::new(&device).unwrap_or_else(|error| panic!("the digest kernel: {error}"));
    let size = (1 << 20) + 8192u64;
    let data: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let cases: [(u64, u64); 9] =
        [(0, 1), (4, 3), (0, 31), (256, 32), (8, 4096), (4, 4097), (0, 3 * 4096 + 13), (4096, 1 << 20), (12, 1 << 20)];
    let lanes: u64 = cases.iter().map(|(_, bytes)| lanes_bytes(*bytes)).sum();
    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_FLAG_NONE);
    let source = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_FLAG_NONE);
    let output = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, lanes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, lanes, D3D12_RESOURCE_FLAG_NONE);
    let mut mapped = core::ptr::null_mut();
    unsafe {
        upload.Map(0, None, Some(&mut mapped)).unwrap();
        core::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
        upload.Unmap(0, None);
    }
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }) }.unwrap();
    let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(kind) }.unwrap();
    let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, kind, &allocator, None) }.unwrap();
    let transition = |resource: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { core::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe {
        list.CopyBufferRegion(&source, 0, &upload, 0, size);
        list.ResourceBarrier(&[
            transition(&source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
    }
    let mut at = 0;
    for (offset, bytes) in cases {
        assert!(fits(offset, bytes));
        kernel.record(&list, &source, offset, bytes, &output, at);
        at += lanes_bytes(bytes);
    }
    unsafe {
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &output, 0, lanes);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        WaitForSingleObject(event, INFINITE);
        readback.Map(0, None, Some(&mut mapped)).unwrap();
    }
    let words = unsafe { core::slice::from_raw_parts(mapped.cast::<u64>(), (lanes / 8) as usize) };
    let mut at = 0;
    for (offset, bytes) in cases {
        let count = (lanes_bytes(bytes) / 8) as usize;
        let chunks: Vec<[u64; 4]> = words[at..at + count].as_chunks::<4>().0.to_vec();
        at += count;
        let cpu = Digest::of(&data[offset as usize..(offset + bytes) as usize]);
        assert_eq!(Digest::from_chunks(&chunks, bytes as usize), cpu, "{bytes} bytes at {offset}");
    }
    unsafe { readback.Unmap(0, None) };
}

#[test]
fn the_kernel_takes_word_aligned_mips_within_its_reach() {
    assert!(fits(0, 1) && fits(4, 4097));
    assert!(!fits(2, 64), "an offset inside a word");
    assert!(!fits(u64::from(u32::MAX) - 8, 64), "past a 32-bit offset");
    assert_eq!(lanes_bytes(0), 0);
    assert_eq!(lanes_bytes(1), LANES);
    assert_eq!(lanes_bytes(4096), LANES);
    assert_eq!(lanes_bytes(4097), 2 * LANES);
}
