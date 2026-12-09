use super::super::budget::Room;
use super::super::residency::{Place, reserve};
use super::super::{Images, Texture};
use super::{Key, Pool};
use crate::device::placement::tests::hardware_device;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
use windows::core::Interface;

const SIDE: u32 = 256;

fn guest_desc(flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIDE.into(),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 9,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x105),
        Flags: flags,
        ..Default::default()
    }
}

/// Guest memory for one texture of `desc`, and its aligned address.
struct Guest(*mut core::ffi::c_void);

impl Guest {
    fn new(desc: &D3D12_RESOURCE_DESC) -> (Self, u64) {
        let plane = super::super::color_plane(desc).expect("a supported layout");
        let memory =
            unsafe { VirtualAlloc(None, plane.size as usize + (1 << 16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!memory.is_null());
        (Self(memory), (memory as u64).next_multiple_of(plane.alignment))
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE) }.unwrap();
    }
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64) -> ID3D12Resource {
    let state =
        if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COPY_DEST };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let mut resource = None;
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }.unwrap();
    resource.unwrap()
}

/// Runs `record` on `queue` after every binding so far, and waits for it.
fn run(device: &ID3D12Device, queue: &ID3D12CommandQueue, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        record(&list);
        list.Close().unwrap();
        crate::device::gpu_order::execute(queue, || queue.ExecuteCommandLists(&[Some(list.cast().unwrap())])).unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        crate::device::gpu_order::queue_signal(queue, &fence, 1).unwrap();
        // A null event makes the call block until the value is reached.
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
    }
}

/// Every mip of `native` as one byte sum each, read through a readback buffer.
fn sums(device: &ID3D12Device, queue: &ID3D12CommandQueue, native: &ID3D12Resource) -> Vec<u64> {
    let desc = unsafe { native.GetDesc() };
    let count = u32::from(desc.MipLevels);
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut total = 0;
    unsafe {
        device.GetCopyableFootprints(&desc, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total))
    };
    let readback = buffer(device, D3D12_HEAP_TYPE_READBACK, total);
    run(device, queue, |list| {
        for (level, footprint) in footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { core::mem::transmute_copy(&readback) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { core::mem::transmute_copy(native) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level as u32 },
            };
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    });
    let mut at = core::ptr::null_mut();
    unsafe { readback.Map(0, None, Some(&mut at)) }.unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(at.cast::<u8>(), total as usize) };
    let sums = footprints
        .iter()
        .map(|footprint| {
            let start = footprint.Offset as usize;
            // The last row of the last mip is not padded to the pitch.
            let length = footprint.Footprint.RowPitch as usize * footprint.Footprint.Height as usize;
            bytes[start..(start + length).min(bytes.len())].iter().map(|&b| u64::from(b)).sum()
        })
        .collect();
    unsafe { readback.Unmap(0, None) };
    sums
}

/// Fill every mip of `native` with 0xa5.
fn fill(device: &ID3D12Device, queue: &ID3D12CommandQueue, native: &ID3D12Resource) {
    let desc = unsafe { native.GetDesc() };
    let count = u32::from(desc.MipLevels);
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut total = 0;
    unsafe {
        device.GetCopyableFootprints(&desc, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total))
    };
    let upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, total);
    let mut at = core::ptr::null_mut();
    unsafe { upload.Map(0, None, Some(&mut at)) }.unwrap();
    unsafe { std::slice::from_raw_parts_mut(at.cast::<u8>(), total as usize) }.fill(0xa5);
    unsafe { upload.Unmap(0, None) };
    run(device, queue, |list| {
        for (level, footprint) in footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { core::mem::transmute_copy(native) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { core::mem::transmute_copy(&upload) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
            };
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    });
}

/// A dropped texture's image goes to the next texture of its description,
/// unmapped: the title placed and dropped streamed textures by the hundred a
/// frame, and destroying their images and views led title draws to read
/// destroyed ones (Xid 13, ProjectScarlett runs 249–254).
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_a_dropped_texture_gives_its_unmapped_image_to_the_next_of_its_description() {
    let Some(device) = hardware_device() else {
        eprintln!("skipped: no hardware adapter");
        return;
    };
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let images = Arc::new(Images::default());
    let desc = guest_desc(D3D12_RESOURCE_FLAG_NONE);
    let (_first_memory, first_address) = Guest::new(&desc);
    let (_second_memory, second_address) = Guest::new(&desc);
    let first = Texture::new(&device, &images, first_address, &desc, None).unwrap();
    assert!(matches!(first.residency.place(), Place::Unbacked(_)), "a reserved image");
    // Give every mip memory and contents, the packed tail included.
    first.residency.need_whole();
    assert!(first.residency.map(&device, &first.native, first.desc.Flags, 0, &mut Room(None)).unwrap());
    fill(&device, &queue, &first.native);
    assert!(sums(&device, &queue, &first.native).iter().all(|&sum| sum != 0));
    // Kept alive here only so that its address cannot name a new image.
    let image = first.native.clone();
    drop(first);

    let second = Texture::new(&device, &images, second_address, &desc, None).unwrap();
    assert_eq!(second.native.as_raw(), image.as_raw(), "the dropped texture's image");
    assert!(matches!(second.residency.place(), Place::Unbacked(_)), "with no memory of its own yet");
    assert_eq!(sums(&device, &queue, &second.native), vec![0; 9], "every tile unmapped, the packed tail too");
    assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
}

/// An image that GPU work can write, or that another texture still shares,
/// is not handed on.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_writable_and_shared_images_are_not_reused() {
    let Some(device) = hardware_device() else {
        eprintln!("skipped: no hardware adapter");
        return;
    };
    let images = Arc::new(Images::default());
    let desc = guest_desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let (_first_memory, first_address) = Guest::new(&desc);
    let (_second_memory, second_address) = Guest::new(&desc);
    let first = Texture::new(&device, &images, first_address, &desc, None).unwrap();
    let image = first.native.clone();
    drop(first);
    let second = Texture::new(&device, &images, second_address, &desc, None).unwrap();
    assert_ne!(second.native.as_raw(), image.as_raw(), "a UAV-capable image");

    let pool = Pool::default();
    let host = D3D12_RESOURCE_DESC {
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        ..guest_desc(D3D12_RESOURCE_FLAG_NONE)
    };
    let Some((_native, residency)) = reserve(&device, &host, None, &pool) else { return };
    let shared = residency.clone();
    assert!(residency.reusable().is_none(), "another texture shares the image");
    drop(shared);
    assert!(residency.reusable().is_some(), "the last holder");
}

/// A full pool destroys the image that has waited longest, not the one just
/// dropped: run 255 read a dropped image destroyed 17 s before (Xid 13).
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_a_full_pool_destroys_its_oldest_image() {
    let Some(device) = hardware_device() else {
        eprintln!("skipped: no hardware adapter");
        return;
    };
    let pool = Pool { limit: 2, batch: 1, ..Pool::default() };
    let dropped = |width: u64| {
        let host = D3D12_RESOURCE_DESC {
            Width: width,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            ..guest_desc(D3D12_RESOURCE_FLAG_NONE)
        };
        let key = Key::of(&host, None).expect("a read-only image");
        let (native, residency) = reserve(&device, &host, None, &Pool::default()).expect("a reserved image");
        let (_, tiles, backing) = residency.reusable().expect("held alone");
        pool.put(key, native, tiles, backing);
        key
    };
    let oldest = dropped(256);
    let taken = dropped(512);
    assert!(pool.take(taken).is_some(), "the newest of its description");
    let older = dropped(1024);
    let newest = dropped(2048);
    assert!(pool.take(newest).is_some(), "the image just dropped is kept");
    assert!(pool.take(older).is_some(), "the next oldest is kept");
    assert!(pool.take(oldest).is_none(), "the oldest is destroyed");
    assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
}
