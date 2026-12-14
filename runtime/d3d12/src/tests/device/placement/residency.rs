use super::super::budget::{Meter, Room};
use super::{Place, Region, card_charge, parse, regions, reserve};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

#[test]
fn reserved_images_are_the_default() {
    assert!(parse(None));
    assert!(parse(Some("1")));
    assert!(parse(Some("")));
}

#[test]
fn zero_keeps_every_placed_image_committed() {
    for value in ["0", " 0 ", "off", "false", "no"] {
        assert!(!parse(Some(value)), "{value:?}");
    }
}

const SIDE: u32 = 2048;
const BYTES: u64 = SIDE as u64 * SIDE as u64 * 4;
const IMAGES: usize = 16;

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

#[test]
#[cfg_attr(miri, ignore = "creates a native D3D12 image")]
fn queued_texture_keeps_its_backing_without_an_extra_native_reference() {
    use super::super::{
        Images, Texture, ahead, color_plane,
        queue_copies::{Deferral, Gates, QueueScratch, QueuedCopies},
    };
    use std::sync::Arc;
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    let Some(device) = hardware_device() else { return };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x105),
        ..Default::default()
    };
    let plane = color_plane(&desc).unwrap();
    let mem = unsafe {
        VirtualAlloc(None, (plane.size + plane.alignment) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
    };
    assert!(!mem.is_null());
    let images = Arc::new(Images::default());
    let address = (mem as u64).next_multiple_of(plane.alignment);
    let texture = Texture::new(&device, &images, address, &desc, None).unwrap();
    let weak = Arc::downgrade(&texture);
    // Stand in for the mapped pieces. No copy is needed for an already current read.
    let mut old = std::sync::Weak::new();
    if let super::Residency::Reserved { backing, .. } = &texture.residency {
        let pieces = Arc::new(Vec::new());
        old = Arc::downgrade(&pieces);
        *super::lock(backing) = Some(super::Backing { heaps: pieces, first: 0, tiles: 0, system: false, pages: None });
    }
    // SAFETY: the borrowed image is live and the two calls balance each other.
    let references = |image: &ID3D12Resource| unsafe {
        let unknown = &image.vtable().base__.base__.base__.base__;
        (unknown.AddRef)(image.as_raw());
        (unknown.Release)(image.as_raw())
    };
    let before = references(&texture.native);
    let mut current = ahead::Keys::default();
    current.insert(ahead::key(&texture));
    let reads: Arc<[Arc<Texture>]> = Arc::from([texture.clone()]);
    let record = || {
        QueuedCopies::record(
            &device,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &QueueScratch::default(),
            &reads,
            &[],
            &Gates::default(),
            None,
            &Deferral { publish: &[], current: &current, defer: true, arrival: None },
            &mut crate::submit_profile::Tally::default(),
        )
        .unwrap()
    };
    let copies = record();
    let regather = record();
    assert_eq!(Arc::strong_count(&reads), 3, "each recording should retain the same batch");
    assert_eq!(Arc::strong_count(&texture), 2, "the recordings duplicated the batch's texture references");
    drop(reads);
    drop(regather);
    assert_eq!(references(&texture.native), before, "the queued texture already owns the native image");
    if let super::Residency::Reserved { backing, .. } = &texture.residency {
        super::lock(backing).take();
        assert!(old.upgrade().is_some(), "queued work still needs the original tiles");
    }
    drop(texture);
    assert!(weak.upgrade().is_some());
    drop(copies);
    assert!(weak.upgrade().is_none());
    assert!(old.upgrade().is_none());
    unsafe { VirtualFree(mem, 0, MEM_RELEASE) }.unwrap();
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut resource = None;
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }.unwrap();
    resource.unwrap()
}

/// Copy `source` to `destination` on `queue` and wait for it.
fn copy(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    destination: &D3D12_TEXTURE_COPY_LOCATION,
    source: &D3D12_TEXTURE_COPY_LOCATION,
) {
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.CopyTextureRegion(destination, 0, 0, 0, source, None);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        wait(device, queue);
    }
}

fn wait(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    unsafe {
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        // As every queue does, this one waits for the bindings made before.
        crate::device::gpu_order::queue_signal(queue, &fence, 1).unwrap();
        // A null event makes the call block until the value is reached.
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_images_without_room_use_system_memory_and_keep_their_contents() {
    let Some(device) = hardware_device() else { return };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIDE.into(),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        ..Default::default()
    };
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let images: Vec<_> = (0..IMAGES).filter_map(|_| reserve(&device, &desc, None, &Default::default())).collect();
    if images.len() != IMAGES {
        return; // No reserved images on this adapter.
    }
    let meter = Meter::new(&device);
    let usage = |group| meter.segment(group).expect("the adapter reports its memory").CurrentUsage;
    let before = (usage(DXGI_MEMORY_SEGMENT_GROUP_LOCAL), usage(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL));
    let mut room = Room(Some(0));
    for (native, residency) in &images {
        assert!(residency.map(&device, native, desc.Flags, 0, &mut room).unwrap());
        assert!(matches!(residency.place(), Place::System(bytes) if bytes >= BYTES));
    }
    wait(&device, &queue);
    let card = usage(DXGI_MEMORY_SEGMENT_GROUP_LOCAL).saturating_sub(before.0);
    let system = usage(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).saturating_sub(before.1);
    let total = BYTES * IMAGES as u64;
    println!("{total} bytes of images: card +{card}, system +{system}");
    assert!(card < total / 4, "card +{card}");

    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    let pattern = |i: usize| (i.wrapping_mul(31) ^ (i >> 11)) as u8;
    let mut mapped = core::ptr::null_mut();
    unsafe { upload.Map(0, None, Some(&mut mapped)) }.unwrap();
    for i in 0..BYTES as usize {
        unsafe { mapped.cast::<u8>().add(i).write(pattern(i)) };
    }
    unsafe { upload.Unmap(0, None) };
    let linear = |resource: &ID3D12Resource| {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        unsafe { device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, None) };
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { core::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        }
    };
    let image = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { core::mem::transmute_copy(&images[0].0) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    copy(&device, &queue, &image, &linear(&upload));
    copy(&device, &queue, &linear(&readback), &image);
    unsafe { readback.Map(0, None, Some(&mut mapped)) }.unwrap();
    let read = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES as usize) };
    assert!(read.iter().enumerate().all(|(i, &b)| b == pattern(i)));
    unsafe { readback.Unmap(0, None) };
}

#[test]
fn a_later_mapping_covers_only_the_mips_still_missing() {
    let standard = [(4, 4, 1), (2, 2, 1), (1, 1, 1)];
    let boxed = |subresource: u32| {
        let shape = standard[subresource as usize];
        Region { subresource, tiles: u32::from(shape.1) * shape.0, shape: Some(shape) }
    };
    let tail = Region { subresource: 3, tiles: 1, shape: None };
    assert_eq!(regions(&standard, 1, 2, None), [boxed(2), tail]);
    assert_eq!(regions(&standard, 1, 0, Some(2)), [boxed(0), boxed(1)]);
    assert_eq!(regions(&standard, 1, 7, None), [Region { subresource: 3, tiles: 1, shape: None }]);
    assert_eq!(regions(&standard, 0, 3, None), []);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_an_image_holds_its_small_mips_and_grows_to_the_whole_chain() {
    let Some(device) = hardware_device() else { return };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIDE.into(),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 12,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        ..Default::default()
    };
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let Some((native, residency)) = reserve(&device, &desc, None, &Default::default()) else { return };
    let Place::Unbacked(total) = residency.place() else { panic!("not reserved") };
    let mut room = Room(None);
    assert!(residency.map(&device, &native, desc.Flags, 2, &mut room).unwrap());
    wait(&device, &queue);
    assert_eq!(residency.first(), 2);
    // The two largest mips are all but a sixteenth of the chain.
    assert!(residency.left_out() > total / 2, "{} of {total}", residency.left_out());
    assert!(!residency.map(&device, &native, desc.Flags, 2, &mut room).unwrap());

    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut mapped = core::ptr::null_mut();
    unsafe { upload.Map(0, None, Some(&mut mapped)) }.unwrap();
    for i in 0..BYTES as usize {
        unsafe { mapped.cast::<u8>().add(i).write((i % 251) as u8 + 1) };
    }
    unsafe { upload.Unmap(0, None) };
    // Copy a mip in, and read it back as a sum of its bytes.
    let location = |resource: &ID3D12Resource, level: u32| {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        unsafe { device.GetCopyableFootprints(&desc, level, 1, 0, Some(&mut footprint), None, None, None) };
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { core::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        }
    };
    let subresource = |level: u32| D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { core::mem::transmute_copy(&native) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
    };
    let write = |level| copy(&device, &queue, &subresource(level), &location(&upload, level));
    let matches = |level: u32| {
        let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        copy(&device, &queue, &location(&readback, level), &subresource(level));
        let side = (SIDE >> level) as usize;
        let pitch = (side * 4).next_multiple_of(256);
        let mut at = core::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut at)) }.unwrap();
        let read = unsafe { std::slice::from_raw_parts(at.cast::<u8>(), pitch * side) };
        let same = (0..side).all(|y| (y * pitch..y * pitch + side * 4).all(|i| read[i] == (i % 251) as u8 + 1));
        unsafe { readback.Unmap(0, None) };
        same
    };
    write(2);
    assert!(matches(2));

    residency.need_whole();
    assert!(residency.map(&device, &native, desc.Flags, 2, &mut room).unwrap());
    wait(&device, &queue);
    assert_eq!((residency.first(), residency.left_out()), (0, 0));
    write(0);
    assert!(matches(0));
    assert!(matches(2), "growing kept the small mip");
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_residency_generation_check_skips_unchanged_and_rechecks_after_advance_or_need_whole() {
    let Some(device) = hardware_device() else { return };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIDE.into(),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 12,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        ..Default::default()
    };
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let Some((native, residency)) = reserve(&device, &desc, None, &Default::default()) else { return };
    assert!(residency.needs_check(0), "unbacked reserved image needs check");

    let mut room = Room(None);
    assert!(residency.map(&device, &native, desc.Flags, 2, &mut room).unwrap());
    wait(&device, &queue);
    assert!(residency.needs_check(0), "partially mapped image checks until generation marked");
    residency.mark_checked(0);
    assert!(!residency.needs_check(0), "same generation is skipped without images lock");
    assert!(residency.needs_check(1), "new images generation forces recheck");

    residency.mark_checked(1);
    assert!(!residency.needs_check(1));
    residency.need_whole();
    assert!(residency.needs_check(1), "need_whole forces check regardless of generation");
}

/// Free tiles in the card pool are card memory already held, so a small image
/// takes them even with no room left (run 378: 2.9 GiB of them sat free while
/// 4.3 GiB of images went to system memory).
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_a_small_image_without_room_takes_card_tiles_the_pool_already_holds() {
    let Some(device) = hardware_device() else { return };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let (Some((first, held)), Some((second, small))) =
        (reserve(&device, &desc, None, &Default::default()), reserve(&device, &desc, None, &Default::default()))
    else {
        return; // No reserved images on this adapter.
    };
    // Four tiles from a pool heap of 512 leave the rest of it free.
    assert!(held.map(&device, &first, desc.Flags, 0, &mut Room(None)).unwrap());
    assert!(matches!(held.place(), Place::Card(_)));
    assert!(small.map(&device, &second, desc.Flags, 0, &mut Room(Some(0))).unwrap());
    assert!(matches!(small.place(), Place::Card(_)), "{:?}", small.place());
}

/// A small image the card pool has no free tiles for makes a new pool heap,
/// and the tiles it leaves free are taken later without a charge. Charging
/// only the image let one batch take sixteen times its room (run 387: 37 pool
/// heaps in 5 s with under 500 MiB of room, until the card was full).
#[test]
fn a_pooled_image_that_needs_a_new_pool_heap_charges_the_whole_heap() {
    let heap = u64::from(super::super::tile_pool::HEAP_TILES) * super::TILE;
    assert_eq!(card_charge(4, true), heap);
    assert_eq!(card_charge(4, false), 4 * super::TILE);
    assert_eq!(card_charge(600, false), 600 * super::TILE);
    // With room for the image but not for a pool heap, it goes to system memory.
    assert!(Room(Some(heap - 1)).spill(card_charge(4, true), D3D12_RESOURCE_FLAG_NONE));
}
