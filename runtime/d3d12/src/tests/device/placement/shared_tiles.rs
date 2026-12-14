use super::super::budget::Room;
use super::super::residency::{heap, reserve, tiling};
use super::super::tile_pool;
use super::{Run, Slot, Store, coordinate, map, runs, slots};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

#[test]
fn each_tile_takes_the_page_under_its_bytes_and_the_rest_are_private() {
    let pages = [Some(0x10000), None, Some(0x30000)];
    assert_eq!(
        slots(5, &pages),
        [Slot::Page(0x10000), Slot::Private, Slot::Page(0x30000), Slot::Private, Slot::Private]
    );
}

#[test]
fn tiles_are_numbered_row_by_row_through_each_mip_then_the_packed_tail() {
    let standard = [(4, 2, 1), (2, 1, 1)];
    let at = |tile| coordinate(&standard, 3, tile).map(|c| (c.Subresource, c.X, c.Y, c.Z));
    assert_eq!(at(0), Some((0, 0, 0, 0)));
    assert_eq!(at(5), Some((0, 1, 1, 0)));
    assert_eq!(at(8), Some((1, 0, 0, 0)));
    assert_eq!(at(9), Some((1, 1, 0, 0)));
    assert_eq!(at(10), Some((2, 0, 0, 0)), "the tail starts at the first packed mip");
    assert_eq!(at(12), Some((2, 2, 0, 0)));
    assert_eq!(at(13), None);
}

#[test]
fn a_volume_mip_counts_its_slices_after_its_rows() {
    let at = |tile| coordinate(&[(2, 2, 2)], 0, tile).map(|c| (c.X, c.Y, c.Z));
    assert_eq!(at(5), Some((1, 0, 1)));
}

#[test]
fn runs_merge_only_where_image_and_heap_tiles_advance_together() {
    let placements = [(0, 7), (0, 8), (0, 9), (1, 10), (1, 11), (0, 3), (0, 5)];
    assert_eq!(
        runs(&placements),
        [
            Run { heap: 0, first: 0, offset: 7, count: 3 },
            Run { heap: 1, first: 3, offset: 10, count: 2 },
            Run { heap: 0, first: 5, offset: 3, count: 1 },
            Run { heap: 0, first: 6, offset: 5, count: 1 },
        ]
    );
}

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

const SIDE: u32 = 512;
const BYTES: u64 = SIDE as u64 * SIDE as u64 * 4;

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

fn desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIDE.into(),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        ..Default::default()
    }
}

/// Copy between an image and a linear buffer on `queue`, and wait for it.
fn copy(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    image: &ID3D12Resource,
    buffer: &ID3D12Resource,
    into_image: bool,
) {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    unsafe { device.GetCopyableFootprints(&desc(), 0, 1, 0, Some(&mut footprint), None, None, None) };
    let linear = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { core::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
    };
    let texture = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { core::mem::transmute_copy(image) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let (destination, source) = if into_image { (&texture, &linear) } else { (&linear, &texture) };
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.CopyTextureRegion(destination, 0, 0, 0, source, None);
        list.Close().unwrap();
        // Ordered after the tile bindings, as the provider's own copies are.
        let list: ID3D12CommandList = list.cast().unwrap();
        crate::device::gpu_order::execute(queue, || queue.ExecuteCommandLists(&[Some(list)])).unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        crate::device::gpu_order::queue_signal(queue, &fence, 1).unwrap();
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
    }
}

fn pattern(i: usize) -> u8 {
    (i.wrapping_mul(31) ^ (i >> 11)) as u8
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_images_over_the_same_pages_hold_the_same_bytes_and_others_do_not() {
    let Some(device) = hardware_device() else { return };
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let Some(images) = (0..3).map(|_| reserve(&device, &desc(), None, &Default::default())).collect::<Option<Vec<_>>>()
    else {
        return; // No reserved images on this adapter.
    };
    let store = Store::default();
    let make = || tile_pool::take(&device, 1, false, heap);
    let tiling = tiling(&device, &images[0].0);
    let tiles = tiling.0.iter().map(|&(w, h, d)| w * u32::from(h) * u32::from(d)).sum::<u32>() + tiling.1;
    let pages = |base: u64| -> Vec<Option<u64>> { (0..u64::from(tiles)).map(|i| Some(base + i * 65536)).collect() };
    let first = pages(0x1000_0000);
    let mut held = Vec::new();
    for (image, base) in images.iter().zip([0x1000_0000, 0x1000_0000, 0x2000_0000]) {
        let slots = slots(tiles, &pages(base));
        held.push(map(&device, &image.0, (&tiling.0, tiling.1), &slots, &store, make, None).unwrap());
    }
    assert_eq!(store.live(), 2 * first.len(), "the first two images share their tiles");

    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut mapped = core::ptr::null_mut();
    unsafe { upload.Map(0, None, Some(&mut mapped)) }.unwrap();
    for i in 0..BYTES as usize {
        unsafe { mapped.cast::<u8>().add(i).write(pattern(i)) };
    }
    unsafe { upload.Unmap(0, None) };
    copy(&device, &queue, &images[0].0, &upload, true);
    let read = |image: &ID3D12Resource| {
        let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        copy(&device, &queue, image, &readback, false);
        let mut mapped = core::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut mapped)) }.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES as usize) }.to_vec();
        unsafe { readback.Unmap(0, None) };
        bytes
    };
    let expected: Vec<u8> = (0..BYTES as usize).map(pattern).collect();
    assert!(read(&images[1].0) == expected, "an image of the same description over the same pages sees the write");
    assert!(read(&images[2].0) != expected, "an image over other pages does not");
    drop(held);
    assert_eq!(store.live(), 0, "a page's tile goes with the last image that maps it");
    println!("shared tiles compared on the GPU: {} tiles", first.len());
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_tiles_past_the_pages_are_the_images_own() {
    let Some(device) = hardware_device() else { return };
    let Some((image, _)) = reserve(&device, &desc(), None, &Default::default()) else { return };
    let store = Store::default();
    let tiling = tiling(&device, &image);
    let tiles = tiling.0.iter().map(|&(w, h, d)| w * u32::from(h) * u32::from(d)).sum::<u32>() + tiling.1;
    let pages = [Some(0x1000_0000), Some(0x1001_0000)];
    let slots = slots(tiles, &pages);
    let private = tile_pool::take(&device, tiles - 2, false, heap).unwrap();
    let make = || tile_pool::take(&device, 1, false, heap);
    let mapped = map(&device, &image, (&tiling.0, tiling.1), &slots, &store, make, Some(private)).unwrap();
    assert_eq!(mapped.shared.len(), 2);
    assert_eq!(store.live(), 2);
    // Too few private tiles is refused rather than mapping past them.
    let (other, _) = reserve(&device, &desc(), None, &Default::default()).unwrap();
    let short = tile_pool::take(&device, 1, false, heap).unwrap();
    assert!(map(&device, &other, (&tiling.0, tiling.1), &slots, &store, make, Some(short)).is_err());
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_placed_images_over_the_same_pages_map_one_memory() {
    let Some(device) = hardware_device() else { return };
    let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let (Some(a), Some(b)) =
        (reserve(&device, &desc(), None, &Default::default()), reserve(&device, &desc(), None, &Default::default()))
    else {
        return;
    };
    let pages: Vec<Option<u64>> = (0..16).map(|i| Some(0x3000_0000 + i * 65536)).collect();
    assert_eq!(a.1.map_shared(&device, &a.0, &desc(), &pages, &mut Room(None)).unwrap(), Some(()));
    assert_eq!(b.1.map_shared(&device, &b.0, &desc(), &pages, &mut Room(None)).unwrap(), Some(()));
    assert!(a.1.backed() && b.1.backed());
    assert_eq!(a.1.first(), 0, "a shared image is mapped whole");
    assert_eq!(
        a.1.map_shared(&device, &a.0, &desc(), &pages, &mut Room(None)).unwrap(),
        None,
        "a mapped image is left as it is"
    );

    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut mapped = core::ptr::null_mut();
    unsafe { upload.Map(0, None, Some(&mut mapped)) }.unwrap();
    for i in 0..BYTES as usize {
        unsafe { mapped.cast::<u8>().add(i).write(pattern(i)) };
    }
    unsafe { upload.Unmap(0, None) };
    copy(&device, &queue, &a.0, &upload, true);
    let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    copy(&device, &queue, &b.0, &readback, false);
    unsafe { readback.Map(0, None, Some(&mut mapped)) }.unwrap();
    let read = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES as usize) };
    assert!(read.iter().enumerate().all(|(i, &v)| v == pattern(i)));
    unsafe { readback.Unmap(0, None) };
    println!("placed images shared one memory on the GPU");
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_an_array_image_keeps_tiles_of_its_own() {
    let Some(device) = hardware_device() else { return };
    let array = D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..desc() };
    let Some((native, residency)) = reserve(&device, &array, None, &Default::default()) else { return };
    let pages: Vec<Option<u64>> = (0..32).map(|i| Some(0x4000_0000 + i * 65536)).collect();
    assert_eq!(residency.map_shared(&device, &native, &array, &pages, &mut Room(None)).unwrap(), None);
    assert!(!residency.backed());
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_a_tile_that_cannot_watch_its_page_never_claims_its_newest_bytes() {
    let Some(device) = hardware_device() else { return };
    let store = Store::default();
    // No XMem here, so no watch: a gather is never skipped on its say-so.
    let tile = store.tile(0x5000_0000, || tile_pool::take(&device, 1, false, heap)).unwrap();
    tile.make_current(0);
    assert!(!tile.holds_newest());
    tile.make_stale();
    assert!(!tile.holds_newest());
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_an_image_over_remapped_pages_lets_go_of_its_tiles_and_maps_the_new_ones() {
    let Some(device) = hardware_device() else { return };
    let Some((native, residency)) = reserve(&device, &desc(), None, &Default::default()) else { return };
    let before: Vec<Option<u64>> = (0..16).map(|i| Some(0x6000_0000 + i * 65536)).collect();
    let after: Vec<Option<u64>> = (0..16).map(|i| Some(0x7000_0000 + i * 65536)).collect();
    residency.map_shared(&device, &native, &desc(), &before, &mut Room(None)).unwrap().unwrap();
    assert!(!residency.shared_over_other_pages(&before));
    assert!(residency.shared_over_other_pages(&after));
    let store = super::store(&device);
    let live = store.live();
    let first = super::lock(&store.0)[&0x6000_0000].clone();
    let references = first.strong_count();
    let snapshot = residency.shared_backing().unwrap();
    assert_eq!(first.strong_count(), references, "walking a mapping cloned each tile");
    residency.release_shared();
    assert!(!residency.backed(), "it is unbacked until its next use");
    assert_eq!(store.live(), live, "the snapshot keeps the old mapping alive");
    drop(snapshot);
    assert_eq!(store.live(), live - 16, "the old pages' tiles went with it");
    residency.map_shared(&device, &native, &desc(), &after, &mut Room(None)).unwrap().unwrap();
    assert!(!residency.shared_over_other_pages(&after));
    assert_eq!(super::shared(&residency.shared_backing().unwrap()).count(), 16);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_a_snapshot_visits_only_shared_tiles_of_a_mixed_mapping() {
    let Some(device) = hardware_device() else { return };
    let Some((native, residency)) = reserve(&device, &desc(), None, &Default::default()) else { return };
    let pages = [Some(0x6100_0000), None, Some(0x6102_0000)];
    residency.map_shared(&device, &native, &desc(), &pages, &mut Room(None)).unwrap().unwrap();
    let pieces = residency.shared_backing().unwrap();
    assert_eq!(super::shared(&pieces).count(), 2);
    super::filled(&pieces, 23);
    assert!(super::shared(&pieces).all(|tile| tile.since.load(std::sync::atomic::Ordering::Acquire) == 23));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_an_image_mapped_as_before_has_no_shared_tiles_to_release() {
    let Some(device) = hardware_device() else { return };
    let Some((native, residency)) = reserve(&device, &desc(), None, &Default::default()) else { return };
    let mut room = Room(None);
    assert!(residency.map(&device, &native, desc().Flags, 0, &mut room).unwrap());
    assert!(residency.shared_backing().is_none());
    residency.release_shared();
    assert!(residency.backed(), "a private mapping stays");
}

/// Run 496 filled the card: shared images took card tiles whatever the room.
/// A sampled image the card has no room for maps as before (and spills), and
/// an image the GPU writes stays on the card, as `budget::Room::spill` says.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_a_full_card_leaves_sampled_images_to_the_usual_mapping() {
    let Some(device) = hardware_device() else { return };
    let target = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..desc() };
    let (Some(sampled), Some(written)) =
        (reserve(&device, &desc(), None, &Default::default()), reserve(&device, &target, None, &Default::default()))
    else {
        return;
    };
    let pages: Vec<Option<u64>> = (0..16).map(|i| Some(0x8000_0000 + i * 65536)).collect();
    assert_eq!(sampled.1.map_shared(&device, &sampled.0, &desc(), &pages, &mut Room(Some(0))).unwrap(), None);
    assert!(!sampled.1.backed());
    assert_eq!(written.1.map_shared(&device, &written.0, &target, &pages, &mut Room(Some(0))).unwrap(), Some(()));
}

/// Run 496 kept 4 GB of free card tiles in 125 draining heaps: the idle sweep
/// only let go of images whose own pool tiles drained, never of shared ones.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn gpu_an_image_over_a_draining_shared_tile_is_draining() {
    let Some(device) = hardware_device() else { return };
    let Some((native, residency)) = reserve(&device, &desc(), None, &Default::default()) else { return };
    let pages: Vec<Option<u64>> = (0..16).map(|i| Some(0x9000_0000 + i * 65536)).collect();
    // Tiles outside the pool, so no sweep in another test marks them.
    let memory = heap(&device, u64::from(tile_pool::HEAP_TILES) * 65536, false).unwrap();
    let store = super::store(&device);
    let held: Vec<_> = pages
        .iter()
        .enumerate()
        .map(|(i, page)| {
            let tiles = tile_pool::detached(memory.clone(), vec![(i as u32, 1)], i == 3);
            store.tile(page.unwrap(), || Ok(tiles)).unwrap()
        })
        .collect();
    residency.map_shared(&device, &native, &desc(), &pages, &mut Room(None)).unwrap().unwrap();
    let draining = residency.draining();
    // The heap goes with the last tile: the binding runs and the image goes first.
    crate::device::gpu_order::cpu_signal(|| Ok(())).unwrap();
    drop(native);
    drop(residency);
    drop(held);
    assert!(draining, "one shared tile in a draining heap");
}
