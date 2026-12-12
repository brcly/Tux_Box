//! A mip read back as it was last published, over title memory that still
//! holds it, is left alone. Every other publication stores the GPU's texels.
use super::super::*;
use super::{Pages, hardware_device};
use crate::device::heap::backing::{Exports, NATIVE_WRITES, TEST_EXPORTS};
use crate::device::placement::publication::QueueAccess;
use crate::device::placement::queue_copies::into_title;
use crate::device::placement::upload::Transfer;
use crate::device::placement::{Images, tracking};
use std::sync::atomic::AtomicI32;
use windows::Win32::Graphics::Dxgi::Common::*;

unsafe extern "system" fn fake_acquire(address: u64, _bytes: u64, backing: *mut u64, hold: *mut u64) -> i32 {
    unsafe { (*backing, *hold) = (address, 1) };
    1
}
unsafe extern "system" fn fake_release(_hold: u64) {}

/// Title memory is plain pages, or pages of a fake XMem at their own address.
struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    images: Arc<Images>,
    transfer: Transfer,
    spares: Arc<Spares>,
    tick: u64,
    keep: Vec<(ID3D12Resource, ID3D12CommandAllocator)>,
    pages: Pages,
    base: usize,
}

fn desc(width: u64, height: u32, depth: u16, mips: u16) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: if depth > 1 { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
        Width: width,
        Height: height,
        DepthOrArraySize: depth,
        MipLevels: mips,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(if depth > 1 { 0x105 } else { 0x102 }),
        ..Default::default()
    }
}

/// Every element covered, and one with holes whose rows are padded, and a
/// volume.
fn whole() -> D3D12_RESOURCE_DESC {
    desc(128, 64, 1, 1)
}
fn holed() -> D3D12_RESOURCE_DESC {
    desc(130, 90, 1, 1)
}
fn volume() -> D3D12_RESOURCE_DESC {
    desc(33, 33, 33, 1)
}

impl Drop for Rig {
    fn drop(&mut self) {
        TEST_EXPORTS.set(None);
    }
}

impl Rig {
    fn new(xmem: bool) -> Option<Self> {
        TEST_EXPORTS.set(xmem.then(|| Exports::new(fake_acquire, fake_release)));
        let device = hardware_device()?;
        assert!(crate::survey::install_handler());
        let queue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap();
        let pages = Pages::new(1024, VIRTUAL_ALLOCATION_TYPE(0));
        let base = pages.0.addr().next_multiple_of(65536);
        Some(Self {
            fence: unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap(),
            queue,
            images: Arc::default(),
            transfer: Transfer::new(&device).unwrap(),
            spares: Arc::default(),
            tick: 0,
            keep: Vec::new(),
            device,
            pages,
            base,
        })
    }

    fn texture(&self, desc: &D3D12_RESOURCE_DESC) -> Arc<Texture> {
        Texture::new(&self.device, &self.images, self.base as u64, desc, None).unwrap()
    }

    fn title(&self, texture: &Texture) -> &'static mut [u8] {
        assert!(self.base + texture.size as usize <= self.pages.0.addr() + 1024 * 4096);
        unsafe { std::slice::from_raw_parts_mut(self.base as *mut u8, texture.size as usize) }
    }

    /// The title writes pattern `seed` over the texture's whole range.
    fn title_writes(&self, texture: &Texture, seed: u64) {
        for (i, byte) in self.title(texture).iter_mut().enumerate() {
            *byte = ((i as u64).wrapping_mul(0x9e37_79b9).wrapping_add(seed.wrapping_mul(0x1234_5671)) >> 7) as u8;
        }
        texture.note_written();
    }

    /// The image takes title memory's bytes, as before a batch that uses it.
    fn upload(&mut self, texture: &Arc<Texture>) {
        texture.residency.need_whole();
        let textures = [texture.clone()];
        self.transfer.back(&self.device, &self.images, &textures).unwrap();
        self.transfer.refresh(&self.device, &textures, tracking::arrival(), &mut Tally::new()).unwrap();
        let uploaded = lock(&texture.order).uploaded;
        unsafe { self.transfer.fence.SetEventOnCompletion(uploaded, HANDLE::default()).unwrap() };
    }

    /// Two lists that fill the image, with bytes 0x22 and 0x11.
    fn images_to_copy(&mut self, texture: &Arc<Texture>) -> [ID3D12CommandList; 2] {
        [0x22u8, 0x11].map(|byte| {
            let mip = &texture.mips[0];
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: mip.bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let source = committed(
                &self.device,
                crate::device::charges::Category::TextureUpload,
                D3D12_HEAP_TYPE_UPLOAD,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
            )
            .unwrap();
            let mut mapped = core::ptr::null_mut();
            let (allocator, list) = recording(&self.device, D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            unsafe {
                source.Map(0, None, Some(&mut mapped)).unwrap();
                core::ptr::write_bytes(mapped.cast::<u8>(), byte, mip.bytes as usize);
                source.Unmap(0, None);
                let mut from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(source.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: mip.footprint },
                };
                let mut to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(texture.native.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                ManuallyDrop::drop(&mut from.pResource);
                ManuallyDrop::drop(&mut to.pResource);
                list.Close().unwrap();
            }
            self.keep.push((source, allocator));
            list.cast().unwrap()
        })
    }

    fn read_back(&mut self, texture: &Arc<Texture>) -> Readback {
        let readback =
            Readback::record(&self.device, D3D12_COMMAND_LIST_TYPE_DIRECT, std::slice::from_ref(texture), &self.spares)
                .unwrap();
        self.tick += 1;
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(readback.list.clone())]);
            self.queue.Signal(&self.fence, self.tick).unwrap();
            self.fence.SetEventOnCompletion(self.tick, HANDLE::default()).unwrap();
        }
        readback
    }

    /// Publishes what the GPU image holds. Returns how many mips were re-tiled.
    fn publish(&mut self, texture: &Arc<Texture>, compare: bool) -> u64 {
        let readback = self.read_back(texture);
        let mut tally = Tally::on();
        readback.publish(compare, &mut tally).unwrap();
        readback.recycle();
        tally.units(Step::Retile).0
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_unchanged_publication_is_not_re_tiled() {
    for xmem in [false, true] {
        let Some(mut rig) = Rig::new(xmem) else { return };
        for desc in [whole(), holed(), volume(), desc(512, 256, 1, 10)] {
            let texture = rig.texture(&desc);
            rig.title_writes(&texture, 1);
            rig.upload(&texture);
            // The first publication has nothing to compare with. Mips that share
            // a tail tile may need one more to agree on its padding.
            assert_eq!(rig.publish(&texture, true), texture.mips.len() as u64);
            rig.publish(&texture, true);
            let held = rig.title(&texture).to_vec();
            texture.noted.store(false, std::sync::atomic::Ordering::Release);
            assert_eq!(rig.publish(&texture, true), 0, "{}x{}x{}", desc.Width, desc.Height, desc.DepthOrArraySize);
            assert_eq!(rig.title(&texture), &held[..]);
            // Nothing was stored, so no texture over this memory needs a check.
            assert!(!texture.noted.load(std::sync::atomic::Ordering::Acquire));
            assert_eq!(rig.publish(&texture, false), texture.mips.len() as u64, "the switch re-tiles every mip");
            assert_eq!(rig.title(&texture), &held[..]);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_title_write_after_a_publication_is_published_over() {
    for xmem in [false, true] {
        let Some(mut rig) = Rig::new(xmem) else { return };
        for desc in [whole(), holed(), volume()] {
            for compare in [true, false] {
                let texture = rig.texture(&desc);
                rig.title_writes(&texture, 2);
                rig.upload(&texture);
                rig.publish(&texture, compare);
                let held = rig.title(&texture).to_vec();
                // The title stores into an element, and the GPU's batch, recorded
                // before that store was seen, then writes the same texels again.
                let at = texture.plane.as_ref().unwrap().element_offset(0, 1, 1).unwrap() as usize;
                rig.title(&texture)[at] ^= 0xff;
                assert_eq!(rig.publish(&texture, compare), 1);
                assert_eq!(rig.title(&texture), &held[..], "compare {compare}");
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_changed_image_is_published() {
    let Some(mut rig) = Rig::new(false) else { return };
    for desc in [whole(), holed(), volume()] {
        let texture = rig.texture(&desc);
        rig.title_writes(&texture, 3);
        rig.upload(&texture);
        rig.publish(&texture, true);
        rig.title_writes(&texture, 4);
        let next = rig.title(&texture).to_vec();
        rig.upload(&texture);
        // The GPU wrote texels 4, and title memory has lost them.
        rig.title(&texture).fill(0);
        assert_eq!(rig.publish(&texture, true), 1);
        for z in 0..u32::from(desc.DepthOrArraySize) {
            for (x, y) in [(0, 0), (1, 7), (32, 32)] {
                let plane = texture.plane.as_ref().unwrap();
                let at = if desc.DepthOrArraySize > 1 {
                    plane.element_offset_in_volume(z, 0, x, y)
                } else {
                    plane.element_offset(0, x, y)
                }
                .unwrap() as usize;
                assert_eq!(rig.title(&texture)[at..at + 8], next[at..at + 8], "({x}, {y}, {z})");
            }
        }
    }
}

/// An idle image gives its memory back, and its next use fills it from title
/// memory again, whatever the new memory held: the record of what was uploaded
/// went with the old (ProjectScarlett run 399 held 1.1 GB of card memory
/// under images no batch had used for a minute).
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_image_let_go_is_filled_from_title_memory_at_its_next_use() {
    use crate::device::placement::{read_residency::idle, residency::Place};
    let Some(mut rig) = Rig::new(false) else { return };
    let texture = rig.texture(&whole());
    if !matches!(texture.residency.place(), Place::Unbacked(_)) {
        return; // No reserved images on this adapter.
    }
    rig.title_writes(&texture, 30);
    let expected = rig.title(&texture).to_vec();
    rig.upload(&texture);
    let gone = idle::let_go(&rig.device, std::slice::from_ref(&texture));
    assert_eq!(gone.images, 1);
    assert!(gone.card + gone.system >= texture.mips[0].bytes, "{gone:?}");
    assert!(matches!(texture.residency.place(), Place::Unbacked(_)));
    // Backed again, the image holds other texels until its refresh.
    texture.residency.need_whole();
    rig.transfer.back(&rig.device, &rig.images, std::slice::from_ref(&texture)).unwrap();
    let fill = rig.images_to_copy(&texture);
    rig.tick += 1;
    crate::device::gpu_order::execute(&rig.queue, || unsafe {
        rig.queue.ExecuteCommandLists(&[Some(fill[0].clone())])
    })
    .unwrap();
    unsafe {
        rig.queue.Signal(&rig.fence, rig.tick).unwrap();
        rig.fence.SetEventOnCompletion(rig.tick, HANDLE::default()).unwrap();
    }
    rig.upload(&texture);
    rig.title(&texture).fill(0);
    rig.publish(&texture, false);
    assert!(rig.title(&texture) == &expected[..], "the image was not filled from title memory");
}

/// An image a batch may have written can hold what title memory does not.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_image_a_batch_wrote_keeps_its_memory() {
    use crate::device::placement::{read_residency::idle, residency::Place};
    let Some(mut rig) = Rig::new(false) else { return };
    let texture = rig.texture(&whole());
    if !matches!(texture.residency.place(), Place::Unbacked(_)) {
        return; // No reserved images on this adapter.
    }
    rig.title_writes(&texture, 31);
    rig.upload(&texture);
    texture.residency.note_written();
    assert_eq!(idle::let_go(&rig.device, std::slice::from_ref(&texture)).images, 0);
    assert!(matches!(texture.residency.place(), Place::Card(_) | Place::System(_)));
}

/// The usual case: the GPU drew something else, title memory is untouched.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_gpu_write_over_untouched_title_memory_is_published() {
    for xmem in [false, true] {
        let Some(mut rig) = Rig::new(xmem) else { return };
        for desc in [whole(), holed(), volume()] {
            let texture = rig.texture(&desc);
            rig.title_writes(&texture, 10);
            rig.upload(&texture);
            rig.publish(&texture, true);
            let (held, previous) = (rig.title(&texture).to_vec(), lock(&texture.contents).previous.clone());
            // Give the image other texels, then put back what the title side
            // and the provider's record held.
            rig.title_writes(&texture, 11);
            let drawn = rig.title(&texture).to_vec();
            rig.upload(&texture);
            rig.title(&texture).copy_from_slice(&held);
            lock(&texture.contents).previous = previous;
            assert_eq!(rig.publish(&texture, true), 1);
            let at = texture.plane.as_ref().unwrap().element_offset(0, 3, 3).unwrap() as usize;
            assert_eq!(rig.title(&texture)[at..at + 8], drawn[at..at + 8]);
            assert_eq!(rig.publish(&texture, true), 0);
        }
    }
}

/// The copy leaves the padding between rows as the reused buffer held it.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn row_padding_is_not_compared() {
    let Some(rig) = Rig::new(false) else { return };
    let texture = rig.texture(&holed());
    let mip = &texture.mips[0];
    let row = 130 * 8;
    assert!(mip.footprint.Footprint.RowPitch as usize > row);
    let mut linear = vec![1u8; mip.bytes as usize];
    let digest = digest_rows(mip, &linear).unwrap();
    linear[row] = 2;
    assert_eq!(digest_rows(mip, &linear), Some(digest));
    linear[row - 1] = 2;
    assert_ne!(digest_rows(mip, &linear), Some(digest));
}

/// The last published texels can come back by way of the title. Only title
/// memory that holds them now may be left alone.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn returning_texels_are_compared_with_title_memory_as_it_is() {
    let Some(mut rig) = Rig::new(false) else { return };
    for desc in [whole(), holed()] {
        let texture = rig.texture(&desc);
        rig.title_writes(&texture, 5);
        rig.upload(&texture);
        rig.publish(&texture, true);
        let first = rig.title(&texture).to_vec();
        rig.title_writes(&texture, 6);
        rig.upload(&texture);
        let second = rig.title(&texture).to_vec();
        // The title puts the first bytes back, unseen; the GPU holds the second.
        rig.title(&texture).copy_from_slice(&first);
        assert_eq!(rig.publish(&texture, true), 1);
        let at = texture.plane.as_ref().unwrap().element_offset(0, 3, 3).unwrap() as usize;
        assert_eq!(rig.title(&texture)[at..at + 8], second[at..at + 8]);
        // Uploaded, the first bytes are the image's, and title memory has them.
        rig.title_writes(&texture, 5);
        rig.upload(&texture);
        rig.publish(&texture, true);
        assert_eq!(rig.title(&texture)[at..at + 8], first[at..at + 8]);
    }
}

/// Two images over one range take turns: each publication restores its own.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_publication_of_an_overlapping_image_is_noticed() {
    let Some(mut rig) = Rig::new(false) else { return };
    let texture = rig.texture(&whole());
    let alias = rig.texture(&desc(64, 64, 1, 1));
    rig.title_writes(&texture, 7);
    rig.upload(&texture);
    rig.publish(&texture, true);
    let held = rig.title(&texture).to_vec();
    rig.title_writes(&alias, 8);
    rig.upload(&alias);
    let other = rig.title(&alias).to_vec();
    rig.title(&texture).copy_from_slice(&held);
    for _ in 0..3 {
        assert_eq!(rig.publish(&alias, true), 1);
        assert_eq!(rig.title(&alias), &other[..]);
        assert_eq!(rig.publish(&texture, true), 1);
        assert_eq!(rig.title(&texture), &held[..]);
    }
    assert_eq!(rig.publish(&texture, true), 0);
}

/// A mip with holes keeps its padding out of title memory, but a title store
/// over the GPU's own elements must not become part of what was published.
#[test]
fn the_baseline_of_a_mip_with_holes_holds_the_gpus_elements() {
    let mut guest = vec![9u8; 64];
    // Elements 0, 1 and 3 of 8 bytes are the GPU's.
    overlay(&mut guest, &[7u8; 64], &[0b1011], 8);
    assert!(guest[0..16].iter().all(|&b| b == 7));
    assert!(guest[16..24].iter().all(|&b| b == 9));
    assert!(guest[24..32].iter().all(|&b| b == 7));
    assert!(guest[32..].iter().all(|&b| b == 9));
}

/// The fence that other queues and the title's own fences wait behind is
/// signalled in order, for skipped and stored publications alike, and not
/// before title memory holds the texels.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn the_fence_follows_skipped_and_stored_publications_in_order() {
    let Some(mut rig) = Rig::new(false) else { return };
    let texture = rig.texture(&holed());
    rig.title_writes(&texture, 9);
    rig.upload(&texture);
    let failed = Arc::new(AtomicI32::new(0));
    let access = QueueAccess::default();
    let device = rig.device.clone();
    let worker = access.worker(&device, &failed).unwrap();
    // Another queue waits for each publication, as a title's fence does.
    let other = unsafe {
        device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        })
    }
    .unwrap();
    let title: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let mut at = 0;
    for (tick, disturb) in [(1u64, true), (2, false), (3, true), (4, false), (5, false), (6, true)] {
        if tick == 1 {
            at = texture.plane.as_ref().unwrap().element_offset(0, 5, 5).unwrap() as usize;
        }
        let expected = rig.title(&texture)[at..at + 8].to_vec();
        if disturb {
            rig.title(&texture)[at] ^= 0xff;
        }
        let ready: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let readback =
            Readback::record(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, std::slice::from_ref(&texture), &worker.spares)
                .unwrap();
        unsafe {
            other.Wait(&worker.published, tick).unwrap();
            other.Signal(&title, tick).unwrap();
            rig.queue.ExecuteCommandLists(&[Some(readback.list.clone())]);
            rig.queue.Signal(&ready, tick).unwrap();
        }
        worker.enqueue((Some(readback), None, None), &ready, tick).unwrap();
        unsafe { title.SetEventOnCompletion(tick, HANDLE::default()).unwrap() };
        assert_eq!(rig.title(&texture)[at..at + 8], expected[..], "publication {tick}");
        assert_eq!(failed.load(std::sync::atomic::Ordering::Acquire), 0);
    }
}

/// A publication into plain XMem pages takes no native write, however many
/// runs its holes make. A page that is not plain keeps it.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn plain_xmem_pages_take_a_store() {
    for desc in [whole(), holed(), volume()] {
        let mut expected = Vec::new();
        for xmem in [false, true] {
            let Some(mut rig) = Rig::new(xmem) else { return };
            let texture = rig.texture(&desc);
            rig.title_writes(&texture, 12);
            rig.upload(&texture);
            rig.title(&texture).fill(0);
            NATIVE_WRITES.set(0);
            assert_eq!(rig.publish(&texture, true), 1);
            assert_eq!(NATIVE_WRITES.get(), 0);
            if expected.is_empty() {
                expected = rig.title(&texture).to_vec();
            }
            assert_eq!(rig.title(&texture), &expected[..], "a store places the bytes as the plain path does");
        }
        let Some(mut rig) = Rig::new(true) else { return };
        let texture = rig.texture(&desc);
        rig.title_writes(&texture, 12);
        rig.upload(&texture);
        rig.title(&texture).fill(0);
        // Executable, so not plain: the second page of the texture.
        let mut old = PAGE_PROTECTION_FLAGS::default();
        let page = (rig.base + 4096) as *const core::ffi::c_void;
        unsafe { VirtualProtect(page, 4096, PAGE_EXECUTE_READWRITE, &mut old).unwrap() };
        NATIVE_WRITES.set(0);
        assert_eq!(rig.publish(&texture, true), 1);
        assert!(NATIVE_WRITES.get() > 0);
        assert_eq!(rig.title(&texture), &expected[..]);
        unsafe { VirtualProtect(page, 4096, PAGE_READWRITE, &mut old).unwrap() };
    }
}

static STORE_PREPARED: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
static STORE_FINISHED: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

unsafe extern "system" fn note_prepare(address: u64, bytes: u64) {
    STORE_PREPARED.lock().unwrap().push((address, bytes));
}

unsafe extern "system" fn note_finish(address: u64, bytes: u64) {
    STORE_FINISHED.lock().unwrap().push((address, bytes));
}

/// A store goes to XMem's host memory, past the title's views, which are all
/// that guard a page with a video-memory copy. XMem must hear of it as a
/// kernel write, or GPU work keeps reading the copy's old bytes: run 440
/// hung the GPU in a title loop once the graphics heaps were XMem's.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_store_into_xmem_pages_is_announced_as_a_kernel_write() {
    let Some(mut rig) = Rig::new(true) else { return };
    TEST_EXPORTS.set(Some(Exports::new(fake_acquire, fake_release).with_kernel_write(note_prepare, note_finish)));
    let texture = rig.texture(&whole());
    rig.title_writes(&texture, 12);
    rig.upload(&texture);
    rig.title(&texture).fill(0);
    STORE_PREPARED.lock().unwrap().clear();
    STORE_FINISHED.lock().unwrap().clear();
    NATIVE_WRITES.set(0);
    assert_eq!(rig.publish(&texture, true), 1);
    assert_eq!(NATIVE_WRITES.get(), 0, "still a store");
    let prepared = STORE_PREPARED.lock().unwrap().clone();
    assert!(!prepared.is_empty(), "the store was not announced");
    let (start, end) = (rig.base as u64, rig.base as u64 + texture.size);
    assert!(prepared.iter().all(|&(at, bytes)| start <= at && at + bytes <= end));
    assert_eq!(prepared.iter().map(|&(_, bytes)| bytes).sum::<u64>(), texture.size, "every stored byte");
    assert_eq!(*STORE_FINISHED.lock().unwrap(), prepared, "each announced write ends once it has landed");
    TEST_EXPORTS.set(None);
}

/// XMem's watch on its own memory does not stop a store. The title's watch on
/// a reservation that XMem committed a page in does.
#[test]
#[cfg_attr(miri, ignore = "calls GetModuleHandleW, which Miri cannot emulate")]
fn a_page_under_the_titles_own_watch_keeps_the_native_write() {
    assert!(crate::survey::install_handler());
    TEST_EXPORTS.set(Some(Exports::new(fake_acquire, fake_release)));
    let watch = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
    const SIZE: usize = 65536;
    for (extra, reserved, native) in [
        (VIRTUAL_ALLOCATION_TYPE(0), PAGE_READWRITE, false),
        (watch, PAGE_READWRITE, false),
        (VIRTUAL_ALLOCATION_TYPE(0), PAGE_NOACCESS, false),
        (watch, PAGE_NOACCESS, true),
    ] {
        // SAFETY: a fresh allocation, committed and released here.
        let base = unsafe {
            let base = VirtualAlloc(None, SIZE, MEM_RESERVE | extra, reserved);
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(Some(base), SIZE, MEM_COMMIT, PAGE_READWRITE), base);
            base
        };
        let address = base.addr();
        let tiled: Vec<u8> = (0..SIZE).map(|i| (i % 251) as u8 + 1).collect();
        let mut region = query_region(address).unwrap();
        NATIVE_WRITES.set(0);
        publish_mip(address, &tiled, None, &mut region, None, &mut Vec::new()).unwrap();
        assert_eq!(NATIVE_WRITES.get() != 0, native, "watch {extra:?} in a reservation of {reserved:?}");
        // SAFETY: committed above.
        assert_eq!(unsafe { std::slice::from_raw_parts(base.cast::<u8>(), SIZE) }, &tiled[..]);
        unsafe { VirtualFree(base, 0, MEM_RELEASE).unwrap() };
    }
    TEST_EXPORTS.set(None);
}

/// Batches submitted while the worker lags copy through one buffer. The queue
/// waits for each publication before the next copy, as `submit` has it wait,
/// so each publication still stores the texels its own batch left.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn publications_in_flight_share_one_buffer() {
    for share in [true, false] {
        let Some(mut rig) = Rig::new(false) else { return };
        let texture = rig.texture(&holed());
        rig.title_writes(&texture, 13);
        rig.upload(&texture);
        let failed = Arc::new(AtomicI32::new(0));
        let access = QueueAccess::default();
        let device = rig.device.clone();
        let worker = access.worker(&device, &failed).unwrap();
        let fence = || unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        // Holds the first batch, and so everything behind it.
        let (label, reader) = (fence(), fence());
        unsafe { rig.queue.Wait(&label, 1).unwrap() };
        let clear = rig.images_to_copy(&texture);
        let mut buffers = Vec::new();
        for tick in 1..=5u64 {
            let readback = Readback::record_with(
                &device,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::slice::from_ref(&texture),
                &worker.spares,
                share,
            )
            .unwrap();
            buffers.push(readback.parts.buffer.as_raw().addr());
            unsafe {
                rig.queue.ExecuteCommandLists(&[Some(clear[tick as usize % 2].clone())]);
                rig.queue.ExecuteCommandLists(&[Some(readback.list.clone())]);
                rig.queue.Signal(&reader, tick).unwrap();
            }
            worker.enqueue((Some(readback), None, None), &reader, tick).unwrap();
            unsafe { rig.queue.Wait(&worker.published, tick).unwrap() };
        }
        buffers.sort_unstable();
        buffers.dedup();
        assert_eq!(buffers.len(), if share { 1 } else { 5 });
        // Let the first through. Title memory ends as the last batch left it.
        unsafe {
            label.Signal(1).unwrap();
            worker.published.SetEventOnCompletion(5, HANDLE::default()).unwrap();
        }
        assert_eq!(failed.load(std::sync::atomic::Ordering::Acquire), 0);
        for (x, y) in [(0, 0), (77, 41), (129, 89)] {
            let at = texture.plane.as_ref().unwrap().element_offset(0, x, y).unwrap() as usize;
            assert_eq!(rig.title(&texture)[at..at + 8], [0x11u8; 8], "({x}, {y})");
        }
    }
}

/// Every publication through a shared buffer sees its own copy: the second
/// and third of three are read by the worker while later ones are queued.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_shared_buffer_holds_the_batch_that_is_published() {
    let Some(mut rig) = Rig::new(false) else { return };
    let texture = rig.texture(&whole());
    rig.title_writes(&texture, 14);
    rig.upload(&texture);
    let device = rig.device.clone();
    let fence = || unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let (reader, published) = (fence(), fence());
    let lists = rig.images_to_copy(&texture);
    let mut readbacks = Vec::new();
    for tick in 1..=4u64 {
        let readback = Readback::record_with(
            &rig.device,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::slice::from_ref(&texture),
            &rig.spares,
            true,
        )
        .unwrap();
        unsafe {
            rig.queue.ExecuteCommandLists(&[Some(lists[tick as usize % 2].clone())]);
            rig.queue.ExecuteCommandLists(&[Some(readback.list.clone())]);
            rig.queue.Signal(&reader, tick).unwrap();
            rig.queue.Wait(&published, tick).unwrap();
        }
        readbacks.push(readback);
    }
    for (readback, tick) in readbacks.into_iter().zip(1u64..) {
        unsafe { reader.SetEventOnCompletion(tick, HANDLE::default()).unwrap() };
        // The worker is slow, and the GPU must not have moved on meanwhile.
        std::thread::sleep(std::time::Duration::from_millis(20));
        readback.complete().unwrap();
        readback.recycle();
        assert_eq!(rig.title(&texture)[..8], [if tick % 2 == 1 { 0x11u8 } else { 0x22 }; 8], "publication {tick}");
        unsafe { published.Signal(tick).unwrap() };
    }
    assert_eq!(rig.spares.live.sizes().len(), 1);
}

/// A host buffer over the rig's title memory from `texture`'s first 64 KiB
/// page to `end`, as an import gives one.
fn title_buffer(rig: &Rig, texture: &Texture, end: u64) -> into_title::Target {
    let host: ID3D12Device3 = rig.device.cast().unwrap();
    let heap: ID3D12Heap = unsafe { host.OpenExistingHeapFromAddress(rig.pages.0.cast()) }.unwrap();
    let base = texture.address & !0xffff;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: end - base,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let offset = base - rig.pages.0.addr() as u64;
    unsafe { rig.device.CreatePlacedResource(&heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }
        .unwrap();
    into_title::Target { buffer: buffer.unwrap(), base, end }
}

/// A texture the GPU wrote goes to title memory on its own queue, through a
/// host buffer over that memory, with no CPU retile or store. Title memory
/// then holds what the CPU publication leaves there, padding and holes too,
/// and each mip's digest is that of those bytes, as after the CPU's store: a
/// check of title memory nothing else wrote finds no change to upload.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_publication_on_the_queue_leaves_title_memory_as_the_cpu_one_does() {
    use crate::device::placement::queue_copies::QueueScratch;
    let Some(mut rig) = Rig::new(false) else { return };
    assert_eq!(rig.pages.0.addr() % 65536, 0, "the rig's title memory starts its allocation");
    let scratch = QueueScratch::default();
    let readbacks = Arc::<into_title::Readbacks>::default();
    for desc in [whole(), holed(), volume(), desc(512, 256, 1, 10)] {
        let texture = rig.texture(&desc);
        rig.title_writes(&texture, 20);
        rig.upload(&texture);
        let fill = rig.images_to_copy(&texture);
        rig.tick += 1;
        unsafe {
            rig.queue.ExecuteCommandLists(&[Some(fill[0].clone())]);
            rig.queue.Signal(&rig.fence, rig.tick).unwrap();
            rig.fence.SetEventOnCompletion(rig.tick, HANDLE::default()).unwrap();
        }
        let before = rig.title(&texture).to_vec();
        rig.publish(&texture, false);
        let expected = rig.title(&texture).to_vec();
        assert_ne!(expected, before, "the GPU wrote the image");
        rig.title(&texture).copy_from_slice(&before);

        let end = (texture.address + texture.size).next_multiple_of(65536);
        let textures = [texture.clone()];
        // A buffer that stops short of the texture cannot take it, and a copy
        // queue cannot run the kernel: the CPU publishes those.
        let short = title_buffer(&rig, &texture, end - 65536);
        let none =
            into_title::record(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, &scratch, &readbacks, &textures, |_| {
                Some(short.clone())
            });
        assert!(none.unwrap().is_none());
        let target = title_buffer(&rig, &texture, end);
        let copy_queue =
            into_title::record(&rig.device, D3D12_COMMAND_LIST_TYPE_COPY, &scratch, &readbacks, &textures, |_| {
                Some(target.clone())
            });
        assert!(copy_queue.unwrap().is_none());

        let mut published =
            into_title::record(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, &scratch, &readbacks, &textures, |_| {
                Some(target.clone())
            })
            .unwrap()
            .expect("recorded on the queue");
        // As `into_title::publish` does once it is recorded.
        into_title::published_on_queue(&textures);
        rig.tick += 1;
        unsafe {
            rig.queue.ExecuteCommandLists(&[Some(published.list.clone())]);
            rig.queue.Signal(&rig.fence, rig.tick).unwrap();
            rig.fence.SetEventOnCompletion(rig.tick, HANDLE::default()).unwrap();
        }
        assert!(
            rig.title(&texture) == &expected[..],
            "{}x{}x{} with {} mips",
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.MipLevels
        );
        let baseline = published.baseline.take().expect("a baseline to digest");
        assert!(baseline.chunked(), "the GPU digests the mips");
        baseline.complete().unwrap();
        let contents = lock(&texture.contents);
        for (level, mip) in texture.mips.iter().enumerate() {
            let bytes = &rig.title(&texture)[mip.source.start as usize..mip.source.end as usize];
            assert_eq!(
                contents.previous[level],
                Some(Digest::of(bytes)),
                "mip {level} of {}x{}",
                desc.Width,
                desc.Height
            );
        }
    }
}
