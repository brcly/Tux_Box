use super::*;

#[test]
fn copy_both_directions_keeps_packed_mips_and_cpu_padding() {
    let mut tiled = [0xa5; 32];
    let mut linear = [0xef; 25];
    tiled[10..14].copy_from_slice(b"abcd");
    tiled[18..22].copy_from_slice(b"wxyz");
    let mut copies = Vec::new();
    runs(
        10..32,
        5..25,
        |visit| {
            visit(8..10, 0..2)?;
            visit(10..12, 2..4)?;
            visit(0..4, 8..12)
        },
        |run| copies.push(run),
    )
    .map_err(|e| e.code().0)
    .unwrap();
    assert_eq!(copies, [Run { tiled: 18, linear: 5, bytes: 4 }, Run { tiled: 10, linear: 13, bytes: 4 },]);
    for r in &copies {
        let [t, l, n] = [r.tiled, r.linear, r.bytes].map(|v| usize::try_from(v).unwrap());
        linear[l..l + n].copy_from_slice(&tiled[t..t + n]);
    }
    assert_eq!(&linear[5..9], b"wxyz");
    assert_eq!(&linear[13..17], b"abcd");
    assert_eq!(linear[9..13], [0xef; 4]);
    linear[5..9].copy_from_slice(b"1234");
    let mut expected = tiled;
    expected[18..22].copy_from_slice(b"1234");
    for r in copies {
        let [t, l, n] = [r.tiled, r.linear, r.bytes].map(|v| usize::try_from(v).unwrap());
        tiled[t..t + n].copy_from_slice(&linear[l..l + n]);
    }
    assert_eq!(tiled, expected);
}

#[test]
fn adjacent_mips_have_separate_aligned_footprints() {
    let first = next_footprint(0, 780).unwrap();
    let second = next_footprint(first.end, 8).unwrap();
    assert_eq!(first, 0..780);
    assert_eq!(second, 1024..1032);
    let mut copies = Vec::new();
    let result = runs(64..80, second, |visit| visit(0..12, 0..12), |run| copies.push(run));
    assert_eq!(result.unwrap_err().code(), E_INVALIDARG);
    assert!(copies.is_empty());
}

#[test]
fn detile_tables_split_long_runs_and_refuse_partial_words() {
    let words = detile::table(&[Run { tiled: 8, linear: 0, bytes: 4 }, Run { tiled: 64, linear: 4, bytes: 136 }]);
    assert_eq!(words.unwrap(), [8, 0, 4, 64, 4, 64, 128, 68, 64, 192, 132, 8]);
    assert!(detile::table(&[Run { tiled: 0, linear: 0, bytes: 2 }]).is_none());
    assert!(detile::table(&[Run { tiled: 2, linear: 0, bytes: 4 }]).is_none());
}

#[test]
fn staged_page_ranges_join_shared_and_adjacent_bytes_once() {
    // Packed mips share bytes; adjacent mips touch; empty ranges are dropped.
    let joined = merged(vec![300..400, 0..100, 50..120, 120..150, 500..500, 380..390]);
    assert_eq!(joined, vec![0..150, 300..400]);
}

#[test]
fn a_deferred_writer_keeps_its_image_and_publishes_only_when_asked() {
    let writer = Seen { read: true, writes: true, fresh: true, ..Seen::default() };
    // Today a writer gathers and scatters every batch, fresh or not.
    assert_eq!(moves(writer, false), Moves { gather: true, after: true, before: false });
    // Deferred, a fresh writer only runs; an image ahead of its pages never
    // goes back to them.
    assert_eq!(moves(writer, true), Moves::default());
    let ahead = Seen { fresh: false, current: true, ..writer };
    assert_eq!(moves(ahead, true), Moves::default());
    assert_eq!(moves(ahead, false), Moves { gather: false, after: true, before: false });
    // A reader gathers again where a publication lands on its pages.
    let reader = Seen { read: true, fresh: true, ..Seen::default() };
    assert_eq!(moves(reader, true), Moves::default());
    assert!(moves(Seen { touched: true, ..reader }, true).gather);
    // A published image the batch does not bind only lands.
    let published = Seen { published: true, touched: true, ..Seen::default() };
    assert_eq!(moves(published, true), Moves { gather: false, after: false, before: true });
}

#[test]
fn a_publication_lands_on_other_images_and_not_back_on_its_own() {
    let whole = Footprint::whole;
    let published = [Some(0x10000), Some(0x20000)];
    let sharing = [Some(0x20000), Some(0x30000)];
    let landing = Landing::new([whole(&published)]);
    // Its pages hold what it does: gathering them back changes nothing.
    assert!(!landed_on(&landing, Some(whole(&published)), true));
    // An image sharing one of its pages reads what landed there.
    assert!(landed_on(&landing, Some(whole(&sharing)), false));
    assert!(!landed_on(&landing, Some(whole(&[Some(0x40000)])), false));
    // Two publications on one page: each lands on the other.
    let both = Landing::new([whole(&published), whole(&sharing)]);
    assert!(landed_on(&both, Some(whole(&published)), true));
    // A store to its own null page is dropped; unknown pages may be anywhere.
    let holed = [Some(0x50000), None];
    assert!(landed_on(&Landing::new([whole(&holed)]), Some(whole(&holed)), true));
    assert!(landed_on(&landing, None, false));
}

#[test]
fn a_scattered_image_keeps_its_record_only_over_pages_of_its_own() {
    let whole = Footprint::whole;
    // Two of its pages on one host page count as one landing.
    let image = [Some(0x10000), Some(0x10000), Some(0x20000)];
    let apart = [Some(0x30000)];
    let counts = Landing::new([whole(&image), whole(&apart)]);
    assert!(sole_lander(&counts, whole(&image)));
    assert!(sole_lander(&counts, whole(&apart)));
    let sharing = [Some(0x20000)];
    let counts = Landing::new([whole(&image), whole(&sharing)]);
    assert!(!sole_lander(&counts, whole(&image)));
    assert!(!sole_lander(&counts, whole(&sharing)));
    let holed = [Some(0x10000), None];
    assert!(!sole_lander(&Landing::new([whole(&holed)]), whole(&holed)));
}

/// Small images packed into one page, and a large one whose last page holds
/// the next image's bytes, land only on the bytes they cover (run 476).
#[test]
fn images_packed_into_one_page_land_only_on_their_own_bytes() {
    let page = [Some(0x10000)];
    let first = Footprint { pages: &page, first: 0x5000, size: 0x1000 };
    let second = Footprint { pages: &page, first: 0x6000, size: 0x1000 };
    let landing = Landing::new([first, second]);
    assert!(sole_lander(&landing, first));
    assert!(sole_lander(&landing, second));
    assert!(!landed_on(&Landing::new([first]), Some(second), false));
    // One byte in common is a landing.
    let overlapping = Footprint { pages: &page, first: 0x5fff, size: 0x10 };
    assert!(landed_on(&Landing::new([first]), Some(overlapping), false));
    assert!(!sole_lander(&Landing::new([first, overlapping]), first));
    // A large image ending 0x5a00 into its last page, and the image after it.
    let large_pages = [Some(0x20000), Some(0x30000), Some(0x40000)];
    let large = Footprint { pages: &large_pages, first: 0x5a00, size: 2 * 0x10000 };
    let next = Footprint { pages: &[Some(0x40000)], first: 0x6000, size: 0x1000 };
    assert!(!landed_on(&Landing::new([next]), Some(large), false));
    assert!(sole_lander(&Landing::new([large, next]), large));
    let touching = Footprint { pages: &[Some(0x40000)], first: 0x5000, size: 0x1000 };
    assert!(landed_on(&Landing::new([touching]), Some(large), false));
    // A null tile past its last byte is not one of its pages.
    let short = Footprint { pages: &[Some(0x50000), None], first: 0, size: 0x1000 };
    assert!(sole_lander(&Landing::new([short]), short));
}

#[test]
fn a_sole_lander_takes_a_fresh_record_when_it_had_none_over_its_pages() {
    let pages = [Some(0x10000), Some(0x20000)];
    assert_eq!(takeback(Some(&pages), &pages), Takeback::Same);
    // A render target the GPU only wrote never gathered.
    assert_eq!(takeback(None, &pages), Takeback::Fresh);
    // Its pages moved since its last gather.
    assert_eq!(takeback(Some(&[Some(0x30000), Some(0x20000)]), &pages), Takeback::Fresh);
}

mod gpu {
    use super::super::super::{Images, Texture, color_plane};
    use super::*;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    fn hardware_device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
        let mut index = 0;
        while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
            index += 1;
            if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 != 0) {
                continue;
            }
            let mut device = None;
            if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok() {
                return device;
            }
        }
        None
    }

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if kind == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let state = match kind {
            D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
            _ => D3D12_RESOURCE_STATE_COMMON,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut native = None;
        unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut native).unwrap();
        }
        native.unwrap()
    }

    fn mapped(resource: &ID3D12Resource, bytes: usize) -> &'static mut [u8] {
        let mut data = core::ptr::null_mut();
        unsafe { resource.Map(0, None, Some(&mut data)).unwrap() };
        unsafe { std::slice::from_raw_parts_mut(data.cast(), bytes) }
    }

    /// Each list is its own submission, as in the queue copies, so buffer
    /// states decay between the dispatch and the copies around it.
    fn run(device: &ID3D12Device, lists: &[&dyn Fn(&ID3D12GraphicsCommandList)]) {
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap();
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut keep = Vec::new();
        for fill in lists {
            let (allocator, list) = writeback::recording(device, D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            fill(&list);
            unsafe {
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            }
            keep.push((allocator, list));
        }
        unsafe {
            queue.Signal(&fence, 1).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            CloseHandle(event).unwrap();
        }
    }

    /// The dispatch moves exactly the bytes the copy runs move, in both
    /// directions, from a page buffer the texture starts partway into, with
    /// separable address terms and with a run table.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn dispatch_moves_the_same_bytes_as_the_copy_runs() {
        let Some(device) = hardware_device() else {
            eprintln!("skipped: no hardware adapter");
            return;
        };
        let images = Arc::new(Images::default());
        let mut dispatched = 0;
        for (format, width, height, mips, layout) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM, 300, 77, 9, 0x105),
            (DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 0x10a),
            (DXGI_FORMAT_BC1_UNORM, 260, 132, 9, 0x105),
            (DXGI_FORMAT_BC7_UNORM, 512, 256, 10, 0x10a),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 70, 33, 7, 0x105),
            (DXGI_FORMAT_R8_UNORM, 300, 77, 1, 0x10a),
            // Linear: no address table, so a run table.
            (DXGI_FORMAT_R8G8B8A8_UNORM, 300, 300, 1, 0x100),
        ] {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: width,
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: mips,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(layout),
                ..Default::default()
            };
            let plane = color_plane(&desc).expect("a supported layout");
            // The texture starts 4 KiB into its first page, as a queue backing allows.
            let subpage = 4096_u64;
            let mut guest = vec![0u8; usize::try_from(plane.size + subpage).unwrap()];
            guest.iter_mut().enumerate().for_each(|(i, b)| *b = (i.wrapping_mul(2_654_435_761) >> 11) as u8);
            let memory = unsafe {
                VirtualAlloc(None, plane.size as usize + (1 << 16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
            };
            assert!(!memory.is_null());
            let address = (memory as u64).next_multiple_of(plane.alignment);
            let texture = Texture::new(&device, &images, address, &desc, None).expect("placed texture");
            let pages_bytes = guest.len() as u64;
            let pages = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, pages_bytes);
            let source = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, pages_bytes);
            mapped(&source, guest.len()).copy_from_slice(&guest);
            for (level, mip) in texture.mips.iter().enumerate() {
                let start = subpage + mip.source.start;
                let length = mip.source.end - mip.source.start;
                let mut found = Vec::new();
                runs(0..length, 0..mip.bytes, |visit| texture.layout_runs(level, visit), |run| found.push(run))
                    .unwrap();
                let Some(detiled) = detile::prepare(&device, &texture, level, false, || Ok(found.clone())).unwrap()
                else {
                    continue;
                };
                dispatched += 1;
                let pitch = mip.footprint.Footprint.RowPitch;
                let tiled = &guest[start as usize..(start + length) as usize];
                let mut expected = vec![0u8; mip.bytes as usize];
                for r in &found {
                    let [t, l, n] = [r.tiled, r.linear, r.bytes].map(|v| v as usize);
                    expected[l..l + n].copy_from_slice(&tiled[t..t + n]);
                }
                // Gather into a footprint 256 bytes into the scratch buffer.
                let offset = 256_u64;
                let scratch = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, offset + mip.bytes);
                let read = buffer(&device, D3D12_HEAP_TYPE_READBACK, offset + mip.bytes);
                let cleared = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, pages_bytes);
                let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, pages_bytes);
                run(
                    &device,
                    &[
                        &|list| unsafe { list.CopyBufferRegion(&pages, 0, &source, 0, pages_bytes) },
                        &|list| {
                            detile::record(
                                list,
                                &detiled,
                                (&pages, subpage, start),
                                (&scratch, offset, pitch),
                                true,
                                None,
                            )
                            .unwrap()
                        },
                        &|list| unsafe { list.CopyBufferRegion(&read, 0, &scratch, 0, offset + mip.bytes) },
                        &|list| {
                            detile::record(
                                list,
                                &detiled,
                                (&cleared, subpage, start),
                                (&scratch, offset, pitch),
                                false,
                                None,
                            )
                            .unwrap()
                        },
                        &|list| unsafe { list.CopyBufferRegion(&back, 0, &cleared, 0, pages_bytes) },
                    ],
                );
                let linear = &mapped(&read, (offset + mip.bytes) as usize)[offset as usize..];
                let what = format!("format {} layout {layout:#x} subresource {level}", format.0);
                for r in &found {
                    let [l, n] = [r.linear, r.bytes].map(|v| v as usize);
                    assert_eq!(linear[l..l + n], expected[l..l + n], "gather, {what}");
                }
                let scattered = &mapped(&back, guest.len())[start as usize..(start + length) as usize];
                let mut written = vec![false; length as usize];
                for r in &found {
                    let [t, n] = [r.tiled, r.bytes].map(|v| v as usize);
                    assert_eq!(scattered[t..t + n], tiled[t..t + n], "scatter, {what}");
                    written[t..t + n].fill(true);
                }
                assert!(
                    written.iter().zip(scattered).all(|(&w, &b)| w || b == 0),
                    "scatter wrote outside its runs, {what}"
                );
            }
            drop(texture);
            unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
        }
        assert!(dispatched > 0, "no mip was large enough to dispatch");
    }

    /// A gated scatter writes the pages only when its bitmap bit or the
    /// unknown bit is set, and a gated mip gets the kernel however few its runs.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn a_gated_scatter_writes_only_when_its_bit_or_the_unknown_bit_is_set() {
        let Some(device) = hardware_device() else {
            eprintln!("skipped: no hardware adapter");
            return;
        };
        let images = Arc::new(Images::default());
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 9,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let plane = color_plane(&desc).expect("a supported layout");
        let memory =
            unsafe { VirtualAlloc(None, plane.size as usize + (1 << 16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let address = (memory as u64).next_multiple_of(plane.alignment);
        let texture = Texture::new(&device, &images, address, &desc, None).expect("placed texture");
        let found = |level: usize| {
            let mip = &texture.mips[level];
            let mut found = Vec::new();
            runs(
                0..mip.source.end - mip.source.start,
                0..mip.bytes,
                |visit| texture.layout_runs(level, visit),
                |run| found.push(run),
            )
            .unwrap();
            found
        };
        // The last mip has too few runs for the kernel unless gated.
        let small = texture.mips.len() - 1;
        assert!(detile::prepare(&device, &texture, small, false, || Ok(found(small))).unwrap().is_none());
        for level in [0, small] {
            let mip = &texture.mips[level];
            let detiled = detile::prepare(&device, &texture, level, true, || Ok(found(level))).unwrap();
            let detiled = detiled.unwrap_or_else(|| panic!("no kernel for gated mip {level}"));
            let length = mip.source.end - mip.source.start;
            let source = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, mip.bytes);
            mapped(&source, mip.bytes as usize).fill(0xa5);
            let scratch = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, mip.bytes);
            let bitmap_bytes = 64_u64;
            let pitch = mip.footprint.Footprint.RowPitch;
            // (unknown bit, bit 37, gate on bit 37) and whether the pages are written.
            for (unknown, named, written) in [(false, false, false), (false, true, true), (true, false, true)] {
                let words: [u32; 16] = core::array::from_fn(|i| match i {
                    0 => u32::from(unknown),
                    1 => u32::from(named) << 5,
                    _ => 0,
                });
                let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bitmap_bytes);
                mapped(&upload, bitmap_bytes as usize).copy_from_slice(bytemuck_words(&words));
                let bitmap = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, bitmap_bytes);
                // The whole plane: a separable table places the mip by its offset in it.
                let pages = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, plane.size);
                let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, plane.size);
                run(
                    &device,
                    &[
                        &|list| unsafe {
                            list.CopyBufferRegion(&scratch, 0, &source, 0, mip.bytes);
                            list.CopyBufferRegion(&bitmap, 0, &upload, 0, bitmap_bytes);
                        },
                        &|list| {
                            let to = (&pages, 0, mip.source.start);
                            detile::record(list, &detiled, to, (&scratch, 0, pitch), false, Some((&bitmap, 37)))
                                .unwrap()
                        },
                        &|list| unsafe { list.CopyBufferRegion(&back, 0, &pages, 0, plane.size) },
                    ],
                );
                let mip_bytes = &mapped(&back, plane.size as usize)[mip.source.start as usize..][..length as usize];
                let any = mip_bytes.iter().any(|&b| b != 0);
                assert_eq!(any, written, "mip {level}, unknown {unknown}, bit {named}");
            }
        }
        drop(texture);
        unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
    }

    /// A title can unmap pages under a texture its queued work no longer
    /// reads (a streamed-out mip). The gather still reads the whole texture
    /// through the page buffer, so a page null-bound behind it must read as
    /// zeros, as D3D12 promises for a null tile, and not fault the GPU.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn a_gather_over_a_null_bound_page_reads_zeros() {
        let Some(device) = hardware_device() else {
            eprintln!("skipped: no hardware adapter");
            return;
        };
        let images = Arc::new(Images::default());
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
        let plane = color_plane(&desc).expect("a supported layout");
        let memory =
            unsafe { VirtualAlloc(None, plane.size as usize + (1 << 16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let address = (memory as u64).next_multiple_of(plane.alignment);
        let texture = Texture::new(&device, &images, address, &desc, None).expect("placed texture");
        let mip = &texture.mips[0];
        let length = mip.source.end - mip.source.start;
        let mut found = Vec::new();
        runs(0..length, 0..mip.bytes, |visit| texture.layout_runs(0, visit), |run| found.push(run)).unwrap();
        let detiled = detile::prepare(&device, &texture, 0, false, || Ok(found.clone())).unwrap().expect("a kernel");
        let pitch = mip.footprint.Footprint.RowPitch;
        // As in the game: a six-page buffer, the mip 0x16000 into it, the
        // first two pages from one imported host window and the rest from
        // another, at the tiles they held there.
        let tiles = 6_u32;
        let base = 0x16000_u64;
        let bytes = u64::from(tiles) * 65536;
        let pages = {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut native: Option<ID3D12Resource> = None;
            unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut native).unwrap() };
            native.unwrap()
        };
        let window = 256_usize << 20;
        let imported = |fill: u8| {
            let host = unsafe { VirtualAlloc(None, window, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
            assert!(!host.is_null());
            unsafe { std::slice::from_raw_parts_mut(host.cast::<u8>(), window) }.fill(fill);
            let api: ID3D12Device13 = device.cast().unwrap();
            let heap: ID3D12Heap = unsafe { api.OpenExistingHeapFromAddress1(host, window) }.unwrap();
            (host, heap)
        };
        let (first_host, first) = imported(0xa5);
        let (second_host, second) = imported(0xa5);
        let queue = |kind| -> ID3D12CommandQueue {
            unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }) }
                .unwrap()
        };
        let title = queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
        let init = queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
        let bind = |queue: &ID3D12CommandQueue, first: u32, count: u32, heap: Option<&ID3D12Heap>, at: u32| unsafe {
            let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
            queue.UpdateTileMappings(
                &pages,
                1,
                Some(&D3D12_TILED_RESOURCE_COORDINATE { X: first, ..Default::default() }),
                Some(&D3D12_TILE_REGION_SIZE { NumTiles: count, ..Default::default() }),
                heap,
                1,
                Some(&flag),
                Some(&at),
                Some(&count),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        };
        bind(&title, 0, 1, Some(&first), 2661);
        bind(&title, 1, 1, Some(&first), 2668);
        bind(&title, 2, 4, Some(&second), 701);
        let scratch = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, mip.bytes);
        let read = buffer(&device, D3D12_HEAP_TYPE_READBACK, mip.bytes);
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut keep = Vec::new();
        let mut submit = |fill: &dyn Fn(&ID3D12GraphicsCommandList)| {
            let (allocator, list) = writeback::recording(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            fill(&list);
            unsafe {
                list.Close().unwrap();
                title.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            }
            keep.push((allocator, list));
        };
        // The CPU unmap: the second page goes null on the provider's
        // initialization queue, which the title's queue then waits for.
        unsafe {
            title.Signal(&fence, 1).unwrap();
            init.Wait(&fence, 1).unwrap();
        }
        bind(&init, 1, 1, None, 0);
        unsafe {
            init.Signal(&fence, 2).unwrap();
            title.Wait(&fence, 2).unwrap();
        }
        submit(&|list| {
            detile::record(list, &detiled, (&pages, base, base + mip.source.start), (&scratch, 0, pitch), true, None)
                .unwrap()
        });
        submit(&|list| unsafe { list.CopyBufferRegion(&read, 0, &scratch, 0, mip.bytes) });
        unsafe {
            title.Signal(&fence, 10).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(10, event).unwrap();
            WaitForSingleObject(event, 10_000);
            CloseHandle(event).unwrap();
        }
        let removed = unsafe { device.GetDeviceRemovedReason() };
        assert!(removed.is_ok(), "the gather over a null page removed the device: {removed:?}");
        let linear = mapped(&read, mip.bytes as usize);
        for r in &found {
            for i in 0..r.bytes {
                let at = base + mip.source.start + r.tiled + i;
                let want = if (65536..131072).contains(&at) { 0 } else { 0xa5 };
                assert_eq!(linear[(r.linear + i) as usize], want, "byte at {at:#x}");
            }
        }
        drop((pages, first, second, keep));
        for host in [first_host, second_host] {
            unsafe { VirtualFree(host, 0, MEM_RELEASE).unwrap() };
        }
        drop(texture);
        unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
    }

    /// Every batch made a new allocator and list for each of its publication,
    /// gather and scatter: ~0.3 ms each in vkd3d-proton (run 362). A batch's
    /// recordings go back to its queue when its copies are dropped, after
    /// their fence, and the next batch records into them again.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn a_batch_records_into_the_lists_an_earlier_batch_gave_back() {
        let Some(device) = hardware_device() else {
            eprintln!("skipped: no hardware adapter");
            return;
        };
        let recordings = Arc::new(Recordings::default());
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let target = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256);
        let source = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 256);
        let queue: ID3D12CommandQueue =
            unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }) }
                .unwrap();
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut lists = Vec::new();
        for value in 1..=3 {
            let mut copies = QueuedCopies::default();
            let list = recordings.list(&device, kind, &mut copies).unwrap();
            // Held, so a list made new cannot reuse a freed one's address.
            lists.push(list.clone());
            unsafe {
                list.CopyBufferRegion(&target, 0, &source, 0, 256);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, value).unwrap();
                let event = CreateEventW(None, false, false, None).unwrap();
                fence.SetEventOnCompletion(value, event).unwrap();
                WaitForSingleObject(event, INFINITE);
                CloseHandle(event).unwrap();
            }
            copies.give_back(&recordings);
            drop(copies);
        }
        assert!(lists.iter().all(|list| list.as_raw() == lists[0].as_raw()), "one list, recorded three times");
        // Copies that never recorded, as after a failure, give nothing back.
        let mut copies = QueuedCopies::default();
        let open = recordings.list(&device, kind, &mut copies).unwrap();
        drop(copies);
        assert_ne!(recordings.list(&device, kind, &mut QueuedCopies::default()).unwrap().as_raw(), open.as_raw());
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
    }

    fn bytemuck_words(words: &[u32; 16]) -> &[u8] {
        // SAFETY: a u32 array is plain bytes, read for its own length.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), 64) }
    }
}

/// A mip whose runs cover its whole range is rewritten by the kernel, so its
/// staging needs none of the pages' old bytes (run 383: 13 GB per 10 s read
/// over the bus for them). Gaps, and gated moves, still take the old bytes.
#[test]
fn only_mips_the_kernel_leaves_gaps_in_take_the_pages_bytes_first() {
    let mips = || [(0..100, true), (100..150, false), (140..160, true), (200..300, true)].into_iter();
    assert_eq!(kept(mips(), false), vec![100..150]);
    assert_eq!(kept(mips(), true), vec![0..160, 200..300]);
    assert!(kept([(0..64, true)].into_iter(), false).is_empty());
}

#[test]
fn a_tables_coverage_is_the_bytes_of_its_runs() {
    // (page-order offset, footprint offset, bytes) triples.
    assert_eq!(detile::covered(&[0, 0, 16, 32, 16, 8, 64, 24, 40]), 64);
    assert_eq!(detile::covered(&[]), 0);
}

/// Run 511: a 2560x1440 target that starts and ends inside shared pages was
/// watched and noted by whole page, so its neighbours' publications had it
/// gather again. Its runs are its own bytes.
#[test]
fn an_image_watches_and_notes_only_its_own_bytes() {
    let pages = [Some(0x10000), Some(0x20000), None, Some(0x40000), Some(0x60000)];
    let image = Footprint { pages: &pages, first: 0x9000, size: 4 * 65536 };
    assert_eq!(host_byte_runs(image), [0x19000..0x30000, 0x40000..0x50000, 0x60000..0x69000]);
    let packed = Footprint { pages: &pages[..1], first: 0x5000, size: 0x1000 };
    assert_eq!(host_byte_runs(packed), [0x15000..0x16000]);
}

/// An image whose watch says written gathers again only if its own bytes
/// changed (run 530: 4,700 images per 10 s gathered for a watch alone).
#[test]
fn an_images_digest_reads_only_its_own_bytes() {
    let mut memory = vec![7u8; 4 * 65536];
    let base = (memory.as_ptr() as u64).next_multiple_of(65536);
    let pages = [Some(base), Some(base + 65536)];
    let image = Footprint { pages: &pages, first: 0x8000, size: 0x10000 };
    let start = memory.as_ptr() as u64;
    let offset = |address: u64| usize::try_from(address - start).unwrap();
    let digest = |memory: &[u8]| {
        // Hash the selected runs from the test allocation. Miri can check the
        // ranges but cannot install the Windows handler for guarded reads.
        let mut hasher = Hasher::new();
        for run in host_byte_runs(Footprint { ..image }) {
            hasher.update(&memory[offset(run.start)..offset(run.end)]);
        }
        let value = hasher.finish();
        #[cfg(not(miri))]
        assert_eq!(same_bytes::digest_footprint(Footprint { ..image }), Some(value));
        value
    };
    let before = digest(&memory);
    // A neighbour's byte in the first page changes nothing.
    memory[offset(base + 0x7fff)] = 9;
    assert_eq!(digest(&memory), before);
    // One of its own does.
    memory[offset(base + 65536 + 0x10)] = 9;
    assert_ne!(digest(&memory), before);
}
