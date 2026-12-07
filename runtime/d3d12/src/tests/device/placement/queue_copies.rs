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
fn staged_scatter_copies_exactly_the_bytes_the_runs_cover() {
    // Two runs that touch and one apart, out of order: two copies.
    let runs = [
        Run { tiled: 64, linear: 0, bytes: 64 },
        Run { tiled: 0, linear: 64, bytes: 64 },
        Run { tiled: 256, linear: 128, bytes: 32 },
    ];
    assert_eq!(detile::written_by_runs(&runs), [0..128, 256..288]);
    // A gap the runs leave (padding, another image's bytes) is not copied.
    assert_eq!(detile::merged(vec![0..4, 8..12, 4..6, 10..10]), [0..6, 8..12]);
}

#[test]
fn staged_scatter_covers_what_the_separable_kernel_writes() {
    // shape: low, columns, runBytes, rowBytes. Columns 0x00 and 0x20, rows
    // 0x00 and 0x40, no low bits: 16 bytes at each sum.
    let written = detile::written_separable(&[0x00, 0x20, 0x00, 0x40], [0x10, 2, 16, 32]);
    assert_eq!(written, [0x00..0x10, 0x20..0x30, 0x40..0x50, 0x60..0x70]);
    // The low bit interleaves: (c & !low) + (r & !low) + ((c ^ r) & low).
    // A 12-byte row ends with a 4-byte run.
    let written = detile::written_separable(&[0x00, 0x10, 0x00, 0x30], [0x10, 2, 8, 12]);
    assert_eq!(written, [0x00..0x08, 0x10..0x14, 0x20..0x24, 0x30..0x38]);
    // Fewer words than columns: nothing.
    assert!(detile::written_separable(&[0x00], [0x10, 2, 8, 12]).is_empty());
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
        let (mut dispatched, mut staged_runs, mut unified) = (0, 0, 0);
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
                let Some(detiled) = detile::prepare(&device, &texture, level, || Ok(found.clone())).unwrap() else {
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
                            detile::record(list, &detiled, (&pages, subpage, start), (&scratch, offset, pitch), true)
                                .unwrap()
                        },
                        &|list| unsafe { list.CopyBufferRegion(&read, 0, &scratch, 0, offset + mip.bytes) },
                        &|list| {
                            detile::record(list, &detiled, (&cleared, subpage, start), (&scratch, offset, pitch), false)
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
                if !staged::applies(&detiled.1) {
                    unified += 1;
                    continue;
                }
                // Staged through card memory: the table names exactly the
                // runs' bytes, and the pages end up the same, byte for byte.
                let base = detile::page_base(&detiled.1, subpage, start).unwrap();
                let named: Vec<_> = detiled.1.written.iter().map(|r| r.start + base..r.end + base).collect();
                let covered =
                    detile::merged(found.iter().map(|r| start + r.tiled..start + r.tiled + r.bytes).collect());
                assert_eq!(named, covered, "staged ranges, {what}");
                let queue_scratch = QueueScratch::default();
                let staged_pages = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, pages_bytes);
                let staged_back = buffer(&device, D3D12_HEAP_TYPE_READBACK, pages_bytes);
                run(
                    &device,
                    &[
                        &|list| {
                            let mut states = States(Vec::new());
                            // The queue's scratch keeps the staging buffer.
                            staged::scatter_mip(
                                list,
                                &mut states,
                                (&device, &queue_scratch),
                                &detiled,
                                (&staged_pages, subpage, start),
                                (&scratch, offset, pitch),
                            )
                            .unwrap();
                            states.finish(list);
                        },
                        &|list| unsafe { list.CopyBufferRegion(&staged_back, 0, &staged_pages, 0, pages_bytes) },
                    ],
                );
                staged_runs += 1;
                assert!(
                    mapped(&staged_back, guest.len()) == mapped(&back, guest.len()),
                    "a staged scatter wrote other bytes than the direct one, {what}"
                );
            }
            drop(texture);
            unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
        }
        assert!(dispatched > 0, "no mip was large enough to dispatch");
        if unified > 0 {
            eprintln!("staged scatters not checked for {unified} mips: the GPU's memory is the system's");
        }
        assert!(staged_runs == 0 || unified == 0, "one device both staged and did not");
    }
}
