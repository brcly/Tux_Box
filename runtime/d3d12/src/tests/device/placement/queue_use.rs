use super::*;
use std::cell::Cell;

fn copying(images: &[usize]) -> Lease {
    Lease { copied: images.to_vec(), written: Vec::new() }
}
use windows::Win32::Foundation::E_NOTIMPL;

#[test]
fn a_batch_behind_a_wait_leaves_its_images_available_to_the_signaling_queue() {
    let images = Images::default();
    let backing = Cell::new(3);
    let read = || {
        assert_eq!(backing.get(), 7);
        Ok(())
    };
    let waiting = || if backing.get() == 7 { Ok(()) } else { Err(windows::core::Error::from_hresult(E_NOTIMPL)) };
    assert_eq!(images.at_head(&copying(&[1]), true, waiting, read).unwrap_err().code(), E_NOTIMPL);
    assert!(lock(&images.busy).is_empty());
    images
        .at_head(
            &copying(&[1]),
            true,
            || Ok(()),
            || {
                assert!(lock(&images.busy).contains(&1));
                backing.set(7);
                Ok(())
            },
        )
        .unwrap();
    assert!(images.at_head(&copying(&[1]), true, waiting, read).is_ok());
}

#[test]
fn disjoint_queues_can_gather_concurrently_and_a_failed_batch_releases_its_images() {
    let images = Images::default();
    assert!(
        images
            .at_head(
                &copying(&[1, 2]),
                true,
                || Ok(()),
                || {
                    images.at_head(
                        &copying(&[3]),
                        true,
                        || Ok(()),
                        || {
                            let held = lock(&images.busy);
                            assert!([1, 2, 3].iter().all(|key| held.contains(key)));
                            Err(windows::core::Error::from_hresult(E_FAIL))
                        },
                    )?;
                    Ok(())
                }
            )
            .is_err()
    );
    assert!(lock(&images.busy).is_empty());
}

#[test]
fn a_batch_holds_the_images_it_copies_or_writes_not_every_image_it_reads() {
    // Two queues' batches both read images 1 to 4 through one bindless heap.
    // One gathers image 2, the other writes image 3: neither waits for the
    // other. Holding every image read made each wait for the other's segment.
    let first = held_images([2], []);
    let second = held_images([], [3, 3]);
    assert_eq!((first.copied.as_slice(), first.written.as_slice()), (&[2][..], &[][..]));
    assert_eq!((second.copied.as_slice(), second.written.as_slice()), (&[][..], &[3][..]));
    let images = Images::default();
    images
        .at_head(
            &first,
            true,
            || Ok(()),
            || {
                images.at_head(
                    &second,
                    true,
                    || Ok(()),
                    || {
                        assert!(lock(&images.busy).contains(&2), "the gather still holds its image");
                        Ok(())
                    },
                )
            },
        )
        .unwrap();
    // An image both copied and written is copied.
    assert_eq!(held_images([4, 2], [2, 5]), Lease { copied: vec![2, 4], written: vec![5] });
    assert!(lock(&images.busy).is_empty());
}

#[test]
fn segments_that_only_write_an_image_share_it_and_a_copy_of_it_waits() {
    // The direct and compute queues both bind image 5 writable and neither
    // copies it: the title orders their writes, so neither waits (run 212:
    // 2–4 s of waiting per 10 s). A gather into 5 would overwrite what they
    // write, so it waits for both, and they wait for it.
    let writing = held_images([], [5]);
    let images = Images::default();
    images
        .at_head(
            &writing,
            true,
            || Ok(()),
            || {
                images.at_head(
                    &writing,
                    true,
                    || Ok(()),
                    || {
                        let busy = lock(&images.busy);
                        assert!(busy.blocks(&copying(&[5])), "a copy waits for the writers");
                        assert!(!busy.blocks(&writing), "another writer does not");
                        Ok(())
                    },
                )?;
                assert!(lock(&images.busy).blocks(&copying(&[5])), "one writer still holds it");
                Ok(())
            },
        )
        .unwrap();
    assert!(lock(&images.busy).is_empty());
    images
        .at_head(
            &copying(&[5]),
            true,
            || Ok(()),
            || {
                assert!(lock(&images.busy).blocks(&writing), "a writer waits for the copy");
                Ok(())
            },
        )
        .unwrap();
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_segment_after_a_wait_holds_what_its_regather_copies_not_every_image_read() {
    // The batch reads images 1 to 4 and writes 2; after its label wait the
    // regather copies only 4. Another queue gathering 3 meanwhile does not
    // wait for it.
    let mut copies = QueuedCopies::default();
    copies.moved.push(4);
    let held = regather_images(&held_images([], [2]), &Ok(copies));
    assert_eq!(held, Lease { copied: vec![4], written: vec![2] });
    let images = Images::default();
    images.at_head(&held, true, || Ok(()), || images.at_head(&copying(&[3]), true, || Ok(()), || Ok(()))).unwrap();
    // A regather that failed to record copies nothing.
    let failed = regather_images(&held_images([], [2]), &Err(E_FAIL.into()));
    assert_eq!(failed, held_images([], [2]));
    assert!(lock(&images.busy).is_empty());
}

#[test]
fn shared_format_views_gather_once_and_publish_through_a_writer() {
    let (reads, writes) = copy_views(
        [(1, "float"), (2, "other"), (1, "normalized")].into_iter(),
        [(1, "integer"), (1, "unsigned")].into_iter(),
        |&(image, _)| image,
        |_| true,
    );
    assert_eq!(reads, [(1, "integer"), (2, "other")]);
    assert_eq!(writes, [(1, "integer")]);
}

#[test]
fn known_writes_scatter_after_images_the_batch_only_may_write() {
    // Writers scatter in order, so where two share pages the later one's
    // bytes stay. One the batch only may write puts back the bytes it
    // gathered when the batch began, which must not cover a known write's.
    let (reads, writes) = copy_views(
        [(5, false)].into_iter(),
        [(1, true), (2, false), (3, true), (4, false)].into_iter(),
        |&(image, _)| image,
        |&(_, known)| known,
    );
    assert_eq!(writes, [(2, false), (4, false), (1, true), (3, true)]);
    // The gather and scatter use the same representative views.
    assert_eq!(reads, [(2, false), (4, false), (1, true), (3, true), (5, false)]);
}

#[test]
fn no_copy_batches_share_images_and_release_nothing_held() {
    let images = Images::default();
    let nested = images.at_head(
        &copying(&[1]),
        false,
        || Ok(()),
        || {
            // A second call with hold=false does not wait for the first
            // call's images.
            images.at_head(&copying(&[1]), false, || Ok(()), || Ok(())).unwrap();
            Ok(())
        },
    );
    // The nested call is reachable without deadlock; and the busy set is not
    // used for a non-holding batch.
    assert!(nested.is_ok());
    assert!(lock(&images.busy).is_empty());
}

#[test]
fn a_holding_batch_waits_for_a_non_holding_batch_and_releases_its_images() {
    let images = Images::default();
    let waiting = images.at_head(
        &copying(&[1]),
        true,
        || Ok(()),
        || {
            let held = lock(&images.busy);
            assert!(held.contains(&1));
            Err(windows::core::Error::from_hresult(E_FAIL))
        },
    );
    assert!(waiting.is_err());
    assert!(lock(&images.busy).is_empty());
}

/// A gather after a label wait, recorded once the queue has passed the wait.
mod regathers {
    use super::super::super::writeback;
    use super::*;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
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

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let state = match kind {
            D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
            _ => D3D12_RESOURCE_STATE_COMMON,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut native = None;
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut native) }
            .unwrap();
        native.unwrap()
    }

    fn mapped(resource: &ID3D12Resource) -> &'static mut [u8] {
        let mut data = core::ptr::null_mut();
        unsafe { resource.Map(0, None, Some(&mut data)).unwrap() };
        unsafe { std::slice::from_raw_parts_mut(data.cast(), 256) }
    }

    fn queue(device: &ID3D12Device) -> ID3D12CommandQueue {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        unsafe { device.CreateCommandQueue(&desc) }.unwrap()
    }

    fn copy(
        device: &ID3D12Device,
        to: &ID3D12Resource,
        from: &ID3D12Resource,
    ) -> (ID3D12CommandAllocator, ID3D12CommandList) {
        let (allocator, list) = writeback::recording(device, D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        unsafe {
            list.CopyBufferRegion(to, 0, from, 0, 256);
            list.Close().unwrap();
        }
        (allocator, list.cast().unwrap())
    }

    fn reach(fence: &ID3D12Fence, value: u64) {
        unsafe {
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(value, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            CloseHandle(event).unwrap();
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn the_waiting_queue_goes_on_after_the_regather_and_at_once_without_one() {
        let Some(device) = hardware_device() else {
            println!("no hardware adapter");
            return;
        };
        let title = queue(&device);
        let done: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let pages = buffer(&device, D3D12_HEAP_TYPE_UPLOAD);
        let image = buffer(&device, D3D12_HEAP_TYPE_DEFAULT);
        let seen = buffer(&device, D3D12_HEAP_TYPE_READBACK);
        let (_read_allocator, read) = copy(&device, &seen, &image);
        // The title queue's commands after the wait read the image.
        let behind = |gate: &ID3D12Fence, value| unsafe {
            title.Signal(gate, 1).unwrap();
            title.Wait(gate, 2).unwrap();
            title.ExecuteCommandLists(&[Some(read.clone())]);
            title.Signal(&done, value).unwrap();
        };
        // Nothing changed while it waited: the gate opens with no copy, and
        // no queue of the worker's own is made.
        let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        behind(&gate, 1);
        reach(&gate, 1);
        let copies =
            regather(&gate, || Ok(QueuedCopies::default()), || panic!("a queue for no copies"), &Default::default())
                .unwrap();
        assert!(copies.before.is_empty());
        reach(&done, 1);
        // The title wrote the pages while the queue waited: the commands
        // after the wait read them.
        mapped(&pages).fill(7);
        let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        behind(&gate, 2);
        reach(&gate, 1);
        let (_gather_allocator, gather) = copy(&device, &image, &pages);
        let mut copies = QueuedCopies::default();
        copies.before.push(gather);
        let kept = regather(&gate, move || Ok(copies), || Ok(queue(&device)), &Default::default()).unwrap();
        reach(&done, 2);
        assert!(mapped(&seen).iter().all(|&byte| byte == 7), "the image holds what the pages held after the wait");
        drop(kept);
    }
}

#[test]
fn after_its_copies_a_segment_keeps_only_what_it_writes_or_scatters() {
    // Image 1 is gathered and only read, 2 is gathered and may be written, 3
    // is scattered at the end, and 4 is only written.
    let lease = Lease { copied: vec![1, 2, 3], written: vec![4] };
    assert_eq!(lease.after_copies(&[2, 3, 4], &[3]), Lease { copied: vec![3], written: vec![2, 4] });
    // Nothing written or scattered leaves nothing held.
    assert_eq!(copying(&[1, 5]).after_copies(&[], &[]), Lease::default());
}

#[test]
fn once_its_copies_are_done_a_segment_lets_other_queues_copy_what_it_only_reads() {
    // Run 389: the queues' segments each copied about 20 of the same images
    // and held them through all their title work, so each queue waited for
    // the other's whole segment (18.9 s a minute on the direct queue). The
    // copies run first; past them an image the segment only reads is held no
    // more than one it reads without copying.
    let images = Images::default();
    let lease = Lease { copied: vec![1, 2], written: Vec::new() };
    let guest = lease.after_copies(&[2], &[]);
    images
        .at_head_then(
            &lease,
            true,
            Some(&guest),
            || Ok(()),
            |copies_done| {
                assert!(lock(&images.busy).blocks(&copying(&[1])), "the copies still run");
                copies_done();
                let busy = lock(&images.busy);
                assert!(!busy.blocks(&copying(&[1])), "another queue may copy an image only read");
                assert!(busy.blocks(&copying(&[2])), "not one this segment may write");
                assert!(!busy.blocks(&held_images([], [2])), "another writer still may");
                Ok(())
            },
        )
        .unwrap();
    assert!(lock(&images.busy).is_empty());
}
