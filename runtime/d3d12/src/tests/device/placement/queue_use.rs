use super::*;
use std::cell::Cell;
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
    assert_eq!(images.at_head(&[1], true, waiting, read).unwrap_err().code(), E_NOTIMPL);
    assert!(lock(&images.busy).is_empty());
    images
        .at_head(
            &[1],
            true,
            || Ok(()),
            || {
                assert!(lock(&images.busy).contains(&1));
                backing.set(7);
                Ok(())
            },
        )
        .unwrap();
    assert!(images.at_head(&[1], true, waiting, read).is_ok());
}

#[test]
fn disjoint_queues_can_gather_concurrently_and_a_failed_batch_releases_its_images() {
    let images = Images::default();
    assert!(
        images
            .at_head(
                &[1, 2],
                true,
                || Ok(()),
                || {
                    images.at_head(
                        &[3],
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
        &[1],
        false,
        || Ok(()),
        || {
            // A second call with hold=false does not wait for the first
            // call's images.
            images.at_head(&[1], false, || Ok(()), || Ok(())).unwrap();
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
        &[1],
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
        let copies = regather(&gate, || Ok(QueuedCopies::default()), || panic!("a queue for no copies")).unwrap();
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
        let kept = regather(&gate, move || Ok(copies), || Ok(queue(&device))).unwrap();
        reach(&done, 2);
        assert!(mapped(&seen).iter().all(|&byte| byte == 7), "the image holds what the pages held after the wait");
        drop(kept);
    }
}
