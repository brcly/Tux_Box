use super::{lists_of, unfinished};

#[test]
fn only_commands_started_and_not_finished_are_named_oldest_first() {
    // 1 finished, 2 and 5 running, 3 never reached, 4 slot reused by a later id.
    let slot = |id| match id {
        1 => (1, 1),
        2 => (2, 0),
        3 => (0, 0),
        4 => (9, 9),
        5 => (5, 1),
        _ => (0, 0),
    };
    assert_eq!(unfinished([5, 4, 3, 2, 1, 0].into_iter(), slot), [2, 5]);
}

#[test]
fn every_unfinished_command_is_counted_by_list() {
    // Run 249 had 140 unfinished commands, and the report named only the
    // oldest 48, all of one list: the rest, on any queue, went unnamed.
    let found = [
        (10, 0xa, "draw", Some("PS 1 MS 2")),
        (11, 0xa, "draw", Some("PS 3 MS 4")),
        (12, 0xb, "dispatch", Some("CS 5")),
        (13, 0xa, "draw", Some("PS 3 MS 4")),
        (14, 0xb, "dispatch", None),
    ];
    assert_eq!(
        lists_of(found),
        [
            "list 0xa: 3 unfinished, #10..#13: draw PS 3 MS 4 x2, draw PS 1 MS 2 x1",
            "list 0xb: 2 unfinished, #12..#14: dispatch CS 5 x1, dispatch unnamed pipeline x1",
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn gpu_markers_land_in_the_ring() {
    use super::{create, write};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    let mut device: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
        return;
    }
    let device = device.unwrap();
    let ring = create(&device).unwrap();
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList2 =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        write(&list, ring.address + 8, 1, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN);
        write(&list, ring.address + 12, 1, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
        let words = ring.words as *const u32;
        assert_eq!((words.add(2).read_volatile(), words.add(3).read_volatile()), (1, 1));
    }
}

#[test]
fn recording_progress_distinguishes_the_tail_from_completion() {
    use super::recording_state;
    assert_eq!(recording_state(8, 12, (0, 0), (0, 0)), "unreached");
    assert_eq!(recording_state(8, 12, (8, 8), (0, 0)), "entered");
    assert_eq!(recording_state(8, 12, (8, 8), (12, 12)), "finished");
    assert_eq!(recording_state(8, 12, (8, 8), (12, 0)), "tail reached");
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn submitted_list_markers_survive_native_reset() {
    use super::{begin_list, end_list, submitted};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    if !super::enabled() || !crate::diagnostics::copy_trace::enabled() {
        return;
    }
    let mut device: Option<ID3D12Device> = None;
    unsafe {
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, ty, &allocator, None).unwrap();
        let first = begin_list(&list, ty);
        assert_ne!(first, 0);
        end_list(&list, first);
        list.Close().unwrap();
        let base = list.cast::<ID3D12CommandList>().unwrap();
        let original = submitted(&base);
        assert_eq!(original.first, first);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&fence, 1).unwrap();
        queue.ExecuteCommandLists(&[Some(base.clone())]);
        queue.Signal(&fence, 2).unwrap();
        let other: ID3D12CommandAllocator = device.CreateCommandAllocator(ty).unwrap();
        list.Reset(&other, None).unwrap();
        let second = begin_list(&list, ty);
        end_list(&list, second);
        list.Close().unwrap();
        let later = submitted(&base);
        assert!(later.first > original.last);
        let ring = super::ring(&list).unwrap();
        assert_ne!(ring.slot(original.first).0, first);
        fence.Signal(1).unwrap();
        fence.SetEventOnCompletion(2, Default::default()).unwrap();
        assert_eq!(ring.slot(original.last).1, original.last);
        assert_ne!(ring.slot(later.last).1, later.last);
        original.report(0, 1, 0);
        later.report(0, 2, 0);
    }
}
