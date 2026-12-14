use super::*;

#[test]
fn accumulate_counts_calls_and_saturates_inverted_timestamps() {
    let mut totals = Totals::default();
    let labels = [Arc::from("VS a PS b"), Arc::from("CS c"), Arc::from("VS a PS b")];
    let stamps = [100, 350, 500, 400, 1000, 1250];
    accumulate(&mut totals, "direct", &labels, &[0; 3], &stamps, 1_000_000);
    assert_eq!(totals.frequency, 1_000_000);
    assert_eq!(totals.window_ticks, 500);
    assert_eq!(
        totals.by_label.get(&("direct", Arc::from("VS a PS b"))).map(|entry| (entry.calls, entry.ticks)),
        Some((2, 500))
    );
    assert_eq!(
        totals.by_label.get(&("direct", Arc::from("CS c"))).map(|entry| (entry.calls, entry.ticks)),
        Some((1, 0))
    );
}

#[test]
fn format_window_ranks_pipelines_by_descending_gpu_time() {
    let mut totals = Totals::default();
    let labels = [Arc::from("CS slow"), Arc::from("VS fast"), Arc::from("CS slow")];
    let stamps = [0, 3_000, 3_000, 3_500, 4_000, 5_000];
    accumulate(&mut totals, "direct", &labels, &[0; 3], &stamps, 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(lines[0], "gpu timing window=10.0s timed_us=4500 timed_us_per_s=450 pipelines=2");
    assert_eq!(lines[1], "gpu pso CS slow queue=direct calls=2 total_us=4000 mean_us=2000");
    assert_eq!(lines[2], "gpu pso VS fast queue=direct calls=1 total_us=500 mean_us=500");
}

#[test]
fn a_pipeline_reports_the_groups_its_dispatches_ran() {
    let mut totals = Totals::default();
    let labels = [Arc::from("CS skin"), Arc::from("CS skin"), Arc::from("VS draw"), Arc::from("CS skin")];
    // Group counts; zero is a call whose size is not known (a draw, an indirect dispatch).
    let groups = [40, 120, 0, 0];
    let stamps = [0, 100, 100, 300, 300, 400, 400, 500];
    accumulate(&mut totals, "direct", &labels, &groups, &stamps, 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(
        lines[1],
        "gpu pso CS skin queue=direct calls=3 total_us=400 mean_us=133 groups_mean=80 groups_max=120 sized=2"
    );
    assert_eq!(lines[2], "gpu pso VS draw queue=direct calls=1 total_us=100 mean_us=100");
}

#[test]
fn a_pipeline_on_two_queue_types_reports_each_queue_apart() {
    let mut totals = Totals::default();
    let skin = [Arc::from("CS skin")];
    accumulate(&mut totals, "direct", &skin, &[8], &[0, 300], 1_000_000);
    accumulate(&mut totals, "compute", &skin, &[8], &[0, 100], 1_000_000);
    let lines = format_window(&totals, 10.0);
    assert_eq!(lines[0], "gpu timing window=10.0s timed_us=400 timed_us_per_s=40 pipelines=2");
    assert_eq!(
        lines[1],
        "gpu pso CS skin queue=direct calls=1 total_us=300 mean_us=300 groups_mean=8 groups_max=8 sized=1"
    );
    assert_eq!(
        lines[2],
        "gpu pso CS skin queue=compute calls=1 total_us=100 mean_us=100 groups_mean=8 groups_max=8 sized=1"
    );
}

#[test]
fn a_marker_is_named_by_the_pipeline_label_or_its_address() {
    let label: std::sync::Arc<str> = std::sync::Arc::from("CS 8ae931bd request=feb4");
    assert_eq!(super::marker_text(Some(&label), 0x1234), b"CS 8ae931bd request=feb4");
    assert_eq!(super::marker_text(None, 0x1234), b"pipeline 0x1234");
}

#[test]
#[cfg_attr(miri, ignore = "runs a native D3D12 queue")]
fn timestamp_storage_is_reused_only_after_reset_and_fence_collection() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::core::Interface;
    let mut device: Option<ID3D12Device> = None;
    unsafe {
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, ty, &alloc, None).unwrap();
        let pool = TimerPool::default();
        let mut timer = pool.acquire(&list, "direct").unwrap();
        let heap = timer.lease.storage.heap.clone();
        let readback = timer.lease.storage.readback.clone();
        let index = timer.begin(&list, None, 1, 0).unwrap();
        timer.end(&list, index);
        timer.resolve(&list);
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let frequency = queue.GetTimestampFrequency().unwrap();
        let batch = timer.batch(frequency).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        let other: ID3D12CommandAllocator = device.CreateCommandAllocator(ty).unwrap();
        list.Reset(&other, None).unwrap();
        drop(timer);
        let overlapping = pool.acquire(&list, "direct").unwrap();
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
        assert_ne!(overlapping.lease.storage.heap, heap);
        assert_ne!(overlapping.lease.storage.readback, readback);
        let mut data = core::ptr::null_mut();
        readback.Map(0, None, Some(&mut data)).unwrap();
        let times = data.cast::<[u64; 2]>().read();
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
        assert!(times[0] > 0 && times[1] >= times[0]);
        batch.collect();
        let mut next = pool.acquire(&list, "direct").unwrap();
        assert_eq!(next.lease.storage.heap, heap);
        assert_eq!(next.lease.storage.readback, readback);
        let index = next.begin(&list, None, 2, 0).unwrap();
        next.end(&list, index);
        next.resolve(&list);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 2).unwrap();
        fence.SetEventOnCompletion(2, Default::default()).unwrap();
        next.batch(frequency).unwrap().collect();
        readback.Map(0, None, Some(&mut data)).unwrap();
        let later = data.cast::<[u64; 2]>().read();
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
        assert!(later[0] > times[1] && later[1] >= later[0]);
        // A closed recording may be resubmitted even after collection.
        assert_ne!(pool.acquire(&list, "direct").unwrap().lease.storage.heap, heap);
    }
}
