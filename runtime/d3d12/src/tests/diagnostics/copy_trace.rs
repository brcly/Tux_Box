use super::*;

#[test]
fn queue_markers_distinguish_waiting_executing_and_retired_copies() {
    let mut history = History::default();
    history.submit("texture readback", 0xabc, 17);
    history.submit("texture gather", 0xdef, 18);
    for (done, expected) in [
        (0, Some((1, "waiting"))),
        (1, Some((1, "entered"))),
        (2, Some((2, "waiting"))),
        (3, Some((2, "entered"))),
        (4, None),
    ] {
        let front = history.front(done).map(|(entry, stage)| (entry.id, stage));
        assert_eq!(front, expected);
    }
}

#[test]
fn a_full_trace_preserves_the_front_and_reports_a_gap_before_later_entries() {
    let mut history = History::default();
    for _ in 0..=KEEP {
        history.submit("texture gather", 1, 1);
    }
    assert_eq!(history.front(1).unwrap().0.id, 1);
    let end = 2 * KEEP as u64;
    assert!(history.front(end).is_none());
    history.submit("texture readback", 2, 2);
    assert!(history.front(end + 1).is_none());
    assert_eq!(history.front(end + 2).unwrap().1, "waiting");
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn copy_queue_fence_marks_actual_queue_entry_and_retirement() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    if !*ENABLED {
        return;
    }
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: the output is initialized by D3D12, and the objects stay live until the queue drains.
    unsafe {
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            return;
        }
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .unwrap();
        let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let trace = QueueTrace::default();
        // Retire an earlier submission so loss reporting has a known predecessor.
        trace.around(&queue, "test predecessor", 0x122, 6, Vec::new, || {});
        let track = trace.0.get().unwrap().as_ref().unwrap();
        track.fence.SetEventOnCompletion(2, Default::default()).unwrap();
        queue.Wait(&gate, 1).unwrap();
        trace.around(&queue, "test readback", 0x123, 7, Vec::new, || queue.Wait(&gate, 2).unwrap());
        let waiting = track.fence.GetCompletedValue();
        gate.Signal(1).unwrap();
        track.fence.SetEventOnCompletion(3, Default::default()).unwrap();
        let entered = track.fence.GetCompletedValue();
        track.report();
        // Exercise the terminal report while this queue is held at a known
        // boundary. The device itself stays live and can retire the submission.
        track.report_loss("synthetic loss");
        assert_eq!(track.history.lock().unwrap().reported, Some(u64::MAX));
        gate.Signal(2).unwrap();
        track.fence.SetEventOnCompletion(4, Default::default()).unwrap();
        let retired = track.fence.GetCompletedValue();
        assert_eq!((waiting, entered, retired), (2, 3, 4));
    }
}

#[test]
fn removal_keeps_the_last_observed_fence_and_submissions() {
    let mut history = History::default();
    history.submit("upload", 0x10, 5);
    history.submit("guest", 0x20, 6);
    history.submit("readback", 0x30, 7);
    history.front(3);
    // A delayed sample from a submit thread can follow a newer watcher sample.
    history.front(0);
    let detail = history.loss_context();
    assert!(detail.contains("last observed fence=3"), "{detail}");
    assert!(detail.contains("completed #1 upload list=0x10 tag=0x5"), "{detail}");
    assert!(detail.contains("first unconfirmed #2 guest list=0x20 tag=0x6 (entry observed)"), "{detail}");
    assert!(detail.contains("issued=3"), "{detail}");
}

#[test]
fn removal_before_progress_or_after_retirement_does_not_invent_a_running_list() {
    let mut history = History::default();
    history.submit("guest", 0x20, 6);
    let initial = history.loss_context();
    assert!(initial.contains("completed #0"), "{initial}");
    assert!(initial.contains("first unconfirmed #1 guest"), "{initial}");
    assert!(!initial.contains("entry observed"), "{initial}");
    history.front(2);
    let retired = history.loss_context();
    assert!(retired.contains("completed #1 guest"), "{retired}");
    assert!(!retired.contains("first unconfirmed"), "{retired}");
}
