use super::*;

#[test]
fn a_queue_copy_can_follow_a_future_signal_without_staging_on_the_cpu() {
    let behind_wait = || Err(windows::core::Error::from_hresult(E_NOTIMPL));
    assert!(check_staging(true, false, false, behind_wait).is_ok());
    assert_eq!(check_staging(false, true, false, behind_wait).unwrap_err().code(), E_NOTIMPL);
    assert_eq!(check_staging(true, true, false, behind_wait).unwrap_err().code(), E_NOTIMPL);
    // A label wait inside the batch gathers again after the wait
    // (`queue_use::Batch::execute`) instead of refusing the batch.
    assert!(check_staging(true, false, true, || Ok(())).is_ok());
}

#[test]
fn completed_work_allows_a_remap_without_waiting_for_a_new_tick() {
    assert!(reached(0, 0).is_ok());
    assert!(reached(4, 4).is_ok());
    assert!(reached(8, 4).is_ok());
}

#[test]
fn pending_work_and_device_removal_have_distinct_results() {
    assert_eq!(reached(3, 4).unwrap_err().code(), E_NOTIMPL);
    assert_eq!(reached(u64::MAX, 4).unwrap_err().code(), DXGI_ERROR_DEVICE_REMOVED);
}

#[test]
fn buffer_writes_at_other_virtual_addresses_must_finish_before_staging() {
    gpu_writes::reset();
    assert!(gpu_writes::completed());
    gpu_writes::submitted_for_test(&[0x2_0000..0x3_0000], false);
    assert!(!gpu_writes::completed());
    gpu_writes::finish();
    assert!(gpu_writes::completed());
}
