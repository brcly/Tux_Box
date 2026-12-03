use super::*;

#[test]
fn rejected_remap_reuses_its_checkpoint_until_new_queue_work() {
    let mut activity = QueueActivity::Work;
    assert!(!activity.at_head(|| Ok(12), |_| Ok(11)).unwrap());
    assert!(activity.at_head(|| panic!("checkpoint was already issued"), Ok).unwrap());
    activity = QueueActivity::Work;
    assert!(!activity.at_head(|| Ok(13), |_| Ok(12)).unwrap());
}

#[test]
fn remap_after_title_signal_observes_the_preceding_checkpoint() {
    let mut activity = QueueActivity::Checkpoint(19);
    assert!(activity.at_head(|| panic!("title signal already has a checkpoint"), |_| Ok(19)).unwrap());
    assert!(activity.at_head(|| panic!("queue is still idle"), |_| panic!("already retired")).unwrap());
}

#[test]
fn a_fresh_queue_has_no_pending_work() {
    assert!(QueueActivity::Idle.at_head(|| panic!(), |_| panic!()).unwrap());
}
