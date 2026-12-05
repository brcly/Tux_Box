use super::{Contention, CopyPhase, CopyView, contention};

fn view(queue: usize, phase: CopyPhase, hold: bool, fence_now: u64, images: &[usize]) -> CopyView {
    CopyView { queue, phase, hold, fence_now, images: images.to_vec() }
}

#[test]
fn a_waiter_is_paired_with_the_queue_holding_its_image() {
    let copies = [view(0xa, CopyPhase::Holding, true, 2, &[1, 2]), view(0xb, CopyPhase::Waiting, true, 1, &[2, 3])];
    assert_eq!(contention(&copies), vec![Contention { image: 2, waiter: 0xb, holder: 0xa }]);
}

#[test]
fn only_the_shared_image_contends() {
    let copies = [view(0xa, CopyPhase::Holding, true, 2, &[1, 2]), view(0xb, CopyPhase::Waiting, true, 1, &[2, 3])];
    let found = contention(&copies);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].image, 2);
}

#[test]
fn a_queue_still_waiting_for_gpu_arrival_is_not_on_the_lock() {
    // fence_now < 1 means the GPU has not signalled arrival, so the worker is
    // not yet competing for the image lock.
    let copies = [view(0xa, CopyPhase::Holding, true, 2, &[1]), view(0xb, CopyPhase::Waiting, true, 0, &[1])];
    assert!(contention(&copies).is_empty());
}

#[test]
fn a_job_that_takes_no_lock_never_waits_nor_holds() {
    let copies = [view(0xa, CopyPhase::Holding, false, 2, &[1]), view(0xb, CopyPhase::Waiting, false, 1, &[1])];
    assert!(contention(&copies).is_empty());
}

#[test]
fn a_holder_that_takes_no_lock_holds_nothing() {
    let copies = [view(0xa, CopyPhase::Holding, false, 2, &[1]), view(0xb, CopyPhase::Waiting, true, 1, &[1])];
    assert!(contention(&copies).is_empty());
}

#[test]
fn two_queues_waiting_on_the_same_free_image_do_not_contend() {
    // Neither holds the lock, so there is no holder to pair with.
    let copies = [view(0xa, CopyPhase::Waiting, true, 1, &[1]), view(0xb, CopyPhase::Waiting, true, 1, &[1])];
    assert!(contention(&copies).is_empty());
}

#[test]
fn a_cycle_of_two_holders_shows_both_directions() {
    // 0xa holds image 1 and 0xb holds image 2; each waits on the other's image.
    // (Each can only be in one phase, so a true two-lock cycle is reported as
    // two separate waiters once a holder runs; this checks the pairing both way
    // when two holders each have a waiter.)
    let copies = [
        view(0xa, CopyPhase::Holding, true, 2, &[1]),
        view(0xb, CopyPhase::Holding, true, 2, &[2]),
        view(0xc, CopyPhase::Waiting, true, 1, &[1]),
        view(0xd, CopyPhase::Waiting, true, 1, &[2]),
    ];
    let mut found = contention(&copies);
    found.sort_by_key(|found| (found.image, found.waiter));
    assert_eq!(
        found,
        vec![Contention { image: 1, waiter: 0xc, holder: 0xa }, Contention { image: 2, waiter: 0xd, holder: 0xb },]
    );
}
