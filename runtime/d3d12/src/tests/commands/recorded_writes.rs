use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

// Each test owns its addresses and queues: the record is the process's.
const WAITING: usize = 0x51;
const OTHER: usize = 0x52;
const THIRD: usize = 0x53;

fn waits(label: u64, target: u64) -> bool {
    coming(label, Comparison::GreaterEqual, target, WAITING)
}

/// The wait a worker holds, as the registry of held waits records it.
fn hold(queue: usize, label: u64, target: u64) -> Hold {
    Hold { queue, kind: 2, address: label, comparison: Comparison::GreaterEqual, target }
}

#[test]
fn a_recorded_write_keeps_a_wait_until_its_list_is_gone() {
    const LABEL: u64 = 0x7001_0000;
    assert!(!waits(LABEL, 5), "nothing is recorded yet");
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    assert!(waits(LABEL, 5), "the list that writes 5 is still to be submitted");
    assert!(waits(LABEL, 4));
    assert!(!waits(LABEL, 6), "5 does not satisfy a wait for 6");
    assert!(!waits(LABEL + 8, 5), "another label");
    assert!(!coming(LABEL, Comparison::Less, 5, WAITING), "the comparison is the wait's");
    // The list is reset, rejected or destroyed.
    drop(list);
    assert!(!waits(LABEL, 5), "a write nobody will submit holds no queue");
}

#[test]
fn a_submitted_write_keeps_a_wait_until_its_batch_has_run() {
    const LABEL: u64 = 0x7002_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    let ran = Arc::new(AtomicBool::new(false));
    let done = ran.clone();
    // The title resets the list as soon as it has submitted it.
    submitted(vec![list], OTHER, move || done.load(Ordering::Relaxed));
    assert!(waits(LABEL, 5), "another queue has not run the batch that writes 5");
    ran.store(true, Ordering::Relaxed);
    assert!(!waits(LABEL, 5), "the batch has run: what it wrote is what the label holds");
}

#[test]
fn a_wait_does_not_hold_for_what_its_own_queue_was_given() {
    const LABEL: u64 = 0x7003_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    // A batch that cannot run before the wait ends: it is behind it.
    submitted(vec![list], WAITING, || false);
    assert!(!waits(LABEL, 5), "the waiting queue holds for a write behind its own wait");
    assert!(coming(LABEL, Comparison::GreaterEqual, 5, OTHER), "another queue holds for it");
}

#[test]
fn writes_of_other_lists_stay() {
    const LABEL: u64 = 0x7004_0000;
    let (first, second) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    note(&first, LABEL, 7);
    note(&second, LABEL, 9);
    drop(first);
    assert!(waits(LABEL, 9));
    assert!(coming(LABEL, Comparison::Equal, 9, WAITING));
    assert!(!coming(LABEL, Comparison::Equal, 7, WAITING), "the list that wrote 7 is gone");
}

#[test]
fn what_has_run_or_is_gone_is_dropped() {
    const LABEL: u64 = 0x7005_0000;
    // Still more lists than the bound below, so keeping them all fails.
    const FRAMES: u64 = if cfg!(miri) { 2_000 } else { 10_000 };
    let kept = Arc::<LabelWrites>::default();
    note(&kept, LABEL, 1);
    // A title records, submits and resets lists for as long as it runs.
    for frame in 0..FRAMES {
        let list = Arc::<LabelWrites>::default();
        note(&list, LABEL + 8, frame);
        if frame % 2 == 0 {
            submitted(vec![list], OTHER, || true);
        }
    }
    let (writes, running) = {
        let still = STILL_TO_RUN.lock().unwrap();
        (still.writes.len(), still.running.len())
    };
    assert!(writes < 1_000, "{writes} writes are kept after {FRAMES} lists came and went");
    assert!(running < 100, "{running} lists are kept after their batches ran");
    assert!(coming(LABEL, Comparison::Equal, 1, WAITING), "a list still to be submitted lost its write");
    assert!(!waits(LABEL + 8, 0));
}

#[test]
fn a_cycle_of_two_queues_is_seen_from_both_sides() {
    const LABEL_A: u64 = 0x7006_0000;
    const LABEL_B: u64 = 0x7006_0008;
    let (write_a, write_b) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    // Each queue waits for a label written in the other queue's batch, and
    // neither batch has run: each queue is frozen behind its own gated wait,
    // so neither write can ever run. Coming alone holds both forever; the
    // cycle is what tells each worker to release.
    note(&write_a, LABEL_A, 5);
    submitted(vec![write_a], OTHER, || false);
    note(&write_b, LABEL_B, 7);
    submitted(vec![write_b], WAITING, || false);
    let holds = [hold(WAITING, LABEL_A, 5), hold(OTHER, LABEL_B, 7)];
    assert!(coming(LABEL_A, Comparison::GreaterEqual, 5, WAITING), "the write is still coming");
    assert!(held_in_cycle(LABEL_A, Comparison::GreaterEqual, 5, WAITING, &holds));
    assert!(held_in_cycle(LABEL_B, Comparison::GreaterEqual, 7, OTHER, &holds));
}

#[test]
fn a_carrier_nobody_holds_keeps_the_wait() {
    const LABEL: u64 = 0x7007_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    submitted(vec![list], OTHER, || false);
    // Nothing of TuxBox's freezes the carrying queue: its batch runs and the
    // write comes, so the wait holds as it always has.
    assert!(!held_in_cycle(LABEL, Comparison::GreaterEqual, 5, WAITING, &[]));
}

#[test]
fn a_hold_whose_write_comes_from_free_work_is_not_a_cycle() {
    const LABEL: u64 = 0x7008_0000;
    const OTHER_LABEL: u64 = 0x7008_0008;
    let (first, second) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    note(&first, LABEL, 5);
    submitted(vec![first], OTHER, || false);
    note(&second, OTHER_LABEL, 7);
    submitted(vec![second], THIRD, || false);
    // OTHER is held, but for a write THIRD carries and nothing freezes THIRD:
    // THIRD runs, OTHER's wait ends, and OTHER runs the batch we wait for.
    let holds = [hold(OTHER, OTHER_LABEL, 7)];
    assert!(!held_in_cycle(LABEL, Comparison::GreaterEqual, 5, WAITING, &holds));
}

#[test]
fn a_cycle_of_three_queues_is_seen_from_every_side() {
    const L1: u64 = 0x7009_0000;
    const L2: u64 = 0x7009_0008;
    const L3: u64 = 0x7009_0010;
    let (w1, w2, w3) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    note(&w1, L1, 5);
    submitted(vec![w1], OTHER, || false);
    note(&w2, L2, 7);
    submitted(vec![w2], THIRD, || false);
    note(&w3, L3, 9);
    submitted(vec![w3], WAITING, || false);
    let holds = [hold(WAITING, L1, 5), hold(OTHER, L2, 7), hold(THIRD, L3, 9)];
    assert!(held_in_cycle(L1, Comparison::GreaterEqual, 5, WAITING, &holds));
    assert!(held_in_cycle(L2, Comparison::GreaterEqual, 7, OTHER, &holds));
    assert!(held_in_cycle(L3, Comparison::GreaterEqual, 9, THIRD, &holds));
}

#[test]
fn a_chain_that_loops_back_without_the_waiting_queue_is_a_cycle() {
    const L1: u64 = 0x700A_0000;
    const L2: u64 = 0x700A_0008;
    const L3: u64 = 0x700A_0010;
    let (w1, w2, w3) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    // OTHER and THIRD hold for each other's work and never end on their own.
    // The wait hangs off that dead knot: it will never be satisfied either.
    note(&w1, L1, 5);
    submitted(vec![w1], OTHER, || false);
    note(&w2, L2, 7);
    submitted(vec![w2], THIRD, || false);
    note(&w3, L3, 9);
    submitted(vec![w3], OTHER, || false);
    let holds = [hold(WAITING, L1, 5), hold(OTHER, L2, 7), hold(THIRD, L3, 9)];
    assert!(held_in_cycle(L1, Comparison::GreaterEqual, 5, WAITING, &holds));
}

#[test]
fn a_free_carrier_beside_a_frozen_one_keeps_the_wait() {
    const LABEL: u64 = 0x700B_0000;
    const LABEL_B: u64 = 0x700B_0008;
    let (first, second, third) =
        (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    // The wait has two carriers: OTHER, frozen in a cycle back to WAITING,
    // and THIRD, which nothing freezes. THIRD runs and writes the label, so
    // the wait ends on its own and must not be released early.
    note(&first, LABEL, 5);
    submitted(vec![first], OTHER, || false);
    note(&second, LABEL, 5);
    submitted(vec![second], THIRD, || false);
    note(&third, LABEL_B, 7);
    submitted(vec![third], WAITING, || false);
    let holds = [hold(WAITING, LABEL, 5), hold(OTHER, LABEL_B, 7)];
    assert!(!held_in_cycle(LABEL, Comparison::GreaterEqual, 5, WAITING, &holds));
}

#[test]
fn a_write_given_to_no_queue_is_not_a_cycle() {
    const LABEL: u64 = 0x700C_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    // The title records the write before it gives the list to a queue. That
    // submission is the title's to make; no cycle of queues explains it.
    assert!(coming(LABEL, Comparison::GreaterEqual, 5, WAITING));
    assert!(!held_in_cycle(LABEL, Comparison::GreaterEqual, 5, WAITING, &[hold(WAITING, LABEL, 5)]));
}

#[test]
fn a_batch_that_has_run_is_not_a_carrier() {
    const LABEL: u64 = 0x700D_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    let ran = Arc::new(AtomicBool::new(true));
    submitted(vec![list], OTHER, move || ran.load(Ordering::Relaxed));
    // The batch ran: what it wrote is what the label holds, and no hold on
    // the way here can keep a wait that is already satisfied.
    assert!(!coming(LABEL, Comparison::GreaterEqual, 5, WAITING));
    assert!(!held_in_cycle(
        LABEL,
        Comparison::GreaterEqual,
        5,
        WAITING,
        &[hold(WAITING, LABEL, 5), hold(OTHER, LABEL, 5)]
    ));
}

#[test]
fn an_unsubmitted_write_is_reported_as_unsubmitted() {
    const LABEL: u64 = 0x700E_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    // The write is recorded, but no queue has taken the list: `carriers` skips
    // it and `held_in_cycle` can never fire, while `coming` still holds. The
    // report must name it as unsubmitted, so a blocked submitter is visible.
    let states = writer_states(LABEL, Comparison::GreaterEqual, 5, WAITING, &[]);
    assert_eq!(states.unsubmitted, 1);
    assert!(states.carriers.is_empty());
    assert!(!held_in_cycle(LABEL, Comparison::GreaterEqual, 5, WAITING, &[]));
}

#[test]
fn a_carrier_nobody_holds_is_reported_unfrozen() {
    const LABEL: u64 = 0x700F_0000;
    let list = Arc::<LabelWrites>::default();
    note(&list, LABEL, 5);
    submitted(vec![list], OTHER, || false);
    // OTHER carries the write but nothing of TuxBox's freezes it, so the wait
    // holds for work that runs. The report names the carrier as not frozen.
    let states = writer_states(LABEL, Comparison::GreaterEqual, 5, WAITING, &[]);
    assert_eq!(states.unsubmitted, 0);
    assert_eq!(states.carriers, vec![(OTHER, false)]);
}

#[test]
fn a_carrier_frozen_by_a_cycle_is_reported_frozen() {
    const LABEL_A: u64 = 0x7010_0000;
    const LABEL_B: u64 = 0x7010_0008;
    let (write_a, write_b) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    note(&write_a, LABEL_A, 5);
    submitted(vec![write_a], OTHER, || false);
    note(&write_b, LABEL_B, 7);
    submitted(vec![write_b], WAITING, || false);
    // OTHER is frozen in a cycle back to WAITING, as `held_in_cycle` sees it.
    // The report must agree, so a frozen carrier is told apart from a free one.
    let holds = [hold(WAITING, LABEL_A, 5), hold(OTHER, LABEL_B, 7)];
    let states = writer_states(LABEL_A, Comparison::GreaterEqual, 5, WAITING, &holds);
    assert_eq!(states.unsubmitted, 0);
    assert_eq!(states.carriers, vec![(OTHER, true)]);
    assert!(held_in_cycle(LABEL_A, Comparison::GreaterEqual, 5, WAITING, &holds));
}

#[test]
fn a_mixed_set_of_writers_is_reported_in_full() {
    const LABEL: u64 = 0x7011_0000;
    let (unsubmitted, carrier) = (Arc::<LabelWrites>::default(), Arc::<LabelWrites>::default());
    // One write is recorded but never submitted, another sits on a queue
    // nobody holds. Both must show, so a stall report sees the whole picture.
    note(&unsubmitted, LABEL, 5);
    note(&carrier, LABEL, 5);
    submitted(vec![carrier], OTHER, || false);
    let states = writer_states(LABEL, Comparison::GreaterEqual, 5, WAITING, &[]);
    assert_eq!(states.unsubmitted, 1);
    assert_eq!(states.carriers, vec![(OTHER, false)]);
}
