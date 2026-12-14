use super::{boundaries, order};
use crate::device::placement::remapped::Overlap;

#[test]
fn raw_and_image_writes_reach_the_next_user_and_preserve_the_last_raw_write() {
    #[derive(Clone, Copy)]
    enum Transfer {
        Gather,
        Scatter,
    }
    use Transfer::{Gather, Scatter};
    let phases: &[(&[Transfer], &[Transfer])] =
        &[(&[], &[]), (&[Gather], &[Scatter]), (&[], &[]), (&[Gather], &[]), (&[], &[])];
    let schedule: Vec<_> = boundaries(phases.iter().copied()).collect();
    let (mut backing, mut image) = (17, 0);
    for index in 0..=phases.len() {
        for (_, copy) in schedule.iter().filter(|(at, _)| *at == index) {
            match copy {
                Gather => image = backing,
                Scatter => backing = image,
            }
        }
        match index {
            0 => backing = 31,
            1 => {
                assert_eq!(image, 31);
                image = 43;
            }
            2 => {
                assert_eq!(backing, 43);
                backing = 59;
            }
            3 => assert_eq!(image, 59),
            4 => backing = 73,
            _ => {}
        }
    }
    assert_eq!(backing, 73);
}

#[test]
fn single_command_proof_is_lost_after_any_additional_work_in_either_order() {
    use super::PhaseCommand;
    let work = PhaseCommand::default().record(|| PhaseCommand::SingleDispatch);
    assert!(matches!(work, PhaseCommand::SingleDispatch));
    assert!(matches!(work.record(|| unreachable!()), PhaseCommand::Other));
    let work = PhaseCommand::Other;
    assert!(matches!(work.record(|| PhaseCommand::SingleDraw(Default::default())), PhaseCommand::Other));
    let work = PhaseCommand::SingleDraw(Default::default());
    assert!(matches!(work.record(|| PhaseCommand::Other), PhaseCommand::Other));
}

#[test]
fn one_invocation_can_consume_the_gathered_texel_before_a_sparse_store() {
    use super::{PhaseCommand::*, ordered_inside, remapped::Overlap::*};
    assert!(ordered_inside(&SingleDispatch, QueueBacked, false, |_| unreachable!()).unwrap());
    assert!(!ordered_inside(&SingleDispatch, QueueBacked, true, |_| unreachable!()).unwrap());
    assert!(!ordered_inside(&Other, QueueBacked, false, |_| unreachable!()).unwrap());
    assert!(!ordered_inside(&SingleDispatch, FixedOrMirroredBuffer, false, |_| unreachable!()).unwrap());
}

#[test]
fn one_primitive_requires_every_non_ia_access_to_be_independent() {
    use super::{PhaseCommand::*, ordered_inside, remapped::Overlap::*};
    let draw = SingleDraw(Default::default());
    assert!(ordered_inside(&draw, QueueBacked, true, |_| Ok(true)).unwrap());
    assert!(!ordered_inside(&draw, QueueBacked, true, |_| Ok(false)).unwrap());
    assert!(!ordered_inside(&draw, FixedOrMirroredBuffer, true, |_| unreachable!()).unwrap());
}

#[test]
fn a_batch_without_phases_keeps_its_order_without_scanning_pages() {
    let scan = || -> windows::core::Result<Overlap> { panic!("the page scan ran for a batch without phases") };
    assert!(!order(false, true, false, || false, scan).unwrap());
    assert!(!order(false, false, false, || false, scan).unwrap());
}

#[test]
fn phases_run_only_for_a_conflict_they_can_order() {
    let scanned = |overlap: Overlap| move || Ok(overlap);
    assert!(!order(true, false, false, || false, scanned(Overlap::Independent)).unwrap());
    assert!(order(true, false, false, || false, scanned(Overlap::QueueBacked)).unwrap());
    assert!(order(true, true, false, || false, scanned(Overlap::Independent)).unwrap());
    assert!(!order(true, true, false, || false, scanned(Overlap::FixedOrMirroredBuffer)).unwrap());
    assert!(!order(true, true, true, || false, scanned(Overlap::QueueBacked)).unwrap());
    assert!(!order(true, true, false, || true, scanned(Overlap::QueueBacked)).unwrap());
}

#[test]
fn phases_that_cannot_be_ordered_keep_the_whole_submission_order_instead_of_failing_the_queue() {
    use windows::Win32::Foundation::{E_NOTIMPL, E_OUTOFMEMORY};
    use windows::core::Error;
    let refused: windows::core::Result<Vec<u32>> = Err(Error::from_hresult(E_NOTIMPL));
    assert!(super::or_whole_order(refused).unwrap().is_none());
    let failed: windows::core::Result<Vec<u32>> = Err(Error::from_hresult(E_OUTOFMEMORY));
    assert_eq!(super::or_whole_order(failed).unwrap_err().code(), E_OUTOFMEMORY);
    assert_eq!(super::or_whole_order(Ok(vec![1, 2])).unwrap(), Some(vec![1, 2]));
}
