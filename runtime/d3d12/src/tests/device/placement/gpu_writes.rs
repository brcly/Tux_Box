use super::*;

#[test]
fn a_batch_counts_as_writing_from_before_its_lists_reach_the_gpu() {
    // A batch that writes a texture's pages and then a label another queue
    // waits on can run between its submission and the record of its writes.
    // A gather skipped after that wait, on the record alone, kept the old
    // bytes. So the writes are noted first, and stay in flight until the
    // batch's fence is known and reached.
    reset();
    let seen = begin();
    let texture = 0x1000..0x2000;
    let submitting = submitting(&[0x1800..0x1900], false, false);
    assert!(written_since(&texture, seen), "noted before the lists are executed");
    assert!(!written_since(&(0x3000..0x4000), seen), "only what the batch writes");
    let seen = begin();
    assert!(written_since(&texture, seen), "no fence yet: still in flight");
    drop(submitting);
    let seen = begin();
    assert!(written_since(&texture, seen), "a batch whose fence never came may still be running");
    reset();
}

#[test]
fn the_generation_moves_on_with_every_change_that_can_reveal_a_write() {
    // Each batch asks about every image it binds, so a "not written" answer
    // is kept until the record changes in a way that could make it "written".
    reset();
    let texture = 0x1000..0x2000;
    let seen = begin();
    let before = generation();
    assert!(!written_since(&texture, seen));
    let _ = begin();
    assert_eq!(generation(), before, "asking and refreshing with nothing finished change nothing");
    submitted_for_test(&[0x1800..0x1900], false);
    let after_batch = generation();
    assert!(after_batch > before, "a new batch");
    finish();
    let _ = begin();
    assert!(generation() > after_batch, "a batch seen finished");
    let after_finish = generation();
    writable_for_test(0x1000..0x1800, Reach::Unnamed);
    assert!(generation() > after_finish, "a new import");
    reset();
}

#[test]
fn only_live_imports_noted_since_a_count_are_given_again() {
    // A texture ahead of its pages is published when an import overlaps it.
    // Every batch asked that of every such texture against every import, so
    // the imports a batch has not seen yet are kept apart.
    reset();
    let (none, start) = imports_since(0);
    assert!(none.is_empty());
    let kept = Arc::new(());
    let gone = Arc::new(());
    writable(0x1000..0x2000, Reach::Named, &kept);
    writable(0x3000..0x4000, Reach::Named, &gone);
    drop(gone);
    let (new, seen) = imports_since(start);
    assert_eq!(new, vec![0x1000..0x2000], "only the live import");
    assert!(imports_since(seen).0.is_empty(), "nothing noted since");
    writable(0x5000..0x6000, Reach::Unnamed, &kept);
    assert_eq!(imports_since(seen).0, vec![0x5000..0x6000]);
    reset();
}
