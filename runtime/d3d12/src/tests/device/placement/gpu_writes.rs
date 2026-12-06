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
