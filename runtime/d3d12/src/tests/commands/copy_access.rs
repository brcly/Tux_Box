use super::*;

#[test]
fn remapped_image_and_buffer_copies_conflict_when_either_writes() {
    for (read_buffer, write_buffer) in [(false, false), (true, false), (false, true), (true, true)] {
        // The two buffer operands can be recorded by different lists in the same batch.
        let mut batch = BufferCopies::default();
        for (reads, writes) in [(read_buffer, false), (false, write_buffer)] {
            let mut list = BufferCopies::default();
            // False stands for an independently committed upload or readback buffer.
            list.record(Some(&reads), Some(&writes), |&guest_backed| {
                if guest_backed { CopyStorage::Sparse } else { CopyStorage::Committed }
            });
            batch.extend(list);
        }
        for (read_image, write_image) in [(false, false), (true, false), (false, true), (true, true)] {
            assert_eq!(
                batch.conflicts(|| read_image, || write_image),
                (read_image && write_buffer) || (write_image && (read_buffer || write_buffer)),
                "guest buffer read/write={read_buffer}/{write_buffer}, remapped image read/write={read_image}/{write_image}"
            );
        }
    }
}

#[test]
fn an_untracked_copy_operand_stays_untracked_when_combining_lists() {
    let mut all = BufferCopies::default();
    for kind in [CopyStorage::Committed, CopyStorage::Sparse, CopyStorage::Untracked] {
        let mut part = BufferCopies::default();
        part.record(Some(&kind), None, |kind| *kind);
        all.extend(part);
        assert_eq!(all.untracked, kind == CopyStorage::Untracked);
    }
}
