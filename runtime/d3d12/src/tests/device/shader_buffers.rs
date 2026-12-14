use super::*;

#[test]
fn root_and_descriptor_bounds_follow_the_selected_native_buffer() {
    let native = 0x3000..0x3800;
    assert_eq!(BufferUse::new(0x3200, 80, false).offsets(&native), Some(0x200..0x250));
    assert_eq!(BufferUse::new(0x3600, u64::MAX, true).offsets(&native), Some(0x600..0x800));
    assert_eq!(BufferUse::new(0x3800, 8, true).offsets(&native), None);
    assert_eq!(BufferUse::new(0x2000, u64::MAX, true).offsets(&native), None);
    assert_eq!(BufferUse::new(0x3200, 0, false).offsets(&native), None);
}

#[test]
fn a_heap_can_finish_its_reads_without_walking_past_writes() {
    use crate::device::{placement::DescriptorMap, views::DescriptorBacking};
    let views = Arc::new(DescriptorMap::noting(DescriptorBacking::buffer_uses));
    let _heap = views.as_heap(0x100..0x200);
    let first = BufferUse::new(0x1000, 256, false);
    let last = BufferUse::new(0x1f00, 256, false);
    let store = BufferUse::new(0x1800, 256, true);
    let outside = BufferUse::new(0x2000, 256, true);
    for (i, access) in [first, store, last, outside].into_iter().enumerate() {
        views.store(0x100 + i * 0x20, Some(DescriptorBacking::ConstantBuffer { _address: None, access: Some(access) }));
    }
    let heap = views.reach(&[0x100..0x200]);
    let uses = |write| {
        heap.range(BufferUse::new(0x1000, 0, write), BufferUse::new(0x2000, 0, write)).copied().collect::<Vec<_>>()
    };
    assert_eq!(uses(false), [first, last]);
    assert_eq!(uses(true), [store]);
}

#[test]
fn a_reachable_shader_descriptor_reports_its_guest_bytes_and_access_mode() {
    use std::sync::Arc;
    let live: Arc<dyn Send + Sync> = Arc::new(());
    let imports = Imports(Mutex::new(vec![
        Import {
            native: 0xa000..0xa800,
            guest: 0x21000,
            unordered: true,
            backing: Backing::Mirror(Arc::downgrade(&live)),
        },
        Import {
            native: 0xc000..0xc800,
            guest: 0x61000,
            unordered: false,
            backing: Backing::Mirror(Arc::downgrade(&live)),
        },
    ]));
    let mut shaders = ShaderBuffers::default();
    let mut other_list = ShaderBuffers::default();
    shaders.uses.insert(BufferUse::new(0xa300, 8, true));
    other_list.uses.insert(BufferUse::new(0xc350, u64::MAX, false));
    shaders.extend(&other_list);
    let visit = |shaders: &ShaderBuffers| {
        let mut result = Vec::new();
        imports
            .visit(
                shaders,
                |range, write| {
                    result.push((range, write));
                    Ok(ControlFlow::Continue(()))
                },
                |_, _, _| unreachable!(),
            )
            .unwrap();
        result
    };
    assert_eq!(visit(&shaders), [(0x21300..0x21308, true), (0x61350..0x61800, false)]);
    shaders.indirect = true;
    assert_eq!(visit(&shaders), [(0x21000..0x21800, true), (0x61000..0x61800, false)]);
    drop(live);
    assert!(visit(&shaders).is_empty());
}

#[test]
fn finishing_one_imports_reads_still_checks_its_writes_and_other_imports() {
    let live: Arc<dyn Send + Sync> = Arc::new(());
    let imports = Imports(Mutex::new(
        [0x1000, 0x2000]
            .map(|base| Import {
                native: base..base + 0x1000,
                guest: base,
                unordered: true,
                backing: Backing::Mirror(Arc::downgrade(&live)),
            })
            .into(),
    ));
    let mut shaders = ShaderBuffers::default();
    for address in 0x1000..0x2000 {
        shaders.uses.insert(BufferUse::new(address, 1, false));
    }
    shaders.uses.insert(BufferUse::new(0x1000, 8, true));
    shaders.uses.insert(BufferUse::new(0x1fff, 8, true));
    shaders.uses.insert(BufferUse::new(0x2000, 8, false));
    let mut seen = Vec::new();
    imports
        .visit(
            &shaders,
            |range, write| {
                seen.push((range, write));
                Ok(if write { ControlFlow::Continue(()) } else { ControlFlow::Break(()) })
            },
            |_, _, _| unreachable!(),
        )
        .unwrap();
    assert_eq!(
        seen,
        [(0x1000..0x1001, false), (0x1000..0x1008, true), (0x1fff..0x2000, true), (0x2000..0x2008, false)]
    );
}

#[test]
fn constant_buffer_table_rebinds_are_resolved_on_each_submission() {
    use crate::device::{placement::DescriptorMap, views::DescriptorBacking};
    let descriptors = DescriptorMap::noting(DescriptorBacking::buffer_uses);
    let cbv = |address| DescriptorBacking::ConstantBuffer {
        _address: None,
        access: Some(BufferUse::new(address, 256, false)),
    };
    descriptors.store(8, Some(cbv(0x1000)));
    descriptors.store(16, Some(cbv(0x2000)));

    let mut phase = ShaderBuffers::default();
    phase.cbv_tables.push(8..16);
    let mut batch = ShaderBuffers::default();
    batch.extend(&phase);
    let current = || batch.resolved(&descriptors, [&[], &[], &[]]).uses;
    assert!(current() == BTreeSet::from([BufferUse::new(0x1000, 256, false)]));
    descriptors.store(8, Some(cbv(0x3000)));
    assert!(current() == BTreeSet::from([BufferUse::new(0x3000, 256, false)]));
}

#[test]
fn a_heap_keeps_what_its_views_reach_as_they_change() {
    // Collecting ~100,000 uses from a batch's heaps took ~80 ms, and the title
    // rewrites views between batches. A heap counts its views' uses instead.
    use crate::device::{placement::DescriptorMap, views::DescriptorBacking};
    let views = Arc::new(DescriptorMap::noting(DescriptorBacking::buffer_uses));
    let heap = views.as_heap(0x100..0x200);
    let cbv = |address, write| DescriptorBacking::ConstantBuffer {
        _address: None,
        access: Some(BufferUse::new(address, 256, write)),
    };
    let reached = |ranges: &[std::ops::Range<usize>]| {
        let buffers = ShaderBuffers::default().resolved(&views, [ranges, &[], &[]]);
        let reach = buffers.heaps.clone().unwrap();
        let uses: Vec<_> =
            reach.range(BufferUse::new(0, 0, false), BufferUse::new(u64::MAX, 0, true)).copied().collect();
        (uses, buffers.can_write(), reach.heaps.len())
    };
    views.store(0x100, Some(cbv(0x1000, false)));
    views.store(0x120, Some(cbv(0x1000, false)));
    assert_eq!(reached(&[0x100..0x200]), (vec![BufferUse::new(0x1000, 256, false)], false, 1), "the whole heap");
    views.store(0x140, Some(cbv(0x2000, true)));
    assert!(reached(&[0x100..0x200]).1, "a new writable view");
    views.store(0x140, None);
    assert!(!reached(&[0x100..0x200]).1, "and its removal");
    // One of two views with the same use goes: the use stays.
    views.store(0x100, None);
    assert_eq!(reached(&[0x100..0x200]).0, [BufferUse::new(0x1000, 256, false)]);
    views.copy(0x20, std::iter::once((0x180, 1)), std::iter::once((0x120, 1)));
    drop(views.clear_deferred(0x20, 0x120, 1));
    assert_eq!(reached(&[0x100..0x200]).0, [BufferUse::new(0x1000, 256, false)], "the copy holds it");
    // Part of a heap: only the views there, collected.
    views.store(0x1a0, Some(cbv(0x3000, true)));
    assert_eq!(reached(&[0x180..0x190]), (vec![BufferUse::new(0x1000, 256, false)], false, 0));
    assert!(reached(&[0x100..0x200]).1);
    drop(heap);
    assert_eq!(reached(&[0x100..0x200]).0, [], "a released heap's views go with it");
}

#[test]
fn a_descriptor_rewrite_does_not_copy_a_heap_while_a_batch_reads_it() {
    use crate::device::{placement::DescriptorMap, views::DescriptorBacking};
    let views = Arc::new(DescriptorMap::noting(DescriptorBacking::buffer_uses));
    let _heap = views.as_heap(0x100..0x200);
    let read = BufferUse::new(0x1000, 256, false);
    let write = BufferUse::new(0x2000, 256, true);
    let cbv = |access| Some(DescriptorBacking::ConstantBuffer { _address: None, access: Some(access) });
    let batch = || ShaderBuffers::default().resolved(&views, [&[0x100..0x200], &[], &[]]);
    views.store(0x100, cbv(read));
    views.store(0x120, cbv(read));
    let first = batch();
    let counts = &first.heaps.as_ref().unwrap().heaps[0];
    views.store(0x100, cbv(write));
    assert_eq!(counts.get(&read), Some(&2));
    assert!(!first.can_write());
    assert_eq!(Arc::strong_count(counts), 2, "the writer still shares the batch's counts");
    assert!(views.reach(&[0x100..0x120]).write, "a partial range sees the new view immediately");
    assert!(!views.reach(&[0x120..0x140]).write);

    // A second reader can arrive before the first releases its snapshot.
    let second = batch();
    assert!(second.can_write());
    assert_eq!(second.heaps.as_ref().unwrap().heaps[0].get(&read), Some(&1));
    assert!(!counts.contains_key(&write));
    views.store(0x100, None);
    let allocation = Arc::as_ptr(&second.heaps.as_ref().unwrap().heaps[0]);
    drop(second);
    let third = batch();
    assert!(!third.can_write());
    let current = &third.heaps.as_ref().unwrap().heaps[0];
    assert_eq!(Arc::as_ptr(current), allocation, "reuse the counts after the batch releases them");
    assert_eq!(current.len(), 1);
    assert_eq!(current.get(&read), Some(&1));
}

#[test]
fn a_long_descriptor_reader_cannot_accumulate_unbounded_edits() {
    use crate::device::{placement::DescriptorMap, views::DescriptorBacking};
    let views = Arc::new(DescriptorMap::noting(DescriptorBacking::buffer_uses));
    let _heap = views.as_heap(0x100..0x200);
    let cbv = |access| Some(DescriptorBacking::ConstantBuffer { _address: None, access: Some(access) });
    let read = BufferUse::new(0x1000, 256, false);
    let write = BufferUse::new(0x2000, 256, true);
    views.store(0x100, cbv(read));
    let first = views.reach(&[0x100..0x200]);
    for i in 0..2048 {
        views.store(0x100, cbv(if i % 2 == 0 { write } else { read }));
    }
    assert_eq!(Arc::strong_count(&first.heaps[0]), 2, "4096 edits are still pending");
    views.store(0x100, cbv(write));
    assert_eq!(Arc::strong_count(&first.heaps[0]), 1, "the next edit flushed the backlog");
    assert_eq!(first.heaps[0].get(&read), Some(&1));
    assert!(!first.write);
    let last = views.reach(&[0x100..0x200]);
    assert_eq!(last.heaps[0].get(&write), Some(&1));
    assert!(!last.heaps[0].contains_key(&read));
    assert!(last.write);
}
