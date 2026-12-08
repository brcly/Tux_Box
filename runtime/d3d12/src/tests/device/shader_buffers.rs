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
                    Ok(())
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
            reach.range(BufferUse::new(0, 0, false), BufferUse::new(u64::MAX, 0, false)).copied().collect();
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
