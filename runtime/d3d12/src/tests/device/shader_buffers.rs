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
    let descriptors = DescriptorMap::default();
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
