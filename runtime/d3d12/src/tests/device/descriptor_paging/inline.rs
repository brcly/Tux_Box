use super::*;

/// A guest device and an inline arena of 64 views on its hardware device, or
/// `None` (and why) where the host cannot make one.
pub(super) fn inline_native_arena() -> Option<(windows::core::IUnknown, Arc<Arena>)> {
    use windows::core::Interface;
    let mut raw = core::ptr::null_mut();
    // SAFETY: the profile and IID are valid and the factory initializes the output.
    let status = unsafe {
        crate::create_device(
            core::ptr::null_mut(),
            crate::PROFILE_20004_DEFAULT.as_ptr().cast(),
            &ID3D12Device11::IID,
            &mut raw,
        )
    };
    if status.is_err() {
        eprintln!("skipped: creating the hardware device failed: {status:?}");
        return None;
    }
    // SAFETY: the factory returns a guest device proxy with one owned COM reference.
    let owner = unsafe { windows::core::IUnknown::from_raw(raw) };
    // SAFETY: the factory allocated this exact device proxy and the owner keeps it live.
    let device = unsafe { &*owner.as_raw().cast::<crate::device::Device>() };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 64,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    let arena = Arena::create(device, &desc, 64).unwrap();
    if !arena.inline {
        eprintln!("skipped: the host's descriptors are too small for inline records");
        return None;
    }
    Some((owner, arena))
}

/// Each source must be captured under its version guard, but publishing each
/// destination separately made all recording workers contend on the maps.
#[test]
#[cfg_attr(miri, ignore = "creates a hardware device")]
fn gpu_a_fresh_table_publishes_its_captured_views_together() {
    use crate::device::{placement::DescriptorMap, shader_buffers::BufferUse, views::DescriptorBacking};
    use windows::core::Interface;
    thread_local! {
        static MAP: std::cell::RefCell<Option<Arc<DescriptorMap<DescriptorBacking>>>> = const { std::cell::RefCell::new(None) };
        static COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static PARTIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    let Some((owner, arena)) = inline_native_arena() else { return };
    // SAFETY: the factory returns the device proxy and owner keeps it live.
    let device = unsafe { &*owner.as_raw().cast::<crate::device::Device>() };
    let views = &device.state.imported_views;
    let native = arena.native.as_ref().unwrap();
    let source = arena.base() + 4 * INLINE_BYTES;
    for i in [0, 2] {
        let cell = source + i * INLINE_BYTES;
        let cpu = arena.cpu(cell);
        arena.null_view(cpu, &mut RetiredViews::default());
        let access = BufferUse::new(0x1000 + i as u64, 256, false);
        views.store(cpu.ptr, Some(DescriptorBacking::ConstantBuffer { _address: None, access: Some(access) }));
        arena.author(cell, 1);
    }
    MAP.set(Some(views.clone()));
    lookup::ON_COPY.set(Some(|arena| {
        COPIES.set(COPIES.get() + 1);
        if COPIES.get() == 2 {
            MAP.with_borrow(|map| {
                let map = map.as_ref().unwrap();
                let start = arena.native.as_ref().unwrap().visible_cpu_start;
                PARTIAL.set(!map.entries(start..start + arena.limit as usize * arena.stride).is_empty());
                // The first source can be replaced as soon as its copy returns.
                map.store(arena.cpu(arena.base() + 4 * INLINE_BYTES).ptr, None);
            });
        }
    }));
    let mut leases = DescriptorLeases::default();
    let result = arena.gpu_table(source as u64, 3, &[0..3], &mut leases);
    lookup::ON_COPY.set(None);
    MAP.set(None);
    let handle = result.unwrap();
    assert_eq!(COPIES.get(), 3);
    assert!(!PARTIAL.get(), "a partial table reached the view map");
    let start = native.visible_cpu_start + usize::try_from(handle.ptr - native.visible_gpu_start).unwrap();
    let copied = views.entries(start..start + 3 * arena.stride);
    assert_eq!(copied.len(), 2);
    for ((handle, view), i) in copied.into_iter().zip([0, 2]) {
        assert_eq!(handle, start + i * arena.stride);
        let DescriptorBacking::ConstantBuffer { access, .. } = view else { panic!("wrong view") };
        assert_eq!(access, Some(BufferUse::new(0x1000 + i as u64, 256, false)));
    }
}
