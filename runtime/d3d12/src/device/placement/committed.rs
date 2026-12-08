//! Committed resources charged to a category of the device's memory.
use windows::Win32::Foundation::{E_NOTIMPL, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Result;

/// A committed buffer in default memory, in COMMON, charged to `category`.
pub(crate) fn charged_buffer(
    device: &ID3D12Device,
    category: crate::device::charges::Category,
    desc: &D3D12_RESOURCE_DESC,
) -> Result<ID3D12Resource> {
    committed(device, category, D3D12_HEAP_TYPE_DEFAULT, desc, D3D12_RESOURCE_STATE_COMMON, None)
}

pub(super) fn committed(
    device: &ID3D12Device,
    category: crate::device::charges::Category,
    kind: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    initial: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
) -> Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
    committed_in(device, category, heap, desc, initial, clear)
}

pub(super) fn committed_in(
    device: &ID3D12Device,
    category: crate::device::charges::Category,
    heap: D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    initial: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
) -> Result<ID3D12Resource> {
    let mut native = None;
    // SAFETY: D3D12 only borrows the input structures during creation.
    if crate::device::allocation::needs_packed_uav_cast(device, desc.Format, desc.Flags) {
        use windows::core::Interface;
        let api: ID3D12Device10 = device.cast().map_err(|_| windows::core::Error::from(E_NOTIMPL))?;
        let layout = crate::device::allocation::initial_barrier_layout(initial)
            .ok_or_else(|| windows::core::Error::from(E_NOTIMPL))?;
        let desc1 = crate::device::allocation::resource_desc1(desc);
        let formats = crate::device::allocation::packed_uav_formats(desc.Format, desc.Flags);
        // SAFETY: `api` and the heap properties, description and formats are live for the call, and `native`
        // is a local `Option` the call fills.
        unsafe {
            api.CreateCommittedResource3::<_, ID3D12Resource>(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                layout,
                clear.map(core::ptr::from_ref),
                None,
                Some(formats),
                &mut native,
            )?;
        }
    } else {
        // SAFETY: `device` and the heap properties and description are live for the call, and `native` is a
        // local `Option` the call fills.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                desc,
                initial,
                clear.map(core::ptr::from_ref),
                &mut native,
            )?;
        }
    }
    let native: ID3D12Resource = native.ok_or_else(|| windows::core::Error::from(E_POINTER))?;
    crate::device::charges::committed(device, &native, &heap, category);
    Ok(native)
}
