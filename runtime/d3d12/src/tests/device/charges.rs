use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_L1, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12CreateDevice,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

#[test]
fn a_charge_counts_until_it_drops() {
    let before = totals();
    let charge = Charge::new(Category::Mirror, true, 3 << 20);
    let video = Charge::new(Category::Mirror, false, 1 << 20);
    assert_eq!(totals(), [before[0] + (1 << 20), before[1] + (3 << 20)]);
    assert!(text().contains("mirrors"), "{}", text());
    drop(charge);
    drop(video);
    assert_eq!(totals(), before);
}

#[test]
fn upload_readback_and_l0_custom_heaps_are_system_memory() {
    let with = |kind, pool| D3D12_HEAP_PROPERTIES { Type: kind, MemoryPoolPreference: pool, ..Default::default() };
    assert!(system_heap(&with(D3D12_HEAP_TYPE_UPLOAD, Default::default())));
    assert!(system_heap(&with(D3D12_HEAP_TYPE_READBACK, Default::default())));
    assert!(system_heap(&with(D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0)));
    assert!(!system_heap(&with(D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L1)));
    assert!(!system_heap(&with(D3D12_HEAP_TYPE_DEFAULT, Default::default())));
}

fn hardware_device() -> Option<ID3D12Device> {
    let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
    let mut device: Option<ID3D12Device> = None;
    let mut index = 0;
    while device.is_none()
        && let Ok(adapter) = unsafe { factory.EnumAdapters1(index) }
    {
        index += 1;
        if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 == 0) {
            let _ = unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) };
        }
    }
    device
}

/// The driver answers `u64::MAX` for a description it cannot size. Charged,
/// that wraps the ledger, and summing it beside any other charge overflows.
#[test]
#[cfg_attr(miri, ignore = "Miri cannot call D3D12CreateDevice")]
fn a_description_the_driver_cannot_size_charges_nothing() {
    let Some(device) = hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let buffer = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 1 << 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    assert_eq!(allocation_bytes(&device, &buffer), Some(1 << 16));
    // A texture needs a format. On NVIDIA an R9G9B9E5 texture with
    // unordered access gets the same answer, though the driver creates it.
    let texture = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 16,
        Height: 16,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    assert_eq!(allocation_bytes(&device, &texture), None);
}
