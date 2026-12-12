use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

fn hardware_device() -> Option<ID3D12Device> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut index = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 != 0) {
            continue;
        }
        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok() {
            return device;
        }
    }
    None
}

/// A heap a larger image replaced stays charged under its first image, but
/// the line counts only the heap that covers both.
#[test]
#[cfg_attr(miri, ignore = "Miri cannot call D3D12CreateDevice")]
fn the_line_counts_the_heaps_left_in_the_map_and_the_memory_they_cover() {
    let Some(device) = hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let heaps = RenderHeaps::default();
    assert_eq!(heaps.text(), "render heaps in use: 0, 0 MiB");
    // Far above anything the test process commits, so no page keeps a heap.
    let base = 0x7f00_0000_0000;
    let (first, _) = heaps.acquire(&device, base, base + (1 << 20), 1 << 16, true).unwrap();
    let (second, _) = heaps.acquire(&device, base + (1 << 20), base + (3 << 20), 1 << 16, true).unwrap();
    assert_eq!(heaps.text(), "render heaps in use: 2, 3 MiB");
    let (larger, _) = heaps.acquire(&device, base, base + (4 << 20), 1 << 16, true).unwrap();
    assert_eq!(heaps.text(), "render heaps in use: 1, 4 MiB");
    drop((first, second, larger));
}
