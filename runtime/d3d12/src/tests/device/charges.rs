use super::*;
use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_L1};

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
