use super::*;
use crate::device::vram_tiles::{Exports, TEST_EXPORTS};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device13, ID3D12Heap};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

/// One 64 KiB GPU tile.
const TILE: usize = 64 << 10;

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

/// Pages the stand-in XMem reports touched.
static TOUCHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

unsafe extern "system" fn guard(_: u64, _: u64) -> i32 {
    1
}

unsafe extern "system" fn pending() -> u64 {
    TOUCHED.lock().unwrap().len() as u64
}

unsafe extern "system" fn touched(out: *mut u64, capacity: u32) -> u32 {
    let mut touched = TOUCHED.lock().unwrap();
    let count = touched.len().min(capacity as usize);
    for (index, host) in touched.drain(..count).enumerate() {
        unsafe { out.add(index).write(host) };
    }
    count as u32
}

unsafe extern "system" fn demote(_: u64, _: HANDLE) -> i32 {
    0
}

unsafe extern "system" fn finish(_: u64) {}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn ending_a_copy_leaves_what_each_tile_shows_and_its_generation() {
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports::new(guard, pending, touched, demote, finish)));
    let page = unsafe { VirtualAlloc(None, TILE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!page.is_null());
    let host: ID3D12Heap =
        unsafe { device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page, TILE) }.unwrap();
    let tile = vram_tiles::attach(&device, GpuTile::for_test(host, 0, page as u64));
    assert!(tile.page_slot().and_then(|slot| slot.copy()).is_some(), "the page has a copy");
    TOUCHED.lock().unwrap().push(page as u64);
    let before = super::super::generations().0;
    State::default().demote_vram(&device).unwrap();
    assert!(tile.page_slot().unwrap().copy().is_none(), "the copy ended");
    // Caches of the host pages under textures key on the generation; the
    // tile shows the same host page as before.
    assert_eq!(super::super::generations().0, before);
    drop(tile);
    // The registry remembers the page's address; no other test's page gets it.
    reap();
    TEST_EXPORTS.set(None);
}

/// Pages the stand-in XMem merged (`TuxBoxVramFinish`).
static MERGED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

unsafe extern "system" fn noting_finish(host: u64) {
    MERGED.lock().unwrap().push(host);
}

/// A copy whose page the CPU wrote ends with no copy back (`demote` 0):
/// XMem merges it into the page. GPU work after the binding reads the page,
/// so the merge must come before the binding completes, not at a later reap
/// (heaps + tiles hung the GPU on stale bytes, runs 427–444).
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_copy_ended_without_a_copy_back_is_merged_before_its_binding_completes() {
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports::new(guard, pending, touched, demote, noting_finish)));
    let page = unsafe { VirtualAlloc(None, TILE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!page.is_null());
    let host: ID3D12Heap =
        unsafe { device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page, TILE) }.unwrap();
    let tile = vram_tiles::attach(&device, GpuTile::for_test(host, 0, page as u64));
    assert!(tile.page_slot().and_then(|slot| slot.copy()).is_some(), "the page has a copy");
    MERGED.lock().unwrap().clear();
    TOUCHED.lock().unwrap().push(page as u64);
    State::default().demote_vram(&device).unwrap();
    let (fence, value) = {
        let running = RUNNING.lock().unwrap();
        let last = running.last().expect("the demotion runs");
        (last.fence.clone(), last.value)
    };
    // No reap: the binding completes only after the merge.
    crate::device::gpu_order::finish(&fence, value).unwrap();
    assert_eq!(*MERGED.lock().unwrap(), [page as u64], "merged before the binding completed");
    drop(tile);
    reap();
    TEST_EXPORTS.set(None);
}
