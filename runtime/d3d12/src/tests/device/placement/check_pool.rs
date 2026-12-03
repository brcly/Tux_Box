use super::super::{Images, Texture, color_plane, guest_read, upload};
use super::check_chunk;
use crate::device::heap::backing::{BackingRun, Exports, TEST_EXPORTS, TEST_SERIAL};
use crate::submit_profile::{Step, Tally};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
use windows::Win32::System::Threading::GetCurrentThreadId;

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn check_chunk_collects_all_changes_and_merges_profile() {
    let Some(device) = crate::device::placement::tests::hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x105),
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let plane = color_plane(&desc).unwrap();
    let stride = plane.size.next_multiple_of(65536.max(plane.alignment));
    let count = 64usize;
    let mem = unsafe { VirtualAlloc(None, stride as usize * (count + 1), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let first = (mem as u64).next_multiple_of(65536.max(plane.alignment));
    let images = Arc::new(Images::default());
    let textures: Vec<Arc<Texture>> =
        (0..count).map(|i| Texture::new(&device, &images, first + i as u64 * stride, &desc, None).unwrap()).collect();
    let mut tally = Tally::on();
    let mut scratch = guest_read::Scratch::default();
    let mut spares = upload::ByteSpares::default();
    let changes = check_chunk(&textures, 0, &mut tally, &mut scratch, &mut spares).unwrap();
    assert_eq!(changes.len(), count);
    assert_eq!(tally.units(Step::Digest).0, count as u64);
    unsafe { VirtualFree(mem, 0, MEM_RELEASE) }.unwrap();
}

static CALLER_TID: AtomicU64 = AtomicU64::new(0);
static ACCESS_CALLS: AtomicUsize = AtomicUsize::new(0);
static RELEASE_CALLS: AtomicUsize = AtomicUsize::new(0);
static WRONG_THREAD_ACCESS: AtomicUsize = AtomicUsize::new(0);
static WRONG_THREAD_RELEASE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn fake_acquire(_base: u64, _bytes: u64, _backing: *mut u64, _hold: *mut u64) -> i32 {
    0
}

unsafe extern "system" fn fake_acquire_runs(
    _base: u64,
    _bytes: u64,
    _runs: *mut BackingRun,
    _count: *mut u32,
    _hold: *mut u64,
) -> i32 {
    0
}

unsafe extern "system" fn fake_access(
    base: u64,
    bytes: u64,
    runs: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
) -> i32 {
    let tid = u64::from(unsafe { GetCurrentThreadId() });
    if tid != CALLER_TID.load(Ordering::Acquire) {
        WRONG_THREAD_ACCESS.fetch_add(1, Ordering::AcqRel);
    }
    ACCESS_CALLS.fetch_add(1, Ordering::AcqRel);
    unsafe {
        *runs = BackingRun { address: base, bytes };
        *count = 1;
        *hold = 1;
    }
    1
}

unsafe extern "system" fn fake_release(_hold: u64) {
    let tid = u64::from(unsafe { GetCurrentThreadId() });
    if tid != CALLER_TID.load(Ordering::Acquire) {
        WRONG_THREAD_RELEASE.fetch_add(1, Ordering::AcqRel);
    }
    RELEASE_CALLS.fetch_add(1, Ordering::AcqRel);
}

struct ExportsGuard;

impl Drop for ExportsGuard {
    fn drop(&mut self) {
        TEST_EXPORTS.set(None);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn check_chunk_runs_xmem_access_only_on_caller_thread() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = crate::device::placement::tests::hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x105),
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let plane = color_plane(&desc).unwrap();
    let stride = plane.size.next_multiple_of(65536.max(plane.alignment));
    let count = 64usize;
    let mem = unsafe { VirtualAlloc(None, stride as usize * (count + 1), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let first = (mem as u64).next_multiple_of(65536.max(plane.alignment));
    let images = Arc::new(Images::default());
    let textures: Vec<Arc<Texture>> =
        (0..count).map(|i| Texture::new(&device, &images, first + i as u64 * stride, &desc, None).unwrap()).collect();

    CALLER_TID.store(u64::from(unsafe { GetCurrentThreadId() }), Ordering::Release);
    ACCESS_CALLS.store(0, Ordering::Release);
    RELEASE_CALLS.store(0, Ordering::Release);
    WRONG_THREAD_ACCESS.store(0, Ordering::Release);
    WRONG_THREAD_RELEASE.store(0, Ordering::Release);
    TEST_EXPORTS.set(Some(Exports::with_access(fake_acquire, fake_acquire_runs, fake_access, fake_release)));
    let _guard = ExportsGuard;

    let mut tally = Tally::on();
    let mut scratch = guest_read::Scratch::default();
    let mut spares = upload::ByteSpares::default();
    let changes = check_chunk(&textures, 0, &mut tally, &mut scratch, &mut spares).unwrap();
    assert_eq!(changes.len(), count);
    assert_eq!(ACCESS_CALLS.load(Ordering::Acquire), count);
    assert_eq!(RELEASE_CALLS.load(Ordering::Acquire), count);
    assert_eq!(WRONG_THREAD_ACCESS.load(Ordering::Acquire), 0);
    assert_eq!(WRONG_THREAD_RELEASE.load(Ordering::Acquire), 0);
    assert_eq!(tally.units(Step::Resolve).0, count as u64);
    assert_eq!(tally.units(Step::Digest).0, count as u64);
    unsafe { VirtualFree(mem, 0, MEM_RELEASE) }.unwrap();
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn check_chunk_reuses_cached_runs_and_retries_active_mapping_state() {
    use super::super::tracking as d3d_tracking;
    use std::sync::atomic::AtomicU32;
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = crate::device::placement::tests::hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    static TEST_STATE: AtomicU64 = AtomicU64::new(0);
    // Boxed so each cell keeps its address while the vector grows: the provider holds pointers to them.
    #[allow(clippy::vec_box)]
    static CELLS: std::sync::Mutex<Vec<Box<AtomicU32>>> = std::sync::Mutex::new(Vec::new());
    unsafe extern "system" fn fake_mapping_state() -> *const AtomicU64 {
        &TEST_STATE
    }
    unsafe extern "system" fn pool_watch(_addr: u64, _bytes: u64, cell: *mut *const AtomicU32) -> u64 {
        let mut cells = CELLS.lock().unwrap();
        cells.push(Box::new(AtomicU32::new(3)));
        unsafe { cell.write(&**cells.last().unwrap()) };
        cells.len() as u64
    }
    unsafe extern "system" fn pool_rearm(id: u64) -> u32 {
        let cells = CELLS.lock().unwrap();
        cells[id as usize - 1].store(2, Ordering::Release);
        d3d_tracking::SECTION
    }
    unsafe extern "system" fn pool_scan() -> u32 {
        1
    }
    unsafe extern "system" fn pool_note(_addr: u64, _bytes: u64) {}
    unsafe extern "system" fn pool_unwatch(_id: u64) {}

    struct PoolGuards;
    impl Drop for PoolGuards {
        fn drop(&mut self) {
            TEST_EXPORTS.set(None);
            d3d_tracking::TEST_EXPORTS.set(None);
            TEST_STATE.store(0, Ordering::Release);
            CELLS.lock().unwrap().clear();
        }
    }

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x105),
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let plane = color_plane(&desc).unwrap();
    let stride = plane.size.next_multiple_of(65536.max(plane.alignment));
    let count = 32usize;
    let mem = unsafe { VirtualAlloc(None, stride as usize * (count + 1), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let first = (mem as u64).next_multiple_of(65536.max(plane.alignment));
    let images = Arc::new(Images::default());
    let textures: Vec<Arc<Texture>> =
        (0..count).map(|i| Texture::new(&device, &images, first + i as u64 * stride, &desc, None).unwrap()).collect();

    CALLER_TID.store(u64::from(unsafe { GetCurrentThreadId() }), Ordering::Release);
    ACCESS_CALLS.store(0, Ordering::Release);
    RELEASE_CALLS.store(0, Ordering::Release);
    WRONG_THREAD_ACCESS.store(0, Ordering::Release);
    WRONG_THREAD_RELEASE.store(0, Ordering::Release);
    TEST_STATE.store(0, Ordering::Release);
    CELLS.lock().unwrap().clear();

    TEST_EXPORTS.set(Some(Exports::with_access_and_state(
        fake_acquire,
        fake_acquire_runs,
        fake_access,
        fake_release,
        fake_mapping_state,
    )));
    d3d_tracking::TEST_EXPORTS.set(Some(d3d_tracking::Exports {
        watch: pool_watch,
        rearm: pool_rearm,
        scan: pool_scan,
        note: pool_note,
        unwatch: pool_unwatch,
        watch_held: None,
    }));
    let _guard = PoolGuards;

    let mut tally = Tally::on();
    for texture in &textures {
        let _ = texture.unwritten(0, &mut tally);
    }
    let mut scratch = guest_read::Scratch::default();
    let mut spares = upload::ByteSpares::default();
    let initial = check_chunk(&textures, 0, &mut tally, &mut scratch, &mut spares).unwrap();
    assert_eq!(initial.len(), count);
    assert_eq!(ACCESS_CALLS.load(Ordering::Acquire), count);
    assert_eq!(RELEASE_CALLS.load(Ordering::Acquire), count);
    for change in &initial {
        super::super::lock(&change.texture.contents).previous[change.level] = Some(change.digest);
    }

    let cached = check_chunk(&textures, 0, &mut tally, &mut scratch, &mut spares).unwrap();
    assert_eq!(cached.len(), 0);
    assert_eq!(ACCESS_CALLS.load(Ordering::Acquire), count, "second parallel chunk skips XMem access");
    assert_eq!(RELEASE_CALLS.load(Ordering::Acquire), count, "second parallel chunk skips XMem release");

    unsafe { *(first as *mut u8) ^= 0x55 };
    let changed = check_chunk(&textures, 0, &mut tally, &mut scratch, &mut spares).unwrap();
    assert_eq!(changed.len(), 1);
    assert_eq!(ACCESS_CALLS.load(Ordering::Acquire), count, "mutation found on cached workers without XMem");
    for change in &changed {
        super::super::lock(&change.texture.contents).previous[change.level] = Some(change.digest);
    }

    TEST_STATE.store(1, Ordering::Release);
    let retried = check_chunk(&textures, 0, &mut tally, &mut scratch, &mut spares).unwrap();
    assert_eq!(retried.len(), 0);
    assert_eq!(ACCESS_CALLS.load(Ordering::Acquire), 2 * count, "active mapping state retries sequentially on caller");
    assert_eq!(WRONG_THREAD_ACCESS.load(Ordering::Acquire), 0);
    assert_eq!(WRONG_THREAD_RELEASE.load(Ordering::Acquire), 0);

    unsafe { VirtualFree(mem, 0, MEM_RELEASE) }.unwrap();
}
