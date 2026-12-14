use super::*;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
use windows::Win32::System::Threading::WaitForSingleObject;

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

/// Pages the stand-in XMem reports touched, and the event of its last demotion.
static TOUCHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Held by each test that reports touches: the list is the whole process's,
/// so another test's demotions could otherwise take its page.
static SERIAL: Mutex<()> = Mutex::new(());

thread_local! {
    pub(super) static BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_full_tile_budget_only_needs_another_idle_search_after_a_release() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports::new(guard, pending, touched, demote, finish)));
    let page = HostPage::new(0x55);
    let address = page.0 as u64;
    let host: ID3D12Heap = unsafe {
        device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page.0.cast(), TILE_BYTES as usize)
    }
    .unwrap();
    let first = attach(&device, GpuTile::for_test(host.clone(), 0, address));
    let again = attach(&device, GpuTile::for_test(host, 0, address));
    let last = again.clone();
    assert!(first.page_slot().unwrap().copy().is_some());
    BUDGET.set(Some(USED.load(Ordering::Acquire)));
    drop(first);
    assert!(wanted());
    assert!(take_demotions().unwrap().is_none(), "another tile still binds the copy");
    assert!(!wanted(), "a full budget requested the same idle scan again");
    TOUCHED.lock().unwrap().push(address);
    assert!(wanted(), "CPU touches must still be drained before the next batch");
    assert_eq!(TOUCHED.lock().unwrap().pop(), Some(address));
    drop(again);
    assert!(take_demotions().unwrap().is_none(), "the cloned tile keeps the copy live");
    drop(last);
    assert!(wanted(), "the last clone freed the copy for reclamation");
    let retired = take_demotions().unwrap().expect("the idle page makes room");
    assert!(retired.slots.iter().any(|s| s.host == address));
    drop(retired);
    BUDGET.set(None);
    forget_address(address);
    TEST_EXPORTS.set(None);
}

unsafe extern "system" fn guard(host: u64, copy: u64) -> i32 {
    // XMem fills the copy from the page as it guards it.
    unsafe { core::ptr::copy_nonoverlapping(host as *const u8, copy as *mut u8, TILE_BYTES as usize) };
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
    1
}

unsafe extern "system" fn finish(_: u64) {}

/// A host page the GPU can reach, as XMem's view of a section page is.
struct HostPage(*mut u8);

impl HostPage {
    fn new(fill: u8) -> Self {
        let at = unsafe { VirtualAlloc(None, TILE_BYTES as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        unsafe { core::ptr::write_bytes(at.cast::<u8>(), fill, TILE_BYTES as usize) };
        Self(at.cast())
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.0, TILE_BYTES as usize) }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) }.unwrap();
    }
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TILE_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let properties = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let mut out: Option<ID3D12Resource> = None;
    unsafe { device.CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.unwrap();
    out.unwrap()
}

/// Runs `record` on `queue`, after `binds` tile bindings, and waits.
fn run(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    binds: impl FnOnce(&ID3D12CommandQueue),
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) {
    binds(queue);
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        record(&list);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let event = windows::Win32::System::Threading::CreateEventW(None, true, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        WaitForSingleObject(event, 10_000);
        let _ = CloseHandle(event);
        assert_eq!(fence.GetCompletedValue(), 1, "the GPU ran the work");
    }
}

fn read_back(device: &ID3D12Device, queue: &ID3D12CommandQueue, from: &ID3D12Resource) -> Vec<u8> {
    let readback = buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    run(device, queue, |_| {}, |list| unsafe { list.CopyBufferRegion(&readback, 0, from, 0, TILE_BYTES) });
    let mut mapped = core::ptr::null_mut();
    unsafe { readback.Map(0, None, Some(&mut mapped)) }.unwrap();
    unsafe { core::slice::from_raw_parts(mapped.cast::<u8>(), TILE_BYTES as usize) }.to_vec()
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_page_with_a_copy_keeps_gpu_writes_in_video_memory_until_its_copy_ends() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports::new(guard, pending, touched, demote, finish)));
    let page = HostPage::new(0xaa);
    let host: ID3D12Heap = unsafe {
        device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page.0.cast(), TILE_BYTES as usize)
    }
    .unwrap();
    let tile = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    let (heap, _) = tile.bound();
    assert_ne!(heap.as_raw(), host.as_raw(), "a new page's tiles bind its copy");
    let again = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    assert_eq!(again.bound().0.as_raw(), heap.as_raw(), "every tile of the page binds the same copy");
    let pages: std::collections::HashSet<u64> = [page.0 as u64, page.0 as u64 + TILE_BYTES].into();
    assert_eq!(copied_among(&pages), 1, "the ledger finds the page's copy and no other");

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TILE_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut reserved: Option<ID3D12Resource> = None;
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved) }.unwrap();
    let reserved = reserved.unwrap();
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let bind = |queue: &ID3D12CommandQueue| {
        crate::commands::page_mapping::update_tiles(
            queue,
            &reserved,
            &[(0, Some(&tile))],
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    };
    // The GPU writes the page through the buffer.
    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut mapped = core::ptr::null_mut();
    unsafe { upload.Map(0, None, Some(&mut mapped)) }.unwrap();
    unsafe { core::ptr::write_bytes(mapped.cast::<u8>(), 0x55, TILE_BYTES as usize) };
    run(&device, &queue, bind, |list| unsafe { list.CopyBufferRegion(&reserved, 0, &upload, 0, TILE_BYTES) });
    assert!(page.bytes().iter().all(|&b| b == 0xaa), "the GPU wrote the copy, not the host page");
    let mut seen = [0u8; 16];
    assert!(read(&tile, 100, &mut seen), "a tile read goes to the copy");
    assert_eq!(seen, [0x55; 16]);

    // The CPU touched the page: its copy ends, goes back, and the tile binds
    // the host page again.
    assert!(!wanted() || TOUCHED.lock().unwrap().is_empty());
    TOUCHED.lock().unwrap().push(page.0 as u64);
    assert!(wanted());
    let demotion = take_demotions().unwrap().expect("the touched page's copy ends");
    assert_eq!(demotion.copies.len(), 1);
    assert_eq!(tile.bound().0.as_raw(), host.as_raw(), "from now on the tile binds the host page");
    assert_eq!(copied_among(&pages), 0, "an ended copy is not counted");
    let back = copies_back(&device, &demotion).unwrap().expect("an untouched copy goes back");
    let copy_back = |queue: &ID3D12CommandQueue| {
        unsafe { queue.ExecuteCommandLists(&[Some(back.list.cast().unwrap())]) };
        bind(queue);
    };
    run(&device, &queue, copy_back, |_| {});
    drop(demotion);
    assert!(page.bytes().iter().all(|&b| b == 0x55), "the GPU's writes reached the host page");
    unsafe { page.0.add(8).write(0x77) };
    let seen = read_back(&device, &queue, &reserved);
    assert_eq!(seen[8], 0x77, "the buffer reads the host page");
    assert_eq!(seen[9], 0x55);
    drop((tile, again));
    let fresh = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    assert_eq!(fresh.bound().0.as_raw(), host.as_raw(), "a touched page gets no copy again");
    TEST_EXPORTS.set(None);
}

/// Whether the stand-in XMem has seen the CPU write the page.
static WRITTEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe extern "system" fn current(_: u64) -> i32 {
    i32::from(!WRITTEN.load(std::sync::atomic::Ordering::Acquire))
}

unsafe extern "system" fn protection(_: u64) -> u32 {
    windows::Win32::System::Memory::PAGE_READWRITE.0
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_page_the_cpu_wrote_is_read_from_itself_and_a_guard_hides_from_protection_checks() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports { current, protection, ..Exports::new(guard, pending, touched, demote, finish) }));
    let page = HostPage::new(0xaa);
    let host: ID3D12Heap = unsafe {
        device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page.0.cast(), TILE_BYTES as usize)
    }
    .unwrap();
    let tile = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    assert_ne!(tile.bound().0.as_raw(), host.as_raw(), "the page has a copy");
    unsafe { page.0.add(4).write(0x77) };
    let mut seen = [0u8; 1];
    assert!(tile.read(4, &mut seen));
    assert_eq!(seen, [0xaa], "until the CPU writes the page, its copy holds the bytes");
    WRITTEN.store(true, std::sync::atomic::Ordering::Release);
    assert!(tile.read(4, &mut seen));
    assert_eq!(seen, [0x77], "after, the page does");

    // A guard leaves the page no access; a check of it sees the title's protection.
    let guarded = HostPage::new(0);
    let mut old = windows::Win32::System::Memory::PAGE_PROTECTION_FLAGS(0);
    unsafe {
        windows::Win32::System::Memory::VirtualProtect(
            guarded.0.cast(),
            TILE_BYTES as usize,
            windows::Win32::System::Memory::PAGE_NOACCESS,
            &mut old,
        )
    }
    .unwrap();
    let mut info = windows::Win32::System::Memory::MEMORY_BASIC_INFORMATION::default();
    let address = guarded.0 as u64 + 0x100;
    assert_ne!(
        unsafe { windows::Win32::System::Memory::VirtualQuery(Some(address as _), &mut info, size_of_val(&info)) },
        0
    );
    title_protection(address, &mut info);
    assert_eq!(info.Protect, windows::Win32::System::Memory::PAGE_READWRITE);
    assert_eq!(
        info.BaseAddress as u64 + info.RegionSize as u64,
        guarded.0 as u64 + TILE_BYTES,
        "the region ends with the page"
    );
    unsafe { windows::Win32::System::Memory::VirtualProtect(guarded.0.cast(), TILE_BYTES as usize, old, &mut old) }
        .unwrap();
    // End the copy before its page goes, as a touch would.
    TOUCHED.lock().unwrap().push(page.0 as u64);
    drop(take_demotions().unwrap().expect("the page's copy ends"));
    drop(tile);
    // The registry remembers the page's address as one that had a copy; the
    // page stays so that no other test's page gets it.
    core::mem::forget(page);
    WRITTEN.store(false, std::sync::atomic::Ordering::Release);
    TEST_EXPORTS.set(None);
}

/// Whether the last refresh asked XMem to keep the copy.
static KEEP_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// XMem's answer for a page it can guard: the copy goes on when asked to
/// keep it, and ends otherwise.
unsafe extern "system" fn refresh(_: u64, keep: i32) -> i32 {
    KEEP_ASKED.store(keep != 0, std::sync::atomic::Ordering::Release);
    keep
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_page_the_cpu_writes_often_goes_back_to_host_memory() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports { refresh, ..Exports::new(guard, pending, touched, demote, finish) }));
    let page = HostPage::new(0);
    let host: ID3D12Heap = unsafe {
        device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page.0.cast(), TILE_BYTES as usize)
    }
    .unwrap();
    let tile = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    let copy = tile.bound().0;
    assert_ne!(copy.as_raw(), host.as_raw());
    let asked = || KEEP_ASKED.load(std::sync::atomic::Ordering::Acquire);
    for _ in 0..REFRESHES {
        TOUCHED.lock().unwrap().push(page.0 as u64);
        assert!(take_demotions().unwrap().is_none(), "XMem brought the writes in; the copy goes on");
        assert!(asked(), "guarded again");
        assert_eq!(tile.bound().0.as_raw(), copy.as_raw());
    }
    TOUCHED.lock().unwrap().push(page.0 as u64);
    let demotion = take_demotions().unwrap().expect("a page written that often ends its copy");
    assert!(!asked());
    assert_eq!(tile.bound().0.as_raw(), host.as_raw(), "its tile binds the host page again");
    drop(demotion);
    drop(tile);
    // The registry remembers the page's address; no other test's page gets it.
    core::mem::forget(page);
    TEST_EXPORTS.set(None);
}

/// The copies' heaps are video memory the ledger has to show: run 377 held
/// 2 GiB of them, outside every category.
#[test]
#[cfg_attr(miri, ignore = "Miri cannot call D3D12CreateDevice")]
fn a_slab_of_copies_is_charged_to_the_ledger() {
    let Some(device) = hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let slab = Slab::new(&device).unwrap();
    let text = crate::device::charges::text();
    assert!(text.contains("tile copies"), "{text}");
    drop(slab);
}

/// Where the stand-in XMem put the home copy: a page standing for the
/// title's address.
/// Forget what earlier tests left in the registry for `host`.
fn forget_address(host: u64) {
    let mut registry = registry();
    registry.never.remove(&host);
    registry.slots.remove(&host);
}

static HOME_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe extern "system" fn home(host: u64, copy: u64) -> i32 {
    // As XMem: fill the copy, then its mapping moves to the title's address.
    unsafe { guard(host, copy) };
    let title = HOME_AT.load(std::sync::atomic::Ordering::Acquire);
    unsafe { core::ptr::copy_nonoverlapping(copy as *const u8, title as *mut u8, TILE_BYTES as usize) };
    unsafe { core::ptr::write_bytes(copy as *mut u8, 0xee, TILE_BYTES as usize) };
    2
}

unsafe extern "system" fn copy_access(_: u64, offset: u64, buffer: *mut u8, bytes: u64, write: i32) -> i32 {
    let at = (HOME_AT.load(std::sync::atomic::Ordering::Acquire) + offset) as *mut u8;
    let bytes = bytes as usize;
    unsafe {
        if write != 0 {
            core::ptr::copy_nonoverlapping(buffer.cast_const(), at, bytes);
        } else {
            core::ptr::copy_nonoverlapping(at.cast_const(), buffer, bytes);
        }
    }
    2
}

unsafe extern "system" fn home_counts(out: *mut [u64; 4]) {
    unsafe { out.write([0; 4]) };
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_tile_on_a_home_copy_reads_and_writes_it_at_the_title_address() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else { return };
    let title = HostPage::new(0);
    HOME_AT.store(title.0 as u64, std::sync::atomic::Ordering::Release);
    TEST_EXPORTS.set(Some(Exports {
        home: Some((home, copy_access, home_counts)),
        ..Exports::new(guard, pending, touched, demote, finish)
    }));
    let page = HostPage::new(0xaa);
    let host: ID3D12Heap = unsafe {
        device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page.0.cast(), TILE_BYTES as usize)
    }
    .unwrap();
    // The registry is the process's, and outlives pages earlier tests gave
    // back: one of them may have left this address refused.
    forget_address(page.0 as u64);
    let tile = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    assert_ne!(tile.bound().0.as_raw(), host.as_raw(), "the page has a copy");
    let mut seen = [0u8; 1];
    assert!(tile.read(4, &mut seen));
    assert_eq!(seen, [0xaa], "the copy's bytes, read where the copy now is");
    tile.write(8, &[0x5c]).unwrap();
    assert_eq!(title.bytes()[8], 0x5c, "a write reaches the copy at the title's address");
    assert_eq!(page.bytes()[8], 0xaa, "and not the host page, out of date while the copy is its home");
    // End the copy before its page goes, as a touch would.
    TOUCHED.lock().unwrap().push(page.0 as u64);
    drop(take_demotions().unwrap().expect("the page's copy ends"));
    drop(tile);
    core::mem::forget(page);
    TEST_EXPORTS.set(None);
}

unsafe extern "system" fn promote(_: u64, _: u64, _: HANDLE) -> i32 {
    // XMem guards the page and leaves the copy for the GPU to fill.
    1
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_page_whose_copy_ended_gets_one_again_once_quiet_filled_on_the_gpu() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else { return };
    TEST_EXPORTS.set(Some(Exports::new(guard, pending, touched, demote, finish).with_promote(promote)));
    let page = HostPage::new(0xaa);
    let host: ID3D12Heap = unsafe {
        device.cast::<ID3D12Device13>().unwrap().OpenExistingHeapFromAddress1(page.0.cast(), TILE_BYTES as usize)
    }
    .unwrap();
    let tile = attach(&device, GpuTile::for_test(host.clone(), 0, page.0 as u64));
    TOUCHED.lock().unwrap().push(page.0 as u64);
    drop(take_demotions().unwrap().expect("the touched page's copy ends"));
    assert_eq!(tile.bound().0.as_raw(), host.as_raw());

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TILE_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut reserved: Option<ID3D12Resource> = None;
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved) }.unwrap();
    let reserved = reserved.unwrap();
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let bind = |queue: &ID3D12CommandQueue| {
        crate::commands::page_mapping::update_tiles(
            queue,
            &reserved,
            &[(0, Some(&tile))],
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    };
    let upload = |fill: u8| {
        let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut mapped = core::ptr::null_mut();
        unsafe { upload.Map(0, None, Some(&mut mapped)) }.unwrap();
        unsafe { core::ptr::write_bytes(mapped.cast::<u8>(), fill, TILE_BYTES as usize) };
        upload
    };
    // GPU work writes the page in host memory, where its tiles bind it.
    let first = upload(0x55);
    run(&device, &queue, bind, |list| unsafe { list.CopyBufferRegion(&reserved, 0, &first, 0, TILE_BYTES) });
    assert!(page.bytes().iter().all(|&b| b == 0x55));

    assert!(
        take_promotions(&device, std::time::Duration::from_secs(3600)).unwrap().is_none(),
        "a page touched just now stays in host memory"
    );
    let promotion =
        take_promotions(&device, std::time::Duration::ZERO).unwrap().expect("a quiet page gets a copy again");
    let slot = tile.page_slot().unwrap();
    assert!(promotion.slots.iter().any(|promoted| Arc::ptr_eq(promoted, slot)));
    assert_ne!(tile.bound().0.as_raw(), host.as_raw(), "its tiles bind the copy from now on");
    let fill = copies_in(&device, &promotion).unwrap().expect("the GPU fills the copy from the page");
    let fill_and_bind = |queue: &ID3D12CommandQueue| {
        unsafe { queue.ExecuteCommandLists(&[Some(fill.list.cast().unwrap())]) };
        bind(queue);
    };
    let second = upload(0x66);
    run(&device, &queue, fill_and_bind, |list| unsafe { list.CopyBufferRegion(&reserved, 0, &second, 0, 256) });
    assert!(page.bytes().iter().all(|&b| b == 0x55), "GPU work after the binding writes the copy");
    let mut seen = [0u8; 4];
    assert!(read(&tile, 252, &mut seen));
    assert_eq!(seen, [0x66; 4]);
    assert!(read(&tile, 256, &mut seen));
    assert_eq!(seen, [0x55; 4], "the fill brought in what GPU work wrote to the page");
    drop(promotion);
    // The page goes as a freed one would: its copy ends, and a later test
    // that gets the same address back starts afresh.
    TOUCHED.lock().unwrap().push(page.0 as u64);
    drop(take_demotions().unwrap().expect("the copy ends"));
    forget_address(page.0 as u64);
    TEST_EXPORTS.set(None);
}
