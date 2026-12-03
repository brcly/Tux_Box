use super::super::upload::Transfer;
use super::super::{Images, Texture, color_plane};
use crate::device::heap::backing::{BackingRun, Exports, TEST_EXPORTS, TEST_SERIAL};
use crate::submit_profile::{Count, Step, Tally};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;
use windows::Win32::Foundation::{
    ERROR_INVALID_ADDRESS, ERROR_MORE_DATA, ERROR_NOT_FOUND, ERROR_NOT_SUPPORTED, SetLastError, WIN32_ERROR,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};

const PAGE: u64 = 65536;

// A fake XMem: guest pages `GUEST..GUEST + PAGES * PAGE` are held at `HOST`,
// except that the pages from `SPLIT` on are one page further on, so that a
// texture over that page spans two host runs.
static GUEST: AtomicU64 = AtomicU64::new(0);
static HOST: AtomicU64 = AtomicU64::new(0);
static PAGES: AtomicU64 = AtomicU64::new(0);
static SPLIT: AtomicU64 = AtomicU64::new(0);
static FAIL_WITH: AtomicU32 = AtomicU32::new(0);
/// Guest pages `HOLE..HOLE_END` have nothing mapped.
static HOLE: AtomicU64 = AtomicU64::new(0);
static HOLE_END: AtomicU64 = AtomicU64::new(0);

fn in_hole(page: u64) -> bool {
    (HOLE.load(Ordering::Acquire)..HOLE_END.load(Ordering::Acquire)).contains(&page)
}
static ACQUIRED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

fn fake_runs(address: u64, bytes: u64) -> Result<Vec<BackingRun>, WIN32_ERROR> {
    let fail = FAIL_WITH.load(Ordering::Acquire);
    if fail != 0 {
        return Err(WIN32_ERROR(fail));
    }
    let guest = GUEST.load(Ordering::Acquire);
    let end = guest + PAGES.load(Ordering::Acquire) * PAGE;
    if address + bytes <= guest || address >= end {
        return Err(ERROR_NOT_FOUND);
    }
    if address < guest || address + bytes > end {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if (address..address + bytes).step_by(PAGE as usize).any(in_hole) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    Ok(fake_access_runs(address, bytes))
}

/// The runs of a range inside the fake's pages, with address zero over the hole.
fn fake_access_runs(address: u64, bytes: u64) -> Vec<BackingRun> {
    let (guest, host) = (GUEST.load(Ordering::Acquire), HOST.load(Ordering::Acquire));
    let split = guest + SPLIT.load(Ordering::Acquire) * PAGE;
    let mut runs: Vec<BackingRun> = Vec::new();
    for page in (address..address + bytes).step_by(PAGE as usize) {
        let at = if in_hole(page) { 0 } else { host + (page - guest) + if page >= split { PAGE } else { 0 } };
        match runs.last_mut() {
            Some(last) if at == 0 && last.address == 0 => last.bytes += PAGE,
            Some(last) if at != 0 && last.address != 0 && last.address + last.bytes == at => last.bytes += PAGE,
            _ => runs.push(BackingRun { address: at, bytes: PAGE }),
        }
    }
    runs
}

/// `TuxBoxAcquirePhysicalAccess`: as `fake_acquire_runs`, but a hole is a run at address zero.
unsafe extern "system" fn fake_access(
    address: u64,
    bytes: u64,
    output: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
) -> i32 {
    let hole = (HOLE.load(Ordering::Acquire), HOLE_END.load(Ordering::Acquire));
    let runs = if hole.0 == hole.1 {
        fake_runs(address, bytes)
    } else {
        HOLE_END.store(hole.0, Ordering::Release);
        let checked = fake_runs(address, bytes);
        HOLE_END.store(hole.1, Ordering::Release);
        checked.map(|_| fake_access_runs(address, bytes))
    };
    let runs = match runs {
        Ok(runs) if runs.iter().any(|run| run.address != 0) => runs,
        Ok(_) => {
            unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
            return 0;
        }
        Err(error) => {
            unsafe { SetLastError(error) };
            return 0;
        }
    };
    let capacity = unsafe { count.read() } as usize;
    unsafe { count.write(runs.len() as u32) };
    if capacity < runs.len() {
        unsafe { SetLastError(ERROR_MORE_DATA) };
        return 0;
    }
    for (i, run) in runs.iter().enumerate() {
        unsafe { output.add(i).write(*run) };
    }
    unsafe { hold.write(ACQUIRED.fetch_add(1, Ordering::AcqRel) + 1) };
    1
}

unsafe extern "system" fn fake_acquire(address: u64, bytes: u64, backing: *mut u64, hold: *mut u64) -> i32 {
    let runs = match fake_runs(address, bytes) {
        Ok(runs) if runs.len() == 1 => runs,
        Ok(_) => {
            unsafe { SetLastError(ERROR_NOT_SUPPORTED) };
            return 0;
        }
        Err(error) => {
            unsafe { SetLastError(error) };
            return 0;
        }
    };
    unsafe {
        backing.write(runs[0].address);
        hold.write(ACQUIRED.fetch_add(1, Ordering::AcqRel) + 1);
    }
    1
}

unsafe extern "system" fn fake_acquire_runs(
    address: u64,
    bytes: u64,
    output: *mut BackingRun,
    count: *mut u32,
    hold: *mut u64,
) -> i32 {
    let runs = match fake_runs(address, bytes) {
        Ok(runs) => runs,
        Err(error) => {
            unsafe { SetLastError(error) };
            return 0;
        }
    };
    let capacity = unsafe { count.read() } as usize;
    unsafe { count.write(runs.len() as u32) };
    if capacity < runs.len() {
        unsafe { SetLastError(ERROR_MORE_DATA) };
        return 0;
    }
    for (i, run) in runs.iter().enumerate() {
        unsafe { output.add(i).write(*run) };
    }
    unsafe { hold.write(ACQUIRED.fetch_add(1, Ordering::AcqRel) + 1) };
    1
}

unsafe extern "system" fn fake_release(_hold: u64) {
    RELEASED.fetch_add(1, Ordering::AcqRel);
}

fn hardware_device() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut index = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 != 0) {
            continue;
        }
        let mut device = None;
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok() {
            return device;
        }
    }
    None
}

fn desc(width: u32, format: DXGI_FORMAT, layout: i32, mips: u16) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width.into(),
        Height: width,
        DepthOrArraySize: 1,
        MipLevels: mips,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(layout),
        ..Default::default()
    }
}

/// `count` textures one after another in fake XMem memory, whose host pages
/// hold a pattern.
struct Setup {
    _serial: std::sync::MutexGuard<'static, ()>,
    device: ID3D12Device,
    _images: Arc<Images>,
    transfer: Transfer,
    textures: Vec<Arc<Texture>>,
    guest: *mut core::ffi::c_void,
    host: *mut core::ffi::c_void,
}

impl Setup {
    fn new(desc: &D3D12_RESOURCE_DESC, count: u64) -> Option<Self> {
        let serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(device) = hardware_device() else {
            println!("no hardware adapter");
            return None;
        };
        let plane = color_plane(desc).unwrap();
        let stride = plane.size.next_multiple_of(PAGE.max(plane.alignment));
        let pages = stride * count / PAGE;
        // The guest range is only reserved, so reading it rather than its
        // backing fails.
        let guest = unsafe { VirtualAlloc(None, (stride * (count + 1)) as usize, MEM_RESERVE, PAGE_NOACCESS) };
        let host =
            unsafe { VirtualAlloc(None, ((pages + 1) * PAGE) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!guest.is_null() && !host.is_null());
        let first = (guest as u64).next_multiple_of(PAGE.max(plane.alignment));
        GUEST.store(first, Ordering::Release);
        HOST.store(host as u64, Ordering::Release);
        PAGES.store(pages, Ordering::Release);
        SPLIT.store(pages / 2 + 1, Ordering::Release);
        FAIL_WITH.store(0, Ordering::Release);
        HOLE.store(0, Ordering::Release);
        HOLE_END.store(0, Ordering::Release);
        TEST_EXPORTS.set(Some(Exports::with_runs(fake_acquire, fake_acquire_runs, fake_release)));
        let images = Arc::new(Images::default());
        let textures =
            (0..count).map(|i| Texture::new(&device, &images, first + i * stride, desc, None).unwrap()).collect();
        let bytes = unsafe { std::slice::from_raw_parts_mut(host.cast::<u8>(), ((pages + 1) * PAGE) as usize) };
        bytes.iter_mut().enumerate().for_each(|(i, b)| *b = (i as u8).wrapping_mul(31) ^ (i >> 13) as u8);
        let transfer = Transfer::new(&device).unwrap();
        Some(Self { _serial: serial, device, _images: images, transfer, textures, guest, host })
    }

    fn refresh(&mut self) -> Tally {
        let mut tally = Tally::on();
        self.transfer
            .refresh(&self.device, &self.textures, crate::device::placement::tracking::arrival(), &mut tally)
            .unwrap();
        tally
    }

    /// Has the fake XMem offer `TuxBoxAcquirePhysicalAccess`, and unmaps the
    /// pages that lie wholly inside mip `level` of `texture`.
    fn unmap_mip(&self, texture: &Texture, level: usize) {
        TEST_EXPORTS.set(Some(Exports::with_access(fake_acquire, fake_acquire_runs, fake_access, fake_release)));
        let mip = &texture.mips[level];
        let start = (texture.address + mip.source.start).next_multiple_of(PAGE);
        let end = (texture.address + mip.source.end) & !(PAGE - 1);
        assert!(start < end);
        HOLE.store(start, Ordering::Release);
        HOLE_END.store(end, Ordering::Release);
    }

    /// The host byte that holds guest `address`.
    fn host_byte(&self, address: u64) -> *mut u8 {
        let runs = fake_runs(address & !(PAGE - 1), PAGE).unwrap();
        (runs[0].address + (address & (PAGE - 1))) as *mut u8
    }
}

impl Drop for Setup {
    fn drop(&mut self) {
        TEST_EXPORTS.set(None);
        FAIL_WITH.store(0, Ordering::Release);
        self.textures.clear();
        unsafe {
            VirtualFree(self.guest, 0, MEM_RELEASE).unwrap();
            VirtualFree(self.host, 0, MEM_RELEASE).unwrap();
        }
    }
}

fn chain() -> D3D12_RESOURCE_DESC {
    desc(1024, DXGI_FORMAT_BC1_UNORM, 0x105, 11)
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_unchanged_texture_is_resolved_once_and_copies_nothing() {
    let Some(mut setup) = Setup::new(&chain(), 2) else { return };
    let mips = setup.textures[0].mips.len() as u64;
    assert!(mips > 4);
    let first = setup.refresh();
    assert_eq!(first.units(Step::Upload).0, 2 * mips, "every mip uploads once");
    let acquired = ACQUIRED.load(Ordering::Acquire);
    let released = RELEASED.load(Ordering::Acquire);
    let again = setup.refresh();
    assert_eq!(again.units(Step::Upload), (0, 0));
    assert_eq!(again.units(Step::Read), (0, 0), "an unchanged mip is not copied");
    assert_eq!(ACQUIRED.load(Ordering::Acquire) - acquired, 2, "one XMem call per texture");
    assert_eq!(RELEASED.load(Ordering::Acquire) - released, 2);
    assert_eq!(again.counted(Count::InPlace).0, 2 * mips);
    assert_eq!(again.counted(Count::Faulted), (0, 0));
    // The old way, for comparison: an XMem call and a copy per mip.
    for texture in &setup.textures {
        super::lock(&texture.contents).faulted = true;
    }
    let acquired = ACQUIRED.load(Ordering::Acquire);
    let old = setup.refresh();
    assert_eq!(ACQUIRED.load(Ordering::Acquire) - acquired, 2 * mips);
    assert_eq!(old.units(Step::Read).0, 2 * mips);
    assert_eq!(old.units(Step::Upload), (0, 0));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_changed_byte_in_any_mip_is_uploaded() {
    let Some(mut setup) = Setup::new(&chain(), 1) else { return };
    setup.refresh();
    let texture = setup.textures[0].clone();
    // The first and last byte of each mip, and the byte before a page boundary in it.
    for (level, mip) in texture.mips.iter().enumerate() {
        let start = texture.address + mip.source.start;
        let end = texture.address + mip.source.end;
        let near_page = (start + 1).next_multiple_of(PAGE).min(end) - 1;
        for at in [start, end - 1, near_page] {
            unsafe { *setup.host_byte(at) ^= 0x10 };
            let tally = setup.refresh();
            assert_eq!(tally.units(Step::Upload).0, 1, "mip {level} byte {:#x}", at - texture.address);
            assert_eq!(setup.refresh().units(Step::Upload).0, 0, "mip {level} uploads once");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_mip_across_two_host_runs_digests_as_one() {
    // One large mip, which the fake splits between two host runs.
    let Some(mut setup) = Setup::new(&desc(2048, DXGI_FORMAT_R8G8B8A8_UNORM, 0x100, 1), 1) else { return };
    let texture = setup.textures[0].clone();
    let mip = &texture.mips[0];
    let first_page = (texture.address + mip.source.start) & !(PAGE - 1);
    let last_page = (texture.address + mip.source.end).next_multiple_of(PAGE);
    assert!(fake_runs(first_page, last_page - first_page).unwrap().len() > 1);
    setup.refresh();
    assert_eq!(setup.refresh().units(Step::Upload).0, 0);
    let split = GUEST.load(Ordering::Acquire) + SPLIT.load(Ordering::Acquire) * PAGE;
    for at in [split - 1, split] {
        unsafe { *setup.host_byte(at) ^= 1 };
        assert_eq!(setup.refresh().units(Step::Upload).0, 1, "byte at {:#x}", at - texture.address);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GetModuleHandleW, which Miri cannot emulate")]
fn a_noaccess_page_falls_back_and_recovers() {
    assert!(super::guarded_copy::available());
    let Some(mut setup) = Setup::new(&chain(), 1) else { return };
    setup.refresh();
    let texture = setup.textures[0].clone();
    let page = setup.host_byte(texture.address) as usize & !(PAGE as usize - 1);
    let mut old = PAGE_PROTECTION_FLAGS::default();
    // A page the title made inaccessible, as an XMem secondary alias is.
    unsafe { VirtualProtect(page as _, PAGE as usize, PAGE_NOACCESS, &mut old).unwrap() };
    let faulted = setup.refresh();
    assert_ne!(faulted.counted(Count::Faulted).0, 0, "the in-place read faulted");
    assert_ne!(faulted.counted(Count::UnreadNoAccess).0, 0, "and the old read failed too");
    assert_eq!(faulted.units(Step::Upload).0, 0);
    // While it stays unreadable, the texture is read the old way, without faulting.
    let again = setup.refresh();
    assert_eq!(again.units(Step::Resolve).0, 0);
    assert_ne!(again.counted(Count::Faulted).0, 0);
    unsafe { VirtualProtect(page as _, PAGE as usize, PAGE_READWRITE, &mut old).unwrap() };
    // The mips that could not be read upload once they can be.
    assert_ne!(setup.refresh().units(Step::Upload).0, 0);
    let fast = setup.refresh();
    assert_eq!(fast.units(Step::Resolve).0, 1, "back to reading in place");
    assert_eq!(fast.counted(Count::Faulted), (0, 0));
    assert_eq!(fast.units(Step::Upload), (0, 0));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_range_xmem_refuses_is_read_the_old_way() {
    let Some(mut setup) = Setup::new(&chain(), 1) else { return };
    setup.refresh();
    FAIL_WITH.store(ERROR_INVALID_ADDRESS.0, Ordering::Release);
    let refused = setup.refresh();
    let mips = setup.textures[0].mips.len() as u64;
    assert_eq!(refused.counted(Count::Refused).0, mips);
    assert_eq!(refused.counted(Count::UnreadUnmapped).0, mips);
    FAIL_WITH.store(0, Ordering::Release);
    // Unreadable mips forget their digest, so they upload once readable.
    assert_eq!(setup.refresh().units(Step::Upload).0, mips);
    assert_eq!(setup.refresh().units(Step::Upload).0, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_texture_with_an_unmapped_mip_is_still_read_in_place() {
    // A streamed texture whose largest mip the title has not mapped.
    let Some(mut setup) = Setup::new(&chain(), 2) else { return };
    let texture = setup.textures[1].clone();
    let mips = texture.mips.len() as u64;
    let largest = (0..texture.mips.len())
        .max_by_key(|&level| texture.mips[level].source.end - texture.mips[level].source.start)
        .unwrap();
    setup.unmap_mip(&texture, largest);
    // Mips that share a page with the hole cannot be read either.
    let unmapped = texture
        .mips
        .iter()
        .filter(|mip| {
            (texture.address + mip.source.start..texture.address + mip.source.end)
                .step_by(4096)
                .any(|at| in_hole(at & !(PAGE - 1)))
        })
        .count() as u64;
    assert!((1..mips).contains(&unmapped));
    assert_eq!(setup.refresh().units(Step::Upload).0, 2 * mips - unmapped);
    let acquired = ACQUIRED.load(Ordering::Acquire);
    let again = setup.refresh();
    assert_eq!(again.counted(Count::Refused), (0, 0), "XMem resolves the mapped pages");
    assert_eq!(again.counted(Count::InPlace).0, 2 * mips - unmapped);
    assert_eq!(again.counted(Count::UnreadUnmapped).0, unmapped);
    assert_eq!(again.units(Step::Read), (0, 0), "and nothing is copied to find that out");
    assert_eq!(ACQUIRED.load(Ordering::Acquire) - acquired, 2, "one XMem call per texture");
    assert_eq!(again.units(Step::Upload), (0, 0));
    // The pages arrive: the mip uploads.
    HOLE_END.store(HOLE.load(Ordering::Acquire), Ordering::Release);
    assert_eq!(setup.refresh().units(Step::Upload).0, unmapped);
    assert_eq!(setup.refresh().units(Step::Upload).0, 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn memory_outside_xmem_is_read_at_its_address() {
    let Some(setup) = Setup::new(&chain(), 1) else { return };
    // A texture in ordinary memory, which the fake says is not XMem's.
    let plane = color_plane(&chain()).unwrap();
    let memory = unsafe { VirtualAlloc(None, (plane.size + PAGE) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let address = (memory as u64).next_multiple_of(PAGE.max(plane.alignment));
    let images = Arc::new(Images::default());
    let texture = Texture::new(&setup.device, &images, address, &chain(), None).unwrap();
    let mut transfer = Transfer::new(&setup.device).unwrap();
    let mut refresh = || {
        let mut tally = Tally::on();
        transfer
            .refresh(
                &setup.device,
                std::slice::from_ref(&texture),
                crate::device::placement::tracking::arrival(),
                &mut tally,
            )
            .unwrap();
        tally
    };
    let mips = texture.mips.len() as u64;
    let first = refresh();
    assert_eq!(first.counted(Count::NotXmem).0, mips);
    assert_eq!(first.units(Step::Upload).0, mips);
    let again = refresh();
    assert_eq!(again.units(Step::Upload).0, 0);
    assert_eq!(again.units(Step::Read), (0, 0), "unchanged non-XMem mips copy nothing");
    unsafe { *(address as *mut u8).add(texture.mips[0].source.start as usize) ^= 4 };
    assert_eq!(refresh().units(Step::Upload).0, 1);
    drop((texture, transfer));
    unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
}

fn cases() -> [(&'static str, D3D12_RESOURCE_DESC, u64); 3] {
    [
        ("BC7 128x128 0x105 x2048", desc(128, DXGI_FORMAT_BC7_UNORM, 0x105, 8), 2048),
        ("BC1 1024x1024 0x105 x64", chain(), 64),
        ("RGBA8 2048x2048 0x105 x8", desc(2048, DXGI_FORMAT_R8G8B8A8_UNORM, 0x105, 12), 8),
    ]
}

/// Times unchanged refreshes of `textures`, the old way and in place, with
/// profiling off as in a game run. Where XMem watches the textures for writes,
/// those two are forced by noting every texture written, and a third line
/// times the refresh as it then runs: a scan and one look per texture.
fn report(name: &str, device: &ID3D12Device, transfer: &mut Transfer, textures: &[Arc<Texture>]) {
    let mib = textures
        .iter()
        .flat_map(|texture| texture.mips.iter().map(|mip| (mip.source.end - mip.source.start) as f64))
        .sum::<f64>()
        / 1048576.0;
    let mips: usize = textures.iter().map(|texture| texture.mips.len()).sum();
    transfer.refresh(device, textures, crate::device::placement::tracking::arrival(), &mut Tally::on()).unwrap();
    transfer.refresh(device, textures, crate::device::placement::tracking::arrival(), &mut Tally::on()).unwrap();
    let watched = textures[0].watch.get().is_some_and(Option::is_some);
    const ROUNDS: u32 = 5;
    let line = |what: &str, elapsed: f64| {
        let ms = elapsed / f64::from(ROUNDS);
        println!(
            "{name} ({mib:.1} MiB, {mips} mips) unchanged, {what}: {ms:.3} ms, {:.5} ms/MiB, {:.3} us/texture",
            ms / mib,
            ms * 1e3 / textures.len() as f64,
        );
    };
    for old in [true, false, true, false] {
        let mut elapsed = 0.0;
        for _ in 0..ROUNDS {
            for texture in textures {
                super::lock(&texture.contents).faulted = old;
                texture.noted.store(true, Ordering::Release);
            }
            let start = Instant::now();
            transfer
                .refresh(device, textures, crate::device::placement::tracking::arrival(), &mut Tally::default())
                .unwrap();
            elapsed += start.elapsed().as_secs_f64() * 1e3;
        }
        // Nothing was uploaded, and the in-place read did not fault.
        for texture in textures {
            texture.noted.store(true, Ordering::Release);
        }
        let mut tally = Tally::on();
        transfer.refresh(device, textures, crate::device::placement::tracking::arrival(), &mut tally).unwrap();
        assert_eq!(tally.units(Step::Upload).0, 0);
        assert_eq!(tally.counted(Count::InPlace).0, mips as u64);
        line(if old { "old way" } else { "in place" }, elapsed);
    }
    if !watched {
        return;
    }
    for _ in 0..2 {
        let mut elapsed = 0.0;
        for _ in 0..ROUNDS {
            let start = Instant::now();
            transfer
                .refresh(device, textures, crate::device::placement::tracking::arrival(), &mut Tally::default())
                .unwrap();
            elapsed += start.elapsed().as_secs_f64() * 1e3;
        }
        let mut tally = Tally::on();
        transfer.refresh(device, textures, crate::device::placement::tracking::arrival(), &mut tally).unwrap();
        assert_eq!(tally.units(Step::Digest), (0, 0));
        assert_eq!(tally.counted(Count::Unwritten).0, textures.len() as u64);
        line("watched", elapsed);
    }
}

/// The cost of refreshing unchanged textures, digested in place and the old
/// way (an XMem call and a copy per mip), with a fake XMem. Run with
/// `--ignored --nocapture` on a GPU.
#[test]
#[ignore]
fn unchanged_refresh_cost() {
    for (name, desc, count) in cases() {
        let Some(mut setup) = Setup::new(&desc, count) else { return };
        let acquired = ACQUIRED.load(Ordering::Acquire);
        report(&format!("fake XMem {name}"), &setup.device, &mut setup.transfer, &setup.textures);
        assert!(ACQUIRED.load(Ordering::Acquire) > acquired);
    }
}

/// The same with the real XMem: set `TUXBOX_TEST_XMEM` to a built `xmem.dll`
/// and run this test alone, since the provider looks XMem up once.
#[test]
#[ignore]
fn unchanged_refresh_cost_xmem() {
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{HSTRING, s};
    let Some(path) = std::env::var_os("TUXBOX_TEST_XMEM") else {
        println!("TUXBOX_TEST_XMEM is not set");
        return;
    };
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    type VirtualAllocFn =
        unsafe extern "system" fn(*mut core::ffi::c_void, usize, u32, u64, u32) -> *mut core::ffi::c_void;
    type AllocateFn = unsafe extern "system" fn(u64, *mut usize, *mut u64) -> i32;
    type MapFn = unsafe extern "system" fn(*mut core::ffi::c_void, usize, *const u64) -> *mut core::ffi::c_void;
    type FreeFn = unsafe extern "system" fn(usize, *const u64) -> i32;
    let module = unsafe { LoadLibraryW(&HSTRING::from(path.as_os_str())) }.expect("load xmem.dll");
    let (virtual_alloc, allocate, map, free): (VirtualAllocFn, AllocateFn, MapFn, FreeFn) = unsafe {
        (
            core::mem::transmute::<unsafe extern "system" fn() -> isize, VirtualAllocFn>(
                GetProcAddress(module, s!("XMemVirtualAlloc")).unwrap(),
            ),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, AllocateFn>(
                GetProcAddress(module, s!("XMemAllocatePhysicalPages")).unwrap(),
            ),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, MapFn>(
                GetProcAddress(module, s!("XMemMapPhysicalPages")).unwrap(),
            ),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, FreeFn>(
                GetProcAddress(module, s!("XMemFreePhysicalPages")).unwrap(),
            ),
        )
    };
    let mut transfer = Transfer::new(&device).unwrap();
    for (name, desc, count) in cases() {
        let plane = color_plane(&desc).unwrap();
        let stride = plane.size.next_multiple_of(PAGE.max(plane.alignment));
        let pages = (stride * count / PAGE) as usize;
        // A CPU aperture of XMem physical pages, as titles map them.
        let aperture =
            unsafe { virtual_alloc(core::ptr::null_mut(), pages * PAGE as usize, 0x2040_2000, 0x23, 0x2404) };
        assert!(!aperture.is_null());
        let mut tokens = vec![0u64; pages];
        let mut allocated = pages;
        assert_eq!(unsafe { allocate(0x2040_0000, &mut allocated, tokens.as_mut_ptr()) }, 1);
        assert_eq!(unsafe { map(aperture, pages, tokens.as_ptr()) }, aperture);
        let bytes = unsafe { std::slice::from_raw_parts_mut(aperture.cast::<u8>(), pages * PAGE as usize) };
        bytes.iter_mut().enumerate().for_each(|(i, b)| *b = (i as u8).wrapping_mul(31) ^ (i >> 13) as u8);
        let images = Arc::new(Images::default());
        let textures: Vec<_> = (0..count)
            .map(|i| Texture::new(&device, &images, aperture as u64 + i * stride, &desc, None).unwrap())
            .collect();
        report(&format!("XMem {name}"), &device, &mut transfer, &textures);
        drop(textures);
        assert_eq!(unsafe { map(aperture, pages, core::ptr::null()) }, aperture);
        assert_eq!(unsafe { free(pages, tokens.as_ptr()) }, 1);
        unsafe { VirtualFree(aperture, 0, MEM_RELEASE).unwrap() };
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn section_watched_texture_caches_runs_and_invalidates_on_watch_or_mapping_change() {
    use super::super::tracking as d3d_tracking;
    static TEST_STATE: AtomicU64 = AtomicU64::new(0);
    static WATCH_CELL: AtomicU32 = AtomicU32::new(3);
    unsafe extern "system" fn fake_mapping_state() -> *const AtomicU64 {
        &TEST_STATE
    }
    unsafe extern "system" fn sec_watch(_addr: u64, _bytes: u64, cell: *mut *const AtomicU32) -> u64 {
        WATCH_CELL.store(3, Ordering::Release);
        unsafe { cell.write(&WATCH_CELL) };
        1
    }
    unsafe extern "system" fn sec_rearm(_id: u64) -> u32 {
        WATCH_CELL.store(2, Ordering::Release);
        d3d_tracking::SECTION
    }
    unsafe extern "system" fn sec_scan() -> u32 {
        1
    }
    unsafe extern "system" fn sec_note(_addr: u64, _bytes: u64) {}
    unsafe extern "system" fn sec_unwatch(_id: u64) {}
    struct TrackingGuard;
    impl Drop for TrackingGuard {
        fn drop(&mut self) {
            d3d_tracking::TEST_EXPORTS.set(None);
            TEST_STATE.store(0, Ordering::Release);
        }
    }

    let Some(mut setup) = Setup::new(&chain(), 1) else { return };
    TEST_STATE.store(0, Ordering::Release);
    TEST_EXPORTS.set(Some(Exports::with_access_and_state(
        fake_acquire,
        fake_acquire_runs,
        fake_access,
        fake_release,
        fake_mapping_state,
    )));
    d3d_tracking::TEST_EXPORTS.set(Some(d3d_tracking::Exports {
        watch: sec_watch,
        rearm: sec_rearm,
        scan: sec_scan,
        note: sec_note,
        unwatch: sec_unwatch,
        watch_held: None,
    }));
    let _tracking_guard = TrackingGuard;

    let mips = setup.textures[0].mips.len() as u64;
    let acq0 = ACQUIRED.load(Ordering::Acquire);
    let rel0 = RELEASED.load(Ordering::Acquire);
    let first = setup.refresh();
    assert_eq!(first.units(Step::Upload).0, mips);
    assert_eq!(ACQUIRED.load(Ordering::Acquire) - acq0, 1);
    assert_eq!(RELEASED.load(Ordering::Acquire) - rel0, 1);

    let acq1 = ACQUIRED.load(Ordering::Acquire);
    let rel1 = RELEASED.load(Ordering::Acquire);
    let second = setup.refresh();
    assert_eq!(second.units(Step::Upload).0, 0);
    assert_eq!(second.units(Step::Read), (0, 0));
    assert_eq!(ACQUIRED.load(Ordering::Acquire), acq1, "cached section runs skip XMem acquire");
    assert_eq!(RELEASED.load(Ordering::Acquire), rel1, "cached section runs skip XMem release");

    let addr = setup.textures[0].address + setup.textures[0].mips[0].source.start;
    unsafe { *setup.host_byte(addr) ^= 0x42 };
    let mutated = setup.refresh();
    assert_eq!(mutated.units(Step::Upload).0, 1);
    assert_eq!(ACQUIRED.load(Ordering::Acquire), acq1, "mutation detected through cached runs without acquire");

    WATCH_CELL.fetch_or(1, Ordering::AcqRel);
    let after_written = setup.refresh();
    assert_eq!(after_written.units(Step::Upload).0, 0);
    assert_eq!(ACQUIRED.load(Ordering::Acquire) - acq1, 1, "WRITTEN bit invalidates cache and reacquires");

    assert_eq!(setup.refresh().units(Step::Upload).0, 0);
    let acq_bumped = ACQUIRED.load(Ordering::Acquire);
    TEST_STATE.fetch_add(2 << 16, Ordering::Release);
    let after_unrelated_bump = setup.refresh();
    assert_eq!(after_unrelated_bump.units(Step::Upload).0, 0);
    assert_eq!(
        ACQUIRED.load(Ordering::Acquire),
        acq_bumped,
        "completed unrelated mapping-state bump preserves intact XMem watch cache"
    );
    assert!(setup.textures[0].cached_xmem.load(Ordering::Acquire));

    let acq2 = ACQUIRED.load(Ordering::Acquire);
    TEST_STATE.store(1, Ordering::Release);
    let during_active = setup.refresh();
    assert_eq!(during_active.units(Step::Upload).0, 0);
    assert_eq!(ACQUIRED.load(Ordering::Acquire) - acq2, 1, "active mapping state retries uncached");
    assert!(!super::lock(&setup.textures[0].contents).faulted, "mapping contention must not mark texture faulted");
}

#[path = "readers.rs"]
mod readers;

#[path = "tracking.rs"]
mod watched;
