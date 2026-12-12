//! Keep placed textures from filling the card, and log where the memory goes.
//!
//! A console title has one pool of memory that it sizes itself against. The
//! card here holds what the title put there and everything the host adds, and
//! when it is full the driver faults. A sampled image first used when the card
//! is nearly full gets system memory instead: slower to sample, but the
//! adapter keeps room for the images the GPU writes and for the driver.
use super::{Images, Texture, lock, overlap, residency::Place, upload};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::Interface;
use windows::core::{s, w};

/// Card memory left free for everything that is not a sampled placed image.
const RESERVE: u64 = 1536 << 20;
const LEDGER_INTERVAL: Duration = Duration::from_secs(5);

/// `TUXBOX_VRAM_RESERVE_MIB`: how much of the card's budget sampled images
/// leave free. `off` keeps every image on the card.
pub(super) fn parse_reserve(value: Option<&str>) -> Option<u64> {
    match value.map(str::trim) {
        Some("off") => None,
        value => Some(
            value.and_then(|text| text.parse::<u64>().ok()).and_then(|mib| mib.checked_mul(1 << 20)).unwrap_or(RESERVE),
        ),
    }
}

fn reserve() -> Option<u64> {
    static LIMIT: OnceLock<Option<u64>> = OnceLock::new();
    *LIMIT.get_or_init(|| parse_reserve(std::env::var("TUXBOX_VRAM_RESERVE_MIB").ok().as_deref()))
}

/// The card memory still open to sampled images. `None` where it isn't limited
/// or the adapter can't say.
pub(super) struct Room(pub(super) Option<u64>);

impl Room {
    /// Count an image of `bytes` against the room and say whether it has to go
    /// to system memory. Images the GPU writes stay on the card.
    pub(super) fn spill(&mut self, bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> bool {
        let Some(free) = self.0.as_mut() else {
            return false;
        };
        let written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if bytes > *free && (flags & written).0 == 0 {
            return true;
        }
        *free = free.saturating_sub(bytes);
        false
    }
}

/// One device's view of its adapter's memory.
pub(super) struct Meter(Option<IDXGIAdapter3>);

impl Meter {
    pub(super) fn new(device: &ID3D12Device) -> Self {
        // SAFETY: the LUID names the adapter behind this live device.
        let adapter = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>().and_then(|factory| factory.EnumAdapterByLuid(device.GetAdapterLuid()))
        };
        Self(adapter.ok())
    }

    pub(super) fn segment(&self, group: DXGI_MEMORY_SEGMENT_GROUP) -> Option<DXGI_QUERY_VIDEO_MEMORY_INFO> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: the output is a live local.
        unsafe { self.0.as_ref()?.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
        (info.Budget != 0).then_some(info)
    }

    /// How far the card is from leaving the images' reserve free: zero when
    /// it does, `None` when images are not limited or the adapter can't say.
    pub(super) fn shortfall(&self) -> Option<u64> {
        let reserve = reserve()?;
        let card = self.segment(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?;
        Some(card.CurrentUsage.saturating_add(reserve).saturating_sub(card.Budget))
    }

    pub(super) fn room(&self) -> Room {
        let free = reserve().and_then(|reserve| {
            let card = self.segment(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?;
            Some(card.Budget.saturating_sub(card.CurrentUsage).saturating_sub(reserve))
        });
        Room(free)
    }
}

/// Count images sent to system memory, and say so now and then.
pub(super) fn spilled(bytes: u64) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    let total = BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
    let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 4 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "video memory is nearly full: placed texture #{count} put in system memory ({} MiB so far)",
            total >> 20
        ));
    }
}

/// The bytes covered by any of `ranges`.
pub(super) fn covered(ranges: &mut [Range<u64>]) -> u64 {
    ranges.sort_unstable_by_key(|range| range.start);
    let (mut total, mut end) = (0, 0);
    for range in ranges.iter() {
        total += range.end.saturating_sub(range.start.max(end));
        end = end.max(range.end);
    }
    total
}

#[derive(Default)]
struct Tally {
    count: u64,
    bytes: u64,
}

impl Tally {
    fn add(&mut self, bytes: u64) {
        self.count += 1;
        self.bytes += bytes;
    }

    fn text(&self) -> String {
        format!("{} ({} MiB)", self.count, self.bytes >> 20)
    }
}

fn image(texture: &Texture, bytes: u64) -> overlap::Image {
    let desc = &texture.desc;
    overlap::Image {
        address: texture.address,
        size: texture.size,
        bytes,
        format: desc.Format.0,
        shape: (desc.Dimension.0, desc.Width, desc.Height, desc.DepthOrArraySize),
        mips: texture.mips.iter().map(|mip| (mip.slice, mip.level, mip.source.start, mip.source.end)).collect(),
        missing_mips: texture.residency.left_out(),
    }
}

/// Frames since a batch last used a texture, as `use_ages` buckets them.
pub(super) const USE_AGES: [u64; 2] = [20, 120];

/// Which bucket a texture last used at `used` (a frame plus one, zero for
/// never) falls in at `frame`: within each of `USE_AGES`, older, never.
pub(super) fn use_age(used: u64, frame: u64) -> usize {
    if used == 0 {
        return USE_AGES.len() + 1;
    }
    let age = (frame + 1).saturating_sub(used);
    USE_AGES.iter().position(|&limit| age <= limit).unwrap_or(USE_AGES.len())
}

/// Image bytes on the card and in system memory by how long ago a batch used
/// them: what an eviction of idle images could give back.
fn use_text(ages: &[[Tally; USE_AGES.len() + 2]; 2]) -> String {
    let side = |tallies: &[Tally; USE_AGES.len() + 2]| {
        format!(
            "within {} frames {}, {} {}, older {}, never {}",
            USE_AGES[0],
            tallies[0].text(),
            USE_AGES[1],
            tallies[1].text(),
            tallies[2].text(),
            tallies[3].text()
        )
    };
    format!("card {}; system {}", side(&ages[0]), side(&ages[1]))
}

/// The texture line, and what the images with adapter memory repeat.
fn textures(live: &[Arc<Texture>]) -> (String, overlap::Report, String) {
    let [mut unbacked, mut card, mut system, mut committed]: [Tally; 4] = Default::default();
    let mut ages: [[Tally; USE_AGES.len() + 2]; 2] = Default::default();
    let frame = super::FRAME.load(std::sync::atomic::Ordering::Relaxed);
    let mut guest = Vec::new();
    let mut held = Vec::new();
    let mut backed = Vec::new();
    let mut partial = Tally::default();
    // Two views of one native image count once: its memory is shared.
    let mut seen = std::collections::HashSet::new();
    for texture in live {
        if !seen.insert(texture.native.as_raw().addr()) {
            continue;
        }
        let left_out = texture.residency.left_out();
        if left_out != 0 {
            partial.add(left_out);
        }
        match texture.residency.place() {
            Place::Unbacked(bytes) => unbacked.add(bytes),
            Place::Card(bytes) => {
                ages[0][use_age(lock(&texture.order).used, frame)].add(bytes);
                card.add(bytes);
                guest.push(texture.range());
                held.push(texture.range());
                backed.push(image(texture, bytes));
            }
            Place::System(bytes) => {
                ages[1][use_age(lock(&texture.order).used, frame)].add(bytes);
                system.add(bytes);
                held.push(texture.range());
                backed.push(image(texture, bytes));
            }
            Place::Committed => committed.add(texture.size),
        }
    }
    let spans: u64 = guest.iter().map(|range| range.end - range.start).sum();
    let distinct = covered(&mut guest);
    // Aliases each hold an image: what card and system hold beyond this is
    // title memory held more than once.
    let held = covered(&mut held);
    let line = format!(
        "unbacked {}, card {} (title ranges {} MiB, {} MiB distinct), system {}, committed {}, {} MiB distinct in all",
        unbacked.text(),
        card.text(),
        spans >> 20,
        distinct >> 20,
        system.text(),
        committed.text(),
        held >> 20
    );
    crate::diagnostics::log(&format!("texture use ledger: {}", use_text(&ages)));
    (line, overlap::classify(&mut backed), partial.text())
}

/// XMem's count of the physical pages the title holds.
fn title_pages() -> Option<u64> {
    // SAFETY: the name and signature match XMem's export.
    unsafe {
        let module = GetModuleHandleW(w!("xmem.dll")).ok()?;
        let symbol = GetProcAddress(module, s!("TuxBoxPhysicalPageBytes"))?;
        let bytes: unsafe extern "system" fn() -> u64 = core::mem::transmute(symbol);
        Some(bytes())
    }
}

/// All memory the title holds through XMem, and its committed virtual share.
fn title_memory() -> Option<[u64; 2]> {
    // SAFETY: the name and signature match XMem's export, which writes two u64s.
    unsafe {
        let module = GetModuleHandleW(w!("xmem.dll")).ok()?;
        let symbol = GetProcAddress(module, s!("TuxBoxTitleMemoryBytes"))?;
        let bytes: unsafe extern "system" fn(*mut [u64; 2]) = core::mem::transmute(symbol);
        let mut words = [0u64; 2];
        bytes(&mut words);
        Some(words)
    }
}

/// XMem's page census (step 3e): each bandwidth class's pages, those the CPU
/// sees, sees at two addresses, that a GPU-only address shows, and that GPU
/// tiles read, in MiB.
fn page_census() -> String {
    // SAFETY: the name and signature match XMem's export, which writes ten u64s.
    let words = unsafe {
        let Some(symbol) =
            GetModuleHandleW(w!("xmem.dll")).ok().and_then(|module| GetProcAddress(module, s!("TuxBoxPageCensus")))
        else {
            return "unavailable".into();
        };
        let census: unsafe extern "system" fn(*mut [u64; 10]) = core::mem::transmute(symbol);
        let mut words = [0u64; 10];
        census(&mut words);
        words
    };
    let side = |w: &[u64]| {
        let mib = |pages: u64| pages * 64 / 1024;
        format!(
            "{} MiB, CPU-mapped {}, CPU-aliased {}, GPU-aliased {}, tiled {}",
            mib(w[0]),
            mib(w[1]),
            mib(w[2]),
            mib(w[3]),
            mib(w[4])
        )
    };
    format!("optimal {}; standard {}", side(&words[..5]), side(&words[5..]))
}

fn committed_bytes() -> Option<u64> {
    let mut counters = PROCESS_MEMORY_COUNTERS_EX::default();
    let size = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS_EX>()).expect("a small record");
    // SAFETY: the extended record starts with the base record and `size` selects it.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut counters).cast(), size) }
        .as_bool()
        .then(|| counters.PrivateUsage.max(counters.PagefileUsage) as u64)
}

/// The host pages under textures gathered through their pages, and how many
/// of those also have a video-memory copy (`vram_tiles`): such a page is on
/// the card twice, tiled in the copy and detiled in the texture's image.
fn texture_pages(live: &[Arc<Texture>]) -> String {
    let pages: std::collections::HashSet<u64> =
        live.iter().flat_map(|texture| super::queue_copies::gathered_pages(texture)).collect();
    let copied = crate::device::vram_tiles::copied_among(&pages);
    let mib = |pages: usize| (pages as u64 * 65536) >> 20;
    format!("{} MiB under gathered textures, {} MiB of them copied to video memory", mib(pages.len()), mib(copied))
}

/// The periodic memory lines, written only when the provider logs. Wine cuts
/// a debug line near 300 characters, so each stays short.
#[derive(Default)]
pub(super) struct Ledger(Mutex<Option<(Instant, Arc<Meter>)>>);

impl Ledger {
    pub(super) fn report(&self, device: &ID3D12Device, images: &Images, render: &crate::device::heap::RenderHeaps) {
        static LOGGING: OnceLock<bool> = OnceLock::new();
        if !*LOGGING.get_or_init(|| std::env::var_os("TUXBOX_LOG").is_some()) {
            return;
        }
        let meter = {
            // Another submission holding this is already reporting.
            let Ok(mut last) = self.0.try_lock() else { return };
            match last.as_mut() {
                Some((at, _)) if at.elapsed() < LEDGER_INTERVAL => return,
                Some((at, meter)) => {
                    *at = Instant::now();
                    meter.clone()
                }
                None => last.insert((Instant::now(), Arc::new(Meter::new(device)))).1.clone(),
            }
        };
        let segment = |group| {
            meter.segment(group).map_or_else(
                || "unknown".into(),
                |info| format!("{}/{} MiB", info.CurrentUsage >> 20, info.Budget >> 20),
            )
        };
        let mib = |bytes: Option<u64>| bytes.map_or_else(|| "unknown".into(), |b| format!("{} MiB", b >> 20));
        // Releasing an image takes this lock, so none may be dropped under it.
        let live: Vec<_> = lock(&images.map).values().flatten().filter_map(|alias| alias.texture.upgrade()).collect();
        let (textures, repeats, partial) = textures(&live);
        crate::diagnostics::log(&format!(
            "memory ledger: card {}, adapter system memory {}, upload staging {} MiB, title pages {}, process commit {}, \
             title through XMem {}",
            segment(DXGI_MEMORY_SEGMENT_GROUP_LOCAL),
            segment(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL),
            upload::staging_in_flight() >> 20,
            mib(title_pages()),
            mib(committed_bytes()),
            title_memory().map_or_else(
                || "unknown".into(),
                |[all, virtual_bytes]| format!("{} MiB (virtual {} MiB)", all >> 20, virtual_bytes >> 20)
            ),
        ));
        // What the provider holds, by category, as video/system MiB (objects).
        let [video, system] = crate::device::charges::totals();
        let mut line = format!(
            "allocation ledger: provider heap {} MiB, driver video {} MiB, system {} MiB:",
            crate::heap_meter::held() >> 20,
            video >> 20,
            system >> 20
        );
        for part in crate::device::charges::text().split(", ") {
            if line.len() + part.len() > 240 {
                crate::diagnostics::log(&line);
                line = "allocation ledger (cont.):".into();
            }
            line.push(' ');
            line.push_str(part);
        }
        crate::diagnostics::log(&line);
        crate::diagnostics::log(&format!("copy scratch: {}", super::queue_copies::scratch_text()));
        crate::diagnostics::log(&format!("idle placed images: {}", super::read_residency::idle::text()));
        crate::diagnostics::log(&format!("page census: {}", page_census()));
        for line in super::regions::text().lines() {
            crate::diagnostics::log(line);
        }
        crate::diagnostics::log(&format!("texture ledger: {textures}"));
        crate::diagnostics::log(&format!("texture page ledger: {}", texture_pages(&live)));
        crate::diagnostics::log(&super::tile_pool::text());
        crate::diagnostics::log(&render.text());
        crate::diagnostics::log(&format!("overlap ledger: {}", repeats.text()));
        crate::diagnostics::log(&format!("overlap formats: {}", repeats.top_pairs(8)));
        crate::diagnostics::log(&format!("mip ledger: images missing large mips {partial}"));
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/budget.rs"]
mod tests;
