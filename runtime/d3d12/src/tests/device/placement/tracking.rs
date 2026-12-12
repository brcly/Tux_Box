//! Refreshes with a write watch: a fake XMem whose scan reports the writes a
//! test says the OS saw, and the real one where `TUXBOX_TEST_XMEM` names it.
use super::super::super::gpu_writes;
use super::super::super::tracking::{self, Exports};
use super::{ACQUIRED, PAGE, Setup, chain, color_plane, desc, hardware_device};
use crate::device::heap::backing::TEST_SERIAL;
use crate::device::placement::Images;
use crate::device::placement::upload::Transfer;
use crate::device::placement::{Texture, lock};
use crate::submit_profile::{Count, Step, Tally};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const WRITTEN: u32 = 1;
const UNTRACKED: u32 = 2;
const HELD: u32 = 4;

struct Range {
    id: u64,
    start: u64,
    end: u64,
    cell: Arc<AtomicU32>,
    /// What a rearm answers: zero for tracked.
    reason: u32,
}

static RANGES: Mutex<Vec<Range>> = Mutex::new(Vec::new());
static NEXT: AtomicU64 = AtomicU64::new(0);
static SCANS: AtomicU64 = AtomicU64::new(0);
static REARMS: AtomicU64 = AtomicU64::new(0);
/// Guest addresses the OS saw written since the last scan.
static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Runs inside the next rearm, after the mark is cleared.
static IN_REARM: Mutex<Option<Box<dyn FnOnce() + Send>>> = Mutex::new(None);

fn mark(start: u64, end: u64) {
    for range in RANGES.lock().unwrap().iter().filter(|range| range.start < end && start < range.end) {
        range.cell.fetch_or(WRITTEN, Ordering::AcqRel);
    }
}

unsafe extern "system" fn fake_watch(address: u64, bytes: u64, cell: *mut *const AtomicU32) -> u64 {
    let id = NEXT.fetch_add(1, Ordering::AcqRel) + 1;
    let range = Range {
        id,
        start: address & !(PAGE - 1),
        end: (address + bytes).next_multiple_of(PAGE),
        cell: Arc::new(AtomicU32::new(WRITTEN | UNTRACKED)),
        reason: 0,
    };
    unsafe { cell.write(Arc::as_ptr(&range.cell)) };
    RANGES.lock().unwrap().push(range);
    id
}

unsafe extern "system" fn fake_rearm(id: u64) -> u32 {
    REARMS.fetch_add(1, Ordering::AcqRel);
    let reason = {
        let ranges = RANGES.lock().unwrap();
        let range = ranges.iter().find(|range| range.id == id).expect("a live watch");
        range.cell.store(
            match range.reason {
                0 => 0,
                tracking::HELD_WATCHED => HELD,
                _ => UNTRACKED,
            },
            Ordering::Release,
        );
        range.reason
    };
    if let Some(during) = IN_REARM.lock().unwrap().take() {
        during();
    }
    reason
}

unsafe extern "system" fn fake_scan() -> u32 {
    SCANS.fetch_add(1, Ordering::AcqRel);
    for address in SEEN.lock().unwrap().drain(..) {
        mark(address, address + 1);
    }
    1
}

unsafe extern "system" fn fake_note(address: u64, bytes: u64) {
    mark(address, address + bytes);
}

unsafe extern "system" fn fake_unwatch(id: u64) {
    RANGES.lock().unwrap().retain(|range| range.id != id);
}

/// A `Setup` whose textures XMem watches.
struct Watched(Setup);

impl Watched {
    fn new(desc: &D3D12_RESOURCE_DESC, count: u64) -> Option<Self> {
        let setup = Setup::new(desc, count)?;
        RANGES.lock().unwrap().clear();
        SEEN.lock().unwrap().clear();
        tracking::TEST_EXPORTS.set(Some(Exports {
            watch: fake_watch,
            rearm: fake_rearm,
            scan: fake_scan,
            note: fake_note,
            unwatch: fake_unwatch,
            watch_held: None,
        }));
        super::super::super::gpu_writes::reset();
        Some(Self(setup))
    }

    /// A store by the title, which the OS reports at the next scan.
    fn title_writes(&self, address: u64) {
        unsafe { *self.0.host_byte(address) ^= 0x20 };
        SEEN.lock().unwrap().push(address);
    }

    fn untracked(&self, texture: &Texture, reason: u32) {
        let mut ranges = RANGES.lock().unwrap();
        let range =
            ranges.iter_mut().find(|range| range.start <= texture.address && texture.address < range.end).unwrap();
        range.reason = reason;
        range.cell.fetch_or(WRITTEN, Ordering::AcqRel);
    }

    /// Two refreshes: the first uploads everything, the second finds it all
    /// as uploaded, after which the watches speak for the textures.
    fn settle(&mut self) {
        let mips: u64 = self.0.textures.iter().map(|texture| texture.mips.len() as u64).sum();
        assert_eq!(self.0.refresh().units(Step::Upload).0, mips);
        let second = self.0.refresh();
        assert_eq!(second.units(Step::Upload).0, 0);
        assert_eq!(second.units(Step::Digest).0, mips, "an uploaded texture is checked once more");
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        self.0.textures.clear();
        tracking::TEST_EXPORTS.set(None);
        *IN_REARM.lock().unwrap() = None;
    }
}

#[test]
fn queue_gather_rearms_only_after_a_watch_change() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    tracking::TEST_EXPORTS.set(Some(Exports {
        watch: fake_watch,
        rearm: fake_rearm,
        scan: fake_scan,
        note: fake_note,
        unwatch: fake_unwatch,
        watch_held: None,
    }));
    let address = PAGE;
    let watch = tracking::Watch::new(address, PAGE).unwrap();
    tracking::TEST_EXPORTS.set(None);
    let before = REARMS.load(Ordering::Acquire);
    for (i, reason) in [0, tracking::HELD_WATCHED, 0].into_iter().enumerate() {
        RANGES.lock().unwrap().iter_mut().find(|r| r.start == address).unwrap().reason = reason;
        mark(address, address + PAGE);
        watch.arm_for_gather();
        watch.arm_for_gather();
        assert_eq!(REARMS.load(Ordering::Acquire) - before, i as u64 + 1);
        let expected = if reason == 0 { tracking::State::Clean } else { tracking::State::Held };
        assert_eq!(watch.state(), expected);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn unwritten_watched_textures_are_not_digested() {
    let Some(mut watched) = Watched::new(&chain(), 6) else { return };
    watched.settle();
    let count = watched.0.textures.len() as u64;
    let bytes: u64 = watched.0.textures.iter().map(|texture| texture.mip_bytes()).sum();
    for _ in 0..5 {
        let acquired = ACQUIRED.load(Ordering::Acquire);
        let (scans, rearms) = (SCANS.load(Ordering::Acquire), REARMS.load(Ordering::Acquire));
        let tally = watched.0.refresh();
        assert_eq!(tally.units(Step::Digest), (0, 0), "nothing is digested");
        assert_eq!(tally.units(Step::Read), (0, 0));
        assert_eq!(tally.units(Step::Resolve), (0, 0));
        assert_eq!(tally.units(Step::Upload), (0, 0));
        assert_eq!(tally.counted(Count::Unwritten), (count, bytes));
        assert_eq!(ACQUIRED.load(Ordering::Acquire), acquired, "no XMem lookup");
        assert_eq!(SCANS.load(Ordering::Acquire) - scans, 1, "one scan per refresh");
        assert_eq!(REARMS.load(Ordering::Acquire), rearms);
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_title_write_to_any_mip_is_uploaded_at_the_next_refresh() {
    let Some(mut watched) = Watched::new(&chain(), 3) else { return };
    watched.settle();
    let texture = watched.0.textures[1].clone();
    let mips = texture.mips.len() as u64;
    for (level, mip) in texture.mips.iter().enumerate() {
        let start = texture.address + mip.source.start;
        let end = texture.address + mip.source.end;
        let near_page = (start + 1).next_multiple_of(PAGE).min(end) - 1;
        for at in [start, end - 1, near_page] {
            watched.title_writes(at);
            let tally = watched.0.refresh();
            assert_eq!(tally.units(Step::Upload).0, 1, "mip {level} byte {:#x}", at - texture.address);
            assert_eq!(tally.counted(Count::Written).0, 1, "only the written texture is checked");
            assert_eq!(tally.counted(Count::Unwritten).0, 2);
            // The upload is checked once more, then the texture rests.
            let again = watched.0.refresh();
            assert_eq!(again.units(Step::Upload).0, 0);
            assert_eq!(again.units(Step::Digest).0, mips);
            assert_eq!(again.counted(Count::Noted).0, 1);
            assert_eq!(watched.0.refresh().units(Step::Digest).0, 0);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn the_watch_is_rearmed_before_the_texture_is_read() {
    let Some(mut watched) = Watched::new(&chain(), 1) else { return };
    watched.settle();
    let texture = watched.0.textures[0].clone();
    let first = texture.address + texture.mips[0].source.start;
    // The OS saw a write. While the refresh rearms, the title writes again:
    // XMem marks the range once more, and since the bytes are read after the
    // rearm, this refresh already uploads the second write.
    watched.title_writes(first);
    let late = watched.0.host_byte(first + 64) as usize;
    *IN_REARM.lock().unwrap() = Some(Box::new(move || {
        unsafe { *(late as *mut u8) ^= 0x40 };
        mark(first, first + 1);
    }));
    let before = unsafe { *(late as *const u8) };
    let tally = watched.0.refresh();
    assert_ne!(unsafe { *(late as *const u8) }, before, "the write landed during the refresh");
    assert_eq!(tally.units(Step::Upload).0, 1);
    let uploaded = lock(&texture.contents).previous[0];
    // The mark it left makes the next refresh look again, and nothing differs.
    let again = watched.0.refresh();
    assert_eq!(again.counted(Count::Unwritten).0, 0);
    assert_eq!(again.units(Step::Upload).0, 0);
    assert_eq!(lock(&texture.contents).previous[0], uploaded, "the late write was in the upload");
    assert_eq!(watched.0.refresh().counted(Count::Unwritten).0, 1);

    // The same for a note by the provider itself. The OS reports a write that
    // changed nothing, so this check settles; the note that lands after the
    // check began must still be there for the next refresh.
    let noted = Arc::downgrade(&texture);
    SEEN.lock().unwrap().push(first);
    *IN_REARM.lock().unwrap() = Some(Box::new(move || noted.upgrade().unwrap().noted.store(true, Ordering::Release)));
    let settled = watched.0.refresh();
    assert_eq!((settled.counted(Count::Written).0, settled.units(Step::Upload).0), (1, 0));
    assert_eq!(watched.0.refresh().counted(Count::Noted).0, 1, "the note was kept");
    assert_eq!(watched.0.refresh().counted(Count::Unwritten).0, 1);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn textures_xmem_cannot_track_are_checked_every_time() {
    let Some(mut watched) = Watched::new(&chain(), 4) else { return };
    watched.settle();
    let mips = watched.0.textures[0].mips.len() as u64;
    let (held, section) = (watched.0.textures[0].clone(), watched.0.textures[2].clone());
    watched.untracked(&held, tracking::HELD);
    watched.untracked(&section, tracking::SECTION);
    for _ in 0..3 {
        let tally = watched.0.refresh();
        assert_eq!(tally.counted(Count::WatchHeld).0, 1);
        assert_eq!(tally.counted(Count::WatchSection).0, 1);
        assert_eq!(tally.counted(Count::Unwritten).0, 2);
        assert_eq!(tally.units(Step::Digest).0, 2 * mips);
        assert_eq!(tally.units(Step::Upload).0, 0);
    }
    // A GPU write through an import leaves no CPU store for the OS to report.
    let at = held.address + held.mips[0].source.start + 5;
    unsafe { *watched.0.host_byte(at) ^= 1 };
    assert_eq!(watched.0.refresh().units(Step::Upload).0, 1);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn unchanged_untracked_textures_skip_redundant_rearms() {
    let Some(mut watched) = Watched::new(&chain(), 3) else { return };
    watched.settle();
    let mips = watched.0.textures[0].mips.len() as u64;
    let (held, section) = (watched.0.textures[0].clone(), watched.0.textures[2].clone());
    watched.untracked(&held, tracking::HELD);
    watched.untracked(&section, tracking::SECTION);
    let initial = REARMS.load(Ordering::Acquire);
    let first = watched.0.refresh();
    assert_eq!(REARMS.load(Ordering::Acquire) - initial, 2, "initial rearm classifies both untracked");
    assert_eq!(first.counted(Count::WatchHeld).0, 1);
    assert_eq!(first.counted(Count::WatchSection).0, 1);
    let settled = REARMS.load(Ordering::Acquire);
    for _ in 0..3 {
        let tally = watched.0.refresh();
        assert_eq!(REARMS.load(Ordering::Acquire), settled, "unchanged untracked watches skip rearm");
        assert_eq!(tally.counted(Count::WatchHeld).0, 1);
        assert_eq!(tally.counted(Count::WatchSection).0, 1);
        assert_eq!(tally.units(Step::Digest).0, 2 * mips);
    }
    watched.untracked(&held, 0);
    let after_release = watched.0.refresh();
    assert_eq!(REARMS.load(Ordering::Acquire) - settled, 1, "hold release wakes held watch to rearm");
    assert_eq!(after_release.counted(Count::Written).0, 1);
    assert_eq!(watched.0.refresh().counted(Count::Unwritten).0, 2);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_texture_that_could_not_be_read_is_checked_until_it_can_be() {
    let Some(mut watched) = Watched::new(&chain(), 2) else { return };
    watched.settle();
    let texture = watched.0.textures[1].clone();
    let mips = texture.mips.len() as u64;
    // XMem refuses the range once, as when the title has unmapped a page.
    SEEN.lock().unwrap().push(texture.address + texture.mips[0].source.start);
    super::FAIL_WITH.store(windows::Win32::Foundation::ERROR_INVALID_ADDRESS.0, Ordering::Release);
    let unread = watched.0.refresh();
    assert_eq!(unread.counted(Count::UnreadUnmapped).0, mips);
    assert_eq!(unread.counted(Count::Unwritten).0, 1);
    super::FAIL_WITH.store(0, Ordering::Release);
    // No write is reported now, yet the texture is read again and uploaded.
    let tally = watched.0.refresh();
    assert_eq!(tally.counted(Count::Noted).0, 1);
    assert_eq!(tally.units(Step::Upload).0, mips);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_texture_with_an_unmapped_mip_rests_until_its_pages_arrive() {
    let Some(mut watched) = Watched::new(&chain(), 2) else { return };
    let texture = watched.0.textures[0].clone();
    let largest = (0..texture.mips.len())
        .max_by_key(|&level| texture.mips[level].source.end - texture.mips[level].source.start)
        .unwrap();
    watched.0.unmap_mip(&texture, largest);
    assert_ne!(watched.0.refresh().units(Step::Upload).0, 0);
    let second = watched.0.refresh();
    assert_ne!(second.counted(Count::UnreadUnmapped).0, 0);
    assert_eq!(second.units(Step::Upload).0, 0);
    // XMem tracks the mapped pages and waits on the others, so nothing is
    // digested while the mip stays away.
    for _ in 0..3 {
        let tally = watched.0.refresh();
        assert_eq!(tally.counted(Count::Unwritten).0, 2);
        assert_eq!(tally.units(Step::Digest), (0, 0));
    }
    // XMem marks the watch when a mapping arrives.
    let arrived = super::HOLE.load(Ordering::Acquire);
    super::HOLE_END.store(arrived, Ordering::Release);
    mark(arrived, arrived + 1);
    let tally = watched.0.refresh();
    assert_eq!(tally.counted(Count::Written).0, 1);
    assert_ne!(tally.units(Step::Upload).0, 0, "the mip uploads");
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_held_texture_rests_until_the_cpu_or_the_gpu_writes_it() {
    let Some(mut watched) = Watched::new(&chain(), 4) else { return };
    watched.settle();
    let mips = watched.0.textures[0].mips.len() as u64;
    let (first, second) = (watched.0.textures[0].clone(), watched.0.textures[1].clone());
    // Two textures over pages under a host import whose CPU side XMem watches.
    watched.untracked(&first, tracking::HELD_WATCHED);
    watched.untracked(&second, tracking::HELD_WATCHED);
    assert_eq!(watched.0.refresh().units(Step::Digest).0, 2 * mips, "the hold marks them once");
    for _ in 0..3 {
        let tally = watched.0.refresh();
        assert_eq!(tally.counted(Count::HeldUnwritten).0, 2);
        assert_eq!(tally.counted(Count::Unwritten).0, 2);
        assert_eq!(tally.units(Step::Digest), (0, 0), "nothing wrote them");
    }
    // The title writes one.
    watched.title_writes(first.address + first.mips[0].source.start);
    let tally = watched.0.refresh();
    assert_eq!((tally.counted(Count::Written).0, tally.units(Step::Upload).0), (1, 1));
    watched.0.refresh();
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2);
    // A batch copies into a buffer over the second texture's first mip. Until
    // its fence completes the texture is checked on every refresh.
    let at = second.address + second.mips[0].source.start;
    gpu_writes::submitted_for_test(&[at + 16..at + 32], false);
    for _ in 0..2 {
        let tally = watched.0.refresh();
        assert_eq!(tally.counted(Count::GpuWritten).0, 1, "in flight");
        assert_eq!(tally.counted(Count::HeldUnwritten).0, 1, "the other held texture rests");
        assert_eq!(tally.units(Step::Upload).0, 0);
    }
    // The GPU gets to it after those checks. The refresh that sees the batch
    // done checks once more, and uploads.
    unsafe { *watched.0.host_byte(at + 20) ^= 0x08 };
    gpu_writes::finish();
    let tally = watched.0.refresh();
    assert_eq!((tally.counted(Count::GpuWritten).0, tally.units(Step::Upload).0), (1, 1));
    watched.0.refresh();
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2, "then it rests");
    // A write beside the texture, on the same 64 KiB page, is not its own.
    let end = second.address + second.mips.iter().map(|mip| mip.source.end).max().unwrap();
    gpu_writes::submitted_for_test(
        &[
            end..end + 4096,
            second.address.saturating_sub(64)
                ..second.address + second.mips.iter().map(|mip| mip.source.start).min().unwrap(),
        ],
        false,
    );
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2);
    gpu_writes::finish();
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2);
    // Imported buffers lie over both textures. One allows unordered access
    // and names its range in copies: only a batch with a draw or a dispatch
    // can write it unseen. The other is one whose copies name no guest range:
    // any batch with a write record can.
    let start = |texture: &Texture| texture.address + texture.mips.iter().map(|mip| mip.source.start).min().unwrap();
    gpu_writes::writable_for_test(start(&first)..start(&first) + 256, gpu_writes::Reach::Unordered);
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2, "no batch has written yet");
    gpu_writes::submitted_for_test(&[1..2], false);
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2, "a copy elsewhere reaches neither");
    gpu_writes::finish();
    gpu_writes::submitted_for_test(&[], true);
    let tally = watched.0.refresh();
    assert_eq!((tally.counted(Count::GpuWritten).0, tally.counted(Count::HeldUnwritten).0), (1, 1), "a draw");
    gpu_writes::finish();
    assert_eq!(watched.0.refresh().counted(Count::GpuWritten).0, 1);
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2);
    gpu_writes::writable_for_test(start(&second)..start(&second) + 256, gpu_writes::Reach::Unnamed);
    gpu_writes::submitted_for_test(&[1..2], false);
    let tally = watched.0.refresh();
    assert_eq!((tally.counted(Count::GpuWritten).0, tally.counted(Count::HeldUnwritten).0), (1, 1), "any copy");
    gpu_writes::finish();
    assert_eq!(watched.0.refresh().counted(Count::GpuWritten).0, 1);
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2);
    gpu_writes::reset();
    // A texture that was not looked at while more batches finished than are
    // remembered is taken as written.
    for _ in 0..80 {
        gpu_writes::submitted_for_test(&[1..2], false);
        gpu_writes::finish();
        gpu_writes::begin();
    }
    assert_eq!(watched.0.refresh().counted(Count::GpuWritten).0, 2);
    assert_eq!(watched.0.refresh().counted(Count::HeldUnwritten).0, 2);
    gpu_writes::reset();
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_submission_orders_textures_while_one_is_being_published() {
    let Some(setup) = Setup::new(&chain(), 3) else { return };
    let device = setup.device.clone();
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    // The publication worker holds a texture's contents for as long as it
    // takes to write the texture back, which can be a second.
    let publishing = lock(&setup.textures[1].contents);
    let (done, finished) = std::sync::mpsc::channel();
    let textures = setup.textures.clone();
    let submit = std::thread::spawn(move || {
        // What a submission asks of every texture it views.
        let latest = crate::device::placement::latest_upload(&textures);
        crate::device::placement::note_readers(&textures, &fence, 1);
        done.send(latest).unwrap();
    });
    let waited = finished.recv_timeout(std::time::Duration::from_secs(5));
    drop(publishing);
    submit.join().unwrap();
    assert_eq!(waited, Ok(0), "the submission did not wait for the publication");
    assert_eq!(lock(&setup.textures[1].order).readers.len(), 1);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_refresh_that_waited_behind_a_scan_does_not_scan_again() {
    let Some(mut watched) = Watched::new(&chain(), 1) else { return };
    watched.settle();
    // Two queues submit together. Both arrive before either scans.
    let (first, second) = (tracking::arrival(), tracking::arrival());
    let scans = SCANS.load(Ordering::Acquire);
    assert_eq!(tracking::scan_since(first), Some(1));
    // The second waited for the first, whose scan began after it arrived.
    assert_eq!(tracking::scan_since(second), Some(0));
    assert_eq!(SCANS.load(Ordering::Acquire) - scans, 1);
    // One that arrives later scans for itself.
    assert_eq!(tracking::scan_since(tracking::arrival()), Some(1));
    assert_eq!(SCANS.load(Ordering::Acquire) - scans, 2);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn every_cache_flush_scans_unless_lazy_flushes_are_asked_for() {
    let Some(mut watched) = Watched::new(&chain(), 2) else { return };
    watched.settle();
    let texture = watched.0.textures[0].clone();
    let at = texture.address + texture.mips[0].source.start;
    let scans = || SCANS.load(Ordering::Acquire);
    let flush = |watched: &mut Watched, arrival| {
        let mut tally = Tally::on();
        watched.0.transfer.refresh(&watched.0.device, &watched.0.textures, arrival, &mut tally).unwrap();
        tally
    };
    // As the title asks: each flush sees what was written before it.
    let before = scans();
    for step in 0..3 {
        let other = watched.0.textures[step % 2].clone();
        watched.title_writes(other.address + other.mips[0].source.start + step as u64);
        assert_eq!(flush(&mut watched, tracking::arrival_of_flush()).units(Step::Upload).0, 1, "flush {step}");
    }
    assert_eq!(scans() - before, 3);
    watched.0.refresh();
    watched.0.refresh();
    // With TUXBOX_PLACEMENT_LAZY_FLUSH=1, only the first flush after a submission scans.
    struct Lazy;
    impl Drop for Lazy {
        fn drop(&mut self) {
            tracking::TEST_LAZY_FLUSH.set(false);
        }
    }
    let _lazy = Lazy;
    tracking::TEST_LAZY_FLUSH.set(true);
    // The title writes a texture and flushes: the flush uploads it.
    let before = scans();
    watched.title_writes(at);
    assert_eq!(flush(&mut watched, tracking::arrival_of_flush()).units(Step::Upload).0, 1);
    assert_eq!(scans() - before, 1);
    // It writes and flushes again, with no submission in between. That flush
    // asks the OS nothing, and still checks what is already marked.
    watched.title_writes(at + 8);
    let second = flush(&mut watched, tracking::arrival_of_flush());
    assert_eq!(scans() - before, 1, "no second scan");
    assert_eq!(
        (second.counted(Count::Noted).0, second.units(Step::Upload).0),
        (1, 1),
        "the texture was due a check anyway"
    );
    // A write to a texture that was resting is left for the next submission.
    let other = watched.0.textures[1].clone();
    watched.title_writes(other.address + other.mips[0].source.start);
    assert_eq!(flush(&mut watched, tracking::arrival_of_flush()).units(Step::Upload).0, 0);
    assert_eq!(scans() - before, 1);
    // The next submission scans, and uploads what the flush left.
    assert_eq!(watched.0.refresh().units(Step::Upload).0, 1);
    assert_eq!(scans() - before, 2);
    // After it, a flush scans again.
    watched.0.refresh();
    watched.title_writes(at);
    assert_eq!(flush(&mut watched, tracking::arrival_of_flush()).units(Step::Upload).0, 1);
    assert_eq!(scans() - before, 4);
    // Unmap notes its texture, which needs no scan to be checked.
    watched.0.refresh();
    watched.0.refresh();
    let before = scans();
    unsafe { *watched.0.host_byte(at) ^= 1 };
    texture.note_written();
    let tally = flush(&mut watched, tracking::Arrival::Noted);
    assert_eq!((scans() - before, tally.units(Step::Upload).0), (0, 1));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_note_by_a_known_writer_checks_every_texture_over_the_memory() {
    let Some(mut watched) = Watched::new(&chain(), 3) else { return };
    // A second layout over the first texture's memory.
    let first = watched.0.textures[0].clone();
    let images = Arc::new(Images::default());
    let alias =
        Texture::new(&watched.0.device, &images, first.address, &desc(512, DXGI_FORMAT_BC1_UNORM, 0x105, 1), None)
            .unwrap();
    watched.0.textures.push(alias.clone());
    watched.settle();
    assert_eq!(watched.0.refresh().counted(Count::Unwritten).0, 4);
    // Unmap and publication write the memory and then note it. The OS is not
    // asked: the fake reports no write.
    // A byte of each layout's first mip, which need not start together.
    let (ours, theirs) = (first.address + first.mips[0].source.start, alias.address + alias.mips[0].source.start);
    unsafe { *watched.0.host_byte(ours) ^= 2 };
    if !alias.mips[0].source.contains(&(ours - alias.address)) {
        unsafe { *watched.0.host_byte(theirs) ^= 2 };
    }
    first.note_written();
    let tally = watched.0.refresh();
    assert_eq!(tally.counted(Count::Noted).0, 1, "the texture itself");
    assert_eq!(tally.counted(Count::Written).0, 1, "and the other layout over its pages");
    assert_eq!(tally.counted(Count::Unwritten).0, 2);
    assert!(tally.units(Step::Upload).0 >= 2, "both layouts upload");
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_texture_published_on_its_queue_keeps_its_record_and_tells_the_images_over_it() {
    use super::super::super::queue_copies::into_title::published_on_queue;
    let Some(mut watched) = Watched::new(&chain(), 3) else { return };
    let first = watched.0.textures[0].clone();
    let images = Arc::new(Images::default());
    let alias =
        Texture::new(&watched.0.device, &images, first.address, &desc(512, DXGI_FORMAT_BC1_UNORM, 0x105, 1), None)
            .unwrap();
    watched.0.textures.push(alias.clone());
    watched.settle();
    assert_eq!(watched.0.refresh().counted(Count::Unwritten).0, 4);
    assert!(lock(&first.contents).previous.iter().all(Option::is_some));
    // The GPU's stores reach no watch. The image over the same memory is
    // told; the published one holds what its memory will, so it stays.
    published_on_queue(std::slice::from_ref(&first));
    assert!(lock(&first.contents).previous.iter().all(Option::is_none), "its digests describe old bytes");
    let tally = watched.0.refresh();
    assert_eq!(tally.counted(Count::Noted).0, 0, "the texture itself keeps its record");
    assert_eq!(tally.counted(Count::Written).0, 1, "the other layout over its pages");
    assert_eq!(tally.counted(Count::Unwritten).0, 3);
    watched.0.refresh();
    // Two of one batch over the same pages: the later one's bytes win where
    // they meet, so neither image is sure to hold its memory.
    let pair = [first, alias];
    published_on_queue(&pair);
    let tally = watched.0.refresh();
    assert_eq!(tally.counted(Count::Noted).0, 2);
    assert_eq!(tally.counted(Count::Unwritten).0, 2);
}

type VirtualAllocFn = unsafe extern "system" fn(*mut core::ffi::c_void, usize, u32, u64, u32) -> *mut core::ffi::c_void;
type AllocateFn = unsafe extern "system" fn(u64, *mut usize, *mut u64) -> i32;
type MapFn = unsafe extern "system" fn(*mut core::ffi::c_void, usize, *const u64) -> *mut core::ffi::c_void;
type FreeFn = unsafe extern "system" fn(usize, *const u64) -> i32;
type AcquireFn = unsafe extern "system" fn(u64, u64, *mut [u64; 2], *mut u32, *mut u64) -> i32;
type ReleaseFn = unsafe extern "system" fn(u64);

/// The real XMem with write tracking: set `TUXBOX_TEST_XMEM` to a built
/// `xmem.dll` and run this test alone, since the provider looks XMem up once.
/// Textures in a CPU aperture of XMem pages, written the ways a title writes
/// them.
#[test]
#[ignore]
fn watched_refresh_with_xmem() {
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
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
    let module = unsafe { LoadLibraryW(&HSTRING::from(path.as_os_str())) }.expect("load xmem.dll");
    let (virtual_alloc, allocate, map, free, acquire, release): (
        VirtualAllocFn,
        AllocateFn,
        MapFn,
        FreeFn,
        AcquireFn,
        ReleaseFn,
    ) = unsafe {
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
            core::mem::transmute::<unsafe extern "system" fn() -> isize, AcquireFn>(
                GetProcAddress(module, s!("TuxBoxAcquirePhysicalBackingRuns")).unwrap(),
            ),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, ReleaseFn>(
                GetProcAddress(module, s!("TuxBoxReleasePhysicalBacking")).unwrap(),
            ),
        )
    };
    let desc = chain();
    let count = 16u64;
    let plane = color_plane(&desc).unwrap();
    let stride = plane.size.next_multiple_of(PAGE.max(plane.alignment));
    let pages = (stride * count / PAGE) as usize;
    let aperture = unsafe { virtual_alloc(core::ptr::null_mut(), pages * PAGE as usize, 0x2040_2000, 0x23, 0x2404) };
    assert!(!aperture.is_null());
    let mut tokens = vec![0u64; pages];
    let mut allocated = pages;
    assert_eq!(unsafe { allocate(0x2040_0000, &mut allocated, tokens.as_mut_ptr()) }, 1);
    assert_eq!(unsafe { map(aperture, pages, tokens.as_ptr()) }, aperture);
    let memory = unsafe { std::slice::from_raw_parts_mut(aperture.cast::<u8>(), pages * PAGE as usize) };
    memory.iter_mut().enumerate().for_each(|(i, b)| *b = (i as u8).wrapping_mul(31) ^ (i >> 13) as u8);
    let images = Arc::new(Images::default());
    let textures: Vec<_> = (0..count)
        .map(|i| Texture::new(&device, &images, aperture as u64 + i * stride, &desc, None).unwrap())
        .collect();
    let mips = textures[0].mips.len() as u64;
    let mut transfer = Transfer::new(&device).unwrap();
    let mut refresh = || {
        let mut tally = Tally::on();
        transfer.refresh(&device, &textures, crate::device::placement::tracking::arrival(), &mut tally).unwrap();
        tally
    };
    assert_eq!(refresh().units(Step::Upload).0, count * mips);
    assert_eq!(refresh().units(Step::Digest).0, count * mips);
    assert!(textures[0].watch.get().is_some_and(Option::is_some), "XMem gives a watch; is TUXBOX_PLACEMENT_WATCH=0?");
    for _ in 0..3 {
        let tally = refresh();
        assert_eq!(tally.counted(Count::Unwritten).0, count, "every texture is tracked and unwritten");
        assert_eq!(tally.units(Step::Digest), (0, 0));
        assert_eq!(tally.units(Step::Resolve), (0, 0));
    }
    // CPU stores: the first and last byte of a mip chain, and both sides of a page boundary.
    let texture = &textures[5];
    let start = (texture.address + texture.mips[0].source.start - aperture as u64) as usize;
    let end =
        (texture.address + texture.mips.iter().map(|mip| mip.source.end).max().unwrap() - aperture as u64) as usize;
    let boundary = (start + 1).next_multiple_of(PAGE as usize);
    for at in [start, end - 1, boundary - 1, boundary] {
        memory[at] ^= 0x10;
        let tally = refresh();
        assert_eq!(tally.units(Step::Upload).0, 1, "store at {at:#x}");
        assert_eq!(tally.counted(Count::Unwritten).0, count - 1, "only the written texture is checked");
        assert_eq!(refresh().units(Step::Upload).0, 0);
        assert_eq!(refresh().counted(Count::Unwritten).0, count);
    }
    // A file read straight into a texture.
    {
        use std::io::Read;
        let name = std::env::temp_dir().join("tuxbox-watched-refresh.bin");
        std::fs::write(&name, vec![0xa7u8; 4096]).unwrap();
        let target = (textures[9].address + textures[9].mips[0].source.start - aperture as u64) as usize;
        std::fs::File::open(&name).unwrap().read_exact(&mut memory[target..target + 4096]).unwrap();
        std::fs::remove_file(&name).unwrap();
        assert_eq!(memory[target + 4095], 0xa7);
    }
    let tally = refresh();
    assert_eq!(tally.units(Step::Upload).0, 1, "ReadFile into a texture");
    refresh();
    assert_eq!(refresh().counted(Count::Unwritten).0, count);
    // The title unmaps the pages inside a texture's largest mip, as for a
    // streamed texture: the rest is read in place once, then the texture
    // rests until the pages come back.
    let partial = &textures[12];
    let largest = partial.mips.iter().max_by_key(|mip| mip.source.end - mip.source.start).unwrap();
    let from = ((partial.address + largest.source.start).next_multiple_of(PAGE) - aperture as u64) as usize;
    let to = (((partial.address + largest.source.end) & !(PAGE - 1)) - aperture as u64) as usize;
    let hole = unsafe { aperture.add(from) };
    let hole_pages = (to - from) / PAGE as usize;
    let first_token = from / PAGE as usize;
    assert_eq!(unsafe { map(hole, hole_pages, core::ptr::null()) }, hole);
    let tally = refresh();
    assert_eq!(tally.counted(Count::Written).0, 1, "the unmap marks the texture");
    assert_eq!(tally.counted(Count::Refused), (0, 0));
    assert_ne!(tally.counted(Count::InPlace).0, 0);
    assert_ne!(tally.counted(Count::UnreadUnmapped).0, 0);
    for _ in 0..3 {
        let tally = refresh();
        assert_eq!(tally.counted(Count::Unwritten).0, count, "a partly mapped texture rests");
        assert_eq!(tally.units(Step::Digest), (0, 0));
    }
    assert_eq!(unsafe { map(hole, hole_pages, tokens[first_token..].as_ptr()) }, hole);
    let tally = refresh();
    assert_eq!(tally.counted(Count::Written).0, 1, "the mapping marks the texture");
    assert_ne!(tally.units(Step::Upload).0, 0, "and its mip uploads again");
    refresh();
    assert_eq!(refresh().counted(Count::Unwritten).0, count);
    // A host import of two textures' pages: they are checked every time,
    // so a write that leaves no CPU store is still found.
    let held = &textures[2];
    let (mut runs, mut run_count, mut hold) = ([0u64; 2], 1u32, 0u64);
    assert_eq!(unsafe { acquire(held.address & !(PAGE - 1), 2 * stride, &mut runs, &mut run_count, &mut hold) }, 1);
    for _ in 0..3 {
        let tally = refresh();
        assert_eq!(tally.counted(Count::WatchHeld).0, 2);
        assert_eq!(tally.counted(Count::Unwritten).0, count - 2);
        assert_eq!(tally.units(Step::Digest).0, 2 * mips);
    }
    unsafe { release(hold) };
    assert_eq!(refresh().units(Step::Digest).0, 2 * mips, "the check after the release");
    assert_eq!(refresh().counted(Count::Unwritten).0, count);
    // Where this adapter's imports leave the write watch alone, XMem keeps
    // watching the CPU side of imported pages, and the two textures rest
    // until the title or a recorded GPU write reaches them.
    let quiet = crate::device::host_profile::probe_quiet_imports(&device);
    println!("imports leave the write watch alone: {quiet}");
    gpu_writes::reset();
    tracking::watch_held_pages(|| quiet);
    assert_eq!(unsafe { acquire(held.address & !(PAGE - 1), 2 * stride, &mut runs, &mut run_count, &mut hold) }, 1);
    refresh();
    refresh();
    for _ in 0..3 {
        let tally = refresh();
        if quiet {
            assert_eq!(tally.counted(Count::HeldUnwritten).0, 2);
            assert_eq!(tally.counted(Count::Unwritten).0, count - 2);
            assert_eq!(tally.units(Step::Digest), (0, 0));
        } else {
            assert_eq!(tally.counted(Count::WatchHeld).0, 2);
            assert_eq!(tally.units(Step::Digest).0, 2 * mips);
        }
    }
    if quiet {
        let at = (held.address + held.mips[0].source.start - aperture as u64) as usize;
        memory[at] ^= 0x04;
        let tally = refresh();
        assert_eq!(
            (tally.counted(Count::Written).0, tally.units(Step::Upload).0),
            (1, 1),
            "a CPU write to a held texture"
        );
        refresh();
        assert_eq!(refresh().counted(Count::HeldUnwritten).0, 2);
        gpu_writes::submitted_for_test(&[aperture as u64 + at as u64..aperture as u64 + at as u64 + 8], false);
        assert_eq!(refresh().counted(Count::GpuWritten).0, 1);
        gpu_writes::finish();
        assert_eq!(refresh().counted(Count::GpuWritten).0, 1);
        assert_eq!(refresh().counted(Count::HeldUnwritten).0, 2);
    }
    unsafe { release(hold) };
    refresh();
    assert_eq!(refresh().counted(Count::Unwritten).0, count);
    gpu_writes::reset();
    // A texture in the committed graphics memory XMem allocates outright:
    // not physical pages, so it is read at its address, yet watched too.
    let plain = unsafe { virtual_alloc(core::ptr::null_mut(), (stride + PAGE) as usize, 0x2000_3000, 0x283, 0x2404) };
    assert!(!plain.is_null());
    let direct =
        Texture::new(&device, &images, (plain as u64).next_multiple_of(PAGE.max(plane.alignment)), &desc, None)
            .unwrap();
    let mut refresh_direct = || {
        let mut tally = Tally::on();
        transfer.refresh(&device, std::slice::from_ref(&direct), tracking::arrival(), &mut tally).unwrap();
        tally
    };
    let first = refresh_direct();
    assert_eq!((first.counted(Count::NotXmem).0, first.units(Step::Upload).0), (mips, mips));
    refresh_direct();
    for _ in 0..3 {
        let tally = refresh_direct();
        assert_eq!(tally.counted(Count::Unwritten).0, 1, "tracked at its own address");
        assert_eq!(tally.units(Step::Read), (0, 0));
    }
    unsafe { *(direct.address as *mut u8).add(direct.mips[0].source.start as usize + 3) ^= 0x80 };
    let tally = refresh_direct();
    assert_eq!((tally.counted(Count::Written).0, tally.units(Step::Upload).0), (1, 1));
    drop(direct);
    unsafe { VirtualFree(plain, 0, MEM_RELEASE).unwrap() };
    drop(textures);
    assert_eq!(unsafe { map(aperture, pages, core::ptr::null()) }, aperture);
    assert_eq!(unsafe { free(pages, tokens.as_ptr()) }, 1);
    unsafe { VirtualFree(aperture, 0, MEM_RELEASE).unwrap() };
}

#[test]
fn a_batch_plans_with_the_cpu_writes_made_before_it_was_submitted() {
    // Run 538: the intro video's planes are written by the title's CPU about
    // ten times a second. A batch's plan asked whether their shared tiles held
    // the newest bytes before the scan that brings XMem's marks of those
    // writes, so 648 of 1,341 new frames in 15 s were never copied and the
    // video showed older ones. The plan must see what the scan sees.
    tracking::TEST_EXPORTS.set(Some(Exports {
        watch: fake_watch,
        rearm: fake_rearm,
        scan: fake_scan,
        note: fake_note,
        unwatch: fake_unwatch,
        watch_held: None,
    }));
    let page = 0x7f00_0000_0000;
    let watch = tracking::Watch::new(page, PAGE).expect("the fake watches");
    watch.rearm();
    assert_eq!(watch.state(), tracking::State::Clean);
    // The title writes the page, then submits a batch that reads it.
    SEEN.lock().unwrap().push(page);
    let scans = SCANS.load(Ordering::Acquire);
    let (seen, arrival) = crate::device::placement::queue_use::plan_after_scan(true, || watch.state());
    assert_eq!(seen, tracking::State::Check, "the plan looked before XMem's marks arrived");
    // The recording that follows does not scan again.
    assert_eq!(tracking::scan_since(arrival), Some(0));
    assert_eq!(SCANS.load(Ordering::Acquire) - scans, 1);
    tracking::TEST_EXPORTS.set(None);
}

#[test]
fn a_submission_scans_once_for_its_index_maps_and_its_plans() {
    // The descriptor heaps' index maps are refreshed before placement, and
    // ask XMem's watches whether the title wrote their records. The scan that
    // brings those marks serves the submission's plans too: a second scan
    // per batch asks the OS about every watched allocation again.
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    tracking::TEST_EXPORTS.set(Some(Exports {
        watch: fake_watch,
        rearm: fake_rearm,
        scan: fake_scan,
        note: fake_note,
        unwatch: fake_unwatch,
        watch_held: None,
    }));
    let scans = SCANS.load(Ordering::Acquire);
    {
        let _submission = tracking::scan_for_submission();
        assert_eq!(SCANS.load(Ordering::Acquire) - scans, 1);
        let (_, arrival) = crate::device::placement::queue_use::plan_after_scan(true, || ());
        assert_eq!(tracking::scan_since(arrival), Some(0));
        assert_eq!(SCANS.load(Ordering::Acquire) - scans, 1, "the plan scanned again");
    }
    // Outside a submission, a plan scans for itself.
    crate::device::placement::queue_use::plan_after_scan(true, || ());
    assert_eq!(SCANS.load(Ordering::Acquire) - scans, 2);
    tracking::TEST_EXPORTS.set(None);
}

#[test]
fn a_byte_watch_says_written_once_per_write() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    tracking::TEST_EXPORTS.set(Some(Exports {
        watch: fake_watch,
        rearm: fake_rearm,
        scan: fake_scan,
        note: fake_note,
        unwatch: fake_unwatch,
        watch_held: None,
    }));
    let page = 0x7e00_0000_0000;
    let watch = tracking::BytesWatch::new(page, PAGE).expect("the fake watches");
    // A new watch has not been read yet.
    assert!(watch.take());
    assert!(!watch.take());
    SEEN.lock().unwrap().push(page + 64);
    assert!(!watch.take(), "the write is not known before a scan");
    tracking::scan_since(tracking::arrival());
    assert!(watch.take());
    assert!(!watch.take());
    tracking::TEST_EXPORTS.set(None);
}
