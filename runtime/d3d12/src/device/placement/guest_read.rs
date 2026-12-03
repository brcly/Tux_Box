//! Check a placed texture against the title's memory where it lies.
//!
//! Each refresh used to copy every mip out of title memory and digest the copy,
//! and each copy resolved the mip's XMem pages on its own: two XMem lock round
//! trips and several allocations per mip, for every mip of every viewed
//! texture in every batch. Now one XMem call resolves a texture's pages, each
//! mip is digested where it lies, and only a mip whose digest changed is copied
//! out for its upload. The copy is digested again, so the digest kept is that
//! of the bytes uploaded, even when the title writes the mip in between.
//!
//! The title can unmap or protect its pages at any time, so title memory is
//! digested and copied by guarded routines, which fail rather than crash when
//! a page faults. A texture whose pages
//! are not XMem's, that XMem refuses, or whose read faulted is read the old way
//! until a read of all of it succeeds again.
use super::super::heap::backing::{self, GuestRuns, MAPPING_ACTIVE_MASK, RunMap, Unread};
use super::digest::{Digest, Hasher};
use super::{CachedRuns, Mip, Texture, gpu_writes, guarded_copy, lock, tracking, upload};
use crate::submit_profile::{Count, Step, Tally};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use windows::Win32::Foundation::{E_OUTOFMEMORY, ERROR_INVALID_ADDRESS};
use windows::core::{HRESULT, Result};

/// Buffers a refresh reuses from texture to texture.
#[derive(Default)]
pub(super) struct Scratch {
    /// The front holds a mip read the old way. It only grows.
    copy: Vec<u8>,
}

/// Digests `address..address + bytes` where `runs` maps it. `None` when a page
/// faulted.
pub(super) fn digest_runs(runs: &RunMap, address: u64, bytes: usize) -> Option<Digest> {
    let mut hasher = Hasher::new();
    let visited = runs.visit(address, bytes, |host, _, len| {
        // SAFETY: the run stays mapped while `runs` holds it or `mapping_state`
        // validates it, and the caller checked that the handler is installed; a
        // fault on a page the title protected is reported, not raised.
        unsafe { hasher.update_guest(host as *const u8, len) }.then_some(()).ok_or(())
    })?;
    visited.ok().map(|()| hasher.finish())
}

/// Copies `address..address + output.len()` out of title memory. False when a
/// page faulted.
fn copy_runs(runs: &RunMap, address: u64, output: &mut [u8]) -> bool {
    let bytes = output.len();
    let copied = runs.visit(address, bytes, |host, offset, len| {
        // SAFETY: as in `digest_runs`; `output` is ours.
        unsafe { guarded_copy::read(&mut output[offset..offset + len], host as *const u8) }.then_some(()).ok_or(())
    });
    matches!(copied, Some(Ok(())))
}

/// Which counter a failed read belongs to. Only asked while profiling, since it
/// queries the page.
fn unread_count(unread: Unread) -> Count {
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    match unread {
        Unread::Xmem(code) if code == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0) => Count::UnreadUnmapped,
        Unread::Xmem(_) => Count::UnreadRefused,
        Unread::At(address) => {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: `info` is a writable output of the size passed.
            if unsafe { VirtualQuery(Some(address as *const _), &mut info, size_of_val(&info)) } == 0 {
                Count::UnreadOther
            } else if info.State != MEM_COMMIT {
                Count::UnreadUncommitted
            } else if info.Protect.contains(PAGE_NOACCESS) || info.Protect.contains(PAGE_GUARD) {
                Count::UnreadNoAccess
            } else {
                Count::UnreadOther
            }
        }
    }
}

/// A check that has not yet found every mip as it was uploaded. Dropped that
/// way, the texture is checked again at its next use whatever its watch says.
struct Check<'a> {
    noted: &'a std::sync::atomic::AtomicBool,
    stable: &'a std::sync::atomic::AtomicU32,
    settled: bool,
    watch_written: bool,
}

impl Drop for Check<'_> {
    fn drop(&mut self) {
        if !self.settled {
            self.noted.store(true, Ordering::Release);
        }
        settle(self.stable, self.settled);
    }
}

/// Counts a check that found every mip as it was, or restarts the count.
fn settle(stable: &std::sync::atomic::AtomicU32, settled: bool) {
    if settled {
        let _ = stable.try_update(Ordering::AcqRel, Ordering::Acquire, |n| Some(n.saturating_add(1)));
    } else {
        stable.store(0, Ordering::Release);
    }
}

impl Texture {
    /// Whether this check can wait for the next frame: the texture's last
    /// eight checks found it unchanged and it was checked in this frame
    /// already (`TUXBOX_CHECK_ONCE_PER_FRAME`). The skip leaves the note
    /// and the watch as they are, so a write is still seen next frame.
    fn checked_this_frame(&self) -> bool {
        if !super::once_per_frame() {
            return false;
        }
        let frame = super::FRAME.load(Ordering::Relaxed);
        if self.stable.load(Ordering::Acquire) >= 8 && self.checked_frame.load(Ordering::Acquire) == frame {
            return true;
        }
        self.checked_frame.store(frame, Ordering::Release);
        false
    }

    fn mip_bytes(&self) -> u64 {
        self.mips.iter().map(|mip| mip.source.end - mip.source.start).sum()
    }

    /// Whether this texture's check can be skipped: XMem tracks every page of
    /// it and saw no write since the last check, and nobody noted one. Ask
    /// after `tracking::scan`.
    ///
    /// `gpu` is `gpu_writes::begin()` for this refresh. A texture over pages
    /// under a host import, whose CPU side XMem still watches, is unwritten
    /// when the provider recorded no GPU write to its bytes either.
    pub(super) fn unwritten(&self, gpu: u64, tally: &mut Tally) -> bool {
        if self.mapped_pages().is_some() {
            return false;
        }
        let Some(span) = self.mip_span() else { return false };
        let watch = self.watch.get_or_init(|| tracking::Watch::new(self.address + span.start, span.end - span.start));
        let Some(watch) = watch else { return false };
        if self.noted.load(Ordering::Acquire) {
            return false;
        }
        let count = match watch.state() {
            tracking::State::Clean => Count::Unwritten,
            tracking::State::Held => {
                let range = self.address + span.start..self.address + span.end;
                if gpu_writes::written_since(&range, self.gpu_seen.load(Ordering::Acquire)) {
                    return false;
                }
                // Nothing up to `gpu` touched it: no need to look that far back again.
                self.gpu_seen.store(gpu, Ordering::Release);
                Count::HeldUnwritten
            }
            tracking::State::Check => return false,
        };
        if tally.is_on() {
            tally.note(count, 1, self.mip_bytes());
        }
        true
    }

    /// Arms the write watch and clears the note, which must come before the
    /// first read of the texture's bytes: a write that lands during the check
    /// then sets one of them again, and the next refresh checks once more.
    /// Clearing them afterwards would lose that write.
    /// The same goes for `gpu`, this refresh's `gpu_writes::begin()`: a GPU
    /// write that completes during the check is counted after it.
    fn begin_check(&self, gpu: u64, tally: &mut Tally) -> Check<'_> {
        let noted = self.noted.swap(false, Ordering::AcqRel);
        self.gpu_seen.store(gpu, Ordering::Release);
        let mut watch_written = false;
        if let Some(Some(watch)) = self.watch.get() {
            let held = watch.state() == tracking::State::Held;
            let (reason, written) = watch.rearm();
            watch_written = written;
            let count = match reason {
                0 | tracking::HELD_WATCHED if noted => Count::Noted,
                // Still held and the CPU side was quiet, so the GPU wrote it.
                tracking::HELD_WATCHED if held => Count::GpuWritten,
                0 | tracking::HELD_WATCHED => Count::Written,
                tracking::HELD => Count::WatchHeld,
                tracking::SECTION => Count::WatchSection,
                tracking::UNMAPPED => {
                    self.report_untracked();
                    Count::WatchUnmapped
                }
                tracking::UNBACKED => Count::WatchUnbacked,
                _ => Count::Unwatched,
            };
            if tally.is_on() {
                tally.note(count, 1, self.mip_bytes());
            }
        }
        Check { noted: &self.noted, stable: &self.stable, settled: false, watch_written }
    }

    /// Logs, for the first few allocations, where a texture lies that XMem
    /// neither maps nor allocated: it is read and digested before every batch.
    fn report_untracked(&self) {
        use std::sync::atomic::AtomicUsize;
        use windows::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        static BASES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        static REPORTED: AtomicUsize = AtomicUsize::new(0);
        if REPORTED.load(Ordering::Relaxed) >= 16 || !crate::submit_profile::enabled() {
            return;
        }
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `info` is a writable output of the size passed.
        if unsafe { VirtualQuery(Some(self.address as *const _), &mut info, size_of_val(&info)) } == 0 {
            return;
        }
        let mut bases = BASES.lock().unwrap_or_else(|e| e.into_inner());
        if bases.contains(&info.AllocationBase.addr()) {
            return;
        }
        bases.push(info.AllocationBase.addr());
        REPORTED.fetch_add(1, Ordering::Relaxed);
        crate::diagnostics::log(&format!(
            "placed texture at {:#x} ({} bytes) is in memory XMem does not track: allocation {:#x}, region {:#x} bytes, state {:#x}, type {:#x}, protect {:#x}, allocated as {:#x}",
            self.address,
            self.size,
            info.AllocationBase.addr(),
            info.RegionSize,
            info.State.0,
            info.Type.0,
            info.Protect.0,
            info.AllocationProtect.0,
        ));
    }

    /// Guest offsets the mips cover.
    fn mip_span(&self) -> Option<core::ops::Range<u64>> {
        let start = self.mips.iter().map(|mip| mip.source.start).min()?;
        let end = self.mips.iter().map(|mip| mip.source.end).max()?;
        Some(start..end)
    }

    /// Profile counters about this texture, its backing once per window.
    fn note_profile(&self, tally: &mut Tally) {
        let mips: u64 = self.mips.iter().map(|mip| mip.source.end - mip.source.start).sum();
        tally.note(Count::Plane, 1, self.size);
        tally.note(Count::Mips, self.mips.len() as u64, mips);
        let window = crate::submit_profile::window();
        if self.profiled.swap(window, Ordering::Relaxed) == window {
            return;
        }
        let Some(span) = self.mip_span() else { return };
        let Some(kinds) = backing::classify_range(self.address + span.start, span.end - span.start) else {
            tally.note(Count::Foreign, 1, span.end - span.start);
            return;
        };
        let counts = [Count::Private, Count::Arena, Count::Section, Count::Unbacked, Count::Unmapped, Count::Held];
        for (count, bytes) in counts.into_iter().zip(kinds) {
            if bytes != 0 {
                tally.note(count, 1, bytes);
            }
        }
    }

    /// Reads a mip the old way into the front of `copy`, which only grows.
    fn read_mip<'a>(&self, mip: &Mip, copy: &'a mut Vec<u8>, tally: &mut Tally) -> Result<Option<&'a [u8]>> {
        let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
        if copy.len() < size {
            copy.try_reserve_exact(size - copy.len()).map_err(|_| E_OUTOFMEMORY)?;
            copy.resize(size, 0);
        }
        let bytes = &mut copy[..size];
        match backing::read_guest(self.address + mip.source.start, bytes) {
            Ok(()) => Ok(Some(&*bytes)),
            Err(unread) => {
                if tally.is_on() {
                    tally.note(unread_count(unread), 1, size as u64);
                }
                Ok(None)
            }
        }
    }
}

/// Batches `Step::Digest` timing across consecutive unchanged mips of one texture.
struct DigestBatch {
    begin: Option<u64>,
    units: u64,
    bytes: u64,
}

impl DigestBatch {
    fn start(tally: &Tally) -> Self {
        Self { begin: tally.begin(), units: 0, bytes: 0 }
    }

    fn record(&mut self, bytes: u64) {
        self.units += 1;
        self.bytes += bytes;
    }

    fn flush(&mut self, tally: &mut Tally) {
        if self.units != 0 || self.bytes != 0 {
            tally.add(self.begin.take(), Step::Digest, self.units, self.bytes);
            self.units = 0;
            self.bytes = 0;
        }
    }
}

impl Texture {
    fn clear_cached(&self, contents: &mut super::Contents) {
        contents.cached = None;
        self.cached_xmem.store(false, Ordering::Release);
        self.cached_not_xmem.store(false, Ordering::Release);
    }

    fn watch_cacheable(&self) -> bool {
        self.watch.get().and_then(|w| w.as_ref()).is_some_and(tracking::Watch::mapping_cacheable)
    }

    /// Reads and digests mips `start_level..` in place against `runs`, storing
    /// changed uploads into `changes` and unmapped mip indices into `unmapped`.
    /// Returns `Ok(Some(fault_level))` if a mip faulted.
    #[allow(clippy::too_many_arguments)]
    fn check_mips_speculative(
        self: &Arc<Self>,
        runs: &RunMap,
        previous: &[Option<Digest>],
        start_level: usize,
        hit_count: Count,
        changes: &mut Vec<upload::Change>,
        unmapped: &mut Vec<usize>,
        spares: &mut upload::ByteSpares,
        tally: &mut Tally,
    ) -> Result<Option<usize>> {
        let mut digest_batch = DigestBatch::start(tally);
        for (level, mip) in self.mips.iter().enumerate().skip(start_level) {
            let address = self.address + mip.source.start;
            let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
            if !runs.mapped(address, size) {
                tally.note(Count::UnreadUnmapped, 1, size as u64);
                unmapped.push(level);
                continue;
            }
            if let Some(prev) = previous[level] {
                let digest = digest_runs(runs, address, size);
                digest_batch.record(size as u64);
                let Some(digest) = digest else {
                    digest_batch.flush(tally);
                    return Ok(Some(level));
                };
                tally.note(hit_count, 1, size as u64);
                if prev == digest {
                    continue;
                }
            }
            digest_batch.flush(tally);
            let begin = tally.begin();
            let mut bytes = spares.take(size)?;
            bytes.resize(size, 0);
            let copied = copy_runs(runs, address, &mut bytes);
            tally.add(begin, Step::Read, 1, size as u64);
            if !copied {
                return Ok(Some(level));
            }
            if previous[level].is_none() {
                tally.note(hit_count, 1, size as u64);
            }
            // The title may have written the mip since it was digested:
            // keep the digest of what is uploaded.
            let begin = tally.begin();
            let digest = Digest::of(&bytes);
            tally.add(begin, Step::Digest, 1, size as u64);
            digest_batch.begin = tally.begin();
            if previous[level] != Some(digest) {
                changes.push(upload::Change { texture: self.clone(), level, bytes, digest });
            }
        }
        digest_batch.flush(tally);
        Ok(None)
    }

    /// Reads and digests mips `start_level..` in place with a held or unguarded `RunMap`.
    fn check_mips_in_place(
        self: &Arc<Self>,
        runs: &RunMap,
        contents: &mut super::Contents,
        start_level: usize,
        hit_count: Count,
        changes: &mut Vec<upload::Change>,
        spares: &mut upload::ByteSpares,
        tally: &mut Tally,
    ) -> Result<Option<usize>> {
        let mut unmapped = Vec::new();
        let fault = self.check_mips_speculative(
            runs,
            &contents.previous,
            start_level,
            hit_count,
            changes,
            &mut unmapped,
            spares,
            tally,
        )?;
        for level in unmapped {
            contents.previous[level] = None;
        }
        Ok(fault)
    }

    fn try_cache_resolved(&self, runs: &RunMap, not_xmem: bool, mapping_state: Option<&'static AtomicU64>) {
        let Some(state) = mapping_state else {
            return;
        };
        if !not_xmem {
            if !self.watch_cacheable() {
                return;
            }
            let mut contents = lock(&self.contents);
            if contents.faulted || !self.watch_cacheable() {
                return;
            }
            contents.cached = Some(CachedRuns { map: runs.clone(), not_xmem: false, mapping_state: 0 });
            self.cached_not_xmem.store(false, Ordering::Release);
            self.cached_xmem.store(true, Ordering::Release);
        } else {
            let s = state.load(Ordering::Acquire);
            if (s & MAPPING_ACTIVE_MASK) != 0 {
                return;
            }
            let mut contents = lock(&self.contents);
            if contents.faulted {
                return;
            }
            contents.cached = Some(CachedRuns { map: runs.clone(), not_xmem: true, mapping_state: s });
            self.cached_xmem.store(false, Ordering::Release);
            self.cached_not_xmem_state.store(s, Ordering::Release);
            self.cached_not_xmem.store(true, Ordering::Release);
        }
    }

    /// Reads and digests mips `start_level..` via the XMem `read_guest` fallback path.
    fn check_fallback_mips(
        self: &Arc<Self>,
        contents: &mut super::Contents,
        start_level: usize,
        fallback: Count,
        changes: &mut Vec<upload::Change>,
        scratch: &mut Scratch,
        spares: &mut upload::ByteSpares,
        tally: &mut Tally,
    ) -> Result<bool> {
        let mut all_read = true;
        for (level, mip) in self.mips.iter().enumerate().skip(start_level) {
            let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
            tally.note(fallback, 1, size as u64);
            let begin = tally.begin();
            let read = self.read_mip(mip, &mut scratch.copy, tally)?;
            tally.add(begin, Step::Read, 1, if read.is_some() { size as u64 } else { 0 });
            let Some(bytes) = read else {
                all_read = false;
                contents.previous[level] = None;
                continue;
            };
            let begin = tally.begin();
            let digest = Digest::of(bytes);
            tally.add(begin, Step::Digest, 1, bytes.len() as u64);
            if contents.previous[level] != Some(digest) {
                // Only a changed mip is copied out of the scratch buffer.
                let mut owned = spares.take(bytes.len())?;
                owned.extend_from_slice(bytes);
                changes.push(upload::Change { texture: self.clone(), level, bytes: owned, digest });
            }
        }
        Ok(all_read)
    }

    /// Resolves and rearms on the calling thread for `CheckPool`.
    /// Returns `Some(PreparedInPlace)` when mips can be digested in parallel
    /// without XMem locks, or handles the fallback path inline and returns `None`.
    pub(super) fn prepare_parallel(
        self: &Arc<Self>,
        changes: &mut Vec<upload::Change>,
        scratch: &mut Scratch,
        spares: &mut upload::ByteSpares,
        gpu: u64,
        tally: &mut Tally,
    ) -> Result<Option<PreparedInPlace>> {
        if tally.is_on() {
            self.note_profile(tally);
        }
        if self.check_gpu_pages(changes, spares, tally)? || self.checked_this_frame() {
            return Ok(None);
        }
        let in_place_ok = guarded_copy::available();
        let mapping_state = backing::mapping_state();
        if in_place_ok
            && let Some(state) = mapping_state
            && self.cached_xmem.load(Ordering::Acquire)
            && self.watch_cacheable()
        {
            let begin = tally.begin();
            let mut check = self.begin_check(gpu, tally);
            let still_cacheable = !check.watch_written && self.watch_cacheable();
            tally.add(begin, Step::Resolve, 1, 0);
            if still_cacheable {
                check.settled = true;
                return Ok(Some(PreparedInPlace::cached(Arc::clone(self), state)));
            }
            // Falling through to the uncached path runs a fresh `begin_check`.
            check.settled = true;
        }
        if in_place_ok
            && let Some(state) = mapping_state
            && self.cached_not_xmem.load(Ordering::Acquire)
        {
            let s = state.load(Ordering::Acquire);
            if (s & MAPPING_ACTIVE_MASK) == 0 && s == self.cached_not_xmem_state.load(Ordering::Acquire) {
                let begin = tally.begin();
                let mut check = self.begin_check(gpu, tally);
                check.settled = true;
                tally.add(begin, Step::Resolve, 1, 0);
                return Ok(Some(PreparedInPlace::cached(Arc::clone(self), state)));
            }
        }

        let mut check = self.begin_check(gpu, tally);
        let faulted = {
            let mut contents = lock(&self.contents);
            self.clear_cached(&mut contents);
            contents.faulted
        };
        let begin = tally.begin();
        let span = self.mip_span();
        let resolved = match span.as_ref() {
            Some(span) if !faulted && in_place_ok => Some(backing::guest_runs_mapped(
                self.address + span.start,
                usize::try_from(span.end - span.start).expect("64-bit usize"),
            )),
            _ => None,
        };
        tally.add(begin, Step::Resolve, u64::from(resolved.is_some()), 0);
        let fallback = match resolved {
            Some(Ok(Some(runs))) => {
                self.try_cache_resolved(runs.map(), false, mapping_state);
                check.settled = true;
                return Ok(Some(PreparedInPlace::held(Arc::clone(self), runs)));
            }
            Some(Ok(None)) => {
                if let Some(span) = span
                    && !faulted
                    && in_place_ok
                    && let Ok(identity) = RunMap::identity(
                        self.address + span.start,
                        usize::try_from(span.end - span.start).expect("64-bit usize"),
                    )
                {
                    self.try_cache_resolved(&identity, true, mapping_state);
                    check.settled = true;
                    return Ok(Some(PreparedInPlace::not_xmem(Arc::clone(self), identity, mapping_state)));
                }
                Count::NotXmem
            }
            Some(Err(_)) => Count::Refused,
            None => Count::Faulted,
        };
        let mut contents = lock(&self.contents);
        let found = changes.len();
        let held = self.residency.first() as usize;
        let all_read = self.check_fallback_mips(&mut contents, held, fallback, changes, scratch, spares, tally)?;
        if all_read {
            contents.faulted = false;
        }
        check.settled = all_read && changes.len() == found;
        Ok(None)
    }

    /// Queues an upload of every mip whose guest bytes differ from the digest
    /// last uploaded or published.
    pub(super) fn changed(
        self: &Arc<Self>,
        changes: &mut Vec<upload::Change>,
        scratch: &mut Scratch,
        spares: &mut upload::ByteSpares,
        gpu: u64,
        tally: &mut Tally,
    ) -> Result<()> {
        self.check_sequential(changes, scratch, spares, gpu, tally, true)
    }

    fn check_sequential(
        self: &Arc<Self>,
        changes: &mut Vec<upload::Change>,
        scratch: &mut Scratch,
        spares: &mut upload::ByteSpares,
        gpu: u64,
        tally: &mut Tally,
        allow_cache: bool,
    ) -> Result<()> {
        if tally.is_on() {
            self.note_profile(tally);
        }
        if self.check_gpu_pages(changes, spares, tally)? || (allow_cache && self.checked_this_frame()) {
            return Ok(());
        }
        let in_place_ok = guarded_copy::available();
        let mapping_state = backing::mapping_state();
        let held = self.residency.first() as usize;

        if allow_cache
            && in_place_ok
            && let Some(state) = mapping_state
            && ((self.cached_xmem.load(Ordering::Acquire) && self.watch_cacheable())
                || self.cached_not_xmem.load(Ordering::Acquire))
        {
            let s1 = state.load(Ordering::Acquire);
            if (s1 & MAPPING_ACTIVE_MASK) == 0 {
                let mut check = self.begin_check(gpu, tally);
                let mut contents = lock(&self.contents);
                let valid = if !contents.faulted
                    && let Some(cached) = contents.cached.as_ref()
                {
                    if cached.not_xmem {
                        cached.mapping_state == s1
                    } else {
                        !check.watch_written && self.watch_cacheable()
                    }
                } else {
                    false
                };
                if valid {
                    let contents = &mut *contents;
                    let cached = contents.cached.as_ref().expect("validated cached runs");
                    let cached_not_xmem = cached.not_xmem;
                    let hit_count = if cached_not_xmem { Count::NotXmem } else { Count::InPlace };
                    let mut local_changes = Vec::new();
                    let mut unmapped = Vec::new();
                    let fault = self.check_mips_speculative(
                        &cached.map,
                        &contents.previous,
                        held,
                        hit_count,
                        &mut local_changes,
                        &mut unmapped,
                        spares,
                        tally,
                    )?;
                    fence(Ordering::Acquire);
                    let s2 = state.load(Ordering::Acquire);
                    let unaffected = s2 == s1
                        || (!cached_not_xmem
                            && fault.is_none()
                            && (s2 & MAPPING_ACTIVE_MASK) == 0
                            && self.watch_cacheable());
                    if unaffected {
                        for level in unmapped {
                            contents.previous[level] = None;
                        }
                        let had_changes = !local_changes.is_empty();
                        changes.extend(local_changes);
                        let Some(level) = fault else {
                            check.settled = !had_changes;
                            return Ok(());
                        };
                        contents.faulted = true;
                        self.clear_cached(contents);
                        let all_read =
                            self.check_fallback_mips(contents, level, Count::Faulted, changes, scratch, spares, tally)?;
                        check.settled = all_read && !had_changes;
                        return Ok(());
                    }
                    if cached_not_xmem || !self.watch_cacheable() {
                        self.clear_cached(contents);
                    }
                } else {
                    self.clear_cached(&mut contents);
                }
                // Falling through to the uncached path runs a fresh `begin_check`.
                check.settled = true;
            }
        }

        let mut check = self.begin_check(gpu, tally);
        let found = changes.len();
        let begin = tally.begin();
        let span = self.mip_span();
        let mut contents = lock(&self.contents);
        self.clear_cached(&mut contents);
        let resolved = match span.as_ref() {
            Some(span) if !contents.faulted && in_place_ok => Some(backing::guest_runs_mapped(
                self.address + span.start,
                usize::try_from(span.end - span.start).expect("64-bit usize"),
            )),
            _ => None,
        };
        tally.add(begin, Step::Resolve, u64::from(resolved.is_some()), 0);
        let (runs, fallback, hit_count) = match resolved {
            Some(Ok(Some(runs))) => {
                let mut cache_xmem = false;
                if mapping_state.is_some() && !contents.faulted && self.watch_cacheable() {
                    contents.cached = Some(CachedRuns { map: runs.map().clone(), not_xmem: false, mapping_state: 0 });
                    cache_xmem = true;
                }
                self.cached_xmem.store(cache_xmem, Ordering::Release);
                (Some(runs), Count::Faulted, Count::InPlace)
            }
            Some(Ok(None)) => {
                if let Some(span) = span
                    && !contents.faulted
                    && in_place_ok
                    && let Ok(identity) = RunMap::identity(
                        self.address + span.start,
                        usize::try_from(span.end - span.start).expect("64-bit usize"),
                    )
                {
                    let mut s_cached = None;
                    if let Some(state) = mapping_state {
                        let s = state.load(Ordering::Acquire);
                        if (s & MAPPING_ACTIVE_MASK) == 0 {
                            contents.cached =
                                Some(CachedRuns { map: identity.clone(), not_xmem: true, mapping_state: s });
                            s_cached = Some(s);
                        }
                    }
                    if let Some(s) = s_cached {
                        self.cached_not_xmem_state.store(s, Ordering::Release);
                        self.cached_not_xmem.store(true, Ordering::Release);
                    }
                    if let Some(level) = self.check_mips_in_place(
                        &identity,
                        &mut contents,
                        held,
                        Count::NotXmem,
                        changes,
                        spares,
                        tally,
                    )? {
                        contents.faulted = true;
                        self.clear_cached(&mut contents);
                        let all_read = self.check_fallback_mips(
                            &mut contents,
                            level,
                            Count::NotXmem,
                            changes,
                            scratch,
                            spares,
                            tally,
                        )?;
                        check.settled = all_read && changes.len() == found;
                        return Ok(());
                    }
                    check.settled = changes.len() == found;
                    return Ok(());
                }
                (None, Count::NotXmem, Count::NotXmem)
            }
            Some(Err(_)) => (None, Count::Refused, Count::InPlace),
            None => (None, Count::Faulted, Count::InPlace),
        };
        if let Some(runs) = runs {
            if let Some(level) =
                self.check_mips_in_place(runs.map(), &mut contents, held, hit_count, changes, spares, tally)?
            {
                // A page faulted: read the remaining mips and future checks
                // the old way until a full fallback read succeeds.
                contents.faulted = true;
                self.clear_cached(&mut contents);
                let all_read =
                    self.check_fallback_mips(&mut contents, level, fallback, changes, scratch, spares, tally)?;
                check.settled = all_read && changes.len() == found;
                return Ok(());
            }
            check.settled = changes.len() == found;
            return Ok(());
        }
        let all_read = self.check_fallback_mips(&mut contents, held, fallback, changes, scratch, spares, tally)?;
        if all_read {
            contents.faulted = false;
        }
        // Only a check that read every mip and found each as it was uploaded
        // lets the watch speak for the texture. One that queued an upload is
        // repeated at the next use, which then finds what was uploaded.
        check.settled = all_read && changes.len() == found;
        Ok(())
    }
}

enum PreparedSource {
    Held(GuestRuns),
    NotXmem { map: RunMap, state: Option<&'static AtomicU64> },
    Cached { state: &'static AtomicU64 },
}

/// A texture resolved for in-place `CheckPool` checking on worker threads.
/// Holds an `Arc<Texture>` and optional `GuestRuns` hold until Phase 3 drops it.
pub(super) struct PreparedInPlace {
    texture: Arc<Texture>,
    source: PreparedSource,
    settled: AtomicBool,
    fallback_from: AtomicUsize,
    retry_sequential: AtomicBool,
    had_changes: AtomicBool,
}

impl Drop for PreparedInPlace {
    fn drop(&mut self) {
        let settled = self.settled.load(Ordering::Acquire);
        if !settled {
            self.texture.noted.store(true, Ordering::Release);
        }
        settle(&self.texture.stable, settled);
    }
}

impl PreparedInPlace {
    fn held(texture: Arc<Texture>, runs: GuestRuns) -> Self {
        Self::new(texture, PreparedSource::Held(runs))
    }

    fn not_xmem(texture: Arc<Texture>, map: RunMap, state: Option<&'static AtomicU64>) -> Self {
        Self::new(texture, PreparedSource::NotXmem { map, state })
    }

    fn cached(texture: Arc<Texture>, state: &'static AtomicU64) -> Self {
        Self::new(texture, PreparedSource::Cached { state })
    }

    fn new(texture: Arc<Texture>, source: PreparedSource) -> Self {
        Self {
            texture,
            source,
            settled: AtomicBool::new(false),
            fallback_from: AtomicUsize::new(usize::MAX),
            retry_sequential: AtomicBool::new(false),
            had_changes: AtomicBool::new(false),
        }
    }

    /// Digests (and copies if changed) all mips of this texture without
    /// acquiring XMem locks.
    pub(super) fn check_in_place(
        &self,
        changes: &mut Vec<upload::Change>,
        spares: &mut upload::ByteSpares,
        tally: &mut Tally,
    ) -> Result<()> {
        let held = self.texture.residency.first() as usize;
        match &self.source {
            PreparedSource::Held(runs) => {
                let mut contents = lock(&self.texture.contents);
                let found = changes.len();
                if let Some(level) = self.texture.check_mips_in_place(
                    runs.map(),
                    &mut contents,
                    held,
                    Count::InPlace,
                    changes,
                    spares,
                    tally,
                )? {
                    contents.faulted = true;
                    self.texture.clear_cached(&mut contents);
                    self.had_changes.store(changes.len() > found, Ordering::Release);
                    self.fallback_from.store(level, Ordering::Release);
                    return Ok(());
                }
                if changes.len() == found {
                    self.settled.store(true, Ordering::Release);
                }
            }
            PreparedSource::NotXmem { map, state: None } => {
                let mut contents = lock(&self.texture.contents);
                let found = changes.len();
                if let Some(level) = self.texture.check_mips_in_place(
                    map,
                    &mut contents,
                    held,
                    Count::NotXmem,
                    changes,
                    spares,
                    tally,
                )? {
                    contents.faulted = true;
                    self.texture.clear_cached(&mut contents);
                    self.had_changes.store(changes.len() > found, Ordering::Release);
                    self.fallback_from.store(level, Ordering::Release);
                    return Ok(());
                }
                if changes.len() == found {
                    self.settled.store(true, Ordering::Release);
                }
            }
            PreparedSource::NotXmem { map, state: Some(state) } => {
                let s1 = state.load(Ordering::Acquire);
                if (s1 & MAPPING_ACTIVE_MASK) != 0 {
                    self.retry_sequential.store(true, Ordering::Release);
                    return Ok(());
                }
                let mut contents = lock(&self.texture.contents);
                if contents.faulted {
                    self.texture.clear_cached(&mut contents);
                    self.retry_sequential.store(true, Ordering::Release);
                    return Ok(());
                }
                let mut local_changes = Vec::new();
                let mut unmapped = Vec::new();
                let fault = self.texture.check_mips_speculative(
                    map,
                    &contents.previous,
                    held,
                    Count::NotXmem,
                    &mut local_changes,
                    &mut unmapped,
                    spares,
                    tally,
                )?;
                self.finish_seqlocked(&mut contents, state, s1, true, fault, local_changes, unmapped, changes);
            }
            PreparedSource::Cached { state } => {
                let s1 = state.load(Ordering::Acquire);
                if (s1 & MAPPING_ACTIVE_MASK) != 0 {
                    self.retry_sequential.store(true, Ordering::Release);
                    return Ok(());
                }
                let mut contents = lock(&self.texture.contents);
                let valid = if !contents.faulted
                    && let Some(cached) = contents.cached.as_ref()
                {
                    if cached.not_xmem { cached.mapping_state == s1 } else { self.texture.watch_cacheable() }
                } else {
                    false
                };
                if !valid {
                    self.texture.clear_cached(&mut contents);
                    self.retry_sequential.store(true, Ordering::Release);
                    return Ok(());
                }
                let (not_xmem, local_changes, unmapped, fault) = {
                    let contents_ref = &*contents;
                    let cached = contents_ref.cached.as_ref().expect("validated cached runs");
                    let hit_count = if cached.not_xmem { Count::NotXmem } else { Count::InPlace };
                    let mut local_changes = Vec::new();
                    let mut unmapped = Vec::new();
                    let fault = self.texture.check_mips_speculative(
                        &cached.map,
                        &contents_ref.previous,
                        held,
                        hit_count,
                        &mut local_changes,
                        &mut unmapped,
                        spares,
                        tally,
                    )?;
                    (cached.not_xmem, local_changes, unmapped, fault)
                };
                self.finish_seqlocked(&mut contents, state, s1, not_xmem, fault, local_changes, unmapped, changes);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_seqlocked(
        &self,
        contents: &mut super::Contents,
        state: &AtomicU64,
        s1: u64,
        not_xmem: bool,
        fault: Option<usize>,
        local_changes: Vec<upload::Change>,
        unmapped: Vec<usize>,
        changes: &mut Vec<upload::Change>,
    ) {
        fence(Ordering::Acquire);
        let s2 = state.load(Ordering::Acquire);
        if s2 != s1 {
            let unaffected =
                !not_xmem && fault.is_none() && (s2 & MAPPING_ACTIVE_MASK) == 0 && self.texture.watch_cacheable();
            if !unaffected {
                if not_xmem || !self.texture.watch_cacheable() {
                    self.texture.clear_cached(contents);
                }
                self.retry_sequential.store(true, Ordering::Release);
                return;
            }
        }
        for level in unmapped {
            contents.previous[level] = None;
        }
        let had_changes = !local_changes.is_empty();
        changes.extend(local_changes);
        if let Some(level) = fault {
            contents.faulted = true;
            self.texture.clear_cached(contents);
            self.had_changes.store(had_changes, Ordering::Release);
            self.fallback_from.store(level, Ordering::Release);
            return;
        }
        if !had_changes {
            self.settled.store(true, Ordering::Release);
        }
    }

    /// Completes any stale-cache retry or mip range that faulted during parallel
    /// in-place digesting via sequential XMem access on the calling thread.
    pub(super) fn finish_fallback(
        &self,
        changes: &mut Vec<upload::Change>,
        scratch: &mut Scratch,
        spares: &mut upload::ByteSpares,
        gpu: u64,
        tally: &mut Tally,
    ) -> Result<()> {
        if self.retry_sequential.load(Ordering::Acquire) {
            self.texture.check_sequential(changes, scratch, spares, gpu, tally, false)?;
            self.settled.store(true, Ordering::Release);
            return Ok(());
        }
        let start_level = self.fallback_from.load(Ordering::Acquire);
        if start_level == usize::MAX {
            return Ok(());
        }
        let mut contents = lock(&self.texture.contents);
        let found = changes.len();
        let all_read = self.texture.check_fallback_mips(
            &mut contents,
            start_level,
            Count::Faulted,
            changes,
            scratch,
            spares,
            tally,
        )?;
        if all_read && !self.had_changes.load(Ordering::Acquire) && changes.len() == found {
            self.settled.store(true, Ordering::Release);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/guest_read.rs"]
mod tests;
