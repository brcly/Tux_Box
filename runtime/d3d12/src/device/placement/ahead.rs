//! Queue-backed textures whose image is newer than their pages.
//!
//! A batch that may write a queue-backed texture used to copy the image back
//! into its pages (the scatter) at its end, so that anything reading those
//! pages saw the GPU's bytes. In ProjectScarlett's world that took 40–50% of
//! the direct queue, and the texture then read its own pages back at its
//! next batch. Runs 79–82 measured who reads such pages before the texture
//! is written again: the texture itself (~100,000 gathers per run), another
//! image over the same physical pages after a remap (after ~20% of writes),
//! buffers never, and the CPU never.
//!
//! With `TUXBOX_DEFER_SCATTER=1` a written texture is noted here instead, as
//! the owner of the host pages under it, and stays alive. It is published
//! (its scatter recorded) only when something else needs those pages:
//!
//! - a batch gathers another image over one of them, or the texture after
//!   its pages changed (`plan`);
//! - a live import of title memory overlaps it (`plan`), checked when the
//!   texture is written and against each import noted since the last plan;
//! - nothing but this registry holds it any more (`plan`);
//! - a page-table update is about to change the pages under it
//!   (`overlapping`, then `plan`'s `force`).
//!
//! While its pages are all its own and still under it, its gather is
//! skipped: the image is the current copy.
//!
//! Ownership is by byte, not by page: small images share 64 KiB pages, and
//! by page each write of one took the shared page from the others, which then
//! were published and gathered again on every read (run 480: the 4096x1 and
//! 80x45 targets compute writes and the direct queue reads).
use super::queue_copies::Footprint;
use super::{QueueAccess, Texture, queue_use};
use crate::device::Device;
use crate::submit_profile::Tally;
use core::ops::Range;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::{Arc, LazyLock, Mutex};

/// Whether written queue-backed textures defer their scatter:
/// `TUXBOX_DEFER_SCATTER=1`, or `check` to also guard CPU views and log.
pub(super) fn enabled() -> bool {
    *MODE != Mode::Off
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Check,
}

static MODE: LazyLock<Mode> = LazyLock::new(|| match std::env::var("TUXBOX_DEFER_SCATTER").as_deref() {
    Ok("1") => Mode::On,
    Ok("check") => Mode::Check,
    _ => Mode::Off,
});

/// The check mode's view of the CPU: XMem guards the CPU views of pages a
/// texture is ahead of, and counts touches. A touch still reads the old
/// bytes; the log says so.
mod check {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    type Range2 = unsafe extern "system" fn(u64, u64);
    type Counts = unsafe extern "system" fn(*mut [u64; 4]);

    static EXPORTS: LazyLock<Option<(Range2, Range2, Counts)>> = LazyLock::new(|| {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        use windows::core::{s, w};
        // SAFETY: the names match XMem's exports and their signatures.
        unsafe {
            let module = GetModuleHandleW(w!("xmem.dll")).ok()?;
            let guard = GetProcAddress(module, s!("TuxBoxGuardCpuViews"))?;
            let unguard = GetProcAddress(module, s!("TuxBoxUnguardCpuViews"))?;
            let counts = GetProcAddress(module, s!("TuxBoxCpuGuardCounts"))?;
            type Symbol = unsafe extern "system" fn() -> isize;
            Some((
                core::mem::transmute::<Symbol, Range2>(guard),
                core::mem::transmute::<Symbol, Range2>(unguard),
                core::mem::transmute::<Symbol, Counts>(counts),
            ))
        }
    });
    /// Owners published after their pages moved under them, which the
    /// page-table hook should have published first.
    pub(super) static MOVED: AtomicU64 = AtomicU64::new(0);
    /// Publications for a read, a page-table update, an import, and orphans.
    pub(super) static WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    fn runs(pages: &[Option<u64>], visit: impl Fn(u64, u64)) {
        for &page in pages.iter().flatten() {
            visit(page, 65536);
        }
    }

    /// The pages under the texture's own address, which can be other pages
    /// than the GPU's, and the GPU's host pages.
    pub(super) fn guard(own: &core::ops::Range<u64>, pages: &[Option<u64>]) {
        let Some((guard, ..)) = *EXPORTS else { return };
        // SAFETY: the export takes an address range.
        unsafe { guard(own.start, own.end - own.start) };
        // SAFETY: as above.
        runs(pages, |at, bytes| unsafe { guard(at, bytes) });
    }

    pub(super) fn unguard(own: &core::ops::Range<u64>, pages: &[Option<u64>]) {
        let Some((_, unguard, _)) = *EXPORTS else { return };
        // SAFETY: the export takes an address range.
        unsafe { unguard(own.start, own.end - own.start) };
        // SAFETY: as above.
        runs(pages, |at, bytes| unsafe { unguard(at, bytes) });
    }

    pub(super) fn log(owners: usize) {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| at.elapsed().as_secs() < 5) {
            return;
        }
        *last = Some(Instant::now());
        let mut c = [0u64; 4];
        if let Some((.., counts)) = *EXPORTS {
            // SAFETY: four writable u64s.
            unsafe { counts(&mut c) };
        }
        let moved = MOVED.swap(0, Ordering::Relaxed);
        let why: [u64; 4] = core::array::from_fn(|i| WHY[i].swap(0, Ordering::Relaxed));
        crate::diagnostics::log(&format!(
            "deferred scatter check: {owners} ahead, {} tokens guarded, {} held views open, {} CPU touches of stale pages (last {:#x}), {moved} published after their pages moved; published for reads {}, remaps {}, imports {}, orphans {}{}",
            c[0],
            c[1],
            c[2],
            c[3],
            why[0],
            why[1],
            why[2],
            why[3],
            if EXPORTS.is_none() { " (XMem has no CPU guard)" } else { "" }
        ));
    }
}

struct Owner {
    texture: Arc<Texture>,
    /// The host page under each of the texture's pages when it was written;
    /// `None` for a null tile.
    pages: Vec<Option<u64>>,
    /// Publication order: where two owners claim a page, the later one's
    /// bytes must land last, as the scatters of one batch do.
    order: u64,
    /// A live import overlapped it when it was written.
    imported: bool,
}

/// Textures and host pages by address: a plan looks every read up.
type ByAddress = BuildHasherDefault<super::read_residency::AddressHasher>;
/// Textures by `key`.
pub(super) type Keys = HashSet<usize, ByAddress>;

#[derive(Default)]
struct State {
    owners: HashMap<usize, Owner, ByAddress>,
    /// Host page -> the owners whose bytes it should hold, and which bytes.
    pages: HashMap<u64, Vec<(usize, Range<u64>)>, ByAddress>,
    next: u64,
    /// How many imports the last plan had seen noted (`imports_since`).
    imports_seen: u64,
}

#[derive(Default)]
pub(crate) struct Ahead(Mutex<State>);

/// What a batch does about the textures ahead of their pages.
#[derive(Default)]
pub(super) struct Plan {
    /// Textures to publish before the batch gathers, in publication order.
    /// They are no longer ahead.
    pub(super) publish: Vec<Arc<Texture>>,
    /// Reads whose image is the current copy of their pages (by `key`).
    pub(super) current: Keys,
}

pub(super) fn key(texture: &Arc<Texture>) -> usize {
    Arc::as_ptr(texture).addr()
}

impl State {
    fn current(&self, me: usize, hosts: &[Option<u64>]) -> bool {
        self.owners.get(&me).is_some_and(|owner| {
            owner.pages == hosts
                && Footprint::of(&owner.texture, hosts).spans().all(|(page, span)| {
                    page.is_none_or(|page| {
                        self.pages.get(&page).is_some_and(|claims| claims.contains(&(me, span.clone())))
                    })
                })
        })
    }

    /// Adds the owners of a byte of `image` to `found`.
    fn owners_over(&self, image: Footprint<'_>, found: &mut Keys) {
        for (page, span) in image.spans() {
            let Some(claims) = page.and_then(|page| self.pages.get(&page)) else { continue };
            found.extend(
                claims
                    .iter()
                    .filter(|(_, claim)| claim.start < span.end && span.start < claim.end)
                    .map(|(owner, _)| *owner),
            );
        }
    }

    /// Takes the owners `keys` names, in publication order.
    fn take(&mut self, keys: Keys) -> Vec<Arc<Texture>> {
        let mut found: Vec<Owner> = keys.iter().filter_map(|k| self.owners.remove(k)).collect();
        found.sort_by_key(|owner| owner.order);
        for owner in &found {
            if *MODE == Mode::Check {
                check::unguard(&owner.texture.range(), &owner.pages);
            }
            let me = key(&owner.texture);
            for page in owner.pages.iter().flatten() {
                if let Some(claims) = self.pages.get_mut(page) {
                    claims.retain(|(owner, _)| *owner != me);
                    if claims.is_empty() {
                        self.pages.remove(page);
                    }
                }
            }
        }
        found.into_iter().map(|owner| owner.texture).collect()
    }
}

impl Ahead {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `written`, in scatter order, now hold newer bytes than the pages
    /// under them, which `hosts` gives.
    pub(super) fn mark(
        &self,
        written: &[Arc<Texture>],
        imported: impl Fn(&Range<u64>) -> bool,
        hosts: impl Fn(&Texture, &mut Vec<Option<u64>>) -> Option<()>,
    ) {
        let mut state = self.state();
        let mut seen = None;
        for texture in written {
            let mut pages = Vec::new();
            let Some(()) = hosts(texture, &mut pages) else { continue };
            // Shared tiles a texture writes hold their pages' newest bytes;
            // those of pages another texture writes no longer do.
            if let Some(pieces) = texture.residency.shared_backing() {
                super::shared_tiles::filled(&pieces, *seen.get_or_insert_with(super::gpu_writes::begin));
            } else {
                super::shared_tiles::written_elsewhere(&pages);
            }
            let me = key(texture);
            // Its bytes are its own now: another owner of one of them loses
            // that page's claim, and is no longer current.
            for (page, span) in Footprint::of(texture, &pages).spans() {
                let Some(page) = page else { continue };
                let claims = state.pages.entry(page).or_default();
                claims.retain(|(owner, claim)| *owner != me && (claim.end <= span.start || span.end <= claim.start));
                claims.push((me, span));
            }
            if *MODE == Mode::Check && state.owners.get(&me).is_none_or(|owner| owner.pages != pages) {
                check::guard(&texture.range(), &pages);
            }
            state.next += 1;
            let order = state.next;
            let imported = imported(&texture.range());
            state.owners.insert(me, Owner { texture: texture.clone(), pages, order, imported });
        }
    }

    /// Before a batch over `reads`: publish every owner of a page a read
    /// gathers from, unless the read is that owner and still current; every
    /// owner in `force`; every owner a live import of title memory overlaps
    /// (`imported`); and every owner nothing else holds any more.
    pub(super) fn plan(
        &self,
        reads: &[Arc<Texture>],
        force: &[Arc<Texture>],
        new_imports: impl FnOnce(u64) -> (Vec<Range<u64>>, u64),
        hosts: impl Fn(&Texture, &mut Vec<Option<u64>>) -> Option<()>,
    ) -> Plan {
        let mut state = self.state();
        let mut plan = Plan::default();
        // Owners met the older imports when they were written (`mark`).
        let (imports, seen) = new_imports(state.imports_seen);
        state.imports_seen = seen;
        if *MODE == Mode::Check {
            check::log(state.owners.len());
        }
        // A read whose shared tiles hold its pages' newest bytes is their
        // current copy, whoever wrote them: an alias over the same pages wrote
        // the same memory (`shared_tiles`).
        plan.current.reserve(reads.len());
        for read in reads {
            if super::shared_tiles::current(read) {
                plan.current.insert(key(read));
            }
        }
        if state.owners.is_empty() {
            return plan;
        }
        let mut keys = Keys::with_capacity_and_hasher(state.owners.len().min(reads.len()), ByAddress::default());
        // Resolve every read against the current mapping, reusing only the
        // allocation. Unlike mark, the plan doesn't retain these page lists.
        let mut scratch = Vec::new();
        for read in reads {
            let me = key(read);
            if plan.current.contains(&me) {
                continue;
            }
            scratch.clear();
            let pages = hosts(read, &mut scratch).map_or(&[][..], |()| scratch.as_slice());
            if state.current(me, pages) {
                plan.current.insert(me);
                continue;
            }
            if let Some(owner) = state.owners.get(&me) {
                if *MODE == Mode::Check && owner.pages != pages {
                    check::MOVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                keys.insert(me);
            }
            state.owners_over(Footprint::of(read, pages), &mut keys);
        }
        // A read that is current stays ahead, whoever else claimed its pages
        // before it.
        keys.retain(|k| !plan.current.contains(k));
        let counting = *MODE == Mode::Check;
        let count = |why: usize, n: usize| {
            if counting {
                check::WHY[why].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            }
        };
        count(0, keys.len());
        let forced: Vec<usize> = force.iter().map(key).filter(|k| !keys.contains(k)).collect();
        count(1, forced.len());
        keys.extend(forced);
        let mut due = |orphan: bool| {
            let found: Vec<usize> = state
                .owners
                .iter()
                .filter(|(k, owner)| {
                    !keys.contains(*k)
                        && if orphan {
                            Arc::strong_count(&owner.texture) == 1
                        } else {
                            let own = owner.texture.range();
                            owner.imported || imports.iter().any(|r| r.start < own.end && own.start < r.end)
                        }
                })
                .map(|(k, _)| *k)
                .collect();
            count(if orphan { 3 } else { 2 }, found.len());
            keys.extend(found);
        };
        due(false);
        due(true);
        plan.publish = state.take(keys);
        plan
    }

    /// Owners whose guest range overlaps one of `ranges`.
    pub(super) fn overlapping(&self, ranges: &[Range<u64>]) -> Vec<Arc<Texture>> {
        let state = self.state();
        state
            .owners
            .values()
            .filter(|owner| {
                let own = owner.texture.range();
                ranges.iter().any(|range| own.start < range.end && range.start < own.end)
            })
            .map(|owner| owner.texture.clone())
            .collect()
    }

    /// `textures` had their scatter recorded with their batch.
    pub(super) fn published(&self, textures: &[Arc<Texture>]) {
        let mut state = self.state();
        let keys = textures.iter().map(key).filter(|k| state.owners.contains_key(k)).collect();
        state.take(keys);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.state().owners.is_empty()
    }
}

/// Before a page-table update over `ranges` on `queue`: textures ahead of
/// pages under those addresses land first, on the same queue, while the
/// pages are still theirs. The update's own fence orders later readers.
pub(crate) fn publish_before_remap(
    device: &Device,
    queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    access: &QueueAccess,
    ranges: &[Range<u64>],
) -> windows::core::Result<()> {
    let memory = &device.state.placements.memory;
    if !enabled() || memory.ahead.is_empty() {
        return Ok(());
    }
    let force = memory.ahead.overlapping(ranges);
    if force.is_empty() {
        return Ok(());
    }
    let batch = queue_use::Batch::new(&[], &[], |_| false, Default::default());
    let bindings = device.state.gpu_mappings.pending_bindings();
    batch.execute(&device.native, queue, access, memory, &[], &bindings, &force, &mut Tally::default(), |_, _| Ok(()))
}

#[cfg(test)]
#[path = "../../tests/device/placement/ahead.rs"]
mod tests;
