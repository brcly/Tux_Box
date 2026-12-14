//! GPU page overrides for a translated image. The guest's Map address stays fixed.
use super::super::heap::backing::{self, Unread};
use super::{Digest, Texture, lock, upload};
use crate::commands::page_mapping::TexturePages;
use crate::commands::page_mapping::texture::Source;
use crate::submit_profile::{Step, Tally};
use std::collections::BTreeMap;
use std::ops::{ControlFlow, Range};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::{E_FAIL, ERROR_INVALID_ADDRESS};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
};
use windows::core::{Error, HRESULT, Interface, Result};

const PAGE: u64 = 65536;

/// A write to an overridden page can reach the original backing of another
/// translated image at a different VA, without setting its CPU write watch.
pub(super) static PUBLICATIONS: AtomicU64 = AtomicU64::new(0);

impl Texture {
    pub(crate) fn has_page_table(&self) -> bool {
        self.has_queue_backing() || self.gpu_pages.get().is_some()
    }

    pub(super) fn observe_publications(&self, publications: u64) {
        if self.mapped_publications.load(Ordering::Acquire) != publications {
            self.noted.store(true, Ordering::Release);
            self.stable.store(0, Ordering::Release);
            self.mapped_publications.store(publications, Ordering::Release);
        }
    }

    /// Called under the placement submission lock, before first use or after
    /// all uses of the old mapping, including publication, have completed.
    pub(crate) fn install_pages(&self, pages: TexturePages) {
        let mut active = lock(self.gpu_pages.get_or_init(|| Mutex::new(None)));
        // After the last override is cleared, original unbacked pages must
        // upload zeros; the ordinary first-use path leaves unreadable mips alone.
        if active.is_none() && pages.is_empty() {
            return;
        }
        *active = Some(Arc::new(pages));
        drop(active);
        INSTALLS.fetch_add(1, Ordering::AcqRel);
        let mut contents = lock(&self.contents);
        contents.previous.fill(None);
        contents.published.clear();
        contents.cached = None;
        contents.faulted = false;
        self.cached_xmem.store(false, Ordering::Release);
        self.cached_not_xmem.store(false, Ordering::Release);
        self.stable.store(0, Ordering::Release);
        self.noted.store(true, Ordering::Release);
        self.residency.need_whole();
    }

    pub(super) fn mapped_pages(&self) -> Option<Arc<TexturePages>> {
        lock(self.gpu_pages.get()?).clone()
    }

    /// A physical page may be written through a different guest address.
    /// Compare the actual GPU backing at each use, including within a frame.
    pub(super) fn check_gpu_pages(
        self: &Arc<Self>,
        changes: &mut Vec<upload::Change>,
        spares: &mut upload::ByteSpares,
        tally: &mut Tally,
    ) -> Result<bool> {
        let Some(pages) = self.mapped_pages() else { return Ok(false) };
        let contents = lock(&self.contents);
        for (level, mip) in self.mips.iter().enumerate().skip(self.residency.first() as usize) {
            let size = usize::try_from(mip.source.end - mip.source.start).expect("64-bit usize");
            let mut bytes = spares.take(size)?;
            bytes.resize(size, 0);
            let begin = tally.begin();
            pages.read(self.address + mip.source.start, &mut bytes, read_original)?;
            tally.add(begin, Step::Read, 1, size as u64);
            let begin = tally.begin();
            let digest = Digest::of(&bytes);
            tally.add(begin, Step::Digest, 1, size as u64);
            if contents.previous[level] == Some(digest) {
                spares.put(bytes);
            } else {
                changes.push(upload::Change { texture: self.clone(), level, bytes, digest });
            }
        }
        Ok(true)
    }
}

/// The reservation can have CPU-side holes alongside mapped pages. Resolve
/// original backing one 64 KiB page at a time so only a missing page reads zero.
pub(super) fn read_original(mut address: u64, mut bytes: &mut [u8]) -> Result<()> {
    while !bytes.is_empty() {
        let count = bytes.len().min(usize::try_from(PAGE - address % PAGE).expect("one tile"));
        let (now, rest) = bytes.split_at_mut(count);
        match backing::read_guest(address, now) {
            Ok(()) => {}
            Err(Unread::Xmem(hr)) if hr == HRESULT::from_win32(ERROR_INVALID_ADDRESS.0) => now.fill(0),
            Err(Unread::Xmem(hr)) => return Err(Error::from_hresult(hr)),
            Err(Unread::At(_)) if super::super::heap::unbacked_reservation_page(address & !(PAGE - 1)) => now.fill(0),
            Err(Unread::At(_)) => return Err(Error::from_hresult(E_FAIL)),
        }
        bytes = rest;
        address += count as u64;
    }
    Ok(())
}

/// A host byte range resolved through the GPU page table or the original reservation.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) from: u64,
    pub(super) to: u64,
    pub(super) mapped: bool,
    pub(super) write: bool,
}

/// Moves on when a texture's page overrides are installed (`install_pages`).
static INSTALLS: AtomicU64 = AtomicU64::new(0);

/// What a texture's host byte ranges were resolved from: XMem's physical
/// mapping state, the generation of every page buffer's tiles, the page
/// overrides installed, and whether the texture had a page buffer. While all
/// four stay the same, so do the ranges.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct SpanKey {
    mapping: u64,
    tiles: u64,
    installs: u64,
    queue_mapped: bool,
}

impl SpanKey {
    /// `None` while XMem is changing a mapping, or without its mapping state.
    fn now(queue_mapped: bool) -> Option<Self> {
        let mapping = backing::mapping_state()?.load(Ordering::Acquire);
        (mapping & backing::MAPPING_ACTIVE_MASK == 0).then(|| Self {
            mapping,
            tiles: crate::commands::page_mapping::generations().0,
            installs: INSTALLS.load(Ordering::Acquire),
            queue_mapped,
        })
    }
}

/// A texture's host byte ranges as last resolved, and whether a page had no
/// backing.
#[derive(Default)]
pub(super) struct SpanCache(Mutex<Option<(SpanKey, Vec<(u64, u64)>, bool)>>);

impl SpanCache {
    /// Emit the ranges resolved under `key`, resolving them with `resolve`
    /// only when the last resolution was under another key or none.
    pub(super) fn spans(
        &self,
        key: Option<SpanKey>,
        resolve: impl FnOnce(&mut dyn FnMut(u64, u64)) -> Result<bool>,
        mut emit: impl FnMut(u64, u64),
    ) -> Result<bool> {
        if let Some(key) = key
            && let Some((cached, spans, has_null)) = lock(&self.0).as_ref()
            && *cached == key
        {
            for &(from, to) in spans {
                emit(from, to);
            }
            return Ok(*has_null);
        }
        let mut spans = Vec::new();
        let has_null = resolve(&mut |from, to| {
            spans.push((from, to));
            emit(from, to);
        })?;
        if let Some(key) = key {
            *lock(&self.0) = Some((key, spans, has_null));
        }
        Ok(has_null)
    }
}

/// Each image is visited once. Overlapping pieces of a writable remapped image
/// therefore also catch two guest pages bound to the same PFN inside that image.
pub(super) fn conflicts(spans: &mut [Span]) -> bool {
    scan(spans, false)
}

fn scan(spans: &mut [Span], between_mappings: bool) -> bool {
    spans.sort_unstable_by_key(|span| span.from);
    let mut ends = [[0; 2]; 2];
    for span in spans {
        for (mapped, ends) in ends.iter().enumerate() {
            if between_mappings && (mapped == 1) == span.mapped {
                continue;
            }
            for (write, &end) in ends.iter().enumerate() {
                if end > span.from && (mapped == 1 || span.mapped) && (write == 1 || span.write) {
                    return true;
                }
            }
        }
        let end = &mut ends[usize::from(span.mapped)][usize::from(span.write)];
        *end = (*end).max(span.to);
    }
    false
}

/// Pin the canonical GPU view of each PFN until every range in this batch has
/// been compared. Otherwise the view of a shared section can be unmapped and
/// its host address reused while checking the next image.
fn original_spans(
    mut from: u64,
    end: u64,
    holds: &mut Vec<backing::Hold>,
    mut span: impl FnMut(u64, u64),
) -> Result<bool> {
    let mut has_null = false;
    while from < end {
        let page = from & !(PAGE - 1);
        let next = page.saturating_add(PAGE).min(end);
        if let Some((host, hold)) = backing::gpu_page_identity(page)? {
            let start = host + (from - page);
            span(start, start + (next - from));
            holds.extend(hold);
        } else {
            has_null = true;
        }
        from = next;
    }
    Ok(has_null)
}

/// While a queue waits, a mapping on the signaling queue can be issued later
/// and still precede this draw. Only the byte offset inside a tile is fixed.
pub(super) fn possible_pages(range: Range<u64>, mut emit: impl FnMut(Range<u64>)) {
    let start = range.start % PAGE;
    let length = range.end - range.start;
    if length >= PAGE {
        emit(0..PAGE);
        // A second byte at the same in-page offset can alias the first one.
        if length > PAGE {
            let repeated = (length - PAGE).min(PAGE);
            emit(start..(start + repeated).min(PAGE));
            if start + repeated > PAGE {
                emit(0..start + repeated - PAGE);
            }
        }
    } else {
        emit(start..(start + length).min(PAGE));
        if start + length > PAGE {
            emit(0..start + length - PAGE);
        }
    }
}

/// Buffer accesses' `possible_pages` while bindings may move, joined per
/// access: all of them lie in one page's span, and nearly every buffer covers
/// it whole, so a batch's thousands come to a few spans. Joining buffer spans
/// finds what they do (`joined`).
#[derive(Default)]
pub(super) struct InPage {
    ranges: [Vec<Range<u64>>; 2],
    whole: [bool; 2],
}

impl InPage {
    /// Once the union covers every offset, later accesses of this kind
    /// cannot change the overlap result while bindings move.
    pub(super) fn add(&mut self, range: Range<u64>, write: bool) -> ControlFlow<()> {
        let at = usize::from(write);
        if self.whole[at] {
            return ControlFlow::Break(());
        }
        let (ranges, whole) = (&mut self.ranges[at], &mut self.whole[at]);
        possible_pages(range, |r| {
            if r == (0..PAGE) {
                *whole = true;
            } else {
                ranges.push(r);
            }
        });
        if ranges.len() >= 256 {
            let kept = joined(ranges.drain(..).map(|r| (r, write)).collect());
            if kept.len() == 1 && kept[0].0 == (0..PAGE) {
                *whole = true;
            } else {
                ranges.extend(kept.into_iter().map(|(r, _)| r));
            }
        }
        if *whole {
            ranges.clear();
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    /// The joined spans, reads first.
    pub(super) fn spans(self, mut emit: impl FnMut(Range<u64>, bool)) {
        for (at, ranges) in self.ranges.into_iter().enumerate() {
            let write = at == 1;
            if self.whole[at] {
                emit(0..PAGE, write);
                continue;
            }
            for (range, _) in joined(ranges.into_iter().map(|r| (r, write)).collect()) {
                emit(range, write);
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Overlap {
    Independent,
    QueueBacked,
    FixedOrMirroredBuffer,
}

/// Separate native images cannot observe a store through a PFN alias until
/// publication. A native image also retains stores to a null tile until refresh.
pub(super) fn conflicts_in_batch(
    device: &super::Device,
    reads: &[Arc<Texture>],
    writes: &[Arc<Texture>],
    roots: &crate::device::shader_buffers::ShaderBuffers,
    heaps: [&[Range<usize>]; 3],
    guest_gate_open: bool,
) -> Result<Overlap> {
    conflicts_with(device, reads, writes, roots, heaps, guest_gate_open, true)
}

/// `cache`: reuse each texture's ranges resolved under the same `SpanKey`.
/// When that key moves on during the check, the ranges are resolved again.
fn conflicts_with(
    device: &super::Device,
    reads: &[Arc<Texture>],
    writes: &[Arc<Texture>],
    roots: &crate::device::shader_buffers::ShaderBuffers,
    heaps: [&[Range<usize>]; 3],
    guest_gate_open: bool,
    cache: bool,
) -> Result<Overlap> {
    let is_mapped = |texture: &Texture| texture.has_queue_backing() || texture.mapped_pages().is_some();
    if !reads.iter().chain(writes).any(|texture| is_mapped(texture)) {
        return Ok(Overlap::Independent);
    }
    let buffers = roots.resolved(&device.state.imported_views, heaps);
    if writes.is_empty() && !buffers.can_write() {
        return Ok(Overlap::Independent);
    }
    let stable = !device.state.gpu_mappings.bindings_pending() && guest_gate_open;
    let key = (stable && cache).then(|| SpanKey::now(false)).flatten();
    let mut uses = BTreeMap::new();
    for (textures, write) in [(reads, false), (writes, true)] {
        for texture in textures {
            let (_, read, written) = uses.entry(texture.native.as_raw()).or_insert((texture, false, false));
            *read |= !write;
            *written |= write;
        }
    }
    let mut spans = Vec::new();
    let mut holds = Vec::new();
    for (_, (texture, read, write)) in uses {
        let mapped = is_mapped(texture);
        let mut span = |from, to| spans.push(Span { from, to, mapped, write });
        let range = texture.range();
        let has_null = if stable {
            let key = key.map(|key| SpanKey { queue_mapped: texture.has_queue_backing(), ..key });
            texture.spans.spans(key, |span| host_spans(texture, range.clone(), &mut holds, span), span)?
        } else {
            possible_pages(range.clone(), |r| span(r.start, r.end));
            mapped
        };
        let read_modify_write = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // The console drops stores to an unmapped page and reads it as zeros,
        // as the null tiles of the page buffer do; the native image alone can
        // keep such a store until its next refresh. Refusing the batch instead
        // dropped every later one on the queue, mid-load.
        if has_null && write && (read || (texture.flags() & read_modify_write).0 != 0) {
            static NULL_PAGE: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&NULL_PAGE, || {
                format!(
                    "read/write access to translated texture at {:#x} with a possible null GPU page; \
                     stores there stay in its image until the next refresh",
                    texture.address
                )
            });
        }
    }
    if key.is_some() && SpanKey::now(false) != key {
        return conflicts_with(device, reads, writes, roots, heaps, guest_gate_open, false);
    }
    let image_spans = spans.len();
    let mut sparse_spans = Vec::new();
    let mut originals = Vec::new();
    let (mut moving, mut moving_sparse) = (InPage::default(), InPage::default());
    device.state.shader_imports.visit(
        &buffers,
        |range, write| {
            if stable {
                originals.push((range, write));
                Ok(ControlFlow::Continue(()))
            } else {
                Ok(moving.add(range, write))
            }
        },
        |mapping, offsets, write| {
            if stable {
                mapping.physical_ranges(offsets, |r| {
                    sparse_spans.push(Span { from: r.start, to: r.end, mapped: false, write });
                })?;
                Ok(ControlFlow::Continue(()))
            } else {
                Ok(moving_sparse.add(offsets, write))
            }
        },
    )?;
    moving.spans(|r, write| spans.push(Span { from: r.start, to: r.end, mapped: false, write }));
    moving_sparse.spans(|r, write| sparse_spans.push(Span { from: r.start, to: r.end, mapped: false, write }));
    let originals = joined(originals);
    for (range, write) in originals {
        original_spans(range.start, range.end, &mut holds, |from, to| {
            spans.push(Span { from, to, mapped: false, write });
        })?;
    }
    Ok(classify(spans, image_spans, sparse_spans))
}

/// `ranges` with those of one access that overlap or touch joined, and the
/// empty ones left out. Buffer spans never conflict with each other
/// (`scan`), and each page resolves on its own (`original_spans`), so the
/// union of a batch's buffer ranges finds what they do, with one lookup a page
/// rather than one a page of each range.
fn joined(mut ranges: Vec<(Range<u64>, bool)>) -> Vec<(Range<u64>, bool)> {
    ranges.sort_unstable_by_key(|(range, write)| (*write, range.start));
    let mut joined: Vec<(Range<u64>, bool)> = Vec::with_capacity(ranges.len());
    for (range, write) in ranges.into_iter().filter(|(range, _)| !range.is_empty()) {
        match joined.last_mut() {
            Some((last, last_write)) if *last_write == write && range.start <= last.end => {
                last.end = last.end.max(range.end);
            }
            _ => joined.push((range, write)),
        }
    }
    joined
}

/// The host byte ranges behind a texture's guest `range`, and whether a page
/// has no backing.
fn host_spans(
    texture: &Texture,
    range: Range<u64>,
    holds: &mut Vec<backing::Hold>,
    span: &mut dyn FnMut(u64, u64),
) -> Result<bool> {
    if let Some(mapping) = texture.queue_mapping() {
        let offset = texture.queue_offset() + range.start % PAGE;
        return mapping.physical_ranges(offset..offset + texture.size, |r| span(r.start, r.end));
    }
    let Some(pages) = texture.mapped_pages() else {
        // A page without backing here is the title's own hole, not a null tile.
        return original_spans(range.start, range.end, holds, span).map(|_| false);
    };
    let mut has_null = false;
    let size = usize::try_from(texture.size).expect("64-bit usize");
    pages.visit(range.start, size, |source, bytes| {
        match source {
            Source::Mapped(tile, off) => {
                let start = tile.host_address() + off;
                span(start, start + bytes.len() as u64);
            }
            Source::Original(start) => {
                has_null |= original_spans(start, start + bytes.len() as u64, holds, &mut *span)?;
            }
            Source::Null => has_null = true,
        }
        Ok(())
    })?;
    Ok(has_null)
}

fn classify(mut spans: Vec<Span>, image_spans: usize, sparse_spans: Vec<Span>) -> Overlap {
    // An upload mirror is captured on the CPU before the lists run. A GPU
    // scatter can feed a later sparse buffer, but it cannot update that mirror.
    if spans.len() != image_spans && scan(&mut spans, true) {
        return Overlap::FixedOrMirroredBuffer;
    }
    spans.extend(sparse_spans);
    if conflicts(&mut spans) { Overlap::QueueBacked } else { Overlap::Independent }
}

#[cfg(test)]
#[path = "../../tests/device/placement/physical_overlap.rs"]
mod tests;
