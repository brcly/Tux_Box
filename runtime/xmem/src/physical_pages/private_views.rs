//! Private anonymous placeholder mappings and slot lifecycle for XMem physical
//! pages with one canonical `MEM_PRIVATE` backing.
use super::backing::{DeferredKind, PageBacking};
pub(super) use super::private_alias_veh::ensure_secondary_alias_veh;
use super::{PAGE, Pool, PrivateSpan, shared_pages};
use core::ptr;
use std::collections::HashSet;
use windows_sys::Win32::Foundation::{
    ERROR_BUSY, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
};
use windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA;
use windows_sys::Win32::System::Memory::{MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE};

/// Aligned placeholder chunk reserved per `PrivateSpan` (4 MiB = 64 pages)
/// so individual 64 KiB mappings share one OS allocation and write-watch VMA.
const PRIVATE_SPAN_CHUNK: usize = 64 * PAGE;

#[derive(Clone, Copy)]
enum SlotRole {
    GpuAlias,
    Canonical,
    Upgrade(usize),
    SecondaryAlias,
}

impl Pool {
    /// Change the protection of these pages, one OS call per run of adjacent pages. A run stops at the
    /// end of its private span: each span is its own OS allocation, and `VirtualProtect` refuses a range
    /// that crosses two.
    fn protect_runs(&self, pages: &mut [usize], protect: u32) -> Result<(), u32> {
        if pages.is_empty() {
            return Ok(());
        }
        pages.sort_unstable();
        let span_of = |va: usize| self.private_span(va).map(|(lo, _)| lo);
        let mut run_lo = pages[0];
        let mut run_len = PAGE;
        let mut run_span = span_of(run_lo);
        for &va in &pages[1..] {
            let span = span_of(va);
            if va == run_lo + run_len && span == run_span {
                run_len += PAGE;
            } else {
                shared_pages::protect_private_range(run_lo, run_len, protect)?;
                run_lo = va;
                run_len = PAGE;
                run_span = span;
            }
        }
        shared_pages::protect_private_range(run_lo, run_len, protect)
    }

    fn private_span_bounds(&self, start: usize, end: usize, info: &MEMORY_BASIC_INFORMATION) -> (usize, usize) {
        let region_lo = info.BaseAddress.addr();
        let region_hi = region_lo + info.RegionSize;
        let aligned_lo = (start & !(PRIVATE_SPAN_CHUNK - 1)).max(region_lo);
        let aligned_hi = end.checked_next_multiple_of(PRIVATE_SPAN_CHUNK).map_or(region_hi, |hi| hi.min(region_hi));
        if aligned_lo < aligned_hi
            && self.private_views.range(aligned_lo..aligned_hi).next().is_none()
            && self.views.range(aligned_lo..aligned_hi).next().is_none()
            && self.private_views.range(..=aligned_lo).next_back().is_none_or(|(_, s)| s.end <= aligned_lo)
            && self.views.range(..=aligned_lo).next_back().is_none_or(|(_, &hi)| hi <= aligned_lo)
            && !self.deferred_unmaps.keys().any(|&va| va >= aligned_lo && va < aligned_hi)
        {
            (aligned_lo, aligned_hi)
        } else {
            (start, end)
        }
    }

    fn allocate_private_span_and_commit(
        chunk_lo: usize,
        chunk_bytes: usize,
        start: usize,
        bytes: usize,
        protect: u32,
        watch: bool,
    ) -> Result<bool, u32> {
        if chunk_lo == start && chunk_bytes == bytes {
            return shared_pages::map_private_range_protect(start, bytes, protect, watch);
        }
        let watched = shared_pages::reserve_private_range(chunk_lo, chunk_bytes, watch)?;
        if let Err(e) = shared_pages::commit_private_range_protect(start, bytes, protect) {
            let _ = shared_pages::unmap_private_range(chunk_lo, chunk_bytes);
            return Err(e);
        }
        Ok(watched)
    }

    /// Copy the token's current bytes into `dst`, from its backing, its saved
    /// copy or its section; a page with none of those is zeroed if asked.
    ///
    /// # Safety
    ///
    /// `dst` must be writable for `PAGE` bytes and must not overlap the
    /// page's backing or saved copy.
    pub(super) unsafe fn populate_page_bytes(&self, token: u64, dst: *mut u8, zero_if_empty: bool) -> Result<(), u32> {
        let page = &self.pages[&token];
        match &page.backing {
            PageBacking::PrivateView(src) => {
                // SAFETY: `src` is the canonical `PAGE_READWRITE` 64 KiB page.
                unsafe { ptr::copy_nonoverlapping(*src as *const u8, dst, PAGE) };
                Ok(())
            }
            PageBacking::PrivateArena { arena, offset } => {
                // SAFETY: the arena slot is committed read-write while the backing holds its `Arc` (the pool
                // invariants); `dst` is writable for `PAGE` bytes and does not overlap it (`# Safety`).
                unsafe { ptr::copy_nonoverlapping((arena.base() + *offset) as *const u8, dst, PAGE) };
                Ok(())
            }
            PageBacking::SharedSection => {
                // The page's bytes may be in a GPU copy, its home or not: they
                // come into the section first, as for a new view.
                super::vram_guard::view_added(token);
                // SAFETY: `dst` is writable for `PAGE` bytes (`# Safety`), and a section-backed page was mapped
                // through `map_range`, which commits it whole in the section.
                unsafe { page.section.read_into(page.offset, dst) }
            }
            PageBacking::Unbacked => {
                if !page.saved.is_empty() {
                    // SAFETY: `saved` holds `PAGE` bytes (the pool invariants); `dst` is writable for `PAGE`
                    // bytes and does not overlap it (`# Safety`).
                    unsafe { ptr::copy_nonoverlapping(page.saved.as_ptr(), dst, PAGE) };
                    Ok(())
                } else if page.has_section_data {
                    // SAFETY: `dst` is writable for `PAGE` bytes (`# Safety`), and the page has section data,
                    // which `read_into` needs committed (see its `# Safety` for the reserved-section
                    // exception).
                    unsafe { page.section.read_into(page.offset, dst) }
                } else {
                    if zero_if_empty {
                        // SAFETY: `dst` is writable for `PAGE` bytes (`# Safety`).
                        unsafe { ptr::write_bytes(dst, 0, PAGE) };
                    }
                    Ok(())
                }
            }
        }
    }

    fn classify_private_slot(&self, at: usize, token: u64, gpu_alias: bool) -> SlotRole {
        if gpu_alias {
            return SlotRole::GpuAlias;
        }
        let is_cpu = self.is_cpu_aperture(at);
        let at_held = self.has_hold(at, at + PAGE);
        let page = &self.pages[&token];
        match &page.backing {
            PageBacking::Unbacked => SlotRole::Canonical,
            PageBacking::PrivateArena { arena, offset }
                if !self.arena_page_has_hold(arena.base() + *offset) || at_held =>
            {
                SlotRole::Canonical
            }
            PageBacking::PrivateView(old_va)
                if (is_cpu && !page.backing_is_cpu) || (at_held && !self.has_hold(*old_va, *old_va + PAGE)) =>
            {
                SlotRole::Upgrade(*old_va)
            }
            PageBacking::PrivateView(_) | PageBacking::PrivateArena { .. } => SlotRole::SecondaryAlias,
            PageBacking::SharedSection => unreachable!("shared section handled separately"),
        }
    }

    pub(super) fn demote_readonly_secondary_aliases(&mut self, token: u64, keep1: Option<usize>, keep2: Option<usize>) {
        if self.readonly_secondary_aliases.is_empty() {
            return;
        }
        let stale: Vec<usize> = self
            .readonly_secondary_aliases
            .iter()
            .copied()
            .filter(|&va| Some(va) != keep1 && Some(va) != keep2 && self.mappings.get(&va) == Some(&token))
            .collect();
        for va in stale {
            self.readonly_secondary_aliases.remove(&va);
            let _ = shared_pages::protect_private_range(va, PAGE, PAGE_NOACCESS);
        }
    }

    pub(super) fn clear_page_mapping(&mut self, at: usize, save_bytes: bool) {
        self.secondary_aliases.remove(&at);
        self.readonly_secondary_aliases.remove(&at);
        let Some(token) = self.clear_mapping(at) else {
            return;
        };
        let was_gpu = self.gpu_aliases.remove(&at);
        let mut clear_readonly = false;
        {
            let page = self.pages.get_mut(&token).expect("mapping owns a live page");
            if matches!(page.backing, PageBacking::PrivateView(view_va) if view_va == at) {
                if save_bytes {
                    let mut saved = Vec::new();
                    if saved.try_reserve_exact(PAGE).is_ok() {
                        // SAFETY: `at` is this page's private view, mapped and readable for `PAGE`
                        // bytes until it is released below.
                        saved.extend_from_slice(unsafe { core::slice::from_raw_parts(at as *const u8, PAGE) });
                        page.saved = saved;
                    }
                }
                page.backing = PageBacking::Unbacked;
                page.backing_is_cpu = false;
                clear_readonly = true;
            }
            page.aliases -= 1;
            if !was_gpu {
                page.cpu_views -= 1;
            }
            if page.aliases == 0
                && page.tile_view.strong_count() == 0
                && !super::sections_only()
                && page.has_section_data
                && matches!(page.backing, PageBacking::SharedSection)
            {
                page.backing = PageBacking::Unbacked;
                page.backing_is_cpu = false;
            }
        }
        if clear_readonly {
            self.demote_readonly_secondary_aliases(token, None, None);
        }
        self.touch(token);
    }

    pub(super) fn detach_private_slot(&mut self, at: usize, release_slot_from_aperture: bool) -> Result<(), u32> {
        let Some((lo, span)) = self.private_span(at) else {
            return Err(ERROR_INVALID_ADDRESS);
        };
        if self.has_hold(lo, span.end) || (lo..span.end).step_by(PAGE).any(|va| self.deferred_unmaps.contains_key(&va))
        {
            return Err(ERROR_BUSY);
        }
        let base_and_extent = self.aperture(lo);
        let mut live_runs = self.collect_live_runs(lo, at);
        live_runs.extend(self.collect_live_runs(at + PAGE, span.end));
        let mut snapshots = Vec::new();
        for &(r_lo, r_hi) in &live_runs {
            let sub_len = r_hi - r_lo;
            let mut buf = Vec::new();
            buf.try_reserve_exact(sub_len).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            buf.resize(sub_len, 0);
            let mut masked = Vec::new();
            for (i, va) in (r_lo..r_hi).step_by(PAGE).enumerate() {
                if self.secondary_aliases.contains(&va) {
                    self.readonly_secondary_aliases.remove(&va);
                    masked.push(va);
                } else {
                    // SAFETY: `va` is a live page of this span and not a secondary alias, so committed
                    // read-write (the pool invariants); `buf` holds `sub_len` bytes, and page `i` lies inside
                    // them.
                    unsafe { ptr::copy_nonoverlapping(va as *const u8, buf.as_mut_ptr().add(i * PAGE), PAGE) };
                }
            }
            snapshots.push((r_lo, r_hi, buf, masked));
        }
        shared_pages::unmap_private_range(lo, span.end - lo)?;
        self.private_views.remove(&lo);
        let mut restored_pages = 0usize;
        for (sub_lo, sub_hi, buf, mut masked) in snapshots {
            let sub_len = sub_hi - sub_lo;
            shared_pages::isolate_range(sub_lo, sub_len, &shared_pages::region(sub_lo)?)?;
            let watched =
                shared_pages::map_private_range_protect(sub_lo, sub_len, PAGE_READWRITE, super::tracking::enabled())?;
            // SAFETY: `sub_lo..sub_hi` was mapped read-write just above, and `buf` holds its `sub_len` bytes.
            unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), sub_lo as *mut u8, sub_len) };
            // The pages are in a new allocation, whose write watch starts over.
            for va in (sub_lo..sub_hi).step_by(PAGE) {
                if let Some(&token) = self.mappings.get(&va) {
                    self.touch(token);
                }
            }
            self.protect_runs(&mut masked, PAGE_NOACCESS)?;
            let count = sub_len / PAGE;
            self.private_views.insert(sub_lo, PrivateSpan { end: sub_hi, mapped: count, deferred: 0, watched });
            restored_pages += count;
        }
        if let Some((base, extent)) = base_and_extent {
            let total_pages = (span.end - lo) / PAGE;
            let keep = restored_pages + usize::from(!release_slot_from_aperture);
            if total_pages > keep {
                self.release_aperture_pages(base, extent, total_pages - keep);
            }
        }
        Ok(())
    }

    fn apply_slot_role(&mut self, at: usize, token: u64, role: SlotRole, invalidated: &mut Vec<usize>) {
        self.set_mapping(at, token);
        self.mapped_at(at, token);
        match role {
            SlotRole::GpuAlias => {
                self.gpu_aliases.insert(at);
                self.pages.get_mut(&token).expect("validated token").aliases += 1;
            }
            SlotRole::Canonical => {
                let was_arena = matches!(self.pages[&token].backing, PageBacking::PrivateArena { .. });
                let mut prev_vas = Vec::new();
                if let PageBacking::PrivateArena { arena, offset } = &self.pages[&token].backing
                    && self.arena_page_has_hold(arena.base() + *offset)
                {
                    prev_vas =
                        self.mappings.iter().filter(|&(&va, &t)| t == token && va != at).map(|(&va, _)| va).collect();
                    prev_vas.sort_unstable();
                }
                let is_cpu = self.is_cpu_aperture(at);
                let page = self.pages.get_mut(&token).expect("validated token");
                page.aliases += 1;
                page.cpu_views += 1;
                page.backing = PageBacking::PrivateView(at);
                page.backing_is_cpu = is_cpu;
                page.saved = Vec::new();
                self.demote_readonly_secondary_aliases(token, Some(at), None);
                if was_arena {
                    self.touch(token);
                }
                invalidated.extend(prev_vas);
            }
            SlotRole::Upgrade(old_va) => {
                let old_held = self.has_hold(old_va, old_va + PAGE);
                let is_cpu = self.is_cpu_aperture(at);
                let page = self.pages.get_mut(&token).expect("validated token");
                page.aliases += 1;
                page.cpu_views += 1;
                page.backing = PageBacking::PrivateView(at);
                page.backing_is_cpu = is_cpu;
                page.saved = Vec::new();
                self.readonly_secondary_aliases.remove(&old_va);
                if old_held {
                    invalidated.push(old_va);
                } else {
                    self.secondary_aliases.insert(old_va);
                }
                self.demote_readonly_secondary_aliases(token, Some(at), Some(old_va));
                self.touch(token);
            }
            SlotRole::SecondaryAlias => {
                let held = self.has_hold(at, at + PAGE);
                let page = self.pages.get_mut(&token).expect("validated token");
                page.aliases += 1;
                page.cpu_views += 1;
                if held {
                    use std::sync::atomic::{AtomicU32, Ordering};
                    static LOGGED: AtomicU32 = AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                        let msg = format!(
                            "TuxBox xmem: secondary alias {at:#x} left unmasked (both slot and backing held, token={token:#x})\n\0"
                        );
                        // SAFETY: `msg` is nul-terminated and remains live across the call.
                        unsafe { OutputDebugStringA(msg.as_ptr()) };
                    }
                } else {
                    self.secondary_aliases.insert(at);
                }
            }
        }
    }

    pub(super) fn map_private_page(
        &mut self,
        at: usize,
        token: u64,
        gpu_alias: bool,
        invalidated: &mut Vec<usize>,
    ) -> Result<bool, u32> {
        if self.pages.get(&token).ok_or(ERROR_INVALID_PARAMETER)?.mapped {
            return Err(ERROR_BUSY);
        }
        let role = self.classify_private_slot(at, token, gpu_alias);
        let mask_slot = matches!(role, SlotRole::SecondaryAlias) && !self.has_hold(at, at + PAGE);
        let protect = if mask_slot { PAGE_NOACCESS } else { PAGE_READWRITE };
        if let Some((lo, mut span)) = self.private_span(at) {
            if self.mappings.contains_key(&at) {
                return Err(ERROR_INVALID_ADDRESS);
            }
            if matches!(self.deferred_unmaps.get(&at), Some(DeferredKind::PrivatePlaceholder)) {
                shared_pages::protect_private_range(at, PAGE, protect)?;
                if !mask_slot {
                    // SAFETY: `at` is a still-committed deferred slot given `protect` just above, read-write
                    // whenever `!mask_slot`; it is unmapped (checked above), so no backing overlaps it (the
                    // pool invariants).
                    unsafe { self.populate_page_bytes(token, at as *mut u8, true) }?;
                }
                self.deferred_unmaps.remove(&at);
                span.deferred -= 1;
            } else {
                shared_pages::commit_private_range_protect(at, PAGE, protect)?;
                if !mask_slot
                    // SAFETY: `at` was committed above with `protect`, read-write whenever `!mask_slot`; it is
                    // unmapped (checked above), so no backing overlaps it (the pool invariants).
                    && let Err(e) = unsafe { self.populate_page_bytes(token, at as *mut u8, false) }
                {
                    let _ = shared_pages::decommit_private_range(at, PAGE);
                    return Err(e);
                }
            }
            if let SlotRole::Upgrade(old_va) = role
                && !self.has_hold(old_va, old_va + PAGE)
            {
                shared_pages::protect_private_range(old_va, PAGE, PAGE_NOACCESS)?;
                ensure_secondary_alias_veh();
            }
            if mask_slot {
                ensure_secondary_alias_veh();
            }
            span.mapped += 1;
            self.private_views.insert(lo, span);
            self.apply_slot_role(at, token, role, invalidated);
            return Ok(true);
        }
        let existing = self.aperture(at);
        let info = shared_pages::region(at)?;
        if info.State != MEM_RESERVE || info.AllocationProtect != PAGE_NOACCESS {
            return if existing.is_some() { Err(ERROR_INVALID_ADDRESS) } else { Ok(false) };
        }
        let (base, extent) = existing.unwrap_or((
            info.AllocationBase.addr(),
            info.BaseAddress.addr() + info.RegionSize - info.AllocationBase.addr(),
        ));
        let (chunk_lo, chunk_hi) = self.private_span_bounds(at, at + PAGE, &info);
        let chunk_bytes = chunk_hi - chunk_lo;
        if let Err(e) = shared_pages::isolate_range(chunk_lo, chunk_bytes, &info) {
            return if existing.is_some() { Err(e) } else { Ok(false) };
        }
        let watched = match Self::allocate_private_span_and_commit(
            chunk_lo,
            chunk_bytes,
            at,
            PAGE,
            protect,
            super::tracking::enabled(),
        ) {
            Ok(watched) => watched,
            Err(e) => {
                if existing.is_some() {
                    return Err(e);
                }
                if chunk_lo == base && chunk_bytes == extent {
                    return Ok(false);
                }
                shared_pages::coalesce(base, extent)?;
                return Err(e);
            }
        };
        if !mask_slot
            // SAFETY: `at` was committed with `protect`, read-write whenever `!mask_slot`, in the span just
            // allocated, so no backing overlaps it.
            && let Err(e) = unsafe { self.populate_page_bytes(token, at as *mut u8, false) }
        {
            let _ = shared_pages::unmap_private_range(chunk_lo, chunk_bytes);
            if existing.is_none() {
                let _ = shared_pages::coalesce(base, extent);
            }
            return Err(e);
        }
        if let SlotRole::Upgrade(old_va) = role
            && !self.has_hold(old_va, old_va + PAGE)
        {
            shared_pages::protect_private_range(old_va, PAGE, PAGE_NOACCESS)?;
            ensure_secondary_alias_veh();
        }
        if mask_slot {
            ensure_secondary_alias_veh();
        }
        self.private_views.insert(chunk_lo, PrivateSpan { end: chunk_hi, mapped: 1, deferred: 0, watched });
        self.apertures.entry(base).or_insert((extent, 0)).1 += chunk_bytes / PAGE;
        self.apply_slot_role(at, token, role, invalidated);
        Ok(true)
    }

    pub(super) fn map_private_contiguous(
        &mut self,
        start: usize,
        tokens: &[u64],
        gpu_alias: bool,
        invalidated: &mut Vec<usize>,
    ) -> Result<bool, u32> {
        if tokens.len() < 2 {
            return Ok(false);
        }
        let bytes = tokens.len() * PAGE;
        let end = start + bytes;
        let mut seen = HashSet::new();
        seen.try_reserve(tokens.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        let mut roles = Vec::new();
        roles.try_reserve_exact(tokens.len()).map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
        for (i, &token) in tokens.iter().enumerate() {
            let p = &self.pages[&token];
            if p.mapped || matches!(p.backing, PageBacking::SharedSection) || !seen.insert(token) {
                return Ok(false);
            }
            roles.push(self.classify_private_slot(start + i * PAGE, token, gpu_alias));
        }

        // Partition the contiguous mapping at `PRIVATE_SPAN_CHUNK` (4 MiB) boundaries so large
        // reservations do not share one `PrivateSpan` where an unrelated GPU import hold blocks
        // secondary-alias promotion across the whole pool.
        let mut chunks = Vec::new();
        let mut cursor = start;
        let mut tok_lo = 0usize;
        while tok_lo < tokens.len() {
            let chunk_ceil = (cursor & !(PRIVATE_SPAN_CHUNK - 1)).checked_add(PRIVATE_SPAN_CHUNK).unwrap_or(end);
            let c_end = end.min(chunk_ceil);
            let count = (c_end - cursor) / PAGE;
            chunks.push((cursor, c_end, tok_lo, tok_lo + count));
            cursor = c_end;
            tok_lo += count;
        }

        // Preflight every chunk before mutating OS memory or `Pool` state.
        let mut cached_region: Option<MEMORY_BASIC_INFORMATION> = None;
        for &(c_start, c_end, _, _) in &chunks {
            if let Some((_, span)) = self.private_span(c_start) {
                if c_end > span.end || (c_start..c_end).step_by(PAGE).any(|va| self.mappings.contains_key(&va)) {
                    return Ok(false);
                }
            } else {
                if self.private_views.range(c_start..c_end).next().is_some()
                    || (c_start..c_end).step_by(PAGE).any(|va| self.deferred_unmaps.contains_key(&va))
                {
                    return Ok(false);
                }
                let info = match cached_region {
                    Some(info)
                        if c_start >= info.BaseAddress.addr() && c_end <= info.BaseAddress.addr() + info.RegionSize =>
                    {
                        info
                    }
                    _ => {
                        let queried = shared_pages::region(c_start)?;
                        cached_region = Some(queried);
                        queried
                    }
                };
                if info.State != MEM_RESERVE
                    || info.AllocationProtect != PAGE_NOACCESS
                    || c_end > info.BaseAddress.addr() + info.RegionSize
                {
                    return Ok(false);
                }
            }
        }

        enum ChunkUndo {
            ExistingSpan { lo: usize, committed_runs: Vec<(usize, usize)>, deferred_vas: Vec<usize>, count: usize },
            NewSpan { chunk_lo: usize, chunk_bytes: usize, base: usize, extent: usize },
        }

        let rollback = |pool: &mut Pool, undo: Vec<ChunkUndo>| {
            for entry in undo.into_iter().rev() {
                match entry {
                    ChunkUndo::ExistingSpan { committed_runs, .. } => {
                        for (r_lo, r_len) in committed_runs {
                            let _ = shared_pages::decommit_private_range(r_lo, r_len);
                        }
                    }
                    ChunkUndo::NewSpan { chunk_lo, chunk_bytes, base, extent } => {
                        let _ = shared_pages::unmap_private_range(chunk_lo, chunk_bytes);
                        pool.private_views.remove(&chunk_lo);
                        pool.release_aperture_pages(base, extent, chunk_bytes / PAGE);
                    }
                }
            }
        };

        let mut mask_new = Vec::new();
        let mut demote_old = Vec::new();
        let mut chunk_all_secondary = Vec::with_capacity(chunks.len());
        for &(c_start, _, tok_lo, tok_hi) in &chunks {
            let mut all_sec = true;
            for (i, &role) in roles[tok_lo..tok_hi].iter().enumerate() {
                let va = c_start + i * PAGE;
                if let SlotRole::Upgrade(old_va) = role
                    && !self.has_hold(old_va, old_va + PAGE)
                {
                    all_sec = false;
                    demote_old.push(old_va);
                } else if matches!(role, SlotRole::SecondaryAlias) && !self.has_hold(va, va + PAGE) {
                    mask_new.push(va);
                } else {
                    all_sec = false;
                }
            }
            chunk_all_secondary.push(all_sec);
        }
        let needs_veh = !gpu_alias && (!mask_new.is_empty() || !demote_old.is_empty());

        let mut undo: Vec<ChunkUndo> = Vec::new();
        for (&(c_start, c_end, c_tok_lo, c_tok_hi), &all_secondary) in chunks.iter().zip(&chunk_all_secondary) {
            let chunk_tokens = &tokens[c_tok_lo..c_tok_hi];
            let chunk_roles = &roles[c_tok_lo..c_tok_hi];
            let base_protect = if all_secondary { PAGE_NOACCESS } else { PAGE_READWRITE };

            if let Some((lo, _)) = self.private_span(c_start) {
                let mut committed_runs: Vec<(usize, usize)> = Vec::new();
                let mut run_lo: Option<usize> = None;
                let mut deferred_vas = Vec::new();
                let mut populate_deferred = Vec::new();
                for (i, va) in (c_start..c_end).step_by(PAGE).enumerate() {
                    if self.deferred_unmaps.contains_key(&va) {
                        deferred_vas.push(va);
                        if !matches!(chunk_roles[i], SlotRole::SecondaryAlias) || self.has_hold(va, va + PAGE) {
                            populate_deferred.push(va);
                        }
                        if let Some(r_lo) = run_lo.take() {
                            committed_runs.push((r_lo, va - r_lo));
                        }
                    } else {
                        run_lo.get_or_insert(va);
                    }
                }
                if let Some(r_lo) = run_lo {
                    committed_runs.push((r_lo, c_end - r_lo));
                }
                for (done, &(r_lo, r_len)) in committed_runs.iter().enumerate() {
                    if let Err(e) = shared_pages::commit_private_range_protect(r_lo, r_len, base_protect) {
                        for &(p_lo, p_len) in &committed_runs[..done] {
                            let _ = shared_pages::decommit_private_range(p_lo, p_len);
                        }
                        rollback(self, undo);
                        return Err(e);
                    }
                }
                if !populate_deferred.is_empty()
                    && let Err(e) = self.protect_runs(&mut populate_deferred, PAGE_READWRITE)
                {
                    for &(r_lo, r_len) in &committed_runs {
                        let _ = shared_pages::decommit_private_range(r_lo, r_len);
                    }
                    rollback(self, undo);
                    return Err(e);
                }
                if !all_secondary {
                    for (i, &token) in chunk_tokens.iter().enumerate() {
                        let va = c_start + i * PAGE;
                        if matches!(chunk_roles[i], SlotRole::SecondaryAlias) && !self.has_hold(va, va + PAGE) {
                            continue;
                        }
                        let zero = self.deferred_unmaps.contains_key(&va);
                        // SAFETY: `c_start..c_end` was committed or reprotected read-write above; none of it was
                        // mapped (checked in preflight), so no backing overlaps `va` (the pool invariants).
                        if let Err(e) = unsafe { self.populate_page_bytes(token, va as *mut u8, zero) } {
                            for &(r_lo, r_len) in &committed_runs {
                                let _ = shared_pages::decommit_private_range(r_lo, r_len);
                            }
                            rollback(self, undo);
                            return Err(e);
                        }
                    }
                }
                undo.push(ChunkUndo::ExistingSpan { lo, committed_runs, deferred_vas, count: chunk_tokens.len() });
                continue;
            }

            let info = match shared_pages::region(c_start) {
                Ok(info) => info,
                Err(e) => {
                    rollback(self, undo);
                    return Err(e);
                }
            };
            let existing = self.aperture(c_start);
            let (base, extent) = existing.unwrap_or((
                info.AllocationBase.addr(),
                info.BaseAddress.addr() + info.RegionSize - info.AllocationBase.addr(),
            ));
            let (chunk_lo, chunk_hi) = self.private_span_bounds(c_start, c_end, &info);
            let chunk_bytes = chunk_hi - chunk_lo;
            let chunk_span_bytes = c_end - c_start;
            if shared_pages::isolate_range(chunk_lo, chunk_bytes, &info).is_err() {
                if undo.is_empty() {
                    return Ok(false);
                }
                rollback(self, undo);
                return Err(ERROR_INVALID_ADDRESS);
            }
            let watched = match Self::allocate_private_span_and_commit(
                chunk_lo,
                chunk_bytes,
                c_start,
                chunk_span_bytes,
                base_protect,
                super::tracking::enabled(),
            ) {
                Ok(watched) => watched,
                Err(e) => {
                    if undo.is_empty() && existing.is_none() && chunk_lo == base && chunk_bytes == extent {
                        return Ok(false);
                    }
                    let coalesce_whole = undo.is_empty() && existing.is_none();
                    rollback(self, undo);
                    if coalesce_whole {
                        shared_pages::coalesce(base, extent)?;
                    }
                    return Err(e);
                }
            };
            if !all_secondary {
                for (i, &token) in chunk_tokens.iter().enumerate() {
                    let va = c_start + i * PAGE;
                    if matches!(chunk_roles[i], SlotRole::SecondaryAlias) && !self.has_hold(va, va + PAGE) {
                        continue;
                    }
                    // SAFETY: `va` was committed read-write in the span just allocated, and no
                    // backing overlaps it (the pool invariants).
                    if let Err(e) = unsafe { self.populate_page_bytes(token, va as *mut u8, false) } {
                        let _ = shared_pages::unmap_private_range(chunk_lo, chunk_bytes);
                        let coalesce_whole = undo.is_empty() && existing.is_none();
                        rollback(self, undo);
                        if coalesce_whole {
                            let _ = shared_pages::coalesce(base, extent);
                        }
                        return Err(e);
                    }
                }
            }
            self.private_views
                .insert(chunk_lo, PrivateSpan { end: chunk_hi, mapped: chunk_tokens.len(), deferred: 0, watched });
            self.apertures.entry(base).or_insert((extent, 0)).1 += chunk_bytes / PAGE;
            undo.push(ChunkUndo::NewSpan { chunk_lo, chunk_bytes, base, extent });
        }

        if let Err(e) = self
            .protect_runs(&mut mask_new, PAGE_NOACCESS)
            .and_then(|()| self.protect_runs(&mut demote_old, PAGE_NOACCESS))
        {
            rollback(self, undo);
            return Err(e);
        }
        if needs_veh {
            ensure_secondary_alias_veh();
        }
        for entry in undo {
            if let ChunkUndo::ExistingSpan { lo, deferred_vas, count, .. } = entry {
                let Some(mut span) = self.private_views.get(&lo).copied() else {
                    continue;
                };
                for &va in &deferred_vas {
                    self.deferred_unmaps.remove(&va);
                }
                span.deferred -= deferred_vas.len();
                span.mapped += count;
                self.private_views.insert(lo, span);
            }
        }
        for (i, &token) in tokens.iter().enumerate() {
            self.apply_slot_role(start + i * PAGE, token, roles[i], invalidated);
        }
        Ok(true)
    }

    pub(super) fn unmap_private_view_range(&mut self, at: usize, bytes: usize, save_bytes: bool) -> Result<bool, u32> {
        let Some((_, first_span)) = self.private_span(at) else {
            return Ok(false);
        };
        let end = at + bytes;
        if end <= first_span.end {
            return self.unmap_single_private_span_range(at, bytes, save_bytes);
        }
        let mut segments = Vec::new();
        let mut cursor = at;
        while cursor < end {
            let Some((_, span)) = self.private_span(cursor) else {
                return Ok(false);
            };
            let seg_end = end.min(span.end);
            segments.push((cursor, seg_end - cursor));
            cursor = seg_end;
        }
        let Some((base, extent)) = self.aperture(at) else {
            return Err(ERROR_INVALID_ADDRESS);
        };
        if end > base + extent || (at..end).step_by(PAGE).any(|va| !self.mappings.contains_key(&va)) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        for (seg_at, seg_bytes) in segments {
            let done = self.unmap_single_private_span_range(seg_at, seg_bytes, save_bytes)?;
            debug_assert!(done);
        }
        Ok(true)
    }

    fn unmap_single_private_span_range(&mut self, at: usize, bytes: usize, save_bytes: bool) -> Result<bool, u32> {
        let Some((lo, mut span)) = self.private_span(at) else {
            return Ok(false);
        };
        let end = at + bytes;
        if end > span.end {
            return Ok(false);
        }
        let (base, extent) = self.aperture(at).ok_or(ERROR_INVALID_ADDRESS)?;
        if (at..end).step_by(PAGE).any(|va| !self.mappings.contains_key(&va)) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let count = bytes / PAGE;
        let remaining = (span.mapped - count) + span.deferred;
        if remaining == 0 && !self.has_hold(lo, span.end) {
            for va in (at..end).step_by(PAGE) {
                self.clear_page_mapping(va, save_bytes);
            }
            shared_pages::unmap_private_range(lo, span.end - lo)?;
            self.private_views.remove(&lo);
            self.release_aperture_pages(base, extent, (span.end - lo) / PAGE);
            return Ok(true);
        }
        let mut decommit_runs: Vec<(usize, usize)> = Vec::new();
        let mut run_lo: Option<usize> = None;
        let mut deferred_added = 0usize;
        for va in (at..end).step_by(PAGE) {
            self.clear_page_mapping(va, save_bytes);
            if self.has_hold(va, va + PAGE) {
                self.deferred_unmaps.insert(va, DeferredKind::PrivatePlaceholder);
                deferred_added += 1;
                if let Some(r_lo) = run_lo.take() {
                    decommit_runs.push((r_lo, va - r_lo));
                }
            } else {
                run_lo.get_or_insert(va);
            }
        }
        if let Some(r_lo) = run_lo {
            decommit_runs.push((r_lo, end - r_lo));
        }
        for (r_lo, r_len) in decommit_runs {
            shared_pages::decommit_private_range(r_lo, r_len)?;
        }
        span.mapped -= count;
        span.deferred += deferred_added;
        self.private_views.insert(lo, span);
        Ok(true)
    }

    pub(super) fn mask_released_secondary_alias(&mut self, va: usize) {
        if self.gpu_aliases.contains(&va) || self.secondary_aliases.contains(&va) || self.private_span(va).is_none() {
            return;
        }
        let Some(&token) = self.mappings.get(&va) else {
            return;
        };
        let is_non_canonical = matches!(
            &self.pages[&token].backing,
            PageBacking::PrivateView(canon) if *canon != va
        ) || matches!(&self.pages[&token].backing, PageBacking::PrivateArena { .. });
        if !is_non_canonical {
            return;
        }
        if shared_pages::protect_private_range(va, PAGE, PAGE_NOACCESS).is_ok() {
            self.readonly_secondary_aliases.remove(&va);
            self.secondary_aliases.insert(va);
            ensure_secondary_alias_veh();
        }
    }
}

#[cfg(test)]
#[path = "../tests/private_views.rs"]
mod tests;
