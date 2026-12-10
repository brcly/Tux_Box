//! Secondary-alias vectored exception handler, lazy section promotion,
//! private-backing handoff, and `PAGE_READONLY` mirroring.
use super::backing::PageBacking;
use super::{PAGE, POOL, Pool, shared_pages};
use core::{ffi::c_void, ptr};
use std::sync::Once;
use windows_sys::Win32::Foundation::{
    ERROR_BUSY, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, EXCEPTION_ACCESS_VIOLATION,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, OutputDebugStringA,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
    PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
};

static VEH_INIT: Once = Once::new();

pub(super) fn ensure_secondary_alias_veh() {
    VEH_INIT.call_once(|| {
        // SAFETY: `secondary_alias_veh` has the handler signature and lives as long as the process: the title
        // imports xmem, so it is never unloaded.
        unsafe { AddVectoredExceptionHandler(1, Some(secondary_alias_veh)) };
    });
}

pub(super) fn page_allows_access(page: usize, write: bool) -> bool {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `VirtualQuery` writes at most `size_of::<MEMORY_BASIC_INFORMATION>()` bytes into local `info`.
    let got = unsafe { VirtualQuery(page as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    if got == 0 || info.State != MEM_COMMIT || (info.Protect & PAGE_GUARD) != 0 {
        return false;
    }
    let prot = info.Protect & 0xff;
    let writable = matches!(prot, PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY);
    if write { writable } else { writable || matches!(prot, PAGE_READONLY | PAGE_EXECUTE_READ) }
}

/// # Safety
///
/// Only the OS calls this, as a vectored exception handler, with the pointers it documents for one.
unsafe extern "system" fn secondary_alias_veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return 0;
    }
    // SAFETY: `info` is non-null, and the OS passes a vectored handler a valid `EXCEPTION_POINTERS`.
    let record = unsafe { (*info).ExceptionRecord };
    if record.is_null() {
        return 0;
    }
    // SAFETY: `record` is non-null and is the OS's record of this fault, alive while the handler runs.
    let rec = unsafe { &*record };
    if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || rec.NumberParameters < 2 {
        return 0;
    }
    let write = rec.ExceptionInformation[0] != 0;
    let fault_page = rec.ExceptionInformation[1] & !(PAGE - 1);
    const MAX_TRANSIENT_RETRIES: u32 = 50;
    for attempt in 0..=MAX_TRANSIENT_RETRIES {
        let retry_transient = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if !pool.secondary_aliases.contains(&fault_page) {
                if pool.mappings.contains_key(&fault_page) && page_allows_access(fault_page, write) {
                    return -1;
                }
                return 0;
            }
            let result = {
                let _mutation = super::backing::MappingMutationGuard::enter();
                pool.promote_faulting_alias(fault_page)
            };
            match result {
                Ok(invalidated) => {
                    drop(pool);
                    super::backing::notify_backing_invalidated(&invalidated);
                    return -1;
                }
                Err(ERROR_BUSY) => {
                    if attempt < MAX_TRANSIENT_RETRIES && pool.is_transient_promotion_hold(fault_page) {
                        true
                    } else {
                        let handoff = {
                            let _mutation = super::backing::MappingMutationGuard::enter();
                            pool.handoff_private_backing(fault_page)
                        };
                        if let Ok(invalidated) = handoff {
                            drop(pool);
                            super::backing::notify_backing_invalidated(&invalidated);
                            return -1;
                        } else if !write && pool.mirror_readonly_secondary_alias(fault_page).is_ok() {
                            return -1;
                        }
                        pool.log_veh_failure(fault_page, write, ERROR_BUSY);
                        false
                    }
                }
                Err(err) => {
                    pool.log_veh_failure(fault_page, write, err);
                    false
                }
            }
        };
        if !retry_transient {
            return 0;
        }
        if attempt < 10 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    0
}

impl Pool {
    pub(super) fn has_import_hold(&self, start: usize, end: usize) -> bool {
        (start..end).step_by(PAGE).any(|va| self.tracking.import_views.get(&va).copied().unwrap_or(0) > 0)
    }

    fn is_transient_promotion_hold(&self, fault_page: usize) -> bool {
        let Some(&token) = self.mappings.get(&fault_page) else {
            return false;
        };
        let mut blocked_by_view_hold = false;
        for (&va, &t) in &self.mappings {
            if t != token {
                continue;
            }
            if let Some((lo, span)) = self.private_span(va) {
                if self.has_import_hold(lo, span.end)
                    || (lo..span.end).step_by(PAGE).any(|p| self.deferred_unmaps.contains_key(&p))
                {
                    return false;
                }
                if self.has_hold(lo, span.end) {
                    blocked_by_view_hold = true;
                }
            }
        }
        blocked_by_view_hold
    }

    fn blocking_promotion_span(&self, token: u64) -> Option<(usize, usize, usize, bool, bool, bool, usize)> {
        for (&va, &t) in &self.mappings {
            if t != token {
                continue;
            }
            if let Some((lo, span)) = self.private_span(va) {
                let def = (lo..span.end).step_by(PAGE).filter(|p| self.deferred_unmaps.contains_key(p)).count();
                let span_held = self.has_hold(lo, span.end);
                if span_held || def != 0 {
                    let page_import_held = self.has_import_hold(va, va + PAGE);
                    let span_import_held = self.has_import_hold(lo, span.end);
                    return Some((va, lo, span.end, page_import_held, span_import_held, span_held, def));
                }
            }
        }
        None
    }

    fn format_blocker(blocker: Option<(usize, usize, usize, bool, bool, bool, usize)>) -> String {
        match blocker {
            Some((va, lo, end, p_imp, s_imp, s_held, def)) => {
                format!("{va:#x}@{lo:#x}..{end:#x}(page_imp={p_imp},span_imp={s_imp},span_held={s_held},def={def})")
            }
            None => "none".into(),
        }
    }

    fn log_readonly_fallback(&self, fault_page: usize, token: u64) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) >= 64 {
            return;
        }
        let blocker = Self::format_blocker(self.blocking_promotion_span(token));
        let msg = format!(
            "TuxBox xmem: secondary alias {fault_page:#x} read mirrored as PAGE_READONLY (token={token:#x}, blocker={blocker})\n\0"
        );
        // SAFETY: `msg` is nul-terminated.
        unsafe { OutputDebugStringA(msg.as_ptr()) };
    }

    /// Populate an unheld secondary alias as `PAGE_READONLY` when a CPU read
    /// hits `ERROR_BUSY` because another alias's canonical span cannot yet
    /// promote. Keeping `fault_page` in `secondary_aliases` ensures any future
    /// CPU write still traps into `secondary_alias_veh` to promote to section.
    fn mirror_readonly_secondary_alias(&mut self, fault_page: usize) -> Result<(), u32> {
        let token = *self.mappings.get(&fault_page).ok_or(ERROR_INVALID_ADDRESS)?;
        if !self.secondary_aliases.contains(&fault_page)
            || self.private_span(fault_page).is_none()
            || self.has_import_hold(fault_page, fault_page + PAGE)
        {
            return Err(ERROR_BUSY);
        }
        if self.readonly_secondary_aliases.contains(&fault_page) {
            return Ok(());
        }
        shared_pages::protect_private_range(fault_page, PAGE, PAGE_READWRITE)?;
        // SAFETY: `fault_page` is a committed secondary alias slot, made read-write just above, and a
        // secondary alias is never a backing (the pool invariants), so the copy cannot overlap its source.
        if let Err(err) = unsafe { self.populate_page_bytes(token, fault_page as *mut u8, true) } {
            let _ = shared_pages::protect_private_range(fault_page, PAGE, PAGE_NOACCESS);
            return Err(err);
        }
        if let Err(err) = shared_pages::protect_private_range(fault_page, PAGE, PAGE_READONLY) {
            let _ = shared_pages::protect_private_range(fault_page, PAGE, PAGE_NOACCESS);
            return Err(err);
        }
        self.readonly_secondary_aliases.insert(fault_page);
        self.log_readonly_fallback(fault_page, token);
        Ok(())
    }

    fn log_private_handoff(&self, fault_page: usize, old_va: usize, token: u64) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) >= 64 {
            return;
        }
        let blocker = Self::format_blocker(self.blocking_promotion_span(token));
        let msg = format!(
            "TuxBox xmem: secondary alias {fault_page:#x} handed off private backing from {old_va:#x} (token={token:#x}, blocker={blocker})\n\0"
        );
        // SAFETY: `msg` is nul-terminated.
        unsafe { OutputDebugStringA(msg.as_ptr()) };
    }

    /// Move exclusive `PrivateView` ownership to `fault_page` when `promote_token_to_section`
    /// is blocked only by another page's hold inside an unshared sibling `PrivateSpan`.
    fn handoff_private_backing(&mut self, fault_page: usize) -> Result<Vec<usize>, u32> {
        let token = *self.mappings.get(&fault_page).ok_or(ERROR_INVALID_ADDRESS)?;
        if !self.secondary_aliases.contains(&fault_page)
            || self.gpu_aliases.contains(&fault_page)
            || self.private_span(fault_page).is_none()
            || self.has_hold(fault_page, fault_page + PAGE)
        {
            return Err(ERROR_BUSY);
        }
        let restore_protect =
            if self.readonly_secondary_aliases.contains(&fault_page) { PAGE_READONLY } else { PAGE_NOACCESS };
        let mut invalidated = Vec::new();
        let old_va = match self.pages[&token].backing.clone() {
            PageBacking::PrivateView(old_va) => {
                if old_va == fault_page
                    || self.private_span(old_va).is_none()
                    || self.gpu_aliases.contains(&old_va)
                    || self.has_hold(old_va, old_va + PAGE)
                {
                    return Err(ERROR_BUSY);
                }
                shared_pages::protect_private_range(fault_page, PAGE, PAGE_READWRITE)?;
                if let Err(err) = shared_pages::protect_private_range(old_va, PAGE, PAGE_READONLY) {
                    let _ = shared_pages::protect_private_range(fault_page, PAGE, restore_protect);
                    return Err(err);
                }
                // SAFETY: `old_va` is frozen at `PAGE_READONLY`, `fault_page` is `PAGE_READWRITE`,
                // and both are distinct mapped `PAGE`-byte allocations in this `Pool`.
                unsafe { ptr::copy_nonoverlapping(old_va as *const u8, fault_page as *mut u8, PAGE) };
                if let Err(err) = shared_pages::protect_private_range(old_va, PAGE, PAGE_NOACCESS) {
                    let _ = shared_pages::protect_private_range(old_va, PAGE, PAGE_READWRITE);
                    let _ = shared_pages::protect_private_range(fault_page, PAGE, restore_protect);
                    return Err(err);
                }
                self.secondary_aliases.insert(old_va);
                self.readonly_secondary_aliases.remove(&old_va);
                old_va
            }
            PageBacking::PrivateArena { arena, offset } => {
                let was_held = self.arena_page_has_hold(arena.base() + offset);
                shared_pages::protect_private_range(fault_page, PAGE, PAGE_READWRITE)?;
                // SAFETY: `(arena.base() + offset)` is a live committed `PAGE`-byte arena slot
                // kept alive by `arena`, and `fault_page` is a distinct `PAGE_READWRITE` page.
                unsafe { ptr::copy_nonoverlapping((arena.base() + offset) as *const u8, fault_page as *mut u8, PAGE) };
                if was_held {
                    invalidated = self.mappings.iter().filter(|&(_, &t)| t == token).map(|(&va, _)| va).collect();
                    invalidated.sort_unstable();
                }
                0
            }
            PageBacking::Unbacked | PageBacking::SharedSection => return Err(ERROR_BUSY),
        };
        self.demote_readonly_secondary_aliases(token, Some(fault_page), (old_va != 0).then_some(old_va));
        self.secondary_aliases.remove(&fault_page);
        self.readonly_secondary_aliases.remove(&fault_page);
        let is_cpu = self.is_cpu_aperture(fault_page);
        let page = self.pages.get_mut(&token).expect("validated token");
        page.backing = PageBacking::PrivateView(fault_page);
        page.backing_is_cpu = is_cpu;
        page.saved = Vec::new();
        self.touch(token);
        self.log_private_handoff(fault_page, old_va, token);
        Ok(invalidated)
    }

    fn log_veh_failure(&self, fault_page: usize, write: bool, err: u32) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) >= 64 {
            return;
        }
        let token = self.mappings.get(&fault_page).copied().unwrap_or(0);
        let backing_desc = match self.pages.get(&token).map(|p| &p.backing) {
            Some(PageBacking::PrivateView(va)) => format!("private({va:#x},held={})", self.has_hold(*va, *va + PAGE)),
            Some(PageBacking::PrivateArena { arena, offset }) => {
                format!("arena(held={})", self.arena_page_has_hold(arena.base() + *offset))
            }
            Some(PageBacking::SharedSection) => "section".into(),
            Some(PageBacking::Unbacked) => "unbacked".into(),
            None => "none".into(),
        };
        let (span_desc, span_import_held, span_held, deferred) = if let Some((lo, span)) = self.private_span(fault_page)
        {
            let def = (lo..span.end).step_by(PAGE).filter(|p| self.deferred_unmaps.contains_key(p)).count();
            (format!("{lo:#x}..{:#x}", span.end), self.has_import_hold(lo, span.end), self.has_hold(lo, span.end), def)
        } else {
            ("none".into(), false, false, 0)
        };
        let page_import_held = self.has_import_hold(fault_page, fault_page + PAGE);
        let page_held = self.has_hold(fault_page, fault_page + PAGE);
        let blocker = Self::format_blocker(self.blocking_promotion_span(token));
        let msg = format!(
            "TuxBox xmem: secondary alias {fault_page:#x} fault not promoted (err={err}, write={write}, token={token:#x}, backing={backing_desc}, span={span_desc}, page_import_held={page_import_held}, span_import_held={span_import_held}, page_held={page_held}, span_held={span_held}, deferred={deferred}, blocker={blocker})\n\0"
        );
        // SAFETY: `msg` is nul-terminated.
        unsafe { OutputDebugStringA(msg.as_ptr()) };
    }

    pub(super) fn promote_token_to_section(&mut self, token: u64) -> Result<Vec<usize>, u32> {
        let was_held_arena = match &self.pages.get(&token).ok_or(ERROR_INVALID_PARAMETER)?.backing {
            PageBacking::SharedSection => return Ok(Vec::new()),
            PageBacking::Unbacked => return Err(ERROR_INVALID_ADDRESS),
            PageBacking::PrivateArena { arena, offset } => self.arena_page_has_hold(arena.base() + *offset),
            PageBacking::PrivateView(_) => false,
        };
        let mut all_vas: Vec<usize> = self.mappings.iter().filter(|&(_, &t)| t == token).map(|(&va, _)| va).collect();
        all_vas.sort_unstable();
        if all_vas.is_empty() {
            return Err(ERROR_INVALID_ADDRESS);
        }
        for &va in &all_vas {
            if let Some((lo, span)) = self.private_span(va)
                && (self.has_hold(lo, span.end)
                    || (lo..span.end).step_by(PAGE).any(|p| self.deferred_unmaps.contains_key(&p)))
            {
                return Err(ERROR_BUSY);
            }
        }
        let mut saved = vec![0u8; PAGE];
        // SAFETY: `saved` is a new `PAGE`-byte buffer, which no backing overlaps.
        unsafe { self.populate_page_bytes(token, saved.as_mut_ptr(), true) }?;
        {
            let page = &self.pages[&token];
            // SAFETY: `saved` holds `PAGE` bytes.
            unsafe { page.section.write_at(page.offset, saved.as_ptr(), PAGE) }?;
        }
        for &va in &all_vas {
            if self.private_span(va).is_some() {
                self.detach_private_slot(va, false)?;
            }
        }
        for &va in &all_vas {
            let info = shared_pages::region(va)?;
            shared_pages::isolate_page(va, &info)?;
            let page = &self.pages[&token];
            page.section.map_range(page.offset, va, PAGE, self.view_protection(va))?;
            self.secondary_aliases.remove(&va);
            self.readonly_secondary_aliases.remove(&va);
        }
        let page = self.pages.get_mut(&token).expect("token validated");
        page.has_section_data = true;
        page.saved = Vec::new();
        page.backing = PageBacking::SharedSection;
        page.backing_is_cpu = false;
        self.touch(token);
        Ok(if was_held_arena { all_vas } else { Vec::new() })
    }

    pub(super) fn eager_promote_dual_cpu_aliases(&mut self, address: usize, tokens: &[u64]) -> Vec<usize> {
        let mut invalidated = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            let at = address + i * PAGE;
            let dest_blocked = self.private_span(at).is_some_and(|(lo, span)| {
                self.has_hold(lo, span.end)
                    || (lo..span.end).step_by(PAGE).any(|p| self.deferred_unmaps.contains_key(&p))
            });
            if !dest_blocked
                && self.is_cpu_aperture(at)
                && self
                    .pages
                    .get(&token)
                    .is_some_and(|p| p.backing_is_cpu && !matches!(p.backing, PageBacking::SharedSection))
                && let Ok(inv) = self.promote_token_to_section(token)
            {
                invalidated.extend(inv);
            }
        }
        invalidated
    }

    fn promote_faulting_alias(&mut self, fault_page: usize) -> Result<Vec<usize>, u32> {
        let token = *self.mappings.get(&fault_page).ok_or(ERROR_INVALID_ADDRESS)?;
        if !self.secondary_aliases.contains(&fault_page) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        match &self.pages[&token].backing {
            PageBacking::SharedSection => {
                self.secondary_aliases.remove(&fault_page);
                self.readonly_secondary_aliases.remove(&fault_page);
                Ok(Vec::new())
            }
            PageBacking::Unbacked => {
                shared_pages::protect_private_range(fault_page, PAGE, PAGE_READWRITE)?;
                // SAFETY: `fault_page` is a committed slot made read-write just above, and an unbacked page's
                // bytes come from its saved copy or section, never from a slot.
                unsafe { self.populate_page_bytes(token, fault_page as *mut u8, true) }?;
                self.secondary_aliases.remove(&fault_page);
                self.readonly_secondary_aliases.remove(&fault_page);
                let is_cpu = self.is_cpu_aperture(fault_page);
                let page = self.pages.get_mut(&token).expect("validated token");
                page.backing = PageBacking::PrivateView(fault_page);
                page.backing_is_cpu = is_cpu;
                page.saved = Vec::new();
                self.touch(token);
                Ok(Vec::new())
            }
            PageBacking::PrivateArena { .. } | PageBacking::PrivateView(_) => self.promote_token_to_section(token),
        }
    }
}
