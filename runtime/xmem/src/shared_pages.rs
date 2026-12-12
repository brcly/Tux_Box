//! Section-backed CPU views for the Xbox 64 KiB user-physical aperture.
use core::{ffi::c_void, ptr};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::Foundation::{ERROR_INVALID_ADDRESS, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, SEC_RESERVE, UnmapViewOfFile, UnmapViewOfFile2, VirtualAlloc,
    VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::SystemServices::{MEM_COALESCE_PLACEHOLDERS, MEM_WRITE_WATCH};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

pub(super) const PAGE: usize = 65536;

#[cfg(test)]
pub(super) fn reserve(address: *const c_void, bytes: usize) -> *mut c_void {
    // SAFETY: a new placeholder reservation touches no existing memory; the call fails if any of the range is
    // in use.
    unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            address,
            bytes,
            MEM_RESERVE | windows_sys::Win32::System::Memory::MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            ptr::null_mut(),
            0,
        )
    }
}

// Check that the entire range is an isolated placeholder. Keep a placeholder
// as its portable AWE backing so individual pages can later be section views.
pub(super) fn replace_aperture(address: *mut c_void, bytes: usize) -> *mut c_void {
    // SAFETY: replacing a placeholder succeeds only on a placeholder spanning exactly this range, which holds
    // nothing (the memory contract).
    let base = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            address,
            bytes,
            MEM_RESERVE | MEM_REPLACE_PLACEHOLDER,
            PAGE_NOACCESS,
            ptr::null_mut(),
            0,
        )
    };
    // SAFETY: `base..base + bytes` is the reservation just made from a placeholder and still empty; releasing
    // it back to a placeholder frees nothing in use.
    if !base.is_null() && unsafe { VirtualFree(base, bytes, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
        return ptr::null_mut();
    }
    base
}

// One pagefile section per batch of XMem physical tokens.
//
// The section is created committed. A SEC_RESERVE section costs a wineserver
// request for every view commit and for every VirtualQuery of a view, even
// once all of it is committed, so a title that queries its memory often waits
// on wineserver. If a committed section cannot be created (for example at the
// commit limit), a SEC_RESERVE section is committed whole through one view
// instead, and if that fails too, views commit their own range.
pub(super) struct Section {
    bytes: u64,
    handle: OnceLock<(OwnedHandle, bool)>,
    /// Shared GPU views by 2 MiB chunk offset (`chunk_view`).
    gpu_views: std::sync::Mutex<std::collections::HashMap<u64, std::sync::Weak<TileView>>>,
}

/// The span of section memory one shared GPU view covers. A page-mapping
/// batch binds one host range per heap it touches, and each bind is a sparse
/// bind the GPU queue waits for, so views are large: a title's physical pool
/// is a few sections, already committed whole.
const GPU_VIEW_BYTES: u64 = 256 << 20;

/// A view of a single physical page, allocated independently of the title's
/// reservations. The mapped view keeps the section alive even after its
/// last guest token and file mapping handle have been released.
pub(super) struct TileView {
    pub(super) address: usize,
}

impl Drop for TileView {
    fn drop(&mut self) {
        // SAFETY: chunk_view created this map, and every GPU user held an Arc
        // that kept it live until that import was released.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.address as _ }) };
    }
}

/// Where the page at `offset` in its section sits in the chunk view that
/// `Section::chunk_view` maps for it.
pub(super) fn chunk_within(offset: u64) -> usize {
    usize::try_from(offset & (GPU_VIEW_BYTES - 1)).expect("within one chunk")
}

impl Section {
    pub(super) fn new(count: usize) -> Self {
        Self { bytes: count as u64 * PAGE as u64, handle: OnceLock::new(), gpu_views: Default::default() }
    }

    fn handle(&self) -> Result<(*mut c_void, bool), u32> {
        if let Some((h, committed)) = self.handle.get() {
            return Ok((h.as_raw_handle(), *committed));
        }
        // SAFETY: a new anonymous pagefile section: no file, name or security attributes are read.
        let create = |flags| unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE | flags,
                (self.bytes >> 32) as u32,
                (self.bytes & 0xffff_ffff) as u32,
                ptr::null(),
            )
        };
        // Wine answers VirtualQuery on a view of a SEC_RESERVE section with a
        // wineserver request, even once every page is committed. Create the
        // section committed so queries stay local; reserve only if that fails.
        let mut h = create(0);
        let whole = !h.is_null();
        if !whole {
            h = create(SEC_RESERVE);
        }
        if h.is_null() {
            return Err(crate::last_error());
        }
        // Commit the SEC_RESERVE mapping BEFORE publishing `self.handle` so no
        // concurrent thread can observe an uncommitted handle while commit_whole runs,
        // and pair the committed flag with the winning handle in OnceLock.
        let committed = whole || commit_whole(h, usize::try_from(self.bytes).expect("64-bit usize"));
        // SAFETY: `h` is the non-null section handle created above and owned by nothing else. If another
        // thread set the cell first, `set` hands this one back and dropping it closes it.
        let _ = self.handle.set((unsafe { OwnedHandle::from_raw_handle(h) }, committed));
        let (h, committed) = self.handle.get().expect("handle set above");
        Ok((h.as_raw_handle(), *committed))
    }

    #[cfg(test)]
    pub(super) fn map(&self, offset: u64, address: usize) -> Result<(), u32> {
        self.map_range(offset, address, PAGE, PAGE_READWRITE)
    }

    pub(super) fn map_range(&self, offset: u64, address: usize, bytes: usize, protection: u32) -> Result<(), u32> {
        let (handle, committed) = self.handle()?;
        // SAFETY: a view only replaces a placeholder at `address` (the call fails on anything else), which
        // holds nothing (the memory contract); `handle` is the open section.
        let view = unsafe {
            MapViewOfFile3(
                handle,
                GetCurrentProcess(),
                address as _,
                offset,
                bytes,
                MEM_REPLACE_PLACEHOLDER,
                protection,
                ptr::null_mut(),
                0,
            )
        };
        if view.Value.is_null() {
            return Err(crate::last_error());
        }
        if !committed
            // SAFETY: commits the `bytes` of the view mapped just above.
            && unsafe { VirtualAlloc(view.Value, bytes, MEM_COMMIT, protection) }.is_null()
        {
            let err = crate::last_error();
            unmap(address)?;
            return Err(err);
        }
        Ok(())
    }

    /// A writable view of the 2 MiB chunk of this section holding the page at
    /// `offset`, shared by every GPU tile in the chunk, and the page's address
    /// in it. A GPU import of the view serves all of its pages, so mapping
    /// neighbouring pages binds one range of one host heap instead of a heap
    /// and a sparse bind per page. The view is independent of the title's CPU
    /// mappings, as a view of a single page was.
    pub(super) fn chunk_view(&self, offset: u64) -> Result<(std::sync::Arc<TileView>, usize), u32> {
        let chunk = offset & !(GPU_VIEW_BYTES - 1);
        let within = usize::try_from(offset - chunk).expect("within one chunk");
        let mut views = self.gpu_views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(view) = views.get(&chunk).and_then(std::sync::Weak::upgrade) {
            let address = view.address + within;
            return Ok((view, address));
        }
        let bytes = usize::try_from(GPU_VIEW_BYTES.min(self.bytes - chunk)).expect("64-bit usize");
        let (handle, committed) = self.handle()?;
        // SAFETY: the chunk lies inside this section. The OS selects a fresh
        // address and the TileView owns the resulting mapping.
        let view =
            unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, (chunk >> 32) as u32, (chunk & 0xffff_ffff) as u32, bytes) };
        if view.Value.is_null() {
            return Err(crate::last_error());
        }
        let tile = std::sync::Arc::new(TileView { address: view.Value.addr() });
        if !committed
            // SAFETY: this commits exactly the chunk in the new section view.
            && unsafe { VirtualAlloc(view.Value, bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null()
        {
            return Err(crate::last_error());
        }
        views.retain(|_, view| view.strong_count() != 0);
        views.insert(chunk, std::sync::Arc::downgrade(&tile));
        Ok((tile, view.Value.addr() + within))
    }

    /// Copy `len` bytes to `offset` in this section through a temporary view.
    /// Every mapping of the section, including GPU imports, sees the write.
    ///
    /// # Safety
    ///
    /// `src` must be readable for `len` bytes.
    pub(super) unsafe fn write_at(&self, offset: u64, src: *const u8, len: usize) -> Result<(), u32> {
        let (handle, committed) = self.handle()?;
        let base = offset & !(PAGE as u64 - 1);
        let within = usize::try_from(offset - base).expect("within one page");
        let span = within + len;
        // SAFETY: a new view of the open section, at an address the OS picks.
        let view =
            unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, (base >> 32) as u32, (base & 0xffff_ffff) as u32, span) };
        if view.Value.is_null() {
            return Err(crate::last_error());
        }
        if !committed
            // SAFETY: commits the `span` bytes of the view mapped just above.
            && unsafe { VirtualAlloc(view.Value, span, MEM_COMMIT, PAGE_READWRITE) }.is_null()
        {
            let err = crate::last_error();
            // SAFETY: unmaps the temporary view mapped above, which nothing else uses.
            unsafe { UnmapViewOfFile(view) };
            return Err(err);
        }
        // SAFETY: the view holds `span = within + len` committed, writable bytes; `src` is readable for `len`
        // bytes (`# Safety`) and cannot overlap a view the OS placed just now. The view is unused once
        // unmapped.
        unsafe {
            ptr::copy_nonoverlapping(src, view.Value.cast::<u8>().add(within), len);
            UnmapViewOfFile(view);
        }
        Ok(())
    }

    /// Copy the page at `offset` into `dest` through a temporary view.
    ///
    /// # Safety
    ///
    /// `dest` must be writable for `PAGE` bytes, and the page must be committed
    /// in the section. A committed section always is. In the reserved fallback
    /// (see `handle`), `map_range` commits whole pages, but `write_at` only the
    /// 4 KiB pages it touches: Wine reads the rest as zeros, Windows faults.
    pub(super) unsafe fn read_into(&self, offset: u64, dest: *mut u8) -> Result<(), u32> {
        let (handle, _) = self.handle()?;
        // SAFETY: a new read-only view of the open section, at an address the OS picks.
        let view =
            unsafe { MapViewOfFile(handle, FILE_MAP_READ, (offset >> 32) as u32, (offset & 0xffff_ffff) as u32, PAGE) };
        if view.Value.is_null() {
            return Err(crate::last_error());
        }
        // SAFETY: the view holds `PAGE` bytes, committed per `# Safety`; `dest` is writable for `PAGE` bytes
        // and cannot overlap a view the OS placed just now. The view is unused once unmapped.
        unsafe {
            ptr::copy_nonoverlapping(view.Value.cast(), dest, PAGE);
            UnmapViewOfFile(view);
        }
        Ok(())
    }
}

// Commit every page of a SEC_RESERVE section through one temporary view.
// The commit belongs to the section, so it outlives the view.
fn commit_whole(handle: *mut c_void, bytes: usize) -> bool {
    // SAFETY: a new view of the whole section, at an address the OS picks; `handle` is the section being
    // created.
    let view = unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, bytes) };
    if view.Value.is_null() {
        return false;
    }
    // SAFETY: commits the `bytes` of the view mapped just above.
    let ok = !unsafe { VirtualAlloc(view.Value, bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null();
    // SAFETY: unmaps the temporary view (non-null here), which nothing else uses; the commit stays with the
    // section.
    unsafe { UnmapViewOfFile(view) };
    ok
}

pub(super) fn unmap(address: usize) -> Result<(), u32> {
    // Wine unmaps the whole view: any page in it with a home in video memory leaves first.
    crate::physical_pages::before_unmap(address);
    let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: address as _ };
    // SAFETY: `address` is a view xmem mapped into title memory (the memory contract); the call fails on
    // anything else, and unmapping to a placeholder invalidates no Rust reference.
    if unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) } == 0 {
        Err(crate::last_error())
    } else {
        Ok(())
    }
}

/// Set once the OS refuses `MEM_WRITE_WATCH` on a private view or arena.
static WATCH_REFUSED: AtomicBool = AtomicBool::new(false);

/// `MEM_WRITE_WATCH` when private memory should be allocated with it.
pub(super) fn watch_flag(watch: bool) -> u32 {
    if watch && !WATCH_REFUSED.load(Ordering::Relaxed) { MEM_WRITE_WATCH } else { 0 }
}

/// Notes that an allocation with `MEM_WRITE_WATCH` failed where one without
/// it succeeded, so later ones do not ask.
pub(super) fn watch_refused() {
    WATCH_REFUSED.store(true, Ordering::Relaxed);
}

/// Replaces a placeholder with private memory. With `watch`, asks the OS to
/// record writes to it, and returns whether it does.
pub(super) fn map_private_range_protect(address: usize, bytes: usize, protect: u32, watch: bool) -> Result<bool, u32> {
    // SAFETY: replacing a placeholder succeeds only on a placeholder spanning exactly this range, which holds
    // nothing (the memory contract).
    let allocate = |flag| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            address as _,
            bytes,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | flag,
            protect,
            ptr::null_mut(),
            0,
        )
    };
    let flag = watch_flag(watch);
    if !allocate(flag).is_null() {
        return Ok(flag != 0);
    }
    let error = crate::last_error();
    // A refused replacement leaves the placeholder as it was.
    if flag != 0 && !allocate(0).is_null() {
        watch_refused();
        return Ok(false);
    }
    Err(error)
}

/// Replaces a placeholder with reserved (uncommitted) private memory so
/// individual 64 KiB pages can be committed on demand inside one OS
/// allocation. With `watch`, asks the OS to record writes (`MEM_WRITE_WATCH`).
pub(super) fn reserve_private_range(address: usize, bytes: usize, watch: bool) -> Result<bool, u32> {
    // SAFETY: replacing a placeholder succeeds only on a placeholder spanning exactly this range, which holds
    // nothing (the memory contract).
    let allocate = |flag| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            address as _,
            bytes,
            MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | flag,
            PAGE_READWRITE,
            ptr::null_mut(),
            0,
        )
    };
    let flag = watch_flag(watch);
    if !allocate(flag).is_null() {
        return Ok(flag != 0);
    }
    let error = crate::last_error();
    if flag != 0 && !allocate(0).is_null() {
        watch_refused();
        return Ok(false);
    }
    Err(error)
}

pub(super) fn unmap_private_range(address: usize, bytes: usize) -> Result<(), u32> {
    // SAFETY: `address..address + bytes` is private title memory xmem placed (the memory contract); releasing
    // it to a placeholder invalidates no Rust reference.
    if unsafe { VirtualFree(address as _, bytes, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
        Err(crate::last_error())
    } else {
        Ok(())
    }
}

pub(super) fn commit_private_range_protect(address: usize, bytes: usize, protect: u32) -> Result<(), u32> {
    // SAFETY: `address..address + bytes` lies in a title reservation (the memory contract); committing there
    // only makes pages usable, and the call fails outside a reservation.
    if unsafe { VirtualAlloc(address as _, bytes, MEM_COMMIT, protect) }.is_null() {
        Err(crate::last_error())
    } else {
        Ok(())
    }
}

pub(super) fn protect_private_range(address: usize, bytes: usize, protect: u32) -> Result<(), u32> {
    let mut ignored = 0u32;
    // SAFETY: `address..address + bytes` is title memory (the memory contract), so a protection change
    // invalidates no Rust reference; `ignored` is a local.
    if unsafe { VirtualProtect(address as _, bytes, protect, &mut ignored) } == 0 {
        Err(crate::last_error())
    } else {
        Ok(())
    }
}

pub(super) fn decommit_private_range(address: usize, bytes: usize) -> Result<(), u32> {
    // SAFETY: `address..address + bytes` is title memory (the memory contract); decommitting it invalidates
    // no Rust reference.
    if unsafe { VirtualFree(address as _, bytes, MEM_DECOMMIT) } == 0 { Err(crate::last_error()) } else { Ok(()) }
}

pub(super) fn region(address: usize) -> Result<MEMORY_BASIC_INFORMATION, u32> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQuery only reads the address space map; `info` is a local of the size passed.
    if unsafe { VirtualQuery(address as _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return Err(crate::last_error());
    }
    Ok(info)
}

pub(super) fn isolate_page(address: usize, info: &MEMORY_BASIC_INFORMATION) -> Result<(), u32> {
    isolate_range(address, PAGE, info)
}

pub(super) fn isolate_range(address: usize, bytes: usize, info: &MEMORY_BASIC_INFORMATION) -> Result<(), u32> {
    if info.State != MEM_RESERVE
        || info.AllocationProtect != PAGE_NOACCESS
        || address < info.BaseAddress.addr()
        || address + bytes > info.BaseAddress.addr() + info.RegionSize
    {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if (info.AllocationBase.addr() != address || info.RegionSize != bytes)
        // SAFETY: the checks above put the range in a reserved, uncommitted region, which holds no data;
        // splitting a placeholder there frees nothing, and the call fails on anything but a placeholder.
        && unsafe { VirtualFree(address as _, bytes, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0
    {
        return Err(crate::last_error());
    }
    Ok(())
}

pub(super) fn coalesce(base: usize, bytes: usize) -> Result<(), u32> {
    if region(base)?.RegionSize == bytes {
        return Ok(());
    }
    // SAFETY: coalescing only joins adjacent placeholders, which hold nothing; the call fails unless the
    // whole range is placeholders.
    if unsafe { VirtualFree(base as _, bytes, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) } == 0 {
        Err(crate::last_error())
    } else {
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests/shared_pages.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/write_watch_probe.rs"]
mod write_watch_probe;
