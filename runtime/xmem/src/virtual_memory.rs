//! Translate Xbox virtual memory attributes onto host reservations and commits.
mod regions;
use core::{ffi::c_void, ptr};
use regions::{Attributes, PAGES_2M, PAGES_64K, TAG};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, HANDLE};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
};

use windows_sys::Win32::System::SystemServices::{MEM_TOP_DOWN, MEM_WRITE_WATCH};

// Guest graphics placements have the same host protection as ordinary heaps.
// The extent is kept so the title ledger can release exactly what it charged.
static PLACEMENTS: LazyLock<Mutex<HashMap<usize, (usize, u32, usize)>>> = LazyLock::new(Default::default);

pub(super) fn forget_heap_range(base: usize, bytes: usize) {
    regions::forget(base, bytes);
    super::title_memory::forget_virtual(base);
}

/// The allocation bases of the title's placements and direct allocations.
pub(crate) fn title_bases(out: &mut Vec<usize>) {
    out.extend(PLACEMENTS.lock().unwrap_or_else(|e| e.into_inner()).keys());
    out.extend(DIRECT.lock().unwrap_or_else(|e| e.into_inner()).keys());
}

pub(super) fn allocate_placement(bytes: usize, alignment: usize, attributes: u64) -> *mut c_void {
    let mut bases = PLACEMENTS.lock().unwrap_or_else(|e| e.into_inner());
    if bases.try_reserve(1).is_err() {
        crate::set_last_error(windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    let Some(extent) = bytes.checked_next_multiple_of(alignment) else {
        crate::set_last_error(windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    // SAFETY: reserve new memory at an OS-selected address.
    let base = unsafe {
        allocate_range(ptr::null_mut(), extent, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE, alignment, usize::MAX)
    };
    if !base.is_null() {
        forget_heap_range(base.addr(), extent);
        bases.insert(base.addr(), (extent, super::allocation_kind(attributes), alignment));
        super::title_memory::charge(extent);
        super::title_memory::charge_optimal(extent);
    }
    base
}

/// # Safety
///
/// `base` must be a placement from `allocate_placement` that the title no longer uses.
pub(super) unsafe fn free_placement(base: *mut c_void) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    let mut bases = PLACEMENTS.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: `base` is a placement `allocate_placement` made (`# Safety`), title memory the title is done
    // with (the memory contract).
    if unsafe { VirtualFree(base, 0, MEM_RELEASE) } != 0
        && let Some((extent, _, _)) = bases.remove(&base.addr())
    {
        super::title_memory::release(extent);
        super::title_memory::release_optimal(extent);
    }
}

// Direct allocations own their tag and page profile until XMemFreeDefault releases them.
#[derive(Clone, Copy)]
struct DirectAllocation {
    extent: usize,
    tag: u64,
    kind: u32,
    page: usize,
    below_4gb: bool,
}
static DIRECT: LazyLock<Mutex<HashMap<usize, DirectAllocation>>> = LazyLock::new(Default::default);

fn direct_tag() -> u64 {
    if !super::options::TAG_DIRECT.load(std::sync::atomic::Ordering::Acquire) {
        return 0;
    }
    regions::query_tag(super::make_tag(u32::from_be_bytes(*b"XmVA")))
}

/// Page size governs the committed extent. Stronger address alignment restricts
/// where the host places the reservation without increasing the backing charge.
pub(super) fn allocate_direct(bytes: usize, attributes: u64) -> *mut c_void {
    let kind = super::allocation_kind(attributes);
    let page = match (attributes >> 14) & 3 {
        2 => 2 << 20,
        0 if kind == 0 => 4096,
        _ => 64 << 10,
    };
    if page > 4096 && !super::options::can_demote_pages() {
        crate::set_last_error(ERROR_NOT_SUPPORTED);
        return ptr::null_mut();
    }
    let exponent = (attributes >> 24) & 31;
    let requested_alignment = if exponent == 17 { 2 << 20 } else { 1 << exponent };
    let alignment = requested_alignment.max(page).max(64 << 10);
    let below_4gb = attributes & (1 << 33) != 0;
    let Some(extent) = bytes.checked_next_multiple_of(page) else {
        crate::set_last_error(windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    };
    let mut allocations = DIRECT.lock().unwrap_or_else(|e| e.into_inner());
    if allocations.try_reserve(1).is_err() {
        crate::set_last_error(windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    let limit = if below_4gb { u32::MAX as usize } else { usize::MAX };
    // SAFETY: reserve new memory at an OS-selected address.
    let base =
        unsafe { allocate_range(ptr::null_mut(), extent, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE, alignment, limit) };
    if !base.is_null() {
        forget_heap_range(base.addr(), extent);
        allocations.insert(base.addr(), DirectAllocation { extent, tag: direct_tag(), kind, page, below_4gb });
        super::title_memory::charge(extent);
        if kind != 0 {
            super::title_memory::charge_optimal(extent);
        }
    }
    base
}

pub(super) fn release_direct(base: *mut c_void) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    let mut allocations = DIRECT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(allocation) = allocations.get(&base.addr()).copied() else {
        return false;
    };
    // SAFETY: `base` is a live direct allocation (found in `DIRECT` above), title memory the title is done
    // with (the memory contract).
    if unsafe { VirtualFree(base, 0, MEM_RELEASE) } != 0 {
        allocations.remove(&base.addr());
        super::title_memory::release(allocation.extent);
        if allocation.kind != 0 {
            super::title_memory::release_optimal(allocation.extent);
        }
    }
    true
}

/// Scarlett returns the desktop address fields followed by partition flags and an allocation tag.
#[repr(C)]
pub struct VirtualInfo {
    pub(super) memory: MEMORY_BASIC_INFORMATION,
    console_flags: u64,
    console_tag: u64,
}

#[repr(C)]
pub struct XmemOption {
    id: u32,
    reserved: u32,
    value: u64,
}

#[derive(Default)]
struct WatchState {
    suspension_requested: bool,
    suspended: bool,
}

static WATCH_STATE: Mutex<WatchState> = Mutex::new(WatchState { suspension_requested: false, suspended: false });

/// Set the process-wide allocation policy selected by the low DWORD payload.
///
/// # Safety
/// `option` must be null or point to at least its 4-byte id, and a recognized
/// option to 12 readable bytes.
#[unsafe(export_name = "XMemSetOption")]
pub unsafe extern "system" fn set_option(option: *const XmemOption) {
    use std::sync::atomic::Ordering::Release;
    if option.is_null() {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return;
    }
    // SAFETY: `option` is non-null (checked above), and every option starts with its 4-byte id (`# Safety`).
    let id = unsafe { option.cast::<u32>().read_unaligned() };
    if !matches!(id, 1..=4 | 0x10000 | 0x10001) {
        return;
    }
    // SAFETY: a recognized option (checked above) has 12 readable bytes (`# Safety`).
    let value = unsafe { option.cast::<u8>().add(8).cast::<u32>().read_unaligned() };
    match id {
        1 => super::options::VERIFY.store(value != 0, Release),
        2 => super::options::TAG_DIRECT.store(value != 0, Release),
        3 => super::options::realloc_notifications(value),
        4 => super::options::set_page_policy(value != 0),
        0x10000 => {
            let mut state = WATCH_STATE.lock().unwrap_or_else(|e| e.into_inner());
            state.suspension_requested = value != 0;
            if state.suspension_requested {
                state.suspended = true;
            }
        }
        0x10001 => super::options::AUTO_WATCH.store(value != 0, Release),
        _ => unreachable!(),
    }
}

/// Resume write-watch queries after the suspension option is cleared.
#[unsafe(export_name = "XMemResumeWriteWatch")]
pub extern "system" fn resume_write_watch() -> i32 {
    let mut state = WATCH_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.suspension_requested {
        return 0;
    }
    state.suspended = false;
    1
}

/// Query dirty pages for a desktop write-watch allocation.
///
/// # Safety
/// The base must identify a write-watch reservation in this process. Output
/// pointers and their capacity must satisfy the Windows GetWriteWatch ABI.
#[unsafe(export_name = "XMemGetWriteWatch")]
pub unsafe extern "system" fn get_write_watch(
    flags: u32,
    base: *const c_void,
    bytes: usize,
    addresses: *mut *mut c_void,
    count: *mut usize,
    granularity: *mut u32,
) -> u32 {
    if WATCH_STATE.lock().unwrap_or_else(|e| e.into_inner()).suspended {
        // The console returns ERROR_CANTOPEN (1003) without modifying outputs.
        return 1003;
    }
    // A watch XMem keeps for the D3D12 provider is not the title's to read.
    if super::physical_pages::tracking::provider_watched(base.addr()) {
        return windows_sys::Win32::Foundation::ERROR_INVALID_PARAMETER;
    }
    // The console forwards all six arguments to the host when not suspended.
    // SAFETY: the arguments meet GetWriteWatch's contract (`# Safety`), and a watch XMem keeps for itself was
    // refused above.
    unsafe { GetWriteWatch(flags, base, bytes, addresses, count, granularity) }
}

/// Clear write-watch records for a region. A suspended watch returns
/// `ERROR_CANTOPEN` (1003) and does not call the host.
///
/// # Safety
/// `base` and `bytes` must describe a write-watch allocation the caller owns,
/// the same contract as the host reset.
#[unsafe(export_name = "XMemResetWriteWatch")]
pub unsafe extern "system" fn reset_write_watch(base: *const c_void, bytes: usize) -> u32 {
    if WATCH_STATE.lock().unwrap_or_else(|e| e.into_inner()).suspended {
        return 1003;
    }
    if super::physical_pages::tracking::provider_watched(base.addr()) {
        return windows_sys::Win32::Foundation::ERROR_INVALID_PARAMETER;
    }
    // SAFETY: `base` and `bytes` describe the title's own write-watch allocation (`# Safety`); XMem's own
    // watches were refused above.
    unsafe { windows_sys::Win32::System::Memory::ResetWriteWatch(base, bytes) }
}

// Memory types select independent CPU cache and graphics page permissions.
fn guest_protect(kind: u32) -> u32 {
    PAGE_READWRITE
        | match kind {
            1 => 0x2400,
            2 => 0x1400,
            3 => 0x22000,
            4 => 0x1000,
            5 => 0x50400,
            6 => 0x70000,
            8 => 0x400,
            9 => 0x200,
            10 => 0x62000,
            11 => 0x8000,
            12 => 0x10400,
            _ => 0,
        }
}

fn heap_attributes(base: usize) -> Option<(u32, usize, bool, u64, usize)> {
    if let Some(a) = DIRECT.lock().unwrap_or_else(|e| e.into_inner()).get(&base) {
        return Some((a.kind, a.page, a.below_4gb, a.tag, a.extent));
    }
    if let Some(&(_, kind, page)) = PLACEMENTS.lock().unwrap_or_else(|e| e.into_inner()).get(&base) {
        return Some((kind, page, false, 0, 0));
    }
    super::pools::arena_kind(base).map(|kind| (kind, 65536, false, 0, 0))
}

/// Query the host range together with the Xbox attributes of its backing.
///
/// # Safety
/// `information` must be null or point to 64 writable bytes, aligned for
/// `VirtualInfo` as a C caller's record is.
#[unsafe(export_name = "XMemVirtualQuery")]
pub unsafe extern "system" fn virtual_query(
    process: HANDLE,
    address: *const c_void,
    information: *mut VirtualInfo,
) -> i32 {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_PRIVATE, VirtualQueryEx};
    if information.is_null() {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut area = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQueryEx only reads the process's address space map; `area` is a local of the size
    // passed.
    if unsafe { VirtualQueryEx(process, address, &mut area, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return 0;
    }
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetProcessId};
    // SAFETY: these functions only read process identity.
    let current = unsafe { GetProcessId(process) == GetCurrentProcessId() };
    let Some(title_id) = super::partitions::title_partition_id() else { return 0 };
    if current && area.State == MEM_FREE {
        super::title_memory::forget_free_range(area.BaseAddress.addr(), area.RegionSize);
    }
    let mut flags = u64::from(area.PartitionId == title_id);
    let mut tag = 0;
    let mut state = area.State;
    let heap = (current && area.Type == MEM_PRIVATE).then(|| heap_attributes(area.AllocationBase.addr())).flatten();
    if let Some((kind, page, low, direct_tag, extent)) = heap {
        let graphics = matches!(kind, 1..=6 | 10..=12);
        flags = if low && graphics {
            7
        } else if graphics {
            3
        } else {
            1
        };
        state |= regions::page_bits(page);
        area.AllocationProtect = guest_protect(kind);
        if area.State == MEM_COMMIT {
            area.Protect |= area.AllocationProtect & !0x1ff;
            tag = direct_tag;
            if tag != 0
                && area.AllocationBase.addr() + extent == area.BaseAddress.addr() + area.RegionSize
                && super::shared_pages::region(area.AllocationBase.addr()).is_ok_and(|first| first.RegionSize == extent)
            {
                area.BaseAddress = area.AllocationBase;
                area.RegionSize = extent;
            }
            flags |= (tag & 0xffffff) << 40;
        }
    } else if let Some((end, attrs)) = current.then(|| regions::lookup(address.addr(), &area)).flatten() {
        flags = attrs.flags & !TAG;
        area.AllocationBase = attrs.base as _;
        area.AllocationProtect = attrs.allocation_protect;
        area.RegionSize = area.RegionSize.min(end - area.BaseAddress.addr());
        state |= attrs.page;
        if attrs.watch {
            state |= MEM_WRITE_WATCH;
        }
        if area.State == MEM_COMMIT {
            let mut tag_bits = attrs.flags & TAG;
            if attrs.aperture {
                let base = area.BaseAddress.addr();
                if let Some((bits, end)) = super::physical_pages::mapped_tag(address.addr(), base + area.RegionSize) {
                    tag_bits = bits;
                    area.RegionSize = end - base;
                }
                area.Protect = attrs.protect;
                area.Type = MEM_PRIVATE;
            } else {
                // VirtualProtect and one-shot PAGE_GUARD can change CPU access after allocation.
                area.Protect |= attrs.protect & !0x1ff;
            }
            flags |= tag_bits;
            tag = regions::query_tag(tag_bits);
        }
    } else if current && area.Type == MEM_PRIVATE && area.AllocationProtect == PAGE_READWRITE {
        let mut page = ptr::null_mut();
        let mut count = 1;
        let mut granularity = 0;
        let previous = crate::last_error();
        // SAFETY: all outputs are valid for a single-address, non-resetting watch query.
        if unsafe { GetWriteWatch(0, area.BaseAddress, 4096, &mut page, &mut count, &mut granularity) } == 0 {
            state |= MEM_WRITE_WATCH;
        }
        crate::set_last_error(previous);
    }
    // The guest ABI clears the partition-id slot and all padding. Build the
    // record in place so a Rust struct copy cannot leave padding unspecified.
    // SAFETY: `information` is non-null (checked above), aligned and writable for the whole record (`#
    // Safety`).
    unsafe {
        information.cast::<u8>().write_bytes(0, size_of::<VirtualInfo>());
        let out = &mut (*information).memory;
        out.BaseAddress = area.BaseAddress;
        out.AllocationBase = area.AllocationBase;
        out.AllocationProtect = area.AllocationProtect;
        out.RegionSize = area.RegionSize;
        out.State = state;
        out.Protect = area.Protect;
        out.Type = area.Type;
        (*information).console_flags = flags;
        (*information).console_tag = tag;
    }
    1
}

/// Reserve or commit CPU memory for the binned allocator and physical-page apertures.
///
/// # Safety
/// A nonnull address must identify a range the caller is entitled to reserve or
/// commit in this process. The caller owns successful reservations and releases
/// them through VirtualFree.
#[unsafe(export_name = "XMemVirtualAlloc")]
pub unsafe extern "system" fn virtual_alloc(
    address: *mut c_void,
    bytes: usize,
    allocation_type: u32,
    profile: u64,
    protect: u32,
) -> *mut c_void {
    use windows_sys::Win32::Foundation::ERROR_INVALID_ADDRESS;
    use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER};

    let reserve = allocation_type & (MEM_RESERVE | MEM_REPLACE_PLACEHOLDER) != 0 || address.is_null();
    let commit = allocation_type & MEM_COMMIT != 0;
    let placeholder = allocation_type & MEM_RESERVE_PLACEHOLDER != 0;
    let replace = allocation_type & MEM_REPLACE_PLACEHOLDER != 0;
    let mappable = profile & 0x20 != 0;
    let graphics = matches!(profile & 7, 3 | 7);
    let explicit_watch = allocation_type & MEM_WRITE_WATCH != 0;
    let mut page_bits = allocation_type & PAGES_64K;
    let size_mode_valid = matches!(page_bits, 0 | PAGES_64K | PAGES_2M);
    let allowed_types = MEM_RESERVE
        | MEM_COMMIT
        | MEM_WRITE_WATCH
        | MEM_TOP_DOWN
        | MEM_RESERVE_PLACEHOLDER
        | MEM_REPLACE_PLACEHOLDER
        | PAGES_64K;
    let cpu_protect = protect & 0x1ff;
    let gpu_access = protect & 0x1f800;
    let cpu_valid = matches!(
        cpu_protect & !PAGE_GUARD,
        PAGE_NOACCESS | PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE
    ) && cpu_protect != (PAGE_NOACCESS | PAGE_GUARD)
        && protect & 0x600 != 0x600;
    let gpu_valid = if placeholder {
        protect == PAGE_NOACCESS
    } else if graphics {
        gpu_access.count_ones() == 1
    } else {
        protect & !0x7ff == 0
    };
    if bytes == 0
        || !size_mode_valid
        || allocation_type & !allowed_types != 0
        || allocation_type & (MEM_COMMIT | MEM_RESERVE) == 0
        || !matches!(profile & 7, 1 | 3 | 7)
        || !matches!(profile & 0x380, 0 | 0x80 | 0x180 | 0x280 | 0x380)
        || profile & !(TAG | 0x73e7) != 0
        || protect & !0x7ffff != 0
        || !cpu_valid
        || !gpu_valid
        || (explicit_watch && !reserve)
        || (placeholder && (commit || replace || mappable || page_bits != 0))
        || (replace && address.is_null())
        || (mappable && (!reserve || commit || page_bits == 0))
    {
        crate::set_last_error(ERROR_NOT_SUPPORTED);
        return ptr::null_mut();
    }
    let existing = if reserve {
        None
    } else {
        super::shared_pages::region(address.addr())
            .ok()
            .and_then(|host| regions::lookup(address.addr(), &host))
            .map(|(_, attrs)| attrs)
    };
    if let Some(attrs) = existing {
        if page_bits != 0 && page_bits != attrs.page {
            crate::set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null_mut();
        }
        page_bits = attrs.page;
    }
    let page = regions::page_bytes(page_bits);
    let alignment = if placeholder || profile & 0x40 != 0 { 2 << 20 } else { page };
    let granularity = if reserve { alignment.max(65536) } else { page };
    let start = address.addr() & !(granularity - 1);
    let Some(end) = address.addr().checked_add(bytes).and_then(|v| v.checked_next_multiple_of(page)) else {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let limit = if profile & 7 == 7 {
        u32::MAX as usize
    } else if profile & 0x7000 != 0 {
        (1usize << (47 - ((profile >> 12) & 7))) - 1
    } else {
        usize::MAX
    };
    if end - 1 > limit
        || (start == 0 && !address.is_null())
        || (replace && (start != address.addr() || end - start != bytes))
    {
        crate::set_last_error(ERROR_INVALID_ADDRESS);
        return ptr::null_mut();
    }
    let extent = end - start;
    let aperture =
        placeholder || mappable || (reserve && !commit && graphics && protect == 0x801 && page_bits == PAGES_64K);
    let guest_watch = explicit_watch || (reserve && graphics && !aperture && super::options::auto_watch_available());
    // A committed graphics heap can be XMem's pages, mapped as the title could have mapped them itself.
    let mut heap = reserve
        && commit
        && graphics
        && !aperture
        && !replace
        && !guest_watch
        && super::physical_pages::graphics_heaps::wanted(profile, page, cpu_protect);
    // Committing what a heap already maps changes nothing.
    let in_heap = !reserve
        && commit
        && super::physical_pages::graphics_heaps::heap_at(start).is_some_and(|(_, heap_end)| end <= heap_end);
    // These graphics heaps supply texture bytes to the D3D12 provider. A host-only
    // watch lets it skip unchanged bytes without exposing dirty bits to the title.
    let provider_watch = reserve
        && commit
        && !guest_watch
        && cpu_protect == PAGE_READWRITE
        && (graphics || (profile & 0x380 != 0 && page_bits != 0))
        && super::physical_pages::tracking::plain_watch_flag() != 0;
    let host_protect = if aperture { PAGE_NOACCESS } else { cpu_protect };
    let mut kind = allocation_type & (MEM_TOP_DOWN | MEM_COMMIT | MEM_RESERVE);
    if reserve {
        kind |= MEM_RESERVE;
    }
    if aperture {
        kind |= MEM_RESERVE_PLACEHOLDER;
    } else if replace {
        kind |= MEM_REPLACE_PLACEHOLDER;
    }
    if guest_watch || provider_watch {
        kind |= MEM_WRITE_WATCH;
    }
    let allocate = |kind, host_protect| {
        // SAFETY: a supplied range belongs to the caller; the OS validates reservation/commit boundaries.
        unsafe { allocate_range(start as _, extent, kind, host_protect, alignment, limit) }
    };
    let mut result = if heap {
        let reserved =
            allocate(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | (allocation_type & MEM_TOP_DOWN), PAGE_NOACCESS);
        if !reserved.is_null() {
            let effective_type = allocation_type | MEM_RESERVE;
            super::physical_pages::record_allocation(
                reserved.addr(),
                extent,
                Some((extent, true)),
                profile,
                effective_type,
                protect,
            );
        }
        if !reserved.is_null() && super::physical_pages::graphics_heaps::fill(reserved.addr(), extent, profile) {
            reserved
        } else {
            if !reserved.is_null() {
                use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
                // SAFETY: the empty placeholder reserved just above.
                unsafe { VirtualFree(reserved, 0, MEM_RELEASE) };
            }
            heap = false;
            allocate(kind, host_protect)
        }
    } else if in_heap {
        start as *mut c_void
    } else if replace && mappable {
        super::shared_pages::replace_aperture(address, extent)
    } else {
        allocate(kind, host_protect)
    };
    let mut provider_watch = provider_watch;
    if result.is_null() && provider_watch {
        let first_error = crate::last_error();
        result = allocate(kind & !MEM_WRITE_WATCH, host_protect);
        if result.is_null() {
            crate::set_last_error(first_error);
        } else {
            super::physical_pages::tracking::plain_watch_refused();
        }
        provider_watch = false;
    }
    let provider_watch = provider_watch && !heap;
    let aperture = aperture || heap;
    if !result.is_null() {
        let effective_type = allocation_type | if reserve { MEM_RESERVE } else { 0 };
        if reserve && !heap {
            let cpu_view = (mappable && !graphics) || replace;
            let aperture_info = aperture.then_some((extent, cpu_view));
            super::physical_pages::record_allocation(
                result.addr(),
                extent,
                aperture_info,
                profile,
                effective_type,
                protect,
            );
        }
        if reserve {
            super::physical_pages::tracking::allocated(result.addr(), extent, provider_watch);
        }
        let flags = existing.map_or(profile, |a| a.flags);
        let optimal = match flags & 0x380 {
            0x280 | 0x380 => true,
            0x80 | 0x180 => false,
            _ => flags & 3 == 3,
        };
        super::title_memory::virtual_allocation(
            result.addr(),
            extent,
            effective_type,
            aperture || existing.is_some_and(|a| a.aperture),
            optimal,
        );
        if let Ok(host) = super::shared_pages::region(result.addr()) {
            let mut attrs = existing.unwrap_or(Attributes {
                base: host.AllocationBase.addr(),
                reservation_end: reserve.then_some(result.addr() + extent),
                flags: profile & !TAG,
                page: page_bits,
                allocation_protect: if reserve { protect } else { host.AllocationProtect },
                host_allocation_protect: host.AllocationProtect,
                protect,
                watch: guest_watch,
                aperture,
            });
            attrs.flags = (attrs.flags & !TAG) | if commit { profile & TAG } else { 0 };
            // CPU cache policy belongs to the reservation, including when a later commit omits it.
            attrs.protect = (protect & !0x600) | (attrs.allocation_protect & 0x600);
            regions::record(result.addr(), result.addr() + extent, attrs);
        }
    }
    super::diagnostics::watch("XMemVirtualAlloc", result as usize, bytes, || {
        format!("requested={address:p} type={allocation_type:#x} profile={profile:#x} protect={protect:#x}")
    });
    result
}

/// # Safety
/// A fixed-address commit or replacement must target memory owned by the caller.
unsafe fn allocate_range(
    address: *mut c_void,
    bytes: usize,
    kind: u32,
    protect: u32,
    alignment: usize,
    limit: usize,
) -> *mut c_void {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_EXTENDED_PARAMETER_0, MEM_EXTENDED_PARAMETER_1,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MemExtendedParameterAddressRequirements, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let constrained = address.is_null() && (alignment > 65536 || limit != usize::MAX);
    if !constrained && kind & (MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER) == 0 {
        // SAFETY: the supplied range meets the caller's contract.
        return unsafe { VirtualAlloc(address, bytes, kind, protect) };
    }
    let mut req = MEM_ADDRESS_REQUIREMENTS {
        Alignment: alignment.max(65536),
        HighestEndingAddress: if limit == usize::MAX { ptr::null_mut() } else { limit as _ },
        ..Default::default()
    };
    let mut param = MEM_EXTENDED_PARAMETER {
        Anonymous1: MEM_EXTENDED_PARAMETER_0 { _bitfield: MemExtendedParameterAddressRequirements as u64 },
        Anonymous2: MEM_EXTENDED_PARAMETER_1 { Pointer: (&raw mut req).cast() },
    };
    // SAFETY: a fixed range meets the caller's contract. With an OS-selected address the
    // optional requirements and parameter are valid for the duration of the call.
    unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            address,
            bytes,
            kind,
            protect,
            if constrained { &raw mut param } else { ptr::null_mut() },
            u32::from(constrained),
        )
    }
}
