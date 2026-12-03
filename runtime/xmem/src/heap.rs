//! Win32 heap notifications and committed-byte counters.
use core::{ffi::c_void, mem::size_of, ptr};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, RwLock};
use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, ERROR_NO_MORE_ITEMS, HANDLE};
use windows_sys::Win32::System::Memory::{
    HeapAlloc, HeapFree, HeapLock, HeapUnlock, HeapWalk, MEMORY_BASIC_INFORMATION, PROCESS_HEAP_ENTRY, VirtualQuery,
};
use windows_sys::Win32::System::SystemServices::{PROCESS_HEAP_ENTRY_BUSY, PROCESS_HEAP_REGION};

// Live title-heap allocations, so the ledger releases exactly what it charged.
// The title heap is the process heap, which also holds memory the title and the
// host allocated directly; those pointers are never in this map.
static TRACKED: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(Default::default);

type Allocated = unsafe extern "system" fn(HANDLE, u32, usize, *mut c_void);
type Reallocated = unsafe extern "system" fn(HANDLE, u32, *mut c_void, *mut c_void, usize);
type Freed = unsafe extern "system" fn(HANDLE, u32, *mut c_void);

#[derive(Clone, Copy)]
struct Hooks {
    allocated: Option<Allocated>,
    _reallocated: Option<Reallocated>,
    freed: Option<Freed>,
}

static HOOKS: RwLock<Hooks> = RwLock::new(Hooks { allocated: None, _reallocated: None, freed: None });

/// Register the title's heap tracking hooks, replacing any before.
///
/// # Safety
///
/// Each hook must be safe to call, from any thread, with the heap, flags,
/// size and block of each title-heap allocation or free, until replaced.
#[unsafe(export_name = "XMemSetWin32HeapTrackingHooks")]
unsafe extern "system" fn set_hooks(
    allocated: Option<Allocated>,
    reallocated: Option<Reallocated>,
    freed: Option<Freed>,
) {
    *HOOKS.write().unwrap_or_else(|e| e.into_inner()) = Hooks { allocated, _reallocated: reallocated, freed };
}

/// # Safety
///
/// `heap` must be a live heap of this process.
pub(super) unsafe fn allocate(heap: HANDLE, bytes: usize) -> *mut c_void {
    // SAFETY: `heap` is a live heap of this process (`# Safety`).
    let p = unsafe { HeapAlloc(heap, 0, bytes) };
    if !p.is_null() {
        let mut tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(previous) = tracked.insert(p.addr(), bytes) {
            super::title_memory::release(previous);
        }
        super::title_memory::charge(bytes);
    }
    let callback = HOOKS.read().unwrap_or_else(|e| e.into_inner()).allocated;
    if let Some(callback) = callback {
        // SAFETY: the title registered this hook for every title-heap allocation (`set_hooks`' `# Safety`).
        unsafe { callback(heap, 0, bytes, p) };
    }
    p
}

/// # Safety
///
/// `heap` must be a live heap of this process, and `p` null or a block of it
/// that nothing uses any more.
pub(super) unsafe fn free(heap: HANDLE, p: *mut c_void) {
    if !p.is_null() {
        let mut tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = tracked.remove(&p.addr()) {
            super::title_memory::release(bytes);
        }
    }
    // SAFETY: `p` is a block of `heap` that the caller no longer uses (`# Safety`).
    unsafe { HeapFree(heap, 0, p) };
    let callback = HOOKS.read().unwrap_or_else(|e| e.into_inner()).freed;
    if let Some(callback) = callback {
        // SAFETY: the title registered this hook for every title-heap free (`set_hooks`' `# Safety`).
        unsafe { callback(heap, 0, p) };
    }
}

#[repr(C)]
struct ExtendedQuery {
    process: HANDLE,
    heap: HANDLE,
    level: u32,
    callback: unsafe extern "system" fn(*const u8, *mut NativeStats) -> i32,
    context: *mut NativeStats,
    information: [usize; 6],
}

#[derive(Default)]
struct NativeStats {
    bytes: [usize; 2],
    received: bool,
}

/// The extended heap query's callback.
///
/// # Safety
///
/// `item` must point to a heap information record that starts with its level
/// and its size, and `out` to the `NativeStats` given as the query's context.
unsafe extern "system" fn segment_counters(item: *const u8, out: *mut NativeStats) -> i32 {
    // The callback item starts with Level and Size. SegmentCommitSize and
    // LargeAllocCommitSize are in its segment-heap statistics extension.
    // SAFETY: `item` starts with its 4-byte level and its size at offset 8 (`# Safety`).
    if unsafe { item.cast::<u32>().read_unaligned() } == 0x8000_0000
        // SAFETY: `item` starts with its 4-byte level and its size at offset 8 (`# Safety`).
        && unsafe { item.add(8).cast::<usize>().read_unaligned() } >= 0xa8
    {
        // SAFETY: the record is at least `0xa8` bytes (checked above), and `out` is the `NativeStats` the
        // query passed (`# Safety`).
        unsafe {
            (*out).bytes =
                [item.add(0x80).cast::<usize>().read_unaligned(), item.add(0xa0).cast::<usize>().read_unaligned()];
            (*out).received = true;
        }
    }
    0
}

#[link(name = "ntdll")]
unsafe extern "system" {
    unsafe fn RtlQueryHeapInformation(
        heap: HANDLE,
        class: u32,
        buffer: *mut ExtendedQuery,
        size: usize,
        needed: *mut usize,
    ) -> i32;
}

/// # Safety
///
/// `heap` must be null or a live heap of this process, and `out` null or
/// writable for two `usize`s.
#[unsafe(export_name = "XMemGetWin32HeapStatistics")]
unsafe extern "system" fn statistics(heap: HANDLE, out: *mut [usize; 2]) -> i32 {
    if heap.is_null() || out.is_null() {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let previous_error = crate::last_error();
    let mut native = NativeStats::default();
    let mut query = ExtendedQuery {
        // SAFETY: GetCurrentProcess returns a pseudo-handle and has no preconditions.
        process: unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() },
        heap,
        level: 0x8000_0000,
        callback: segment_counters,
        context: &raw mut native,
        information: [0; 6],
    };
    // On Windows this is the same query and callback shape as the Xbox DLL.
    // Wine can leave the extended query unimplemented; its regular heap walk
    // provides region commits and separate large virtual blocks. An NT heap,
    // which HeapCreate makes on desktop Windows, answers the query too but
    // leaves the segment-heap counters at zero. Every heap commits something,
    // so walk it instead.
    // SAFETY: `query` is a local of the size passed; its callback is `segment_counters`, and its context the
    // local `native`, which outlives the call.
    let status =
        unsafe { RtlQueryHeapInformation(ptr::null_mut(), 2, &mut query, size_of::<ExtendedQuery>(), ptr::null_mut()) };
    if status >= 0 && native.received && native.bytes[0] != 0 {
        // SAFETY: `out` is non-null (checked above) and writable for two `usize`s (`# Safety`); the write is
        // unaligned.
        unsafe { out.write_unaligned(native.bytes) };
        return 1;
    }
    // SAFETY: `heap` is non-null (checked above) and a live heap (`# Safety`).
    if unsafe { HeapLock(heap) } == 0 {
        return 0;
    }
    let mut entry = PROCESS_HEAP_ENTRY::default();
    let mut totals = [0; 2];
    let error = loop {
        // SAFETY: `heap` is locked (above) and live, and `entry` is the local the walk keeps its place in.
        if unsafe { HeapWalk(heap, &mut entry) } == 0 {
            let error = crate::last_error();
            break if error == ERROR_NO_MORE_ITEMS { 0 } else { error };
        }
        if u32::from(entry.wFlags) & PROCESS_HEAP_REGION != 0 {
            // SAFETY: `PROCESS_HEAP_REGION` says the union holds the region variant.
            totals[0] += unsafe { entry.Anonymous.Region.dwCommittedSize } as usize;
        } else if u32::from(entry.wFlags) & PROCESS_HEAP_ENTRY_BUSY != 0 && entry.iRegionIndex >= 64 {
            // Large heap blocks have a separate virtual allocation. Include the
            // committed prefix and allocator headers in its backing size.
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: VirtualQuery only reads the address space map; `info` is a local of the size passed.
            if unsafe { VirtualQuery(entry.lpData, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break crate::last_error();
            }
            totals[1] += info.RegionSize;
        }
    };
    // SAFETY: `heap` was locked above.
    unsafe { HeapUnlock(heap) };
    if error != 0 {
        crate::set_last_error(error);
        return 0;
    }
    // SAFETY: `out` is non-null (checked above) and writable for two `usize`s (`# Safety`); the write is
    // unaligned.
    unsafe { ptr::write_unaligned(out, totals) };
    crate::set_last_error(previous_error);
    1
}

const HEAP_TAG: u32 = 7;
const HEAP_TAG_BYTES: usize = 8;

/// Store an 8-byte heap tag. A longer name is clipped. A null name with a
/// non-zero size is rejected.
///
/// # Safety
/// `name` must be readable for `bytes` when `bytes` is non-zero. `heap` must be
/// a heap in this process or null.
#[unsafe(export_name = "XMemSetWin32HeapName")]
pub unsafe extern "system" fn set_heap_name(heap: HANDLE, name: *const u8, bytes: usize) -> i32 {
    if name.is_null() && bytes != 0 {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut tag = [0u8; HEAP_TAG_BYTES];
    let copy = bytes.min(HEAP_TAG_BYTES);
    if copy != 0 {
        // SAFETY: the caller supplied `copy` readable name bytes, and `copy` fits `tag`.
        unsafe { name.copy_to_nonoverlapping(tag.as_mut_ptr(), copy) };
    }
    // SAFETY: `tag` is 8 initialized bytes. The host validates the heap handle.
    unsafe {
        windows_sys::Win32::System::Memory::HeapSetInformation(
            heap,
            HEAP_TAG.cast_signed(),
            tag.as_ptr().cast(),
            HEAP_TAG_BYTES,
        )
    }
}

/// Copy the stored heap tag into `name`. A zero capacity is invalid.
///
/// # Safety
/// `name` must have room for `bytes` when non-zero. `written` must be null or
/// point at one writable `usize`.
#[unsafe(export_name = "XMemGetWin32HeapName")]
pub unsafe extern "system" fn get_heap_name(heap: HANDLE, name: *mut u8, bytes: usize, written: *mut usize) -> i32 {
    if bytes == 0 {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut tag = [0u8; HEAP_TAG_BYTES];
    let mut returned = 0usize;
    // SAFETY: `tag` holds 8 writable bytes. The host validates the heap handle.
    let ok = unsafe {
        windows_sys::Win32::System::Memory::HeapQueryInformation(
            heap,
            HEAP_TAG.cast_signed(),
            tag.as_mut_ptr().cast(),
            HEAP_TAG_BYTES,
            &mut returned,
        )
    };
    if ok == 0 {
        return 0;
    }
    let length = tag.iter().position(|&byte| byte == 0).unwrap_or(HEAP_TAG_BYTES);
    let keep = length.min(bytes - 1);
    // SAFETY: `keep` is within both the tag and the caller buffer, and one extra byte remains.
    unsafe {
        if keep != 0 {
            tag.as_ptr().copy_to_nonoverlapping(name, keep);
        }
        name.add(keep).write(0);
        if !written.is_null() {
            written.write_unaligned(keep + 1);
        }
    }
    1
}
