//! CPU-backed Xbox default allocations. Callers retain ownership until the matching free.
//!
//! # Memory contract
//!
//! Every range xmem maps, commits, protects, decommits or releases is title
//! memory: a reservation xmem made (the 64 KiB aperture, placements, direct and
//! device pages) or a block it handed the title, which the title passes back.
//! No Rust value lives there: Rust code reaches title memory only through raw
//! pointers, while a call the title made runs. Changing those ranges therefore
//! cannot invalidate a Rust reference, and the OS refuses a call on a range in
//! the wrong state, which xmem returns as an error. As on the console, a title
//! must not free memory that it, or GPU work it submitted, still uses. The
//! helpers that take a bare address rely on their callers in this crate to pass
//! only title memory. SAFETY comments call all this "the memory contract".
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
#![cfg_attr(
    not(test),
    deny(
        clippy::undocumented_unsafe_blocks,
        clippy::unwrap_used,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_lossless
    )
)]
// TuxBox runs on 64-bit hosts only, so a u64 converts to usize without loss
// (`usize::try_from(..).expect("64-bit usize")` cannot fail).
const _: () = assert!(usize::BITS == 64);

mod console_memory;
mod diagnostics;
mod heap;
mod history;
mod options;
mod partitions;
mod physical_pages;
mod pools;
mod shared_pages;
mod title_memory;
// Step 3e: used by the video-memory homes of title pages, which come next.
#[allow(dead_code)]
mod unix_calls;
mod virtual_memory;

use core::{ffi::c_void, ptr};
use std::sync::{LazyLock, RwLock};

use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, SetLastError};
use windows_sys::Win32::System::Memory::{GetProcessHeap, HEAP_NO_SERIALIZE, HeapCreate};

// Series audio working memory uses 64 KiB aligned, CPU-writable pages.
const AUDIO_PLACEMENT: u64 = 0xf081_4000;
const DISPLAY_PLACEMENT: u64 = 0x3080_8000;
const PLACEMENT: u64 = 0x3080_4000;

type AllocateHook = unsafe extern "system" fn(usize, u64) -> *mut c_void;
type FreeHook = unsafe extern "system" fn(*mut c_void, u64);

#[derive(Clone, Copy)]
struct AllocationHooks {
    allocate: AllocateHook,
    release: Option<FreeHook>,
}

// Publish the pair together and release the read lock before invoking a guest
// callback, so a callback can replace hooks without deadlocking.
static ALLOCATION_HOOKS: LazyLock<RwLock<Option<AllocationHooks>>> = LazyLock::new(|| {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    // SAFETY: a null name asks for the process image, which stays loaded.
    let module = unsafe { GetModuleHandleW(ptr::null()) };
    // SAFETY: `module` is the process image and the name a NUL-terminated literal.
    let exported = unsafe { GetProcAddress(module, c"__XMemAllocationHooks__".as_ptr().cast()) };
    // The optional PE data export is a pair of function pointers, valid for
    // the process lifetime. A title can replace or clear it with SetAllocationHooks.
    let hooks = exported.and_then(|symbol| {
        #[repr(C)]
        struct TitleHooks {
            allocate: Option<AllocateHook>,
            release: Option<FreeHook>,
        }
        // SAFETY: the export, when a title has one, is a pair of function pointers that live as long as the
        // process (above); the read is unaligned.
        let pair = unsafe { (symbol as *const TitleHooks).read_unaligned() };
        Some(AllocationHooks { allocate: pair.allocate?, release: Some(pair.release?) })
    });
    RwLock::new(hooks)
});

/// The calling thread's last Win32 error code.
fn last_error() -> u32 {
    // SAFETY: GetLastError only reads the calling thread's error code.
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

/// Set the calling thread's last Win32 error code, as the title reads it.
fn set_last_error(code: u32) {
    // SAFETY: SetLastError only writes the calling thread's error code.
    unsafe { SetLastError(code) }
}

/// Return this provider's host-backed title heap handle.
#[unsafe(export_name = "XMemGetTitleHeap")]
#[must_use]
pub extern "system" fn get_title_heap() -> *mut c_void {
    // SAFETY: GetProcessHeap takes no arguments and returns this process's heap.
    unsafe { GetProcessHeap() }
}

/// Create an ordinary CPU heap with the observed title-partition flags.
/// Partition-specific and caller-supplied backing modes remain unsupported.
#[unsafe(export_name = "XMemCreateWin32Heap")]
pub extern "system" fn create_win32_heap(flags: u64, base: *mut c_void) -> *mut c_void {
    let mode = flags & !0x8000;
    if mode > 7 {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    if mode & 2 != 0 && (mode != 2 || base.is_null() || (base as usize) & 0xfff != 0) {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let host_flags = match mode {
        0 => HEAP_NO_SERIALIZE,
        4 => 0,
        _ => {
            crate::set_last_error(ERROR_NOT_SUPPORTED);
            return ptr::null_mut();
        }
    };
    // SAFETY: A zero initial and maximum size requests a private growable heap.
    unsafe { HeapCreate(host_flags, 0, 0) }
}

/// Install callbacks as a pair. A null allocator restores both defaults.
///
/// # Safety
/// Nonnull callbacks must obey the Xbox allocation ABI and remain valid until
/// no in-flight allocation or free call can invoke them.
#[unsafe(export_name = "XMemSetAllocationHooks")]
pub unsafe extern "system" fn set_allocation_hooks(allocate: Option<AllocateHook>, release: Option<FreeHook>) {
    let mut hooks = ALLOCATION_HOOKS.write().unwrap_or_else(|e| e.into_inner());
    *hooks = allocate.map(|allocate| AllocationHooks { allocate, release });
}

/// Allocate through the installed callback or the default provider.
#[unsafe(export_name = "XMemAlloc")]
pub extern "system" fn alloc(bytes: usize, attributes: u64) -> *mut c_void {
    let hooks = *ALLOCATION_HOOKS.read().unwrap_or_else(|e| e.into_inner());
    let result = match hooks {
        // SAFETY: Installing the callback requires the caller to keep it valid.
        Some(hooks) => unsafe { (hooks.allocate)(bytes, attributes) },
        None => alloc_default(bytes, attributes),
    };
    if options::VERIFY.load(std::sync::atomic::Ordering::Acquire) {
        options::validate(result, bytes, attributes);
    }
    result
}

/// Release through the installed callback or the default provider.
///
/// # Safety
/// The pointer and attributes must satisfy the currently installed free callback.
#[unsafe(export_name = "XMemFree")]
pub unsafe extern "system" fn free(memory: *mut c_void, attributes: u64) {
    let hooks = *ALLOCATION_HOOKS.read().unwrap_or_else(|e| e.into_inner());
    match hooks {
        // SAFETY: the caller's pointer and attributes meet the installed free hook (`# Safety`), which
        // `set_allocation_hooks`' caller keeps valid.
        Some(AllocationHooks { release: Some(release), .. }) => unsafe { release(memory, attributes) },
        Some(_) => crate::set_last_error(ERROR_INVALID_PARAMETER),
        // SAFETY: with no hooks installed, `free_default` is the installed free, whose contract the caller
        // meets (`# Safety`).
        None => unsafe { free_default(memory, attributes) },
    }
}

/// Encode the four-byte tag in the console allocation tag's high word.
#[unsafe(export_name = "XMemMakeTag")]
#[must_use]
pub extern "system" fn make_tag(fourcc: u32) -> u64 {
    if fourcc == 0 {
        return 0;
    }
    let mut word = 0u32;
    for (index, byte) in fourcc.to_le_bytes().into_iter().enumerate() {
        let value = match byte {
            b'a'..=b'z' => byte - b'a',
            b'A'..=b'Z' => byte - b'A' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'$' => 62,
            _ => 63,
        };
        word |= u32::from(value) << (8 + 6 * index);
    }
    u64::from(word) << 32
}

fn process_heap_attributes(attributes: u64) -> bool {
    // The supplied Xbox DLL routes selector 0 with ordinary CPU allocation
    // types 0..4 and no special alignment bits through its partition heap.
    // The remaining low attribute bits are metadata and do not change this path.
    (attributes >> 29) & 0xf == 0 && attributes & 0x1f00_0000 <= 0x0400_0000 && attributes & 0xc000 == 0
}

fn allocation_kind(attributes: u64) -> u32 {
    ((attributes >> 29) & 15) as u32
}

fn supported_attributes(attributes: u64) -> bool {
    allocation_kind(attributes) <= 12 && (attributes >> 14) & 3 <= 2 && (attributes >> 24) & 31 <= 19
}

/// Allocate guest memory with the selected backing. A null return denotes failure.
#[unsafe(export_name = "XMemAllocDefault")]
#[must_use]
pub extern "system" fn alloc_default(bytes: usize, attributes: u64) -> *mut c_void {
    let result = alloc_default_inner(bytes, attributes);
    diagnostics::watch("XMemAllocDefault", result as usize, bytes, || format!("attributes={attributes:#x}"));
    result
}

fn alloc_default_inner(bytes: usize, attributes: u64) -> *mut c_void {
    if bytes == 0 {
        return ptr::null_mut();
    }
    match attributes {
        // SAFETY: The process heap is valid for this process; HeapAlloc checks the requested size.
        // SAFETY: the process heap lives as long as the process, as `heap::allocate` requires.
        attr if process_heap_attributes(attr) => unsafe { heap::allocate(GetProcessHeap(), bytes) },
        PLACEMENT | AUDIO_PLACEMENT => virtual_memory::allocate_placement(bytes, 0x10000, attributes),
        DISPLAY_PLACEMENT => virtual_memory::allocate_placement(bytes, 0x200000, attributes),
        attr if supported_attributes(attr) => {
            let kind = allocation_kind(attr);
            let result = if pools::eligible(kind, bytes, attr) {
                pools::allocate(kind, bytes, attr)
            } else {
                virtual_memory::allocate_direct(bytes, attr)
            };
            static NOTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if kind != 0 && NOTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                let line =
                    format!("TuxBox xmem: device allocation attributes={attr:#x} bytes={bytes} address={result:p}\0");
                // SAFETY: `line` ends in a NUL (formatted above) and outlives the call.
                unsafe { windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(line.as_ptr()) };
            }
            result
        }
        _ => {
            static NOTED: std::sync::Once = std::sync::Once::new();
            NOTED.call_once(|| {
                let line =
                    format!("TuxBox xmem: unsupported XMemAllocDefault attributes={attributes:#x} bytes={bytes}\0");
                // SAFETY: `line` ends in a NUL (formatted above) and outlives the call.
                unsafe { windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(line.as_ptr()) };
            });
            crate::set_last_error(ERROR_NOT_SUPPORTED);
            ptr::null_mut()
        }
    }
}

/// Release a guest allocation using its original backing.
///
/// # Safety
/// For a supported attribute, a nonnull pointer must be the base of a live allocation
/// returned by `alloc_default` with that attribute. The caller must have exclusive
/// permission to free it, with no further use after release.
#[unsafe(export_name = "XMemFreeDefault")]
pub unsafe extern "system" fn free_default(memory: *mut c_void, attributes: u64) {
    if memory.is_null() && !process_heap_attributes(attributes) {
        return;
    }
    match attributes {
        attr if process_heap_attributes(attr) => {
            // SAFETY: The caller supplies a live allocation from this process heap.
            unsafe { heap::free(GetProcessHeap(), memory) };
        }
        PLACEMENT | DISPLAY_PLACEMENT | AUDIO_PLACEMENT => {
            // SAFETY: The caller supplies the reservation base; MEM_RELEASE requires size zero.
            unsafe { virtual_memory::free_placement(memory) };
        }
        attr if supported_attributes(attr)
            && (virtual_memory::release_direct(memory) || pools::release(allocation_kind(attr), memory.addr())) => {}
        _ => crate::set_last_error(ERROR_NOT_SUPPORTED),
    }
}

/// Return the console title partition's memory statistics.
///
/// Every selector whose top nibble is `0x2` is accepted as a bitmask of the
/// `XMEM_WORKING_SET_*` groups, matching the retail DLL. The provider zeroes the
/// 120-byte result, fills the selected groups from one title ledger, and
/// returns TRUE. Groups with no desktop counterpart stay zero.
///
/// # Safety
/// A nonnull output must point to 120 writable bytes.
#[unsafe(export_name = "XMemGetWorkingSetStatistics")]
pub unsafe extern "system" fn working_set_statistics(selector: u32, out: *mut [u64; 15]) -> i32 {
    if selector & 0xF000_0000 != 0x2000_0000 {
        crate::set_last_error(ERROR_NOT_SUPPORTED);
        return 0;
    }
    if out.is_null() {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let snapshot = title_memory::snapshot();
    let mut result = [0u64; 15];
    if selector & 0x1 != 0 {
        // XMEM_WORKING_SET_TITLE fills every title and GPU-optimal field.
        result[0] = snapshot.limit;
        result[1] = snapshot.used;
        result[5] = snapshot.gpu_limit;
        result[6] = snapshot.gpu_used;
        result[11] = snapshot.peak;
        // StackUsed shares its word with the live 64 KiB physical page count.
        // The provider does not track a guest stack high-water mark.
        result[4] = u64::from(snapshot.physical_pages) << 32;
    }
    // TOOLS, KERNEL_POOL and CPU_PTE have no desktop partition to report, and
    // the console's stack high-water mark is unavailable, so those groups and
    // their words stay zero.
    // SAFETY: The caller provides the complete 120-byte result.
    unsafe { out.write_unaligned(result) };
    if selector & 0x1 != 0 {
        // SAFETY: `out` holds the 120-byte record (checked non-null above, `# Safety`).
        unsafe { publish_graphics_budget(out) };
    }
    1
}

struct GraphicsBudget {
    registered: bool,
    bytes: [u8; 24],
}

static GRAPHICS_BUDGET: std::sync::Mutex<GraphicsBudget> =
    std::sync::Mutex::new(GraphicsBudget { registered: false, bytes: [0; 24] });

/// Record the one-shot 24-byte graphics budget. Later calls are ignored.
/// The first dword is the GPU page-table size, and zero means 20 MiB.
/// The second dword is the frame-preserve size.
///
/// # Safety
/// `config` must be null or point at 24 readable bytes.
#[unsafe(export_name = "XMemRegisterGraphicsMemoryConfiguration")]
pub unsafe extern "system" fn register_graphics_memory(config: *const u8) {
    if config.is_null() {
        return;
    }
    let mut slot = GRAPHICS_BUDGET.lock().unwrap_or_else(|error| error.into_inner());
    if slot.registered {
        return;
    }
    // SAFETY: the caller provided 24 readable bytes and the slot owns the destination.
    unsafe { config.copy_to_nonoverlapping(slot.bytes.as_mut_ptr(), 24) };
    slot.registered = true;
}

/// # Safety
///
/// `out` must be writable for the 120-byte record.
unsafe fn publish_graphics_budget(out: *mut [u64; 15]) {
    let slot = GRAPHICS_BUDGET.lock().unwrap_or_else(|error| error.into_inner());
    if !slot.registered {
        return;
    }
    let page_table = u32::from_le_bytes([slot.bytes[0], slot.bytes[1], slot.bytes[2], slot.bytes[3]]);
    let frame = u32::from_le_bytes([slot.bytes[4], slot.bytes[5], slot.bytes[6], slot.bytes[7]]);
    let page_table = if page_table == 0 { 0x140_0000 } else { page_table };
    // The title record keeps the frame-preserve size at byte 84 and the GPU
    // page-table size at byte 96. Both sit inside the 120-byte result.
    // SAFETY: `out` is writable for the 120-byte record (`# Safety`), and bytes 84..88 and 96..100 lie inside
    // it; the writes are unaligned.
    unsafe {
        let base = out.cast::<u8>();
        base.add(84).cast::<u32>().write_unaligned(frame);
        base.add(96).cast::<u32>().write_unaligned(page_table);
    }
}
