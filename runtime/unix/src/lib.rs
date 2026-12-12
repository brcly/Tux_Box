//! The Linux half of TuxBox's providers under Wine.
//!
//! Wine runs a provider's Windows code with Linux system calls trapped, so
//! what only Linux can do goes through a unix library: XMem loads this one by
//! path (`NtQueryVirtualMemory` class `MemoryWineLoadUnixLibByName`) and calls
//! the entries of [`__wine_unix_call_funcs`] through ntdll's
//! `__wine_unix_call_dispatcher`, each with one argument block.
//!
//! Step 3e of `docs/PERFORMANCE_PLAN.md` uses it to give a title page one
//! home in video memory: the slice of a `GPU_UPLOAD` heap's mapping that holds
//! the page moves onto the title's address (`mremap`), and back.
//!
//! Wine's unix-call interface and its by-name loading were studied from
//! Wine's headers and documentation; nothing is copied from them.
#![cfg(target_os = "linux")]
use core::ffi::{c_int, c_void};
use core::sync::atomic::{AtomicU64, Ordering};

/// Moves whose old address something else mapped before it was held.
static RACES: AtomicU64 = AtomicU64::new(0);

/// The interface version [`version`] reports. XMem refuses any other.
pub const VERSION: u32 = 3;

/// Entry 0: writes [`VERSION`] to a `u32`.
pub const CALL_VERSION: u32 = 0;
/// Entry 1: moves pages, a [`Move`].
pub const CALL_MOVE: u32 = 1;
/// Entry 2: maps fresh zeroed private memory, a [`Fill`].
pub const CALL_FILL: u32 = 2;
/// Entry 3: makes memory readable and writable, a [`Fill`]'s range.
pub const CALL_OPEN: u32 = 3;
/// Entry 4: writes to a `u64` how many moves found their old address taken
/// before it could be held.
pub const CALL_RACES: u32 = 4;

/// Moves `bytes` of mapping from `from` to `to`, replacing whatever `to`
/// mapped. `from` is left held by an inaccessible placeholder: the caller
/// moves something back there later, and `MREMAP_FIXED` would silently
/// unmap any mapping the process made meanwhile in an empty gap.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Move {
    /// Where the mapping is.
    pub from: u64,
    /// Where it goes.
    pub to: u64,
    /// How much of it, a multiple of the host page.
    pub bytes: u64,
}

/// Maps `bytes` of zeroed, private, read-write memory at `at`, replacing
/// whatever was there.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    /// Where the memory goes.
    pub at: u64,
    /// How much, a multiple of the host page.
    pub bytes: u64,
}

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;
const MAP_FIXED: c_int = 0x10;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_NORESERVE: c_int = 0x4000;
const MAP_FIXED_NOREPLACE: c_int = 0x10_0000;
const MREMAP_MAYMOVE: c_int = 1;
const MREMAP_FIXED: c_int = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

unsafe extern "C" {
    fn mremap(old: *mut c_void, old_size: usize, new_size: usize, flags: c_int, ...) -> *mut c_void;
    fn mmap(at: *mut c_void, bytes: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn mprotect(at: *mut c_void, bytes: usize, protection: c_int) -> c_int;
    fn __errno_location() -> *mut c_int;
}

/// The calling thread's `errno`, as Wine's unix calls return a status: zero
/// for success, otherwise the error number.
fn errno() -> u32 {
    // SAFETY: glibc's thread-local errno, always valid on the calling thread.
    let code = unsafe { *__errno_location() };
    u32::try_from(code).unwrap_or(u32::MAX).max(1)
}

/// Moves a mapping (`CALL_MOVE`).
///
/// # Safety
///
/// `args` points to a [`Move`] whose `from` maps `bytes` the caller owns, and
/// `to` is page-aligned memory the caller owns too: both change under it.
pub unsafe extern "C" fn move_pages(args: *mut c_void) -> u32 {
    // SAFETY: the caller passes a `Move` (`# Safety`).
    let call = unsafe { args.cast::<Move>().read() };
    let (Ok(bytes), Ok(from), Ok(to)) =
        (usize::try_from(call.bytes), usize::try_from(call.from), usize::try_from(call.to))
    else {
        return 22;
    };
    // SAFETY: both ranges belong to the caller (`# Safety`); the kernel checks the rest.
    let moved = unsafe { mremap(from as *mut c_void, bytes, bytes, MREMAP_MAYMOVE | MREMAP_FIXED, to as *mut c_void) };
    if moved == MAP_FAILED {
        return errno();
    }
    // SAFETY: maps only where nothing is mapped (`MAP_FIXED_NOREPLACE`).
    let held = unsafe {
        mmap(from as *mut c_void, bytes, 0, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0)
    };
    if held != from as *mut c_void {
        // Another thread mapped the gap first; that mapping is not ours to replace.
        RACES.fetch_add(1, Ordering::Relaxed);
    }
    0
}

/// Maps zeroed private memory (`CALL_FILL`).
///
/// # Safety
///
/// `args` points to a [`Fill`] naming page-aligned memory the caller owns.
pub unsafe extern "C" fn fill(args: *mut c_void) -> u32 {
    // SAFETY: the caller passes a `Fill` (`# Safety`).
    let call = unsafe { args.cast::<Fill>().read() };
    let (Ok(bytes), Ok(at)) = (usize::try_from(call.bytes), usize::try_from(call.at)) else { return 22 };
    // SAFETY: the range belongs to the caller (`# Safety`); `MAP_FIXED` replaces only it.
    let mapped = unsafe {
        mmap(at as *mut c_void, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0)
    };
    if mapped == MAP_FAILED { errno() } else { 0 }
}

/// Makes memory readable and writable (`CALL_OPEN`): Wine does not know a
/// driver's mapping, so its `VirtualProtect` cannot.
///
/// # Safety
///
/// `args` points to a [`Fill`] naming page-aligned memory the caller owns.
pub unsafe extern "C" fn open(args: *mut c_void) -> u32 {
    // SAFETY: the caller passes a `Fill` (`# Safety`).
    let call = unsafe { args.cast::<Fill>().read() };
    let (Ok(bytes), Ok(at)) = (usize::try_from(call.bytes), usize::try_from(call.at)) else { return 22 };
    // SAFETY: the range belongs to the caller (`# Safety`); only its protection changes.
    if unsafe { mprotect(at as *mut c_void, bytes, PROT_READ | PROT_WRITE) } == 0 { 0 } else { errno() }
}

/// Reports the interface version (`CALL_VERSION`).
///
/// # Safety
///
/// `args` points to a writable `u32`.
pub unsafe extern "C" fn version(args: *mut c_void) -> u32 {
    // SAFETY: the caller passes a `u32` (`# Safety`).
    unsafe { args.cast::<u32>().write(VERSION) };
    0
}

/// Reports moves whose old address was taken (`CALL_RACES`).
///
/// # Safety
///
/// `args` points to a writable `u64`.
pub unsafe extern "C" fn races(args: *mut c_void) -> u32 {
    // SAFETY: the caller passes a `u64` (`# Safety`).
    unsafe { args.cast::<u64>().write(RACES.load(Ordering::Relaxed)) };
    0
}

/// A unix call: one argument block in, a status out.
pub type UnixCall = unsafe extern "C" fn(*mut c_void) -> u32;

/// The table Wine looks up by name, indexed by the `CALL_` numbers.
#[unsafe(no_mangle)]
pub static __wine_unix_call_funcs: [UnixCall; 5] = [version, move_pages, fill, open, races];

#[cfg(test)]
#[path = "tests/lib.rs"]
mod tests;
