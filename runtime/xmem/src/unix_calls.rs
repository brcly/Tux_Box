//! Calls into TuxBox's unix library (`runtime/unix`) under Wine.
//!
//! Wine traps Linux system calls made by Windows code, so XMem reaches
//! `mremap` through a unix library it loads by path: `NtQueryVirtualMemory`
//! with Wine's `MemoryWineLoadUnixLibByName` class (1002) returns the
//! library's call table, and ntdll's `__wine_unix_call_dispatcher` export
//! calls an entry with one argument block. Windows, or a Wine without that
//! class, refuses the query, and every caller falls back to what it did
//! before. The library sits beside `xmem.dll` as `tuxbox_unix.so`;
//! `TUXBOX_UNIX_LIBRARY=<Linux path>` names another.
use core::ffi::c_void;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
    GetModuleHandleExW, GetModuleHandleW, GetProcAddress,
};

/// Wine's information class that loads a unix library by path.
const LOAD_BY_NAME: u32 = 1002;
/// The interface version `runtime/unix` reports.
const VERSION: u32 = 3;
const CALL_VERSION: u32 = 0;
const CALL_MOVE: u32 = 1;
const CALL_FILL: u32 = 2;
const CALL_OPEN: u32 = 3;
const CALL_RACES: u32 = 4;

/// `runtime/unix`'s `Move`.
#[repr(C)]
struct Move {
    from: u64,
    to: u64,
    bytes: u64,
}

/// `runtime/unix`'s `Fill`.
#[repr(C)]
struct Fill {
    at: u64,
    bytes: u64,
}

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum: u16,
    buffer: *const u16,
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    fn NtQueryVirtualMemory(
        process: isize,
        base: *const c_void,
        class: u32,
        info: *mut c_void,
        length: usize,
        written: *mut usize,
    ) -> i32;
}

type Dispatcher = unsafe extern "system" fn(u64, u32, *mut c_void) -> u32;

/// The loaded library: its call table and Wine's dispatcher.
pub(crate) struct UnixCalls {
    table: u64,
    dispatch: Dispatcher,
}

impl UnixCalls {
    /// Moves the mapping of `bytes` at `from` onto `to`, replacing what `to`
    /// mapped and leaving `from` unmapped.
    ///
    /// # Errors
    ///
    /// The Linux error number when the kernel refuses.
    ///
    /// # Safety
    ///
    /// Both ranges are page-aligned memory the caller owns, and nothing uses
    /// either while they change.
    pub(crate) unsafe fn move_pages(&self, from: usize, to: usize, bytes: usize) -> Result<(), u32> {
        let mut call = Move { from: from as u64, to: to as u64, bytes: bytes as u64 };
        // SAFETY: the entry takes a `Move`, and the ranges are the caller's (`# Safety`).
        self.call(CALL_MOVE, (&raw mut call).cast())
    }

    /// Maps zeroed read-write private memory over `bytes` at `at`.
    ///
    /// # Errors
    ///
    /// The Linux error number when the kernel refuses.
    ///
    /// # Safety
    ///
    /// The range is page-aligned memory the caller owns, and nothing uses it
    /// while it changes.
    pub(crate) unsafe fn fill(&self, at: usize, bytes: usize) -> Result<(), u32> {
        let mut call = Fill { at: at as u64, bytes: bytes as u64 };
        // SAFETY: the entry takes a `Fill`, and the range is the caller's (`# Safety`).
        self.call(CALL_FILL, (&raw mut call).cast())
    }

    /// Makes `bytes` at `at` readable and writable, where Wine's
    /// `VirtualProtect` cannot: a driver's mapping, which Wine does not know.
    ///
    /// # Errors
    ///
    /// The Linux error number when the kernel refuses.
    ///
    /// # Safety
    ///
    /// The range is page-aligned memory the caller owns.
    pub(crate) unsafe fn open(&self, at: usize, bytes: usize) -> Result<(), u32> {
        let mut call = Fill { at: at as u64, bytes: bytes as u64 };
        // SAFETY: the entry takes a `Fill`'s range, and it is the caller's (`# Safety`).
        self.call(CALL_OPEN, (&raw mut call).cast())
    }

    /// How many moves found their old address mapped by something else
    /// before the library could hold it.
    pub(crate) fn races(&self) -> u64 {
        let mut races = 0u64;
        // SAFETY: the entry writes one `u64`.
        self.call(CALL_RACES, (&raw mut races).cast()).map_or(0, |()| races)
    }

    fn call(&self, entry: u32, args: *mut c_void) -> Result<(), u32> {
        // SAFETY: `table` came from Wine for this library, and each caller passes its entry's block.
        match unsafe { (self.dispatch)(self.table, entry, args) } {
            0 => Ok(()),
            error => Err(error),
        }
    }
}

/// The library, loaded on first use; `None` where it cannot load.
pub(crate) fn calls() -> Option<&'static UnixCalls> {
    static CALLS: OnceLock<Option<UnixCalls>> = OnceLock::new();
    CALLS.get_or_init(|| library_path().and_then(|path| load(&path))).as_ref()
}

/// A successful Wine query returns the library handle followed by its call table.
fn loaded_table(status: i32, [_, table]: [u64; 2]) -> Option<u64> {
    (status == 0 && table != 0).then_some(table)
}

/// Loads the library at an NT path and checks its version.
pub(crate) fn load(nt_path: &[u16]) -> Option<UnixCalls> {
    let bytes = u16::try_from(nt_path.len() * 2).ok()?;
    let name = UnicodeString { length: bytes, maximum: bytes, buffer: nt_path.as_ptr() };
    let mut loaded = [0u64; 2];
    // SAFETY: Wine reads the name and writes the library's handle and table, 16 bytes; elsewhere the
    // class is unknown and nothing is written.
    let status = unsafe {
        NtQueryVirtualMemory(
            -1,
            (&raw const name).cast(),
            LOAD_BY_NAME,
            loaded.as_mut_ptr().cast(),
            16,
            core::ptr::null_mut(),
        )
    };
    let table = loaded_table(status, loaded)?;
    // SAFETY: ntdll is loaded in every process; under Wine the export is a variable holding the
    // dispatcher, which a non-null lookup proves.
    let dispatch = unsafe {
        let ntdll = GetModuleHandleW(windows_sys::w!("ntdll.dll"));
        let slot = GetProcAddress(ntdll, c"__wine_unix_call_dispatcher".as_ptr().cast())?;
        (slot as *const Dispatcher).read()
    };
    let calls = UnixCalls { table, dispatch };
    let mut version = 0u32;
    calls.call(CALL_VERSION, (&raw mut version).cast()).ok()?;
    (version == VERSION).then_some(calls)
}

/// `\??\unix<path>` for `TUXBOX_UNIX_LIBRARY`, else `\??\` and the
/// directory of `xmem.dll` with `tuxbox_unix.so`.
fn library_path() -> Option<Vec<u16>> {
    if let Ok(path) = std::env::var("TUXBOX_UNIX_LIBRARY") {
        return Some(unix_nt_path(&path));
    }
    // A test executable has no library beside it: tests use the one `build.py xmem` built.
    if cfg!(test) {
        return Some(unix_nt_path(concat!(env!("CARGO_MANIFEST_DIR"), "/../../build/xmem-smoke/tuxbox_unix.so")));
    }
    let mut module: HMODULE = core::ptr::null_mut();
    // SAFETY: the address is this function's, inside xmem's image; the handle keeps its count.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            library_path as *const () as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    const CAPACITY: u32 = 1024;
    let mut buffer = vec![0u16; CAPACITY as usize];
    // SAFETY: `buffer` holds the length passed.
    let length = unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), CAPACITY) } as usize;
    if length == 0 || length >= buffer.len() {
        return None;
    }
    Some(beside(&buffer[..length]))
}

/// The NT path of `tuxbox_unix.so` in the directory of a DOS module path.
pub(crate) fn beside(module: &[u16]) -> Vec<u16> {
    let directory = module.iter().rposition(|&c| c == u16::from(b'\\')).map_or(0, |slash| slash + 1);
    "\\??\\".encode_utf16().chain(module[..directory].iter().copied()).chain("tuxbox_unix.so".encode_utf16()).collect()
}

/// Wine's NT name for a Linux path.
pub(crate) fn unix_nt_path(path: &str) -> Vec<u16> {
    format!("\\??\\unix{path}").encode_utf16().collect()
}

#[cfg(test)]
#[path = "tests/unix_calls.rs"]
mod tests;
