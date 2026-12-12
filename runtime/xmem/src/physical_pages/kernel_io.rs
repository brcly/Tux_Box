//! File reads and writes of anyone's into memory XMem protects.
//!
//! A kernel access to a page whose views XMem protects (a guard on a page
//! whose bytes live in a GPU copy, `vram_guard`, or the section watch's
//! read-only views) fails with `ERROR_NOACCESS` instead of faulting, so no
//! handler of XMem's sees it. ProjectScarlett reads its files with `ReadFile`
//! in a loop that retries such a failure every millisecond for as long as it
//! lasts, so its loading stopped for good wherever a buffer had a copy.
//!
//! XMem's own kernel writers open their pages first
//! (`TuxBoxPrepareKernelWrite`). For every other caller, XMem points
//! kernelbase's imports of `NtReadFile` and `NtWriteFile` at wrappers that do
//! the same, so `ReadFile` and `WriteFile` reach them whoever calls: a read
//! into memory opens its pages as a kernel write until the call returns, and
//! a write out of memory brings their bytes in as a kernel read. Only
//! kernelbase's import table changes; no code, and nothing of the title's.
//!
//! A read the kernel finishes later (`STATUS_PENDING`) lands when its caller
//! learns it has, which this wrapper cannot see. So the wrapper's own kernel
//! write ends when the call returns either way, and a caller reading
//! asynchronously into memory XMem may protect keeps its own open until the
//! read lands, as xcrdapi does (`TuxBoxPrepareKernelWrite` until
//! `GetOverlappedResult`). Holding the wrapper's open instead left every page
//! such a read reached unguardable for good: in run 357 the copies of
//! streamed pages stayed open, brought in before every batch, about 820,000
//! times per 5 s. `NtReadFileScatter` and `NtWriteFileGather` are not covered.
use core::ffi::c_void;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

type NtFile = unsafe extern "system" fn(
    HANDLE,
    HANDLE,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    *const i64,
    *const u32,
) -> i32;

static INSTALLED: Once = Once::new();
/// The `NtReadFile` and `NtWriteFile` kernelbase called before.
static READ: AtomicUsize = AtomicUsize::new(0);
static WRITE: AtomicUsize = AtomicUsize::new(0);

/// Points kernelbase's `NtReadFile` and `NtWriteFile` at this module's
/// wrappers, once. Call it before XMem first protects a view.
pub(super) fn install() {
    INSTALLED.call_once(|| {
        // SAFETY: a NUL-terminated literal; kernelbase is loaded in every process.
        let module = unsafe { GetModuleHandleW(windows_sys::w!("kernelbase.dll")) } as usize;
        if module == 0 {
            return;
        }
        // SAFETY: `module` is a loaded PE32+ image, and each name a literal.
        unsafe {
            redirect(module, b"NtReadFile", read_file as *const () as usize, &READ);
            redirect(module, b"NtWriteFile", write_file as *const () as usize, &WRITE);
        }
    });
}

/// Puts `to` in `module`'s import slot for ntdll's `name`, keeping what was
/// there in `previous`. Nothing changes when there is no such slot.
///
/// # Safety
/// `module` must be a loaded PE32+ image.
pub(crate) unsafe fn redirect(module: usize, name: &[u8], to: usize, previous: &AtomicUsize) {
    // SAFETY: the caller's contract.
    let Some(slot) = (unsafe { import_slot(module, b"ntdll.dll", name) }) else { return };
    let mut old = 0;
    // SAFETY: `slot` is an 8-byte entry of the image's import address table.
    if unsafe { VirtualProtect(slot.cast(), 8, PAGE_READWRITE, &mut old) } == 0 {
        return;
    }
    // SAFETY: as above, and now writable. An aligned 8-byte store, so a
    // concurrent call through the slot sees the old or the new function.
    unsafe {
        previous.store(slot.read_volatile(), Ordering::Release);
        slot.write_volatile(to);
        VirtualProtect(slot.cast(), 8, old, &mut old);
    }
}

/// The import address table entry of `module` for `dll`'s `name`.
///
/// # Safety
/// `module` must be a loaded PE32+ image.
pub(crate) unsafe fn import_slot(module: usize, dll: &[u8], name: &[u8]) -> Option<*mut usize> {
    // SAFETY: inside the image's headers and import directory (the caller's contract).
    let u32_at = |at: usize| unsafe { (at as *const u32).read_unaligned() } as usize;
    // SAFETY: as above, for the NUL-terminated names the directory points at.
    let name_at = |at: usize| unsafe { core::ffi::CStr::from_ptr(at as *const core::ffi::c_char) }.to_bytes();
    let nt = module + u32_at(module + 0x3c);
    // The import directory: data directory 1 of the PE32+ optional header.
    let imports = u32_at(nt + 24 + 112 + 8);
    if imports == 0 {
        return None;
    }
    let mut descriptor = module + imports;
    loop {
        let (lookup, named, first) = (u32_at(descriptor), u32_at(descriptor + 12), u32_at(descriptor + 16));
        if named == 0 {
            return None;
        }
        if name_at(module + named).eq_ignore_ascii_case(dll) {
            let lookup = if lookup != 0 { lookup } else { first };
            for index in 0.. {
                // SAFETY: the lookup table ends with a zero entry.
                let entry = unsafe { ((module + lookup) as *const u64).add(index).read_unaligned() };
                if entry == 0 {
                    break;
                }
                // By name, not by ordinal: a hint, then the name.
                let hint = usize::try_from(entry & 0x7fff_ffff).expect("64-bit usize");
                if entry >> 63 == 0 && name_at(module + hint + 2) == name {
                    return Some((module + first + index * 8) as *mut usize);
                }
            }
        }
        descriptor += 20;
    }
}

unsafe extern "system" fn read_file(
    file: HANDLE,
    event: HANDLE,
    apc: *mut c_void,
    context: *mut c_void,
    status: *mut c_void,
    buffer: *mut c_void,
    length: u32,
    offset: *const i64,
    key: *const u32,
) -> i32 {
    // SAFETY: `install` stored kernelbase's `NtReadFile` before pointing the slot here.
    let real: NtFile = unsafe { core::mem::transmute(READ.load(Ordering::Acquire)) };
    let (at, bytes) = (buffer as u64, u64::from(length));
    super::tracking::prepare_kernel_write(at, bytes);
    // SAFETY: the caller's arguments, passed on unchanged.
    let result = unsafe { real(file, event, apc, context, status, buffer, length, offset, key) };
    super::tracking::finish_kernel_write(at, bytes);
    result
}

unsafe extern "system" fn write_file(
    file: HANDLE,
    event: HANDLE,
    apc: *mut c_void,
    context: *mut c_void,
    status: *mut c_void,
    buffer: *mut c_void,
    length: u32,
    offset: *const i64,
    key: *const u32,
) -> i32 {
    // SAFETY: `install` stored kernelbase's `NtWriteFile` before pointing the slot here.
    let real: NtFile = unsafe { core::mem::transmute(WRITE.load(Ordering::Acquire)) };
    super::vram_guard::prepare_kernel_read(buffer as u64, u64::from(length));
    // SAFETY: the caller's arguments, passed on unchanged.
    unsafe { real(file, event, apc, context, status, buffer, length, offset, key) }
}

#[cfg(test)]
#[path = "../tests/kernel_io.rs"]
mod tests;
