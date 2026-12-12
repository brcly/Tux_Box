//! `TUXBOX_CONSOLE_MEMORY_STATUS=1`: the process sees console memory.
//!
//! On a console, the memory a title is told about is its own partition. Here
//! `GlobalMemoryStatusEx` reports the PC, which can be twice that, and a
//! title that sizes caches from it takes more than a console would let it.
//! Kernelbase builds that answer from ntdll's `NtQuerySystemInformation`, so
//! XMem points kernelbase's import of it at a wrapper that, for the two
//! classes the answer uses, puts the title partition in place of the PC:
//! physical memory is the partition, the commit limit too (a console has no
//! page file), and what is committed and available follows what the title
//! holds through XMem. The title's code and import tables stay as they are.
//!
//! TuxBox's own decisions need the PC's figures: `TuxBoxHostMemoryStatus`
//! answers from the unwrapped call.
use core::ffi::c_void;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX;

type NtQuery = unsafe extern "system" fn(u32, *mut c_void, u32, *mut u32) -> i32;

const BASIC: u32 = 0;
const PERFORMANCE: u32 = 2;
/// `SYSTEM_BASIC_INFORMATION`: `PageSize`, `MmNumberOfPhysicalPages`, and
/// the user address range.
const BASIC_PAGE_SIZE: usize = 8;
const BASIC_PHYSICAL_PAGES: usize = 12;
const BASIC_LOWEST_USER: usize = 32;
const BASIC_HIGHEST_USER: usize = 40;
const BASIC_BYTES: usize = 64;
/// `SYSTEM_PERFORMANCE_INFORMATION`: `AvailablePages`, `TotalCommittedPages`, `TotalCommitLimit`.
const PERF_AVAILABLE: usize = 44;
const PERF_COMMITTED: usize = 48;
const PERF_LIMIT: usize = 52;
/// Room for the whole structure when asking for it here.
const PERF_BYTES: usize = 0x158;

static INSTALLED: Once = Once::new();
/// ntdll's `NtQuerySystemInformation`, unwrapped.
static REAL: AtomicUsize = AtomicUsize::new(0);
/// What kernelbase's slot held before the wrapper.
static PREVIOUS: AtomicUsize = AtomicUsize::new(0);

fn real() -> Option<NtQuery> {
    let mut address = REAL.load(Ordering::Acquire);
    if address == 0 {
        // SAFETY: NUL-terminated names; ntdll is loaded in every process.
        address = unsafe {
            GetProcAddress(GetModuleHandleW(windows_sys::w!("ntdll.dll")), c"NtQuerySystemInformation".as_ptr().cast())
        }
        .map_or(0, |f| f as usize);
        REAL.store(address, Ordering::Release);
    }
    // SAFETY: a nonzero address is ntdll's export with this signature.
    (address != 0).then(|| unsafe { core::mem::transmute::<usize, NtQuery>(address) })
}

/// Wrap kernelbase's import, once, when the switch asks for it.
pub(crate) fn install() {
    if std::env::var("TUXBOX_CONSOLE_MEMORY_STATUS").as_deref() != Ok("1") {
        return;
    }
    INSTALLED.call_once(|| {
        if real().is_none() {
            return;
        }
        // SAFETY: a NUL-terminated literal; kernelbase is loaded in every process.
        let module = unsafe { GetModuleHandleW(windows_sys::w!("kernelbase.dll")) } as usize;
        if module != 0 {
            // SAFETY: kernelbase is a loaded PE32+ image.
            unsafe {
                crate::physical_pages::kernel_io::redirect(
                    module,
                    b"NtQuerySystemInformation",
                    query as *const () as usize,
                    &PREVIOUS,
                );
            }
        }
    });
}

/// The title partition in pages of `page`, and what the title holds of it.
fn partition(page: u64) -> (u32, u32) {
    let snapshot = crate::title_memory::snapshot();
    let pages = |bytes: u64| u32::try_from(bytes / page.max(1)).unwrap_or(u32::MAX);
    (pages(snapshot.limit), pages(snapshot.used.min(snapshot.limit)))
}

/// # Safety
///
/// As `NtQuerySystemInformation`.
unsafe extern "system" fn query(class: u32, out: *mut c_void, bytes: u32, returned: *mut u32) -> i32 {
    // SAFETY: `PREVIOUS` holds what kernelbase called before the wrapper.
    let previous: NtQuery = unsafe { core::mem::transmute(PREVIOUS.load(Ordering::Acquire)) };
    // SAFETY: the caller's arguments, passed on unchanged.
    let status = unsafe { previous(class, out, bytes, returned) };
    if status < 0 || out.is_null() {
        return status;
    }
    let base = out.cast::<u8>();
    // SAFETY: on success the call filled `bytes` bytes at `out`; each field is
    // inside the structure the class names, which is checked against `bytes`.
    unsafe {
        let field = |offset: usize| base.add(offset).cast::<u32>();
        match class {
            BASIC if bytes as usize >= BASIC_BYTES => {
                let page = u64::from(field(BASIC_PAGE_SIZE).read_unaligned());
                field(BASIC_PHYSICAL_PAGES).write_unaligned(partition(page).0);
            }
            PERFORMANCE if bytes as usize >= PERF_LIMIT + 4 => {
                let (limit, used) = partition(4096);
                field(PERF_AVAILABLE).write_unaligned(limit - used);
                field(PERF_COMMITTED).write_unaligned(used);
                field(PERF_LIMIT).write_unaligned(limit);
                static NOTED: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                if NOTED.fetch_add(1, Ordering::Relaxed) < 4 {
                    let line = format!(
                        "TuxBox xmem: console memory status: partition {} MiB, title holds {} MiB\n\0",
                        (u64::from(limit) * 4096) >> 20,
                        (u64::from(used) * 4096) >> 20
                    );
                    windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(line.as_ptr());
                }
            }
            _ => {}
        }
    }
    status
}

/// A structure or buffer length as the Windows calls take it.
fn byte_count(bytes: usize) -> u32 {
    u32::try_from(bytes).expect("a small buffer")
}

/// The PC's memory, whatever the title is told: the fields
/// `GlobalMemoryStatusEx` fills, from the unwrapped call.
pub(crate) fn host_status() -> Option<MEMORYSTATUSEX> {
    let real = real()?;
    let mut basic = [0u8; BASIC_BYTES];
    let mut perf = [0u8; PERF_BYTES];
    // SAFETY: each buffer is writable for the length passed.
    let ok = unsafe {
        real(BASIC, basic.as_mut_ptr().cast(), byte_count(BASIC_BYTES), core::ptr::null_mut()) >= 0
            && real(PERFORMANCE, perf.as_mut_ptr().cast(), byte_count(PERF_BYTES), core::ptr::null_mut()) >= 0
    };
    if !ok {
        return None;
    }
    let word =
        |buffer: &[u8], at: usize| u64::from(u32::from_le_bytes(buffer[at..at + 4].try_into().expect("4 bytes")));
    let pointer = |at: usize| u64::from_le_bytes(basic[at..at + 8].try_into().expect("8 bytes"));
    let page = word(&basic, BASIC_PAGE_SIZE);
    let total = word(&basic, BASIC_PHYSICAL_PAGES) * page;
    let available = word(&perf, PERF_AVAILABLE) * page;
    let limit = word(&perf, PERF_LIMIT) * page;
    let committed = word(&perf, PERF_COMMITTED) * page;
    Some(MEMORYSTATUSEX {
        dwLength: byte_count(size_of::<MEMORYSTATUSEX>()),
        dwMemoryLoad: ((total - available.min(total)) * 100)
            .checked_div(total)
            .map_or(0, |load| u32::try_from(load).unwrap_or(100)),
        ullTotalPhys: total,
        ullAvailPhys: available,
        ullTotalPageFile: limit,
        ullAvailPageFile: limit.saturating_sub(committed),
        ullTotalVirtual: pointer(BASIC_HIGHEST_USER).saturating_sub(pointer(BASIC_LOWEST_USER)) + 1,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    })
}

/// For the provider: the PC's memory, as `GlobalMemoryStatusEx` would give it
/// without the console view. Returns 0 on failure.
///
/// # Safety
///
/// `out` must be writable for one `MEMORYSTATUSEX`.
#[unsafe(export_name = "TuxBoxHostMemoryStatus")]
pub(crate) unsafe extern "system" fn host_memory_status(out: *mut MEMORYSTATUSEX) -> i32 {
    match host_status() {
        Some(status) if !out.is_null() => {
            // SAFETY: the caller's contract.
            unsafe { out.write(status) };
            1
        }
        _ => 0,
    }
}

#[cfg(test)]
#[path = "tests/console_memory.rs"]
mod tests;
