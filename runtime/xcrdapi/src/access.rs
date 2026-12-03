//! Bounded XMem physical-backing access for `xcrdapi` destination buffers.
use super::*;

const XMEM_PAGE: usize = 65536;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BackingRun {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
}

type AcquireAccess = unsafe extern "system" fn(u64, u64, *mut BackingRun, *mut u32, *mut u64) -> i32;
type ReleaseBacking = unsafe extern "system" fn(u64);

pub(crate) struct AccessHold {
    release: ReleaseBacking,
    cookie: u64,
}

impl Drop for AccessHold {
    fn drop(&mut self) {
        if self.cookie != 0 {
            // SAFETY: `self.cookie` came from `TuxBoxAcquirePhysicalAccess`.
            unsafe { (self.release)(self.cookie) };
        }
    }
}

fn physical_access_exports() -> Option<(AcquireAccess, ReleaseBacking)> {
    static EXPORTS: std::sync::OnceLock<Option<(AcquireAccess, ReleaseBacking)>> = std::sync::OnceLock::new();
    // SAFETY: a module lookup and two export lookups by NUL-terminated literal names; xmem exports both
    // functions with the signatures `AcquireAccess` and `ReleaseBacking` declare.
    *EXPORTS.get_or_init(|| unsafe {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        let module = GetModuleHandleW(windows::core::w!("xmem.dll")).ok()?;
        let acquire = GetProcAddress(module, windows::core::s!("TuxBoxAcquirePhysicalAccess"))?;
        let release = GetProcAddress(module, windows::core::s!("TuxBoxReleasePhysicalBacking"))?;
        Some((
            core::mem::transmute::<unsafe extern "system" fn() -> isize, AcquireAccess>(acquire),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, ReleaseBacking>(release),
        ))
    })
}

pub(crate) fn acquire_physical_access(address: usize, bytes: usize) -> Option<(Vec<BackingRun>, usize, AccessHold)> {
    if address == 0 || bytes == 0 {
        return None;
    }
    let end = address.checked_add(bytes)?;
    let base = address & !(XMEM_PAGE - 1);
    let lead = address - base;
    let span = end.checked_next_multiple_of(XMEM_PAGE)? - base;
    let (acquire, release) = physical_access_exports()?;

    const INLINE_RUNS: u32 = 16;
    let mut inline = [BackingRun { address: 0, bytes: 0 }; INLINE_RUNS as usize];
    let mut overflow = Vec::new();
    let mut count = INLINE_RUNS;
    let mut cookie = 0u64;
    // SAFETY: `acquire` is xmem's export with this signature; it writes at most `count` runs into `inline`,
    // which holds `count`, and the two outputs are locals.
    let slice = if unsafe { acquire(base as u64, span as u64, inline.as_mut_ptr(), &mut count, &mut cookie) } != 0 {
        // xmem fills at most the capacity it was given; checked anyway, as below.
        inline.get(..count as usize)?
    } else {
        // SAFETY: reads this thread's last error; no arguments.
        let error = unsafe { GetLastError() };
        if !matches!(error, ERROR_MORE_DATA | ERROR_INSUFFICIENT_BUFFER) || count as usize <= inline.len() {
            return None;
        }
        overflow.try_reserve_exact(count as usize).ok()?;
        overflow.resize(count as usize, BackingRun { address: 0, bytes: 0 });
        // SAFETY: as above, with `overflow` holding `count` runs.
        if unsafe { acquire(base as u64, span as u64, overflow.as_mut_ptr(), &mut count, &mut cookie) } == 0 {
            return None;
        }
        overflow.get(..count as usize)?
    };
    let hold = AccessHold { release, cookie };
    let total: u64 = slice.iter().try_fold(0u64, |acc, r| acc.checked_add(r.bytes))?;
    if slice.is_empty() || total != span as u64 {
        return None;
    }
    Some((slice.to_vec(), lead, hold))
}

/// Copy `data` into `runs` starting `skip` bytes into the first run, falling
/// back to `dest` directly for unbacked `address == 0` holes.
///
/// # Safety
/// The caller must hold every backing run in `runs` mapped (via the
/// accompanying `AccessHold`) and ensure non-XMem holes at `dest` are valid for
/// writing `data.len()` bytes across the whole transfer.
pub(crate) unsafe fn copy_to_runs(dest: usize, runs: &[BackingRun], mut skip: usize, data: &[u8]) {
    let mut done = 0usize;
    for run in runs {
        if done >= data.len() {
            break;
        }
        let run_bytes = usize::try_from(run.bytes).expect("64-bit usize");
        if skip >= run_bytes {
            skip -= run_bytes;
            continue;
        }
        let avail = run_bytes - skip;
        let chunk = avail.min(data.len() - done);
        let dst = if run.address != 0 {
            (usize::try_from(run.address).expect("64-bit usize") + skip) as *mut u8
        } else {
            (dest + done) as *mut u8
        };
        // SAFETY: caller holds every backing run mapped and `data` has `data.len()` bytes.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr().add(done), dst, chunk) };
        done += chunk;
        skip = 0;
    }
}
