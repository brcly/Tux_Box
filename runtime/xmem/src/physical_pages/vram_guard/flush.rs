//! Cache-line flushes of a guarded page, which the guard steps over.
//!
//! Console code writes back cache lines it stored (`clwb`) so that GPU work
//! sees them. On a guarded page that is a read fault like any other, and a
//! read ends the page's copy for good: run 581 found three quarters of the
//! skinning kernels' output pages on host memory that way. A guarded page has
//! had no CPU store since its copy was made, and GPU work uses only the copy,
//! so such a flush has nothing to do: the guard skips the instruction.
use core::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA;

/// The longest x86 instruction.
const MAX_LEN: usize = 15;
/// The smallest page the OS protects: an instruction's bytes past it may be unmapped.
const OS_PAGE: u64 = 4096;

static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The length of the `clwb`, `clflushopt` or `clflush` that `bytes` start
/// with, or `None` for any other instruction.
pub(super) fn flush_len(bytes: &[u8]) -> Option<usize> {
    let mut at = 0;
    let mut operand_size = false;
    loop {
        match *bytes.get(at)? {
            0x66 => operand_size = true,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 => {}
            _ => break,
        }
        at += 1;
        if at >= MAX_LEN {
            return None;
        }
    }
    if (0x40..=0x4f).contains(bytes.get(at)?) {
        at += 1;
    }
    if bytes.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    at += 2;
    let modrm = *bytes.get(at)?;
    at += 1;
    let (mode, reg, rm) = (modrm >> 6, (modrm >> 3) & 7, modrm & 7);
    // 66 /6 is clwb, 66 /7 clflushopt, /7 clflush. Without 66, /6 is
    // xsaveopt, a store; register forms are fences and other instructions.
    if mode == 3 || !matches!((reg, operand_size), (6, true) | (7, _)) {
        return None;
    }
    if rm == 4 {
        let sib = *bytes.get(at)?;
        at += 1;
        if mode == 0 && sib & 7 == 5 {
            at += 4;
        }
    } else if mode == 0 && rm == 5 {
        at += 4;
    }
    at += match mode {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (at <= bytes.len() && at <= MAX_LEN).then_some(at)
}

/// The instruction bytes at `rip` that lie on its page, at most `MAX_LEN`.
///
/// # Safety
///
/// `rip` must be the address of the instruction that faulted, whose page is
/// executable and so readable.
pub(super) unsafe fn code_at(rip: u64) -> &'static [u8] {
    // At most `OS_PAGE`, which fits.
    let to_page_end = usize::try_from(OS_PAGE - rip % OS_PAGE).unwrap_or(MAX_LEN);
    // SAFETY: the faulting instruction's page is mapped and readable (`# Safety`).
    unsafe { core::slice::from_raw_parts(rip as *const u8, to_page_end.min(MAX_LEN)) }
}

/// Counts a skipped flush, and reports the total at each power of two.
pub(super) fn note_skipped() {
    let skipped = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        let line =
            format!("TuxBox xmem: video-memory copies: {skipped} cache-line flushes of guarded pages skipped\n\0");
        // SAFETY: `line` ends in a NUL and outlives the call.
        unsafe { OutputDebugStringA(line.as_ptr()) };
    }
}

#[cfg(test)]
pub(super) fn skipped() -> u64 {
    SKIPPED.load(Ordering::Relaxed)
}
