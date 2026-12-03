//! Digest guest pages where they lie, as `Digest` does, without crashing when
//! the title unmaps or protects one of them meanwhile.
//!
//! Copying the bytes into a buffer first and digesting the copy reads them
//! twice. This routine loads each word once, and the vectored exception
//! handler turns a fault on one of its loads into a failed digest, as it does
//! for the guarded copy.
use windows::Win32::System::Diagnostics::Debug::CONTEXT;

// Windows x64: rcx = the four lanes, rdx = source, r8 = 32-byte blocks (not
// zero). Only volatile registers are used and the stack never moves, so the
// routine needs no unwind data. rcx is kept in xmm0 to free it for the word.
// Each lane is `rotate_left(lane + word * SECOND, 31) * FIRST`, as in `digest.rs`.
core::arch::global_asm!(
    ".globl tuxbox_guarded_digest",
    ".globl tuxbox_guarded_digest_loads",
    ".globl tuxbox_guarded_digest_loads_end",
    ".globl tuxbox_guarded_digest_fault",
    "tuxbox_guarded_digest:",
    "movq xmm0, rcx",
    "mov r9, [rcx]",
    "mov r10, [rcx + 8]",
    "mov r11, [rcx + 16]",
    "mov rax, [rcx + 24]",
    "tuxbox_guarded_digest_loads:",
    "mov rcx, [rdx]",
    "imul rcx, [rip + {second}]",
    "add r9, rcx",
    "rol r9, 31",
    "imul r9, [rip + {first}]",
    "mov rcx, [rdx + 8]",
    "imul rcx, [rip + {second}]",
    "add r10, rcx",
    "rol r10, 31",
    "imul r10, [rip + {first}]",
    "mov rcx, [rdx + 16]",
    "imul rcx, [rip + {second}]",
    "add r11, rcx",
    "rol r11, 31",
    "imul r11, [rip + {first}]",
    "mov rcx, [rdx + 24]",
    "imul rcx, [rip + {second}]",
    "add rax, rcx",
    "rol rax, 31",
    "imul rax, [rip + {first}]",
    "add rdx, 32",
    "dec r8",
    "jnz tuxbox_guarded_digest_loads",
    "tuxbox_guarded_digest_loads_end:",
    "movq rcx, xmm0",
    "mov [rcx], r9",
    "mov [rcx + 8], r10",
    "mov [rcx + 16], r11",
    "mov [rcx + 24], rax",
    "mov eax, 1",
    "ret",
    "tuxbox_guarded_digest_fault:",
    "xor eax, eax",
    "ret",
    first = sym super::digest::FIRST_WORD,
    second = sym super::digest::SECOND_WORD,
);

// SAFETY: the `global_asm!` above defines these: the digest routine, and labels inside it whose
// addresses alone are used, so declaring the labels safe to read is sound (they are code bytes).
unsafe extern "system" {
    unsafe fn tuxbox_guarded_digest(lanes: *mut [u64; 4], source: *const u8, blocks: usize) -> u32;
    safe static tuxbox_guarded_digest_loads: u8;
    safe static tuxbox_guarded_digest_loads_end: u8;
    safe static tuxbox_guarded_digest_fault: u8;
}

/// Mixes `blocks` 32-byte blocks at `source` into `lanes`. Returns false,
/// with `lanes` unchanged, when a page could not be read.
///
/// # Safety
/// `source` may be any address: it is the guest's, and the handler reports a
/// fault on it. The handler must be installed (`guarded_copy::available`).
pub(super) unsafe fn mix(lanes: &mut [u64; 4], source: *const u8, blocks: usize) -> bool {
    if blocks == 0 {
        return true;
    }
    // SAFETY: the routine writes only `lanes` and touches volatile registers.
    unsafe { tuxbox_guarded_digest(lanes, source, blocks) != 0 }
}

/// Resumes a digest that faulted on one of its loads at its failure return.
pub(super) fn recover(context: &mut CONTEXT) -> bool {
    let loads = (&raw const tuxbox_guarded_digest_loads).addr() as u64;
    let end = (&raw const tuxbox_guarded_digest_loads_end).addr() as u64;
    if !(loads..end).contains(&context.Rip) {
        return false;
    }
    context.Rip = (&raw const tuxbox_guarded_digest_fault).addr() as u64;
    true
}
