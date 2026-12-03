//! Guest device-factory ABI for d3d12_xs.dll.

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

mod big_stack;
mod clwb;
mod clzero;
mod commands;
mod compile_gate;
mod device;
mod diagnostics;
mod exports;
mod failures;
mod gpu_timing;
mod guids;
mod heap_meter;
mod insertq;
mod mwaitx;
mod performance;
mod present;
mod private_driver;
mod progress;
mod proxy;
mod stall_dump;
mod submit_profile;
mod survey;
mod title_audio;
mod title_watchdog;

// Guest vtables mix signatures. Each entry is called by its x64 ABI slot.
macro_rules! slot {
    ($method:expr) => {
        // SAFETY: `Slot` is a function pointer of the same size. A table only stores the address, and the
        // title calls it back with the slot's real signature.
        unsafe { core::mem::transmute::<*const (), $crate::proxy::Slot>($method as *const ()) }
    };
}
pub(crate) use slot;

use core::ffi::c_void;
use core::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER};
use windows::core::{GUID, HRESULT};

// Release/default record supplied by the 0x20002 caller.
const PROFILE_20002: [u32; 16] = [0x20002, 0, u32::MAX, 0, 0, 0, u32::MAX, u32::MAX, 0, 0, 0, 0, 0, 0, 0, 0];
// DWORDs in the 0x20004 create-device record. D3D12 SDK 2.4 (the 26100 layout)
// appends `AmplificationShaderIndirectArgsBufferSize` and
// `AmplificationShaderPayloadBufferSize` at offsets 72 and 76 to the 72-byte
// SDK 2.0 record. GTA6 1.0.2.1 zeroes both.
const RECORD_20004_DWORDS: usize = 20;
// DWORDs the factory compares. A caller compiled against SDK 2.0 passes only 72
// bytes, so bytes 72..80 lie outside its record and are never read: the two
// amplification-shader ring sizes are absent rather than zero there, and TuxBox
// allocates no such rings to size from them.
const RECORD_20004_COMPARED: usize = 18;
// The 0x20004 wrapper sets the SDK version and three default-size fields.
// Frosty's direct Xbox factory call also sets word 9 to one. Words 18 and 19
// are the SDK 2.4 amplification-shader ring sizes, which GTA6 leaves zero.
const PROFILE_20004_DEFAULT: [u32; RECORD_20004_DWORDS] =
    [0x20004, 0, u32::MAX, 0, 0, 0, u32::MAX, u32::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Whether the compared prefix of a `0x20004` record is one the factory serves.
///
/// Both records are complete SDK 2.4 records, but only the 18 DWORDs an SDK 2.0
/// caller also supplies are compared. The release record and the default record
/// differ in their command-queue ring size and scratch sizes; word 9 is a `BOOL`
/// that the release record sets.
fn accepts_20004(record: &[u32; RECORD_20004_COMPARED]) -> bool {
    let mut compared = *record;
    let mode = compared[9];
    compared[9] = 0;
    let retail = [0x20004, 0, 0x100000, 0, 0, 0, 0, 0, compared[8], 0, 1, 0, 0, 0, 0, 0x20, 0, 0, 0, 0];
    mode <= 1
        && (compared[..] == PROFILE_20004_DEFAULT[..RECORD_20004_COMPARED]
            || (compared[8] <= 1 && compared[..] == retail[..RECORD_20004_COMPARED]))
}

const PROCESS_DEBUG_FLAGS_MASK: u32 = 0x83f0_0001;
static PROCESS_DEBUG_FLAGS: AtomicU32 = AtomicU32::new(0);

/// Set the masked Xbox D3D12 process debug flags.
///
/// The reference implementation stores only bits in `0x83f00001` and returns
/// success. The host provider retains that process-local value for its getter.
#[unsafe(export_name = "D3D12XboxSetProcessDebugFlags")]
pub extern "system" fn set_process_debug_flags(flags: u32) -> HRESULT {
    PROCESS_DEBUG_FLAGS.store(flags & PROCESS_DEBUG_FLAGS_MASK, Ordering::Relaxed);
    HRESULT(0)
}

/// Read the masked Xbox D3D12 process debug flags.
#[unsafe(export_name = "D3D12XboxGetProcessDebugFlags")]
pub extern "system" fn get_process_debug_flags() -> u32 {
    PROCESS_DEBUG_FLAGS.load(Ordering::Relaxed)
}

/// Creates the supported guest device, returning one owned COM reference.
///
/// # Safety
/// A non-null adapter must be a live DXGI adapter. Non-null IID and output
/// pointers must denote a readable GUID and writable pointer respectively.
/// A non-null parameter record must have a readable version DWORD. Version
/// 0x20002 requires 64 readable bytes and 0x20004 requires the 72 bytes both
/// SDK 2.0 and SDK 2.4 define; the SDK 2.4 amplification-shader sizes past them
/// are not read. Inputs must remain valid throughout the call and must not
/// overlap the output pointer.
#[unsafe(export_name = "D3D12XboxCreateDevice")]
pub unsafe extern "system" fn create_device(
    adapter: *mut c_void,
    params: *const c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: The caller supplies a writable output pointer. Clear it even
    // when subsequent interface negotiation or parameter validation fails.
    unsafe { out.write(ptr::null_mut()) };
    if iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: The caller supplies a readable GUID. Compare Windows GUID fields
    // without casting guest storage to an aligned Rust reference.
    let requested = unsafe { iid.read_unaligned() };
    if !device::DEVICE_INTERFACES.contains(&requested) {
        return E_NOINTERFACE;
    }
    if params.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Only the version DWORD is guaranteed readable for unknown records.
    let supported = match unsafe { params.cast::<u32>().read_unaligned() } {
        // SAFETY: The caller provides a complete record for the selected version.
        0x20002 => (unsafe { params.cast::<[u32; 16]>().read_unaligned() }) == PROFILE_20002,
        0x20004 => {
            let record = std::array::from_fn(|word| {
                // The 64-bit tessellation buffer address starts at byte 16.
                // The preceding four padding bytes can be uninitialized.
                if word == 3 {
                    return 0;
                }
                // SAFETY: the version selects the common 72-byte prefix, and this
                // word is part of an initialized field within that prefix.
                unsafe { params.cast::<u32>().add(word).read_unaligned() }
            });
            accepts_20004(&record)
        }
        _ => false,
    };
    if !supported {
        return E_NOTIMPL;
    }
    // SAFETY: The host helper accepts a null or borrowed adapter and writes
    // a single owned guest device reference to the caller's cleared output.
    let status = unsafe { device::create(adapter, requested, out) };
    if status.is_ok() {
        exports::device_vm_created();
        private_driver::activate();
    }
    status
}

/// The console's standard-named factory selects its default Xbox record.
///
/// # Safety
/// Adapter, interface ID and output follow the contract of [`create_device`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tuxbox_create_device(
    adapter: *mut c_void,
    _minimum_feature_level: u32,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let mut params = PROFILE_20004_DEFAULT;
    params[1] = get_process_debug_flags();
    // SAFETY: The local profile remains live until the factory returns.
    unsafe { create_device(adapter, params.as_ptr().cast(), iid, out) }
}

// Install the vectored exception handler when `d3d12_xs.dll` attaches so early
// title code (such as `clwb` on pre-Ice Lake CPUs) is covered before the first
// device is created. Using `.CRT$XCU` avoids colliding with `libcmt`'s default
// `DllMain` stub when linking this staticlib with MSVC `link.exe`.
#[cfg(not(test))]
unsafe extern "C" {
    unsafe fn atexit(func: extern "C" fn()) -> i32;
}

#[cfg(not(test))]
extern "C" fn uninstall_on_detach() {
    survey::uninstall_handler();
}

#[cfg(not(test))]
extern "C" fn install_on_attach() {
    if survey::install_handler() {
        // SAFETY: `atexit` registers a per-DLL detach callback in the MSVC CRT.
        unsafe { atexit(uninstall_on_detach) };
    }
    // The title can create its window as soon as its entry point runs.
    present::install_splash();
}

#[cfg(not(test))]
#[used]
#[unsafe(link_section = ".CRT$XCU")]
static INSTALL_VEH_INIT: extern "C" fn() = install_on_attach;

#[cfg(test)]
#[path = "tests/factory_profile.rs"]
mod tests;
