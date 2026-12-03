//! Guest COM identity and ownership. The desktop object never escapes the proxy.
//!
//! # Calling contract
//!
//! A title calls a proxy's slots through its vtable, with `this` the proxy it
//! was handed: one `allocate` made with that table, so of the `N` and `S` the
//! table was built for, and alive while the title holds a reference. The other
//! arguments are the method's, valid as its D3D12.x documentation requires:
//! pointers null or valid for the call. SAFETY comments call this "the proxy
//! contract".
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};
use std::alloc::{Layout, alloc};
use windows::Win32::Foundation::{E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::ID3D12Object;
use windows::Win32::System::Diagnostics::Debug::{
    OutputDebugStringA, RaiseFailFastException, RtlCaptureStackBackTrace, RtlPcToFileHeader,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::core::{GUID, HRESULT, IUnknown, Interface, PCSTR, PCWSTR};

pub(crate) type Slot = unsafe extern "system" fn();
pub(crate) type Slots<const L: usize> = [Slot; L];

// Command lists expose their packet bounds in the initial bytes of state.
// Drop the queue's presentation state
// (which may wait on pending GPU work) before releasing its native and parent.
#[repr(C)]
pub(crate) struct Proxy<N, S = ()> {
    vtable: *const Slot,
    pub(crate) state: S,
    refs: AtomicU32,
    interfaces: &'static [GUID],
    pub(crate) native: N,
    pub(crate) parent: Option<IUnknown>,
}

// Unmapped Xbox slots can return structures or use private calling conventions.
// No single return value is valid for all of them.
#[cold]
#[inline(never)]
pub(crate) fn fail_call(reason: std::fmt::Arguments<'_>) -> ! {
    // Unwind only on failure. A title RVA remains useful through ASLR and
    // distinguishes callers when several guest COM interfaces use this slot.
    let mut frames = [ptr::null_mut(); 32];
    // SAFETY: `frames` is a local the call fills, and the hash output is optional.
    let count = unsafe { RtlCaptureStackBackTrace(0, &mut frames, None) } as usize;
    // SAFETY: no name asks for the process image; the handle is only compared with frame bases.
    let image = unsafe { GetModuleHandleW(None) }.ok();
    let title_rva = frames[..count].iter().find_map(|&pc| {
        let mut base = ptr::null_mut();
        // SAFETY: it only looks `pc` up in the loaded-module list, writing the local `base`.
        unsafe { RtlPcToFileHeader(pc, &mut base) };
        image.filter(|m| m.0 == base).map(|_| pc.addr() - base.addr())
    });
    let message = match title_rva {
        Some(rva) => format!("Project TuxBox: {reason}, title return RVA {rva:#x}\n\0"),
        None => format!("Project TuxBox: {reason}\n\0"),
    };
    // SAFETY: `message` ends in a NUL (formatted above) and outlives the call; fail-fast takes no records
    // here.
    unsafe {
        OutputDebugStringA(PCSTR(message.as_ptr()));
        RaiseFailFastException(None, None, 0);
    }
    std::process::abort()
}

// In survey mode the slot logs and returns E_NOTIMPL in RAX. The real
// signature is unknown, so the title may still misbehave afterwards.
/// # Safety
///
/// Called only through an unmapped slot; it reads no arguments.
unsafe extern "system" fn unsupported_slot<const NUMBER: usize>() -> i32 {
    if crate::survey::enabled() {
        crate::survey::unsupported_slot(NUMBER);
        return windows::Win32::Foundation::E_NOTIMPL.0;
    }
    fail_call(format_args!("unsupported D3D12.x vtable slot {NUMBER}"));
}

macro_rules! missing_slots {
    ($($n:literal),* $(,)?) => {
        // SAFETY: both are system-ABI functions without parameters; callers
        // that expect no return value ignore RAX.
        [$(unsafe { core::mem::transmute::<unsafe extern "system" fn() -> i32, Slot>(unsupported_slot::<$n>) }),*]
    };
}

const MISSING: [Slot; 160] = missing_slots![
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
    89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136,
    137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
];

/// Allocate a proxy with one reference and write it to `out`.
///
/// # Safety
///
/// The caller must match the slot table to N and S, and supply a writable output.
pub(crate) unsafe fn allocate<N, S>(
    table: &'static [Slot],
    interfaces: &'static [GUID],
    native: N,
    parent: Option<&IUnknown>,
    state: S,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // Fallible allocation is part of the COM contract. The final Release
    // reclaims this allocation with Box, using the same global allocator.
    // SAFETY: `Proxy` is never zero-sized (it holds a vtable pointer), as `alloc` requires.
    let object = unsafe { alloc(Layout::new::<Proxy<N, S>>()).cast::<Proxy<N, S>>() };
    if object.is_null() {
        // SAFETY: `out` is non-null (checked above) and writable (`# Safety`).
        unsafe { out.write(ptr::null_mut()) };
        return E_OUTOFMEMORY;
    }
    // SAFETY: `object` is a fresh allocation with `Proxy<N, S>`'s layout, and `out` is non-null and writable
    // (`# Safety`).
    unsafe {
        object.write(Proxy {
            vtable: table.as_ptr(),
            refs: AtomicU32::new(1),
            interfaces,
            state,
            native,
            parent: parent.cloned(),
        });
        out.write(object.cast());
    }
    S_OK
}

/// The proxy behind `object`, when it is one of ours with this table and device.
///
/// # Safety
///
/// A non-null object must be a live COM interface for the duration of the borrow.
/// The table belongs to the exact N and S used at allocation.
pub(crate) unsafe fn unwrap<'a, N, S>(
    object: *mut c_void,
    device: *mut c_void,
    table: &'static [Slot],
) -> Option<&'a Proxy<N, S>> {
    if object.is_null() || device.is_null() {
        return None;
    }
    // Foreign COM objects only guarantee that first word. Check identity
    // before inspecting any other field as a TuxBox proxy.
    // SAFETY: `object` is non-null and a live COM interface (`# Safety`), whose first word is its vtable
    // pointer.
    if unsafe { object.cast::<*const Slot>().read_unaligned() } != table.as_ptr() {
        return None;
    }
    // SAFETY: only proxies of this `N` and `S` carry `table` (`# Safety`), and the object lives for the
    // borrow.
    let proxy = unsafe { &*object.cast::<Proxy<N, S>>() };
    (proxy.parent.as_ref()?.as_raw() == device).then_some(proxy)
}

/// # Safety
///
/// `iid` must be null or point to a GUID, and `out` null or writable.
pub(crate) unsafe fn check_output<N: Interface>(iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null (checked above) and writable (`# Safety`).
    unsafe { out.write(ptr::null_mut()) };
    if iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `iid` is non-null (checked above) and points to a GUID (`# Safety`).
    if unsafe { iid.read_unaligned() } == N::IID { S_OK } else { E_NOINTERFACE }
}

/// # Safety
///
/// The proxy contract (module docs).
pub(crate) unsafe extern "system" fn add_ref<N, S>(this: *mut Proxy<N, S>) -> u32 {
    // SAFETY: `this` is a live proxy (the proxy contract).
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

/// # Safety
///
/// The proxy contract (module docs).
pub(crate) unsafe extern "system" fn release<N, S>(this: *mut Proxy<N, S>) -> u32 {
    // SAFETY: `this` is a live proxy whose reference the caller gives up (the proxy contract), as
    // `release_with` requires.
    unsafe { release_with(this, || {}) }
}

/// Run the device disposal notification while the native object and guest
/// identity are still available. Only the final releasing thread invokes it.
///
/// # Safety
///
/// `this` must be a live proxy from `allocate`, and the caller must give up
/// one of its references.
pub(crate) unsafe fn release_with<N, S>(this: *mut Proxy<N, S>, on_final: impl FnOnce()) -> u32 {
    // SAFETY: `this` is a live proxy (`# Safety`).
    let refs = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) } - 1;
    if refs == 0 {
        on_final();
        // Only the thread that dropped the last reference can destroy the proxy.
        // SAFETY: this thread dropped the last reference, so nothing else uses the proxy, and `allocate` made
        // it with the global allocator and `Proxy<N, S>`'s layout, which `Box` frees.
        drop(unsafe { Box::from_raw(this) });
    }
    refs
}

/// # Safety
///
/// The proxy contract (module docs).
pub(crate) unsafe extern "system" fn query<N, S>(
    this: *mut Proxy<N, S>,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null (checked above) and writable (the proxy contract).
    unsafe { out.write(ptr::null_mut()) };
    if iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `iid` is non-null (checked above) and points to a GUID (the proxy contract).
    let iid = unsafe { iid.read_unaligned() };
    if iid != IUnknown::IID
        && iid != ID3D12Object::IID
        // SAFETY: `this` is a live proxy (the proxy contract).
        && !unsafe { (*this).interfaces }.contains(&iid)
    {
        return E_NOINTERFACE;
    }
    // SAFETY: `this` is a live proxy, and `out` non-null and writable (the proxy contract).
    unsafe {
        add_ref(this);
        out.write(this.cast());
    }
    S_OK
}

// Each desktop interface used here derives from ID3D12Object. Use its typed
// vtable to preserve raw HRESULTs and caller-owned buffers exactly.
/// # Safety
///
/// The proxy contract (module docs).
unsafe extern "system" fn get_private<N, S>(
    this: *mut Proxy<N, S>,
    key: *const GUID,
    size: *mut u32,
    data: *mut c_void,
) -> HRESULT
where
    for<'a> &'a N: Into<&'a ID3D12Object>,
{
    // SAFETY: `this` is a live proxy (the proxy contract), so its native object lives through this call.
    let native = unsafe { &(*this).native }.into();
    // SAFETY: `native` is a live `ID3D12Object`, and the caller's arguments meet `GetPrivateData`'s contract
    // (the proxy contract); they pass through unchanged.
    unsafe { (native.vtable().GetPrivateData)(native.as_raw(), key, size, data) }
}

/// # Safety
///
/// The proxy contract (module docs).
unsafe extern "system" fn set_private<N, S>(
    this: *mut Proxy<N, S>,
    key: *const GUID,
    size: u32,
    data: *const c_void,
) -> HRESULT
where
    for<'a> &'a N: Into<&'a ID3D12Object>,
{
    // SAFETY: `this` is a live proxy (the proxy contract), so its native object lives through this call.
    let native = unsafe { &(*this).native }.into();
    // SAFETY: `native` is a live `ID3D12Object`, and the caller's arguments meet `SetPrivateData`'s contract
    // (the proxy contract); they pass through unchanged.
    unsafe { (native.vtable().SetPrivateData)(native.as_raw(), key, size, data) }
}

/// # Safety
///
/// The proxy contract (module docs).
unsafe extern "system" fn set_interface<N, S>(this: *mut Proxy<N, S>, key: *const GUID, data: *mut c_void) -> HRESULT
where
    for<'a> &'a N: Into<&'a ID3D12Object>,
{
    // SAFETY: `this` is a live proxy (the proxy contract), so its native object lives through this call.
    let native = unsafe { &(*this).native }.into();
    // SAFETY: `native` is a live `ID3D12Object`, and the caller's arguments meet `SetPrivateDataInterface`'s
    // contract (the proxy contract); they pass through unchanged.
    unsafe { (native.vtable().SetPrivateDataInterface)(native.as_raw(), key, data) }
}

/// # Safety
///
/// The proxy contract (module docs).
unsafe extern "system" fn set_name<N, S>(this: *mut Proxy<N, S>, name: PCWSTR) -> HRESULT
where
    for<'a> &'a N: Into<&'a ID3D12Object>,
{
    // SAFETY: `this` is a live proxy (the proxy contract), so its native object lives through this call.
    let native = unsafe { &(*this).native }.into();
    // SAFETY: `native` is a live `ID3D12Object`, and `name` is null or NUL-terminated (the proxy contract);
    // it passes through unchanged.
    unsafe { (native.vtable().SetName)(native.as_raw(), name) }
}

/// # Safety
///
/// The proxy contract (module docs).
unsafe extern "system" fn get_device<N, S>(this: *mut Proxy<N, S>, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // Only child tables carry this slot. Query the guest's parent, retaining
    // its identity across device and child calls.
    // SAFETY: `this` is a live proxy (the proxy contract).
    let Some(parent) = (unsafe { &(*this).parent }) else {
        return E_POINTER;
    };
    // SAFETY: `iid` and `out` are the caller's, valid as `QueryInterface` requires (the proxy contract).
    unsafe { parent.query(iid, out) }
}

pub(crate) const fn unsupported_slots<const L: usize>() -> Slots<L> {
    let mut slots = [MISSING[0]; L];
    let mut i = 1;
    while i < L {
        slots[i] = MISSING[i];
        i += 1;
    }
    slots
}

pub(crate) const fn object_slots<N, S, const L: usize>() -> Slots<L>
where
    for<'a> &'a N: Into<&'a ID3D12Object>,
{
    let mut slots = unsupported_slots();
    slots[0] = crate::slot!(query::<N, S>);
    slots[1] = crate::slot!(add_ref::<N, S>);
    slots[2] = crate::slot!(release::<N, S>);
    slots[3] = crate::slot!(get_private::<N, S>);
    slots[4] = crate::slot!(set_private::<N, S>);
    slots[5] = crate::slot!(set_interface::<N, S>);
    slots[6] = crate::slot!(set_name::<N, S>);
    slots
}

pub(crate) const fn child_slots<N, S, const L: usize>() -> Slots<L>
where
    for<'a> &'a N: Into<&'a ID3D12Object>,
{
    let mut slots = object_slots::<N, S, L>();
    slots[7] = crate::slot!(get_device::<N, S>);
    slots
}
