//! The analytics class behind `XSystemGetAnalyticsInfo` (`XSystem.h`). Its
//! class IID is also its only interface IID, and its slot 3 returns
//! `XSystemAnalyticsInfo` by value: the wrapper in xgameruntime.lib passes a
//! hidden return pointer in RDX and copies 144 bytes from it.
use super::{INVALID, NO_INTERFACE, OK, Object, POINTER, add_ref, same};
use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;
use windows_sys::core::GUID;

pub(super) const CLASS: GUID = GUID::from_u128(0xb884675d_b738_4a9c_815d_9a9a1e0c6c9b);

/// The family and form a desktop title reports.
const FAMILY: &[u8] = b"Windows";
const FORM: &[u8] = b"Desktop";

/// `XVersion` (`XGameRuntimeTypes.h`): four 16-bit fields in one 64-bit value.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Version {
    major: u16,
    minor: u16,
    build: u16,
    revision: u16,
}

impl Version {
    const ZERO: Self = Self { major: 0, minor: 0, build: 0, revision: 0 };
}

/// `XSystemAnalyticsInfo` (`XSystem.h`): two versions and two 64-byte strings.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Info {
    os_version: Version,
    hosting_version: Version,
    family: [u8; 64],
    form: [u8; 64],
}

impl Info {
    const ZERO: Self =
        Self { os_version: Version::ZERO, hosting_version: Version::ZERO, family: [0; 64], form: [0; 64] };
}

// XSystem.h's XSystemAnalyticsInfo, which xgameruntime.lib copies whole.
const _: () = assert!(size_of::<Version>() == 8 && size_of::<Info>() == 144);

/// Slot 3: `XSystemAnalyticsInfo XSystemGetAnalyticsInfo()`. A struct this
/// large comes back through the hidden return pointer, which the callee also
/// returns, so fill it and hand it back.
///
/// # Safety
///
/// The slot contract (`services` module docs).
pub(super) unsafe extern "system" fn info(_: &Object, out: *mut Info) -> *mut Info {
    if out.is_null() {
        // The wrapper always passes a buffer; a null one still gets a record.
        return ptr::from_ref(&ZERO).cast_mut();
    }
    // SAFETY: `out` was checked non-null and is the wrapper's return buffer for one `Info` (the slot
    // contract).
    unsafe { out.write(record()) };
    out
}

/// The class IID is its only interface IID, so QueryInterface answers that and
/// IUnknown and refuses the rest.
///
/// # Safety
///
/// The slot contract (`services` module docs).
pub(super) unsafe extern "system" fn query(this: &Object, iid: *const GUID, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is writable for one pointer (the slot contract).
    unsafe { out.write(ptr::null_mut()) };
    // SAFETY: `iid` is null or a GUID (the slot contract), and `as_ref` maps null to `None`.
    let Some(iid) = (unsafe { iid.as_ref() }) else {
        return INVALID;
    };
    if !same(iid, &CLASS) && !same(iid, &super::UNKNOWN) {
        return NO_INTERFACE;
    }
    add_ref(this);
    // SAFETY: `out` was checked non-null and is writable for one pointer (the slot contract).
    unsafe { out.write(ptr::from_ref(this).cast_mut().cast()) };
    OK
}

/// The docs report the system OS in `osVersion` on a desktop, and typically
/// the same in `hostingOsVersion`.
fn record() -> Info {
    let version = os_version();
    let mut info = Info { os_version: version, hosting_version: version, ..Info::ZERO };
    info.family[..FAMILY.len()].copy_from_slice(FAMILY);
    info.form[..FORM.len()].copy_from_slice(FORM);
    info
}

/// The real Windows version; `GetVersionExW` would report 6.2 without a
/// manifest. `OSVERSIONINFOW` has no revision, so that stays zero.
fn os_version() -> Version {
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;
    let mut os = OSVERSIONINFOW {
        dwOSVersionInfoSize: u32::try_from(size_of::<OSVERSIONINFOW>()).expect("a 276-byte record"),
        ..Default::default()
    };
    // SAFETY: `os` is a local `OSVERSIONINFOW` with its size field set, as `RtlGetVersion` requires.
    if unsafe { RtlGetVersion(&mut os) } < 0 {
        return Version::ZERO;
    }
    Version {
        major: u16::try_from(os.dwMajorVersion).unwrap_or(u16::MAX),
        minor: u16::try_from(os.dwMinorVersion).unwrap_or(u16::MAX),
        build: u16::try_from(os.dwBuildNumber).unwrap_or(u16::MAX),
        revision: 0,
    }
}

static ZERO: Info = Info::ZERO;

#[cfg(test)]
#[path = "tests/analytics.rs"]
mod tests;
