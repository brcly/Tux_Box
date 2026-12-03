//! Mount handles: installed content and the persistent local storage share one table.

use super::*;

// ---------------------------------------------------------------------------
// Mounts. XPackageGetMountPath*, XPackageCloseMountHandle, the asynchronous
// package mount and the persistent local storage mount all share one handle
// table. A handle is a table key, so a closed or foreign handle is refused
// rather than dereferenced, and closing one twice does nothing.

/// Installed content is the package the launcher attaches at the drive root.
pub(super) const PACKAGE_MOUNT_PATH: &str = "G:\\";

pub(super) struct Mount {
    pub(super) path: CString,
}

pub(super) static MOUNTS: LazyLock<Mutex<HashMap<usize, Mount>>> = LazyLock::new(Default::default);
pub(super) static NEXT_MOUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0x4D4F_0010);

pub(super) fn open_mount(path: &str) -> *mut c_void {
    let Ok(path) = CString::new(path) else { return core::ptr::null_mut() };
    let key = NEXT_MOUNT.fetch_add(0x10, std::sync::atomic::Ordering::Relaxed);
    MOUNTS.lock().unwrap_or_else(|e| e.into_inner()).insert(key, Mount { path });
    key as *mut c_void
}

pub(super) fn mounted_path(handle: *const c_void) -> Option<CString> {
    if handle.is_null() {
        return None;
    }
    MOUNTS.lock().unwrap_or_else(|e| e.into_inner()).get(&(handle as usize)).map(|mount| mount.path.clone())
}

/// A package identifier the title passes, as text.
///
/// # Safety
///
/// `identifier` must be null or a NUL-terminated string.
pub(super) unsafe fn identifier_text(identifier: *const u8) -> Option<String> {
    if identifier.is_null() {
        return None;
    }
    // SAFETY: `identifier` was checked non-null and is the title's NUL-terminated identifier (the slot
    // contract).
    unsafe { core::ffi::CStr::from_ptr(identifier.cast()) }.to_str().ok().map(str::to_owned)
}

pub(super) fn is_this_package(identifier: &str) -> bool {
    identifier.eq_ignore_ascii_case(&package_name())
}

/// XPackageMountWithUiAsync(identifier, async). Offline the only content that
/// can be mounted is the running package, and only once the launcher has put it
/// on the drive root; any other identifier, or a package that is not attached,
/// names content this process cannot open.
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn package_mount(_: &Object, identifier: *const u8, block: *mut c_void) -> i32 {
    crate::report(format_args!("called package_mount"));
    if block.is_null() {
        return INVALID;
    }
    // SAFETY: `identifier` is null or NUL-terminated (the slot contract), as `identifier_text` requires.
    let status = match unsafe { identifier_text(identifier) } {
        Some(name) if is_this_package(&name) && package_drive_mounted() => OK,
        Some(_) => {
            crate::report(format_args!("package_mount refused: the package is not on the drive root"));
            NOT_FOUND
        }
        None => {
            crate::report(format_args!("package_mount refused: no identifier"));
            NOT_FOUND
        }
    };
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, status, 0, Payload::Mount) }
}

/// XPackageMountWithUiResult(async, mount*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn package_mount_result(
    _: &Object,
    block: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    match take(block) {
        Ok(Payload::Mount) => {
            let handle = open_mount(PACKAGE_MOUNT_PATH);
            if handle.is_null() {
                return INVALID;
            }
            // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
            unsafe { out.write(handle) };
            OK
        }
        Ok(_) => INVALID,
        Err(status) => status,
    }
}

/// XPackageGetMountPathSize(mount, pathSize*). The size includes the terminator.
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn mount_path_size(_: &Object, handle: *const c_void, out: *mut usize) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    let Some(path) = mounted_path(handle) else { return INVALID };
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(path.as_bytes_with_nul().len()) };
    OK
}

/// XPackageGetMountPath(mount, pathSize, path).
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn mount_path(_: &Object, handle: *const c_void, size: usize, out: *mut u8) -> i32 {
    let Some(path) = mounted_path(handle) else { return INVALID };
    if out.is_null() {
        return POINTER;
    }
    let needed = path.as_bytes_with_nul().len();
    if size < needed {
        return INSUFFICIENT_BUFFER;
    }
    // SAFETY: `out` was checked non-null and holds `size` bytes (the slot contract), and the size check above
    // covers the needed written; the source is a local value.
    unsafe { core::ptr::copy_nonoverlapping(path.as_ptr().cast::<u8>(), out, needed) };
    OK
}

/// XPackageCloseMountHandle(mount). A stale handle is not an error.
pub(crate) extern "system" fn close_mount(_: &Object, handle: *const c_void) {
    if !handle.is_null() {
        MOUNTS.lock().unwrap_or_else(|e| e.into_inner()).remove(&(handle as usize));
    }
}
