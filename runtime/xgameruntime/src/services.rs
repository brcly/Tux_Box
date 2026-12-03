//! Offline platform services for a single local console user.
//!
//! Slot numbers come from the interfaces the console wrappers ask for, not from
//! the header order: undocumented methods sit between the documented ones (see
//! evidence/matrix-awakens/runtime-wrappers.csv and the runtime probe).
//! Only behaviour a title can observe offline is modelled: one signed-in adult
//! user with every privilege, a fully installed package, a local storage
//! folder, no network connectivity and an SDR display.
//!
//! # Calling contract
//!
//! The `unsafe extern "system"` slot handlers are called through a runtime
//! class's vtable (`probe.rs`) with the arguments of the GDK method in that
//! slot. Each pointer argument is null or valid as the GDK documents it for the
//! call: outputs writable for their documented size, strings NUL-terminated,
//! callbacks callable with their documented signature, and an XAsyncBlock alive
//! until its operation completes. The handlers check for null themselves. This
//! is "the slot contract" their SAFETY comments refer to.
use super::{INVALID, OK, Object, POINTER, queue};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

mod user;
pub(super) use user::*;
mod mount;
pub(super) use mount::*;

const E_PENDING: i32 = 0x8000000Au32.cast_signed();
const NOT_FOUND: i32 = 0x80070490u32.cast_signed();
const INSUFFICIENT_BUFFER: i32 = 0x8007007au32.cast_signed();
const USER_ID: u64 = 0x0009_0000_0000_1001;
const LOCAL_ID: u64 = 1;

/// Serializes the tests that set the process environment.
#[cfg(test)]
pub(super) static TEST_ENV_LOCK: Mutex<()> = Mutex::new(());

/// The single local user. A user handle is the address of this value.
#[repr(C)]
struct User {
    magic: u64,
}
static USER: User = User { magic: 0x5458_4255_5345_5221 };

pub(super) fn user_handle() -> *mut c_void {
    core::ptr::from_ref(&USER).cast_mut().cast()
}

pub(super) fn is_user(handle: *mut c_void) -> bool {
    handle == user_handle()
}

// ---------------------------------------------------------------------------
// Asynchronous operations started by these services. XAsyncBlock layout:
// queue handle, context, completion callback, then internal storage.

#[derive(Clone, Copy)]
pub(super) enum Payload {
    Empty,
    User,
    SaveProvider,
    Mount,
    StoreLicense,
}

struct Operation {
    status: i32,
    size: usize,
    payload: Payload,
    run_only: bool,
}

static OPERATIONS: LazyLock<Mutex<HashMap<usize, Operation>>> = LazyLock::new(Default::default);
static COMPLETED_RUN_KEYS: LazyLock<Mutex<std::collections::VecDeque<usize>>> = LazyLock::new(Default::default);
const MAX_COMPLETED_RUN_KEYS: usize = 4096;

fn record_completed_run(key: usize) {
    let mut q = COMPLETED_RUN_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    q.push_back(key);
    let mut evicted = Vec::new();
    while q.len() > MAX_COMPLETED_RUN_KEYS {
        if let Some(old) = q.pop_front() {
            evicted.push(old);
        }
    }
    drop(q);
    if !evicted.is_empty() {
        let mut ops = OPERATIONS.lock().unwrap_or_else(|e| e.into_inner());
        for old in evicted {
            if ops.get(&old).is_some_and(|o| o.run_only && o.status != E_PENDING) {
                ops.remove(&old);
            }
        }
    }
}

type Completion = unsafe extern "system" fn(*mut c_void);

/// # Safety
///
/// `block` must be a live XAsyncBlock whose callback field is null or a
/// completion routine taking the block.
unsafe extern "system" fn deliver(block: *mut c_void, _canceled: bool) {
    // SAFETY: the guest keeps its XAsyncBlock alive until completion.
    let callback = unsafe { block.cast::<usize>().add(2).read() };
    if callback != 0 {
        // SAFETY: a non-zero callback field holds the title's XAsyncCompletionRoutine, which takes the block.
        let callback: Completion = unsafe { core::mem::transmute(callback) };
        // SAFETY: the title's completion routine, called with the block it was registered on, alive until
        // this completion (above).
        unsafe { callback(block) };
    }
}

/// Record a completed operation and run the block's callback on its queue.
///
/// # Safety
///
/// `block` must be null or the title's XAsyncBlock, alive until this operation
/// completes and, when it has a callback, until that callback has run.
pub(super) unsafe fn complete(block: *mut c_void, status: i32, size: usize, payload: Payload) -> i32 {
    if block.is_null() {
        return INVALID;
    }
    // Read the block before publishing the result: once the result is visible, a title that set no
    // callback may free the block.
    // SAFETY: a nonnull XAsyncBlock begins with its queue handle, and its callback field is the
    // third pointer; the block is alive until this operation completes (`# Safety`).
    let (queue, callback) = unsafe { (block.cast::<usize>().read(), block.cast::<usize>().add(2).read()) };
    let key = block as usize;
    let run_only = {
        let mut ops = OPERATIONS.lock().unwrap_or_else(|e| e.into_inner());
        let was_run_only = ops.get(&key).is_some_and(|o| o.run_only);
        ops.insert(key, Operation { status, size, payload, run_only: was_run_only });
        was_run_only
    };
    if run_only {
        record_completed_run(key);
    }
    // Without a callback nothing may touch the block again, but the queue still gets its item.
    let route: queue::Callback = if callback == 0 { ignore } else { deliver };
    // SAFETY: `queue` is the block's queue handle or zero; with a callback the block stays alive until
    // `deliver` runs, and `ignore` never reads it, as `submit_completion` requires.
    if unsafe { queue::submit_completion(queue, block, route) } != OK {
        // No usable queue: deliver synchronously, as the console does when the
        // completion port is immediate.
        // SAFETY: as above.
        unsafe { route(block, false) };
    }
    OK
}

/// The completion of a block with no callback, which must not touch the block.
///
/// # Safety
///
/// None: neither argument is used.
unsafe extern "system" fn ignore(_block: *mut c_void, _canceled: bool) {}

/// XAsyncRun(async, work) (threading slot 6): run `work(async)` on the block's
/// work port, then complete with its result.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn async_run(_: &Object, block: *mut c_void, work: *mut c_void) -> i32 {
    if block.is_null() || work.is_null() {
        return INVALID;
    }
    type Work = unsafe extern "system" fn(*mut c_void) -> i32;
    /// # Safety
    ///
    /// `ptr` must be zero or a record `async_run` boxed, not yet freed.
    unsafe fn drop_run_record(ptr: usize) {
        if ptr != 0 {
            // SAFETY: a non-zero `ptr` is the record boxed below, which the queue hands back exactly once
            // when it drops the work.
            unsafe { drop(Box::from_raw(ptr as *mut (usize, usize))) };
        }
    }
    /// # Safety
    ///
    /// `record` must be a record `async_run` boxed, consumed here once.
    unsafe extern "system" fn run(record: *mut c_void, _canceled: bool) {
        // SAFETY: allocated below and consumed exactly once.
        let record = unsafe { Box::from_raw(record.cast::<(usize, usize)>()) };
        let block = record.0 as *mut c_void;
        // SAFETY: `record.1` is the work routine the title passed to XAsyncRun, checked non-null, with this
        // signature.
        let work: Work = unsafe { core::mem::transmute(record.1) };
        // SAFETY: the title's routine, called with its own block, alive until it completes.
        let status = unsafe { work(block) };
        // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as
        // `complete` requires.
        unsafe { complete(block, status, 0, Payload::Empty) };
    }
    OPERATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(block as usize, Operation { status: E_PENDING, size: 0, payload: Payload::Empty, run_only: true });
    // SAFETY: `block` was checked non-null, and an XAsyncBlock begins with its queue handle.
    let queue = unsafe { block.cast::<usize>().read() };
    let record = Box::into_raw(Box::new((block as usize, work as usize)));
    // SAFETY: the queue owns `record` from here; `run` or `drop_run_record` consumes it, once.
    let status =
        unsafe { queue::submit_port(queue, 0, record.cast(), run, std::time::Duration::ZERO, Some(drop_run_record)) };
    if status != OK {
        // SAFETY: the queue refused the work, so `record` is still ours to free, once.
        unsafe { drop(Box::from_raw(record)) };
        OPERATIONS.lock().unwrap_or_else(|e| e.into_inner()).remove(&(block as usize));
    }
    status
}

/// XAsyncGetStatus (threading slot 3) for operations started here.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn async_status(_: &Object, block: *mut c_void, wait: bool) -> i32 {
    loop {
        let status = match OPERATIONS.lock().unwrap_or_else(|e| e.into_inner()).get(&(block as usize)) {
            Some(operation) => operation.status,
            None => {
                super::report(format_args!("XAsyncGetStatus for an operation not started by TuxBox"));
                return INVALID;
            }
        };
        if status != E_PENDING || !wait {
            return status;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// XAsyncGetResultSize (threading slot 4).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn async_result_size(_: &Object, block: *mut c_void, size: *mut usize) -> i32 {
    if size.is_null() {
        return POINTER;
    }
    let operations = OPERATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(operation) = operations.get(&(block as usize)) else { return INVALID };
    // SAFETY: `size` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { size.write(operation.size) };
    operation.status
}

/// XAsyncCancel (threading slot 5). Every operation here completes at once.
pub(super) extern "system" fn async_cancel(_: &Object, block: *mut c_void) {
    if !block.is_null() {
        OPERATIONS.lock().unwrap_or_else(|e| e.into_inner()).remove(&(block as usize));
        super::save::cancel(block);
    }
}

pub(super) fn take(block: *mut c_void) -> Result<Payload, i32> {
    let mut operations = OPERATIONS.lock().unwrap_or_else(|e| e.into_inner());
    match operations.get(&(block as usize)) {
        None => Err(INVALID),
        Some(operation) if operation.status == E_PENDING => Err(E_PENDING),
        Some(operation) if operation.status < 0 => {
            let status = operation.status;
            operations.remove(&(block as usize));
            Err(status)
        }
        Some(_) => Ok(operations.remove(&(block as usize)).map(|o| o.payload).ok_or(INVALID)?),
    }
}

// ---------------------------------------------------------------------------
// Registration tokens, shared by the user, package and network handlers.

fn next_token() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TOKEN: AtomicU64 = AtomicU64::new(0x100);
    TOKEN.fetch_add(1, Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// XGame (class 973a344e)

fn title_id() -> u32 {
    static ID: LazyLock<u32> = LazyLock::new(|| {
        let config = std::env::current_exe()
            .ok()
            .and_then(|exe| std::fs::read_to_string(exe.with_file_name("MicrosoftGame.Config")).ok())
            .unwrap_or_default();
        config
            .split_once("<TitleId>")
            .and_then(|(_, rest)| rest.split_once('<'))
            .and_then(|(id, _)| u32::from_str_radix(id.trim(), 16).ok())
            .unwrap_or(0)
    });
    *ID
}

/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn game_title_id(_: &Object, out: *mut u32) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(title_id()) };
    OK
}

// ---------------------------------------------------------------------------
// XPackage (class af406016)

fn game_config() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|exe| std::fs::read_to_string(exe.with_file_name("MicrosoftGame.Config")).ok())
        .unwrap_or_default()
}

fn package_name_in(config: &str) -> String {
    config
        .split_once("<Identity Name=\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map_or_else(|| format!("{:08X}", title_id()), |(name, _)| name.to_owned())
}

fn package_name() -> String {
    package_name_in(&game_config())
}

/// `XPACKAGE_IDENTIFIER_MAX_LENGTH`: 32 characters and a terminator.
const PACKAGE_IDENTIFIER_MAX_LENGTH: usize = 33;

fn package_identifier_bytes(name: &str) -> Vec<u8> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.truncate(PACKAGE_IDENTIFIER_MAX_LENGTH - 1);
    bytes
}

/// XPackageGetCurrentProcessPackageIdentifier(size, buffer).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn package_identifier(_: &Object, size: usize, buffer: *mut u8) -> i32 {
    super::report(format_args!("called package_identifier"));
    if buffer.is_null() {
        return POINTER;
    }
    let name = package_identifier_bytes(&package_name());
    if size <= name.len() {
        return INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` was checked non-null and holds `size` bytes (the slot contract); the size check above
    // leaves room for the name and its terminator.
    unsafe {
        core::ptr::copy_nonoverlapping(name.as_ptr(), buffer, name.len());
        buffer.add(name.len()).write(0);
    }
    OK
}
/// XPackageIsPackagedProcess.
pub(super) extern "system" fn package_is_packaged(_: &Object) -> bool {
    super::report(format_args!("called package_is_packaged: {}", packaged_process()));
    packaged_process()
}
/// Whether this process has an installation identity, which is what
/// XPackageIsPackagedProcess reports. The launcher sets TUXBOX_PACKAGED for a
/// launch whose executable resolves inside a package root, and a value set by
/// hand wins, so a title can also be run down the loose-file path on purpose.
fn packaged_process() -> bool {
    std::env::var_os("TUXBOX_PACKAGED").is_some_and(|v| v == "1")
}

/// Whether the launcher attached the package at the drive root. It records this
/// only after it takes the drive over, so a mount can hand out `G:\` only when
/// that path really is the package.
fn package_drive_mounted() -> bool {
    std::env::var_os("TUXBOX_WINE_PACKAGE_DRIVE").is_some_and(|path| !path.is_empty())
}
// Installation monitors report a complete, launchable package. Their
// notifications run on the queue named at creation.
static MONITOR: u8 = 0;
static MONITOR_QUEUE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// XPackageCreateInstallationMonitor(identifier, selectorCount, selectors,
/// minimumUpdateIntervalMs, queue, monitor*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn package_create_monitor(
    _: &Object,
    _identifier: *const u8,
    _count: u32,
    _selectors: *const c_void,
    _interval: u32,
    queue: usize,
    out: *mut *const u8,
) -> i32 {
    MONITOR_QUEUE.store(queue, std::sync::atomic::Ordering::Relaxed);
    super::report(format_args!("called package_create_monitor"));
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(&raw const MONITOR) };
    OK
}
/// XPackageCloseInstallationMonitorHandle.
pub(super) extern "system" fn package_close_monitor(_: &Object, _monitor: *const u8) {
    super::report(format_args!("called package_close_monitor"));
}
#[repr(C)]
struct PackageInstallationProgress {
    total_bytes: u64,
    installed_bytes: u64,
    launch_bytes: u64,
    launchable: bool,
    completed: bool,
    reserved: [u8; 6], // the padding after `completed`, named so a by-value write zeroes it
}
const _: () = assert!(
    size_of::<PackageInstallationProgress>() == 32
        && core::mem::offset_of!(PackageInstallationProgress, launch_bytes) == 16
        && core::mem::offset_of!(PackageInstallationProgress, launchable) == 24
        && core::mem::offset_of!(PackageInstallationProgress, completed) == 25
);

/// XPackageGetInstallationProgress: { totalBytes, installedBytes, launchBytes: u64;
/// launchable, completed: bool }.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn package_progress(_: &Object, _monitor: *const u8, out: *mut u8) {
    super::report(format_args!("called package_progress"));
    if out.is_null() {
        return;
    }
    // SAFETY: `out` was checked non-null and holds a `PackageInstallationProgress` (the slot contract), written
    // unaligned.
    unsafe {
        out.cast::<PackageInstallationProgress>().write_unaligned(PackageInstallationProgress {
            total_bytes: 1,
            installed_bytes: 1,
            launch_bytes: 1,
            launchable: true,
            completed: true,
            reserved: [0; 6],
        });
    }
}
/// XPackageRegisterInstallationProgressChanged(monitor, context, callback, token):
/// the package is already complete, so report that once on the process queue.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn package_register_progress(
    _: &Object,
    monitor: *const u8,
    context: *mut c_void,
    callback: *mut c_void,
    token: *mut u64,
) -> i32 {
    super::report(format_args!("called package_register_progress"));
    if callback.is_null() || token.is_null() {
        return POINTER;
    }
    type Changed = unsafe extern "system" fn(*mut c_void, *const u8);
    /// # Safety
    ///
    /// `record` must be a record the registration boxed, consumed here once.
    unsafe extern "system" fn notify(record: *mut c_void, _canceled: bool) {
        // SAFETY: allocated below and consumed exactly once.
        let record = unsafe { Box::from_raw(record.cast::<(usize, usize, usize)>()) };
        // SAFETY: `record.0` is the title's progress callback, registered with this signature.
        let callback: Changed = unsafe { core::mem::transmute(record.0) };
        super::report(format_args!("delivering installation progress to callback {:#x}", record.0));
        // SAFETY: the title's callback, called with the context and monitor it registered.
        unsafe { callback(record.1 as *mut c_void, record.2 as *const u8) };
        super::report(format_args!("installation progress callback returned"));
    }
    /// # Safety
    ///
    /// `ptr` must be zero or a record the registration boxed, not yet freed.
    unsafe fn drop_progress_record(ptr: usize) {
        if ptr != 0 {
            // SAFETY: a non-zero `ptr` is the record boxed below, which the queue hands back once.
            unsafe { drop(Box::from_raw(ptr as *mut (usize, usize, usize))) };
        }
    }
    // SAFETY: `token` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { token.write(next_token()) };
    let record = Box::into_raw(Box::new((callback as usize, context as usize, monitor as usize)));
    // Deliver after the title has recorded this registration's token.
    let queue = MONITOR_QUEUE.load(std::sync::atomic::Ordering::Relaxed);
    super::report(format_args!("installation progress queued on queue {queue:#x}"));
    // SAFETY: the queue owns `record` from here; `notify` or `drop_progress_record` consumes it, once.
    if unsafe {
        queue::submit_completion_after(
            queue,
            record.cast(),
            notify,
            std::time::Duration::from_millis(100),
            Some(drop_progress_record),
        )
    } != OK
    {
        // SAFETY: the queue refused the record, so it is still ours to free, once.
        unsafe { drop(Box::from_raw(record)) };
    }
    OK
}

/// XPackageEnumeratePackages(kind, scope, context, callback). Offline there is
/// no installed DLC or related package to report; the title enumerates
/// Content/ThisOnly and an empty, successful enumeration means "none owned".
pub(super) extern "system" fn package_enumerate(
    _: &Object,
    kind: u32,
    scope: u32,
    _context: *mut c_void,
    callback: *mut c_void,
) -> i32 {
    super::report(format_args!("called package_enumerate kind {kind} scope {scope}"));
    if callback.is_null() {
        return POINTER;
    }
    OK
}

fn gamertag_bytes(component: u32) -> Option<&'static [u8]> {
    match component {
        0 | 1 | 3 => Some(b"TuxBox\0"),
        2 => Some(b"\0"),
        _ => None,
    }
}

/// XUserGetGamertag(user, component, size, buffer, used) on interface cef4fac0.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn user_gamertag(
    _: &Object,
    user: *mut c_void,
    component: u32,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    if !is_user(user) {
        return INVALID;
    }
    let Some(name) = gamertag_bytes(component) else {
        return INVALID;
    };
    if !used.is_null() {
        // SAFETY: `used` is non-null here and writable (the slot contract).
        unsafe { used.write(name.len()) }
    };
    if buffer.is_null() {
        return POINTER;
    }
    if size < name.len() {
        return INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` was checked non-null and holds `size` bytes (the slot contract), and the size check
    // above covers the name.len() written; the source is a local value.
    unsafe { core::ptr::copy_nonoverlapping(name.as_ptr(), buffer, name.len()) };
    OK
}

/// XUserGetAgeGroup: Adult (3).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn user_age_group(_: &Object, user: *mut c_void, out: *mut u32) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(3) };
    OK
}

/// XPackageUnregisterInstallationProgressChanged and similar unregistrations.
pub(super) extern "system" fn unregister(_: &Object, _monitor: usize, _token: u64, _wait: bool) -> bool {
    super::report(format_args!("called unregister"));
    true
}

/// XSystemGetConsoleId(size, buffer, used): a stable local identifier.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn system_console_id(
    _: &Object,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    const ID: &[u8] = b"54555842-4F58-4C4F-4341-4C434F4E534F\0";
    let id = &ID[..ID.len()];
    if !used.is_null() {
        // SAFETY: `used` is non-null here and writable (the slot contract).
        unsafe { used.write(id.len()) }
    };
    if buffer.is_null() {
        return POINTER;
    }
    if size < id.len() {
        return INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` was checked non-null and holds `size` bytes (the slot contract), and the size check
    // above covers the id.len() written; the source is a local value.
    unsafe { core::ptr::copy_nonoverlapping(id.as_ptr(), buffer, id.len()) };
    OK
}

/// XSystemGetAppSpecificDeviceId(size, buffer, used). ProjectScarlett passes
/// size 45, XSystemAppSpecificDeviceIdBytes: a base64 SHA-256 (44 chars) and
/// its terminator. A fixed local identifier, like the console id.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn system_app_device_id(
    _: &Object,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    const ID: &[u8] = b"VHV4Qm94TG9jYWxBcHBTcGVjaWZpY0RldmljZUlkMDA=\0";
    if !used.is_null() {
        // SAFETY: `used` is non-null here and writable (the slot contract).
        unsafe { used.write(ID.len()) }
    };
    if buffer.is_null() {
        return POINTER;
    }
    if size < ID.len() {
        return INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` was checked non-null and holds `size` bytes (the slot contract), and the size check
    // above covers the ID.len() written; the source is a local value.
    unsafe { core::ptr::copy_nonoverlapping(ID.as_ptr(), buffer, ID.len()) };
    OK
}

// ---------------------------------------------------------------------------
// XPersistentLocalStorage (class f4faf4d4)

pub(super) fn storage_path() -> String {
    let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| "C:\\users\\Public".into());
    let path = format!("{base}\\TuxBox\\PersistentLocalStorage\\{:08X}\\", title_id());
    let _ = std::fs::create_dir_all(&path);
    path
}

#[repr(C)]
struct PersistentLocalStorageSpaceInfo {
    available_free_bytes: u64,
    total_free_bytes: u64,
    used_bytes: u64,
    total_bytes: u64,
}
const _: () = assert!(size_of::<PersistentLocalStorageSpaceInfo>() == 32);

/// XPersistentLocalStorageGetPathSize(size*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn storage_get_path_size(_: &Object, out: *mut usize) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(storage_path().len() + 1) };
    OK
}

/// XPersistentLocalStorageGetPath(size, buffer, used).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn storage_get_path(
    _: &Object,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    let path = storage_path();
    let needed = path.len() + 1;
    if !used.is_null() {
        // SAFETY: `used` is non-null here and writable (the slot contract).
        unsafe { used.write(needed) }
    };
    if buffer.is_null() {
        return POINTER;
    }
    if size < needed {
        return INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` was checked non-null and holds `size` bytes (the slot contract); the size check above
    // leaves room for the path and its terminator.
    unsafe {
        core::ptr::copy_nonoverlapping(path.as_ptr(), buffer, path.len());
        buffer.add(path.len()).write(0);
    }
    super::report(format_args!("persistent local storage at {path}"));
    OK
}

/// XPersistentLocalStorageGetSpaceInfo(spaceInfo*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn storage_get_space_info(_: &Object, out: *mut u8) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    const TOTAL: u64 = 1 << 30;
    // SAFETY: `out` was checked non-null and holds a space-info record (the slot contract), written
    // unaligned.
    unsafe {
        out.cast::<PersistentLocalStorageSpaceInfo>().write_unaligned(PersistentLocalStorageSpaceInfo {
            available_free_bytes: TOTAL,
            total_free_bytes: TOTAL,
            used_bytes: 0,
            total_bytes: TOTAL,
        });
    }
    OK
}

/// XPersistentLocalStorageMountForPackage(identifier, mount*): the folder the
/// path calls above report, handed back as the same handle the package mount
/// produces so XPackageGetMountPath* can read it.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn storage_mount(_: &Object, identifier: *const u8, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `identifier` is null or NUL-terminated (the slot contract), as `identifier_text` requires.
    let Some(name) = (unsafe { identifier_text(identifier) }) else { return NOT_FOUND };
    if !is_this_package(&name) {
        super::report(format_args!("storage_mount refused {name:?}: no persistent storage"));
        return NOT_FOUND;
    }
    let path = storage_path();
    let handle = open_mount(&path);
    if handle.is_null() {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(handle) };
    super::report(format_args!("persistent local storage mounted at {path}"));
    OK
}

// ---------------------------------------------------------------------------
// XNetworking (class 37e56907) and XDisplay (class 03f0fe74)

/// XNetworkingGetConnectivityHint: initialized, no connectivity.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn network_hint(_: &Object, out: *mut u8) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // { level, cost, ianaInterfaceType: u32; networkInitialized,
    //   approachingDataLimit, overDataLimit, roaming: bool } = 16 bytes.
    // SAFETY: `out` was checked non-null and holds the 16-byte connectivity hint (the slot contract).
    unsafe {
        out.write_bytes(0, 16);
        out.cast::<u32>().write_unaligned(1); // XNetworkingConnectivityLevelHint::None
        out.add(12).write(1); // networkInitialized
    }
    OK
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn network_register(
    _: &Object,
    _queue: usize,
    _context: *mut c_void,
    _callback: *mut c_void,
    token: *mut u64,
) -> i32 {
    if !token.is_null() {
        // SAFETY: `token` is non-null here and writable (the slot contract).
        unsafe { token.write(next_token()) }
    };
    OK
}
pub(super) extern "system" fn network_unregister(_: &Object, _token: u64, _wait: bool) -> bool {
    true
}

/// XDisplayTryEnableHdrMode: XDisplayHdrModeResult::Disabled (2).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn display_try_hdr(_: &Object, _preference: u32, info: *mut c_void) -> u32 {
    if !info.is_null() {
        // SAFETY: `info` is non-null here and holds the 12-byte result record (the slot contract).
        unsafe { info.cast::<u8>().write_bytes(0, 12) };
    }
    2
}

// ---------------------------------------------------------------------------
// XGameSave (class 704c3f58). One provider per process, stored in a folder
// beside the persistent local storage path.

static SAVE_PROVIDER: u8 = 0;

pub(super) fn save_root() -> String {
    let path = format!("{}GameSave\\", storage_path());
    let _ = std::fs::create_dir_all(&path);
    path
}

/// XGameSaveInitializeProvider(user, configurationId, syncOnDemand, provider*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn save_initialize(
    _: &Object,
    user: *mut c_void,
    _scid: *const u8,
    _sync_on_demand: bool,
    out: *mut *const u8,
) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    let choice = super::save::use_containers();
    if choice != OK {
        return choice;
    }
    super::report(format_args!("game save provider at {}", save_root()));
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(&raw const SAVE_PROVIDER) };
    OK
}
/// XGameSaveInitializeProviderAsync(user, configurationId, syncOnDemand, async).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn save_initialize_async(
    _: &Object,
    user: *mut c_void,
    _scid: *const u8,
    _sync_on_demand: bool,
    block: *mut c_void,
) -> i32 {
    if !is_user(user) {
        return INVALID;
    }
    let choice = super::save::use_containers();
    if choice != OK {
        return choice;
    }
    super::report(format_args!("game save provider (async) at {}", save_root()));
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, OK, 0, Payload::SaveProvider) }
}
/// XGameSaveInitializeProviderResult(async, provider*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn save_initialize_result(
    _: &Object,
    block: *mut c_void,
    out: *mut *const u8,
) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    match take(block) {
        Ok(Payload::SaveProvider) => {
            // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
            unsafe { out.write(&raw const SAVE_PROVIDER) };
            OK
        }
        Ok(_) => INVALID,
        Err(status) => status,
    }
}
pub(super) extern "system" fn save_close_provider(_: &Object, _provider: *const u8) {}

// ---------------------------------------------------------------------------
// XStore (class 0dd112ac). Offline there is no store backend, so only calls
// with a local answer are served, at the slots of XStoreCreateContext (3),
// XStoreCloseContextHandle (4), XStoreQueryGameLicenseAsync (28),
// XStoreQueryGameLicenseResult (29) and XStoreQueryPackageIdentifier (65).
// Products, purchases, entitlements and add-ons have no local source and stay
// on the probe, which names the slot the title asks for.

static STORE_CONTEXT: u8 = 0;

fn store_context() -> *mut c_void {
    core::ptr::from_ref(&STORE_CONTEXT).cast_mut().cast()
}

/// XStoreCreateContext(user, context*). A store handle is the address of the
/// static context. `user` is optional for PC titles and ignored here, so a null
/// handle and this runtime's local user both work; a foreign handle is refused
/// rather than dereferenced.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn store_create_context(_: &Object, user: *mut c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !user.is_null() && !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(store_context()) };
    OK
}
/// XStoreCloseContextHandle(context): the context lives in this DLL.
pub(super) extern "system" fn store_close_context(_: &Object, _context: *mut c_void) {}

/// `XStoreGameLicense` (XStore.h): `skuStoreId[18]`, four bool, the trial
/// counter, `trialUniqueId[64]`, then time_t. 104 bytes, as the 26100 header.
#[repr(C)]
struct StoreGameLicense {
    sku_store_id: [u8; 18],
    is_active: bool,
    is_trial_owned_by_this_user: bool,
    is_disc_license: bool,
    is_trial: bool,
    trial_time_remaining_in_seconds: u32,
    trial_unique_id: [u8; 64],
    expiration_date: i64,
}
const _: () = assert!(
    size_of::<StoreGameLicense>() == 104
        && core::mem::offset_of!(StoreGameLicense, is_active) == 18
        && core::mem::offset_of!(StoreGameLicense, is_trial_owned_by_this_user) == 19
        && core::mem::offset_of!(StoreGameLicense, is_disc_license) == 20
        && core::mem::offset_of!(StoreGameLicense, is_trial) == 21
        && core::mem::offset_of!(StoreGameLicense, trial_time_remaining_in_seconds) == 24
        && core::mem::offset_of!(StoreGameLicense, trial_unique_id) == 28
        && core::mem::offset_of!(StoreGameLicense, expiration_date) == 96
);

/// The licence of the package this process runs from: active, never a trial,
/// and without a SKU, purchase or expiry claim. A disc licence cannot be told
/// apart from a digital one offline, so isDiscLicense stays false.
fn local_game_license() -> StoreGameLicense {
    StoreGameLicense {
        sku_store_id: [0; 18],
        is_active: true,
        is_trial_owned_by_this_user: false,
        is_disc_license: false,
        is_trial: false,
        trial_time_remaining_in_seconds: 0,
        trial_unique_id: [0; 64],
        expiration_date: 0,
    }
}

/// XStoreQueryGameLicenseAsync(context, async).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn store_game_license_async(
    _: &Object,
    context: *mut c_void,
    block: *mut c_void,
) -> i32 {
    if context != store_context() {
        return INVALID;
    }
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, OK, size_of::<StoreGameLicense>(), Payload::StoreLicense) }
}
/// XStoreQueryGameLicenseResult(async, license*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn store_game_license_result(_: &Object, block: *mut c_void, out: *mut u8) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    match take(block) {
        Ok(Payload::StoreLicense) => {
            // SAFETY: `out` was checked non-null and holds a license record (the slot contract), written
            // unaligned.
            unsafe { out.cast::<StoreGameLicense>().write_unaligned(local_game_license()) };
            OK
        }
        Ok(_) => INVALID,
        Err(status) => status,
    }
}

fn store_id_in(config: &str) -> Option<&str> {
    config
        .split_once("<StoreId>")
        .and_then(|(_, rest)| rest.split_once('<'))
        .map(|(id, _)| id.trim())
        .filter(|id| !id.is_empty())
}

/// The package identifier when `requested` names the package this process runs
/// from. Only that package is installed here, so any other Store ID (DLC, or
/// another title) has no package to name, which the 26100 ABI reports as
/// E_INVALIDARG. Matching without case is TuxBox's choice, not a documented
/// platform rule.
fn package_identifier_for(requested: &str, config: &str) -> Option<String> {
    let store_id = store_id_in(config)?;
    store_id.eq_ignore_ascii_case(requested).then(|| package_name_in(config))
}

/// XStoreQueryPackageIdentifier(storeId, size, packageIdentifier). `size` is in
/// characters and must hold `XPACKAGE_IDENTIFIER_MAX_LENGTH`.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn store_package_identifier(
    _: &Object,
    store_id: *const u8,
    size: usize,
    buffer: *mut u8,
) -> i32 {
    if store_id.is_null() || buffer.is_null() {
        return POINTER;
    }
    if size < PACKAGE_IDENTIFIER_MAX_LENGTH {
        return INVALID;
    }
    // SAFETY: `store_id` was checked non-null and is the title's NUL-terminated Store ID (the slot contract).
    let requested = unsafe { CStr::from_ptr(store_id.cast()) }.to_string_lossy();
    let Some(identifier) = package_identifier_for(&requested, &game_config()) else {
        super::report(format_args!(
            "XStoreQueryPackageIdentifier({requested}): no installed package has that Store ID"
        ));
        return INVALID;
    };
    let bytes = package_identifier_bytes(&identifier);
    // SAFETY: `buffer` was checked non-null and holds at least `PACKAGE_IDENTIFIER_MAX_LENGTH` bytes, and the
    // identifier is truncated to one less, leaving room for its terminator.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        buffer.add(bytes.len()).write(0);
    }
    super::report(format_args!("XStoreQueryPackageIdentifier({requested}) = {identifier}"));
    OK
}

// ---------------------------------------------------------------------------
// XAccessibility (class 3e241977): closed captions and high contrast, at the
// slots of XClosedCaptionGetProperties (3), XClosedCaptionSetEnabled (4) and
// XHighContrastGetMode (5). Speech is a console feature with no host backing
// here and stays on the probe, so the log still names the slot a title asks
// for; the first is XSpeechToTextSetPositionHint (6).

/// XClosedCaptionProperties (XAccessibility.h): three XColor (a 4-byte
/// {A,R,G,B} union whose uint32 value is little-endian, so A is the low byte),
/// two uint32 enums, the scale, then Enabled. 28 bytes.
#[repr(C)]
struct ClosedCaptionProperties {
    background_color: u32,
    font_color: u32,
    window_color: u32,
    font_edge_attribute: u32,
    font_style: u32,
    font_scale: f32,
    enabled: bool,
    reserved: [u8; 3], // the padding after `enabled`, named so a by-value write zeroes it
}
const _: () = assert!(
    size_of::<ClosedCaptionProperties>() == 28
        && core::mem::offset_of!(ClosedCaptionProperties, font_color) == 4
        && core::mem::offset_of!(ClosedCaptionProperties, window_color) == 8
        && core::mem::offset_of!(ClosedCaptionProperties, font_edge_attribute) == 12
        && core::mem::offset_of!(ClosedCaptionProperties, font_style) == 16
        && core::mem::offset_of!(ClosedCaptionProperties, font_scale) == 20
        && core::mem::offset_of!(ClosedCaptionProperties, enabled) == 24
);

const CAPTION_BACKGROUND: u32 = 0x0000_00FF; // {A,R,G,B}: A=0xff, R=G=B=0, opaque black
const CAPTION_FONT: u32 = 0xFFFF_FFFF; // opaque white

/// The title's own flag (XClosedCaptionSetEnabled). TuxBox supplies no host
/// caption service, so it starts off and never claims a caption device.
static CAPTIONS_ENABLED: AtomicBool = AtomicBool::new(false);

/// XClosedCaptionGetProperties(properties*). The 26100 contract requires an
/// error while captions are off; TuxBox answers S_OK with Enabled false so a
/// title can see the class and its own flag.
///
/// ponytail: TuxBox draws no caption overlay and reads no host caption
/// settings, so there is no separate "enabled" state to return. The ceiling is
/// a title that believes captions are on whenever this call succeeds; the fix
/// is a host caption service that is already on when a title asks.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn captions_get_properties(_: &Object, out: *mut u8) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and holds a caption properties record (the slot contract), written
    // unaligned.
    unsafe {
        out.cast::<ClosedCaptionProperties>().write_unaligned(ClosedCaptionProperties {
            background_color: CAPTION_BACKGROUND,
            font_color: CAPTION_FONT,
            window_color: CAPTION_BACKGROUND,
            font_edge_attribute: 0, // XClosedCaptionFontEdgeAttribute::Default
            font_style: 0,          // XClosedCaptionFontStyle::Default
            font_scale: 1.0,
            enabled: CAPTIONS_ENABLED.load(Ordering::Relaxed),
            reserved: [0; 3],
        });
    }
    OK
}
/// XClosedCaptionSetEnabled(enabled).
pub(super) extern "system" fn captions_set_enabled(_: &Object, enabled: bool) -> i32 {
    CAPTIONS_ENABLED.store(enabled, Ordering::Relaxed);
    OK
}
/// XHighContrastGetMode(mode*): `XHighContrastMode::Off`. The process has no
/// host high-contrast setting to read, so it reports none.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn high_contrast_mode(_: &Object, out: *mut u32) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(0) };
    OK
}

// ---------------------------------------------------------------------------
// XGameRuntimeFeature (class 8836fe87)

/// XGameRuntimeIsFeatureAvailable(feature). True for the 26100 feature values
/// whose area this runtime serves: XAccessibility (0), XAsync (2), XDisplay
/// (4), XGame (5), XGameSave (7), XNetworking (10), XPackage (11),
/// XPersistentLocalStorage (12), XSystem (15), XTaskQueue (16), XThread (17)
/// and XUser (18). XStore (14) is false: its context and local licence work,
/// but products, purchases and entitlements do not exist offline, and a title
/// must not enter a store flow on that answer.
pub(super) extern "system" fn game_runtime_feature_available(_: &Object, feature: u32) -> bool {
    matches!(feature, 0 | 2 | 4 | 5 | 7 | 10 | 11 | 12 | 15 | 16 | 17 | 18)
}

#[cfg(test)]
#[path = "tests/services.rs"]
mod tests;
