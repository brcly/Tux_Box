//! Xbox file-to-memory DirectStorage using Windows file handles, RFC 1950
//! streams and BCPack (BC1, BC3, BC4, BC5, BC6H, BC7).
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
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
#![allow(non_snake_case)]
// TuxBox runs on 64-bit hosts only, so a u64 converts to usize without loss
// (`usize::try_from(..).expect("64-bit usize")` cannot fail).
const _: () = assert!(usize::BITS == 64);

mod abi;
mod access;
mod decode;
mod diag;
mod queue;
mod xcrd;

use abi::*;
use core::ffi::c_void;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::os::windows::{
    ffi::OsStringExt,
    fs::OpenOptionsExt,
    io::{AsRawHandle, IntoRawHandle},
};
use std::sync::{
    Arc, Condvar, Mutex, OnceLock,
    atomic::{AtomicI32, Ordering},
};
use windows::Win32::Foundation::*;
use windows::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
use windows_core::{GUID, HRESULT, IUnknown, Interface, implement};

const E_PENDING: HRESULT = HRESULT(0x8000000a_u32.cast_signed());

#[implement(IFactory2)]
struct Factory;
#[implement(IFile)]
struct StorageFile {
    backing: Arc<FileBacking>,
}

struct FileBacking {
    id: u64,
    state: Mutex<FileState>,
    idle: Condvar,
}
struct FileState {
    handle: Option<Arc<File>>,
    overlapped: Option<Arc<File>>,
    requests: usize,
}
struct FileRead {
    file: Arc<File>,
    overlapped: bool,
    backing: Arc<FileBacking>,
}
impl FileBacking {
    fn capture(self: &Arc<Self>) -> Result<FileRead, HRESULT> {
        let mut state = lock(&self.state);
        let (file, overlapped) = match (&state.overlapped, &state.handle) {
            (Some(ov), _) => (Arc::clone(ov), true),
            (None, Some(sync)) => (Arc::clone(sync), false),
            (None, None) => return Err(E_HANDLE),
        };
        state.requests += 1;
        Ok(FileRead { file, overlapped, backing: Arc::clone(self) })
    }
}
impl Drop for FileRead {
    fn drop(&mut self) {
        let mut state = lock(&self.backing.state);
        state.requests -= 1;
        if state.requests == 0 {
            self.backing.idle.notify_all();
        }
    }
}
#[implement(IStatus)]
struct Status {
    values: Arc<[AtomicI32]>,
}

// SAFETY: the singleton carries no mutable state, and its COM reference count is atomic.
unsafe impl Send for IFactory2 {}
// SAFETY: as above.
unsafe impl Sync for IFactory2 {}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn is_queue_iid(id: &GUID) -> bool {
    *id == IQueue2::IID || *id == IQueue1::IID || *id == IQueue::IID || *id == IUnknown::IID
}

/// # Safety
///
/// `iid` must be null or a readable GUID, and `out` null or writable.
unsafe fn output<I: Interface>(iid: *const GUID, out: *mut *mut c_void) -> Result<(), HRESULT> {
    if out.is_null() {
        return Err(E_POINTER);
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output.
    unsafe { out.write(core::ptr::null_mut()) };
    // SAFETY: `iid` is null or the caller's readable GUID.
    match unsafe { iid.as_ref() } {
        None => Err(E_POINTER),
        Some(id) if *id == I::IID || *id == IUnknown::IID => Ok(()),
        _ => Err(E_NOINTERFACE),
    }
}

/// Creates or obtains the process-wide Xbox storage factory.
///
/// # Safety
/// `iid` and `out` must point to a readable GUID and writable COM output.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn DStorageGetFactory(iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    static FACTORY: OnceLock<IFactory2> = OnceLock::new();
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: both were checked non-null; `query` writes `out` by the COM rules.
    unsafe { FACTORY.get_or_init(|| Factory.into()).query(iid, out) }
}

impl IFactory_Impl for Factory_Impl {
    unsafe fn CreateQueue(&self, desc: *const QueueDesc, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: `out` was checked non-null and is writable.
        unsafe { out.write(core::ptr::null_mut()) };
        // SAFETY: each is null or readable (the COM contract).
        let (Some(id), Some(desc)) = (unsafe { (iid.as_ref(), desc.as_ref()) }) else {
            return E_POINTER;
        };
        if !is_queue_iid(id) {
            return E_NOINTERFACE;
        }
        // SAFETY: `desc` is the caller's readable queue description, as `queue::create` requires.
        match unsafe { queue::create(desc, false) } {
            // SAFETY: `iid` and `out` are the caller's COM arguments, checked above.
            Ok(queue) => unsafe { queue.query(iid, out) },
            Err(hr) => hr,
        }
    }
    unsafe fn OpenFile(&self, path: *const u16, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        // SAFETY: `iid` and `out` are the caller's COM arguments, which `output` checks.
        if let Err(hr) = unsafe { output::<IFile>(iid, out) } {
            return hr;
        }
        if path.is_null() {
            return E_POINTER;
        }
        // The caller supplies a NUL-terminated Windows path for the duration of OpenFile.
        let wide = windows::core::PCWSTR(path);
        // SAFETY: the caller supplies a NUL-terminated path for the duration of the call (above).
        let path = OsString::from_wide(unsafe { wide.as_wide() });
        let share = (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE).0;
        match OpenOptions::new().read(true).share_mode(share).open(&path) {
            Ok(file) => {
                // Open a companion FILE_FLAG_OVERLAPPED handle so parallel storage
                // workers do not serialize inside kernel ReadFile.
                let overlapped = OpenOptions::new()
                    .read(true)
                    .share_mode(share)
                    .custom_flags(FILE_FLAG_OVERLAPPED.0)
                    .open(&path)
                    .ok()
                    .map(Arc::new);
                {
                    let mut s = storage_stats();
                    s.files += 1;
                    s.peak_files = s.peak_files.max(s.files);
                    s.total_files = s.total_files.saturating_add(1);
                }
                let file_id = {
                    static NEXT_FILE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                    NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed)
                };
                let object: IFile = StorageFile {
                    backing: Arc::new(FileBacking {
                        id: file_id,
                        state: Mutex::new(FileState { handle: Some(Arc::new(file)), overlapped, requests: 0 }),
                        idle: Condvar::new(),
                    }),
                }
                .into();
                // SAFETY: `output` checked `out`, which is writable.
                unsafe { out.write(object.into_raw()) };
                S_OK
            }
            Err(error) => HRESULT::from_win32(error.raw_os_error().unwrap_or(1).cast_unsigned()),
        }
    }
    unsafe fn CreateStatusArray(
        &self,
        capacity: u32,
        _: *const i8,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        // SAFETY: as for `OpenFile`.
        if let Err(hr) = unsafe { output::<IStatus>(iid, out) } {
            return hr;
        }
        if capacity == 0 {
            return E_INVALIDARG;
        }
        let mut values = Vec::new();
        if values.try_reserve_exact(capacity as usize).is_err() {
            return E_OUTOFMEMORY;
        }
        values.resize_with(capacity as usize, || AtomicI32::new(S_OK.0));
        let obj: IStatus = Status { values: values.into() }.into();
        // SAFETY: as for `OpenFile`.
        unsafe { out.write(obj.into_raw()) };
        S_OK
    }
    unsafe fn SetCpuAffinity(&self, _: u64) -> HRESULT {
        E_NOTIMPL
    }
    unsafe fn SetDebugFlags(&self, _: u32) {}
    unsafe fn SetStagingBufferSize(&self, size: u32) -> HRESULT {
        let mut scratch = lock(&STAGING);
        let mut stats = storage_stats();
        if stats.files != 0 || stats.priorities.iter().any(|p| p.queues != 0) {
            return E_INVALIDARG;
        }
        let mut bytes = Vec::new();
        if bytes.try_reserve_exact(size as usize).is_err() {
            return E_OUTOFMEMORY;
        }
        *scratch = Some((size as usize, bytes));
        stats.title_bytes = size;
        stats.peak_title_bytes = stats.peak_title_bytes.max(size);
        S_OK
    }
}

impl IFile_Impl for StorageFile_Impl {
    unsafe fn Close(&self) {
        let mut state = lock(&self.backing.state);
        state.handle.take();
        state.overlapped.take();
        let _idle = self.backing.idle.wait_while(state, |state| state.requests != 0).unwrap_or_else(|e| e.into_inner());
        decode::purge_zlib_cache(self.backing.id);
    }
    unsafe fn GetHandle(&self) -> *mut c_void {
        lock(&self.backing.state)
            .handle
            .as_ref()
            .and_then(|file| file.try_clone().ok())
            .map_or(core::ptr::null_mut(), IntoRawHandle::into_raw_handle)
    }
}

impl IStatus_Impl for Status_Impl {
    unsafe fn IsComplete(&self, index: u32) -> bool {
        self.values.get(index as usize).is_some_and(|v| v.load(Ordering::Acquire) != E_PENDING.0)
    }
    unsafe fn GetHResult(&self, index: u32) -> HRESULT {
        self.values.get(index as usize).map_or(E_INVALIDARG, |v| HRESULT(v.load(Ordering::Acquire)))
    }
}

static STAGING: Mutex<Option<(usize, Vec<u8>)>> = Mutex::new(None);
fn storage_stats() -> std::sync::MutexGuard<'static, StorageStats> {
    static STATS: std::sync::LazyLock<Mutex<StorageStats>> = std::sync::LazyLock::new(Default::default);
    lock(&STATS)
}
impl Drop for FileBacking {
    fn drop(&mut self) {
        decode::purge_zlib_cache(self.id);
        storage_stats().files -= 1;
    }
}
impl IFactory1_Impl for Factory_Impl {
    unsafe fn GetStats(&self, stats: *mut StorageStats) {
        if !stats.is_null() {
            // SAFETY: `stats` is non-null here and writable.
            unsafe {
                stats.write(*storage_stats());
            }
        }
    }
}
impl IFactory2_Impl for Factory_Impl {
    unsafe fn CreateQueue1(&self, desc: *const QueueDesc1, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: `out` was checked non-null and is writable.
        unsafe {
            out.write(core::ptr::null_mut());
        }
        // SAFETY: each is null or readable (the COM contract).
        let (Some(id), Some(desc)) = (unsafe { (iid.as_ref(), desc.as_ref()) }) else {
            return E_POINTER;
        };
        if !is_queue_iid(id) {
            return E_NOINTERFACE;
        }
        if desc.options > 1 {
            return E_INVALIDARG;
        }
        // SAFETY: `desc.desc` is part of the caller's readable description, as `queue::create` requires.
        match unsafe { queue::create(&desc.desc, desc.options == 1) } {
            // SAFETY: `iid` and `out` are the caller's COM arguments, checked above.
            Ok(queue) => unsafe { queue.query(iid, out) },
            Err(e) => e,
        }
    }
}
