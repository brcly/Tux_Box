//! XGameSave containers, updates and blobs (class 704c3f58), in documented order.
//! ProjectScarlett creates, writes, commits, enumerates and reads containers through
//! this table. Quota, delete and the remaining slots follow the header unobserved.
//!
//! # Calling contract
//!
//! The `unsafe extern "system"` handlers here are slots too, so they follow the
//! slot contract in the `services` module docs; their SAFETY comments call it
//! "the slot contract".
use super::services::{Payload, complete, is_user, save_root, storage_path, take};
use super::{INVALID, OK, Object, POINTER, report, save_store as store};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{LazyLock, Mutex};

const INVALID_CONTAINER_NAME: i32 = 0x80830001u32.cast_signed();
const WRITE_FAULT: i32 = 0x8007001du32.cast_signed();
const UPDATE_TOO_BIG: i32 = 0x80830005u32.cast_signed();
const PROVIDED_BUFFER_TOO_SMALL: i32 = 0x80830007u32.cast_signed();
const BLOB_NOT_FOUND: i32 = 0x80830008u32.cast_signed();
const PROVIDER_MISMATCH: i32 = 0x8083000fu32.cast_signed();
/// Bytes one title may store, in either save system.
const QUOTA: u64 = 256 << 20;

struct Container {
    name: String,
}
struct Update {
    container: String,
    display: String,
    changes: Vec<(String, Option<Vec<u8>>)>,
}

// Handles are table keys, so a stale or foreign handle is rejected.
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0x5358_0010);
static CONTAINERS: LazyLock<Mutex<HashMap<usize, Container>>> = LazyLock::new(Default::default);
static UPDATES: LazyLock<Mutex<HashMap<usize, Update>>> = LazyLock::new(Default::default);
static READS: LazyLock<Mutex<HashMap<usize, Blobs>>> = LazyLock::new(Default::default);
static FOLDERS: LazyLock<Mutex<HashMap<usize, CString>>> = LazyLock::new(Default::default);
type Blobs = Vec<(String, Vec<u8>)>;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
fn handle() -> usize {
    NEXT.fetch_add(0x10, std::sync::atomic::Ordering::Relaxed)
}
fn root() -> PathBuf {
    save_root().into()
}
/// # Safety
///
/// `p` must be null or point to a NUL-terminated string.
unsafe fn text(p: *const c_char) -> String {
    // SAFETY: `p` is non-null here and NUL-terminated (`# Safety`).
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}
fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

#[repr(C)]
struct ContainerInfo {
    name: *const c_char,
    display: *const c_char,
    blobs: u32,
    size: u64,
    modified: i64,
    needs_sync: bool,
}
#[repr(C)]
pub(super) struct BlobInfo {
    name: *const c_char,
    size: u32,
}
#[repr(C)]
pub(super) struct Blob {
    info: BlobInfo,
    data: *mut u8,
}
const _: () = assert!(size_of::<ContainerInfo>() == 48 && size_of::<BlobInfo>() == 16 && size_of::<Blob>() == 24);

type ContainerCallback = unsafe extern "system" fn(*const ContainerInfo, *mut c_void) -> bool;
type BlobCallback = unsafe extern "system" fn(*const BlobInfo, *mut c_void) -> bool;

/// # Safety
///
/// `callback` must be null or a function of the `ContainerCallback` signature that accepts `context`.
unsafe fn each_container(found: Vec<store::Container>, context: *mut c_void, callback: *mut c_void) -> i32 {
    if callback.is_null() {
        return POINTER;
    }
    // SAFETY: `callback` is non-null (checked above) and, per `# Safety`, a function of this signature.
    let callback: ContainerCallback = unsafe { core::mem::transmute(callback) };
    for c in found {
        let (name, display) = (cstring(&c.name), cstring(&c.display));
        let info = ContainerInfo {
            name: name.as_ptr(),
            display: display.as_ptr(),
            blobs: u32::try_from(c.blobs.len()).expect("a short list"),
            size: c.blobs.iter().map(|b| u64::from(b.1)).sum(),
            modified: c.modified,
            needs_sync: false,
        };
        // SAFETY: the title's callback (above), given a record whose strings outlive the call and the context
        // it passed.
        if !unsafe { callback(&info, context) } {
            break;
        }
    }
    OK
}

/// XGameSaveGetContainerInfo(provider, name, context, callback).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn container_info(
    _: &Object,
    _p: *const u8,
    name: *const c_char,
    context: *mut c_void,
    callback: *mut c_void,
) -> i32 {
    // SAFETY: `name` is null or a NUL-terminated string (the slot contract).
    let name = unsafe { text(name) };
    let found = store::container(&root(), &name);
    report(format_args!(
        "save: container info {name:?}: {}",
        found.as_ref().map_or("none saved".into(), |c| format!("{} blobs", c.blobs.len()))
    ));
    // SAFETY: `callback` is null or the title's container callback (the slot contract), as `each_container`
    // requires.
    unsafe { each_container(found.into_iter().collect(), context, callback) }
}
/// XGameSaveEnumerateContainerInfo(provider, context, callback).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn enumerate(
    _: &Object,
    _p: *const u8,
    context: *mut c_void,
    callback: *mut c_void,
) -> i32 {
    let found = store::containers(&root());
    report(format_args!("save: enumerate containers: {}", found.len()));
    // SAFETY: `callback` is null or the title's container callback (the slot contract), as `each_container`
    // requires.
    unsafe { each_container(found, context, callback) }
}
/// XGameSaveEnumerateContainerInfoByName(provider, prefix, context, callback).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn enumerate_by_name(
    _: &Object,
    _p: *const u8,
    prefix: *const c_char,
    context: *mut c_void,
    callback: *mut c_void,
) -> i32 {
    // SAFETY: `prefix` is null or a NUL-terminated string (the slot contract).
    let prefix = unsafe { text(prefix) };
    let found: Vec<_> = store::containers(&root()).into_iter().filter(|c| c.name.starts_with(&prefix)).collect();
    report(format_args!("save: enumerate containers {prefix:?}: {}", found.len()));
    // SAFETY: `callback` is null or the title's container callback (the slot contract), as `each_container`
    // requires.
    unsafe { each_container(found, context, callback) }
}
/// XGameSaveGetRemainingQuota(provider, bytes*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn quota(_: &Object, _p: *const u8, out: *mut i64) -> i32 {
    report(format_args!("save: remaining quota"));
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(QUOTA.cast_signed()) };
    OK
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn quota_async(_: &Object, _p: *const u8, block: *mut c_void) -> i32 {
    report(format_args!("save: remaining quota (async)"));
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, OK, 8, Payload::Empty) }
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn quota_result(_: &Object, block: *mut c_void, out: *mut i64) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    match take(block) {
        Ok(_) => {
            // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
            unsafe { out.write(QUOTA.cast_signed()) };
            OK
        }
        Err(e) => e,
    }
}

fn status(result: std::io::Result<()>, what: std::fmt::Arguments<'_>) -> i32 {
    match result {
        Ok(()) => {
            report(format_args!("save: {what}: ok"));
            OK
        }
        Err(e) => {
            report(format_args!("save: {what}: failed: {e}"));
            WRITE_FAULT
        }
    }
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn delete(_: &Object, _p: *const u8, name: *const c_char) -> i32 {
    // SAFETY: `name` is null or a NUL-terminated string (the slot contract).
    let name = unsafe { text(name) };
    status(store::delete(&root(), &name), format_args!("delete container {name:?}"))
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn delete_async(
    o: &Object,
    p: *const u8,
    name: *const c_char,
    block: *mut c_void,
) -> i32 {
    // SAFETY: the arguments are this slot's own, so `delete`'s slot contract holds.
    let result = unsafe { delete(o, p, name) };
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, result, 0, Payload::Empty) }
}
/// Results of async operations that return only a status.
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn status_result(_: &Object, block: *mut c_void) -> i32 {
    take(block).map_or_else(|e| e, |_| OK)
}

/// XGameSaveCreateContainer(provider, name, container*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn create_container(
    _: &Object,
    _p: *const u8,
    name: *const c_char,
    out: *mut usize,
) -> i32 {
    // SAFETY: `name` is null or a NUL-terminated string (the slot contract).
    let name = unsafe { text(name) };
    if out.is_null() {
        return POINTER;
    }
    if name.is_empty() || name.len() > 256 {
        return INVALID_CONTAINER_NAME;
    }
    report(format_args!("save: create container {name:?}"));
    let h = handle();
    lock(&CONTAINERS).insert(h, Container { name });
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(h) };
    OK
}
pub(super) extern "system" fn close_container(_: &Object, container: usize) {
    lock(&CONTAINERS).remove(&container);
}
fn container_name(container: usize) -> Option<String> {
    lock(&CONTAINERS).get(&container).map(|c| c.name.clone())
}

/// # Safety
///
/// `callback` must be null or a function of the `BlobCallback` signature that accepts `context`.
unsafe fn each_blob(container: usize, prefix: &str, context: *mut c_void, callback: *mut c_void) -> i32 {
    if callback.is_null() {
        return POINTER;
    }
    let Some(name) = container_name(container) else { return INVALID };
    let blobs = store::container(&root(), &name).map_or(Vec::new(), |c| c.blobs);
    report(format_args!("save: enumerate blobs of {name:?} {prefix:?}: {blobs:?}"));
    // SAFETY: `callback` is non-null (checked above) and, per `# Safety`, a function of this signature.
    let callback: BlobCallback = unsafe { core::mem::transmute(callback) };
    for (blob, size) in blobs.iter().filter(|b| b.0.starts_with(prefix)) {
        let blob = cstring(blob);
        // SAFETY: the title's callback (above), given a record whose name outlives the call and the context
        // it passed.
        if !unsafe { callback(&BlobInfo { name: blob.as_ptr(), size: *size }, context) } {
            break;
        }
    }
    OK
}
/// XGameSaveEnumerateBlobInfo(container, context, callback).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn blobs(
    _: &Object,
    container: usize,
    context: *mut c_void,
    callback: *mut c_void,
) -> i32 {
    // SAFETY: `callback` is null or the title's blob callback (the slot contract), as `each_blob` requires.
    unsafe { each_blob(container, "", context, callback) }
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn blobs_by_name(
    _: &Object,
    container: usize,
    prefix: *const c_char,
    context: *mut c_void,
    callback: *mut c_void,
) -> i32 {
    // SAFETY: `prefix` is null or NUL-terminated, and `callback` null or the title's blob callback (the slot
    // contract).
    unsafe { each_blob(container, &text(prefix), context, callback) }
}

/// Null names select every blob in the container.
///
/// # Safety
///
/// `names` must be null or point to `count` readable pointers, each null or a NUL-terminated string.
unsafe fn load(container: usize, names: *const *const c_char, count: u32) -> Result<Blobs, i32> {
    let name = container_name(container).ok_or(INVALID)?;
    let wanted: Vec<String> = if names.is_null() {
        store::container(&root(), &name).map_or(Vec::new(), |c| c.blobs.into_iter().map(|b| b.0).collect())
    } else {
        // SAFETY: `names` is non-null here, so per `# Safety` it holds `count` pointers, each null or NUL-
        // terminated.
        (0..count as usize).map(|i| unsafe { text(*names.add(i)) }).collect()
    };
    let loaded: Result<Blobs, i32> =
        wanted.into_iter().map(|b| store::read(&root(), &name, &b).map(|d| (b, d)).ok_or(BLOB_NOT_FOUND)).collect();
    match &loaded {
        Ok(b) => {
            report(format_args!("save: read {name:?}: {:?}", b.iter().map(|b| (&b.0, b.1.len())).collect::<Vec<_>>()))
        }
        Err(e) => report(format_args!("save: read {name:?}: failed {e:#x}")),
    }
    loaded
}
fn needed(blobs: &Blobs) -> usize {
    blobs.iter().map(|(n, d)| size_of::<Blob>() + n.len() + 1 + d.len()).sum()
}
/// Lay out the records first, then blob data, then the names they point at.
///
/// # Safety
///
/// `out` must be null or aligned for `Blob` and valid for writes of `size` bytes that no other reference
/// uses.
unsafe fn place(blobs: &Blobs, size: usize, out: *mut Blob) -> i32 {
    if size < needed(blobs) {
        return PROVIDED_BUFFER_TOO_SMALL;
    }
    if blobs.is_empty() {
        return OK;
    }
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` is non-null, aligned and writable for `size` bytes (`# Safety`), and `size >=
    // needed(blobs)`: the `blobs.len()` records come first, then every blob's data, then every name with its
    // NUL, so each write stays inside. The sources are owned vectors, not the caller's buffer.
    unsafe {
        let mut at = out.add(blobs.len()).cast::<u8>();
        for (i, (_, data)) in blobs.iter().enumerate() {
            core::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len());
            (&raw mut (*out.add(i)).data).write(at);
            at = at.add(data.len());
        }
        for (i, (name, data)) in blobs.iter().enumerate() {
            core::ptr::copy_nonoverlapping(name.as_ptr(), at, name.len());
            at.add(name.len()).write(0);
            (&raw mut (*out.add(i)).info)
                .write(BlobInfo { name: at.cast(), size: u32::try_from(data.len()).expect("a short list") });
            at = at.add(name.len() + 1);
        }
    }
    OK
}
/// XGameSaveReadBlobData(container, names, count*, size, blobs).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn read(
    _: &Object,
    container: usize,
    names: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut Blob,
) -> i32 {
    if count.is_null() {
        return POINTER;
    }
    // SAFETY: `count` was checked non-null; `names` is null or `*count` name pointers (the slot contract).
    match unsafe { load(container, names, *count) } {
        Ok(blobs) => {
            // SAFETY: `out` is null or the caller's `size` writable bytes for the records (the slot
            // contract); `place` checks for null.
            let result = unsafe { place(&blobs, size, out) };
            if result == OK {
                // SAFETY: `count` was checked non-null and is the caller's writable output (the slot contract).
                unsafe { count.write(u32::try_from(blobs.len()).expect("a short list")) }
            }
            result
        }
        Err(e) => e,
    }
}
pub(super) fn cancel(block: *mut c_void) {
    lock(&READS).remove(&(block as usize));
    lock(&FOLDERS).remove(&(block as usize));
}

/// XGameSaveReadBlobDataAsync(container, names, count, async).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn read_async(
    _: &Object,
    container: usize,
    names: *const *const c_char,
    count: u32,
    block: *mut c_void,
) -> i32 {
    if block.is_null() {
        return INVALID;
    }
    // SAFETY: `names` is null or `count` name pointers (the slot contract).
    match unsafe { load(container, names, count) } {
        Ok(blobs) => {
            let size = needed(&blobs);
            {
                let mut reads = lock(&READS);
                if reads.len() >= 64
                    && !reads.contains_key(&(block as usize))
                    && let Some(&victim) = reads.keys().next()
                {
                    reads.remove(&victim);
                }
                reads.insert(block as usize, blobs);
            }
            // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as
            // `complete` requires.
            let hr = unsafe { complete(block, OK, size, Payload::Empty) };
            if hr != OK {
                lock(&READS).remove(&(block as usize));
            }
            hr
        }
        // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as
        // `complete` requires.
        Err(e) => unsafe { complete(block, e, 0, Payload::Empty) },
    }
}
/// XGameSaveReadBlobDataResult(async, size, blobs, count*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn read_result(
    _: &Object,
    block: *mut c_void,
    size: usize,
    out: *mut Blob,
    count: *mut u32,
) -> i32 {
    let mut reads = lock(&READS);
    let Some(blobs) = reads.get(&(block as usize)) else { return take(block).map_or_else(|e| e, |_| INVALID) };
    // SAFETY: `out` is null or the caller's `size` writable bytes for the records (the slot contract);
    // `place` checks for null.
    let result = unsafe { place(blobs, size, out) };
    if result == OK {
        if !count.is_null() {
            // SAFETY: `count` is non-null here and writable (the slot contract).
            unsafe { count.write(u32::try_from(blobs.len()).expect("a short list")) }
        }
        reads.remove(&(block as usize));
        let _ = take(block);
    }
    result
}

/// XGameSaveCreateUpdate(container, displayName, update*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn create_update(
    _: &Object,
    container: usize,
    display: *const c_char,
    out: *mut usize,
) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    let Some(container) = container_name(container) else { return INVALID };
    // SAFETY: `display` is null or a NUL-terminated string (the slot contract).
    let display = unsafe { text(display) };
    report(format_args!("save: create update for {container:?} display {display:?}"));
    let h = handle();
    lock(&UPDATES).insert(h, Update { container, display, changes: Vec::new() });
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(h) };
    OK
}
pub(super) extern "system" fn close_update(_: &Object, update: usize) {
    lock(&UPDATES).remove(&update);
}
/// XGameSaveSubmitBlobWrite(update, name, data, size).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn blob_write(
    _: &Object,
    update: usize,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> i32 {
    // SAFETY: `name` is null or a NUL-terminated string (the slot contract).
    let name = unsafe { text(name) };
    report(format_args!("save: stage write {name:?} {size} bytes"));
    if name.is_empty() || (data.is_null() && size != 0) {
        return INVALID;
    }
    if u64::try_from(size).map_or(true, |size| size > QUOTA) {
        return UPDATE_TOO_BIG;
    }
    // SAFETY: `data` is non-null with a non-zero `size` (checked above) and holds `size` readable bytes (the
    // slot contract); `size` is at most the quota.
    let data = if size == 0 { Vec::new() } else { unsafe { core::slice::from_raw_parts(data, size) }.to_vec() };
    match lock(&UPDATES).get_mut(&update) {
        Some(u) => {
            u.changes.push((name, Some(data)));
            OK
        }
        None => INVALID,
    }
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn blob_delete(_: &Object, update: usize, name: *const c_char) -> i32 {
    // SAFETY: `name` is null or a NUL-terminated string (the slot contract).
    let name = unsafe { text(name) };
    report(format_args!("save: stage delete {name:?}"));
    match lock(&UPDATES).get_mut(&update) {
        Some(u) if !name.is_empty() => {
            u.changes.push((name, None));
            OK
        }
        _ => INVALID,
    }
}
fn commit(update: usize) -> i32 {
    let mut updates = lock(&UPDATES);
    let Some(u) = updates.get_mut(&update) else { return INVALID };
    // The last staged change to a blob wins.
    let mut changes: Vec<(String, Option<Vec<u8>>)> = Vec::new();
    for change in std::mem::take(&mut u.changes) {
        changes.retain(|c| c.0 != change.0);
        changes.push(change);
    }
    status(
        store::commit(&root(), &u.container, &u.display, &changes),
        format_args!("commit {} changes to {:?}", changes.len(), u.container),
    )
}
pub(super) extern "system" fn submit(_: &Object, update: usize) -> i32 {
    commit(update)
}
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn submit_async(_: &Object, update: usize, block: *mut c_void) -> i32 {
    let result = commit(update);
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, result, 0, Payload::Empty) }
}

// ---------------------------------------------------------------------------
// XGameSaveFiles: a folder the title owns, beside the container store, with the
// same quota. A process uses one save system or the other, never both.

// The chosen system: 0 none, 1 containers, 2 files.
static SAVE_SYSTEM: AtomicU8 = AtomicU8::new(0);
const SYSTEM_CONTAINERS: u8 = 1;
const SYSTEM_FILES: u8 = 2;

fn use_system(system: u8) -> i32 {
    match SAVE_SYSTEM.compare_exchange(0, system, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => OK,
        Err(current) if current == system => OK,
        Err(_) => {
            report(format_args!("save: refused a second save system in this process"));
            PROVIDER_MISMATCH
        }
    }
}

/// Called by XGameSaveInitializeProvider: the container API is in use.
pub(super) fn use_containers() -> i32 {
    use_system(SYSTEM_CONTAINERS)
}

#[cfg(test)]
pub(super) fn reset_save_system() {
    SAVE_SYSTEM.store(0, Ordering::Release);
}

fn save_files_root() -> String {
    let path = format!("{}GameSaveFiles\\", storage_path());
    let _ = std::fs::create_dir_all(&path);
    path
}

/// The folder for one service configuration. The identifier is escaped, so it
/// cannot name a directory outside the root. An empty one gets a placeholder
/// starting with a character that escape never writes, so no configuration can
/// claim the same folder.
fn files_folder(configuration: &str) -> String {
    let name = if configuration.is_empty() { ".default".to_owned() } else { store::encode(configuration) };
    let path = format!("{}{name}\\", save_files_root());
    let _ = std::fs::create_dir_all(&path);
    path
}

/// Bytes stored under one folder, for the quota. Only regular files count,
/// links are not followed, and the walk stops at a fixed depth.
fn bytes_in(path: &std::path::Path) -> u64 {
    bytes_in_tree(path, 0)
}

const MAX_SAVE_DEPTH: usize = 16;

fn bytes_in_tree(path: &std::path::Path, depth: usize) -> u64 {
    if depth >= MAX_SAVE_DEPTH {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(path) else { return 0 };
    entries
        .flatten()
        .map(|entry| {
            let Ok(meta) = std::fs::symlink_metadata(entry.path()) else { return 0 };
            if meta.is_file() {
                meta.len()
            } else if meta.is_dir() {
                bytes_in_tree(&entry.path(), depth + 1)
            } else {
                0
            }
        })
        .sum()
}

/// XGameSaveFilesGetFolderWithUiAsync(user, configurationId, async).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn files_folder_async(
    _: &Object,
    user: *mut c_void,
    configuration: *const c_char,
    block: *mut c_void,
) -> i32 {
    if block.is_null() || !is_user(user) {
        return INVALID;
    }
    let choice = use_system(SYSTEM_FILES);
    if choice != OK {
        return choice;
    }
    // SAFETY: `configuration` is null or a NUL-terminated string (the slot contract).
    let folder = cstring(&files_folder(&unsafe { text(configuration) }));
    let size = folder.as_bytes_with_nul().len();
    let key = block as usize;
    lock(&FOLDERS).insert(key, folder);
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    let status = unsafe { complete(block, OK, size, Payload::Empty) };
    if status != OK {
        lock(&FOLDERS).remove(&key);
    }
    report(format_args!("save: folder {size} bytes"));
    status
}

/// XGameSaveFilesGetFolderWithUiResult(async, folderSize, folderResult).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn files_folder_result(
    _: &Object,
    block: *mut c_void,
    size: usize,
    out: *mut u8,
) -> i32 {
    let key = block as usize;
    let Some(needed) = lock(&FOLDERS).get(&key).map(|folder| folder.as_bytes_with_nul().len()) else {
        return take(block).map_or_else(|e| e, |_| INVALID);
    };
    if out.is_null() {
        return POINTER;
    }
    // A short buffer leaves the result in place so the title can ask again.
    if size < needed {
        return PROVIDED_BUFFER_TOO_SMALL;
    }
    let Some(folder) = lock(&FOLDERS).remove(&key) else { return INVALID };
    // SAFETY: `out` is non-null and writable for `size` bytes (the slot contract), and `size >= needed`, the
    // length of `folder` with its NUL.
    unsafe { core::ptr::copy_nonoverlapping(folder.as_ptr().cast::<u8>(), out, needed) };
    let _ = take(block);
    OK
}

/// XGameSaveFilesGetRemainingQuota(user, configurationId, remainingQuota*).
///
/// # Safety
///
/// The slot contract (module docs).
pub(super) unsafe extern "system" fn files_quota(
    _: &Object,
    user: *mut c_void,
    configuration: *const c_char,
    out: *mut i64,
) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `configuration` is null or a NUL-terminated string (the slot contract).
    let used = bytes_in(std::path::Path::new(&files_folder(&unsafe { text(configuration) })));
    let remaining = QUOTA.saturating_sub(used);
    report(format_args!("save: folder quota asked"));
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(remaining.cast_signed()) };
    OK
}

#[cfg(test)]
#[path = "tests/save.rs"]
mod tests;
