use super::*;

#[test]
fn place_uses_gamesave_buffer_too_small_hresult_and_writes_blobs() {
    let blobs = vec![("slot1".to_owned(), vec![1u8, 2, 3, 4])];
    let req = needed(&blobs);
    let mut backing = vec![0u64; req.div_ceil(size_of::<u64>())];
    assert_eq!(unsafe { place(&blobs, req - 1, backing.as_mut_ptr().cast()) }, PROVIDED_BUFFER_TOO_SMALL);
    assert_eq!(unsafe { place(&blobs, req, backing.as_mut_ptr().cast()) }, OK);
    let record = unsafe { &*backing.as_ptr().cast::<Blob>() };
    assert_eq!(record.info.size, 4);
    assert_eq!(unsafe { CStr::from_ptr(record.info.name).to_str().unwrap() }, "slot1");
    assert_eq!(unsafe { core::slice::from_raw_parts(record.data, 4) }, &[1, 2, 3, 4]);
}

/// The folder API hands out a directory under the save root, counts what it holds
/// against the shared quota, and cannot be mixed with the container API.
#[test]
#[cfg_attr(miri, ignore = "calls CreateFileW, which Miri cannot emulate")]
fn files_folder_quota_and_provider_choice() {
    let _environment = super::super::services::TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = std::env::temp_dir().join(format!("tuxbox-files-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    unsafe { std::env::set_var("LOCALAPPDATA", &base) };
    reset_save_system();
    let system = &super::super::SYSTEM_OBJECT;
    let user = super::super::services::user_handle();
    let scid = c"00000000-0000-0000-0000-000000000000";

    let mut block = [1usize, 0, 0, 0];
    assert_eq!(unsafe { files_folder_async(system, user, scid.as_ptr().cast(), block.as_mut_ptr().cast()) }, OK);
    let mut size = 0usize;
    assert_eq!(unsafe { super::super::services::async_result_size(system, block.as_mut_ptr().cast(), &mut size) }, OK);
    assert!(size > 0);
    let mut folder = vec![0u8; size];
    assert_eq!(
        unsafe { files_folder_result(system, block.as_mut_ptr().cast(), size - 1, folder.as_mut_ptr()) },
        PROVIDED_BUFFER_TOO_SMALL
    );
    assert_eq!(unsafe { files_folder_result(system, block.as_mut_ptr().cast(), size, folder.as_mut_ptr()) }, OK);
    let folder = unsafe { CStr::from_ptr(folder.as_ptr().cast()) }.to_str().unwrap().to_owned();
    assert!(folder.trim_end_matches('\\').ends_with(&format!("GameSaveFiles\\{}", scid.to_str().unwrap())), "{folder}");
    assert!(std::path::Path::new(&folder).is_dir());

    let mut quota = 0i64;
    assert_eq!(unsafe { files_quota(system, user, scid.as_ptr().cast(), &mut quota) }, OK);
    assert_eq!(quota, QUOTA as i64);
    std::fs::write(std::path::Path::new(&folder).join("slot1.sav"), vec![7u8; 1000]).unwrap();
    assert_eq!(unsafe { files_quota(system, user, scid.as_ptr().cast(), &mut quota) }, OK);
    assert_eq!(quota, QUOTA as i64 - 1000);

    // A user the runtime does not know gets no folder.
    assert_eq!(
        unsafe { files_folder_async(system, core::ptr::null_mut(), scid.as_ptr().cast(), block.as_mut_ptr().cast()) },
        INVALID
    );
    assert_eq!(unsafe { files_quota(system, core::ptr::null_mut(), scid.as_ptr().cast(), &mut quota) }, INVALID);

    // Choosing the container API after the folder API is the documented mismatch.
    let mut provider: *const u8 = core::ptr::null();
    assert_eq!(
        unsafe { super::super::services::save_initialize(system, user, core::ptr::null(), false, &mut provider) },
        PROVIDER_MISMATCH
    );
    assert!(provider.is_null());
    reset_save_system();
    assert_eq!(
        unsafe { super::super::services::save_initialize(system, user, core::ptr::null(), false, &mut provider) },
        OK
    );
    assert_eq!(
        unsafe { files_folder_async(system, user, scid.as_ptr().cast(), block.as_mut_ptr().cast()) },
        PROVIDER_MISMATCH
    );
    reset_save_system();
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateFileW, which Miri cannot emulate")]
fn files_folder_rejects_a_configuration_id_that_would_leave_the_root() {
    let _environment = super::super::services::TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = std::env::temp_dir().join(format!("tuxbox-files-escape-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    unsafe { std::env::set_var("LOCALAPPDATA", &base) };
    let folder = files_folder(r"../..\escape");
    let root = std::path::Path::new(&save_files_root()).canonicalize().unwrap();
    assert!(std::path::Path::new(&folder).canonicalize().unwrap().starts_with(&root), "{folder}");

    // An empty configuration gets a folder of its own: the placeholder starts
    // with a character the escape never writes, so no identifier can claim it.
    let empty = files_folder("");
    assert_ne!(empty, files_folder("default"));
    assert!(std::path::Path::new(&empty).file_name().unwrap().to_str().unwrap().starts_with('.'));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateFileW, which Miri cannot emulate")]
fn files_quota_walks_regular_files_and_stops_at_a_fixed_depth() {
    let _environment = super::super::services::TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = std::env::temp_dir().join(format!("tuxbox-files-walk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    unsafe { std::env::set_var("LOCALAPPDATA", &base) };
    let folder = files_folder("walk");
    let path = std::path::Path::new(&folder).to_path_buf();
    std::fs::write(path.join("slot.sav"), [0u8; 10]).unwrap();

    // One byte in a folder at every depth, past where the walk stops.
    let mut level = path.clone();
    for depth in 1..=MAX_SAVE_DEPTH + 4 {
        level = level.join(format!("d{depth}"));
        std::fs::create_dir_all(&level).unwrap();
        std::fs::write(level.join("blob"), [0u8]).unwrap();
    }
    // The file at the top, then one for each level the walk reaches.
    assert_eq!(bytes_in(&path), 10 + (MAX_SAVE_DEPTH as u64 - 1));

    // A link back to the folder is not part of what it holds. Creating one needs
    // a privilege, so only what really became a link is checked.
    let link = path.join("loop");
    let _ = std::os::windows::fs::symlink_dir(&path, &link);
    if std::fs::symlink_metadata(&link).is_ok_and(|meta| meta.is_symlink()) {
        assert_eq!(bytes_in(&path), 10 + (MAX_SAVE_DEPTH as u64 - 1));
    }
}
