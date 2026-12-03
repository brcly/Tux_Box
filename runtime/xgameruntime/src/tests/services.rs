use super::*;
use core::ffi::c_void;

#[test]
#[cfg_attr(miri, ignore = "calls OutputDebugStringA, which Miri cannot emulate")]
fn package_progress_writes_the_full_32_byte_layout() {
    let mut buf = [0xAAu8; 32];
    unsafe { package_progress(&super::super::SYSTEM_OBJECT, core::ptr::null(), buf.as_mut_ptr()) };
    let parsed = unsafe { buf.as_ptr().cast::<PackageInstallationProgress>().read_unaligned() };
    assert_eq!(parsed.total_bytes, 1);
    assert_eq!(parsed.installed_bytes, 1);
    assert_eq!(parsed.launch_bytes, 1);
    assert!(parsed.launchable);
    assert!(parsed.completed);
    assert_eq!(&buf[26..], &[0u8; 6]);
}

#[test]
fn store_context_and_game_license_are_local_and_honest() {
    // XStoreCreateContext accepts the local user or no user, and nothing else.
    let mut context = core::ptr::null_mut();
    assert_eq!(unsafe { store_create_context(&super::super::SYSTEM_OBJECT, user_handle(), &mut context) }, OK);
    assert!(!context.is_null());
    assert_eq!(unsafe { store_create_context(&super::super::SYSTEM_OBJECT, core::ptr::null_mut(), &mut context) }, OK);
    assert_eq!(
        unsafe { store_create_context(&super::super::SYSTEM_OBJECT, 0x1234 as *mut c_void, &mut context) },
        INVALID
    );

    // XStoreQueryGameLicenseAsync then XStoreQueryGameLicenseResult. An
    // XAsyncBlock with no queue and no callback completes in place.
    let mut block = [0usize; 8];
    let block = block.as_mut_ptr().cast::<c_void>();
    // A context this runtime did not create is refused.
    assert_eq!(
        unsafe { store_game_license_async(&super::super::SYSTEM_OBJECT, 0x1234 as *mut c_void, block) },
        INVALID
    );
    assert_eq!(unsafe { store_game_license_async(&super::super::SYSTEM_OBJECT, context, block) }, OK);
    let mut buf = [0xAAu8; size_of::<StoreGameLicense>()];
    assert_eq!(unsafe { store_game_license_result(&super::super::SYSTEM_OBJECT, block, buf.as_mut_ptr()) }, OK);
    let license = unsafe { buf.as_ptr().cast::<StoreGameLicense>().read_unaligned() };
    // The running package is active and never a trial; no SKU, disc licence,
    // purchase or expiry is claimed because none of those is known offline.
    assert!(license.is_active);
    assert!(!license.is_disc_license);
    assert!(!license.is_trial_owned_by_this_user);
    assert!(!license.is_trial);
    assert_eq!(license.trial_time_remaining_in_seconds, 0);
    assert_eq!(license.expiration_date, 0);
    assert_eq!(license.sku_store_id, [0; 18]);
    assert_eq!(license.trial_unique_id, [0; 64]);
}

#[test]
fn store_package_identifier_names_only_the_installed_package() {
    let config = r#"<Identity Name="TuxBox.Test"/>
        <StoreId>9NL3WWNZLZZN</StoreId>"#;
    assert_eq!(package_identifier_for("9NL3WWNZLZZN", config).as_deref(), Some("TuxBox.Test"));
    // TuxBox matches Store IDs without case; the platform contract does not say
    // whether the comparison is case-sensitive.
    assert_eq!(package_identifier_for("9nl3wwnzlzzn", config).as_deref(), Some("TuxBox.Test"));
    // A DLC or another title's Store ID has no installed package.
    assert_eq!(package_identifier_for("9NG8RK1F3HCC", config), None);
    // No configured Store ID: nothing to match.
    assert_eq!(package_identifier_for("9NL3WWNZLZZN", "<Identity Name=\"TuxBox.Test\"/>"), None);
}

#[test]
fn package_identifier_holds_33_characters_including_nul() {
    let long = "A".repeat(40);
    assert_eq!(package_identifier_bytes(&long).len(), 32);
    assert_eq!(package_identifier_bytes("TuxBox.Test"), b"TuxBox.Test");
}

#[test]
fn closed_captions_are_28_bytes_and_follow_set_enabled() {
    let mut buf = [0xAAu8; size_of::<ClosedCaptionProperties>() + 4];
    assert_eq!(unsafe { captions_get_properties(&super::super::SYSTEM_OBJECT, buf.as_mut_ptr()) }, OK);
    let properties = unsafe { buf.as_ptr().cast::<ClosedCaptionProperties>().read_unaligned() };
    assert!(!properties.enabled);
    assert_eq!(properties.font_scale, 1.0);
    assert_eq!(properties.font_edge_attribute, 0);
    assert_eq!(properties.font_style, 0);
    // {A,R,G,B} at 0, 4 and 8 bytes: opaque black, opaque white, opaque black.
    assert_eq!(properties.background_color, 0x0000_00FF);
    assert_eq!(properties.font_color, 0xFFFF_FFFF);
    assert_eq!(properties.window_color, 0x0000_00FF);
    // Only the 28-byte struct is written, and the 3 bytes after Enabled are zero.
    assert_eq!(&buf[25..size_of::<ClosedCaptionProperties>()], &[0u8; 3]);
    assert_eq!(&buf[size_of::<ClosedCaptionProperties>()..], &[0xAAu8; 4]);

    assert_eq!(captions_set_enabled(&super::super::SYSTEM_OBJECT, true), OK);
    assert_eq!(unsafe { captions_get_properties(&super::super::SYSTEM_OBJECT, buf.as_mut_ptr()) }, OK);
    let properties = unsafe { buf.as_ptr().cast::<ClosedCaptionProperties>().read_unaligned() };
    assert!(properties.enabled);
    // Leave the process-wide flag as the default for the other tests.
    assert_eq!(captions_set_enabled(&super::super::SYSTEM_OBJECT, false), OK);

    // The title's XHighContrastMode is an aligned 4-byte value; the second word catches an overrun.
    let mut mode = [0xAAAA_AAAAu32; 2];
    assert_eq!(unsafe { high_contrast_mode(&super::super::SYSTEM_OBJECT, mode.as_mut_ptr()) }, OK);
    assert_eq!(mode, [0, 0xAAAA_AAAA]);
}

#[test]
fn feature_availability_matches_the_served_classes() {
    let object = &super::super::SYSTEM_OBJECT;
    // Accessibility captions/high contrast, XAsync, XDisplay, XGame,
    // XGameSave, XNetworking, XPackage, XPersistentLocalStorage, XSystem,
    // XTaskQueue, XThread and XUser are served.
    for feature in [0, 2, 4, 5, 7, 10, 11, 12, 15, 16, 17, 18] {
        assert!(game_runtime_feature_available(object, feature), "feature {feature}");
    }
    // XAppCapture, XAsyncProvider, XGameInvite, XGameUI, XLauncher,
    // XSpeechSynthesizer, XStore (no products, purchases or entitlements),
    // XError (no callback configuration), XGameEvent and XGameStreaming are not.
    for feature in [1, 3, 6, 8, 9, 13, 14, 19, 20, 21] {
        assert!(!game_runtime_feature_available(object, feature), "feature {feature}");
    }
    // An unknown value is not a feature this runtime has.
    assert!(!game_runtime_feature_available(object, 22));
}

#[test]
fn gamertag_components_and_hdr_and_storage_info_match_the_declared_layout() {
    assert_eq!(gamertag_bytes(0), Some(&b"TuxBox\0"[..]));
    assert_eq!(gamertag_bytes(1), Some(&b"TuxBox\0"[..]));
    assert_eq!(gamertag_bytes(2), Some(&b"\0"[..]));
    assert_eq!(gamertag_bytes(3), Some(&b"TuxBox\0"[..]));
    assert_eq!(gamertag_bytes(4), None);

    let mut hdr = [0xFFu8; 12];
    assert_eq!(unsafe { display_try_hdr(&super::super::SYSTEM_OBJECT, 0, hdr.as_mut_ptr().cast::<c_void>()) }, 2);
    assert_eq!(hdr, [0u8; 12]);

    let mut space = [0u8; 32];
    assert_eq!(unsafe { storage_get_space_info(&super::super::SYSTEM_OBJECT, space.as_mut_ptr()) }, OK);
    let info = unsafe { space.as_ptr().cast::<PersistentLocalStorageSpaceInfo>().read_unaligned() };
    assert_eq!(info.total_bytes, 1 << 30);
    assert_eq!(info.available_free_bytes, 1 << 30);
    assert_eq!(info.total_free_bytes, 1 << 30);
    assert_eq!(info.used_bytes, 0);
}

/// A packaged launch reports the identifier it also hands out, but content can
/// only be mounted at the drive root once the launcher has claimed it there.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDirectoryW, which Miri cannot emulate")]
fn packaged_process_mounts_its_own_identifier_at_the_drive_root() {
    let _environment = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = std::env::temp_dir().join(format!("tuxbox-mount-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&base);
    unsafe { std::env::set_var("LOCALAPPDATA", &base) };
    unsafe { std::env::set_var("TUXBOX_PACKAGED", "1") };
    unsafe { std::env::remove_var("TUXBOX_WINE_PACKAGE_DRIVE") };
    let system = &super::super::SYSTEM_OBJECT;

    assert!(packaged_process());
    assert!(package_is_packaged(system));

    let mut name = [0u8; 33];
    assert_eq!(unsafe { package_identifier(system, name.len(), name.as_mut_ptr()) }, OK);
    let name = unsafe { core::ffi::CStr::from_ptr(name.as_ptr().cast()) }.to_owned();
    assert!(!name.to_bytes().is_empty());

    // A queue handle the runtime does not know completes at once, on this
    // thread, so the test needs no queue of its own.
    let mut block = [1usize, 0, 0, 0];
    let mut handle: *mut c_void = core::ptr::null_mut();

    // A packaged process whose drive the launcher did not take has nothing to
    // mount: the drive belongs to the prefix, not to the package.
    assert_eq!(unsafe { package_mount(system, name.as_ptr().cast(), block.as_mut_ptr().cast()) }, OK);
    assert_eq!(unsafe { package_mount_result(system, block.as_mut_ptr().cast(), &mut handle) }, NOT_FOUND);
    assert!(handle.is_null());

    // With the drive claimed, the running package mounts there and nothing else does.
    unsafe { std::env::set_var("TUXBOX_WINE_PACKAGE_DRIVE", &base) };
    assert_eq!(unsafe { package_mount(system, c"not.installed".as_ptr().cast(), block.as_mut_ptr().cast()) }, OK);
    assert_eq!(unsafe { package_mount_result(system, block.as_mut_ptr().cast(), &mut handle) }, NOT_FOUND);
    assert!(handle.is_null());

    assert_eq!(unsafe { package_mount(system, name.as_ptr().cast(), block.as_mut_ptr().cast()) }, OK);
    assert_eq!(unsafe { package_mount_result(system, block.as_mut_ptr().cast(), &mut handle) }, OK);
    assert!(!handle.is_null());
    let mut size = 0usize;
    assert_eq!(unsafe { mount_path_size(system, handle, &mut size) }, OK);
    assert_eq!(size, 4);
    let mut path = [0xAAu8; 8];
    assert_eq!(unsafe { mount_path(system, handle, size - 1, path.as_mut_ptr()) }, INSUFFICIENT_BUFFER);
    assert_eq!(unsafe { mount_path(system, handle, size, path.as_mut_ptr()) }, OK);
    assert_eq!(unsafe { core::ffi::CStr::from_ptr(path.as_ptr().cast()) }.to_bytes(), b"G:\\");
    // Closing is idempotent, and a stale handle is refused rather than read.
    close_mount(system, handle);
    assert_eq!(unsafe { mount_path_size(system, handle, &mut size) }, INVALID);
    assert_eq!(unsafe { mount_path(system, handle, size, path.as_mut_ptr()) }, INVALID);
    close_mount(system, handle);

    // Without the marker the mount is gone again, whatever the identity says.
    unsafe { std::env::remove_var("TUXBOX_WINE_PACKAGE_DRIVE") };
    assert!(packaged_process());
    assert_eq!(unsafe { package_mount(system, name.as_ptr().cast(), block.as_mut_ptr().cast()) }, OK);
    let mut missing: *mut c_void = core::ptr::null_mut();
    assert_eq!(unsafe { package_mount_result(system, block.as_mut_ptr().cast(), &mut missing) }, NOT_FOUND);
    assert!(missing.is_null());

    unsafe { std::env::remove_var("TUXBOX_PACKAGED") };
    assert!(!packaged_process());
    assert!(!package_is_packaged(system));
    assert_eq!(unsafe { package_mount(system, name.as_ptr().cast(), block.as_mut_ptr().cast()) }, OK);
    assert_eq!(unsafe { package_mount_result(system, block.as_mut_ptr().cast(), &mut missing) }, NOT_FOUND);
    assert!(missing.is_null());
}

/// Persistent local storage mounts its folder through the same handle table, so
/// XPackageGetMountPath* reads a path for a handle another class produced.
#[test]
#[cfg_attr(miri, ignore = "calls CreateDirectoryW, which Miri cannot emulate")]
fn storage_mount_shares_the_handle_table_with_the_package_mount() {
    let _environment = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = std::env::temp_dir().join(format!("tuxbox-storage-mount-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&base);
    unsafe { std::env::set_var("LOCALAPPDATA", &base) };
    let system = &super::super::SYSTEM_OBJECT;

    let mut name = [0u8; 33];
    assert_eq!(unsafe { package_identifier(system, name.len(), name.as_mut_ptr()) }, OK);

    let mut handle: *mut c_void = core::ptr::null_mut();
    assert_eq!(unsafe { storage_mount(system, c"not.installed".as_ptr().cast(), &mut handle) }, NOT_FOUND);
    assert!(handle.is_null());
    assert_eq!(unsafe { storage_mount(system, name.as_ptr().cast(), &mut handle) }, OK);
    assert!(!handle.is_null());

    let expected = storage_path();
    let mut size = 0usize;
    assert_eq!(unsafe { mount_path_size(system, handle, &mut size) }, OK);
    assert_eq!(size, expected.len() + 1);
    let mut path = vec![0u8; size];
    assert_eq!(unsafe { mount_path(system, handle, size, path.as_mut_ptr()) }, OK);
    assert_eq!(unsafe { core::ffi::CStr::from_ptr(path.as_ptr().cast()) }.to_bytes(), expected.as_bytes());
    assert!(std::path::Path::new(&expected).is_dir());
    close_mount(system, handle);
}
