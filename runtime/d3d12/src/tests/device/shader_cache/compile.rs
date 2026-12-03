use super::*;

#[test]
#[cfg_attr(miri, ignore = "calls CreateDirectoryW, which Miri cannot emulate")]
fn a_directory_is_listed_once_and_extended() {
    let dir = std::env::temp_dir().join(format!("tuxbox-names-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("a.sha256"), b"").unwrap();
    let names = Names::new();
    assert!(names.of(&dir).contains("a.sha256"));
    fs::write(dir.join("b.sha256"), b"").unwrap();
    assert!(!names.of(&dir).contains("b.sha256"));
    names.of(&dir).insert("b.sha256".into());
    assert!(names.of(&dir).contains("b.sha256"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_pause_stays_a_fraction_of_the_time_already_waited() {
    let ms = Duration::from_millis;
    assert_eq!(pause_after(Duration::ZERO), ms(1));
    assert_eq!(pause_after(ms(16)), ms(2));
    assert_eq!(pause_after(ms(40)), ms(5));
    assert_eq!(pause_after(ms(200)), ms(25));
    assert_eq!(pause_after(Duration::from_secs(60)), ms(25));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDirectoryW, which Miri cannot emulate")]
fn a_reply_is_looked_for_once_the_host_removes_the_request() {
    let dir = std::env::temp_dir().join(format!("tuxbox-reply-due-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let request = dir.join("request.dxbc");
    fs::write(&request, b"x").unwrap();
    assert!(!reply_is_due(&request, Duration::ZERO));
    assert!(reply_is_due(&request, UNPROMPTED_LOOK));
    fs::remove_file(&request).unwrap();
    assert!(reply_is_due(&request, Duration::ZERO));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_reply_ends_the_wait() {
    let mut pauses = 0;
    let mut looks = 0;
    let reply = await_reply(
        Duration::from_secs(90),
        |_| pauses += 1,
        || {
            looks += 1;
            (looks == 3).then_some("reply")
        },
    );
    assert_eq!((reply, looks, pauses), (Some("reply"), 3, 2));
}

#[test]
fn waiting_ends_when_the_limit_passes() {
    let mut looks = 0;
    let reply = await_reply(
        Duration::ZERO,
        |_| panic!("paused past the limit"),
        || {
            looks += 1;
            None::<()>
        },
    );
    assert_eq!((reply, looks), (None, 1));
}

#[test]
fn runtime_cache_evicts_fifo_and_isolates_stages() {
    let mut cache = RuntimeCache::with_limits(2, 64, 32, 2);

    let mut b1 = Vec::with_capacity(16);
    b1.extend_from_slice(b"ps-one");
    cache.remember_translation(Stage::Pixel, "k1", b1);
    assert!(matches!(cache.lookup(Stage::Pixel, "k1"), Some(RuntimeHit::Translation(_))));
    assert!(cache.lookup(Stage::Compute, "k1").is_none());

    let mut b2 = Vec::with_capacity(24);
    b2.extend_from_slice(b"cs-two");
    cache.remember_translation(Stage::Compute, "k2", b2);
    assert_eq!(cache.total_bytes, 40);

    // Evicts oldest (k1) when inserting k3 past the entry/byte budget.
    let mut b3 = Vec::with_capacity(32);
    b3.extend_from_slice(b"cs-three");
    cache.remember_translation(Stage::Compute, "k3", b3);
    assert!(cache.lookup(Stage::Pixel, "k1").is_none());
    assert!(matches!(cache.lookup(Stage::Compute, "k2"), Some(RuntimeHit::Translation(_))));
    assert!(matches!(cache.lookup(Stage::Compute, "k3"), Some(RuntimeHit::Translation(_))));
    assert_eq!(cache.total_bytes, 56);

    // Oversized entry is skipped without clearing cached translations.
    let huge = Vec::with_capacity(48);
    cache.remember_translation(Stage::Pixel, "huge", huge);
    assert!(cache.lookup(Stage::Pixel, "huge").is_none());
    assert!(matches!(cache.lookup(Stage::Compute, "k2"), Some(RuntimeHit::Translation(_))));

    // Refusal ring evicts oldest entries one at a time while preserving recent ones.
    cache.remember_refusal("r1");
    cache.remember_refusal("r2");
    cache.remember_refusal("r3");
    assert!(cache.lookup(Stage::Vertex, "r1").is_none());
    assert!(matches!(cache.lookup(Stage::Vertex, "r2"), Some(RuntimeHit::Refused)));
    assert!(matches!(cache.lookup(Stage::Vertex, "r3"), Some(RuntimeHit::Refused)));
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDirectoryW, which Miri cannot emulate")]
fn publish_translation_writes_atomically_and_cleans_pending_on_error() {
    let dir = std::env::temp_dir().join(format!("tuxbox-publish-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let pending = dir.join("entry.tmp");
    let result = dir.join("entry.cso");
    assert!(publish_translation(&pending, &result, b"compiled"));
    assert_eq!(fs::read(&result).unwrap(), b"compiled");
    assert!(!pending.exists());

    // Renaming over an existing directory fails and removes the pending temp file.
    let dir_target = dir.join("blocked");
    fs::create_dir_all(&dir_target).unwrap();
    assert!(!publish_translation(&pending, &dir_target, b"ignored"));
    assert!(!pending.exists());

    fs::remove_dir_all(&dir).unwrap();
}
