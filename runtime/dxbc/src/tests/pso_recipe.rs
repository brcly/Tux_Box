use super::{Rebuilt, Recipe, Stage, parse};

#[test]
fn a_graphics_recipe_names_each_stage_and_its_offset() {
    let recipe = parse("size 4096\nstage VS 96 vs.bin 512\nstage PS 240 ps.bin 768\n").unwrap();
    let Recipe::Graphics { size, stages, root, layout, stream_output, replayable, title, rooted } = recipe else {
        panic!("not graphics")
    };
    assert_eq!((root, layout, stream_output), (None, None, None));
    assert!(!replayable, "a record without the line holds another process's addresses");
    assert!(!title, "a record without the line holds a translation");
    assert!(rooted.is_empty());
    assert_eq!(size, 4096);
    assert_eq!(
        stages,
        vec![
            Stage { name: "VS".into(), offset: 96, file: "vs.bin".into(), len: 512 },
            Stage { name: "PS".into(), offset: 240, file: "ps.bin".into(), len: 768 },
        ]
    );
}

#[test]
fn a_compute_recipe_carries_the_shader_and_its_root() {
    let recipe = parse("compute\nnode_mask 1\nflags 0\nshader cs.bin 4096\nroot ../roots/abc.bin\n").unwrap();
    let Recipe::Compute { node_mask, flags, shader, guest, root, key } = recipe else { panic!("not compute") };
    assert_eq!(key, None);
    assert_eq!(node_mask, 1);
    assert_eq!(flags, 0);
    assert_eq!(shader, Stage { name: "CS".into(), offset: 0, file: "cs.bin".into(), len: 4096 });
    assert_eq!(root.as_deref(), Some("../roots/abc.bin"));
    assert_eq!(guest, None);
}

#[test]
fn a_recorded_compute_recipe_keeps_the_titles_own_bytecode() {
    let recipe = parse("compute\nnode_mask 0\nflags 0\nshader cs.bin 64\nguest guest.bin 96\n").unwrap();
    let Recipe::Compute { guest, .. } = recipe else { panic!("not compute") };
    assert_eq!(guest, Some(Stage { name: "CS".into(), offset: 0, file: "guest.bin".into(), len: 96 }));
}

#[test]
fn a_compute_recipe_without_a_root_is_still_replayable() {
    let recipe = parse("compute\nnode_mask 0\nflags 0\nshader cs.bin 64\n").unwrap();
    assert!(matches!(recipe, Recipe::Compute { root: None, .. }));
}

#[test]
fn a_stage_pointer_outside_the_stream_is_refused() {
    let error = parse("size 64\nstage VS 60 vs.bin 8\n").unwrap_err();
    assert!(error.contains("does not fit"), "{error}");
}

#[test]
fn malformed_recipes_are_refused() {
    for text in [
        "",
        "hello",
        "compute\nnode_mask 0\nflags 0\n",
        "size 0\nstage VS 0 vs.bin 1\n",
        "size 64\n",
        "size 64\nstage VS x vs.bin 1\n",
    ] {
        assert!(parse(text).is_err(), "accepted {text:?}");
    }
}

#[test]
fn a_graphics_recipe_says_where_a_replay_writes_the_addresses() {
    let recipe = parse("size 4096\nstage VS 96 vs.bin 512\nroot_at 48 128\nlayout_at 200 32\nso_at 232 48\n").unwrap();
    let Recipe::Graphics { root, layout, stream_output, .. } = recipe else { panic!("not graphics") };
    assert_eq!(root, Some(Rebuilt { offset: 48, len: 128 }));
    assert_eq!(layout, Some(Rebuilt { offset: 200, len: 32 }));
    assert_eq!(stream_output, Some(Rebuilt { offset: 232, len: 48 }));
}

#[test]
fn a_rebuilt_payload_outside_the_stream_is_refused() {
    let error = parse("size 64\nstage VS 0 vs.bin 8\nroot_at 60 128\n").unwrap_err();
    assert!(error.contains("does not fit"), "{error}");
}

#[test]
fn a_compute_recipe_keeps_the_shader_cache_key() {
    let digest = "a".repeat(64);
    let recipe = parse(&format!("compute\nnode_mask 0\nflags 0\nshader cs.bin 64\nkey {digest}\n")).unwrap();
    let Recipe::Compute { key, .. } = recipe else { panic!("not compute") };
    assert_eq!(key.as_deref(), Some(digest.as_str()));
}

#[test]
fn a_key_that_is_not_a_digest_is_refused() {
    let error = parse("compute\nnode_mask 0\nflags 0\nshader cs.bin 64\nkey ../../etc/passwd\n").unwrap_err();
    assert!(error.contains("not a sha256 digest"), "{error}");
}

#[test]
fn a_graphics_recipe_says_whether_it_kept_the_titles_bytecode() {
    let recipe = parse("size 4096\ntitle 1\nstage VS 96 vs.bin 512\nrooted VS PS\n").unwrap();
    let Recipe::Graphics { title, rooted, .. } = recipe else { panic!("not graphics") };
    assert!(title);
    assert_eq!(rooted, vec!["VS".to_string(), "PS".to_string()]);
}
