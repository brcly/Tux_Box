use super::*;

fn clear(reservation: u64) -> Update {
    Update { reservation, tile: None, source: None }
}

fn placement(reservation: u64, range: Range<u64>) -> TextureMapping {
    TextureMapping { texture: Weak::new(), reservation, range, reset: false }
}

#[test]
fn unaligned_texture_overlaps_the_first_page_only_in_its_own_reservation() {
    let mapping = placement(4, PAGE + 64..2 * PAGE);
    let mut changes = BTreeMap::from([(PAGE, clear(4))]);
    assert_eq!(mapping.overlap(&changes), Some(PAGE + 64..2 * PAGE));
    changes.insert(PAGE, clear(5));
    assert_eq!(mapping.overlap(&changes), None);
    // A texture spanning reservations can be affected by either one.
    assert_eq!(placement(0, PAGE + 64..2 * PAGE).overlap(&changes), Some(PAGE + 64..2 * PAGE));
    changes.clear();
    changes.insert(2 * PAGE, clear(4));
    assert_eq!(mapping.overlap(&changes), None);
}

#[test]
fn only_cpu_resets_of_explicit_gpu_pages_invalidate_a_texture_snapshot() {
    let mut state = State::default();
    let span = PAGE + 64..3 * PAGE;
    state.textures.insert(1, placement(4, span.clone()));
    state.textures.insert(2, placement(5, span.clone()));
    state.textures.insert(3, placement(0, span));
    let page = BTreeMap::from([(PAGE, clear(4))]);
    State::store(&mut state.published, &page);
    State::store(&mut state.reservations, &page);
    state.invalidate(2 * PAGE..3 * PAGE);
    assert!(!state.textures[&1].reset);
    state.invalidate(PAGE..2 * PAGE);
    assert!(state.textures[&1].reset);
    assert!(!state.textures[&2].reset);
    assert!(state.textures[&3].reset);
    assert!(state.published[&4].pages.is_empty());
    assert!(state.reservations[&4].pages.is_empty());
}

#[test]
fn new_sparse_texture_reads_published_pages_while_a_remap_is_queued() {
    let span = PAGE + 64..2 * PAGE;
    let changes = BTreeMap::from([(PAGE, clear(4))]);
    let mut state = State::default();
    state.pending.issue((4, PAGE), 1);
    State::store(&mut state.reservations, &changes);
    assert!(state.check_pending_placement(4, PAGE..span.end, true).is_ok());
    assert!(state.check_pending_placement(4, PAGE..span.end, false).is_err());
    assert!(state.check_pending_placement(0, PAGE..span.end, true).is_err());
    let before = state.snapshot(4, span.clone());
    State::store(&mut state.published, &changes);
    state.finish(1, &changes);
    let after = state.snapshot(4, span.clone());
    let read = |pages: &TexturePages| {
        let mut bytes = [0u8; 4];
        pages
            .read(span.start, &mut bytes, |_, original| {
                original.fill(7);
                Ok(())
            })
            .unwrap();
        bytes
    };
    assert_eq!(read(&before), [7; 4]);
    assert_eq!(read(&after), [0; 4]);
}

#[test]
fn a_pending_remap_touches_only_ranges_over_its_page() {
    let mut state = State::default();
    state.pending.issue((4, 3 * PAGE), 1);
    let pending = PendingBindings(state.pending.pages());
    assert!(pending.any());
    // An image elsewhere still holds what its pages held: it may skip its gather.
    assert!(!pending.touches(&(PAGE..2 * PAGE)));
    assert!(!pending.touches(&(4 * PAGE..5 * PAGE)));
    // Inside the page, from an unaligned start, or across it.
    assert!(pending.touches(&(3 * PAGE + 64..3 * PAGE + 128)));
    assert!(pending.touches(&(2 * PAGE + 64..4 * PAGE)));
}

#[test]
fn a_batch_asks_about_queued_remaps_without_waiting_for_the_mapping_state() {
    // The state stays locked while a new texture's page buffer is made and
    // its tiles are bound. ProjectScarlett's submitting thread spent ~44% of
    // its time waiting there to ask about the pages of each batch's images.
    let buffers = Buffers::default();
    buffers.state.lock().unwrap().pending.issue((4, 3 * PAGE), 1);
    let pending = buffers.pending_bindings();
    let held = buffers.state.lock().unwrap();
    let (sender, answers) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send((pending.any(), pending.touches(&(3 * PAGE..4 * PAGE)), pending.touches(&(0..PAGE))));
    });
    let answer = answers.recv_timeout(std::time::Duration::from_secs(5));
    drop(held);
    assert_eq!(answer.expect("answered while the state was locked"), (true, true, false));
    // A remap that has been published no longer counts.
    let mut state = buffers.state.lock().unwrap();
    state.pending.remove(&(4, 3 * PAGE));
    drop(state);
    assert!(!buffers.bindings_pending());
}

/// Run 392: every placed image the title made walked every texture mapping
/// to drop those whose texture was gone, 11% of the submitting thread's time.
/// Dead entries are dropped once as many were added as the state holds.
#[test]
fn dead_entries_are_dropped_once_as_many_were_added_as_there_are() {
    let mut state = State::default();
    for key in 0..1000 {
        let mapping = TextureMapping { texture: std::sync::Weak::new(), reservation: 0, range: 0..1, reset: false };
        state.textures.insert(key, mapping);
    }
    state.added = 999;
    state.prune_dead();
    assert_eq!(state.textures.len(), 1000, "fewer added than held: nothing is walked");
    state.added += 1;
    state.prune_dead();
    assert!(state.textures.is_empty());
    assert_eq!(state.added, 0);
}
