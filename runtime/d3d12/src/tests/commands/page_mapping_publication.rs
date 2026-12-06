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
    state.pending.insert((4, PAGE), (1, 1));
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
    state.pending.insert((4, 3 * PAGE), (1, 1));
    let pending = PendingBindings(Arc::new(Mutex::new(state)));
    assert!(pending.any());
    // An image elsewhere still holds what its pages held: it may skip its gather.
    assert!(!pending.touches(&(PAGE..2 * PAGE)));
    assert!(!pending.touches(&(4 * PAGE..5 * PAGE)));
    // Inside the page, from an unaligned start, or across it.
    assert!(pending.touches(&(3 * PAGE + 64..3 * PAGE + 128)));
    assert!(pending.touches(&(2 * PAGE + 64..4 * PAGE)));
}
