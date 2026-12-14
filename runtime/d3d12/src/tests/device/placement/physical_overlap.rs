use super::{InPage, Overlap, Span, SpanCache, SpanKey, classify, joined, possible_pages};

#[test]
fn only_a_buffer_that_shares_writable_bytes_needs_a_handoff() {
    let image = Span { from: 0x1000, to: 0x1100, mapped: true, write: false };
    let read = Span { from: 0x1080, to: 0x1090, mapped: false, write: false };
    let writer = Span { write: true, ..read };
    let outside = Span { from: image.to, to: 0x1200, ..writer };
    assert_eq!(classify(vec![image, read], 1, vec![read]), Overlap::Independent);
    assert_eq!(classify(vec![image, outside], 1, vec![writer]), Overlap::QueueBacked);
    assert_eq!(classify(vec![image, writer], 1, vec![read]), Overlap::FixedOrMirroredBuffer);
    // A disjoint fixed descriptor in the same heap cannot turn an image/image
    // alias into a CPU-dependent one.
    assert_eq!(classify(vec![image, Span { write: true, ..image }, outside], 2, vec![]), Overlap::QueueBacked);
}

#[test]
fn a_texture_resolves_its_host_ranges_again_only_when_its_key_moves_on() {
    // Every batch asks where each bound texture's pages live, ~1,000 textures
    // and one XMem call per 64 KiB page: ~4.5 ms a batch in ProjectScarlett's
    // world. The answer only changes with XMem's mappings, the page buffers'
    // tiles, the installed overrides or the texture gaining a page buffer.
    let key = |mapping, tiles| Some(SpanKey { mapping, tiles, installs: 0, queue_mapped: false });
    let cache = SpanCache::default();
    let mut resolved = 0;
    let mut ask = |key: Option<SpanKey>, at: u64| {
        let mut seen = Vec::new();
        let has_null = cache
            .spans(
                key,
                |span| {
                    resolved += 1;
                    span(at, at + 0x1000);
                    Ok(true)
                },
                |from, to| seen.push((from, to)),
            )
            .unwrap();
        (seen, has_null)
    };
    assert_eq!(ask(key(1 << 16, 0), 0x10_0000), (vec![(0x10_0000, 0x10_1000)], true));
    assert_eq!(ask(key(1 << 16, 0), 0x20_0000), (vec![(0x10_0000, 0x10_1000)], true), "same key: the cached ranges");
    assert_eq!(ask(key(2 << 16, 0), 0x20_0000).0, [(0x20_0000, 0x20_1000)], "XMem remapped a page");
    assert_eq!(ask(key(2 << 16, 1), 0x30_0000).0, [(0x30_0000, 0x30_1000)], "a tile changed");
    assert_eq!(ask(None, 0x40_0000).0, [(0x40_0000, 0x40_1000)], "no key: always resolved");
    assert_eq!(ask(key(2 << 16, 1), 0x50_0000).0, [(0x30_0000, 0x30_1000)], "no key is not stored");
    assert_eq!(resolved, 4);
}

#[test]
fn buffer_ranges_that_overlap_or_touch_are_resolved_as_one() {
    // Run 362: a batch's buffers reached 70,000-100,000 ranges, each resolved
    // page by page, ~20 ms a check. Buffer spans never conflict with each
    // other, and each page resolves on its own, so their union is enough.
    let ranges = vec![
        (0x5000..0x6000, false),
        (0x1800..0x3000, false),
        (0x1000..0x2000, false),
        (0x3000..0x3100, false),
        (0x1000..0x1100, true),
        (0x1000..0x1100, true),
        (0x4000..0x4000, false),
    ];
    assert_eq!(joined(ranges), [(0x1000..0x3100, false), (0x5000..0x6000, false), (0x1000..0x1100, true)]);
}

/// Run 499: while bindings were pending, every buffer a batch reached pushed
/// its in-page ranges one by one, nearly all of them the whole page, and
/// growing that list was a tenth of placement. They fold into the same union
/// per access, which is all `classify` needs of buffer spans.
#[test]
fn buffer_ranges_while_bindings_move_fold_into_their_union_per_access() {
    const PAGE: u64 = 65536;
    let accesses: Vec<(std::ops::Range<u64>, bool)> = vec![
        (0x1_0100..0x1_0200, false),
        (0x7_0180..0x7_0300, false),
        (0x3_f000..0x4_1000, true),
        (0x9_0000..0x9_0010, true),
    ];
    let mut folded = InPage::default();
    let mut each = Vec::new();
    for (range, write) in &accesses {
        assert!(folded.add(range.clone(), *write).is_continue());
        possible_pages(range.clone(), |r| each.push((r, *write)));
    }
    let mut spans = Vec::new();
    folded.spans(|range, write| spans.push((range, write)));
    assert_eq!(spans, joined(each));
    // A whole page ends the list for its access.
    let mut whole = InPage::default();
    for start in 0..10_000u64 {
        assert!(whole.add(start * PAGE..(start + 2) * PAGE, true).is_break());
    }
    assert!(whole.add(5..9, false).is_continue());
    let mut spans = Vec::new();
    whole.spans(|range, write| spans.push((range, write)));
    assert_eq!(spans, [(5..9, false), (0..PAGE, true)]);
}

#[test]
fn joining_small_buffer_views_can_finish_one_access_kind() {
    let mut folded = InPage::default();
    for start in (0..65536).step_by(256) {
        let done = folded.add(start..start + 256, false);
        assert_eq!(done.is_break(), start + 256 == 65536);
    }
    assert!(folded.add(0..1, true).is_continue());
    let mut spans = Vec::new();
    folded.spans(|range, write| spans.push((range, write)));
    assert_eq!(spans, [(0..65536, false), (0..1, true)]);
}
