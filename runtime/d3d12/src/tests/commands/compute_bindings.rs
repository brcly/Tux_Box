use super::*;

#[path = "scene_publication.rs"]
mod scene_publication;

/// A version 1.0 RTS0 with one table of four SRVs and the given flags.
fn root(flags: u32) -> RootSource {
    let words: [u32; 16] = [
        1, 1, 24, 0, 0, flags, // version, parameters at 24, no samplers, flags
        0, 0, 36, // parameter 0: a table for every stage, at 36
        1, 44, // one range, at 44
        0, 4, 0, 0, 0, // SRVs t0-t3 in space 0, from the table's first slot
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    RootSource::new(&bytes)
}

#[test]
fn paged_layout_gap_names_why_a_root_is_not_paged() {
    assert_eq!(paged_layout_gap(Some(&root(0))), None);
    assert_eq!(paged_layout_gap(Some(&root(0x400))), Some("its root indexes the resource heap directly"));
    assert_eq!(paged_layout_gap(Some(&RootSource::new(&[1, 2, 3]))), Some("its root signature could not be parsed"));
    assert_eq!(paged_layout_gap(None), Some("no root signature was recorded for the pipeline"));
}

#[test]
fn a_paged_table_keeps_its_logical_base_without_a_selected_pipeline() {
    let mut bindings = Bindings::default();
    let logical = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0060 };
    bindings.table::<true>(0, None, logical);
    let Argument::Table(table) = &bindings.compute_args[&0] else {
        panic!("table");
    };
    assert!(table.native.is_none());
    assert_eq!(table.logical.ptr, logical.ptr);
    assert!(bindings.pipeline.is_none());
}

#[test]
fn rebinding_a_paged_table_discards_its_older_native_materialization() {
    let mut bindings = Bindings::default();
    let native = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x2000_0000 };
    let logical = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0060 };
    bindings.table::<true>(0, Some(native), logical);
    bindings.table::<true>(0, None, logical);
    let Argument::Table(table) = &bindings.compute_args[&0] else {
        panic!("table");
    };
    assert!(table.native.is_none());
    assert_eq!(table.logical.ptr, logical.ptr);
}

#[test]
fn deferred_graphics_and_compute_tables_are_independent_and_clear_on_heap_change() {
    let mut bindings = Bindings::default();
    bindings.table::<true>(0, None, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0060 });
    bindings.table::<false>(0, None, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0040 });
    let Argument::Table(compute) = &bindings.compute_args[&0] else {
        panic!("table");
    };
    assert_eq!(compute.logical.ptr, 0x1000_0060);
    assert_eq!(bindings.graphics_tables[&0].logical.ptr, 0x1000_0040);
    assert!(compute.native.is_none() && bindings.graphics_tables[&0].native.is_none());
    bindings.heaps(&[None]);
    assert!(bindings.compute_args.is_empty() && bindings.graphics_tables.is_empty());
}

/// The sets after a program whose only table spans 40..48 of the heap 0..100:
/// what the batch counts as written where the views allow it, and what it only
/// reads. A bitmap program's read reach is fed (narrowed to the textures it
/// read) under read residency, the default, and plain reads without it: both
/// are only read.
fn view_sets(
    indexed: bool,
    direct: bool,
    bitmap: bool,
    written: Option<Vec<std::ops::Range<usize>>>,
    table: Option<std::ops::Range<usize>>,
) -> Result<(Vec<std::ops::Range<usize>>, Vec<std::ops::Range<usize>>)> {
    let (mut reads, mut heap_reads, mut fed) = (Vec::new(), Vec::new(), Vec::new());
    ViewSets { reads: &mut reads, heap_reads: &mut heap_reads, fed: &mut fed }.include(
        0..100,
        indexed,
        direct,
        bitmap,
        written,
        std::iter::once(table),
    )?;
    for range in fed {
        crate::commands::descriptors::include_range(&mut heap_reads, range);
    }
    Ok((reads, heap_reads))
}

#[test]
fn a_heap_write_bitmap_leaves_the_programs_table_views_written() {
    // The bitmap records stores through heap slots. A store through a table
    // descriptor sets no bit, with the index map or without it.
    let expected = (vec![40..48], vec![0..100]);
    assert_eq!(view_sets(false, true, true, None, Some(40..48)).unwrap(), expected);
    assert_eq!(view_sets(true, true, true, None, Some(40..48)).unwrap(), expected);
}

#[test]
fn known_written_views_are_the_only_ones_written() {
    let written = || Some(vec![42..44]);
    for bitmap in [false, true] {
        assert_eq!(view_sets(true, true, bitmap, written(), Some(40..48)).unwrap(), (vec![42..44], vec![0..100]));
    }
    assert_eq!(view_sets(true, true, false, Some(Vec::new()), Some(40..48)).unwrap(), (Vec::new(), vec![0..100]));
}

#[test]
fn a_bitmap_program_reads_its_table_views_without_noting_them() {
    // The bitmap notes the views a program picks from the heap by index. A
    // texture bound through its own table, such as a pixel shader's colour
    // lookup volume, is read with no note, so narrowing the heap to the noted
    // views must not drop the table's views.
    let (mut reads, mut heap_reads, mut fed) = (Vec::new(), Vec::new(), Vec::new());
    ViewSets { reads: &mut reads, heap_reads: &mut heap_reads, fed: &mut fed }
        .include(0..100, true, true, true, Some(Vec::new()), std::iter::once(Some(40..48)))
        .unwrap();
    assert_eq!((reads, heap_reads), (Vec::new(), vec![40..48]));
}

#[test]
fn an_untraced_program_without_a_bitmap_may_write_the_whole_heap() {
    assert_eq!(view_sets(true, true, false, None, Some(40..48)).unwrap(), (vec![0..100], Vec::new()));
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_table_outside_the_heap_is_refused_without_the_index_map_and_never_missed_with_it() {
    assert!(view_sets(false, true, true, None, None).is_err());
    assert_eq!(view_sets(true, true, true, None, None).unwrap().0, [0..100]);
}

#[test]
fn a_rewritten_heap_descriptor_keeps_its_recorded_scene_and_a_root_view_does_not() {
    let table = SceneLocation::Table(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000 });
    assert!(table.keeps_recorded(Some(&2), &1), "another scene");
    assert!(table.keeps_recorded(None, &1), "no scene");
    assert!(!table.keeps_recorded(Some(&1), &1), "the recorded scene is still checked");
    let root = SceneLocation::Address(0x10_0000);
    assert!(!root.keeps_recorded(Some(&2), &1));
    assert!(!root.keeps_recorded(None, &1));
}
