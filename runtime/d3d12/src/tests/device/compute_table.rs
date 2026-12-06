use super::*;
use tuxbox_dxbc::rootsig::{RootSig, parse_rts0};

const TABLE: u32 = 0;
const CONSTANTS: u32 = 1;
const ROOT_SRV: u32 = 3;

#[test]
fn an_original_root_keeps_sparse_consumer_records_without_declared_holes() {
    let binding = |slot| tuxbox_dxbc::compute_table::Binding { table: 1, kind: 0, register: slot, space: 2, slot };
    let table = OriginalTable::new(vec![0, 9], vec![(1, 2..3), (1, 8..9)], &[binding(2), binding(8)]).unwrap();
    assert_eq!(table.lengths, [0, 9]);
    assert!(table.active[0].is_empty());
    assert_eq!(table.active[1], [2..3, 8..9]);
    assert_eq!(table.views, [(1, 2..3), (1, 8..9)]);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn original_footprints_refuse_overflow_or_inconsistent_parameters_and_lengths() {
    let binding = |table, slot| tuxbox_dxbc::compute_table::Binding { table, kind: 1, register: 3, space: 2, slot };
    for bindings in [[binding(1, u32::MAX)], [binding(2, 0)], [binding(1, 9)]] {
        assert!(OriginalTable::new(vec![0, 9], Vec::new(), &bindings).is_err());
    }
}

/// A version 1.1 RTS0 with the given root flags and parameter types: tables of
/// four SRVs, four root constants at b0, root SRVs at t0.
fn root(flags: u32, kinds: &[u32]) -> RootSig {
    let header = 24 + 12 * kinds.len() as u32;
    let mut words = vec![2, kinds.len() as u32, 24, 0, 0, flags];
    let mut body: Vec<u32> = Vec::new();
    for &kind in kinds {
        let at = header + 4 * body.len() as u32;
        words.extend([kind, 0, at]);
        match kind {
            TABLE => body.extend([1, at + 8, 0, 4, 0, 0, 0, 0]),
            CONSTANTS => body.extend([0, 0, 4]),
            _ => body.extend([0, 0, 0]),
        }
    }
    words.extend(body);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    parse_rts0(&bytes).expect("a valid test root")
}

#[test]
fn ordinary_single_table_raster_constants_take_the_corroborated_path() {
    assert!(corroborated_raster_root(&root(1, &[TABLE, CONSTANTS])));
    assert!(corroborated_raster_root(&root(0, &[TABLE, CONSTANTS, CONSTANTS])));
    // Bare-table roots keep the existing path that can read their reflection
    // without user-data records. Heap-indexed roots keep scalar-index recovery.
    assert!(!corroborated_raster_root(&root(0, &[TABLE])));
    assert!(!corroborated_raster_root(&root(0x400, &[TABLE, CONSTANTS])));
    assert!(!corroborated_raster_root(&root(0x800, &[TABLE, CONSTANTS])));
    assert!(!corroborated_raster_root(&root(0, &[TABLE, ROOT_SRV])));
    assert!(!corroborated_raster_root(&root(0, &[TABLE, CONSTANTS, TABLE])));
    // Existing multi-table roots retain descriptor and constant tails.
    assert!(corroborated_raster_root(&root(0, &[TABLE, TABLE, ROOT_SRV, CONSTANTS])));
}

#[test]
fn bindless_compute_roots_have_no_tables_and_index_the_heap() {
    assert!(bindless_compute_root(&root(0x400, &[CONSTANTS])));
    assert!(bindless_compute_root(&root(0x400, &[CONSTANTS, ROOT_SRV])));
    assert!(bindless_compute_root(&root(0x400, &[])));
    // Without the flag the program cannot reach the heap by index.
    assert!(!bindless_compute_root(&root(0, &[CONSTANTS])));
    // The appended index map needs two of the root's 64 DWORDs: 15 constant
    // parameters of four and a root SRV leave exactly that.
    let full = |extra: &[u32]| root(0x400, &[&[CONSTANTS; 15][..], extra].concat());
    assert!(bindless_compute_root(&full(&[ROOT_SRV])));
    assert!(!bindless_compute_root(&full(&[CONSTANTS])));
    // A table keeps the existing reflected paths.
    assert!(!bindless_compute_root(&root(0x400, &[TABLE, CONSTANTS])));
}

#[test]
fn tabled_compute_roots_that_index_the_heap_take_the_index_map() {
    assert!(heap_indexed_tabled_root(&root(0x400, &[TABLE]), Extras::default()));
    assert!(heap_indexed_tabled_root(&root(0x400, &[TABLE, TABLE, CONSTANTS]), Extras::default()));
    assert!(!heap_indexed_tabled_root(&root(0, &[TABLE]), Extras::default()));
    // 15 constant parameters of four and two tables leave exactly the map's
    // two DWORDs; a third table leaves one.
    let full = |extra: &[u32]| root(0x400, &[&[CONSTANTS; 15][..], extra].concat());
    assert!(heap_indexed_tabled_root(&full(&[TABLE, TABLE]), Extras::default()));
    assert!(!heap_indexed_tabled_root(&full(&[TABLE, TABLE, TABLE]), Extras::default()));
    // Appending both the index map (2 DWORDs) and the stride table (2 DWORDs)
    // requires 4 free DWORDs (budget <= 60).
    let strides = Extras { strides: true, heap_writes: false, reads: false, report: false };
    assert!(heap_indexed_tabled_root(&full(&[]), strides));
    assert!(!heap_indexed_tabled_root(&full(&[TABLE]), strides));
    // The heap write bitmap is appended only where it fits: asking for it
    // never keeps a root from the index map.
    let bitmap = Extras { strides: false, heap_writes: true, reads: false, report: false };
    assert!(heap_indexed_tabled_root(&full(&[TABLE, TABLE]), bitmap));
    assert!(heap_indexed_tabled_root(
        &full(&[]),
        Extras { strides: true, heap_writes: true, reads: false, report: false }
    ));
}

#[test]
fn read_residency_takes_the_bitmap_only_where_the_root_indexes_the_heap() {
    let reads = Extras { strides: false, heap_writes: false, reads: true, report: false };
    // CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED (0x400): the program can read any view.
    assert!(reads.bitmap(0x400) && reads.any(0x400));
    // A root that only binds tables names its views already.
    assert!(!reads.bitmap(0) && !reads.any(0));
    // Stores take it whatever the root.
    assert!(Extras { strides: false, heap_writes: true, reads: false, report: false }.bitmap(0));
    assert!(!Extras::default().bitmap(0x400));
}

/// The root a depth-only cascade pass uses: two tables, a table of one constant
/// buffer, a root SRV the root names t4 space3, and one root constant.
fn tables_srv_constant() -> RootSig {
    let mut root = root(0xc00, &[TABLE, TABLE, TABLE, ROOT_SRV, CONSTANTS]);
    root.params[3].kind = RootParamKind::Descriptor { kind: 3, register: 4, space: 3 };
    root
}

fn binding(table: u32, kind: u32, register: u32, space: u32, slot: u32) -> tuxbox_dxbc::compute_table::Binding {
    tuxbox_dxbc::compute_table::Binding { table, kind, register, space, slot }
}

#[test]
fn a_root_srv_takes_the_register_the_program_names() {
    use tuxbox_dxbc::compute_table::ROOT_SRV as SRV;
    let root = tables_srv_constant();
    // The program reads parameter 3 as t9 space3; the root calls it t4 space3.
    assert_eq!(root_srv_renames(&root, &[binding(3, SRV, 9, 3, 0)]), Some(vec![(3, 9, 3)]));
    // A program that names it as the root does needs no rename.
    assert_eq!(root_srv_renames(&root, &[binding(3, SRV, 4, 3, 0)]), Some(Vec::new()));
    // The same register in another space is another name.
    assert_eq!(root_srv_renames(&root, &[binding(3, SRV, 4, 1, 0)]), Some(vec![(3, 4, 1)]));
    // A binding that names a table, a constant or no parameter at all is refused.
    for parameter in [0, 4, 5] {
        assert_eq!(root_srv_renames(&root, &[binding(parameter, SRV, 9, 3, 0)]), None);
    }
    assert_eq!(root_srv_renames(&root, &[]), Some(Vec::new()));
}

#[test]
fn a_stream_without_a_pixel_stage_carries_the_vertex_bindings_alone() {
    let vertex = vec![binding(1, 0, 20, 1, 2), binding(3, tuxbox_dxbc::compute_table::ROOT_SRV, 9, 3, 0)];
    // No pixel stage: the vertex stage's bindings, as they are.
    assert_eq!(raster_bindings(Some(vertex.clone()), None), Some(vertex.clone()));
    // A vertex stage whose bindings could not be read has no root, with or
    // without a pixel stage.
    assert_eq!(raster_bindings(None, None), None);
    assert_eq!(raster_bindings(None, Some(Some(Vec::new()))), None);
    // A pixel stage is still merged, and one that could not be read, or that
    // disagrees, still refuses the pair.
    let pixel = vec![binding(0, 0, 3, 0, 5)];
    let merged = raster_bindings(Some(vertex.clone()), Some(Some(pixel))).expect("the stages agree");
    assert_eq!(merged.len(), 3);
    assert_eq!(raster_bindings(Some(vertex.clone()), Some(None)), None);
    assert_eq!(raster_bindings(Some(vertex), Some(Some(vec![binding(1, 0, 21, 1, 2)]))), None);
}
