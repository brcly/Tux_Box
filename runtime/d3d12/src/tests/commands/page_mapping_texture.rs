use super::*;
use crate::commands::page_mapping::PAGE;
use std::cell::RefCell;
use std::rc::Rc;
use windows::Win32::Foundation::E_INVALIDARG;

#[derive(Clone)]
struct Tile(Rc<RefCell<Vec<u8>>>);

impl TileBytes for Tile {
    fn read(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset).unwrap();
        bytes.copy_from_slice(&self.0.borrow()[start..start + bytes.len()]);
        Ok(())
    }

    fn write(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        let start = usize::try_from(offset).unwrap();
        self.0.borrow_mut()[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}

#[test]
fn gather_and_scatter_across_original_repeated_and_null_pages() {
    let page = usize::try_from(PAGE).unwrap();
    let tile = Tile(Rc::new(RefCell::new(vec![7; page])));
    let span = PAGE - 2..4 * PAGE + 3;
    let snapshot =
        TexturePages::new(span.clone(), [(PAGE, Some(tile.clone())), (2 * PAGE, None), (3 * PAGE, Some(tile.clone()))]);
    let mut bytes = vec![0; usize::try_from(span.end - span.start).unwrap()];
    let mut original_reads = Vec::new();
    snapshot
        .read(span.start, &mut bytes, |address, out| {
            original_reads.push((address, out.len()));
            out.fill(9);
            Ok(())
        })
        .unwrap();
    assert_eq!(original_reads, [(PAGE - 2, 2), (4 * PAGE, 3)]);
    assert_eq!(bytes[..2], [9; 2]);
    assert!(bytes[2..2 + page].iter().all(|&v| v == 7));
    assert!(bytes[2 + page..2 + 2 * page].iter().all(|&v| v == 0));
    assert!(bytes[2 + 2 * page..2 + 3 * page].iter().all(|&v| v == 7));
    assert_eq!(bytes[2 + 3 * page..], [9; 3]);

    let mut original_writes = Vec::new();
    bytes[2..2 + page].fill(11);
    bytes[2 + page..2 + 2 * page].fill(12);
    bytes[2 + 2 * page..2 + 3 * page].fill(13);
    snapshot
        .write(span.start, &bytes, |address, chunk| {
            original_writes.push((address, chunk.to_vec()));
            Ok(())
        })
        .unwrap();
    assert_eq!(original_writes, [(PAGE - 2, vec![9; 2]), (4 * PAGE, vec![9; 3])]);
    assert!(tile.0.borrow().iter().all(|&value| value == 13));
    assert_eq!(tile.0.borrow().len(), page);
}

#[test]
fn partial_first_page_uses_page_offset_and_checks_extent_before_writing() {
    let page = usize::try_from(PAGE).unwrap();
    let tile = Tile(Rc::new(RefCell::new(vec![7; page])));
    let snapshot = TexturePages::new(PAGE + 3..PAGE + 6, [(PAGE, Some(tile.clone()))]);
    snapshot.write(PAGE + 3, &[1, 2], |_, _| panic!("escaped binding")).unwrap();
    assert_eq!(&tile.0.borrow()[2..6], &[7, 1, 2, 7]);
    let untouched = tile.0.borrow().clone();
    for (at, data) in [(PAGE + 2, &[0][..]), (PAGE + 5, &[0, 0]), (u64::MAX, &[0, 0])] {
        assert_eq!(snapshot.write(at, data, |_, _| panic!("unchecked write")).unwrap_err().code(), E_INVALIDARG);
    }
    assert_eq!(*tile.0.borrow(), untouched);
}
