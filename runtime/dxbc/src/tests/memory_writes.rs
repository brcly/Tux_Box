use super::{isa_writes_no_memory, may_write_memory};
use crate::rdna2;

fn isa(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

const ENDPGM: u32 = 0xbf81_0000;

/// A two-dword memory instruction of `encoding` (bits 31..26) with the opcode
/// at `shift`, and `extra` for other fields such as FLAT's segment.
fn op(encoding: u32, shift: u32, op: u32, extra: u32) -> [u32; 2] {
    [encoding << 26 | op << shift | extra, 0]
}

fn named(words: [u32; 2]) -> String {
    rdna2::instructions(&isa(&words)).next().unwrap().mnemonic
}

#[test]
fn loads_lds_and_image_stores_write_no_memory() {
    let mut words = Vec::new();
    // The decoder names every FLAT segment's instructions `flat_`.
    for (words_of, expected) in [
        (op(0x38, 18, 0x0c, 0), "buffer_load_dword"),
        (op(0x37, 18, 0x0c, 2 << 14), "flat_load_dword"),
        (op(0x36, 18, 0x0d, 0), "ds_write_b32"),
        ([0xf000_0108 | 8 << 18, 0], "image_store"),
    ] {
        assert_eq!(named(words_of), expected);
        words.extend(words_of);
    }
    words.push(ENDPGM);
    assert!(isa_writes_no_memory(&isa(&words)).is_some());
}

#[test]
fn every_memory_store_and_atomic_counts_as_a_write() {
    for (words, family) in [
        (op(0x38, 18, 0x1c, 0), "buffer_store"),
        (op(0x38, 18, 0x32, 0), "buffer_atomic"),
        (op(0x37, 18, 0x1c, 0), "flat_store"),
        (op(0x37, 18, 0x1c, 2 << 14), "global store"),
        (op(0x37, 18, 0x1c, 1 << 14), "scratch store"),
        (op(0x37, 18, 0x32, 2 << 14), "global atomic"),
        ([0xe800_0000 | 4 << 16, 0], "tbuffer_store"),
    ] {
        let name = named(words);
        assert!(name.contains("store") || name.contains("atomic"), "{family} decodes as {name}");
        let code = isa(&[words[0], words[1], ENDPGM]);
        assert!(isa_writes_no_memory(&code).is_none(), "{family} ({name})");
    }
}

#[test]
fn what_cannot_be_read_counts_as_a_write() {
    assert!(isa_writes_no_memory(&[]).is_none());
    assert!(isa_writes_no_memory(&isa(&[ENDPGM])[..3]).is_none());
    // A jump to a computed address leaves the stream.
    assert!(isa_writes_no_memory(&isa(&[0xbe80_2000, ENDPGM])).is_none());
    assert!(may_write_memory(&[]));
    assert!(may_write_memory(b"DXBC not a container"));
}
