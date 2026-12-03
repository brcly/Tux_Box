//! Encodings follow the GFX10.3 instruction formats; the registers are this test's own.
use super::*;
use crate::rdna2::disassemble;

fn decoded(words: &[u32]) -> Insn {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    disassemble(&isa).remove(0)
}

mod fixture {
    include!("../../../examples/support/wave_guard_fixture.rs");
}

/// The registers `words` would need set before they run.
fn launch_registers(words: &[u32]) -> Vec<String> {
    let mut ex = fixture::shader(32).0;
    ex.isa = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ex.isa_data = ex.isa.clone();
    Emitter::new(&ex, disassemble(&ex.isa)).read_live_in()
}

#[test]
fn a_flat_load_does_not_read_its_data_field() {
    // flat_load_dword v59, v45: the data field is zero and decodes as v0.
    let load = decoded(&[0xdc30_8000, 0x3b7d_002d]);
    assert_eq!(load.mnemonic, "flat_load_dword");
    assert_eq!(load.src.first(), Some(&Opnd::Vgpr(45)));
    assert_eq!(load.src.get(1), Some(&Opnd::Vgpr(0)));
    assert!(!unread_source(&load, 0), "the address is read");
    assert!(unread_source(&load, 1), "the data field of a load is not");
    // flat_store_dword v7, v45: the same field holds what is stored.
    let store = decoded(&[0xdc70_8000, 0x007d_072d]);
    assert_eq!(store.mnemonic, "flat_store_dword");
    assert!(!unread_source(&store, 0));
    assert!(!unread_source(&store, 1), "a store reads its data");
}

#[test]
fn a_flat_load_alone_needs_only_its_address_at_launch() {
    // flat_load_dword v59, v45; s_endpgm.
    let live = launch_registers(&[0xdc30_8000, 0x3b7d_002d, 0xbf81_0000]);
    assert!(live.contains(&"v45".to_string()), "{live:?}");
    assert!(!live.contains(&"v0".to_string()), "{live:?}");
    // The same address through a store: what is stored must be set too.
    let live = launch_registers(&[0xdc70_8000, 0x007d_072d, 0xbf81_0000]);
    assert!(live.contains(&"v7".to_string()) && live.contains(&"v45".to_string()), "{live:?}");
}
