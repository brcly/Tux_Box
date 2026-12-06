//! The heap slots a program stores images through, set in the runtime's
//! bitmap (`u0, space32766`) when the root carries it.

use super::Emitter;
use super::heap_resinfo::heap_extract;
use crate::rdna2::disassemble;
use tuxbox_dxbc::rootsig::{RootParam, RootParamKind};

/// s4 = s4 << 5; s[8:15] = heap[s4]; image_store v0, v[1:2], s[8:15] dmask:0x1 dim:2D.
const STORE: [u32; 5] = [0x8f04_8504, 0xf40c_0205, 0x0800_0000, 0xf020_1108, 0x0002_0001];

fn extract(words: &[u32], bitmap: bool) -> crate::ShaderExtract {
    let mut ex = heap_extract(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    if bitmap {
        ex.root_sig
            .as_mut()
            .unwrap()
            .params
            .push(RootParam { visibility: 0, kind: RootParamKind::Descriptor { kind: 4, register: 0, space: 32766 } });
    }
    ex
}

fn lower(words: &[u32], bitmap: bool) -> String {
    let ex = extract(words, bitmap);
    let insns = disassemble(&ex.isa);
    let mut em = Emitter::new(&ex, insns.clone());
    em.resolve_resources().unwrap();
    em.infer_tbuf_types();
    for (idx, ins) in insns.iter().enumerate() {
        em.emit_insn(idx, ins, false, None).unwrap();
    }
    let mut hlsl = em.resource_decls().unwrap();
    hlsl.push_str(&em.heap_handle_decls());
    hlsl.push_str(&em.body);
    hlsl
}

#[test]
fn a_heap_image_store_marks_the_guest_slot_it_stores_through() {
    let hlsl = lower(&STORE, true);
    assert!(hlsl.contains("RWByteAddressBuffer tb_heap_writes : register(u0, space32766);"), "{hlsl}");
    // The guest slot, before the index map turns it into the host's.
    assert!(hlsl.contains("tb_gslot_8 = s4 >> 5;"), "{hlsl}");
    assert!(hlsl.contains("s8 = tb_heap_index(s4 >> 5);"), "{hlsl}");
    assert!(hlsl.contains("uint tb_gslot_8 = 0xffffffffu;"), "{hlsl}");
    let store = hlsl.find("tb_heap_rwt2u_8[uint2(v1, v2)] =").expect("the store");
    let note = hlsl.find("tb_note_heap_write(tb_gslot_8);").expect("the store's slot is noted");
    assert!(note > store, "{hlsl}");
}

#[test]
fn without_the_bitmap_a_heap_image_store_is_unchanged() {
    let hlsl = lower(&STORE, false);
    assert!(hlsl.contains("tb_heap_rwt2u_8[uint2(v1, v2)] ="), "{hlsl}");
    assert!(!hlsl.contains("tb_heap_writes"), "{hlsl}");
    assert!(!hlsl.contains("tb_gslot"), "{hlsl}");
}

/// s4 = s4 << 5; s[8:15] = heap[s4]; image_atomic_add v0, v[1:2], s[8:15] dmask:0x1 dim:2D.
const ATOMIC: [u32; 5] = [0x8f04_8504, 0xf40c_0205, 0x0800_0000, 0xf044_1108, 0x0002_0001];

#[test]
fn a_heap_image_atomic_marks_the_guest_slot_it_writes_through() {
    // The runtime binds the bitmap for an atomic it cannot trace to a table
    // slot and publishes only the slots named, so an image only atomics write
    // must be named as a store's is.
    let hlsl = lower(&ATOMIC, true);
    assert!(hlsl.contains("tb_gslot_8 = s4 >> 5;"), "{hlsl}");
    assert!(hlsl.contains("uint tb_gslot_8 = 0xffffffffu;"), "{hlsl}");
    let atomic = hlsl.find("InterlockedAdd(tb_heap_rwt2su_8[uint2(v1, v2)], v0, ").expect("the atomic");
    let note = hlsl.find("if (exec_lo & 1u) tb_note_heap_write(tb_gslot_8);").expect("the atomic's slot is noted");
    assert!(note > atomic, "{hlsl}");
}

#[test]
fn without_the_bitmap_a_heap_image_atomic_is_unchanged() {
    let hlsl = lower(&ATOMIC, false);
    assert!(hlsl.contains("InterlockedAdd(tb_heap_rwt2su_8[uint2(v1, v2)], v0, "), "{hlsl}");
    assert!(!hlsl.contains("tb_heap_writes") && !hlsl.contains("tb_gslot"), "{hlsl}");
}

/// s4 = s4 << 5; s[8:15] = heap[s4]; image_load v0, v[1:2], s[8:15] dmask:0x1 dim:2D.
const LOAD: [u32; 5] = [0x8f04_8504, 0xf40c_0205, 0x0800_0000, 0xf000_1108, 0x0002_0001];

#[test]
fn a_heap_image_read_marks_the_host_index_in_the_read_half() {
    let hlsl = lower(&LOAD, true);
    // The same buffer as the writes; reads are kept in its second half.
    assert!(hlsl.contains("RWByteAddressBuffer tb_heap_writes : register(u0, space32766);"), "{hlsl}");
    let bind = hlsl.find("= ResourceDescriptorHeap[s8];").expect("the view is taken from the heap");
    let note = hlsl.find("tb_note_heap_read(s8);").expect("the host index it was taken at is noted");
    assert!(note > bind, "{hlsl}");
    let reads = tuxbox_dxbc::heap_writes::READS;
    assert!(hlsl.contains("void tb_note_heap_read(uint slot)"), "{hlsl}");
    assert!(hlsl.contains(&format!("{reads}u + (bit >> 5) * 4u")), "{hlsl}");
    assert!(!hlsl.contains("tb_note_heap_write(tb_gslot"), "nothing is stored: {hlsl}");
}

#[test]
fn without_the_bitmap_a_heap_image_read_is_unchanged() {
    let hlsl = lower(&LOAD, false);
    assert!(!hlsl.contains("tb_heap_writes") && !hlsl.contains("tb_note_heap_read"), "{hlsl}");
}

#[test]
fn a_heap_buffer_read_is_not_noted() {
    // Only placed textures are kept resident by reads; a buffer view of title
    // memory is an import. s[8:11] = heap[s4] as a buffer: s_buffer_load.
    let hlsl = lower(&STORE, true);
    assert!(!hlsl.contains("tb_note_heap_read(0xffffffffu)"), "{hlsl}");
}

#[cfg(feature = "direct-dxil")]
#[test]
fn standalone_image_store_and_load_accept_the_heap_bitmap_root() {
    for mut words in [STORE.to_vec(), LOAD.to_vec()] {
        words.push(0xbf81_0000); // s_endpgm
        let translate = |bitmap| crate::hlsl::translate_compute_dxil(&extract(&words, bitmap), false).unwrap().bytes;
        assert_ne!(translate(false), translate(true));
    }
}

#[cfg(feature = "direct-dxil")]
#[test]
fn a_masked_heap_store_can_leave_only_bound_bitmap_accesses() {
    let features = |masked| {
        let mut words = STORE.to_vec();
        if masked {
            words.insert(3, 0xbefe_0380); // s_mov_b32 exec_lo, 0
        }
        words.push(0xbf81_0000);
        let bytes = crate::hlsl::translate_compute_dxil(&extract(&words, true), false).unwrap().bytes;
        let container = tuxbox_dxbc::Dxbc::parse(&bytes).unwrap();
        let part = container.chunk(b"SFI0").unwrap();
        u64::from_le_bytes(bytes[part.offset..part.offset + part.size].try_into().unwrap())
    };
    assert_ne!(features(false) & (1 << 25), 0);
    assert_eq!(features(true) & (1 << 25), 0);
}
