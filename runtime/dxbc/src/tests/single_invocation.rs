use crate::container::tests::container_with;
use crate::image_writes::reads_image_before_buffer_store;
use crate::xdat::tests::{container as xdat, xbch};

// gfx1030: image_load v0, v[1:2], s[8:15] dmask:1 dim:2D;
// s_waitcnt vmcnt(0); buffer_store_dword v0, off, s[0:3], 0; s_endpgm.
const LOAD: [u32; 2] = [0xf000_0108, 0x0002_0001];
const WAIT: u32 = 0xbf8c_3f70;
const STORE: [u32; 2] = [0xe070_0000, 0x8000_0000];
const END: u32 = 0xbf81_0000;

fn native(parts: &[&[u32]], dimensions: [u32; 3], slot: usize) -> Vec<u8> {
    let code: Vec<u8> = parts.concat().into_iter().flat_map(u32::to_le_bytes).collect();
    let mut image = vec![0u8; 0x170];
    image[..8].copy_from_slice(&6u64.to_le_bytes());
    for (index, entry) in image[8..104].chunks_exact_mut(8).enumerate() {
        entry.copy_from_slice(&if index == slot { 0x80u64 } else { 0xdead_beef_dead_beef }.to_le_bytes());
    }
    image[0x80..0x88].copy_from_slice(&0x170u64.to_le_bytes());
    image[0x88..0x90].copy_from_slice(&(code.len() as u64).to_le_bytes());
    for (field, count) in image[0x164..0x170].chunks_exact_mut(4).zip(dimensions) {
        field.copy_from_slice(&count.to_le_bytes());
    }
    image.extend(code);
    let mut fssm = Vec::from(*b"FSSM\x01\x01\0\0");
    fssm.extend((image.len() as u64).to_le_bytes());
    fssm.extend(image);
    xbch(&fssm)
}

fn dxil(kind: u32, variants: Vec<Vec<u8>>) -> Vec<u8> {
    let mut sections: Vec<_> = variants.into_iter().map(|program| (13, program)).collect();
    sections.push((7, b"NOBC".to_vec()));
    let payload = xdat(&sections);
    let size = 24 + payload.len() as u32;
    let mut body = Vec::from(((kind << 16) | 0x60).to_le_bytes());
    body.extend((size / 4).to_le_bytes());
    body.extend(b"DXIL");
    body.extend(0x100u32.to_le_bytes());
    body.extend((size - 12).to_le_bytes()); // NOBC offset relative to the DXIL magic
    body.extend(4u32.to_le_bytes());
    body.extend(payload);
    body
}

fn ordered(parts: &[&[u32]]) -> bool {
    let body = dxil(5, vec![native(parts, [1; 3], 11)]);
    reads_image_before_buffer_store(&container_with(&[(b"DXIL", &body)]))
}

#[test]
fn only_completed_image_reads_followed_by_buffer_stores_qualify() {
    assert!(ordered(&[&LOAD, &[WAIT], &STORE, &[END]]));
    assert!(ordered(&[&LOAD, &[WAIT], &LOAD, &[WAIT], &STORE, &STORE, &[END]]));
    for parts in [
        vec![&LOAD[..], &STORE, &[END]],
        vec![&LOAD, &[0xbf8c_3f71], &STORE, &[END]], // vmcnt(1)
        vec![&LOAD, &[0xbf8c_7f70], &STORE, &[END]], // vmcnt(16)
        vec![&LOAD, &[WAIT], &LOAD, &STORE, &[END]],
        vec![&LOAD, &[WAIT], &STORE, &LOAD, &[END]],
        vec![&LOAD, &[WAIT], &[END]],
        vec![&[WAIT], &STORE, &[END]],
        vec![&LOAD, &[WAIT], &STORE[..1]],
        vec![&LOAD, &[WAIT], &STORE, &[0xf40c_0200, 0xfa00_0000], &[END]],
        vec![&[LOAD[0] & !0xf00, LOAD[1]], &[WAIT], &STORE, &[END]], // empty image channel mask
    ] {
        assert!(!ordered(&parts), "{parts:x?}");
    }
}

#[test]
fn rejects_control_flow_exec_changes_and_other_memory_effects() {
    assert!(ordered(&[
        &[0xbe80_0305, 0xbe81_0380, 0xf40c_0200, 0xfa00_0000, 0xbf8c_007f, 0x7e02_0280],
        &LOAD,
        &[WAIT],
        &STORE,
        &[END]
    ]));
    for forbidden in [
        &[0xbf84_0000][..],          // conditional branch to the next instruction
        &[0xbefe_03c1],              // s_mov_b32 exec_lo, -1
        &[0xbefd_0400],              // scalar register pair crossing into exec_lo
        &[0xf40c_1a00, 0xfa00_0000], // scalar load into a range of special registers
        &[0xf020_0108, 0],           // image_store
        &[0xf03c_0108, 0],           // image_atomic_swap
        &[0xffff_ffff],
    ] {
        assert!(!ordered(&[&LOAD, forbidden, &[WAIT], &STORE, &[END]]), "{forbidden:x?}");
    }
}

#[test]
fn checks_the_compute_stage_and_all_native_variants() {
    let parts: &[&[u32]] = &[&LOAD, &[WAIT], &STORE, &[END]];
    let good = native(parts, [1; 3], 11);
    let bad = native(&[&LOAD, &STORE, &[END]], [1; 3], 11);
    let check =
        |stage, variants| reads_image_before_buffer_store(&container_with(&[(b"DXIL", &dxil(stage, variants))]));
    assert!(check(5, vec![good.clone(), good.clone()]));
    assert!(!check(5, vec![good.clone(), bad]));
    assert!(!check(5, vec![good.clone(), native(parts, [1, 1, 2], 11)]));
    assert!(!check(5, vec![native(parts, [1; 3], 7)]));
    assert!(!check(0, vec![good.clone()]));
    let mut psv = vec![0; 52];
    psv[..4].copy_from_slice(&48u32.to_le_bytes());
    psv[28] = 5;
    psv[40..52].copy_from_slice(&[2u32, 1, 1].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
    let body = dxil(5, vec![good]);
    assert!(!reads_image_before_buffer_store(&container_with(&[(b"PSV0", &psv), (b"DXIL", &body)])));
    psv[40..44].copy_from_slice(&1u32.to_le_bytes());
    assert!(reads_image_before_buffer_store(&container_with(&[(b"PSV0", &psv), (b"DXIL", &body)])));
    assert!(!reads_image_before_buffer_store(&container_with(&[(b"DXIL", &body), (b"DXIL", &body)])));
    assert!(!reads_image_before_buffer_store(&container_with(&[(b"DXIL", &body), (b"SHEX", &[0; 8])])));
    assert!(!reads_image_before_buffer_store(&container_with(&[(b"DXIL", &body), (b"ACCC", &[0; 8])])));
    let mut trailing = container_with(&[(b"DXIL", &body)]);
    trailing.extend_from_slice(&[0; 4]);
    assert!(!reads_image_before_buffer_store(&trailing));
    assert!(!reads_image_before_buffer_store(&container_with(&[(b"DXIL", &[0; 24])])));
}
