use super::*;
use tuxbox_bvh_layout::record;

#[test]
fn a_scene_names_a_placed_structure_by_what_its_header_holds() {
    // A header as the expansion leaves it: the bounds in words 4 to 9, the
    // root in word 12 and the word of the leaf frame in word 15.
    let mut header = [0u8; 64];
    let mut set = |word: usize, value: u32| header[4 * word..4 * word + 4].copy_from_slice(&value.to_le_bytes());
    for (index, bound) in [-1.0f32, -2.0, -3.0, 4.0, 5.0, 6.0].iter().enumerate() {
        set(4 + index, bound.to_bits());
    }
    // A 128-byte box node eight blocks into the structure, and scales of 2, 4 and a half.
    set(12, 8 << 3 | 5);
    set(15, 0x807e_8180);
    let placed = Placed { offset: 0x1200, header };
    assert_eq!(
        structure(&placed),
        Structure {
            offset: 0x1200,
            root: 0x45,
            compression: 0x807e_8180,
            bounds: Bounds { min: [-1.0, -2.0, -3.0], max: [4.0, 5.0, 6.0] },
        }
    );

    // One instance of it at the title's address 0x7000, unmoved, seen by every ray.
    let mut instance = [0u8; INSTANCE];
    for diagonal in [0, 20, 40] {
        instance[diagonal..diagonal + 4].copy_from_slice(&1.0f32.to_bits().to_le_bytes());
    }
    instance[51] = 0xff;
    instance[56..64].copy_from_slice(&0x7000u64.to_le_bytes());
    let scene = write_scene(&[Instance::read(&instance)], |address| (address == 0x7000).then(|| structure(&placed)));
    assert_eq!((scene.active, scene.inactive, scene.missing, scene.refused), (1, 0, 0, 0));
    // Its record follows the one box node of the scene. A walk goes on at the
    // structure's place in the buffer, counted in 256-byte steps, and at its root.
    let at = (scene.words[header::NODES] as usize + 128) / 4;
    assert_eq!(scene.words[at + record::PAGE], 0x12);
    assert_eq!(scene.words[at + record::ROOT] & 0x1fff_ffff, 0x45);
    assert_eq!(scene.words[at + record::COMPRESSION], 0x807e_8180);
}

#[test]
fn only_packed_positions_are_final_at_the_call() {
    assert!(settled(DXGI_FORMAT_R32G32_FLOAT));
    assert!(!settled(DXGI_FORMAT_R32G32B32_FLOAT));
    assert!(!settled(DXGI_FORMAT_R32G32B32A32_FLOAT));
    assert!(!settled(DXGI_FORMAT_UNKNOWN));
}

#[test]
fn the_built_structures_written_are_the_settled_ones_unless_asked_otherwise() {
    assert_eq!(built_from(None), Built::Settled);
    assert_eq!(built_from(Some("1")), Built::Settled);
    assert_eq!(built_from(Some("0")), Built::None);
    assert_eq!(built_from(Some(" all ")), Built::All);
    assert_eq!(built_from(Some("late")), Built::Late);
    assert_eq!(built_from(Some("")), Built::Settled);
}

#[test]
fn a_digest_tells_two_structures_apart_and_is_never_the_mark_of_none() {
    assert_ne!(digest(&[1, 2, 3]), digest(&[1, 2, 4]));
    assert_eq!(digest(&[7; 64]), digest(&[7; 64]));
    assert_ne!(digest(&[]), 0);
}
