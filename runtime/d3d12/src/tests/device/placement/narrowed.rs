use super::*;

#[test]
fn a_whole_mip_is_compared_with_what_it_held() {
    let bytes = [7u8; 64];
    let held = Some(Digest::of(&bytes));
    let memory = || unreachable!("a whole mip needs no memory");
    assert_eq!(judge(&bytes, None, held, memory), Verdict::Same);
    let mut wrote = bytes;
    wrote[63] ^= 1;
    assert_eq!(judge(&wrote, None, held, memory), Verdict::Changed, "one byte of one texel");
    assert_eq!(judge(&wrote, None, None, memory), Verdict::Unknown, "nothing is known of what it held");
}

#[test]
fn a_mip_with_holes_is_compared_where_the_image_covers_it() {
    let mut title = [3u8; 64];
    title[32..].fill(9);
    let held = Some(Digest::of(&title));
    // The image covers the first half and reads as zero in the other.
    let covered = |at: usize| at < 32;
    let mut image = [0u8; 64];
    image[..32].fill(3);
    assert_eq!(judge(&image, Some(&covered), held, || Some(title.to_vec())), Verdict::Same);
    image[31] = 4;
    assert_eq!(judge(&image, Some(&covered), held, || Some(title.to_vec())), Verdict::Changed);
    // The title wrote its memory since: the image is of before.
    let mut newer = title;
    newer[0] = 1;
    assert_eq!(judge(&image, Some(&covered), held, || Some(newer.to_vec())), Verdict::Unknown);
    assert_eq!(judge(&image, Some(&covered), held, || None), Verdict::Unknown);
}

#[test]
fn it_is_off_unless_asked_for() {
    assert!(!enabled());
}
