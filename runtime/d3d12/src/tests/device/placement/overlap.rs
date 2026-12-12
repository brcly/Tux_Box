use super::{Image, Kind, classify, family};

fn image(address: u64, bytes: u64, format: i32, width: u64, mips: u32) -> Image {
    image_with(address, bytes, format, width, mips, 0)
}

fn image_with(address: u64, bytes: u64, format: i32, width: u64, mips: u32, missing_mips: u64) -> Image {
    Image {
        address,
        size: bytes,
        bytes,
        format,
        shape: (3, width, 64, 1),
        mips: (0..mips).map(|level| (0, level, u64::from(level) * 16, u64::from(level + 1) * 16)).collect(),
        missing_mips,
    }
}

#[test]
fn typed_and_srgb_formats_share_a_family() {
    assert_eq!(family(28), family(29));
    assert_eq!(family(71), family(72));
    assert_eq!(family(87), family(91));
    assert_ne!(family(87), family(28));
    assert_ne!(family(71), family(98));
}

#[test]
fn each_repeat_is_counted_by_its_kind() {
    let mut images = [
        image(0, 100, 28, 64, 3),
        image(0, 90, 29, 64, 3),  // sRGB view
        image(0, 80, 42, 64, 3),  // raw view
        image(0, 70, 28, 64, 2),  // fewer mips
        image(0, 60, 28, 32, 3),  // another shape
        image(50, 40, 28, 64, 3), // starts inside the first range
        image(500, 30, 28, 64, 3),
    ];
    let report = classify(&mut images);
    let expect = [
        (Kind::Cast, 90),
        (Kind::Reinterpreted, 80),
        (Kind::Subset, 70),
        (Kind::OtherAtAddress, 60),
        (Kind::Inside, 40),
    ];
    for (kind, bytes) in expect {
        assert_eq!(report.kinds[&kind], (1, bytes), "{kind:?}");
    }
    assert_eq!(report.pairs[&(28, 29)], 90);
    assert!(report.top_pairs(1).starts_with("28/29 "));
}

#[test]
fn partial_mips_inside_are_counted_separately() {
    let mut images = [
        image(0, 100, 28, 64, 3),
        image_with(50, 40, 28, 64, 3, 20), // partial mips
        image(60, 30, 28, 64, 3),          // whole
    ];
    let report = classify(&mut images);
    assert_eq!(report.kinds[&Kind::InsidePartial], (1, 40));
    assert_eq!(report.kinds[&Kind::Inside], (1, 30));
}

#[test]
fn separate_images_repeat_nothing() {
    let mut images = [image(0, 16, 28, 64, 1), image(16, 16, 28, 64, 1)];
    assert!(classify(&mut images).kinds.is_empty());
}

/// An image whose every subresource is one of an earlier image's, in a format
/// of its family, holds nothing the earlier image lacks: a view of its mips.
#[test]
fn an_image_of_an_earlier_images_mips_is_counted_apart() {
    let lower_mips = |address, format| Image {
        address,
        size: 32,
        bytes: 32,
        format,
        shape: (3, 32, 32, 1),
        mips: vec![(0, 0, 0, 16), (0, 1, 16, 32)],
        missing_mips: 0,
    };
    let mut images = [
        image(0, 48, 28, 64, 3), // mips at 0, 16 and 32
        lower_mips(16, 29),      // its mips 1 and 2, as sRGB
        lower_mips(1000, 28),
        lower_mips(1008, 28), // starts inside the last, off its mips
        lower_mips(2000, 28),
        lower_mips(2016, 42), // on a mip, in another family
    ];
    let report = classify(&mut images);
    assert_eq!(report.kinds[&Kind::InsideMips], (1, 32));
    assert_eq!(report.kinds[&Kind::Inside], (2, 64));
    assert!(report.text().contains("inside 2 (0 MiB), of an earlier image's mips 1 (0 MiB)"), "{}", report.text());
}
