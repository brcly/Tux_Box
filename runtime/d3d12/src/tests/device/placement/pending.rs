use super::Overlaps;
use core::ops::Range;

fn brute(ranges: &[Range<u64>], range: &Range<u64>) -> Vec<usize> {
    (0..ranges.len()).filter(|&i| ranges[i].start < range.end && range.start < ranges[i].end).collect()
}

#[test]
fn the_index_finds_exactly_the_overlapping_ranges() {
    // Fewer under Miri, which interprets every comparison.
    const PROBES: usize = if cfg!(miri) { 50 } else { 500 };
    // Disjoint, nested, touching and repeated ranges, in no order.
    let mut ranges = vec![100..200, 150..160, 0..1000, 200..300, 300..300, 5000..6000, 100..200, 5999..6001, 40..41];
    let mut seed = 12345u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    for _ in 0..200 {
        let start = next() % 10_000;
        ranges.push(start..start + next() % 300);
    }
    let index = Overlaps::new(ranges.iter());
    let mut probes = vec![0..1, 99..100, 100..101, 199..200, 200..201, 6000..6001, 6001..7000, 0..20_000, 300..300];
    for _ in 0..PROBES {
        let start = next() % 11_000;
        probes.push(start..start + next() % 500);
    }
    for probe in &probes {
        let mut found: Vec<_> = index.of(probe).collect();
        found.sort_unstable();
        assert_eq!(found, brute(&ranges, probe), "{probe:?}");
    }
    assert_eq!(Overlaps::new([].iter()).of(&(0..10)).count(), 0);
}

/// What a batch pays to find its pending textures. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn pending_lookup_cost() {
    // 33,000 textures of 256 KiB side by side, 1,500 of them with a write.
    let textures: Vec<Range<u64>> = (0..33_000u64).map(|i| i * 0x40000..i * 0x40000 + 0x3f000).collect();
    let writes: Vec<Range<u64>> = (0..1_500u64).map(|i| textures[(i * 22) as usize].clone()).collect();
    let start = std::time::Instant::now();
    let mut each = 0usize;
    for texture in &textures {
        each += writes.iter().filter(|write| texture.start < write.end && write.start < texture.end).count();
    }
    let compared = start.elapsed();
    let start = std::time::Instant::now();
    let index = Overlaps::new(writes.iter());
    let indexed: usize = textures.iter().map(|texture| index.of(texture).count()).sum();
    println!(
        "every pair: {:.3} ms; sorted once: {:.3} ms",
        compared.as_secs_f64() * 1e3,
        start.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!((each, indexed), (1_500, 1_500));
}
