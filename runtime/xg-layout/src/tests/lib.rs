//! Host-side invariants for the layout math. Known answers come from the
//! hardware constants the code relies on (4 KiB / 64 KiB tiles, 256-byte
//! linear pitch), not from snapshots of this implementation.
use super::*;
use std::collections::HashSet;

fn desc(format: u32, width: u64, height: u32, slices: u16, mips: u16, layout: u32) -> Desc {
    Desc { dimension: 3, alignment: 0, width, height, slices, mips, format, samples: 1, quality: 0, layout, flags: 0 }
}

// One format per element size: R8, RG8, RGBA8, RGBA16, RGBA32, BC1, BC3.
const FORMATS: [(u32, u32); 7] = [(61, 1), (49, 2), (28, 4), (10, 8), (2, 16), (71, 8), (77, 16)];
const SHAPES: [(u64, u32); 6] = [(1, 1), (7, 3), (64, 64), (256, 256), (300, 17), (1024, 512)];

fn full_chain(w: u64, h: u32) -> u16 {
    (1 + (w as u32).max(h).ilog2()) as u16
}

fn planes() -> Vec<(Desc, Plane)> {
    let mut out = Vec::new();
    for &(format, _) in &FORMATS {
        for &(w, h) in &SHAPES {
            for layout in [LINEAR, TILE_4K] {
                for mips in [1, full_chain(w, h)] {
                    let d = desc(format, w, h, 3, mips, layout);
                    // A row-major block-compressed texture is invalid.
                    if layout == LINEAR && matches!(format, 70..=84 | 94..=99) {
                        continue;
                    }
                    out.push((d, Plane::compute(&d).expect("supported descriptor")));
                }
            }
        }
    }
    out
}

#[test]
fn element_bytes_match_format_table() {
    for &(format, bytes) in &FORMATS {
        let p = Plane::compute(&desc(format, 64, 64, 1, 1, TILE_4K)).unwrap();
        assert_eq!(p.element_bytes(), bytes, "format {format}");
        let block = if format >= 70 { 4 } else { 1 };
        assert_eq!(p.texels_per_element_axis(), block, "format {format}");
    }
}

#[test]
fn single_mip_known_sizes() {
    // RGBA8 256x256: 1024-byte rows, a whole number of 32x32 4 KiB tiles.
    let p = Plane::compute(&desc(28, 256, 256, 1, 1, TILE_4K)).unwrap();
    assert_eq!(p.size, 256 * 256 * 4);
    // Linear rows pad to 256 bytes: 7 RGBA8 texels -> 64 texels.
    let p = Plane::compute(&desc(28, 7, 3, 2, 1, LINEAR)).unwrap();
    assert_eq!(p.size, 256 * 3 * 2);
    // A 1x1 tiled R8 still occupies one full 64x64 4 KiB tile.
    let p = Plane::compute(&desc(61, 1, 1, 1, 1, TILE_4K)).unwrap();
    assert_eq!(p.size, 4096);
    // BC1 1024x512 is 256x128 blocks of 8 bytes.
    let p = Plane::compute(&desc(71, 1024, 512, 1, 1, TILE_4K)).unwrap();
    assert_eq!(p.size, 256 * 128 * 8);
}

#[test]
fn block_compressed_microtiles_place() {
    // A 256-byte swizzle lays out storage elements, which are 4x4 blocks for a
    // BC format. 256x256 is 64x64 blocks, covered exactly by one microtile.
    for (format, bytes) in [(71u32, 8u64), (80, 8), (77, 16), (98, 16)] {
        let mut d = desc(format, 256, 256, 1, 1, 257);
        d.alignment = 256;
        let p = Plane::compute_microtile(&d).unwrap();
        assert_eq!(p.size, 64 * 64 * bytes, "format {format}");
        assert_eq!(p.mip_count(), 1);
    }
}

#[test]
fn block_compressed_linear_planes_are_placed() {
    // A staging readback of a BC texture is row-major, so the calculator must
    // place one. The console rejects the default-usage form of the same
    // descriptor, which only the XG entry point can tell apart.
    for format in [70, 71, 77, 80, 83, 95, 98] {
        let d = desc(format, 64, 64, 1, 1, LINEAR);
        let p = Plane::compute(&d).expect("row-major BC staging plane");
        let block = if matches!(format, 70..=84 | 94..=99) { 4 } else { 1 };
        assert_eq!(p.mip_extent(0).unwrap().0, 64 / block, "format {format}");
    }
}

#[test]
fn abi_layout_reports_the_mode_for_tail_mips() {
    // A reader of XG_RESOURCE_LAYOUT sees one mode for the whole plane: the
    // marker the calculator keeps for a microtiled tail is not an ABI mode.
    let plane = Plane::compute(&desc(28, 256, 256, 1, 9, TILE_4K)).unwrap();
    assert!(plane.unpacked_mip_count() < plane.mip_count(), "chain reaches the tail");
    assert_eq!(plane.mips[0].swizzle, 5);
    assert_ne!(plane.mips[plane.unpacked_mip_count() as usize].swizzle, 5);
    let abi = plane.into_abi();
    for level in 0..abi.mip_count() as usize {
        assert_eq!(abi.mips[level].swizzle, 5, "level {level}");
    }
    let linear = Plane::compute(&desc(28, 256, 256, 1, 1, LINEAR)).unwrap().into_abi();
    assert_eq!(linear.mips[0].swizzle, 0);
}

#[test]
fn tail_offset_elements_name_the_image_in_the_tail() {
    // Measured from the supplied Xbox XG library. The console fills
    // MipTailOffsetElements with the mip image's element position inside the
    // shared tail, even though OffsetBytes already identifies the same image.
    // 4 KiB tails have at most seven images for a block-compressed format;
    // 64 KiB tails have at most nine.
    let cases: [(Desc, &[u32]); 4] = [
        (desc(28, 256, 256, 1, 9, TILE_4K), &[0x10, 0x8008, 0xc000, 0x8000, 0x4008]),
        (desc(71, 2048, 2048, 1, 12, TILE_4K), &[0x10, 0x4008, 0x6000, 0x4000, 0x2008, 0x8, 0x2000]),
        (desc(28, 512, 512, 1, 10, 266), &[0x40, 0x20000, 0x20, 0x10000, 0x10, 0x8008, 0xc000]),
        (desc(71, 512, 512, 1, 10, 266), &[0x40, 0x10000, 0x20, 0x8000, 0x10, 0x4008, 0x6000, 0x4000, 0x2008]),
    ];
    for (d, expected) in cases {
        let p = Plane::compute_sparse_64k(&d).or_else(|_| Plane::compute(&d)).expect("supported descriptor");
        let first = p.unpacked_mip_count() as usize;
        let actual: Vec<u32> = p.mips[first..p.mip_count() as usize].iter().map(|mip| mip.padding[0]).collect();
        assert_eq!(actual, expected, "format {} {}x{} mips {}", d.format, d.width, d.height, d.mips);
    }
}

#[test]
fn packed_64k_tail_keeps_the_bank_marker_and_element_offsets() {
    // Measured from the supplied Xbox XG library: a 128x64 R8 chain with three
    // mips packs every level into the shared 64 KiB tail. A packed level keeps
    // the image's bank marker, and the version-4 bank rotation swaps the X and
    // Y contribution of the upper bits.
    let plane = Plane::compute_64k_mips(&Desc { layout: 0, flags: 0x100001, ..desc(61, 128, 64, 1, 3, 0) })
        .expect("64 KiB mip chain");
    assert_eq!((plane.size, plane.alignment), (65536, 65536));
    assert_eq!((plane.unpacked_mip_count(), plane.tail_mips), (0, 3));
    let expected = [(32768u64, 32768u64, 0x80u32), (8192, 16384, 0x40000), (2048, 8192, 0x40)];
    for (level, (size, offset, padding)) in expected.into_iter().enumerate() {
        let mip = plane.mips[level];
        assert_eq!((mip.size, mip.offset, mip.padding[0]), (size, offset, padding), "level {level}");
        assert_eq!((mip.swizzle, mip.packed_tail, mip.alignment), (3, 1, 256), "level {level}");
        assert_eq!((mip.reserved[1], mip.reserved[3]), (0x8000, 0x8000), "level {level}");
    }
    // (level, x, y), then the offset the console reports for versions 3 and 4.
    let offsets: [(u32, u64, u32, u64, u64); 15] = [
        (0, 0, 0, 16640, 16384),
        (0, 1, 0, 16641, 16385),
        (0, 0, 1, 16656, 16400),
        (0, 16, 0, 17152, 16896),
        (0, 0, 16, 16896, 17152),
        (0, 64, 32, 20736, 21760),
        (0, 127, 63, 22783, 22783),
        (1, 0, 0, 33024, 32768),
        (1, 16, 0, 33536, 33280),
        (1, 0, 16, 33280, 33536),
        (1, 63, 31, 35071, 36351),
        (2, 0, 0, 5120, 4352),
        (2, 16, 0, 5632, 4864),
        (2, 16, 8, 5760, 4992),
        (2, 31, 15, 5887, 5119),
    ];
    let mut version_four = plane;
    version_four.select_version_four();
    for (level, x, y, three, four) in offsets {
        let context = format!("level {level} ({x},{y})");
        assert_eq!(plane.element_offset_for_hardware(0, level, x, y, false), Some(three), "{context}");
        assert_eq!(version_four.element_offset_for_hardware(0, level, x, y, true), Some(four), "{context}");
        // The stored marker alone selects the version-4 equation for tables.
        assert_eq!(version_four.element_offset_for_hardware(0, level, x, y, false), Some(four), "{context}");
        assert_eq!(version_four.mips[level as usize].reserved[1], 0xe000, "level {level}");
    }
    // Whole-chain hashes over every element offset in level, row, column order.
    let hash = |plane: &Plane, four: bool| {
        let mut hash = 14695981039346656037u64;
        for (level, (width, height)) in [(128u64, 64u32), (64, 32), (32, 16)].into_iter().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    let offset =
                        plane.element_offset_for_hardware(0, level as u32, x, y, four).expect("visible element");
                    for byte in offset.to_le_bytes() {
                        hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
                    }
                }
            }
        }
        hash
    };
    assert_eq!(hash(&plane, false), 0x9295b50551fbeb25);
    assert_eq!(hash(&version_four, true), 0x4828a7087247c625);
    // The ABI reports the whole plane as the 64 KiB Z swizzle.
    let abi = plane.into_abi();
    for level in 0..abi.mip_count() as usize {
        assert_eq!(abi.mips[level].swizzle, 27, "level {level}");
    }
}

#[test]
fn swizzle_pattern_matches_the_console() {
    // Measured from the supplied Xbox XG library. The equation index is the
    // console's table index for the swizzle mode and element size; block
    // dimensions are the tile shape in storage elements.
    let cases = [
        ("rgba8 linear", Plane::compute(&desc(28, 512, 512, 1, 1, LINEAR)).unwrap(), 3, 0xffff_ffff, (64, 1, 1)),
        ("r8 linear", Plane::compute(&desc(61, 512, 512, 1, 1, LINEAR)).unwrap(), 3, 0xffff_ffff, (256, 1, 1)),
        ("rgba8 4k", Plane::compute(&desc(28, 512, 512, 1, 1, TILE_4K)).unwrap(), 3, 12, (32, 32, 1)),
        ("r8 4k", Plane::compute(&desc(61, 512, 512, 1, 1, TILE_4K)).unwrap(), 3, 10, (64, 64, 1)),
        ("bc3 4k", Plane::compute(&desc(77, 512, 512, 1, 1, TILE_4K)).unwrap(), 3, 14, (16, 16, 1)),
        ("rgba8 256s", Plane::compute_microtile(&desc(28, 512, 512, 1, 1, 257)).unwrap(), 3, 2, (8, 8, 1)),
        ("rgba8 256d", Plane::compute_microtile(&desc(28, 512, 512, 1, 1, 258)).unwrap(), 3, 7, (8, 8, 1)),
        ("rgba8 sparse 64k", Plane::compute_sparse_64k(&desc(28, 512, 512, 1, 1, 266)).unwrap(), 3, 27, (128, 128, 1)),
        ("rgba8 volume 4k", Plane::compute_4k_volume(&desc(28, 64, 64, 8, 1, TILE_4K)).unwrap(), 4, 0x52, (8, 16, 8)),
        ("r8 volume 4k", Plane::compute_4k_volume(&desc(61, 64, 64, 8, 1, TILE_4K)).unwrap(), 4, 0x50, (16, 16, 16)),
        ("bc3 volume 4k", Plane::compute_4k_volume(&desc(77, 64, 64, 8, 1, TILE_4K)).unwrap(), 4, 0x54, (4, 8, 8)),
        (
            "rgba8 volume linear",
            Plane::compute_linear_volume(&desc(28, 64, 64, 8, 1, LINEAR)).unwrap(),
            4,
            0xffff_ffff,
            (64, 1, 1),
        ),
    ];
    for (label, plane, dimension, equation, block) in cases {
        let info = plane.swizzle_pattern_info(dimension).expect(label);
        assert_eq!(
            (info.equation, info.block_width, info.block_height, info.block_slices),
            (equation, block.0, block.1, block.2),
            "{label}"
        );
    }
    // The console's 1D computers are linear only, and volumes are 4 KiB or linear.
    let one_d = Plane::compute(&desc(28, 512, 1, 1, 1, TILE_4K)).unwrap();
    assert!(one_d.swizzle_pattern_info(2).is_none());
}

#[test]
fn mip_counts_and_rejection() {
    for (d, p) in planes() {
        assert_eq!(p.mip_count(), u32::from(d.mips));
        assert!(p.unpacked_mip_count() <= p.mip_count());
        assert_eq!(p.array_size(), u32::from(d.slices));
        assert!(p.mip_offset(p.mip_count()).is_none());
        assert!(p.mip_extent(p.mip_count()).is_none());
    }
    // One level more than a full chain, zero levels, and zero width are invalid.
    assert!(Plane::compute(&desc(28, 256, 256, 1, 10, TILE_4K)).is_err());
    assert!(Plane::compute(&desc(28, 256, 256, 1, 0, TILE_4K)).is_err());
    assert!(Plane::compute(&desc(28, 0, 256, 1, 1, TILE_4K)).is_err());
    assert!(Plane::compute(&desc(28, 256, 256, 1, 9, TILE_4K)).is_ok());
}

#[test]
fn mip_offsets_ordered_disjoint_and_in_slice() {
    for (d, p) in planes() {
        let ctx = format!("fmt {} {}x{} mips {} layout {}", d.format, d.width, d.height, d.mips, d.layout);
        if d.mips == 1 {
            assert_eq!(p.mip_offset(0), Some(0), "{ctx}");
        }
        assert_eq!(p.size, p.slice_bytes * u64::from(d.slices), "{ctx}");
        let unpacked = p.unpacked_mip_count();
        let mut prev: Option<u64> = None;
        for level in 0..p.mip_count() {
            let r = p.mip_range_in_slice(0, level).unwrap();
            assert_eq!(Some(r.start), p.mip_offset(level), "{ctx}");
            assert!(r.end <= p.slice_bytes, "{ctx} level {level}");
            let align = u64::from(p.mips[level as usize].alignment);
            assert_eq!(r.start % align, 0, "{ctx} level {level}");
            // Unpacked levels are stored smallest-first, so offsets fall
            // strictly as the level rises, and never overlap.
            if level < unpacked {
                if let Some(prev) = prev {
                    assert!(r.end <= prev, "{ctx} level {level}");
                }
                prev = Some(r.start);
            }
            // Slice n+1 starts exactly one slice stride later.
            let r1 = p.mip_range_in_slice(1, level).unwrap();
            assert_eq!(r1.start - r.start, p.slice_bytes, "{ctx}");
        }
        assert!(p.mip_range_in_slice(d.slices.into(), 0).is_none());
        // Packed tail levels share one 4 KiB tile below the unpacked levels.
        if unpacked < p.mip_count() {
            let lowest = (0..unpacked).filter_map(|l| p.mip_offset(l)).min().unwrap_or(p.slice_bytes);
            assert_eq!(lowest, 4096, "{ctx}");
            for level in unpacked..p.mip_count() {
                assert!(p.mip_range_in_slice(0, level).unwrap().end <= 4096, "{ctx}");
            }
        }
    }
}

#[test]
fn mip_extents_halve_and_floor() {
    for (d, p) in planes() {
        let block = p.texels_per_element_axis();
        for level in 0..p.mip_count() {
            let (w, h, depth, linear) = p.mip_extent(level).unwrap();
            let tw = ((d.width as u32) >> level).max(1);
            let th = (d.height >> level).max(1);
            assert_eq!((w, h, depth), (tw.div_ceil(block), th.div_ceil(block), u32::from(d.slices)));
            assert_eq!(linear, d.layout == LINEAR);
        }
    }
}

#[test]
fn element_offsets_distinct_aligned_and_in_mip() {
    for (d, p) in planes() {
        let eb = u64::from(p.element_bytes());
        for slice in 0..u32::from(d.slices) {
            for level in 0..p.mip_count() {
                let r = p.mip_range_in_slice(slice, level).unwrap();
                let (w, h, _, _) = p.mip_extent(level).unwrap();
                let mut seen = HashSet::new();
                for y in 0..h.min(70) {
                    for x in 0..u64::from(w.min(70)) {
                        let o = p.element_offset_in_slice(slice, level, x, y).unwrap();
                        assert!(
                            r.contains(&o) && o + eb <= r.end,
                            "fmt {} level {level} ({x},{y}) {o:#x} !in {r:?}",
                            d.format
                        );
                        assert_eq!(o % eb, 0);
                        assert!(seen.insert(o), "fmt {} level {level} ({x},{y}) aliases {o:#x}", d.format);
                    }
                }
                assert!(p.element_offset_in_slice(slice, level, u64::from(w), 0).is_none());
                assert!(p.element_offset_in_slice(slice, level, 0, h).is_none());
            }
        }
        assert!(p.element_offset_in_slice(d.slices.into(), 0, 0, 0).is_none());
    }
}

#[test]
fn tiled_4k_swizzle_is_a_bijection_on_one_tile() {
    // Every element of a 4 KiB tile maps to its own aligned slot in that tile.
    for &(format, bytes) in &FORMATS {
        let p = Plane::compute(&desc(format, 1024, 1024, 1, 1, TILE_4K)).unwrap();
        let elems = 4096 / bytes;
        let (gw, gh) = p.standard_tile_grid(0, 1, 1).unwrap();
        let tw = (1..=elems)
            .find(|tw| {
                elems % tw == 0 && {
                    let o = p.element_offset(0, u64::from(*tw), 0).unwrap();
                    o >= 4096
                }
            })
            .unwrap();
        let th = elems / tw;
        assert_eq!(gw % tw, 0);
        assert_eq!(gh % th, 0);
        let mut slots = HashSet::new();
        for y in 0..th {
            for x in 0..tw {
                let o = p.element_offset(0, u64::from(x), y).unwrap();
                assert!(o < 4096 && o.is_multiple_of(u64::from(bytes)), "format {format}");
                slots.insert(o);
            }
        }
        assert_eq!(slots.len() as u32, elems, "format {format}");
    }
}

#[test]
fn linear_round_trip() {
    for (d, p) in planes() {
        // The decoder first requires the offset to lie in a slice-0 mip
        // range and then walks levels from offset 0, so only single-level
        // slice 0 is a clean inverse. The native differential covers one
        // slice only, so the other cases are left unasserted.
        if d.layout != LINEAR || d.mips != 1 {
            assert!(d.layout == LINEAR || p.linear_coordinate(0).is_none());
            continue;
        }
        let (w, h, _, _) = p.mip_extent(0).unwrap();
        for slice in [0] {
            for y in [0, h / 2, h - 1] {
                for x in [0, u64::from(w / 2), u64::from(w - 1)] {
                    let o = p.element_offset_in_slice(slice, 0, x, y).unwrap();
                    assert_eq!(
                        o,
                        u64::from(slice) * p.slice_bytes
                            + u64::from(y) * u64::from(p.mips[0].pitch_bytes)
                            + x * u64::from(p.element_bytes())
                    );
                    assert_eq!(p.linear_coordinate(o), Some((0, x, y, slice)));
                }
            }
        }
        // Row padding beyond the visible width decodes to nothing.
        if u64::from(w) * u64::from(p.element_bytes()) < u64::from(p.mips[0].pitch_bytes) {
            assert_eq!(p.linear_coordinate(u64::from(w * p.element_bytes())), None);
        }
        assert_eq!(p.linear_coordinate(p.size), None);
    }
}

fn depth(format: u32, w: u64, h: u32, slices: u16, samples: u32, flags: u32) -> DepthStencil {
    let d = Desc { samples, flags, ..desc(format, w, h, slices, 1, 0) };
    DepthStencil::compute(&d).expect("supported depth descriptor")
}

#[test]
fn depth_htile_and_plane_sizes() {
    // D32S8 (19) with HTILE: one 64 KiB HTILE tile per 1024x1024 block,
    // then depth and stencil planes padded to 64 KiB Z tiles.
    let ds = depth(19, 1920, 1080, 2, 1, 0x0100_0002);
    assert_eq!(ds.htile_bytes(), 2 * 2 * 65536 * 2);
    assert_eq!(ds.depth_index(), 1);
    assert_eq!(ds.base(0), Some(0));
    assert_eq!(ds.base(1), Some(ds.htile_bytes()));
    let depth_bytes = 1920u64.next_multiple_of(128) * 1080u64.next_multiple_of(128) * 4 * 2;
    assert_eq!(ds.base(2), Some(ds.htile_bytes() + depth_bytes));
    let stencil_bytes = 1920u64.next_multiple_of(256) * 1080u64.next_multiple_of(256) * 2;
    assert_eq!(ds.size(), ds.htile_bytes() + depth_bytes + stencil_bytes);
    assert_eq!(ds.base(3), None);
    // Without HTILE the depth plane moves to index 0 and nothing precedes it.
    let ds = depth(40, 100, 100, 1, 1, 0x8130_0002);
    assert_eq!((ds.htile_bytes(), ds.depth_index(), ds.base(1)), (0, 0, None));
    assert_eq!(ds.size(), 128 * 128 * 4);
    let mut layout: Layout = unsafe { core::mem::zeroed() };
    for ds in [depth(19, 640, 480, 3, 4, 0x0100_0002), depth(53, 33, 9, 1, 8, 0x8130_0002)] {
        ds.write_planes(&mut layout);
        assert_eq!(layout.bytes, ds.size());
        let total: u64 = layout.planes[..layout.plane_count as usize].iter().map(|p| p.size).sum();
        assert_eq!(total, ds.size());
        for p in &layout.planes[..layout.plane_count as usize] {
            assert_eq!(p.size % 65536, 0);
        }
    }
}

#[test]
fn depth_swizzle_is_a_bijection_on_one_tile() {
    // (format, flags, depth bytes, stencil plane)
    for &(format, flags, dbytes, stencil) in
        &[(19, 0x0100_0002, 4, true), (40, 0x8130_0002, 4, false), (53, 0x8130_0002, 2, false)]
    {
        let htile = flags != 0x8130_0002;
        for samples in [1u32, 2, 4, 8] {
            let ds = depth(format, 2048, 2048, 4, samples, flags);
            let first = u32::from(htile);
            let mut planes = vec![(first, dbytes)];
            if stencil {
                planes.push((first + 1, 1));
            }
            if htile {
                planes.push((0, 0));
            }
            for (index, bytes) in planes {
                let ctx = format!("fmt {format} x{samples} plane {index}");
                // The tile footprint is where the 64 KiB tile index first steps.
                let tw = (1..=2048u32).find(|&x| ds.offset(index, x.into(), 0, 0).unwrap() >= 65536).unwrap();
                let th = (1..=2048u32).find(|&y| ds.offset(index, 0, y, 0).unwrap() >= 65536).unwrap();
                if bytes == 0 {
                    assert_eq!((tw, th), (1024, 1024), "{ctx}");
                } else {
                    // A data tile packs exactly 64 KiB of samples.
                    assert_eq!(u64::from(tw * th * bytes * samples), 65536, "{ctx}");
                }
                // HTILE keeps one 4-byte word per 8x8 pixel block.
                let (step, unit) = if bytes == 0 { (8, 4) } else { (1, bytes * samples) };
                let mut seen = HashSet::new();
                for slice in [0, 3] {
                    for y in (0..th).step_by(step) {
                        for x in (0..tw).step_by(step) {
                            let o = ds.offset(index, x.into(), y, slice).unwrap();
                            assert_eq!(o % u64::from(unit), 0, "{ctx}");
                            assert!(seen.insert(o), "{ctx} ({x},{y}) slice {slice}");
                            if bytes == 0 {
                                assert_eq!(ds.offset(index, (x + 7).into(), y + 7, slice), Some(o));
                            }
                        }
                    }
                }
                assert!(ds.offset(index, 2048, 0, 0).is_none());
                assert!(ds.offset(index, 0, 0, 4).is_none());
            }
        }
    }
}

#[test]
fn samples_step_by_plane_and_reject_only_the_count() {
    // Measured from the supplied 26100 library: an HTILE plane repeats its
    // address for every sample below the count, depth steps by four bytes and
    // stencil by one, and only the sample count itself is out of range.
    let ds = depth(19, 64, 64, 1, 4, 0x0100_0002);
    assert_eq!(ds.samples(), 4);
    assert_eq!(ds.query_sample(0, 1), Some(0));
    assert_eq!(ds.query_sample(1, 1), Some(4));
    assert_eq!(ds.query_sample(2, 1), Some(1));
    assert!(ds.query_sample(0, 4).is_none());
    let ds = depth(19, 64, 64, 1, 4, 0x8130_0002);
    assert_eq!(ds.query_sample(0, 3), Some(12));
    assert_eq!(ds.query_sample(1, 3), Some(3));
    assert!(ds.query_sample(0, 4).is_none());
}

#[test]
fn color_metadata_plane_reports_its_tile_and_slice() {
    // Measured from the supplied 26100 library at 4096 x 4096 and at
    // 1024 x 513 with eight slices. The depth-compression plane (kind 2)
    // reports the metadata tile shape, one depth slice, swizzle 27 and one
    // sample; the color-mask plane (kind 1) reports only its per-slice size.
    for (format, width, height, slices, tile_width, tile_rows, kind, size, slice_bytes, mip_size) in [
        (1u32, 4096u64, 4096u32, 1u16, 512u32, 256u32, 2u8, 1048576u64, 1048576u64, 1048576u64),
        (28, 4096, 4096, 1, 1024, 512, 2, 262144, 262144, 262144),
        (61, 4096, 4096, 1, 2048, 1024, 2, 65536, 65536, 65536),
        (28, 4096, 4096, 1, 0, 0, 1, 131072, 131072, 131072),
        (2, 1024, 513, 8, 512, 256, 2, 393216, 49152, 49152),
        (28, 1024, 513, 8, 0, 0, 1, 65536, 8192, 65536),
    ] {
        let mut layout: Layout = unsafe { core::mem::zeroed() };
        layout.planes[0] = Plane::compute(&desc(format, width, height, slices, 1, TILE_4K)).expect("color plane");
        layout.plane_count = 1;
        layout.bytes = layout.planes[0].size;
        layout.append_color_metadata(kind);
        let metadata = layout.planes[1];
        assert_eq!(metadata.size, size, "size, format {format} kind {kind}");
        assert_eq!(metadata.slice_bytes, slice_bytes, "slice, format {format} kind {kind}");
        assert_eq!(metadata.mips[0].size, mip_size, "mip size, format {format} kind {kind}");
        if kind == 2 {
            assert_eq!(metadata.mips[0].pitch_elements, tile_width);
            assert_eq!(metadata.mips[0].padded_rows, tile_rows);
            assert_eq!(metadata.mips[0].padded_depth, 1);
            assert_eq!(metadata.mips[0].slices, 1);
            assert_eq!(metadata.mips[0].swizzle, 27);
            assert_eq!(metadata.mips[0].samples, 1);
        } else {
            assert_eq!(metadata.mips[0].swizzle, 0);
        }
    }
}

#[test]
fn msaa_color_samples_distinct() {
    for samples in [2u32, 4, 8] {
        let d = Desc { samples, flags: 0x100001, ..desc(28, 256, 256, 2, 1, 0) };
        let mut p = Plane::compute_64k_color(&d).unwrap();
        assert_eq!(p.color_samples(), samples);
        let (tw, th) = p.multisample_tile().unwrap();
        // One 64 KiB tile holds every sample of a tw x th RGBA8 block.
        assert_eq!(u64::from(tw * th) * 4 * u64::from(samples), 65536);
        assert_eq!(p.size, p.slice_bytes * 2);
        for v4 in [false, true] {
            if v4 {
                p.select_version_four();
            }
            let mut seen = HashSet::new();
            for layer in 0..2 {
                // The hardware swizzle uses the transposed tile shape.
                for y in 0..tw {
                    for x in 0..th {
                        for s in 0..samples {
                            let o = p.color_sample_offset(layer, x.into(), y, s).unwrap();
                            assert_eq!(o % 4, 0);
                            assert!(o < u64::from(layer + 1) * p.slice_bytes);
                            assert!(seen.insert(o), "x{samples} v4={v4} ({x},{y}) s{s}");
                        }
                    }
                }
            }
            assert_eq!(seen.len() as u64, 2 * 65536 / 4);
            assert!(p.color_sample_offset(0, 0, 0, samples).is_none());
            assert!(p.color_sample_offset(2, 0, 0, 0).is_none());
        }
    }
}

#[test]
fn sparse_64k_bc7_mip_chain_has_a_64k_size() {
    // Scarlett asks for this before the tile-heap assert's successor: a 2D
    // BC7 array, ten mips, layout 266 (0x10a).
    let d = Desc { flags: 0x300000, ..desc(98, 512, 512, 32, 10, 266) };
    let plane = Plane::compute_sparse_64k(&d).expect("layout 266 mip chain");
    assert_ne!(plane.size, 0);
    assert_ne!(plane.size, u64::MAX);
    assert_eq!(plane.alignment, 65536);
    assert_eq!(plane.size % 65536, 0);
}

#[test]
fn single_sample_color_has_no_msaa_tile() {
    let p = Plane::compute(&desc(28, 64, 64, 1, 1, TILE_4K)).unwrap();
    assert_eq!(p.color_samples(), 1);
    assert!(p.multisample_tile().is_none());
}

#[test]
fn a_render_target_in_the_4k_layout_keeps_its_color_plane_and_gains_a_mask() {
    // Measured with the 26100 library's `XGCreateTextureComputer`: the color
    // plane is the one without flags, and a single-mip target of at most 8-byte
    // elements gains a color mask at the next 8 KiB, which the resource's
    // alignment follows. Denying compression data, a mip chain or a 16-byte
    // element leaves the color plane alone.
    for (format, width, height, slices, mips, flags, bytes, alignment, planes) in [
        (28u32, 16u64, 16u32, 1u16, 1u16, 1u32, 16384u64, 8192u64, 2u32),
        (28, 100, 60, 1, 1, 5, 40960, 8192, 2),
        (28, 1920, 1080, 1, 1, 1, 8388608, 8192, 2),
        (61, 128, 128, 4, 1, 1, 98304, 8192, 2),
        (28, 16, 16, 1, 1, 0x30_0001, 4096, 4096, 1),
        (28, 256, 256, 1, 2, 1, 327680, 4096, 1),
        (2, 16, 16, 1, 1, 1, 4096, 4096, 1),
    ] {
        let target = Desc { flags, ..desc(format, width, height, slices, mips, TILE_4K) };
        let plane = Plane::compute(&target).expect("a 4 KiB render target is placed").into_abi();
        let plain = Plane::compute(&desc(format, width, height, slices, mips, TILE_4K)).expect("plain").into_abi();
        assert_eq!(bytes_of_plane(&plane), bytes_of_plane(&plain), "color plane, format {format} flags {flags:#x}");
        let mut layout: Layout = unsafe { core::mem::zeroed() };
        layout.bytes = plane.size;
        layout.alignment = plane.alignment;
        layout.plane_count = 1;
        let kind = color_metadata_kind(&target, 3, plane.element_bytes());
        layout.planes[0] = plane;
        if kind != 0 {
            layout.append_color_metadata(kind);
        }
        let case = format!("format {format} {width}x{height} {slices} slices {mips} mips flags {flags:#x}");
        assert_eq!((layout.bytes, layout.alignment, layout.plane_count), (bytes, alignment, planes), "{case}");
        if planes == 2 {
            assert_eq!(layout.planes[1].offset, layout.planes[0].size.next_multiple_of(8192), "{case}");
        }
    }
}

fn bytes_of_plane(plane: &Plane) -> Vec<u8> {
    // SAFETY: `Plane` is `repr(C)` plain data whose padding is explicit fields.
    unsafe { core::slice::from_raw_parts(core::ptr::from_ref(plane).cast::<u8>(), size_of::<Plane>()) }.to_vec()
}
