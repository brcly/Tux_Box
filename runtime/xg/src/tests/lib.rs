//! Host-side checks for the XG entry points' descriptor rules.
use super::textures::{texture_1d_plane, texture_2d_plane, texture_3d_plane};
use super::*;

fn desc_2d(pitch: u32) -> Texture2DDesc {
    Texture2DDesc {
        width: 512,
        height: 512,
        mips: 1,
        slices: 1,
        format: 28,
        samples: 1,
        quality: 0,
        usage: 3,
        bind_flags: 8,
        cpu_access: 0,
        misc_flags: 0,
        swizzle: 0,
        pitch,
    }
}

fn desc_1d(pitch: u32) -> Texture1DDesc {
    Texture1DDesc {
        width: 512,
        mips: 1,
        slices: 1,
        format: 28,
        usage: 3,
        bind_flags: 8,
        cpu_access: 0,
        misc_flags: 0,
        swizzle: 0,
        pitch,
    }
}

fn desc_3d(pitch: u32) -> Texture3DDesc {
    Texture3DDesc {
        width: 512,
        height: 512,
        depth: 8,
        mips: 1,
        format: 28,
        usage: 3,
        bind_flags: 8,
        cpu_access: 0,
        misc_flags: 0,
        swizzle: 0,
        pitch,
    }
}

#[test]
fn pitch_is_zero_or_at_least_the_width() {
    // Measured from the supplied Xbox XG library: a non-zero pitch below the
    // texture width is E_INVALIDARG, and any larger pitch is accepted and
    // ignored by the layout.
    for pitch in [0, 512, 513, 1024] {
        assert!(texture_2d_plane(&desc_2d(pitch)).is_ok(), "2D pitch {pitch}");
        assert!(texture_1d_plane(&desc_1d(pitch)).is_ok(), "1D pitch {pitch}");
        assert!(texture_3d_plane(&desc_3d(pitch)).is_ok(), "3D pitch {pitch}");
    }
    for pitch in [1, 255, 511] {
        assert_eq!(texture_2d_plane(&desc_2d(pitch)).err(), Some(E_INVALIDARG), "2D pitch {pitch}");
        assert_eq!(texture_1d_plane(&desc_1d(pitch)).err(), Some(E_INVALIDARG), "1D pitch {pitch}");
        assert_eq!(texture_3d_plane(&desc_3d(pitch)).err(), Some(E_INVALIDARG), "3D pitch {pitch}");
    }
}

#[test]
fn bgrx_64k_view_keeps_its_x_format_for_render_targets() {
    // Measured from the supplied 26100 Xbox XG library at 128 x 64, one mip.
    // In the 64 KiB placement (swizzle 27) formats 88 and 92 report hw 56 with
    // component word 0x32e, the variant carrying their stored alpha, when a
    // render or metadata flag from 0x100000 to 0x800000 is set, and hw 56 with
    // 0xf2e, the typed view 87, when it is not. Format 90 reports 87 either
    // way, and the 16-bit pair uses 93 or 91 at hw 130. A UAV flag does not
    // suppress the typed view for these formats: format 90 with flags 4 stays
    // on the 4 KiB path and reports hw 60 at swizzle 21.
    for (format, flags, hw, swizzle, channels) in [
        (88u32, 0x1u32, 56u32, 27u32, 0xf2eu32),
        (88, 0x5, 56, 27, 0xf2e),
        (88, 0xc00001, 56, 27, 0x32e),
        (88, 0xc00005, 56, 27, 0x32e),
        (88, 0x100005, 56, 27, 0x32e),
        (88, 0x200001, 56, 27, 0x32e),
        (88, 0x300001, 56, 27, 0x32e),
        (88, 0x300005, 56, 27, 0x32e),
        (90, 0x1, 56, 27, 0xf2e),
        (90, 0x100001, 56, 27, 0xf2e),
        (90, 0xc00001, 56, 27, 0xf2e),
        (90, 0x0, 60, 5, 0xf2e),
        (90, 0x4, 60, 21, 0xf2e),
        (92, 0x1, 56, 27, 0xf2e),
        (92, 0x100001, 56, 27, 0x32e),
        (92, 0xc00001, 56, 27, 0x32e),
        (92, 0x0, 60, 5, 0x32e),
        (92, 0x4, 60, 21, 0x32e),
        (93, 0x1, 130, 27, 0xf2e),
        (93, 0x100001, 130, 27, 0x32e),
        (93, 0xc00001, 130, 27, 0x32e),
        (93, 0x0, 130, 5, 0x32e),
        (93, 0x4, 130, 21, 0x32e),
    ] {
        let desc = Desc {
            dimension: 3,
            alignment: 0,
            width: 128,
            height: 64,
            slices: 1,
            mips: 1,
            format,
            samples: 1,
            quality: 0,
            layout: 0,
            flags,
        };
        let mut object = std::ptr::null_mut();
        assert_eq!(
            unsafe { crate::computer::create_inner(&desc, &mut object) },
            S_OK,
            "format {format} flags {flags:#x}"
        );
        let mut words = [0u32; 8];
        assert_eq!(unsafe { crate::descriptor::get(&*object, 0, &mut words) }, 0, "format {format} flags {flags:#x}");
        assert_eq!((words[1] >> 20) & 0x1ff, hw, "hw format, format {format} flags {flags:#x}");
        assert_eq!((words[3] >> 20) & 0xff, swizzle, "swizzle, format {format} flags {flags:#x}");
        assert_eq!(words[3] & 0xfff, channels, "components, format {format} flags {flags:#x}");
        assert_eq!(unsafe { crate::release(object) }, 0, "release, format {format} flags {flags:#x}");
    }
}

#[test]
fn uav_only_color_texture_moves_to_64k_past_one_bank() {
    // Measured from the supplied 26100 Xbox XG library. A UAV-only 2D color
    // texture (flag bit 4 set, bit 1 clear) keeps the 4 KiB swizzle while mip 0
    // fits in one 64 KiB bank and moves to the 64 KiB swizzle above it. The
    // boundary counts unpadded storage, so 65536 bytes stays on the 4 KiB path
    // and one more block moves. The same rule covers 1, 2, 4 and 16-byte
    // elements and 8 or 16-byte block-compressed elements, at one and four
    // mips; only mip 0 decides. A render flag keeps the 64 KiB swizzle below
    // one bank, and flags without either bit never leave the 4 KiB path.
    for (format, width, height, mips, flags, alignment) in [
        (61u32, 1024u64, 64u32, 1u16, 0x4u32, 4096u64),
        (61, 1088, 32, 1, 0x4, 4096),
        (61, 1088, 64, 1, 0x4, 65536),
        (56, 256, 128, 1, 0x4, 4096),
        (56, 257, 128, 1, 0x4, 65536),
        (28, 128, 128, 1, 0x4, 4096),
        (28, 128, 128, 4, 0x4, 4096),
        (28, 128, 160, 1, 0x4, 65536),
        (28, 128, 160, 4, 0x4, 65536),
        (28, 160, 128, 1, 0x300004, 65536),
        (1, 64, 64, 1, 0x4, 4096),
        (1, 64, 80, 1, 0x4, 65536),
        (71, 257, 129, 1, 0x4, 4096),
        (71, 512, 256, 1, 0x4, 4096),
        (71, 512, 288, 1, 0x4, 65536),
        (71, 4096, 4096, 4, 0x4, 65536),
        (77, 256, 256, 1, 0x4, 4096),
        (77, 260, 256, 1, 0x4, 65536),
        (28, 128, 64, 1, 0x1, 65536),
        (28, 4096, 4096, 1, 0x300000, 4096),
    ] {
        let desc = Desc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            slices: 1,
            mips,
            format,
            samples: 1,
            quality: 0,
            layout: 0,
            flags,
        };
        let case = format!("format {format} {width}x{height} mips {mips} flags {flags:#x}");
        let mut object = std::ptr::null_mut();
        assert_eq!(unsafe { crate::computer::create_inner(&desc, &mut object) }, S_OK, "{case}");
        let mut layout: Layout = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { crate::get_layout(&*object, &mut layout) }, S_OK, "{case}");
        assert_eq!(layout.alignment, alignment, "alignment, {case}");
        if alignment == 65536 {
            assert_eq!(layout.planes[0].image_extent().2, 27, "swizzle, {case}");
        }
        assert_eq!(unsafe { crate::release(object) }, 0, "release, {case}");
    }
}

#[test]
fn uav_only_shape_the_64k_profiles_cannot_hold_keeps_4k() {
    // The entry point only takes the 64 KiB placement when the profile accepts
    // the shape. A non-zero alignment or a mip chain the profile rejects keeps
    // the 4 KiB placement it had before the size rule.
    for (width, height, mips, alignment) in [(4096u64, 8u32, 1u16, 4096u64), (8192, 4, 2, 0)] {
        let desc = Desc {
            dimension: 3,
            alignment,
            width,
            height,
            slices: 1,
            mips,
            format: 28,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0x4,
        };
        let case = format!("{width}x{height} mips {mips} alignment {alignment}");
        let mut object = std::ptr::null_mut();
        assert_eq!(unsafe { crate::computer::create_inner(&desc, &mut object) }, S_OK, "{case}");
        let mut layout: Layout = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { crate::get_layout(&*object, &mut layout) }, S_OK, "{case}");
        assert_eq!(layout.alignment, 4096, "alignment, {case}");
        assert_eq!(unsafe { crate::release(object) }, 0, "release, {case}");
    }
}

#[test]
fn uav_4k_layout_uses_the_x_variant() {
    // Measured from the supplied 26100 library. A 4 KiB UAV plane reports
    // swizzle 21 on every active level, and its linear tile index rotates bank
    // bits 10, 8, 11 and 9. The shape is 4 x 4 tiles, so the sampled tiles are
    // 1, 2, 4 and 5.
    let desc = Desc {
        dimension: 3,
        alignment: 0,
        width: 128,
        height: 128,
        slices: 1,
        mips: 1,
        format: 28,
        samples: 1,
        quality: 0,
        layout: 0,
        flags: 0x4,
    };
    let mut object = std::ptr::null_mut();
    assert_eq!(unsafe { crate::computer::create_inner(&desc, &mut object) }, S_OK);
    let mut layout: Layout = unsafe { std::mem::zeroed() };
    assert_eq!(unsafe { crate::get_layout(&*object, &mut layout) }, S_OK);
    assert_eq!(layout.planes[0].image_extent().2, 21);
    for (x, y, expected) in [(0u64, 0u32, 0u64), (32, 0, 5120), (64, 0, 8448), (0, 32, 18432), (32, 32, 23552)] {
        let address = unsafe { crate::addressing::element_offset(&*object, 0, 0, x, y, 0, 0, std::ptr::null_mut()) };
        assert_eq!(address, expected, "address at ({x}, {y})");
    }
    assert_eq!(unsafe { crate::release(object) }, 0);

    // Three array slices: slice 2 rotates bank bit 11, so its base address adds
    // 0x800 on top of the slice stride.
    let desc = Desc { slices: 3, ..desc };
    let mut object = std::ptr::null_mut();
    assert_eq!(unsafe { crate::computer::create_inner(&desc, &mut object) }, S_OK);
    let address = unsafe { crate::addressing::element_offset(&*object, 0, 0, 0, 0, 2, 0, std::ptr::null_mut()) };
    assert_eq!(address, 2 * 65536 + 0x800);
    assert_eq!(unsafe { crate::release(object) }, 0);
}

#[test]
fn failed_address_query_leaves_the_bit_output_untouched() {
    // Measured from the supplied 26100 library: an invalid plane or sample
    // returns UINT64_MAX without writing the bit output, while a valid query
    // writes zero.
    let desc = Desc {
        dimension: 3,
        alignment: 0,
        width: 1024,
        height: 513,
        slices: 8,
        mips: 1,
        format: 2,
        samples: 1,
        quality: 0,
        layout: 0,
        flags: 0x1,
    };
    let mut object = std::ptr::null_mut();
    assert_eq!(unsafe { crate::computer::create_inner(&desc, &mut object) }, S_OK);
    for (plane, sample) in [(1u32, 0u32), (2, 0), (0, 1), (1, 1)] {
        let mut bit = 0xffff_ffffu32;
        let address = unsafe { crate::addressing::element_offset(&*object, plane, 0, 1, 5, 0, sample, &mut bit) };
        assert_eq!(address, u64::MAX, "plane {plane} sample {sample}");
        assert_eq!(bit, 0xffff_ffff, "bit, plane {plane} sample {sample}");
    }
    let mut bit = 0xffff_ffffu32;
    let address = unsafe { crate::addressing::element_offset(&*object, 0, 0, 1, 5, 0, 0, &mut bit) };
    assert_ne!(address, u64::MAX);
    assert_eq!(bit, 0);
    assert_eq!(unsafe { crate::release(object) }, 0);
}

#[test]
fn depth_swizzle_is_24_for_every_stencil_flag() {
    // The 26100 library returns 24 for every depth format and flag
    // combination the guests exercise, including the stencil formats.
    for format in [19u32, 20, 22, 44, 45, 47, 62, 118, 119, 120] {
        for (compressed, tiled) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
            let mut out = 0u32;
            let mode =
                unsafe { crate::swizzle::optimal_depth_swizzle(format, 37, 13, 1, 1, 4, compressed, tiled, &mut out) };
            assert_eq!(mode, 24, "format {format} flags {compressed}/{tiled}");
            assert_eq!(out, 24, "format {format} flags {compressed}/{tiled}");
        }
    }
}
