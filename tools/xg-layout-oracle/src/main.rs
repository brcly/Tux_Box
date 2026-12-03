//! Compare `tuxbox-xg-layout` with the console's own layout calculators.
//!
//! TuxBox reimplements the XG layout API; the console's implementation is
//! supplied separately as `xg_xs.dll` and is only ever called from this
//! comparison harness. Nothing of it is included here, and no provider loads it.
//!
//! Point `TUXBOX_XG_DLL_DIR` at a directory holding that file and run the
//! executable under Wine:
//!
//! ```sh
//! TUXBOX_XG_DLL_DIR=/path/to/dlls wine tuxbox-xg-layout-oracle.exe
//! ```
//!
//! Without the variable the program reports a skip and exits 0, so a checkout
//! without the DLL still passes. With it, every case runs through both
//! implementations and the resulting `XG_RESOURCE_LAYOUT` bytes are compared.
//! A mismatch exits 1 and names the first differing byte.
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
#![cfg_attr(
    not(test),
    deny(
        clippy::undocumented_unsafe_blocks,
        clippy::unwrap_used,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_lossless
    )
)]

use std::env;
use std::ffi::c_void;
use std::mem::size_of;
use std::path::PathBuf;
use std::process::ExitCode;
use tuxbox_xg_layout::{DepthStencil, Desc, Layout, Plane, color_metadata_kind};

/// `XG_TEXTURE_LAYOUT_SWIZZLE_MODE_LINEAR`, the extension layout for a linear resource.
const LINEAR: u32 = 0x100;
/// `XG_TEXTURE_LAYOUT_SWIZZLE_MODE_256B_S`, the first microtile layout.
const TILE_256B_S: u32 = 0x101;
/// `XG_TEXTURE_LAYOUT_SWIZZLE_MODE_256B_D`.
const TILE_256B_D: u32 = 0x102;
/// `XG_TEXTURE_LAYOUT_SWIZZLE_MODE_4KB_S`, the tiled layout these textures use.
const TILE_4K_S: u32 = 0x105;
const E_NOTIMPL: i32 = 0x8000_4001u32.cast_signed();

/// Offset of `XG_RESOURCE_LAYOUT.Plane[0]` and the size of one plane.
const PLANE_OFFSET: usize = 0x18;
const PLANE_BYTES: usize = 0x6c8;
/// `XG_RESOURCE_LAYOUT` for a resource with at most four planes.
const LAYOUT_BYTES: usize = 0x1b40;

/// `XG_TEXTURE2D_DESC`: the fields `XGComputeTexture2DLayout` reads.
#[repr(C)]
struct Texture2DDesc {
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
    swizzle_mode: u32,
    pitch: u32,
}

/// `XG_TEXTURE3D_DESC`: the fields `XGComputeTexture3DLayout` reads.
#[repr(C)]
struct Texture3DDesc {
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    format: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
    swizzle_mode: u32,
    pitch: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn GetLastError() -> u32;
}

/// `XG_TEXTURE_LAYOUT` to `XG_SWIZZLE_MODE`, as the extension layouts encode it.
fn swizzle_mode(layout: u32) -> u32 {
    layout & 0x1f
}

type Compute2D = unsafe extern "C" fn(*const Texture2DDesc, *mut u8) -> i32;
/// `XGCreateTextureComputer`, the D3D12-style entry, which takes an `XG_RESOURCE_DESC`.
type CreateComputer = unsafe extern "C" fn(*const Desc, *mut *mut Computer) -> i32;

/// An `XGTextureAddressComputer`: AddRef, Release, then GetResourceLayout.
#[repr(C)]
struct Computer {
    vtable: *const [unsafe extern "C" fn(); 3],
}
type Release = unsafe extern "C" fn(*mut Computer) -> u32;
type GetLayout = unsafe extern "C" fn(*mut Computer, *mut u8) -> i32;

/// The whole layout `XGCreateTextureComputer` gives a D3D12 description.
fn console_layout(create: CreateComputer, desc: &Desc) -> Result<[u8; LAYOUT_BYTES], i32> {
    let mut computer = std::ptr::null_mut();
    // SAFETY: `desc` is an `XG_RESOURCE_DESC` (same layout, asserted in the crate), and
    // `computer` a writable output.
    let status = unsafe { create(desc, &mut computer) };
    if status < 0 || computer.is_null() {
        return Err(status);
    }
    let mut layout = [0u8; LAYOUT_BYTES];
    // SAFETY: a live computer, whose vtable starts AddRef, Release, GetResourceLayout; the
    // layout buffer has `LAYOUT_BYTES`, and the object is released once.
    unsafe {
        let slots = *(*computer).vtable;
        let status = std::mem::transmute::<unsafe extern "C" fn(), GetLayout>(slots[2])(computer, layout.as_mut_ptr());
        std::mem::transmute::<unsafe extern "C" fn(), Release>(slots[1])(computer);
        if status < 0 {
            return Err(status);
        }
    }
    Ok(layout)
}

/// Our whole layout for a 2D description: the color plane and any metadata XG appends.
fn our_layout(desc: &Desc) -> Result<Layout, i32> {
    let plane = Plane::compute(desc)?.into_abi();
    // SAFETY: `Layout` is plain data for which all zeroes is the empty layout.
    let mut layout: Layout = unsafe { std::mem::zeroed() };
    layout.bytes = plane.size;
    layout.alignment = plane.alignment;
    layout.mips = plane.mip_count();
    layout.plane_count = 1;
    layout.dimension = 3;
    let kind = color_metadata_kind(desc, 3, plane.element_bytes());
    layout.planes[0] = plane;
    if kind != 0 {
        layout.append_color_metadata(kind);
    }
    Ok(layout)
}

/// Render targets and other flagged 2D textures, whole layouts compared with the console's.
fn run_resources(create: CreateComputer, totals: &mut Totals) {
    for (format, name) in
        [(28u32, "rgba8"), (87, "bgra8"), (24, "rgb10a2"), (10, "rgba16f"), (34, "rg16f"), (2, "rgba32f"), (61, "r8")]
    {
        for (w, h, mips, slices) in [
            (16u64, 16u32, 1u16, 1u16),
            (100, 60, 1, 1),
            (1920, 1080, 1, 1),
            (2048, 1100, 1, 1),
            (256, 256, 2, 1),
            (128, 128, 1, 4),
        ] {
            for flags in [0u32, 1, 4, 5, 0x0010_0001, 0x0020_0001, 0x0030_0001, 0x0030_0005] {
                let case = Desc { flags, ..desc(format, w, h, mips, slices) };
                let name = format!("{name} {w}x{h} {mips}m {slices}s {flags:#x}");
                let (theirs, ours) = (console_layout(create, &case), our_layout(&case));
                match (theirs, ours) {
                    (Ok(theirs), Ok(ours)) => {
                        // SAFETY: `Layout` is `repr(C)` plain data of `LAYOUT_BYTES`, asserted in the crate.
                        let mine = unsafe { std::slice::from_raw_parts((&raw const ours).cast::<u8>(), LAYOUT_BYTES) };
                        match mine.iter().zip(theirs.iter()).position(|(a, b)| a != b) {
                            None => totals.matched += 1,
                            Some(at) => {
                                let place = if at < PLANE_OFFSET {
                                    "header".to_string()
                                } else {
                                    format!(
                                        "plane {} byte 0x{:03X}",
                                        (at - PLANE_OFFSET) / PLANE_BYTES,
                                        (at - PLANE_OFFSET) % PLANE_BYTES
                                    )
                                };
                                println!(
                                    "{name:<34} MISMATCH layout {place}: ours {:02x?} console {:02x?}",
                                    &mine[at..(at + 8).min(LAYOUT_BYTES)],
                                    &theirs[at..(at + 8).min(LAYOUT_BYTES)]
                                );
                                totals.mismatched += 1;
                            }
                        }
                    }
                    (Err(theirs), Err(ours)) => {
                        println!(
                            "{name:<34} both decline: ours 0x{:08X}, console 0x{:08X}",
                            ours.cast_unsigned(),
                            theirs.cast_unsigned()
                        );
                        totals.unsupported += 1;
                    }
                    (Ok(_), Err(ours)) => {
                        println!(
                            "{name:<34} unsupported by us (0x{:08X}), console computed a layout",
                            ours.cast_unsigned()
                        );
                        totals.unsupported += 1;
                    }
                    (Err(theirs), Ok(_)) => {
                        println!("{name:<34} console rejected 0x{:08X}, ours placed it", theirs.cast_unsigned());
                        totals.rejected += 1;
                    }
                }
            }
        }
    }
}
type Compute3D = unsafe extern "C" fn(*const Texture3DDesc, *mut u8) -> i32;

/// Which calculator places the descriptor on our side.
#[derive(Clone, Copy)]
enum Ours {
    Compute,
    /// Same calculator, but the descriptor names a staging resource.
    ComputeStaging,
    Microtile,
    Sparse64k,
    Depth,
    Volume4k,
    VolumeLinear,
}

impl Ours {
    fn place(self, desc: &Desc) -> Result<Plane, i32> {
        match self {
            Self::Compute | Self::ComputeStaging => Plane::compute(desc),
            Self::Microtile => Plane::compute_microtile(desc),
            Self::Sparse64k => Plane::compute_sparse_64k(desc),
            Self::Depth => Err(E_NOTIMPL),
            Self::Volume4k => Plane::compute_4k_volume(desc),
            Self::VolumeLinear => Plane::compute_linear_volume(desc),
        }
    }

    fn volume(self) -> bool {
        matches!(self, Self::Volume4k | Self::VolumeLinear)
    }
}

fn bytes_of(value: &Plane) -> &[u8] {
    // SAFETY: `Plane` is `repr(C)` with explicit padding fields and an asserted size, so
    // every one of its bytes is initialised; the slice borrows it for its lifetime.
    unsafe { std::slice::from_raw_parts((value as *const Plane).cast::<u8>(), size_of::<Plane>()) }
}

const fn desc(format: u32, width: u64, height: u32, mips: u16, slices: u16) -> Desc {
    Desc {
        dimension: 3, // XG_RESOURCE_DIMENSION_TEXTURE2D
        alignment: 0,
        width,
        height,
        slices,
        mips,
        format,
        samples: 1,
        quality: 0,
        layout: TILE_4K_S,
        flags: 0,
    }
}

fn cases() -> Vec<(String, Desc, Ours)> {
    let base = vec![
        ("rgba8 1x1 1mip", desc(28, 1, 1, 1, 1), Ours::Compute),
        ("rgba8 17x33 1mip", desc(28, 17, 33, 1, 1), Ours::Compute),
        ("rgba8 1920x1080 1mip", desc(28, 1920, 1080, 1, 1), Ours::Compute),
        ("rgba8 1920x1080 11mips", desc(28, 1920, 1080, 11, 1), Ours::Compute),
        ("rgba8 256x256 9mips", desc(28, 256, 256, 9, 1), Ours::Compute),
        ("rgba8 64x64 7mips", desc(28, 64, 64, 7, 1), Ours::Compute),
        ("rgba32f 1024x1024 1mip", desc(2, 1024, 1024, 1, 1), Ours::Compute),
        ("rgba16f 1024x1024 11mips", desc(10, 1024, 1024, 11, 1), Ours::Compute),
        ("rg16f 512x512 10mips", desc(34, 512, 512, 10, 1), Ours::Compute),
        ("r8 512x512 10mips", desc(61, 512, 512, 10, 1), Ours::Compute),
        ("r8 4096x4096 13mips", desc(61, 4096, 4096, 13, 1), Ours::Compute),
        ("bc1 2048x2048 12mips", desc(71, 2048, 2048, 12, 1), Ours::Compute),
        ("bc1 4x4 1mip", desc(71, 4, 4, 1, 1), Ours::Compute),
        ("bc4 256x256 6mips", desc(80, 256, 256, 6, 1), Ours::Compute),
        ("bc3 1024x1024 11mips", desc(77, 1024, 1024, 11, 1), Ours::Compute),
        ("bc5 1024x512 11mips", desc(83, 1024, 512, 11, 1), Ours::Compute),
        ("bc7 4096x4096 1mip", desc(98, 4096, 4096, 1, 1), Ours::Compute),
        ("bc7 2048x2048 12mips", desc(98, 2048, 2048, 12, 1), Ours::Compute),
        ("bc1 512x512 10mips 6 slices", desc(71, 512, 512, 10, 6), Ours::Compute),
        ("rgba8 1024x1024 11mips 8 slices", desc(28, 1024, 1024, 11, 8), Ours::Compute),
    ];
    let mut out: Vec<(String, Desc, Ours)> =
        base.into_iter().map(|(name, desc, ours)| (name.to_string(), desc, ours)).collect();
    // A linear copy of the same resources, as a render target or readback uses.
    let mut linear = Vec::new();
    for (name, case, ours) in &out {
        let mut case = *case;
        case.layout = LINEAR;
        case.alignment = 256;
        linear.push((name.clone(), case, *ours));
    }
    out.extend(linear);

    // The same linear block-compressed textures as a staging resource, which is
    // the combination a readback uses. The subset the 2D differential covers
    // uses staging for every linear format.
    let mut staging = Vec::new();
    for (name, case, _) in out.iter().take(20) {
        if matches!(case.format, 70..=84 | 94..=99) {
            let mut case = *case;
            case.layout = LINEAR;
            case.alignment = 256;
            staging.push((format!("{name} staging"), case, Ours::ComputeStaging));
        }
    }
    out.extend(staging);

    // Microtiled planes: the 256-byte swizzles, as small render targets use.
    let mut microtile = Vec::new();
    for (format, name) in [(28u32, "rgba8"), (10, "rgba16f"), (71, "bc1"), (98, "bc7")] {
        for (w, h, mips) in [(256u64, 256u32, 1u16), (1024, 1024, 1), (512, 512, 10)] {
            for layout in [TILE_256B_S, TILE_256B_D] {
                let mut case = desc(format, w, h, mips, 1);
                case.layout = layout;
                case.alignment = 256;
                microtile.push((format!("{name} {w}x{h} {mips} mips {layout:#x}"), case, Ours::Microtile));
            }
        }
    }
    out.extend(microtile);

    // Volumes: linear and 4 KiB swizzled.
    let mut volumes = Vec::new();
    for (format, name) in [(28u32, "rgba8"), (61, "r8"), (71, "bc1")] {
        for (w, h, d, mips) in [(256u64, 256u32, 64u16, 1u16), (256, 256, 64, 9), (64, 64, 8, 7), (512, 512, 32, 1)] {
            for (layout, ours, label) in [(TILE_4K_S, Ours::Volume4k, "4k"), (LINEAR, Ours::VolumeLinear, "linear")] {
                let mut case = desc(format, w, h, mips, d);
                case.layout = layout;
                case.alignment = if layout == LINEAR { 256 } else { 0 };
                volumes.push((format!("{name} {w}x{h}x{d} {mips} mips {label}"), case, ours));
            }
        }
    }
    out.extend(volumes);

    // Sparse 64 KiB layouts, the packed image family.
    let mut sparse = Vec::new();
    for (format, name) in [(28u32, "rgba8"), (71, "bc1"), (98, "bc7")] {
        for (layout, mips) in [(265u32, 1u16), (266, 10), (273, 1), (274, 1)] {
            for (w, h, slices) in [(512u64, 512u32, 1u16), (1024, 512, 8)] {
                let mut case = desc(format, w, h, mips, slices);
                case.layout = layout;
                case.flags = 0x0030_0000;
                sparse.push((format!("{name} {w}x{h} {slices} {layout:#x}"), case, Ours::Sparse64k));
            }
        }
    }
    out.extend(sparse);

    // Depth-stencil surfaces: one HTile plane plus one or two data planes.
    let mut depth = Vec::new();
    for (format, name) in [(40u32, "d32"), (45, "d24s8"), (55, "d16"), (20, "d32s8")] {
        for (w, h, slices) in [(1920u64, 1080u32, 1u16), (256, 256, 1), (512, 512, 4)] {
            let mut case = desc(format, w, h, 1, slices);
            case.layout = 0;
            case.flags = 0x0100_0002;
            depth.push((format!("{name} {w}x{h} {slices}"), case, Ours::Depth));
        }
    }
    out.extend(depth);

    out
}

struct Totals {
    matched: usize,
    mismatched: usize,
    unsupported: usize,
    rejected: usize,
}

fn run_depth(name: &str, desc: &Desc, compute2d: Compute2D, totals: &mut Totals) {
    let request = Texture2DDesc {
        width: u32::try_from(desc.width).expect("the oracle's widths are at most 16384"),
        height: desc.height,
        mip_levels: 1,
        array_size: u32::from(desc.slices),
        format: desc.format,
        sample_count: desc.samples,
        sample_quality: 0,
        usage: 0,
        bind_flags: 0x40,
        cpu_access_flags: 0,
        misc_flags: 0,
        swizzle_mode: 0x18,
        pitch: 0,
    };
    let mut theirs = [0u8; LAYOUT_BYTES];
    // SAFETY: the console's calculator reads one `Texture2DDesc` and writes a layout, for
    // which `theirs` has `LAYOUT_BYTES`, the layout's size.
    let status = unsafe { compute2d(&request, theirs.as_mut_ptr()) };
    let depth = match DepthStencil::compute(desc) {
        Ok(depth) => depth,
        Err(code) => {
            if status == code {
                totals.matched += 1;
            } else if status == 0 {
                println!("{name:<34} unsupported by us, console computed a layout");
                totals.unsupported += 1;
            } else {
                println!(
                    "{name:<34} ours rejected 0x{:08X}, console 0x{:08X}",
                    code.cast_unsigned(),
                    status.cast_unsigned()
                );
                totals.mismatched += 1;
            }
            return;
        }
    };
    if status < 0 {
        println!("{name:<34} console rejected 0x{:08X}, ours produced {} bytes", status.cast_unsigned(), depth.size());
        totals.rejected += 1;
        return;
    }
    let total_size = u64::from_le_bytes(theirs[0..8].try_into().expect("a 8-byte range"));
    let planes = u32::from_le_bytes(theirs[20..24].try_into().expect("a 4-byte range"));
    let index = depth.depth_index() as usize;
    let mut diffs = Vec::new();
    if total_size != depth.size() {
        diffs.push(format!("size ours {} console {total_size}", depth.size()));
    }
    if planes < 1 + u32::try_from(index).expect("a plane index") {
        diffs.push(format!("planes console {planes}"));
    }
    let data = depth.data_plane(false);
    let start = PLANE_OFFSET + index * PLANE_BYTES;
    let their_data = &theirs[start..start + PLANE_BYTES];
    if let Some(offset) = bytes_of(&data).iter().zip(their_data.iter()).position(|(a, b)| a != b) {
        diffs.push(format!(
            "data plane byte 0x{offset:03X} ours {:02x?} console {:02x?}",
            &bytes_of(&data)[offset..(offset + 8).min(PLANE_BYTES)],
            &their_data[offset..(offset + 8).min(PLANE_BYTES)]
        ));
    }
    let their_htile =
        u64::from_le_bytes(theirs[PLANE_OFFSET + 8..PLANE_OFFSET + 16].try_into().expect("a 8-byte range"));
    if their_htile != 0 && their_htile != depth.htile_bytes() {
        diffs.push(format!("htile ours {} console {their_htile}", depth.htile_bytes()));
    }
    if diffs.is_empty() {
        totals.matched += 1;
    } else {
        totals.mismatched += 1;
        println!("{name:<34} MISMATCH {}", diffs.join("; "));
    }
}

fn run(name: &str, desc: &Desc, ours: Ours, compute2d: Compute2D, compute3d: Compute3D, totals: &mut Totals) {
    if matches!(ours, Ours::Depth) {
        return run_depth(name, desc, compute2d, totals);
    }
    let mut theirs = [0u8; LAYOUT_BYTES];
    let status = if ours.volume() {
        let request = Texture3DDesc {
            width: u32::try_from(desc.width).expect("the oracle's widths are at most 16384"),
            height: desc.height,
            depth: u32::from(desc.slices),
            mip_levels: u32::from(desc.mips),
            format: desc.format,
            usage: 0,
            bind_flags: 0,
            cpu_access_flags: 0,
            misc_flags: 0,
            swizzle_mode: swizzle_mode(desc.layout),
            pitch: 0,
        };
        // SAFETY: as for the 2D call, with a `Texture3DDesc`.
        unsafe { compute3d(&request, theirs.as_mut_ptr()) }
    } else {
        let request = Texture2DDesc {
            width: u32::try_from(desc.width).expect("the oracle's widths are at most 16384"),
            height: desc.height,
            mip_levels: u32::from(desc.mips),
            array_size: u32::from(desc.slices),
            format: desc.format,
            sample_count: 1,
            sample_quality: 0,
            usage: if matches!(ours, Ours::ComputeStaging) { 3 } else { 0 },
            bind_flags: 0,
            cpu_access_flags: 0,
            misc_flags: 0,
            swizzle_mode: swizzle_mode(desc.layout),
            pitch: 0,
        };
        // SAFETY: as above.
        unsafe { compute2d(&request, theirs.as_mut_ptr()) }
    };

    let plane = match ours.place(desc) {
        Ok(plane) => plane.into_abi(),
        Err(code) if code == E_NOTIMPL => {
            if status != 0 {
                println!("{name:<34} both decline, console 0x{:08X}", status.cast_unsigned());
                totals.unsupported += 1;
            } else {
                println!("{name:<34} unsupported by us, console computed a layout");
                totals.unsupported += 1;
            }
            return;
        }
        Err(code) if status == code => {
            totals.matched += 1;
            return;
        }
        Err(code) => {
            println!(
                "{name:<34} ours rejected 0x{:08X}, console 0x{:08X}",
                code.cast_unsigned(),
                status.cast_unsigned()
            );
            totals.mismatched += 1;
            return;
        }
    };
    if status < 0 {
        println!("{name:<34} console rejected 0x{:08X}, ours produced {} bytes", status.cast_unsigned(), plane.size);
        totals.rejected += 1;
        return;
    }

    let diffs = differences(&theirs, &plane);
    if diffs.is_empty() {
        totals.matched += 1;
    } else {
        totals.mismatched += 1;
        println!("{name:<34} MISMATCH {}", diffs.join("; "));
    }
}

/// How the console's layout differs from one of our planes, field by field.
fn differences(theirs: &[u8; LAYOUT_BYTES], plane: &Plane) -> Vec<String> {
    // Totals: SizeBytes, BaseAlignmentBytes, MipLevels, Planes.
    let total_size = u64::from_le_bytes(theirs[0..8].try_into().expect("a 8-byte range"));
    let total_align = u64::from_le_bytes(theirs[8..16].try_into().expect("a 8-byte range"));
    let levels = u32::from_le_bytes(theirs[16..20].try_into().expect("a 4-byte range"));
    let planes = u32::from_le_bytes(theirs[20..24].try_into().expect("a 4-byte range"));
    let mut diffs = Vec::new();
    if total_size != plane.size {
        diffs.push(format!("size ours {} console {total_size}", plane.size));
    }
    if total_align != plane.alignment {
        diffs.push(format!("alignment ours {} console {total_align}", plane.alignment));
    }
    if levels != plane.mip_count() {
        diffs.push(format!("mips ours {} console {levels}", plane.mip_count()));
    }
    if planes != 1 {
        diffs.push(format!("planes console {planes}"));
    }
    let mine = bytes_of(plane);
    let their_plane = &theirs[PLANE_OFFSET..PLANE_OFFSET + PLANE_BYTES];
    if let Some(offset) = mine.iter().zip(their_plane.iter()).position(|(a, b)| a != b) {
        diffs.push(format!(
            "plane byte 0x{offset:03X} ours {:02x?} console {:02x?}",
            &mine[offset..(offset + 8).min(mine.len())],
            &their_plane[offset..(offset + 8).min(their_plane.len())]
        ));
    }
    diffs
}

fn main() -> ExitCode {
    let dir = match env::var_os("TUXBOX_XG_DLL_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => {
            println!("skipped: set TUXBOX_XG_DLL_DIR to a directory holding xg_xs.dll");
            return ExitCode::SUCCESS;
        }
    };
    let path = dir.join("xg_xs.dll");
    let mut name = path.to_string_lossy().into_owned().into_bytes();
    name.push(0);
    // SAFETY: `name` is NUL-terminated (pushed above). Loading runs the library's
    // initialisation, which is the point: it's the console's own XG library.
    let module = unsafe { LoadLibraryA(name.as_ptr()) };
    if module.is_null() {
        println!(
            "skipped: cannot load {} (error {})",
            path.display(),
            // SAFETY: reads this thread's last error; no arguments.
            unsafe { GetLastError() }
        );
        return ExitCode::SUCCESS;
    }
    // SAFETY: `module` is a loaded library; a missing export comes back null.
    let found = |name: &core::ffi::CStr| unsafe { GetProcAddress(module, name.as_ptr().cast()) };
    let (address2d, address3d) = (found(c"XGComputeTexture2DLayout"), found(c"XGComputeTexture3DLayout"));
    if address2d.is_null() || address3d.is_null() {
        println!("skipped: {} does not export the XG layout calculators", path.display());
        return ExitCode::SUCCESS;
    }
    // SAFETY: both addresses are non-null exports with the signatures `Compute2D` and `Compute3D` declare.
    let (compute2d, compute3d) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Compute2D>(address2d),
            std::mem::transmute::<*mut c_void, Compute3D>(address3d),
        )
    };

    let mut totals = Totals { matched: 0, mismatched: 0, unsupported: 0, rejected: 0 };
    for (name, desc, ours) in cases() {
        run(&name, &desc, ours, compute2d, compute3d, &mut totals);
    }
    let create = found(c"XGCreateTextureComputer");
    if create.is_null() {
        println!("skipped whole layouts: {} does not export XGCreateTextureComputer", path.display());
    } else {
        // SAFETY: a non-null export with the signature `CreateComputer` declares.
        run_resources(unsafe { std::mem::transmute::<*mut c_void, CreateComputer>(create) }, &mut totals);
    }

    println!(
        "summary: {} match, {} mismatch, {} unsupported by us, {} rejected by the console",
        totals.matched, totals.mismatched, totals.unsupported, totals.rejected
    );
    if totals.mismatched == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
