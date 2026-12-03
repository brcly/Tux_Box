//! The x64 texture address computer used by XGCreateTextureComputer.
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

// TuxBox runs on 64-bit hosts only, so a u64 converts to usize without loss
// (`usize::try_from(..).expect("64-bit usize")` cannot fail).
const _: () = assert!(usize::BITS == 64);

mod addressing;
mod computer;
mod swizzle;
mod textures;
use addressing::coordinates;
use addressing::element_offset;
use computer::allocate_computer;
use computer::create_inner;
use computer::log_rejected_desc;
use textures::texture_3d_plane;

mod copies;
mod dcc;
mod descriptor;
mod library;
mod tiling;

#[cfg(test)]
#[path = "tests/lib.rs"]
mod tests;

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};
use std::alloc::{Layout as Allocation, alloc};
use tuxbox_xg_layout::{DepthStencil, Desc, Layout, Plane, SwizzlePatternInfo, uav_64k};
use windows_sys::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, S_OK};

/// The layout computer object XG gives a title.
#[repr(C)]
pub struct Computer {
    methods: &'static Methods,
    refs: AtomicU32,
    version_four: bool,
    plane: Plane,
    dimension: u32,
    color_metadata: u8,
    flags: u32,
    depth_stencil: Option<DepthStencil>,
    image: descriptor::Image,
}

/// Buffer layout descriptor consumed by the Xbox XG library. This is the
/// 24-byte `XG_BUFFER_DESC` of the 26100 SDK.
#[repr(C)]
pub struct BufferDesc {
    byte_width: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access: u32,
    misc_flags: u32,
    structure_byte_stride: u32,
}

/// Tile dimensions of a tiled resource.
#[repr(C)]
pub struct TileShape {
    width: u32,
    height: u32,
    depth: u32,
}

fn has_stencil(format: u32) -> bool {
    matches!(format, 19 | 20 | 22 | 44 | 45 | 47 | 62 | 118 | 119 | 120)
}

/// Compute a buffer's linear allocation layout.
///
/// # Safety
/// Valid non-null pointers must refer to a readable descriptor and a writable,
/// disjoint `Layout`, respectively.
#[unsafe(export_name = "XGComputeBufferLayout")]
unsafe extern "system" fn compute_buffer_layout(desc: *const BufferDesc, out: *mut Layout) -> i32 {
    if desc.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null above; a readable descriptor per the contract.
    let desc = unsafe { &*desc };
    if desc.byte_width == 0
        || desc.bind_flags & 0xffff_f900 != 0
        || desc.misc_flags & 0xf385_6d0a != 0
        || (desc.misc_flags & 0x0400_0000 != 0 && desc.byte_width & 0xffff != 0)
    {
        return E_INVALIDARG;
    }
    // SAFETY: `out` was checked non-null and is a writable `Layout` (the contract); zeroing it first gives
    // every field a defined value.
    unsafe {
        out.write_bytes(0, 1);
        (*out).bytes = u64::from(desc.byte_width);
        (*out).alignment = if desc.misc_flags & 0x0c00_0000 != 0 { 65536 } else { 4 };
        (*out).mips = 1;
        (*out).dimension = 1;
    }
    S_OK
}

#[repr(C)]
struct Methods {
    add_ref: unsafe extern "system" fn(*mut Computer) -> u32,
    release: unsafe extern "system" fn(*mut Computer) -> u32,
    layout: unsafe extern "system" fn(&Computer, *mut Layout) -> i32,
    bytes: extern "system" fn(&Computer) -> u64,
    alignment: extern "system" fn(&Computer) -> u64,
    mip_offset: extern "system" fn(&Computer, u32, u32) -> u64,
    offset: unsafe extern "system" fn(&Computer, u32, u32, u64, u32, u32, u32, *mut u32) -> u64,
    coordinate:
        unsafe extern "system" fn(&Computer, u64, *mut u32, *mut u32, *mut u64, *mut u32, *mut u32, *mut u32) -> i32,
    copy_into: unsafe extern "system" fn(&Computer, *mut u8, u32, u32, *const u8, u32, u32) -> i32,
    copy_from: unsafe extern "system" fn(&Computer, *mut u8, u32, u32, u32, *const u8, u32, u32) -> i32,
    resource_tiling: unsafe extern "system" fn(
        &Computer,
        *mut u32,
        *mut tiling::PackedMips,
        *mut TileShape,
        *mut u32,
        u32,
        *mut tiling::SubresourceTiling,
    ) -> i32,
    image_descriptor: unsafe extern "system" fn(&Computer, u32, *mut [u32; 8]) -> i32,
    is_sparse: extern "system" fn(&Computer) -> u8,
    swizzle_pattern: unsafe extern "system" fn(&Computer, u32, *mut SwizzlePatternInfo) -> i32,
}

static METHODS: Methods = Methods {
    add_ref,
    release,
    layout: get_layout,
    bytes: resource_bytes,
    alignment: resource_alignment,
    mip_offset,
    offset: element_offset,
    coordinate: coordinates,
    copy_into: copies::into,
    copy_from: copies::from,
    resource_tiling: tiling::resource_tiling,
    image_descriptor: descriptor::get,
    is_sparse: tiling::is_sparse,
    swizzle_pattern,
};

/// # Safety
///
/// `this` must be a computer this library made, with a reference the caller
/// holds.
unsafe extern "system" fn add_ref(this: *mut Computer) -> u32 {
    // SAFETY: `this` is a computer this library allocated, alive while the caller holds a reference.
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

/// # Safety
///
/// As for `add_ref`; the caller gives up that reference.
unsafe extern "system" fn release(this: *mut Computer) -> u32 {
    // SAFETY: as above.
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) } - 1;
    if left == 0 {
        // The final owner reclaims the global allocation made by the factory.
        // SAFETY: the last reference is gone, so nothing else uses the object. `allocate_computer`
        // made it with the global allocator and `Layout::new::<Computer>()`, which is what
        // `Box::from_raw` frees with.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

extern "system" fn resource_bytes(this: &Computer) -> u64 {
    this.depth_stencil.map_or_else(|| this.plane.size.max(metadata_end(this)), DepthStencil::size)
}

/// Where the color metadata plane ends, or 0 without one.
fn metadata_end(this: &Computer) -> u64 {
    if this.color_metadata == 0 {
        return 0;
    }
    this.plane.color_metadata_offset(this.color_metadata) + this.plane.color_metadata_size(this.color_metadata)
}

extern "system" fn resource_alignment(this: &Computer) -> u64 {
    if this.depth_stencil.is_none() && this.color_metadata != 0 {
        return this.plane.alignment.max(this.plane.color_metadata_alignment(this.color_metadata));
    }
    this.plane.alignment
}

extern "system" fn mip_offset(this: &Computer, plane: u32, level: u32) -> u64 {
    if let Some(depth) = this.depth_stencil {
        return if level == 0 { depth.base(plane).unwrap_or(u64::MAX) } else { u64::MAX };
    }
    match plane {
        0 => this.plane.mip_offset(level).unwrap_or(u64::MAX),
        1 if this.color_metadata != 0 && level == 0 => this.plane.color_metadata_offset(this.color_metadata),
        _ => u64::MAX,
    }
}

/// # Safety
/// A non-null `out` points to a writable pattern record.
unsafe extern "system" fn swizzle_pattern(this: &Computer, plane: u32, out: *mut SwizzlePatternInfo) -> i32 {
    if out.is_null() || plane != 0 || this.depth_stencil.is_some() {
        return E_INVALIDARG;
    }
    let Some(info) = this.plane.swizzle_pattern_info(this.dimension) else {
        return E_NOTIMPL;
    };
    // SAFETY: `out` was checked non-null and is the caller's writable output.
    unsafe { out.write(info) };
    S_OK
}

/// # Safety
///
/// `out` must be null or a writable `Layout`, disjoint from `this`.
unsafe extern "system" fn get_layout(this: &Computer, out: *mut Layout) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // The guest supplies one complete layout. Inactive planes and reserved
    // fields have a defined zero representation, irrespective of prior contents.
    // SAFETY: `out` was checked non-null and is the caller's layout, disjoint from `this`, as
    // `write_texture_layout` requires.
    unsafe { write_texture_layout(out, this.plane, this.dimension) };
    if let Some(depth) = this.depth_stencil {
        // SAFETY: as above; no other reference to `*out` exists while this one is used.
        depth.write_planes(unsafe { &mut *out });
    } else if this.color_metadata != 0 {
        // SAFETY: as above.
        unsafe { (*out).append_color_metadata(this.color_metadata) };
    }
    S_OK
}

/// # Safety
/// `out` points to a writable `Layout` disjoint from `plane`.
unsafe fn write_texture_layout(out: *mut Layout, plane: Plane, dimension: u32) {
    // SAFETY: `out` is a writable `Layout` disjoint from `plane` (the contract); it is zeroed before any
    // field is written.
    unsafe {
        out.write_bytes(0, 1);
        let plane = plane.into_abi();
        (*out).bytes = plane.size;
        (*out).alignment = plane.alignment;
        (*out).mips = plane.mip_count();
        (*out).plane_count = 1;
        (*out).planes[0] = plane;
        (*out).dimension = dimension;
    }
}

/// Xbox-specific 2D texture descriptor, distinct from a D3D12 resource desc.
#[repr(C)]
pub struct Texture2DDesc {
    width: u32,
    height: u32,
    mips: u32,
    slices: u32,
    format: u32,
    samples: u32,
    quality: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access: u32,
    misc_flags: u32,
    swizzle: u32,
    pitch: u32,
}

/// Xbox-specific 1D texture descriptor. It differs from the D3D12 descriptor.
#[repr(C)]
pub struct Texture1DDesc {
    width: u32,
    mips: u32,
    slices: u32,
    format: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access: u32,
    misc_flags: u32,
    swizzle: u32,
    pitch: u32,
}

/// Xbox-specific 3D texture descriptor.
#[repr(C)]
pub struct Texture3DDesc {
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    format: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access: u32,
    misc_flags: u32,
    swizzle: u32,
    pitch: u32,
}

/// Returns an owned texture computer for a supported texture descriptor.
///
/// # Safety
/// Non-null inputs must describe a readable x64 resource descriptor and a
/// disjoint writable output pointer. Release the returned object through slot 1.
#[unsafe(export_name = "XGCreateTextureComputer")]
unsafe extern "system" fn create(desc: *const Desc, out: *mut *mut Computer) -> i32 {
    let _guard = library::Guard::acquire();
    // SAFETY: the caller's pointers, under the contract `create_inner` shares with this function.
    let result = unsafe { create_inner(desc, out) };
    if result < 0
        // SAFETY: `desc` is null or readable (the contract).
        && let Some(desc) = unsafe { desc.as_ref() }
    {
        log_rejected_desc(result, desc);
    }
    result
}

/// Report the optional BVH computer as unavailable until its GPU kernels are supported.
///
/// # Safety
/// A nonnull output must point to a writable interface pointer.
#[unsafe(export_name = "XGCreateBVHComputer2")]
pub unsafe extern "system" fn create_bvh_computer(
    device: *mut core::ffi::c_void,
    out: *mut *mut core::ffi::c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` was checked non-null and is writable.
    unsafe { out.write(core::ptr::null_mut()) };
    if device.is_null() { E_INVALIDARG } else { E_NOTIMPL }
}

/// The CPU BVH computer is not implemented either; clear the output and
/// report the same unavailable status as the device form.
///
/// # Safety
/// A nonnull output must point to a writable interface pointer.
#[unsafe(export_name = "XGCreateBVHComputer")]
pub unsafe extern "system" fn create_bvh_computer_cpu(out: *mut *mut core::ffi::c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: as above.
    unsafe { out.write(core::ptr::null_mut()) };
    E_NOTIMPL
}

/// A surface decode is a DCC operation this provider does not implement.
///
/// # Safety
/// The pointers are only inspected for null; no guest memory is read or written.
#[unsafe(export_name = "XGDecodeDCCSurface")]
unsafe extern "system" fn decode_dcc_surface(
    _count: u32,
    _blocks: u32,
    _format: u32,
    _swizzle: u32,
    _options: *const u32,
    _offset: u64,
    _size: u64,
    _source: *const c_void,
    _keys: *const c_void,
    _dest: *mut c_void,
) -> i32 {
    E_NOTIMPL
}

/// DirectStorage texture shuffling is not implemented.
///
/// # Safety
/// The pointers are only inspected for null; no guest memory is read or written.
#[unsafe(export_name = "XGShuffleTextureBufferForDirectStorage")]
unsafe extern "system" fn shuffle_texture_buffer(
    _source: *const c_void,
    _dest: *mut c_void,
    _size: usize,
    _format: u32,
    _mode: *mut u32,
) -> i32 {
    E_NOTIMPL
}

/// Descriptor validation is not implemented.
///
/// # Safety
/// The descriptor pointer is only inspected for null.
#[unsafe(export_name = "XGValidateDescriptor")]
unsafe extern "system" fn validate_descriptor(_count: u32, _descriptor: *const u32, _flags: u32) -> i32 {
    E_NOTIMPL
}
