//! Send Xbox BVH builds to the host DXR driver via the guest D3D12 interface.
//! Hardware acceleration structures must be built for the GPU that traverses them.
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
use core::ffi::c_void;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HRESULT, IUnknown, Interface};

type Object = *mut c_void;
type Build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC;
type Post = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC;
type Inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS;
type Sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO;

#[repr(C)]
struct Builder {
    device: Option<IUnknown>,
    morton64: bool,
    reserved: [u8; 15],
}
#[repr(C)]
struct Entry {
    build: Build,
    extra: [u64; 4],
}
const _: () = assert!(size_of::<Builder>() == 24 && size_of::<Entry>() == 80);

// BuildRaytracingAccelerationStructure and CopyRaytracingAccelerationStructure
// in the Series X|S command-list table, which this library's callers use.
const BUILD_SLOT: usize = 119;
const COPY_SLOT: usize = 121;

// The Xbox COM vtable is distinct from the desktop interface. This provider
// calls the same public slots as an Xbox title, preserving command-list errors.
/// # Safety
///
/// `object` must be a live COM object with at least `index + 1` vtable entries.
unsafe fn slot(object: Object, index: usize) -> *const c_void {
    // SAFETY: the caller passes a live COM object, whose first word points to its vtable, and a slot inside
    // that vtable.
    unsafe { *(*object.cast::<*const *const c_void>()).add(index) }
}

/// # Safety
///
/// `this` must be writable storage for one `Builder`, and `device` a D3D12
/// device or null.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_construct(this: *mut Builder, device: Object, _driver_only: bool) -> *mut Builder {
    // SAFETY: `device` is the title's D3D12 device or null; `from_raw_borrowed` returns None for null and
    // borrows it otherwise, and `cloned` takes the reference this builder keeps.
    let owner = unsafe { IUnknown::from_raw_borrowed(&device) }.cloned();
    // SAFETY: the title passes `this` as uninitialised storage for one `Builder` (24 bytes, the size checked
    // above).
    unsafe { this.write(Builder { device: owner, morton64: false, reserved: [0; 15] }) };
    this
}

/// # Safety
///
/// `this` must hold a builder `tuxbox_bvh_construct` made, not yet destroyed.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_destroy(this: *mut Builder) {
    // SAFETY: `this` holds the `Builder` that `tuxbox_bvh_construct` initialised, and the title destroys each
    // builder once.
    unsafe { this.drop_in_place() };
}

#[unsafe(no_mangle)]
extern "system" fn tuxbox_bvh_morton(this: &mut Builder, enabled: bool) {
    // The native DXR builder owns its sorting strategy.
    this.morton64 = enabled;
}

/// # Safety
///
/// `inputs` must be a valid build description, `stream` null or the title's
/// extension stream, and `out` null or writable.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_prebuild(
    this: &Builder,
    inputs: *const Inputs,
    stream: *const u64,
    out: *mut Sizes,
) {
    // SAFETY: `out` is null or the title's writable prebuild-info output.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    *out = Sizes::default();
    let Some(device) = &this.device else { return };
    // SAFETY: a non-null `stream` points to the title's extension stream header, whose first word is its
    // size.
    if !stream.is_null() && unsafe { stream.read_unaligned() } != 0 {
        return;
    }
    let device = device.as_raw();
    let query: unsafe extern "system" fn(Object, *const Inputs, *mut Sizes) =
        // SAFETY: slot 102 of the Series device table is the prebuild-info query, with this signature.
        unsafe { core::mem::transmute(slot(device, 102)) };
    // SAFETY: `device` is the builder's live device, `inputs` is the title's own and `out` was checked
    // non-null.
    unsafe { query(device, inputs, out) };
}

/// # Safety
///
/// `list` must be a command list from this provider's device; `desc` and
/// `post` are passed to its build call as the title gave them.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_build(
    _this: &Builder,
    list: Object,
    desc: *const Build,
    count: u32,
    post: *const Post,
) {
    let record: unsafe extern "system" fn(Object, *const Build, u32, *const Post) =
        // SAFETY: `BUILD_SLOT` is BuildRaytracingAccelerationStructure in the Series command-list table, with
        // this signature.
        unsafe { core::mem::transmute(slot(list, BUILD_SLOT)) };
    // SAFETY: `list` is the title's command list; the build arguments are passed through for the provider to
    // check.
    unsafe { record(list, desc, count, post) };
}

/// # Safety
///
/// As for `tuxbox_bvh_build`, with `entries` holding `count` entries.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_batch(this: &Builder, list: Object, count: u32, entries: *const Entry) {
    if count == 0 || entries.is_null() {
        return;
    }
    // SAFETY: `entries` was checked non-null, and the title passes `count` of them.
    let entries = unsafe { core::slice::from_raw_parts(entries, count as usize) };
    for entry in entries {
        // `extra` holds the postbuild count and array, then the size and
        // address of an Xbox extension stream.
        let [post_count, post, stream_bytes, stream] = entry.extra;
        if stream_bytes != 0 && stream != 0 {
            // Desktop DXR cannot express the stream. A missing description
            // makes the provider skip and report this one build.
            // SAFETY: the provider takes a null description with no postbuild entries as a build to skip and
            // report.
            unsafe { tuxbox_bvh_build(this, list, core::ptr::null(), 0, core::ptr::null()) };
            continue;
        }
        // Desktop DXR counts postbuild entries in 32 bits; a larger count is skipped like a stream.
        let (Ok(post_count), Ok(post)) = (u32::try_from(post_count), usize::try_from(post)) else {
            // SAFETY: as above, a null description with no postbuild entries is a build to skip and report.
            unsafe { tuxbox_bvh_build(this, list, core::ptr::null(), 0, core::ptr::null()) };
            continue;
        };
        let post = if post_count == 0 { 0 } else { post };
        // SAFETY: `entry.build` is a live reference, and the postbuild array is the title's own, passed
        // through.
        unsafe { tuxbox_bvh_build(this, list, &entry.build, post_count, post as *const Post) };
    }
}

/// # Safety
///
/// `list` must be a command list from this provider's device.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_copy(
    _this: &Builder,
    list: Object,
    dst: u64,
    src: u64,
    mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
) {
    let record: unsafe extern "system" fn(
        Object,
        u64,
        u64,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
        // SAFETY: `COPY_SLOT` is CopyRaytracingAccelerationStructure in the Series command-list table, with this
        // signature.
    ) = unsafe { core::mem::transmute(slot(list, COPY_SLOT)) };
    // SAFETY: `list` is the title's command list; the addresses and mode are passed through for the provider
    // to check.
    unsafe { record(list, dst, src, mode) };
}

/// The graphics provider's entry for rehydration, which records each entry
/// as a host build of the geometry it names.
type Rehydrate = unsafe extern "system" fn(Object, u32, *const Build, *const u64) -> HRESULT;

fn provider_rehydrate() -> Option<Rehydrate> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows::core::{s, w};
    // The title's device and lists come from this module, so it is loaded.
    // SAFETY: the module name is a NUL-terminated wide literal; the handle is only used while this module,
    // which the provider loaded, is loaded.
    let module = unsafe { GetModuleHandleW(w!("d3d12_xs.dll")) }.ok()?;
    // SAFETY: `module` is the loaded provider, and the export name is a NUL-terminated literal.
    let entry = unsafe { GetProcAddress(module, s!("TuxBoxRehydrateAccelerationStructures")) }?;
    // SAFETY: the provider exports this signature under that name.
    Some(unsafe { core::mem::transmute::<unsafe extern "system" fn() -> isize, Rehydrate>(entry) })
}

/// # Safety
///
/// `list` must be a command list from this provider's device, `builds` must
/// hold `count` descriptions, and `addresses` must be null or hold `count`
/// addresses.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_rehydrate2(
    _this: &Builder,
    list: Object,
    count: u32,
    builds: *const Build,
    addresses: *const u64,
) -> HRESULT {
    if count == 0 {
        return HRESULT(0);
    }
    if list.is_null() || builds.is_null() {
        return E_INVALIDARG;
    }
    // Cooked Xbox node records cannot be submitted as native serialized DXR,
    // but each entry names the geometry its structure was made from, so the
    // provider builds a host structure from that at the same address.
    static PROVIDER: std::sync::LazyLock<Option<Rehydrate>> = std::sync::LazyLock::new(provider_rehydrate);
    if let Some(rehydrate) = *PROVIDER {
        // SAFETY: the provider's export has this signature, and the arguments are the title's own, passed
        // through.
        return unsafe { rehydrate(list, count, builds, addresses) };
    }
    // Without it nothing is built at the destinations, so scenes that
    // reference them point at console node data; say which ones.
    // SAFETY: `builds` was checked non-null, and the title passes `count` descriptions.
    let builds = unsafe { core::slice::from_raw_parts(builds, count as usize) };
    // SAFETY: `addresses` is null or holds one address per build, as the title passes it.
    unsafe { report_rehydrate(builds, addresses) };
    E_NOTIMPL
}

/// Bounded log of refused rehydrations: calls, structures and the first
/// destinations, with the inputs that describe the cooked records.
///
/// # Safety
///
/// `addresses` must be null or hold one address per build.
unsafe fn report_rehydrate(builds: &[Build], addresses: *const u64) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static STRUCTURES: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let total = STRUCTURES.fetch_add(builds.len(), Ordering::Relaxed) + builds.len();
    if call > 8 && !call.is_power_of_two() {
        return;
    }
    log(&format!(
        "TuxBox XboxBvhBuilder: refused rehydration #{call} of {} structures ({total} so far, addresses {}): cooked console nodes are not built",
        builds.len(),
        if addresses.is_null() { "none" } else { "given" },
    ));
    for (i, build) in builds.iter().take(4).enumerate() {
        let inputs = &build.Inputs;
        // SAFETY: `addresses` is non-null here and holds one address per build, and `i` is below the build
        // count.
        let extra = if addresses.is_null() { 0 } else { unsafe { addresses.add(i).read_unaligned() } };
        log(&format!(
            "TuxBox XboxBvhBuilder: rehydration #{call}[{i}] dest {:#x} source {:#x} scratch {:#x} address {extra:#x} type {} flags {:#x} count {} layout {}",
            build.DestAccelerationStructureData,
            build.SourceAccelerationStructureData,
            build.ScratchAccelerationStructureData,
            inputs.Type.0,
            inputs.Flags.0,
            inputs.NumDescs,
            inputs.DescsLayout.0,
        ));
    }
}

fn log(message: &str) {
    let mut bytes = Vec::with_capacity(message.len() + 2);
    bytes.extend_from_slice(message.as_bytes());
    bytes.extend_from_slice(b"\n\0");
    // SAFETY: `bytes` ends with the NUL appended above.
    unsafe { windows::Win32::System::Diagnostics::Debug::OutputDebugStringA(windows::core::PCSTR(bytes.as_ptr())) };
}

/// # Safety
///
/// As for `tuxbox_bvh_rehydrate2`.
#[unsafe(no_mangle)]
unsafe extern "system" fn tuxbox_bvh_rehydrate(
    this: &Builder,
    list: Object,
    count: u32,
    builds: *const Build,
) -> HRESULT {
    // SAFETY: the contract of `tuxbox_bvh_rehydrate2`, with no addresses.
    unsafe { tuxbox_bvh_rehydrate2(this, list, count, builds, core::ptr::null()) }
}
