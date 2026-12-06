//! Xbox List6 batches 48-byte DXR build descriptions with 32 bytes of extensions.
use super::{
    List, Recording,
    raytracing::{SceneCommand, retain},
    recording,
};
use crate::device::{blas, ray_build};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
use windows::core::{GUID, IUnknown, Interface, Result};

mod box_tree;
mod console;
mod console_structure;
pub(super) mod guest_addresses;
mod meshlet_indices;
mod packed_positions;
mod packed_structure;
pub(super) mod rehydrate;
mod title_geometry;
pub(super) mod update_inputs;

use super::page_mapping::Buffers;

// Every owner passed by this module is the controlling guest device of its
// recording (the commands module's owner rule).
fn gpu_memory(owner: &IUnknown) -> &Buffers {
    // SAFETY: a controlling guest device begins with its Device proxy.
    unsafe { &(*owner.as_raw().cast::<crate::device::Device>()).state.gpu_mappings }
}

pub(crate) const LIST6: GUID = GUID::from_u128(0xc3827890_4024_474c_98cf_645b51dc4874);

#[repr(C)]
pub(super) struct Entry {
    build: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    extension: [u64; 4],
}
const _: () = assert!(size_of::<Entry>() == 80);

// Upload-backed instance records can be edited after Close and before each Execute.
// Keep a separate upload so the guest always sees its original GPU addresses.
pub(super) enum Instances {
    Direct(u64),
    Gpu(blas::instance_fixup::Instances),
    Upload { address: u64, count: usize, indirect: bool, patched: ID3D12Resource },
}

const INSTANCE_BYTES: usize = size_of::<D3D12_RAYTRACING_INSTANCE_DESC>();
const AS_OFFSET: usize = core::mem::offset_of!(D3D12_RAYTRACING_INSTANCE_DESC, AccelerationStructure);
const _: () = assert!(INSTANCE_BYTES == 64 && AS_OFFSET == 56);

/// # Safety
///
/// `owner` must be the controlling unknown of the live guest device that created the list being recorded.
unsafe fn read_upload(owner: &IUnknown, address: u64, out: &mut [u8]) -> Result<()> {
    // SAFETY: `owner` is the recording device (`# Safety`), as `upload_range` requires.
    let (buffer, offset, available) = unsafe { blas::upload_range(owner, address)? };
    if available < out.len() as u64 {
        return Err(E_INVALIDARG.into());
    }
    let begin = usize::try_from(offset).expect("64-bit usize");
    let range = D3D12_RANGE { Begin: begin, End: begin + out.len() };
    let mut data = core::ptr::null_mut();
    // SAFETY: `buffer` is a live upload buffer; mapping subresource 0 only writes the CPU address to `data`.
    unsafe { buffer.Map(0, Some(&range), Some(&mut data))? };
    let mut copied = 0;
    // SAFETY: the mapping starts at the buffer's first byte and covers `begin..begin + out.len()`, which
    // `available` bounds, and `out` is writable for its length; ReadProcessMemory reports a fault instead of
    // raising it.
    let result = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            data.cast::<u8>().add(begin).cast(),
            out.as_mut_ptr().cast(),
            out.len(),
            Some(&mut copied),
        )
    };
    // SAFETY: `buffer` was mapped above; this ends that mapping.
    unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
    result?;
    if copied != out.len() {
        return Err(E_INVALIDARG.into());
    }
    Ok(())
}

impl Instances {
    /// # Safety
    ///
    /// `owner` must be the controlling unknown of the live guest device that recorded these instances.
    pub(super) unsafe fn prepare(&self, owner: &IUnknown) -> Result<()> {
        if let Self::Gpu(instances) = self {
            // SAFETY: `owner` is the recording device (`# Safety`), as `instance_fixup::Instances::prepare`
            // requires.
            return unsafe { instances.prepare(owner) };
        }
        let Self::Upload { address, count, indirect, patched } = self else {
            // Foreign addresses and GPU arrays of pointers have no safely resolved
            // input range. Native traversal remains valid until a BLAS moves.
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            if unsafe { blas::has_relocations(owner) } {
                if let Self::Direct(address) = self {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    crate::diagnostics::log_once(&FIRST, || {
                        format!(
                            "TLAS instances at {address:#x} cannot be patched for relocated structures; rejecting the submission"
                        )
                    });
                }
                return Err(E_NOTIMPL.into());
            }
            return Ok(());
        };
        let bytes = *count * INSTANCE_BYTES;
        let mut records = Vec::new();
        records.try_reserve_exact(bytes).map_err(|_| E_OUTOFMEMORY)?;
        records.resize(bytes, 0u8);
        if *indirect {
            let mut pointers = Vec::new();
            let pointer_bytes = count * 8;
            pointers.try_reserve_exact(pointer_bytes).map_err(|_| E_OUTOFMEMORY)?;
            pointers.resize(pointer_bytes, 0u8);
            // SAFETY: `owner` is the recording device (`# Safety`), as `read_upload` requires.
            unsafe { read_upload(owner, *address, &mut pointers) }?;
            for (ptr, record) in pointers.chunks_exact(8).zip(records.chunks_exact_mut(INSTANCE_BYTES)) {
                let va = u64::from_le_bytes(ptr.try_into().expect("an 8-byte chunk"));
                if !va.is_multiple_of(u64::from(D3D12_RAYTRACING_INSTANCE_DESCS_BYTE_ALIGNMENT)) {
                    return Err(E_INVALIDARG.into());
                }
                // SAFETY: `owner` is the recording device (`# Safety`), as `read_upload` requires.
                unsafe { read_upload(owner, va, record) }?;
            }
        } else {
            // SAFETY: `owner` is the recording device (`# Safety`), as `read_upload` requires.
            unsafe { read_upload(owner, *address, &mut records) }?;
        }
        // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
        let relocated = unsafe { blas::relocated(owner) };
        for record in records.chunks_exact_mut(INSTANCE_BYTES) {
            let field = &mut record[AS_OFFSET..];
            let address = u64::from_le_bytes(
                (*field).try_into().expect("the 8-byte structure address ending an instance record"),
            );
            if let Ok(index) = relocated.binary_search_by_key(&address, |&(guest, _)| guest) {
                field.copy_from_slice(&relocated[index].1.to_le_bytes());
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            } else if unsafe { blas::unbacked(owner, address, &relocated) } {
                // No structure is published there, and the host would
                // traverse raw title memory. A null structure makes the
                // instance inactive.
                field.copy_from_slice(&0u64.to_le_bytes());
            }
        }
        let mut dest = core::ptr::null_mut();
        // SAFETY: `patched` is a live upload buffer made for `bytes` of records; mapping it gives `dest`,
        // which holds all of `records`.
        unsafe {
            patched.Map(0, Some(&D3D12_RANGE::default()), Some(&mut dest))?;
            core::ptr::copy_nonoverlapping(records.as_ptr(), dest.cast(), bytes);
            patched.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: bytes }));
        }
        Ok(())
    }
}

/// A recordable build: its host description, private backing resources,
/// the TLAS instance records it reads, its result size, and the geometry
/// descriptions it points to.
struct Translated {
    build: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    dest_storage: Option<ID3D12Resource>,
    source_storage: Option<ID3D12Resource>,
    instances: Option<ID3D12Resource>,
    bytes: u64,
    geometry: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
}

/// The address an update reads, given the storage its source had before the
/// destination was placed. A source in title memory without storage was never
/// built: 0, since reading fresh storage as a structure sends the driver
/// outside it (RADV finds parent links before an offset it reads from there).
fn update_source(guest: u64, storage: Option<u64>, title_memory: bool) -> u64 {
    match storage {
        Some(native) => native,
        None if title_memory => 0,
        None => guest,
    }
}

/// An update that cannot keep the vertex counts its structure was built
/// with, recorded as a full build (`update_inputs`).
fn note_rebuilt_update(guest: u64, built: Option<&[u32]>, now: &[u32]) {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if count <= 16 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "update of the structure at {guest:#x} built in full (#{count}): it needs vertex counts {now:?}, it was built with {built:?}"
        ));
    }
}

fn note_unbuilt_update(native: u64) {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if count <= 16 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "update of a structure in title memory without storage built in full at {native:#x} (#{count})"
        ));
    }
}

/// # Safety
///
/// `owner` must be the controlling unknown of the live guest device that created the list being recorded.
/// `desc`'s input arrays must be valid for its `NumDescs`, as for the build call.
unsafe fn translate(
    state: &mut Recording,
    owner: &IUnknown,
    host: &ID3D12GraphicsCommandList4,
    mut desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
) -> Result<Translated> {
    let update = desc.Inputs.Flags.contains(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
    let mut rebuild = false;
    let geometry = if desc.Inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
        // An update is given the vertex counts its structure was built with,
        // if its indices fit them; otherwise it is built in full
        // (`update_inputs`).
        let built = update.then(|| update_inputs::built(desc.SourceAccelerationStructureData)).flatten();
        let geometry = match built.as_deref() {
            Some(at_least) if at_least.len() == desc.Inputs.NumDescs as usize => {
                guest_addresses::geometry_at_least(state, owner, &desc.Inputs, at_least)
                    .or_else(|_| guest_addresses::geometry(state, owner, &desc.Inputs))?
            }
            _ => guest_addresses::geometry(state, owner, &desc.Inputs)?,
        };
        let counts = update_inputs::counts(&geometry);
        if update && !update_inputs::keeps(built.as_deref(), &counts) {
            rebuild = true;
            note_rebuilt_update(desc.DestAccelerationStructureData, built.as_deref(), &counts);
        }
        update_inputs::record(desc.DestAccelerationStructureData, counts);
        if !geometry.is_empty() {
            desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            desc.Inputs.Anonymous.pGeometryDescs = geometry.as_ptr();
        }
        geometry
    } else {
        Vec::new()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    let mut device = None::<ID3D12Device5>;
    // SAFETY: `host` is a live command list; `GetDevice` only writes an interface to `device`.
    unsafe { host.GetDevice(&mut device)? };
    let device = device.ok_or(E_NOTIMPL)?;
    // SAFETY: `desc.Inputs`' arrays are valid for `NumDescs` (`# Safety`) or point into `geometry`, alive for
    // this call, and `info` is a local.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&desc.Inputs, &mut info) };
    let mut reserve = 0;
    if desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
        let mut larger = desc.Inputs;
        larger.NumDescs = blas::reserved_instances(larger.NumDescs);
        let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: a top level's `InstanceDescs` is a GPU address, which the call does not read through, and
        // `sizes` is a local.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&larger, &mut sizes) };
        reserve = sizes.ResultDataMaxSizeInBytes;
    }
    // The destination can get new storage below. An update must not read that:
    // take the source's storage first.
    let source = match desc.SourceAccelerationStructureData {
        0 => None,
        // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
        address => unsafe { blas::resolve(owner, address) }?,
    };
    let scratch = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
    if info.ResultDataMaxSizeInBytes == 0 || (desc.ScratchAccelerationStructureData == 0 && scratch != 0) {
        return Err(E_INVALIDARG.into());
    }
    let in_place = update && desc.SourceAccelerationStructureData == desc.DestAccelerationStructureData;
    let mut dest_storage = None;
    // SAFETY: `owner` is the recording device (`# Safety`), as `build_destination` requires.
    let relocated = unsafe {
        blas::build_destination(
            owner,
            desc.DestAccelerationStructureData,
            info.ResultDataMaxSizeInBytes,
            reserve,
            in_place,
        )
    }?;
    if let Some((target, released)) = relocated {
        // SAFETY: the resource is live; the call only reads its description.
        if info.ResultDataMaxSizeInBytes > unsafe { target.GetDesc() }.Width {
            return Err(E_NOTIMPL.into());
        }
        retain(state, &[&target])?;
        super::raytracing::release(state, released)?;
        // SAFETY: the resource is live; the call only reads its GPU address.
        let native = unsafe { target.GetGPUVirtualAddress() };
        if native != desc.DestAccelerationStructureData {
            dest_storage = Some(target);
        }
        desc.DestAccelerationStructureData = native;
    }
    if let Some(source) = &source {
        retain(state, &[source])?;
    }
    // SAFETY: the resource is live; the call only reads its GPU address.
    let source_native = source.as_ref().map(|source| unsafe { source.GetGPUVirtualAddress() });
    let title_memory = update
        // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
        && unsafe { blas::published_when_recorded(owner, desc.SourceAccelerationStructureData) };
    desc.SourceAccelerationStructureData =
        update_source(desc.SourceAccelerationStructureData, source_native, title_memory);
    if rebuild {
        // Built in full below, as an update with nothing to update is.
        desc.SourceAccelerationStructureData = 0;
    }
    let source_storage = source.filter(|_| desc.SourceAccelerationStructureData != 0);
    if update && desc.SourceAccelerationStructureData == 0 {
        // Nothing to update. The inputs describe the whole structure, so a
        // full build gives what the update would; it needs more scratch.
        desc.Inputs.Flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
        let private = unsafe { blas::scratch_buffer(owner, info.ScratchDataSizeInBytes)? };
        retain(state, &[&private])?;
        // SAFETY: the resource is live; the call only reads its GPU address.
        desc.ScratchAccelerationStructureData = unsafe { private.GetGPUVirtualAddress() };
        if !rebuild {
            note_unbuilt_update(desc.DestAccelerationStructureData);
        }
    } else {
        desc.ScratchAccelerationStructureData =
            guest_addresses::scratch(state, owner, desc.ScratchAccelerationStructureData, scratch)?;
    }
    if desc.Inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
        return Ok(Translated {
            build: desc,
            dest_storage,
            source_storage,
            instances: None,
            bytes: info.ResultDataMaxSizeInBytes,
            geometry,
        });
    }
    if desc.Inputs.NumDescs == 0 {
        // Failure to allocate optional shader metadata cannot invalidate an
        // ordinary empty TLAS build. Inline traversal will report its absence.
        return Ok(Translated {
            build: desc,
            dest_storage,
            source_storage,
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            instances: unsafe { blas::empty_instance_buffer(owner) }.ok(),
            bytes: info.ResultDataMaxSizeInBytes,
            geometry,
        });
    }
    // SAFETY: both arms of the inputs union are 64-bit addresses, so reading `InstanceDescs` is defined
    // whichever the title set.
    let address = unsafe { desc.Inputs.Anonymous.InstanceDescs };
    if desc.Inputs.NumDescs > D3D12_RAYTRACING_MAX_INSTANCES_PER_TOP_LEVEL_ACCELERATION_STRUCTURE {
        return Err(E_INVALIDARG.into());
    }
    let count = desc.Inputs.NumDescs as usize;
    let indirect = desc.Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
    let stride = if indirect { 8 } else { INSTANCE_BYTES };
    let bytes = (count * stride) as u64;
    // SAFETY: `owner` is the recording device (`# Safety`), as `upload_range` requires.
    let instances = match unsafe { blas::upload_range(owner, address) } {
        Ok((source, _, available)) => {
            if available < bytes {
                return Err(E_INVALIDARG.into());
            }
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            let patched = unsafe { blas::instance_buffer(owner, (count * INSTANCE_BYTES) as u64)? };
            retain(state, &[&source, &patched])?;
            // SAFETY: the resource is live; the call only reads its GPU address.
            desc.Inputs.Anonymous.InstanceDescs = unsafe { patched.GetGPUVirtualAddress() };
            desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            Instances::Upload { address, count, indirect, patched }
        }
        Err(e) if e.code() != E_INVALIDARG => return Err(e),
        // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
        Err(_) => match unsafe { blas::default_instances(owner, address) } {
            Ok((source, available)) if !indirect => {
                if available < bytes
                    // SAFETY: the resource is live; the call only reads its description.
                    || unsafe { source.GetDesc() }
                        .Flags
                        .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
                {
                    return Err(E_INVALIDARG.into());
                }
                retain(state, &[&source])?;
                // SAFETY: `owner` is the recording device (`# Safety`), as `gpu_instances` requires.
                unsafe { gpu_instances(state, owner, host, &mut desc, address, count) }?
            }
            Err(e) if e.code() != E_INVALIDARG => return Err(e),
            Ok(_) => Instances::Direct(address),
            // Records in a title's own memory are read through an import.
            Err(_) => {
                let records = if indirect {
                    None
                } else {
                    guest_addresses::imported(state, owner, address, bytes, D3D12_RESOURCE_FLAG_NONE)?
                };
                match records {
                    // SAFETY: `owner` is the recording device (`# Safety`), as `gpu_instances` requires.
                    Some(native) => unsafe { gpu_instances(state, owner, host, &mut desc, native, count) }?,
                    None => Instances::Direct(address),
                }
            }
        },
    };
    let snapshot = match &instances {
        Instances::Direct(_) => None,
        Instances::Upload { patched, .. } => Some(patched.clone()),
        Instances::Gpu(records) => Some(records.output().clone()),
    };
    state.scene_commands.push(SceneCommand::Fixup(instances));
    Ok(Translated {
        build: desc,
        dest_storage,
        source_storage,
        instances: snapshot,
        bytes: info.ResultDataMaxSizeInBytes,
        geometry,
    })
}

/// Patch instance records at native `source` on the GPU before the build.
///
/// # Safety
///
/// `owner` must be the controlling unknown of the live guest device that created the list being recorded.
unsafe fn gpu_instances(
    state: &mut Recording,
    owner: &IUnknown,
    host: &ID3D12GraphicsCommandList4,
    desc: &mut D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    source: u64,
    count: usize,
) -> Result<Instances> {
    // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
    let patched = unsafe {
        blas::instance_fixup::Instances::record(
            owner,
            host,
            source,
            u32::try_from(count).expect("at most the D3D12 instance limit"),
        )?
    };
    // SAFETY: `host` is the open recording list, as `restore` requires.
    unsafe {
        state.bindings.restore(host);
    }
    retain(state, &[patched.output()])?;
    // SAFETY: the resource is live; the call only reads its GPU address.
    desc.Inputs.Anonymous.InstanceDescs = unsafe { patched.output().GetGPUVirtualAddress() };
    Ok(Instances::Gpu(patched))
}

// The scene builder passes one ordinary 48-byte description to List4, along
// with the standard count and optional array of postbuild requests.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn single(
    list: &List,
    desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    postbuild_count: u32,
    postbuild: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
) {
    if desc.is_null() || (postbuild_count != 0 && postbuild.is_null()) {
        // The BVH builder sends this for a build it cannot express.
        super::Recording::skip("acceleration structure build: missing description", E_INVALIDARG);
        return;
    }
    let entry = Entry {
        // SAFETY: `desc` was checked non-null and is the title's build description (`# Safety`).
        build: unsafe { *desc },
        extension: [0; 4],
    };
    let outputs = if postbuild_count == 0 {
        &[]
    } else {
        // The guest supplies this array for the duration of the build call.
        // SAFETY: `postbuild` is non-null when `postbuild_count` is not zero (checked above), and the title's
        // array of that length (`# Safety`).
        unsafe { core::slice::from_raw_parts(postbuild, postbuild_count as usize) }
    };
    // SAFETY: `entry` is a local built from the title's description and `outputs` the title's array, valid
    // for this call; `list` is the live guest list (`# Safety`).
    unsafe { record_builds(list, 1, &entry, outputs) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn batch(list: &List, count: u32, entries: *const Entry) {
    // SAFETY: `entries` is null or the title's `count` entries (`# Safety`), as `record_builds` requires.
    unsafe { record_builds(list, count, entries, &[]) };
}

/// Why a guest build entry cannot be recorded, if it cannot.
fn refusal(entry: &Entry) -> Option<(&'static str, windows::core::HRESULT)> {
    if entry.extension != [0; 4] {
        return Some(("unsupported extension", E_NOTIMPL));
    }
    let b = &entry.build;
    let alignment = u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
    let update = b.Inputs.Flags.contains(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
    // SAFETY: the entry's geometry pointers are the title's, valid for `NumDescs` as for the build call (the
    // proxy contract).
    if !unsafe { ray_build::valid(&b.Inputs) } {
        return Some(("invalid inputs", E_INVALIDARG));
    }
    if b.DestAccelerationStructureData == 0
        || !(b.DestAccelerationStructureData | b.ScratchAccelerationStructureData | b.SourceAccelerationStructureData)
            .is_multiple_of(alignment)
        || (update && b.SourceAccelerationStructureData == 0)
    {
        return Some(("destination, scratch or source address", E_INVALIDARG));
    }
    if b.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL && b.Inputs.NumDescs != 0 {
        // SAFETY: both arms of the inputs union are 64-bit addresses, so reading `InstanceDescs` is defined
        // whichever the title set.
        let va = unsafe { b.Inputs.Anonymous.InstanceDescs };
        let align = if b.Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
            u64::from(D3D12_RAYTRACING_INSTANCE_DESCS_BYTE_ALIGNMENT)
        } else {
            8
        };
        if va == 0 || !va.is_multiple_of(align) {
            return Some(("instance address", E_INVALIDARG));
        }
    }
    None
}

/// # Safety
///
/// `entries` must be null or point to `count` readable entries, with the addresses they name valid as for the
/// build call, and `list` a live guest list (the proxy contract).
unsafe fn record_builds(
    list: &List,
    count: u32,
    entries: *const Entry,
    outputs: &[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC],
) {
    let mut state = recording(list);
    if !state.prepare_state() || count == 0 {
        return;
    }
    state.note_other_work();
    let Some(host) = state.raytracing().cloned() else {
        state.error = E_NOTIMPL;
        return;
    };
    if entries.is_null() {
        state.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's array holds `count` entries for the call, and the
    // list's parent is its controlling guest device.
    unsafe {
        let entries = core::slice::from_raw_parts(entries, count as usize);
        // Bottom-level structures first: a scene of the same call names them.
        console::built(list.parent.as_ref(), entries);
        console::scenes(list.parent.as_ref(), entries);
    }
    // Build without any size report TuxBox cannot produce.
    let mut outputs: Vec<_> = outputs
        .iter()
        .filter(|output| match super::raytracing::validate_size_output(output) {
            Ok(()) => true,
            Err(error) => {
                super::Recording::skip(
                    &format!("acceleration structure report type {} at {:#x}", output.InfoType.0, output.DestBuffer),
                    error.code(),
                );
                false
            }
        })
        .copied()
        .collect();
    // SAFETY: `entries` was checked non-null and points to `count` entries (`# Safety`).
    let entries = unsafe { core::slice::from_raw_parts(entries, count as usize) };
    let Some(owner) = &list.parent else {
        state.error = E_INVALIDARG;
        return;
    };
    if let Err(error) = guest_addresses::reports(&state, owner, &mut outputs, 1) {
        super::Recording::skip("acceleration structure size reports: destination", error.code());
        outputs.clear();
    }
    for entry in entries {
        // One build can need a late-bound instance table, an update-source
        // check, and a destination publication, in that command order.
        if state.scene_commands.try_reserve(3).is_err() {
            state.error = E_OUTOFMEMORY;
            return;
        }
        // A build TuxBox cannot record is left out on its own, so the rest of
        // the list still runs.
        let translated = match refusal(entry) {
            Some((reason, code)) => Err((reason, code)),
            // SAFETY: `owner` is the list's parent, the guest device recording it (`commands` module docs), and
            // `refusal` accepted the entry's inputs, which the title keeps valid for this call (`# Safety`).
            None => unsafe { translate(&mut state, owner, &host, entry.build) }.map_err(|e| ("translation", e.code())),
        };
        // The geometry descriptions must outlive the recorded build call.
        let Translated { build, dest_storage, source_storage, instances, bytes, geometry: _geometry } = match translated
        {
            Ok(build) => build,
            Err((reason, code)) => {
                let b = &entry.build;
                super::Recording::skip(
                    &format!(
                        "acceleration structure build: {reason} (type={} flags={:#x} count={} layout={} dest={:#x} scratch={:#x} source={:#x} extension={:x?})",
                        b.Inputs.Type.0,
                        b.Inputs.Flags.0,
                        b.Inputs.NumDescs,
                        b.Inputs.DescsLayout.0,
                        b.DestAccelerationStructureData,
                        b.ScratchAccelerationStructureData,
                        b.SourceAccelerationStructureData,
                        entry.extension,
                    ),
                    code,
                );
                // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                let released = unsafe { blas::publish_refused(owner, b.DestAccelerationStructureData, reason) };
                if let Err(error) = super::raytracing::release(&mut state, released.into_iter().collect()) {
                    state.error = error.code();
                    return;
                }
                continue;
            }
        };
        // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
        unsafe { blas::publish_built(owner, entry.build.DestAccelerationStructureData) };
        if build.SourceAccelerationStructureData != 0 {
            state.scene_commands.push(SceneCommand::Source {
                guest: entry.build.SourceAccelerationStructureData,
                native: build.SourceAccelerationStructureData,
                storage: source_storage,
            });
        }
        state.record_unknown_write();
        // SAFETY: `build` names native addresses whose storage this list retains, and its geometry
        // descriptions in `geometry` stay alive through the recorded call; `host` is the open recording list.
        unsafe {
            let label = crate::diagnostics::gpu_trace::enabled().then(|| {
                use core::fmt::Write;
                let mut text = format!(
                    "type={} flags={:#x} count={} guest_dst={:#x} native_dst={:#x} src={:#x} scratch={:#x}",
                    build.Inputs.Type.0,
                    build.Inputs.Flags.0,
                    build.Inputs.NumDescs,
                    entry.build.DestAccelerationStructureData,
                    build.DestAccelerationStructureData,
                    build.SourceAccelerationStructureData,
                    build.ScratchAccelerationStructureData
                );
                if build.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL {
                    for (i, geo) in _geometry.iter().take(6).enumerate() {
                        if geo.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                            let t = geo.Anonymous.Triangles;
                            let _ = write!(
                                text,
                                " g{i}(vb={:#x} vc={} vs={} vf={} ib={:#x} ic={} if={})",
                                t.VertexBuffer.StartAddress,
                                t.VertexCount,
                                t.VertexBuffer.StrideInBytes,
                                t.VertexFormat.0,
                                t.IndexBuffer,
                                t.IndexCount,
                                t.IndexFormat.0
                            );
                        } else if geo.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
                            let a = geo.Anonymous.AABBs;
                            let _ = write!(
                                text,
                                " g{i}(aabb={:#x} c={} s={})",
                                a.AABBs.StartAddress, a.AABBCount, a.AABBs.StrideInBytes
                            );
                        }
                    }
                }
                std::sync::Arc::<str>::from(text)
            });
            crate::diagnostics::gpu_trace::around(
                &host,
                core::ptr::from_ref(list).addr(),
                "build_as",
                label.as_ref(),
                || {
                    host.BuildRaytracingAccelerationStructure(
                        &build,
                        (!outputs.is_empty()).then_some(outputs.as_slice()),
                    )
                },
            );
            let guest_va = entry.build.DestAccelerationStructureData;
            let native_va = build.DestAccelerationStructureData;
            let command = if build.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
                blas::set_inline_instances(owner, guest_va, native_va, instances.clone());
                SceneCommand::Instances {
                    guest: guest_va,
                    native: native_va,
                    storage: dest_storage,
                    records: instances,
                    pin_blas: build.Inputs.NumDescs != 0,
                    bytes,
                }
            } else {
                SceneCommand::Native {
                    guest: guest_va,
                    native: native_va,
                    storage: dest_storage,
                    bytes,
                    build: blas::NativeBuild::record(owner, guest_va, native_va, &entry.build.Inputs),
                }
            };
            state.scene_commands.push(command);
        }
    }
}

#[cfg(test)]
#[path = "../tests/commands/update_source.rs"]
mod update_source_tests;
