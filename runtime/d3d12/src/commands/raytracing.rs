//! Xbox list slot 119 records AS copies and deserializes cooked console geometry.
use super::{List, Recording, recording};
use crate::device::blas;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface, Result};

// Replay geometry publications in GPU command order. Upload-backed BLAS
// vertices, indices, transforms and cooked payloads can all change after Close.
pub(super) enum SceneCommand {
    Native {
        guest: u64,
        native: u64,
        storage: Option<ID3D12Resource>,
        build: blas::NativeBuild,
        bytes: u64,
    },
    Fixup(super::build_raytracing::Instances),
    Source {
        guest: u64,
        native: u64,
        storage: Option<ID3D12Resource>,
    },
    Cooked(blas::Input),
    Rehydrate(super::build_raytracing::rehydrate::Deferred),
    Instances {
        guest: u64,
        native: u64,
        storage: Option<ID3D12Resource>,
        records: Option<ID3D12Resource>,
        pin_blas: bool,
        bytes: u64,
    },
    Copy {
        guest: u64,
        native: u64,
        storage: Option<ID3D12Resource>,
        source_guest: u64,
        source_native: u64,
        source_storage: Option<ID3D12Resource>,
        capacity: Option<u64>,
    },
    Check(super::compute_bindings::SceneCheck),
    Indexed(super::compute_bindings::IndexedScenes),
    /// A structure in title memory that a build or copy in this list writes
    /// over, withdrawn when the list is submitted.
    Release {
        guest: u64,
        native: u64,
    },
}

impl SceneCommand {
    pub(super) fn prepare(&self, list: &List) -> Result<()> {
        let owner = list.parent.as_ref().ok_or(E_INVALIDARG)?;
        // SAFETY: `owner` is the list's parent, the guest device that recorded these commands (`commands`
        // module docs), as the `blas` and `prepare` functions require.
        unsafe {
            match self {
                Self::Native { guest, native, storage, build, bytes } => {
                    build.prepare(owner);
                    blas::bind_tlas_dependencies(owner, *guest, false);
                    blas::publish_destination(owner, *guest, *native, storage.as_ref(), Some(*bytes));
                }
                Self::Fixup(instances) => instances.prepare(owner)?,
                Self::Cooked(input) => input.prepare(owner)?,
                Self::Rehydrate(deferred) => deferred.prepare(owner),
                Self::Instances { guest, native, storage, records, pin_blas, bytes } => {
                    blas::bind_tlas_dependencies(owner, *guest, *pin_blas);
                    blas::set_inline_instances(owner, *guest, *native, records.clone());
                    blas::publish_destination(owner, *guest, *native, storage.as_ref(), Some(*bytes));
                }
                Self::Source { guest, native, storage } => {
                    validate_source(owner, *guest, *native, storage.as_ref())?;
                }
                Self::Copy { guest, native, storage, source_guest, source_native, source_storage, capacity } => {
                    // A replaced source's size belongs to its successor. The
                    // destination was sized for the storage the list copies.
                    let bytes = match validate_source(owner, *source_guest, *source_native, source_storage.as_ref())? {
                        Source::Current => blas::submitted_size(owner, *source_guest, *source_native),
                        Source::Replaced => *capacity,
                    };
                    if let Some(capacity) = capacity
                        && bytes.is_none_or(|needed| needed > *capacity)
                    {
                        static FIRST: std::sync::Once = std::sync::Once::new();
                        crate::diagnostics::log_once(&FIRST, || {
                            format!(
                                "AS copy {source_guest:#x} ({source_native:#x}) to {guest:#x} ({native:#x}): submitted source bound {bytes:?}, private capacity {capacity}"
                            )
                        });
                        return Err(E_NOTIMPL.into());
                    }
                    blas::copy_tlas_dependencies(owner, *source_guest, *guest);
                    blas::copy_geometry(owner, *guest, *native, *source_native);
                    blas::publish_destination(owner, *guest, *native, storage.as_ref(), bytes);
                }
                Self::Release { guest, native } => blas::publish_release(owner, *guest, *native),
                Self::Indexed(table) => table.prepare(owner)?,
                Self::Check(check) => check.validate(list).inspect_err(|_| {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    crate::diagnostics::log_once(&FIRST, || {
                        "inline ray scene or geometry changed after recording, rejecting submission".into()
                    });
                })?,
            }
        }
        Ok(())
    }
}

/// What a list's recorded source address still names.
#[derive(Debug, PartialEq)]
enum Source {
    Current,
    /// A later recording gave the title's address new storage. The list keeps
    /// the storage it recorded, which still holds the structure it meant.
    Replaced,
}

/// Decide whether a list that recorded `recorded` for the structure at `guest`
/// may run now that the address resolves to `submitted`.
///
/// Storage in a title's own memory is published when a build is recorded, so a
/// later recording can replace it before an earlier list is submitted. Refusing
/// that list would stop its queue for good, and every label the queue was to
/// write. A raw guest address is refused: the host cannot read a structure there.
fn source_state(
    guest: u64,
    recorded: u64,
    submitted: u64,
    published_when_recorded: impl FnOnce() -> bool,
) -> Option<Source> {
    if submitted == recorded {
        Some(Source::Current)
    } else if recorded != guest && published_when_recorded() {
        Some(Source::Replaced)
    } else {
        None
    }
}

/// # Safety
///
/// `owner` must be the controlling unknown of the live guest device that created the list being recorded.
unsafe fn validate_source(
    owner: &IUnknown,
    guest: u64,
    recorded: u64,
    storage: Option<&ID3D12Resource>,
) -> Result<Source> {
    // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
    let submitted = unsafe { blas::submitted_address(owner, guest) };
    // SAFETY: `owner` is the recording device (`# Safety`), as `published_when_recorded` requires.
    let state = source_state(guest, recorded, submitted, || unsafe { blas::published_when_recorded(owner, guest) });
    match state {
        Some(Source::Replaced) => {
            // The rest of this list, and lists submitted before the one that
            // replaced the storage, mean the structure this storage holds.
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            unsafe { blas::publish_recorded(owner, guest, recorded, storage) };
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if count <= 8 || count.is_power_of_two() {
                crate::diagnostics::log(&format!(
                    "AS source {guest:#x} was given new storage after a list recorded it (#{count}): the list keeps {recorded:#x}, the address now resolves to {submitted:#x}"
                ));
            }
        }
        Some(Source::Current) => {}
        None => {
            crate::diagnostics::recording_error(format_args!(
                "recorded AS source {guest:#x} used {recorded:#x}, now resolves to {submitted:#x}"
            ));
            return Err(E_INVALIDARG.into());
        }
    }
    Ok(state.unwrap_or(Source::Current))
}

/// Keep storage the recording took from older structures in title memory
/// alive until the list completes, and withdraw those structures in
/// submission order: lists recorded earlier and submitted later still use it.
pub(super) fn release(recording: &mut Recording, released: Vec<blas::Released>) -> Result<()> {
    recording.scene_commands.try_reserve(released.len()).map_err(|_| E_OUTOFMEMORY)?;
    for blas::Released { guest, native, storage } in released {
        retain(recording, &[&storage])?;
        recording.scene_commands.push(SceneCommand::Release { guest, native });
    }
    Ok(())
}

pub(super) fn retain(recording: &Recording, resources: &[&ID3D12Resource]) -> Result<()> {
    let mut held = recording.resources.lock().unwrap_or_else(|e| e.into_inner());
    held.try_reserve(resources.len()).map_err(|_| E_OUTOFMEMORY)?;
    held.extend(resources.iter().map(|r| ID3D12Pageable::from((*r).clone())));
    Ok(())
}

/// Why a copy cannot be given to the host.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Unbuilt {
    /// The source is in title memory and has no storage: it was never built,
    /// or a structure was since built over it. The host would read whatever
    /// its own buffers hold at the title's address as a structure, and a
    /// compaction of that need not end.
    Source,
    /// The destination is in title memory, and the source is no structure of
    /// the provider's that could give its size. The host would write to its
    /// own buffers at the title's address.
    Destination,
}

/// Decide whether a copy can run, given whether each side has storage of the
/// provider's and whether it is in title memory, where nothing else can hold a
/// structure for the host.
fn unbuilt(source: (bool, bool), destination: (bool, bool)) -> Option<Unbuilt> {
    match (source, destination) {
        ((true, _), _) => None,
        ((false, true), _) => Some(Unbuilt::Source),
        (_, (false, true)) => Some(Unbuilt::Destination),
        _ => None,
    }
}

fn note_unbuilt_copy(
    why: Unbuilt,
    source: u64,
    destination: u64,
    mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
) {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if count <= 64 || count.is_power_of_two() {
        crate::diagnostics::log(&format!(
            "AS copy mode {} of {source:#x} to {destination:#x} not run (#{count}): {}",
            mode.0,
            match why {
                Unbuilt::Source => "the source in title memory has no storage",
                Unbuilt::Destination => "no storage for the destination in title memory",
            }
        ));
    }
}

/// # Safety
///
/// `owner` must be the controlling unknown of the live guest device that created the list being recorded.
unsafe fn record(
    state: &mut Recording,
    host: &ID3D12GraphicsCommandList4,
    owner: &IUnknown,
    destination: u64,
    source: u64,
    mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
    list_id: usize,
) -> Result<()> {
    let alignment = u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
    if source == 0 || destination == 0 || !source.is_multiple_of(alignment) || !destination.is_multiple_of(alignment) {
        return Err(E_INVALIDARG.into());
    }
    match mode {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT => {
            // An update of the copy keeps what its source was built with.
            super::build_raytracing::update_inputs::copied(source, destination);
            // SAFETY: owner is the controlling device retained by the list.
            let resolve = |address, role| {
                // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                unsafe { blas::resolve(owner, address) }.inspect_err(|err| {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    crate::diagnostics::log_once(&FIRST, || {
                        format!(
                            "AS copy {source:#x} to {destination:#x}: {role} registration at {address:#x}: {:?}",
                            err.code()
                        )
                    });
                })
            };
            let source_as = resolve(source, "source")?;
            let destination_as = resolve(destination, "destination")?;
            if source == destination {
                return Err(E_INVALIDARG.into());
            }
            if mode == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
                && crate::diagnostics::compaction::enabled()
            {
                let kind = |resolved: &Option<ID3D12Resource>, address: u64| -> &'static str {
                    if resolved.is_some() {
                        return "relocated";
                    }
                    // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                    let pooled = unsafe { blas::direct_source(owner, address) }.is_ok();
                    if pooled { "pool" } else { "unregistered" }
                };
                // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                let published = unsafe { blas::published(owner) };
                crate::diagnostics::compaction::note_copy(
                    list_id,
                    source,
                    destination,
                    kind(&source_as, source),
                    kind(&destination_as, destination),
                    |lo, hi| crate::diagnostics::compaction::first_published_inside(&published, lo, hi),
                );
            }
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            let title = |address| unsafe { blas::published_when_recorded(owner, address) };
            if let Some(why) =
                unbuilt((source_as.is_some(), title(source)), (destination_as.is_some(), title(destination)))
            {
                note_unbuilt_copy(why, source, destination, mode);
                // What the destination held is written over on the console. A
                // scene submitted after this list finds no structure there.
                // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                let released = unsafe { blas::withdraw(owner, destination) };
                return release(state, released.into_iter().collect());
            }
            let (src, dst, source_storage, dest_storage, capacity) = if let Some(backing) = source_as {
                // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                let (dst_res, va, released) = unsafe { blas::copy_dest(owner, destination, &backing) }?;
                retain(state, &[&backing, &dst_res])?;
                release(state, released)?;
                // SAFETY: the resource is live; the call only reads its description.
                let cap = unsafe { dst_res.GetDesc() }.Width;
                let dest_storage = (va != destination).then_some(dst_res);
                (
                    // SAFETY: the resource is live; the call only reads its GPU address.
                    unsafe { backing.GetGPUVirtualAddress() },
                    va,
                    Some(backing),
                    dest_storage,
                    Some(cap),
                )
            } else if let Some(backing) = destination_as {
                // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
                let direct = unsafe { blas::direct_source(owner, source) }.map_err(|err| {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    crate::diagnostics::log_once(&FIRST, || format!(
                        "AS copy {source:#x} to relocated {destination:#x}: no unique registered native source, {:?}", err.code()
                    ));
                    if err.code() == E_INVALIDARG { windows::core::Error::from(E_NOTIMPL) } else { err }
                })?;
                retain(state, &[&direct, &backing])?;
                // SAFETY: the resource is live; the call only reads its GPU address.
                let va = unsafe { backing.GetGPUVirtualAddress() };
                // SAFETY: the resource is live; the call only reads its description.
                let cap = unsafe { backing.GetDesc() }.Width;
                let dest_storage = (va != destination).then_some(backing);
                (source, va, None, dest_storage, Some(cap))
            } else {
                (source, destination, None, None, None)
            };
            state.scene_commands.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
            // SAFETY: `host` is the open recording list, and the source and destination are native addresses
            // whose storage this list retains.
            unsafe {
                let label = crate::diagnostics::gpu_trace::enabled().then(|| {
                    std::sync::Arc::<str>::from(format!(
                        "mode={} guest_src={source:#x} native_src={src:#x} guest_dst={destination:#x} native_dst={dst:#x}",
                        mode.0
                    ))
                });
                crate::diagnostics::gpu_trace::around(host, host.as_raw().addr(), "copy_as", label.as_ref(), || {
                    host.CopyRaytracingAccelerationStructure(dst, src, mode)
                });
                blas::copy_geometry(owner, destination, dst, src);
            }
            state.scene_commands.push(SceneCommand::Copy {
                guest: destination,
                native: dst,
                storage: dest_storage,
                source_guest: source,
                source_native: src,
                source_storage,
                capacity,
            });
        }
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE => {
            // The serialized form does not say what its build was given.
            super::build_raytracing::update_inputs::forget(destination);
            state.scene_commands.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            let mut result = unsafe { blas::deserialize(owner, source, destination) }?;
            retain(state, &[&result.source, &result.destination])?;
            release(state, std::mem::take(&mut result.released))?;
            state.scene_commands.push(SceneCommand::Cooked(result.input));
            // SAFETY: the private build is complete, the copy fits the checked
            // guest suballocation or its dedicated backing. The guest allocator
            // retains both resources until all executions using it have completed.
            unsafe {
                let source_va = result.source.GetGPUVirtualAddress();
                let label = crate::diagnostics::gpu_trace::enabled().then(|| {
                    std::sync::Arc::<str>::from(format!(
                        "guest_dst={destination:#x} native_dst={:#x} src={source_va:#x}",
                        result.destination_address
                    ))
                });
                crate::diagnostics::gpu_trace::around(
                    host,
                    host.as_raw().addr(),
                    "copy_as_deserialize",
                    label.as_ref(),
                    || {
                        host.CopyRaytracingAccelerationStructure(
                            result.destination_address,
                            source_va,
                            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                        )
                    },
                );
            };
        }
        _ => return Err(E_NOTIMPL.into()),
    }
    Ok(())
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn copy(
    list: &List,
    destination: u64,
    source: u64,
    mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    let Some(host) = state.raytracing().cloned() else {
        state.error = E_NOTIMPL;
        return;
    };
    let Some(owner) = &list.parent else {
        state.error = E_POINTER;
        return;
    };
    let list_id = core::ptr::from_ref(list).addr();
    // SAFETY: `owner` is the list's parent, the guest device recording it (`commands` module docs).
    let recorded = unsafe { record(&mut state, &host, owner, destination, source, mode, list_id) };
    if let Err(error) = recorded {
        crate::diagnostics::recording_error(format_args!(
            "slot 119 AS copy mode {}, source {source:#x}, destination {destination:#x}: {:?}",
            mode.0,
            error.code()
        ));
        state.error = error.code();
    } else {
        state.record_unknown_write();
    }
}

pub(super) fn validate_size_output(desc: &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC) -> Result<()> {
    if !matches!(
        desc.InfoType,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE
            | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE
    ) {
        return Err(E_NOTIMPL.into());
    }
    if desc.DestBuffer == 0 || !desc.DestBuffer.is_multiple_of(8) {
        return Err(E_INVALIDARG.into());
    }
    Ok(())
}

/// Consecutive sizes a query writes.
#[derive(Debug, PartialEq)]
enum Sizes {
    /// The host's, for structures it has,
    Host(Vec<u64>),
    /// ... and zeroes, for structures that were never built.
    Zero(u32),
}

/// Split a query at the structures there is nothing to ask about (`None`).
/// Each part comes with its first place in the output.
fn runs(sources: &[Option<u64>]) -> Vec<(usize, Sizes)> {
    let mut first = 0;
    sources
        .chunk_by(|a, b| a.is_some() == b.is_some())
        .map(|run| {
            let at = first;
            first += run.len();
            let natives: Vec<u64> = run.iter().flatten().copied().collect();
            (
                at,
                if natives.is_empty() {
                    Sizes::Zero(u32::try_from(run.len()).expect("a short list"))
                } else {
                    Sizes::Host(natives)
                },
            )
        })
        .collect()
}

// FD3D12RayTracingCompactionRequestHandler::Update passes a destination,
// count and array of BLAS GPU addresses to Xbox list slot 118 (RVA 0x57a95d5).
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn postbuild(
    list: &List,
    desc: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    count: u32,
    addresses: *const u64,
) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    let result = (|| -> Result<()> {
        // SAFETY: `desc` is null or the title's postbuild description (`# Safety`).
        let desc = unsafe { desc.as_ref() }.ok_or(E_POINTER)?;
        let host = state.raytracing().cloned().ok_or(E_NOTIMPL)?;
        let owner = list.parent.as_ref().ok_or(E_POINTER)?;
        validate_size_output(desc)?;
        if count == 0 {
            return Ok(());
        }
        if addresses.is_null() {
            return Err(E_POINTER.into());
        }
        // SAFETY: `addresses` was checked non-null and points to the title's `count` addresses (`# Safety`).
        let sources = unsafe { std::slice::from_raw_parts(addresses, count as usize) };
        let alignment = u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
        if sources.iter().any(|&va| va == 0 || !va.is_multiple_of(alignment)) {
            return Err(E_INVALIDARG.into());
        }
        crate::diagnostics::compaction::note_request(core::ptr::from_ref(list).addr(), desc.DestBuffer, sources);
        let mut patched: Vec<Option<u64>> = Vec::new();
        patched.try_reserve_exact(sources.len()).map_err(|_| E_OUTOFMEMORY)?;
        state.scene_commands.try_reserve(sources.len()).map_err(|_| E_OUTOFMEMORY)?;
        for &guest in sources {
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            let (native, storage) = if let Some(target) = unsafe { blas::resolve(owner, guest) }? {
                retain(&state, &[&target])?;
                // SAFETY: the resource is live; the call only reads its GPU address.
                (unsafe { target.GetGPUVirtualAddress() }, Some(target))
            // SAFETY: `owner` is the recording device (`# Safety`), as the `blas` function requires.
            } else if unsafe { blas::published_when_recorded(owner, guest) } {
                // Title memory without storage: there is no structure to ask
                // the host about, as in `unbuilt`.
                patched.push(None);
                continue;
            } else {
                (guest, None)
            };
            patched.push(Some(native));
            state.scene_commands.push(SceneCommand::Source { guest, native, storage });
        }
        let mut output = *desc;
        output.DestBuffer = super::build_raytracing::guest_addresses::native(
            &state,
            owner,
            desc.DestBuffer,
            u64::from(count).saturating_mul(8),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        state.record_write(desc.DestBuffer, u64::from(count).saturating_mul(8));
        let buffer = output.DestBuffer;
        for (first, run) in runs(&patched) {
            output.DestBuffer = buffer + first as u64 * 8;
            match run {
                Sizes::Host(natives) => {
                    let label = crate::diagnostics::gpu_trace::enabled().then(|| {
                        std::sync::Arc::<str>::from(format!(
                            "count={} dst={:#x} first_src={:#x}",
                            natives.len(),
                            output.DestBuffer,
                            natives[0]
                        ))
                    });
                    crate::diagnostics::gpu_trace::around(
                        &host,
                        host.as_raw().addr(),
                        "postbuild_as",
                        label.as_ref(),
                        // SAFETY: `host` is the open recording list, and `output` and `natives` are locals
                        // naming retained storage.
                        || unsafe { host.EmitRaytracingAccelerationStructurePostbuildInfo(&output, &natives) },
                    );
                }
                Sizes::Zero(count) => {
                    let zero: Vec<_> = (0..u64::from(count) * 2)
                        .map(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                            Dest: output.DestBuffer + word * 4,
                            Value: 0,
                        })
                        .collect();
                    // The title's barrier after a query is for an unordered
                    // access write; this one is a copy.
                    let after =
                        D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING, ..Default::default() };
                    // SAFETY: `zero` is a local array of the length passed, and `host` is the open recording
                    // list.
                    unsafe {
                        host.WriteBufferImmediate(
                            u32::try_from(zero.len()).expect("a short list"),
                            zero.as_ptr(),
                            None,
                        );
                        host.ResourceBarrier(&[after]);
                    }
                }
            }
        }
        Ok(())
    })();
    if let Err(error) = result {
        state.error = error.code();
        crate::diagnostics::recording_error(format_args!("slot 118 AS size query: {:?}", error.code()));
    }
}

#[cfg(test)]
#[path = "../tests/commands/replaced_source.rs"]
mod tests;
#[cfg(test)]
#[path = "../tests/commands/unbuilt_copy.rs"]
mod unbuilt_copy_tests;
