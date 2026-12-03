//! Hand off the float depth plane between depth testing and unordered access
//! without moving or reinterpreting stencil. All commands use the guest list.
use super::{CopyLocation, List, TransitionBarrier, parent, recording};
use crate::device::{depth::Pair, resource_proxy};
use core::{ffi::c_void, ptr};
use windows::Win32::Foundation::{E_INVALIDARG, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn clear(
    list: &List,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    flags: D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const RECT,
) {
    let mut recording = recording(list);
    if !recording.can_record() {
        return;
    }
    if handle.ptr == 0
        || flags.0 == 0
        || flags.0 & !(D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL).0 != 0
        || (count != 0 && rects.is_null())
    {
        recording.error = E_INVALIDARG;
        return;
    }
    let cmd = recording.native();
    // SAFETY: `rects` holds `count` rectangles, checked present above (`# Safety`), and `handle` is the
    // title's CPU descriptor handle.
    unsafe { (cmd.vtable().ClearDepthStencilView)(cmd.as_raw(), handle, flags, depth, stencil, count, rects) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn clear_uav<const FLOAT: bool>(
    list: &List,
    gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    resource: *mut c_void,
    values: *const u32,
    count: u32,
    rects: *const RECT,
) {
    let mut recording = recording(list);
    if !recording.can_record() {
        return;
    }
    // SAFETY: the object is null or a live COM object the title passed (`# Safety`), and
    // `parent(&list.parent)` is the list's live guest device (`commands` module docs), as the lookup
    // requires.
    let Some(resource) = (unsafe { resource_proxy(resource, parent(&list.parent)) }) else {
        recording.error = E_INVALIDARG;
        return;
    };
    if gpu.ptr == 0 || cpu.ptr == 0 || values.is_null() || (count != 0 && rects.is_null()) {
        recording.error = E_INVALIDARG;
        return;
    }
    if resource.state.unbacked_uav() {
        // Its UAV descriptor is null on the host; the clear has nothing to write.
        static SKIPPED: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&SKIPPED, || "skipped UAV clear of a Scarlett depth image".to_owned());
        return;
    }
    let state = &mut *recording;
    let (gpu, cpu) = if let Some(arena) = &state.descriptor_arena
        && arena.contains(gpu.ptr)
    {
        let handle = match arena.gpu(gpu.ptr, 1, &mut state.descriptor_leases) {
            Ok(handle) => handle,
            Err(error) => {
                state.error = error.code();
                return;
            }
        };
        (handle, cpu)
    } else {
        (gpu, cpu)
    };
    // The view to clear with may be in this heap, in another arena, or in a
    // CPU-only heap: map it wherever it lives. A guest handle passed raw to the
    // driver is read as a host pointer (FSR4's first clear faulted there).
    // SAFETY: `parent(&list.parent)` is the list's live guest device (`commands` module docs), as
    // `host_handle` requires.
    let cpu = unsafe { crate::device::descriptor_paging::host_handle(parent(&list.parent), cpu) };
    if let Err(error) = recording.prepare_copy(resource.state.placed(), None) {
        recording.error = error;
        return;
    }
    // SAFETY: `parent(&list.parent)` is the list's live guest device (`commands` module docs), as
    // `clear_buffer_alias` requires.
    let alias = match unsafe { crate::device::clear_buffer_alias(parent(&list.parent), cpu.ptr, resource) } {
        Ok(alias) => alias,
        Err(error) => {
            recording.error = error.code();
            return;
        }
    };
    if let Some(target) = &alias
        && let Err(error) = super::raytracing::retain(&recording, &[target])
    {
        recording.error = error.code();
        return;
    }
    let target =
        alias.as_ref().unwrap_or_else(|| resource.state.depth().map_or(&resource.native, |pair| &pair.image)).as_raw();
    recording.record_unknown_write();
    let native = recording.native();
    // SAFETY: `values` points to four values and `rects` to `count` rectangles, checked present above (`#
    // Safety`); `target` is a live native resource and the handles are the title's.
    unsafe {
        if FLOAT {
            (native.vtable().ClearUnorderedAccessViewFloat)(
                native.as_raw(),
                gpu,
                cpu,
                target,
                values.cast(),
                count,
                rects,
            )
        } else {
            (native.vtable().ClearUnorderedAccessViewUint)(native.as_raw(), gpu, cpu, target, values, count, rects)
        }
    }
}

fn transition(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    if before != after {
        let host = TransitionBarrier {
            kind: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            resource: resource.as_raw(),
            subresource,
            before,
            after,
        };
        // SAFETY: `host` is a local transition barrier laid out as D3D12_RESOURCE_BARRIER, and the list is
        // open.
        unsafe { (list.vtable().ResourceBarrier)(list.as_raw(), 1, ptr::from_ref(&host).cast()) };
    }
}

fn copy_plane(
    list: &ID3D12GraphicsCommandList,
    pair: &Pair,
    image: &ID3D12Resource,
    subresource: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    to_buffer: bool,
) {
    let texture = CopyLocation {
        resource: image.as_raw(),
        kind: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        data: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
    };
    let buffer = CopyLocation {
        resource: pair.transfer.as_raw(),
        kind: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        data: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
    };
    let (dst, src) = if to_buffer { (&buffer, &texture) } else { (&texture, &buffer) };
    // SAFETY: `dst` and `src` are local copy locations naming live resources, and `list` is open.
    unsafe {
        (list.vtable().CopyTextureRegion)(
            list.as_raw(),
            ptr::from_ref(dst).cast(),
            0,
            0,
            0,
            ptr::from_ref(src).cast(),
            ptr::null(),
        )
    };
}

fn legacy_range(slices: u32, planes: u32, subresource: u32) -> Option<(std::ops::Range<u32>, bool, bool)> {
    if subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
        Some((0..slices, true, planes == 2))
    } else if subresource < slices {
        Some((subresource..(subresource + 1), true, false))
    } else if planes == 2 && subresource < 2 * slices {
        let slice = subresource - slices;
        Some((slice..(slice + 1), false, true))
    } else {
        None
    }
}

pub(super) unsafe fn handoff(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    pair: &Pair,
    barrier: &TransitionBarrier,
) {
    let Some((slices, do_depth, do_stencil)) = legacy_range(pair.slices, pair.planes, barrier.subresource) else {
        return;
    };
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let dst = D3D12_RESOURCE_STATE_COPY_DEST;
    let entering = barrier.after == uav;
    if do_stencil {
        // There is no unordered stencil view. Park that hardware plane in
        // COMMON until the logical resource leaves unordered access.
        let common = D3D12_RESOURCE_STATE_COMMON;
        let (before, after) = if entering { (barrier.before, common) } else { (common, barrier.after) };
        for slice in slices.clone() {
            transition(list, depth, pair.slices + slice, before, after);
        }
    }
    if !do_depth {
        return;
    }
    for slice in slices {
        if entering {
            transition(list, depth, slice, barrier.before, src);
            transition(list, &pair.image, slice, uav, dst);
            copy_plane(list, pair, depth, slice, pair.depth_plane, true);
        } else {
            transition(list, &pair.image, slice, uav, src);
            transition(list, depth, slice, src, dst);
            copy_plane(list, pair, &pair.image, slice, pair.image_plane, true);
        }
        transition(list, &pair.transfer, 0, dst, src);
        if entering {
            copy_plane(list, pair, &pair.image, slice, pair.image_plane, false);
            transition(list, &pair.image, slice, dst, uav);
        } else {
            copy_plane(list, pair, depth, slice, pair.depth_plane, false);
            transition(list, &pair.image, slice, src, uav);
            transition(list, depth, slice, dst, barrier.after);
        }
        transition(list, &pair.transfer, 0, src, dst);
    }
}

// The primary uses the guest's enhanced layouts. The private float image and
// transfer buffer stay under the legacy barrier API for their whole lifetime.
#[derive(Clone, Copy)]
struct Scope(D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_LAYOUT);

fn texture_plane(
    api: &ID3D12GraphicsCommandList7,
    res: &ID3D12Resource,
    plane: u32,
    before: Scope,
    after: Scope,
    flags: D3D12_TEXTURE_BARRIER_FLAGS,
) {
    let barrier = D3D12_TEXTURE_BARRIER {
        SyncBefore: before.0,
        SyncAfter: after.0,
        AccessBefore: before.1,
        AccessAfter: after.1,
        LayoutBefore: before.2,
        LayoutAfter: after.2,
        pResource: core::mem::ManuallyDrop::new(None),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: plane, ..Default::default() },
        Flags: flags,
    };
    let mut barrier = barrier;
    // SAFETY: `barrier` is a local; writing the raw pointer leaves the `ManuallyDrop` field without taking a
    // reference, and `res` outlives the recorded barrier.
    unsafe {
        ptr::from_mut(&mut barrier.pResource).cast::<*mut c_void>().write(res.as_raw());
        api.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &barrier },
        }]);
    }
}

fn unordered(layout: D3D12_BARRIER_LAYOUT) -> bool {
    matches!(
        layout,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
            | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
    )
}

fn selected_range(
    slices: u32,
    planes: u32,
    range: &D3D12_BARRIER_SUBRESOURCE_RANGE,
) -> windows::core::Result<(std::ops::Range<u32>, bool, bool)> {
    match (range.NumMipLevels, range.IndexOrFirstMipLevel) {
        (0, u32::MAX) => Ok((0..slices, true, planes == 2)),
        (0, index) if index < slices => Ok((index..(index + 1), true, false)),
        (0, index) if planes == 2 && index < 2 * slices => {
            let slice = index - slices;
            Ok((slice..(slice + 1), false, true))
        }
        (1, 0) => {
            if range.NumArraySlices == 0
                || range.FirstArraySlice.checked_add(range.NumArraySlices).is_none_or(|end| end > slices)
                || range.NumPlanes == 0
                || range.FirstPlane.checked_add(range.NumPlanes).is_none_or(|end| end > planes)
            {
                return Err(E_INVALIDARG.into());
            }
            Ok((
                range.FirstArraySlice..(range.FirstArraySlice + range.NumArraySlices),
                range.FirstPlane == 0,
                range.FirstPlane + range.NumPlanes == 2,
            ))
        }
        _ => Err(E_INVALIDARG.into()),
    }
}

pub(super) fn enhanced_handoff(
    api: &ID3D12GraphicsCommandList7,
    depth: &ID3D12Resource,
    pair: &Pair,
    b: &D3D12_TEXTURE_BARRIER,
) -> windows::core::Result<bool> {
    use windows::Win32::Foundation::E_NOTIMPL;
    let before = Scope(b.SyncBefore, b.AccessBefore, b.LayoutBefore);
    let after = Scope(b.SyncAfter, b.AccessAfter, b.LayoutAfter);
    let from_uav = unordered(before.2);
    let to_uav = unordered(after.2);
    if (!from_uav && before.1.contains(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS))
        || (!to_uav && after.1.contains(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS))
    {
        // A queue-common layout allowing both UAV and SRV accesses cannot keep
        // the two independent surfaces coherent within a single dispatch.
        return Err(E_NOTIMPL.into());
    }
    if !from_uav && !to_uav {
        return Ok(false);
    }
    if before.0 == D3D12_BARRIER_SYNC_SPLIT
        || after.0 == D3D12_BARRIER_SYNC_SPLIT
        || (b.Flags != D3D12_TEXTURE_BARRIER_FLAG_NONE && b.Flags != D3D12_TEXTURE_BARRIER_FLAG_DISCARD)
    {
        return Err(E_NOTIMPL.into());
    }
    let (slices, float, stencil) = selected_range(pair.slices, pair.planes, &b.Subresources)?;
    let none = D3D12_TEXTURE_BARRIER_FLAG_NONE;
    let common = Scope(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_COMMON);
    let source = Scope(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    let dest = Scope(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST);
    // The guest's sync scopes may name work unrelated to the two private
    // resources. Keep the execution dependency across the injected copies.
    let sync = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    let global = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &sync },
    };
    // SAFETY: `global` and the barrier it points at are locals that outlive the call.
    unsafe {
        api.Barrier(&[global]);
    }
    if stencil && from_uav != to_uav {
        for slice in slices.clone() {
            texture_plane(
                api,
                depth,
                pair.slices + slice,
                if from_uav { common } else { before },
                if to_uav { common } else { after },
                b.Flags,
            );
        }
    }
    if float && from_uav != to_uav {
        let list: &ID3D12GraphicsCommandList = api;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let dst = D3D12_RESOURCE_STATE_COPY_DEST;
        if b.Flags == D3D12_TEXTURE_BARRIER_FLAG_DISCARD
            || before.2 == D3D12_BARRIER_LAYOUT_UNDEFINED
            || after.2 == D3D12_BARRIER_LAYOUT_UNDEFINED
        {
            for slice in slices {
                texture_plane(
                    api,
                    depth,
                    slice,
                    if from_uav { source } else { before },
                    if to_uav { source } else { after },
                    b.Flags,
                );
            }
        } else {
            for slice in slices {
                let (read, read_plane, write, write_plane, image_copy_state) = if to_uav {
                    texture_plane(api, depth, slice, before, source, none);
                    (depth, pair.depth_plane, &pair.image, pair.image_plane, dst)
                } else {
                    texture_plane(api, depth, slice, source, dest, none);
                    (&pair.image, pair.image_plane, depth, pair.depth_plane, src)
                };
                transition(list, &pair.image, slice, uav, image_copy_state);
                copy_plane(list, pair, read, slice, read_plane, true);
                transition(list, &pair.transfer, 0, dst, src);
                copy_plane(list, pair, write, slice, write_plane, false);
                transition(list, &pair.transfer, 0, src, dst);
                transition(list, &pair.image, slice, image_copy_state, uav);
                if from_uav {
                    texture_plane(api, depth, slice, dest, after, none);
                }
            }
        }
    }
    // SAFETY: `global` and the barrier it points at are locals that outlive the call.
    unsafe {
        api.Barrier(&[global]);
    }
    Ok(true)
}

#[cfg(test)]
#[path = "../tests/commands/depth.rs"]
mod tests;
