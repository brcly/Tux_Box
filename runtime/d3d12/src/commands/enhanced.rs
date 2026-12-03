//! The Series barrier groups have the desktop layout with guest COM resource pointers.
use super::*;

fn guest_pointer(field: &mem::ManuallyDrop<Option<ID3D12Resource>>) -> Result<*mut c_void, HRESULT> {
    field.as_ref().map(Interface::as_raw).ok_or(E_INVALIDARG)
}

fn borrow_resource(field: &mut mem::ManuallyDrop<Option<ID3D12Resource>>, native: &ID3D12Resource) {
    // Desktop D3D12 borrows the COM pointer for the duration of the call.
    // SAFETY: `Option<ID3D12Resource>` is one nullable COM pointer, so the field holds exactly one pointer;
    // being `ManuallyDrop`, the borrowed pointer is never released, and its guest proxy keeps it alive.
    unsafe { ptr::from_mut(field).cast::<*mut c_void>().write(native.as_raw()) };
}

fn texture_group(api: &ID3D12GraphicsCommandList7, items: &[D3D12_TEXTURE_BARRIER]) {
    if !items.is_empty() {
        // SAFETY: every barrier names a live native resource borrowed from its guest proxy, and `api` is
        // open.
        unsafe {
            api.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: u32::try_from(items.len()).expect("a batch of barriers"),
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: items.as_ptr() },
            }]);
        }
    }
}

/// # Safety
///
/// Each group must point at `NumBarriers` readable barriers of its type, naming live guest resources of the
/// list's device.
unsafe fn record(
    list: &List,
    native: &ID3D12GraphicsCommandList7,
    groups: &[D3D12_BARRIER_GROUP],
) -> Result<(bool, bool), HRESULT> {
    let owner = parent(&list.parent);
    let mut split = false;
    let mut copied_depth = false;
    let is_split = |before, after| before == D3D12_BARRIER_SYNC_SPLIT || after == D3D12_BARRIER_SYNC_SPLIT;
    for group in groups {
        let count = group.NumBarriers as usize;
        // SAFETY: every group's union is one array pointer, so reading it as any variant reads that pointer.
        if count == 0 || unsafe { group.Anonymous.pGlobalBarriers.is_null() } {
            return Err(E_INVALIDARG);
        }
        match group.Type {
            D3D12_BARRIER_TYPE_GLOBAL => {
                // SAFETY: the group holds `count` global barriers (`# Safety`).
                let globals = unsafe { slice::from_raw_parts(group.Anonymous.pGlobalBarriers, count) };
                split |= globals.iter().any(|item| is_split(item.SyncBefore, item.SyncAfter));
                // SAFETY: the validated group names no resources.
                unsafe { native.Barrier(slice::from_ref(group)) };
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                let mut barriers = Vec::new();
                barriers.try_reserve_exact(count).map_err(|_| E_OUTOFMEMORY)?;
                // SAFETY: a buffer group's union holds its non-null array of `count` barriers (checked above,
                // `# Safety`).
                for item in unsafe { slice::from_raw_parts(group.Anonymous.pBufferBarriers, count) } {
                    split |= is_split(item.SyncBefore, item.SyncAfter);
                    let resource =
                        // SAFETY: the barrier's resource is a live guest resource (the proxy contract), and
                        // `owner` the list's device (commands module docs).
                        unsafe { device::resource_proxy(guest_pointer(&item.pResource)?, owner) }
                            .ok_or(E_INVALIDARG)?;
                    // SAFETY: `item` is a valid barrier; the copy's resource is replaced by a borrowed
                    // pointer below, and `ManuallyDrop` keeps either copy from releasing it.
                    let mut item = unsafe { ptr::read(item) };
                    if let Some((delta, len)) = resource.state.buffer_window() {
                        let size = if item.Size == u64::MAX && item.Offset == 0 { len } else { item.Size };
                        if size == 0 || item.Offset.checked_add(size).is_none_or(|end| end > len) {
                            return Err(E_INVALIDARG);
                        }
                        let host_end = delta
                            .checked_add(item.Offset)
                            .and_then(|offset| offset.checked_add(size))
                            .ok_or(E_INVALIDARG)?;
                        // SAFETY: the native resource is live; `GetDesc` only reads it.
                        if host_end > unsafe { resource.native.GetDesc() }.Width {
                            return Err(E_INVALIDARG);
                        }
                        if item.SyncBefore == D3D12_BARRIER_SYNC_SPLIT
                            || item.SyncAfter == D3D12_BARRIER_SYNC_SPLIT
                            || item.AccessBefore == D3D12_BARRIER_ACCESS_NO_ACCESS
                            || item.AccessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS
                        {
                            return Err(E_NOTIMPL);
                        }
                        // Desktop buffer barriers require the whole resource. A
                        // wider memory dependency also orders the guest window.
                        // Splitting or deactivating it could affect a neighbour.
                        item.Offset = 0;
                        item.Size = u64::MAX;
                    }
                    borrow_resource(&mut item.pResource, &resource.native);
                    barriers.push(item);
                }
                // SAFETY: every barrier names a live native resource borrowed from its guest proxy, and
                // `native` is open.
                unsafe {
                    native.Barrier(&[D3D12_BARRIER_GROUP {
                        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
                        ..*group
                    }]);
                }
            }
            D3D12_BARRIER_TYPE_TEXTURE => {
                let mut barriers = Vec::new();
                barriers.try_reserve_exact(count).map_err(|_| E_OUTOFMEMORY)?;
                for item in
                    // SAFETY: a texture group's union holds its non-null array of `count` barriers (checked
                    // above, `# Safety`).
                    unsafe { slice::from_raw_parts(group.Anonymous.pTextureBarriers, count) }
                {
                    split |= is_split(item.SyncBefore, item.SyncAfter);
                    let resource =
                        // SAFETY: the barrier's resource is a live guest resource (the proxy contract), and
                        // `owner` the list's device (commands module docs).
                        unsafe { device::resource_proxy(guest_pointer(&item.pResource)?, owner) }
                            .ok_or(E_INVALIDARG)?;
                    if let Some(pair) = resource.state.depth() {
                        // Copies belong between the preceding and following barriers.
                        texture_group(native, &barriers);
                        barriers.clear();
                        if depth::enhanced_handoff(native, &resource.native, pair, item)
                            .map_err(|error| error.code())?
                        {
                            copied_depth = true;
                            continue;
                        }
                    }
                    // SAFETY: `item` is a valid barrier; the copy's resource is replaced by a borrowed
                    // pointer below, and `ManuallyDrop` keeps either copy from releasing it.
                    let mut item = unsafe { ptr::read(item) };
                    borrow_resource(&mut item.pResource, &resource.native);
                    if resource.state.unbacked_uav() {
                        // The host depth image has no unordered access; see unbacked_uav.
                        item.LayoutBefore = device::format::host_layout(item.LayoutBefore);
                        item.LayoutAfter = device::format::host_layout(item.LayoutAfter);
                        item.AccessBefore &= !D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
                        item.AccessAfter &= !D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
                    }
                    if resource.state.placed().is_some() {
                        // Simultaneous-access textures share COMMON across all uses.
                        if item.LayoutBefore != D3D12_BARRIER_LAYOUT_UNDEFINED {
                            item.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
                        }
                        if item.LayoutAfter != D3D12_BARRIER_LAYOUT_UNDEFINED {
                            item.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
                        }
                    }
                    barriers.push(item);
                }
                texture_group(native, &barriers);
            }
            _ => return Err(E_NOTIMPL),
        }
    }
    Ok((split, copied_depth))
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn barrier(list: &List, count: u32, groups: *const D3D12_BARRIER_GROUP) {
    let mut state = recording(list);
    if count == 0 || !state.prepare_state() {
        return;
    }
    state.active.has_commands = true;
    if groups.is_null() {
        state.error = E_INVALIDARG;
        return;
    }
    let Some(native) = state.enhanced_barriers().cloned() else {
        state.error = E_NOTIMPL;
        return;
    };
    // SAFETY: `groups` is non-null (checked above) and holds `count` groups (the proxy contract).
    let groups = unsafe { slice::from_raw_parts(groups, count as usize) };
    // SAFETY: each group points at `NumBarriers` barriers of its type (the proxy contract), as `record`
    // requires.
    match unsafe { record(list, &native, groups) } {
        Ok((split, copied_depth)) => {
            state.single_scope |= split;
            if copied_depth {
                state.phase_command = placement::PhaseCommand::Other;
            }
            // SAFETY: record checked each group's count and pointer.
            unsafe { state.active.indirect.groups(groups) };
        }
        Err(error) => {
            crate::diagnostics::recording_error(format_args!("enhanced resource barrier group ({error:?})"));
            state.error = error;
        }
    }
}
