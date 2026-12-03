//! Resource barriers and cache flushes.
use super::*;

impl RecordedBarrier {
    /// # Safety
    ///
    /// The type tag must identify the initialized barrier payload.
    unsafe fn track_indirect(&self, order: &mut indirect_order::Order) {
        // SAFETY: all variants start with the tag. Only transitions initialize
        // the state fields at the end of the union.
        unsafe {
            if self.kind == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                order.transition(self.kind, self.transition.flags, self.transition.after);
            }
        }
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn transition(list: &List, count: u32, barriers: *const D3D12_RESOURCE_BARRIER) {
    let mut state = recording(list);
    if !state.prepare_state() || count == 0 {
        return;
    }
    let had_commands = state.active.has_commands;
    state.active.has_commands = true;
    if barriers.is_null() {
        state.error = E_INVALIDARG;
        return;
    }
    // The guest supplies count readable barriers. Read a transition payload
    // only after checking the union tag.
    // SAFETY: `barriers` was checked non-null and holds the title's `count` barriers (`# Safety`).
    let guest = unsafe { slice::from_raw_parts(barriers, count as usize) };
    state.single_scope |= guest.iter().any(|barrier| {
        barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && barrier.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE
    });
    let mut alias_switch = false;
    let mut copied_depth = false;
    let cmd = state.native().clone();
    let indirect = core::cell::Cell::new(state.active.indirect);
    let result = translate_batch(
        guest,
        Vec::new(),
        |barrier, handoffs| {
            if barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING && barrier.Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE
            {
                // SAFETY: every arm of this union is plain data (integers or an optional interface pointer
                // the title supplied), so reading the arm its type names is defined.
                let alias = unsafe { &barrier.Anonymous.Aliasing };
                let operand = |guest: &Option<ID3D12Resource>| {
                    let Some(object) = guest else { return Ok(AliasOperand::Other(ptr::null_mut())) };
                    // SAFETY: the guest supplied a live resource of this list's device.
                    let resource =
                        unsafe { device::resource_proxy(object.as_raw(), parent(&list.parent)) }.ok_or(E_INVALIDARG)?;
                    let host = resource.native.as_raw();
                    Ok::<_, HRESULT>(
                        if let Some(pages) = resource.state.placed().and_then(|texture| texture.queue_backing()) {
                            AliasOperand::Texture { host, pages: pages.as_raw() }
                        } else if matches!(&*resource.state, device::Backing::Addressed(_, desc) if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
                        {
                            AliasOperand::Buffer(host)
                        } else {
                            AliasOperand::Other(host)
                        },
                    )
                };
                let (before, after, handoff) =
                    alias_pair(operand(&alias.pResourceBefore)?, operand(&alias.pResourceAfter)?);
                alias_switch |= handoff;
                return Ok(RecordedBarrier {
                    aliasing: AliasingBarrier { kind: barrier.Type, flags: barrier.Flags, before, after },
                });
            }
            if barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV && barrier.Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE {
                // A null UAV orders all UAV accesses. Only the first pointer of
                // this union member is initialized by the guest.
                // SAFETY: every arm of this union is plain data (integers or an optional interface pointer
                // the title supplied), so reading the arm its type names is defined.
                let guest = unsafe { &barrier.Anonymous.UAV.pResource };
                let resource = match guest.as_ref() {
                    Some(object) => {
                        // SAFETY: the UAV names a live COM object the title passed (`# Safety`), and
                        // `parent(&list.parent)` is the list's live guest device (`commands` module docs), as
                        // `resource_proxy` requires.
                        let r = unsafe { device::resource_proxy(object.as_raw(), parent(&list.parent)) }
                            .ok_or(E_INVALIDARG)?;
                        if device::blas::is_structure(r) {
                            // A guest AS pool may contain individually relocated structures.
                            // Order their host writes even when the barrier was recorded first.
                            ptr::null_mut()
                        } else {
                            r.state.depth().map_or(&r.native, |pair| &pair.image).as_raw()
                        }
                    }
                    None => ptr::null_mut(),
                };
                return Ok(RecordedBarrier {
                    transition: TransitionBarrier {
                        kind: barrier.Type,
                        flags: barrier.Flags,
                        resource,
                        ..Default::default()
                    },
                });
            }
            if barrier.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
                || !matches!(
                    barrier.Flags,
                    D3D12_RESOURCE_BARRIER_FLAG_NONE
                        | D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY
                        | D3D12_RESOURCE_BARRIER_FLAG_END_ONLY
                )
            {
                crate::diagnostics::recording_error(format_args!(
                    "resource barrier type {} flags {:#x}",
                    barrier.Type.0, barrier.Flags.0
                ));
                return Err(E_NOTIMPL);
            }
            // SAFETY: the barrier's type is TRANSITION (checked above), and `TransitionBarrier` mirrors
            // D3D12_RESOURCE_BARRIER's transition layout; the read copies it.
            let mut host = unsafe { ptr::from_ref(barrier).cast::<TransitionBarrier>().read() };
            // SAFETY: the object is null or a live COM object the title passed (`# Safety`), and
            // `parent(&list.parent)` is the list's live guest device (`commands` module docs), as the lookup
            // requires.
            let resource =
                unsafe { device::resource_proxy(host.resource, parent(&list.parent)) }.ok_or(E_INVALIDARG)?;
            let different = host.before != host.after;
            let needs_dimension = (host.before.0 | host.after.0) & device::BUFFER_READ_BITS != 0;
            let texture = needs_dimension
                // SAFETY: the resource is live; the call only reads its description.
                && unsafe { resource.native.GetDesc().Dimension }
                    != D3D12_RESOURCE_DIMENSION_BUFFER;
            host.before = device::host_state(host.before, texture);
            host.after = device::host_state(host.after, texture);
            if resource.state.unbacked_uav() {
                // The host depth image has no unordered access; see unbacked_uav.
                for state in [&mut host.before, &mut host.after] {
                    if *state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                        *state = D3D12_RESOURCE_STATE_COMMON;
                    }
                }
            }
            if let Some(pair) = resource.state.depth()
                && (host.before == D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                    || host.after == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            {
                if host.subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                    && host.subresource >= pair.slices * pair.planes
                {
                    return Err(E_INVALIDARG);
                }
                if host.flags != D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY && different {
                    handoffs.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
                    // SAFETY: `barrier` is an element of `guest`, the slice that starts at `barriers`, so
                    // both lie in one allocation.
                    let index = unsafe { ptr::from_ref(barrier).offset_from(barriers) }.cast_unsigned();
                    handoffs.push((index, &resource.native, pair));
                    copied_depth = true;
                }
                host.resource = ptr::null_mut();
            } else if let Some(placed) = resource.state.placed() {
                if !placement::supported_state(host.before, placed.flags())
                    || !placement::supported_state(host.after, placed.flags())
                {
                    crate::diagnostics::recording_error(format_args!(
                        "placed texture transition {:#x} to {:#x}",
                        host.before.0, host.after.0
                    ));
                    return Err(E_NOTIMPL);
                }
                // Read promotions can accumulate implicitly. An explicit barrier
                // orders writes against other uses within the same batch.
                host.resource = if different
                    && [host.before, host.after].iter().any(|state| {
                        matches!(*state, D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_RENDER_TARGET)
                    }) {
                    resource.native.as_raw()
                } else {
                    ptr::null_mut()
                };
            } else if different && host.before == host.after {
                host.resource = ptr::null_mut();
            } else {
                host.resource = resource.native.as_raw();
            }
            Ok(RecordedBarrier { transition: host })
        },
        // SAFETY: each host barrier has the initialized payload its type names.
        // Its borrowed resources are live and `cmd` is open.
        |host, handoffs| unsafe {
            let mut handoffs = handoffs.into_iter().peekable();
            let mut first = 0;
            let submit = |run: &[RecordedBarrier]| {
                let mut order = indirect.get();
                for b in run {
                    b.track_indirect(&mut order);
                }
                indirect.set(order);
                if !run.is_empty() {
                    (cmd.vtable().ResourceBarrier)(
                        cmd.as_raw(),
                        u32::try_from(run.len()).expect("a short list"),
                        run.as_ptr().cast(),
                    );
                }
            };
            for (index, barrier) in host.iter().enumerate() {
                if barrier.kind == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && barrier.transition.resource.is_null() {
                    submit(&host[first..index]);
                    if let Some((_, resource, pair)) = handoffs.next_if(|(at, _, _)| *at == index) {
                        depth::handoff(&cmd, resource, pair, &barrier.transition);
                    }
                    first = index + 1;
                }
            }
            submit(&host[first..]);
            Ok(())
        },
    );
    state.active.indirect = indirect.get();
    if copied_depth {
        state.phase_command = placement::PhaseCommand::Other;
    }
    if let Err(error) = result {
        state.error = error;
    } else if alias_switch
        && had_commands
        && state.can_split_for_alias()
        && let Err(error) = state.finish_alias_phase()
    {
        state.error = error.code();
    }
}

pub(super) fn enhanced_barriers(native: &ID3D12GraphicsCommandList) -> Option<ID3D12GraphicsCommandList7> {
    if !matches!(
        // SAFETY: the list is live; the call only reads its type.
        unsafe { native.GetType() },
        D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE
    ) {
        return None;
    }
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: the feature record is a local of the size passed.
    unsafe { native.GetDevice(&mut device) }.ok()?;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: `options` is a local of the size passed.
    unsafe {
        device?.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            ptr::from_mut(&mut options).cast(),
            u32::try_from(size_of_val(&options)).expect("a small record"),
        )
    }
    .ok()?;
    if options.EnhancedBarriersSupported.as_bool() { native.cast().ok() } else { None }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn flush_texture_cache(list: &List, mask: u32, address: u64, bytes: u64) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    // The mask selects the caches to flush. Both can use the same host
    // global memory barrier, which also covers subranges and empty ranges.
    if !matches!(mask, 0xc0_0000 | 0x3000) {
        crate::diagnostics::recording_error(format_args!(
            "texture cache flush mask {mask:#x} address {address:#x} bytes {bytes:#x}"
        ));
        state.error = E_NOTIMPL;
        return;
    }
    if address.checked_add(bytes).is_none() {
        crate::diagnostics::recording_error(format_args!(
            "overflowing texture cache flush address {address:#x} bytes {bytes:#x}"
        ));
        state.error = E_INVALIDARG;
        return;
    }
    if address != 0 || bytes != 0xff_ffff_ff00 {
        static RANGE_FLUSH: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&RANGE_FLUSH, || {
            format!("texture cache range flush mask {mask:#x} address {address:#x} bytes {bytes:#x}")
        });
    }
    global_cache_barrier(&mut state);
}

// The extended list accepts separate cache/engine masks before the VA range.
// A host global barrier covers the full range and every participating stage.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn extended_cache_barrier(
    list: &List,
    _cache: u32,
    _engines: u32,
    address: u64,
    bytes: u64,
) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    if address.checked_add(bytes).is_none() {
        state.error = E_INVALIDARG;
        return;
    }
    global_cache_barrier(&mut state);
}

pub(super) fn global_cache_barrier(state: &mut Recording) {
    let Some(native) = state.enhanced_barriers() else {
        if matches!(state.list_type, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE) {
            legacy_full_barrier(state);
            return;
        }
        crate::diagnostics::recording_error(format_args!("enhanced global barriers unavailable"));
        state.error = E_NOTIMPL;
        return;
    };
    let barrier = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
    };
    // SAFETY: the native open list consumes the stack-backed group during Barrier.
    unsafe { native.Barrier(&[group]) };
    state.active.indirect.barrier(barrier.SyncAfter, barrier.AccessAfter);
}

/// The closest legacy barrier to a global one, for a host without enhanced
/// barriers: a null UAV barrier orders every unordered access, and a null
/// aliasing barrier every resource's memory.
fn legacy_full_barrier(state: &mut Recording) {
    let barriers = [
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: core::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: core::mem::ManuallyDrop::new(None),
                }),
            },
        },
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: core::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: core::mem::ManuallyDrop::new(None),
                    pResourceAfter: core::mem::ManuallyDrop::new(None),
                }),
            },
        },
    ];
    // SAFETY: the active list is open; null resources hold no references to drop.
    unsafe { state.native().ResourceBarrier(&barriers) };
    static FIRST: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST, || {
        "no enhanced barriers: a cache barrier became null UAV and aliasing barriers".to_string()
    });
}

/// Make the next `ExecuteIndirect` read its arguments after everything
/// recorded so far (see `indirect_order`).
pub(super) fn order_indirect_reads(state: &mut Recording) {
    // A bundle takes no barriers; the list that executes it orders its reads.
    if state.list_type == D3D12_COMMAND_LIST_TYPE_BUNDLE {
        return;
    }
    let Some(native) = state.enhanced_barriers() else {
        static MISSING: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&MISSING, || {
            "ExecuteIndirect arguments are not ordered after earlier writes: no enhanced barriers".to_string()
        });
        return;
    };
    let barrier = indirect_order::barrier(state.list_type);
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
    };
    // SAFETY: the native open list consumes the stack-backed group during Barrier.
    unsafe { native.Barrier(&[group]) };
    state.active.indirect.barrier(barrier.SyncAfter, barrier.AccessAfter);
    static FIRST: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST, || {
        "recorded a barrier ordering ExecuteIndirect arguments after earlier writes".to_string()
    });
}

/// The desktop image is a conversion of the guest pages. When the title
/// switches between an image and a buffer, the resources that actually alias
/// are the two buffers. Activating the desktop image can invalidate its texels.
enum AliasOperand<T> {
    Other(T),
    Buffer(T),
    Texture { host: T, pages: T },
}

impl<T> AliasOperand<T> {
    fn host(self) -> T {
        match self {
            Self::Other(host) | Self::Buffer(host) | Self::Texture { host, .. } => host,
        }
    }
}

fn alias_pair<T>(before: AliasOperand<T>, after: AliasOperand<T>) -> (T, T, bool) {
    match (before, after) {
        (AliasOperand::Buffer(buffer), AliasOperand::Texture { pages, .. }) => (buffer, pages, true),
        (AliasOperand::Texture { pages, .. }, AliasOperand::Buffer(buffer)) => (pages, buffer, true),
        (before, after) => (before.host(), after.host(), false),
    }
}

#[cfg(test)]
#[path = "../tests/commands/barriers.rs"]
mod tests;
