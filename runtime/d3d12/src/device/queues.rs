//! Creating command queues and command lists.
use super::*;

/// # Safety
///
/// `out` must be writable for the created interface pointer.
pub(super) unsafe fn make_queue(this: &Device, desc: &D3D12_COMMAND_QUEUE_DESC, out: Out) -> HRESULT {
    // SAFETY: the native device is live, and `desc` is a queue description for the call.
    match unsafe { this.native.CreateCommandQueue(desc) } {
        // SAFETY: `out` is writable (`# Safety`), and the identity is this device's, as `wrap_command_queue`
        // requires.
        Ok(native) => unsafe { wrap_command_queue(native, &identity(this), this.state.device11_queue, out) },
        Err(error) => error.code(),
    }
}

pub(super) fn supported_queue_kind(kind: D3D12_COMMAND_LIST_TYPE) -> bool {
    matches!(kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE | D3D12_COMMAND_LIST_TYPE_COPY)
}

pub(super) fn unsupported_queue(slot: u32, words: [u32; 4]) -> HRESULT {
    use windows::Win32::System::Diagnostics::Debug::OutputDebugStringA;
    use windows::core::PCSTR;
    let message = format!("Project TuxBox: unsupported queue descriptor at slot {slot}, words {words:x?}\n\0");
    // SAFETY: `message` ends in a NUL (formatted above) and outlives the call.
    unsafe { OutputDebugStringA(PCSTR(message.as_ptr())) };
    E_NOTIMPL
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_queue(
    this: &Device,
    desc: *const D3D12_COMMAND_QUEUE_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12CommandQueue>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `desc` is null or the title's queue description (the proxy contract).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if !supported_queue_kind(desc.Type)
        || !matches!(
            D3D12_COMMAND_QUEUE_PRIORITY(desc.Priority),
            D3D12_COMMAND_QUEUE_PRIORITY_NORMAL
                | D3D12_COMMAND_QUEUE_PRIORITY_HIGH
                | D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME
        )
        || !matches!(desc.Flags, D3D12_COMMAND_QUEUE_FLAG_NONE | D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT)
        || desc.NodeMask > 1
    {
        return unsupported_queue(
            8,
            [desc.Type.0.cast_unsigned(), desc.Priority.cast_unsigned(), desc.Flags.0.cast_unsigned(), desc.NodeMask],
        );
    }
    // SAFETY: `out` was checked above, as `make_queue` requires.
    unsafe { make_queue(this, desc, out) }
}

// Slot 48's field order differs from the desktop queue descriptor.
#[repr(C)]
pub(super) struct ComputeQueueDesc {
    pub(super) kind: D3D12_COMMAND_LIST_TYPE,
    pub(super) flags: u32,
    pub(super) engine_or_pipe_index: u32,
    pub(super) queue_index: u32,
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_queue_x(
    this: &Device,
    desc: *const ComputeQueueDesc,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12CommandQueue>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `desc` is null or the title's compute queue description (the proxy contract).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    // Scarlett has six compute queues on pipe 0, three on pipe 1 and four
    // each on pipes 2 and 3. Older guest profiles keep their existing mapping.
    let last_queue = match desc.engine_or_pipe_index {
        0 => 5,
        1 => 2,
        _ => 3,
    };
    if desc.kind != D3D12_COMMAND_LIST_TYPE_COMPUTE
        || desc.flags != 0
        || desc.engine_or_pipe_index > 3
        || (this.state.device11_queue && desc.queue_index > last_queue)
    {
        return unsupported_queue(
            48,
            [desc.kind.0.cast_unsigned(), desc.flags, desc.engine_or_pipe_index, desc.queue_index],
        );
    }
    let native = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        // The guest selects a logical compute queue on this adapter. Each
        // creation already returns a separate host command queue.
        ..Default::default()
    };
    // SAFETY: `native` is a local description and `out` was checked above, as `make_queue` requires.
    unsafe { make_queue(this, &native, out) }
}

#[repr(C)]
pub(super) struct ListDesc {
    pub(super) kind: D3D12_COMMAND_LIST_TYPE,
    pub(super) reserved1: u32,
    pub(super) node_mask: u32,
    pub(super) reserved3: u32,
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_list_x(
    this: &Device,
    desc: *const ListDesc,
    guest_allocator: *mut c_void,
    initial: *mut c_void,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` is null or points to a GUID (the proxy contract).
    let compact = unsafe { iid.as_ref() } == Some(&media::DMA_IID);
    // SAFETY: `iid` is null or points to a GUID (the proxy contract).
    let extended = unsafe { iid.as_ref() } == Some(&crate::commands::LIST6);
    let host_iid = ID3D12GraphicsCommandList::IID;
    // SAFETY: the IID is a static or the title's, and `out` is null or valid (the proxy contract), as
    // `check_output` requires.
    let status =
        unsafe { check_output::<ID3D12GraphicsCommandList>(if compact || extended { &host_iid } else { iid }, out) };
    if status.is_err() {
        return status;
    }
    if compact
        // SAFETY: `desc` is null or the title's list description (the proxy contract).
        && unsafe { desc.as_ref() }.is_none_or(|desc| desc.kind != D3D12_COMMAND_LIST_TYPE_COPY)
    {
        return windows::Win32::Foundation::E_NOINTERFACE;
    }
    let parent = identity(this);
    let (Some(desc), Some(allocator)) =
        // SAFETY: `desc` is null or the title's list description, and `guest_allocator` null or a live guest
        // COM object (the proxy contract); the identity is this device's, as `allocator` requires.
        (unsafe { (desc.as_ref(), allocator(guest_allocator, parent.as_raw())) })
    else {
        return E_INVALIDARG;
    };
    // Electra's compact DMA list at RVA 0x19849c3 selects the default node
    // with {COPY,0,0,0}. Both default and explicit node one target node zero.
    let valid_node = desc.node_mask == 1 || (compact && desc.node_mask == 0);
    // The profiled title creates standard graphics lists with the console recording flags
    // 0x6. The host owns the command stream storage in either mode.
    let supported_flags = desc.reserved1 == 0 || (!compact && desc.reserved1 == 6) || (extended && desc.reserved1 == 2);
    if !supported_queue_kind(desc.kind) || !supported_flags || !valid_node || desc.reserved3 != 0 {
        return E_NOTIMPL;
    }
    // SAFETY: the caller keeps its optional pipeline alive throughout creation.
    let initial = match unsafe { compute::pipeline(initial, parent.as_raw()) } {
        Ok(initial) => initial,
        Err(error) => return error,
    };
    let initial = initial.map(super::late_pipeline::current);
    // SAFETY: the native device and allocator are live, and the initial pipeline is null or live.
    let list: ID3D12GraphicsCommandList = match unsafe {
        this.native.CreateCommandList(
            desc.node_mask,
            desc.kind,
            &allocator.native,
            initial.map(|(pipeline, _)| pipeline),
        )
    } {
        Ok(list) => list,
        Err(error) => return error.code(),
    };
    // Hold an empty native recording ready for a close-first guest, releasing
    // the allocator so reset-first callers can rewind it before their list.
    // SAFETY: `list` was created open above and is closed once.
    if let Err(error) = unsafe { list.Close() } {
        return error.code();
    }
    // SAFETY: `out` was checked above, the allocator is this device's, and the identity is this device's, as
    // `wrap_command_list` requires.
    unsafe {
        wrap_command_list(
            list,
            allocator,
            initial,
            &parent,
            compact,
            extended,
            this.state.device11_queue,
            &this.state.timer_pool,
            out,
        )
    }
}
