//! Creating, mapping and describing resources and heaps.
use super::*;

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn map_resource(
    this: &Resource,
    subresource: u32,
    read: *const D3D12_RANGE,
    data: Out,
) -> HRESULT {
    let host = &this.native;
    if let Backing::Addressed(buffer, desc) = &this.state.backing
        && buffer.gpu_mapping.is_some()
    {
        // Map addresses the original CPU reservation even when the GPU tile
        // now points elsewhere. A GPU-only reservation has no CPU pointer.
        if subresource != 0
            // SAFETY: read is null or a readable range under the proxy contract.
            || buffer_map_range(0, desc.Width, unsafe { read.as_ref() }).is_none()
            || !heap::is_guest_readable(buffer.base as u64, usize::try_from(desc.Width).expect("64-bit usize"))
        {
            return E_INVALIDARG;
        }
        if !data.is_null() {
            // SAFETY: data is writable for a pointer under the proxy contract.
            unsafe { data.write(buffer.base as *mut c_void) };
        }
        return windows::Win32::Foundation::S_OK;
    }
    if let Backing::Placed(texture) = &this.state.backing {
        // The host image is device memory; its contents live at the guest address.
        let Some(address) = texture.guest_pointer(subresource) else { return E_INVALIDARG };
        if !data.is_null() {
            // SAFETY: `data` is non-null here and the title's writable output (`# Safety`).
            unsafe { data.write(address as *mut c_void) };
        }
        return windows::Win32::Foundation::S_OK;
    }
    let Some((offset, width)) = this.state.buffer_window() else {
        // SAFETY: the title's arguments pass through unchanged: `read` and `data` are null or valid as for
        // `Map` (`# Safety`).
        let hr = unsafe { (host.vtable().Map)(host.as_raw(), subresource, read, data) };
        if hr.is_err() {
            // SAFETY: the resource is live; the call only reads its description.
            let desc = unsafe { host.GetDesc() };
            let kind = match &this.state.backing {
                Backing::Native => "native",
                Backing::ConsoleLayout(..) => "console-layout",
                Backing::Addressed(..) => "addressed",
                Backing::Placed(_) => "placed",
                Backing::Depth(_) => "depth",
                Backing::Translated(_) => "translated",
            };
            // SAFETY: `host` is a live resource; the query writes nothing.
            let heap = unsafe { host.GetHeapProperties(None, None) }.map(|_| ()).is_ok();
            crate::diagnostics::log_once(&std::sync::Once::new(), || {
                format!(
                    "Map failed {:#010x}: {kind} dim={} {}x{}x{} format={} layout={:#x} flags={:#x} subresource={subresource} heap-properties={heap} title RVA {:#x}",
                    hr.0,
                    desc.Dimension.0,
                    desc.Width,
                    desc.Height,
                    desc.DepthOrArraySize,
                    desc.Format.0,
                    desc.Layout.0,
                    desc.Flags.0,
                    crate::survey::title_rva().unwrap_or(0)
                )
            });
        }
        return hr;
    };
    // SAFETY: `read` is null or the title's range (`# Safety`).
    let Some(range) = buffer_map_range(offset, width, unsafe { read.as_ref() }) else {
        return E_INVALIDARG;
    };
    // SAFETY: `range` is a local and `data` is null or the title's writable output (`# Safety`).
    let hr = unsafe { (host.vtable().Map)(host.as_raw(), subresource, &range, data) };
    if hr.is_ok() && !data.is_null() {
        // SAFETY: `Map` succeeded, so `*data` is the buffer's mapped start, and `offset` lies inside the
        // buffer (its window); `data` is the title's writable output (`# Safety`).
        unsafe { data.write((*data).byte_add(usize::try_from(offset).expect("64-bit usize"))) };
    }
    hr
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn unmap_resource(this: &Resource, subresource: u32, written: *const D3D12_RANGE) {
    let host = &this.native;
    if let Backing::Addressed(buffer, _) = &this.state.backing
        && buffer.gpu_mapping.is_some()
    {
        // The CPU mapping belongs to XMem. Map did not map the native resource.
        return;
    }
    if let Some(texture) = this.state.placed() {
        if texture.guest_pointer(subresource).is_some()
            // SAFETY: `written` is null or the title's range (`# Safety`).
            && unsafe { written.as_ref() }.is_none_or(|range| range.End > range.Begin)
            && let Some(parent) = &this.parent
        {
            // SAFETY: resource proxies are created with a retained guest device.
            let device = unsafe { &*parent.as_raw().cast::<Device>() };
            if device.state.device11_queue
                && let Err(error) = device.state.placements.finish_cpu_write(texture)
            {
                crate::diagnostics::recording_error(format_args!("placed texture Unmap upload: {error}"));
            }
        }
        return;
    }
    let window;
    let written = if let Some((offset, width)) = this.state.buffer_window() {
        // SAFETY: `written` is null or the title's range (`# Safety`).
        window = buffer_map_range(offset, width, unsafe { written.as_ref() })
            .unwrap_or_else(|| crate::proxy::fail_call(format_args!("placed buffer Unmap range outside the resource")));
        &window
    } else {
        written
    };
    // SAFETY: `written` is null or the title's range (`# Safety`), passed through to `Unmap`.
    unsafe { (host.vtable().Unmap)(host.as_raw(), subresource, written) }
}

pub(super) fn buffer_map_range(offset: u64, width: u64, range: Option<&D3D12_RANGE>) -> Option<D3D12_RANGE> {
    let (begin, end) = range.map_or((0, width), |r| (r.Begin as u64, r.End as u64));
    if begin >= end {
        return Some(D3D12_RANGE::default());
    }
    if end > width {
        return None;
    }
    Some(D3D12_RANGE {
        Begin: usize::try_from(offset + begin).expect("64-bit usize"),
        End: usize::try_from(offset + end).expect("64-bit usize"),
    })
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn resource_desc(
    this: &Resource,
    out: *mut D3D12_RESOURCE_DESC,
) -> *mut D3D12_RESOURCE_DESC {
    // SAFETY: `out` is the title's writable description (`# Safety`).
    unsafe {
        out.write(match &this.state.backing {
            Backing::Depth(pair) => pair.guest,
            Backing::Translated(guest) => *guest,
            Backing::Addressed(_, guest) => *guest,
            Backing::Placed(texture) => texture.desc,
            Backing::Native => this.native.GetDesc(),
            Backing::ConsoleLayout(layout, flags) => {
                D3D12_RESOURCE_DESC { Layout: *layout, Flags: *flags, ..this.native.GetDesc() }
            }
        })
    };
    out
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn heap_properties(
    this: &Resource,
    props: *mut D3D12_HEAP_PROPERTIES,
    flags: *mut D3D12_HEAP_FLAGS,
) -> HRESULT {
    let native = &this.native;
    // SAFETY: `props` and `flags` are null or the title's writable outputs (`# Safety`), passed through.
    unsafe { (native.vtable().GetHeapProperties)(native.as_raw(), props, flags) }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn gpu_address(this: &Resource) -> u64 {
    if let Backing::Addressed(buffer, _) = &this.state.backing {
        return buffer.base as u64;
    }
    if let Some(placed) = this.state.placed() {
        return placed.address;
    }
    // SAFETY: the resource is live; the call only reads its description.
    let desc = unsafe { this.native.GetDesc() };
    this.state
        .texture_address
        .get_or_init(|| {
            let owner = this.parent.as_ref().expect("resource belongs to a device");
            // SAFETY: `owner` is this proxy's guest device (the proxy contract), whose controlling unknown begins
            // the `Device`.
            let device = unsafe { &*owner.as_raw().cast::<Device>() };
            if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                // SAFETY: the resource is live; the call only reads its GPU address.
                let address = usize::try_from(unsafe { this.native.GetGPUVirtualAddress() }).expect("64-bit usize");
                views::TextureAddress::at(device, &this.native, address, false, None)
            } else {
                views::TextureAddress::register(device, &this.native, &desc)
            }
        })
        .base as u64
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_heap(
    this: &Device,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are the title's, null or valid (`# Safety`), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12DescriptorHeap>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `desc` is null or the title's heap description (`# Safety`).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.NumDescriptors == 0 {
        return E_INVALIDARG;
    }
    if !matches!(
        desc.Type,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            | D3D12_DESCRIPTOR_HEAP_TYPE_RTV
            | D3D12_DESCRIPTOR_HEAP_TYPE_DSV
    ) || !matches!(desc.Flags, D3D12_DESCRIPTOR_HEAP_FLAG_NONE | D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)
        || desc.NodeMask > 1
    {
        return E_NOTIMPL;
    }
    if desc.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        && matches!(desc.Type, D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
    {
        return E_INVALIDARG;
    }
    let visible =
        desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && desc.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    let most =
        (visible && desc.NumDescriptors > 1_000_000).then(|| descriptor_paging::most_visible_views(&this.native));
    let cap = std::env::var("TUXBOX_DESCRIPTOR_HEAP_LIMIT").ok().and_then(|v| v.trim().parse::<u32>().ok());
    let limit = if visible { visible_slots(desc.NumDescriptors, most, cap) } else { desc.NumDescriptors };
    if let Some(most) = most {
        crate::diagnostics::log(&format!(
            "shader-visible heap of {} descriptors: {limit} host slots (the driver allows {most})",
            desc.NumDescriptors
        ));
    }
    let needs_inline = this.state.device11_queue && desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (native, arena) = if desc.NumDescriptors > limit || needs_inline {
        match descriptor_paging::Arena::create(this, desc, limit) {
            Ok(arena) => (arena.visible().clone(), Some(arena)),
            Err(error) => return error.code(),
        }
    } else {
        // SAFETY: `desc` is the title's heap description (`# Safety`), checked non-null above.
        match unsafe { this.native.CreateDescriptorHeap::<ID3D12DescriptorHeap>(desc) } {
            Ok(native) => (native, None),
            Err(error) => return error.code(),
        }
    };
    let resident = arena.as_ref().map_or(limit, |arena| arena.visible_slots());
    let resident_desc = D3D12_DESCRIPTOR_HEAP_DESC { NumDescriptors: resident, ..*desc };
    let placed_views =
        this.state.placements.views.heap(&this.native, &native, &resident_desc, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    let state = DescriptorHeapState {
        desc: *desc,
        // SAFETY: `native` is a live descriptor heap; the call only reads its start handle.
        cpu_start: arena
            .as_ref()
            .map_or_else(|| unsafe { native.GetCPUDescriptorHandleForHeapStart().ptr }, |arena| arena.base()),
        arena,
        placed_views,
        _placed_targets: this.state.placements.targets.heap(
            &this.native,
            &native,
            &resident_desc,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        ),
        _imported_views: this.state.imported_views.heap(
            &this.native,
            &native,
            &resident_desc,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        ),
        _view_strides: this.state.view_strides.heap(
            &this.native,
            &native,
            &resident_desc,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        ),
        _scene_views: this.state.blas.views.heap(
            &this.native,
            &native,
            &resident_desc,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        ),
        _depth_views: this.state.depth_views.heap(
            &this.native,
            &native,
            &resident_desc,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        ),
    };
    // SAFETY: `out` was checked by `check_output` above and `HEAP` matches the heap proxy, as `wrap_pageable`
    // requires.
    unsafe { wrap_pageable(Ok(native), &HEAP, this, state, out) }
}

pub(crate) fn host_state(state: D3D12_RESOURCE_STATES, texture: bool) -> D3D12_RESOURCE_STATES {
    // Frosty's SetSRVs emits these two tagged read states, including on compute lists.
    let bits = match state.0 {
        0x1200_00c0 => 0xc0,
        0x1200_0040 => 0x40,
        other => other,
    };
    D3D12_RESOURCE_STATES(if texture { bits & !BUFFER_READ_BITS } else { bits })
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_resource<const EXTENDED: bool>(
    this: &Device,
    properties: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    guest_desc: *const D3D12_RESOURCE_DESC,
    initial: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are the title's, null or valid (`# Safety`), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12Resource>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `desc` is null or the title's heap description (`# Safety`).
    let (Some(heap), Some(desc)) = (unsafe { (properties.as_ref(), guest_desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    if !matches!(flags, D3D12_HEAP_FLAG_NONE | D3D12_HEAP_FLAG_ALLOW_DISPLAY)
        || !matches!(heap.Type, D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_READBACK | D3D12_HEAP_TYPE_UPLOAD)
        || !matches!(
            desc.Dimension,
            D3D12_RESOURCE_DIMENSION_BUFFER
                | D3D12_RESOURCE_DIMENSION_TEXTURE1D
                | D3D12_RESOURCE_DIMENSION_TEXTURE2D
                | D3D12_RESOURCE_DIMENSION_TEXTURE3D
        )
    {
        return E_NOTIMPL;
    }
    if flags == D3D12_HEAP_FLAG_ALLOW_DISPLAY
        && (heap.Type != D3D12_HEAP_TYPE_DEFAULT || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
    {
        return E_INVALIDARG;
    }
    let mut host_desc = *desc;
    let mut host_heap = *heap;
    let linear_readback = heap.Type == D3D12_HEAP_TYPE_READBACK
        && desc.Layout.0 == 0x100
        && desc.Flags.0 == 0x300001
        && desc.MipLevels == 1
        && desc.DepthOrArraySize == 1
        && placement::color_plane(desc).is_ok();
    if linear_readback {
        // Desktop READBACK heaps accept only buffers. A custom L0 heap can
        // host a CPU-readable color image while retaining its render-target view.
        host_heap.Type = D3D12_HEAP_TYPE_CUSTOM;
        host_heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        host_heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        host_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        host_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    }
    if EXTENDED {
        // Slot 76 extends the resource description at byte 52 (desktop padding).
        // The Scarlett upscaler writes DCC options there and a zero qword at 56.
        const _: () = assert!(core::mem::offset_of!(D3D12_RESOURCE_DESC, Flags) == 48);
        let bytes = guest_desc.cast::<u8>();
        // SAFETY: slot 76 passes the 64-byte Xbox description (`# Safety`), so bytes 52 to 64 are readable;
        // the reads are unaligned.
        let (dcc, extension) =
            unsafe { (bytes.add(52).cast::<u32>().read_unaligned(), bytes.add(56).cast::<u64>().read_unaligned()) };
        if !matches!(dcc, 0 | 1 | 3) || extension != 0 {
            return E_NOTIMPL;
        }
        use allocation::DCC_FLAGS;
        if desc.Layout.0 == 0x101 || desc.Flags.0 & DCC_FLAGS != 0 {
            // A private committed texture exposes its logical contents through
            // D3D12. The host driver chooses its tiling and compression.
            if flags != D3D12_HEAP_FLAG_NONE
                || heap.Type != D3D12_HEAP_TYPE_DEFAULT
                || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)
            {
                return E_NOTIMPL;
            }
            if desc.Layout.0 == 0x101 {
                host_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            }
            host_desc.Flags.0 &= !DCC_FLAGS;
        }
    }
    host_desc.Flags.0 &= format::HOST_FLAGS;
    let primary = depth::primary(desc);
    let initial = if depth::paired(desc) {
        if flags != D3D12_HEAP_FLAG_NONE || heap.Type != D3D12_HEAP_TYPE_DEFAULT {
            return E_NOTIMPL;
        }
        let Some(initial) = depth::host_initial_state(desc, initial) else {
            return E_NOTIMPL;
        };
        initial
    } else {
        let initial = format::host_initial_state(desc, initial);
        if primary.is_some()
            && (flags != D3D12_HEAP_FLAG_NONE
                || heap.Type != D3D12_HEAP_TYPE_DEFAULT
                || initial.contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
        {
            return E_NOTIMPL;
        }
        initial
    };
    // SAFETY: `clear` is null or the title's clear value (`# Safety`).
    let host_clear = unsafe { format::host_clear(clear) };
    let clear_ptr = host_clear.as_ref().map_or(clear, core::ptr::from_ref);
    let desc_for_host = primary.as_ref().unwrap_or(&host_desc);
    let host_initial = host_state(initial, desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
    let packed = allocation::packed_uav_formats(desc_for_host.Format, desc_for_host.Flags);
    let mut native = None;
    if !packed.is_empty() && !dxgi::supports_native_packed_uav(this, desc_for_host.Format) {
        let Ok(api) = this.native.cast::<ID3D12Device10>() else {
            return E_NOTIMPL;
        };
        if !allocation::valid_initial_texture_state(host_initial, desc_for_host.Flags) {
            return E_INVALIDARG;
        }
        let desc1 = allocation::resource_desc1(desc_for_host);
        // SAFETY: every pointer passed is a local or the title's optional clear value (`# Safety`), valid for
        // the call.
        if let Err(error) = unsafe {
            api.CreateCommittedResource3::<_, ID3D12Resource>(
                &host_heap,
                flags,
                &desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                clear_ptr.as_ref().map(core::ptr::from_ref),
                None,
                Some(packed),
                &mut native,
            )
        } {
            return error.code();
        }
        if let Some(res) = native.as_ref()
            && let Err(hr) = allocation::transition_initial_state(this, res, host_initial, desc_for_host.Flags)
        {
            return hr;
        }
    // SAFETY: every pointer passed is a local or the title's optional clear value (`# Safety`), valid for the
    // call.
    } else if let Err(error) = unsafe {
        this.native.CreateCommittedResource::<ID3D12Resource>(
            &host_heap,
            flags,
            desc_for_host,
            host_initial,
            Some(clear_ptr),
            &mut native,
        )
    } {
        return error.code();
    }
    if let Some(native) = native.as_ref() {
        heap::mark_committed(native, flags);
        super::charges::committed(&this.native, native, &host_heap, super::charges::Category::TitleCommitted);
    }
    if linear_readback {
        // SAFETY: `out` is null or the title's writable output (`# Safety`), as `depth::wrap` requires.
        return unsafe { depth::wrap::<true>(this, heap, desc, None, initial, native, out) };
    }
    // SAFETY: `out` is null or the title's writable output (`# Safety`), as `depth::wrap` requires.
    unsafe { depth::wrap::<EXTENDED>(this, heap, desc, primary.as_ref(), initial, native, out) }
}

/// Slots in the host's shader-visible heap for a title's shader-visible
/// CBV/SRV/UAV heap of `requested` descriptors. Past 1,000,000 a heap gets
/// what the driver allows (`most`), at least 1,000,000, but no more slots than
/// the heap bitmaps name one by one (`heap_writes::SLOTS`): a translated
/// program records a read or a store at a higher host index only as unknown,
/// and read residency then never keeps the texture it read. vkd3d-proton with
/// a descriptor heap allows 16,000,000 (488 MiB at 32 bytes, in BAR memory on
/// a resizable-BAR card) for a title asking for 1,245,184.
/// `TUXBOX_DESCRIPTOR_HEAP_LIMIT` (`cap`) lowers it further.
pub(super) fn visible_slots(requested: u32, most: Option<u32>, cap: Option<u32>) -> u32 {
    let slots = most.map_or(requested, |most| most.clamp(1_000_000, tuxbox_dxbc::heap_writes::SLOTS));
    cap.filter(|&cap| cap > 0).map_or(slots, |cap| slots.min(cap))
}

#[cfg(test)]
#[path = "../tests/device/resources.rs"]
mod tests;
