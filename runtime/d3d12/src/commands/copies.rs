//! Texture and resource copies.
use super::*;

impl Recording {
    /// A committed buffer owns its storage. All other buffers may reach the
    /// same physical page as a translated texture through a different VA.
    pub(super) fn note_buffer_copy(&mut self, source: Option<&ID3D12Resource>, destination: Option<&ID3D12Resource>) {
        self.buffer_copies.record(source, destination, |buffer| {
            if device::committed_resource(buffer) {
                copy_access::CopyStorage::Committed
            } else if device::has_bound_tiles(buffer) {
                copy_access::CopyStorage::Sparse
            } else {
                copy_access::CopyStorage::Untracked
            }
        });
    }
}

/// # Safety
///
/// `location` must be null or point to a copy location for the call, and `device` be the live guest device
/// whose resources it may name.
pub(super) unsafe fn copy_location<'a>(
    location: *const CopyLocation,
    device: *mut c_void,
) -> Option<(CopyLocation, &'a device::Resource)> {
    // SAFETY: `location` is null or a copy location for this call (`# Safety`).
    let location = unsafe { location.as_ref() }?;
    if !matches!(location.kind, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX | D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        return None;
    }
    // SAFETY: the location's resource is null or a live guest resource (the proxy contract), and `device` the
    // list's device (`# Safety`).
    let resource = unsafe { device::resource_proxy(location.resource, device) }?;
    let mut host = CopyLocation { resource: resource.native.as_raw(), ..*location };
    if let Some((base, length)) = resource.state.buffer_window() {
        if host.kind != D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
            return None;
        }
        // SAFETY: `host.kind` is a placed footprint (checked above), so the union holds that variant.
        let placed = unsafe { &mut host.data.PlacedFootprint };
        let f = &placed.Footprint;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: if f.Depth > 1 {
                D3D12_RESOURCE_DIMENSION_TEXTURE3D
            } else {
                D3D12_RESOURCE_DIMENSION_TEXTURE2D
            },
            Width: f.Width.into(),
            Height: f.Height,
            DepthOrArraySize: f.Depth.try_into().ok()?,
            MipLevels: 1,
            Format: f.Format,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut owner: Option<ID3D12Device> = None;
        let (mut rows, mut row_bytes) = (0, 0);
        // SAFETY: `resource.native` is live, `owner` a local `Option` it fills, and the footprint outputs are
        // locals.
        unsafe {
            resource.native.GetDevice(&mut owner).ok()?;
            owner?.GetCopyableFootprints(&desc, 0, 1, 0, None, Some(&mut rows), Some(&mut row_bytes), None);
        }
        let pitch = u64::from(f.RowPitch);
        let lines = u64::from(rows).checked_mul(u64::from(f.Depth))?;
        let bytes = lines.checked_sub(1)?.checked_mul(pitch)?.checked_add(row_bytes)?;
        if row_bytes > pitch || placed.Offset.checked_add(bytes)? > length {
            return None;
        }
        placed.Offset = placed.Offset.checked_add(base)?;
    }
    Some((host, resource))
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn copy_texture(
    list: &List,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    region: *const D3D12_BOX,
    flags: u32,
) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    if flags != 0 {
        crate::diagnostics::recording_error(format_args!("CopyTextureRegion flags {flags:#x}"));
        state.error = E_NOTIMPL;
        return;
    }
    let device = parent(&list.parent);
    let (Some((dst, destination)), Some((src, source))) =
        // SAFETY: `dst` and `src` are null or copy locations (the proxy contract), and `device` is the list's
        // live guest device (commands module docs).
        (unsafe { copy_location(dst, device) }, unsafe {
            copy_location(src, device)
        })
    else {
        state.error = E_INVALIDARG;
        return;
    };
    if let Err(error) = state.prepare_copy(destination.state.placed(), source.state.placed()) {
        state.error = error;
        return;
    }
    if dst.kind == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
        state.record_unknown_write();
    }
    state.note_buffer_copy(
        (src.kind == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT).then_some(&source.native),
        (dst.kind == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT).then_some(&destination.native),
    );
    crate::diagnostics::display::copy(dst.resource);
    let native = state.native();
    // SAFETY: both locations name live native resources, held by their guest proxies through this call, and
    // `native` is the list's open native list.
    unsafe {
        (native.vtable().CopyTextureRegion)(
            native.as_raw(),
            ptr::from_ref(&dst).cast(),
            x,
            y,
            z,
            ptr::from_ref(&src).cast(),
            region,
        );
    }
}

// Frosty's pool allocator and its buffer and texture copy routines all use
// slot 84 with destination, source and zero options.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn copy_resource(list: &List, dst: *mut c_void, src: *mut c_void, options: u32) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    if options != 0 {
        crate::diagnostics::recording_error(format_args!("slot 84 CopyResource options {options:#x}"));
        state.error = E_NOTIMPL;
        return;
    }
    let owner = parent(&list.parent);
    // SAFETY: each guest argument is a live COM object or null. Only resource
    // proxies owned by the list's device yield borrowed native interfaces.
    let (Some(dst), Some(src)) =
        (unsafe { device::resource_proxy(dst, owner) }, unsafe { device::resource_proxy(src, owner) })
    else {
        state.error = E_INVALIDARG;
        return;
    };
    crate::diagnostics::display::copy(dst.native.as_raw());
    // SAFETY: both are live native resources; `GetDesc` only reads them.
    let (d, s) = unsafe { (dst.native.GetDesc(), src.native.GetDesc()) };
    if dst.state.buffer_window().is_some() || src.state.buffer_window().is_some() {
        let (to, size) = dst.state.buffer_window().unwrap_or((0, d.Width));
        let (from, other) = src.state.buffer_window().unwrap_or((0, s.Width));
        if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || s.Dimension != d.Dimension
            || size != other
            || (dst.native == src.native && to < from + size && from < to + size)
        {
            state.error = E_INVALIDARG;
            return;
        }
        if let Some(base) = dst.state.guest_address() {
            state.record_write(base, size);
        } else {
            state.record_unknown_write();
        }
        state.note_buffer_copy(Some(&src.native), Some(&dst.native));
        // SAFETY: both buffers are live native resources held by their guest proxies, and the list's native
        // list is open.
        unsafe { state.native().CopyBufferRegion(&dst.native, to, &src.native, from, size) };
        return;
    }
    if dst.native == src.native
        || d.Dimension != s.Dimension
        || d.DepthOrArraySize != s.DepthOrArraySize
        || d.MipLevels != s.MipLevels
        || d.SampleDesc != s.SampleDesc
        // D3D12 also allows reinterpret copies between some differently sized
        // block-compressed and uncompressed textures. Leave those to the driver.
        || (d.Format == s.Format && (d.Width != s.Width || d.Height != s.Height))
    {
        state.error = E_INVALIDARG;
        return;
    }
    if let Err(error) = state.prepare_copy(dst.state.placed(), src.state.placed()) {
        state.error = error;
        return;
    }
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        state.note_buffer_copy(Some(&src.native), Some(&dst.native));
        if let Some(base) = dst.state.guest_address() {
            state.record_write(base, d.Width);
        } else {
            state.record_unknown_write();
        }
    }
    // SAFETY: both native resources belong to this open command list's device.
    // The guest supplies their copy states via barriers and owns their lifetimes.
    unsafe { state.native().CopyResource(&dst.native, &src.native) };
    static FIRST_COPY: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST_COPY, || {
        format!(
            "recorded CopyResource (dimension {}, {} x {} x {}, {} mips)",
            s.Dimension.0, s.Width, s.Height, s.DepthOrArraySize, s.MipLevels
        )
    });
}
