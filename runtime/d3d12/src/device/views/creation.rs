//! Creating views and samplers in descriptor heaps.
use super::super::shader_buffers::BufferUse;
use super::*;

fn single_component(
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<tuxbox_dxbc::store_view::Component> {
    use tuxbox_dxbc::store_view::Component;
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_R8_UINT | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT => Some(Component::Uint),
        DXGI_FORMAT_R8_SINT | DXGI_FORMAT_R16_SINT | DXGI_FORMAT_R32_SINT => Some(Component::Sint),
        DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R16_SNORM => Some(Component::Float),
        _ => None,
    }
}

/// Keep a new view's console buffer stride for heap-indexed IDXEN accesses:
/// by native handle for later copies, and by guest slot in a paged heap.
pub(super) fn record_stride(
    device: &Device,
    write: &super::super::descriptor_paging::Write,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    stride: Option<u32>,
) {
    device.state.view_strides.store(handle.ptr, stride);
    write.set_stride(stride.unwrap_or(0));
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn srv(
    device: &Device,
    object: *mut c_void,
    desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    mut handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let _write = super::super::descriptor_paging::Write::new(&device.state.descriptor_arenas, &mut handle);
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let stride = unsafe { desc.as_ref() }
        .filter(|view| view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER)
        .and_then(buffer_stride);
    record_stride(device, &_write, handle, stride);
    // SAFETY: `object` is null or a live guest COM object of this device and `desc` null or readable (`#
    // Safety`), as `view_resource` requires.
    let resource = unsafe { view_resource(device, object, desc, handle) };
    // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
    // `resource_proxy` requires.
    let proxy = unsafe { super::super::resource_proxy(object, identity(device).as_raw()) };
    // Record the guest view before rebasing it into a native alias.
    // SAFETY: desc is null or readable under the proxy contract.
    let access = match unsafe { desc.as_ref() } {
        Some(view) if view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER => resource.and_then(|buffer_resource| {
            // SAFETY: the SRV dimension selects the buffer member.
            let buffer = unsafe { view.Anonymous.Buffer };
            let prefix = proxy.and_then(|p| p.state.buffer_window()).map_or(0, |(off, _)| off);
            BufferUse::elements(buffer_resource, prefix, buffer.FirstElement, buffer.NumElements, stride, false)
        }),
        None => resource.and_then(|r| BufferUse::whole(r, false)),
        Some(_) => None,
    };
    let mut alias = None;
    let mut byte_view = None;
    let mut adjusted;
    let desc = if let Some(super::super::Backing::Addressed(address, original)) = proxy.map(|p| &p.state.backing)
        && address.buffer_offset != 0
    {
        // SAFETY: `desc` is null or the title's view description (`# Safety`).
        let Some(view) = (unsafe { desc.as_ref() }) else {
            fail_call(format_args!("placed buffer SRV requires a buffer description"));
        };
        if view.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
            fail_call(format_args!("placed buffer SRV has non-buffer dimension"));
        }
        adjusted = *view;
        // SAFETY: every arm of the view union is plain integers, so reading or writing one is defined
        // whichever arm the title filled.
        let b = unsafe { &mut adjusted.Anonymous.Buffer };
        match placed_view(
            device,
            address,
            original.Width,
            adjusted.Format.0,
            b.StructureByteStride,
            b.FirstElement,
            b.NumElements,
            b.Flags.0,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            PlacedView::Elements(first, native) => {
                b.FirstElement = first;
                alias = native.map(|native| (native, address.clone()));
            }
            PlacedView::Displaced(mode, offset, stride) => byte_view = Some((mode, offset, stride)),
        }
        &adjusted
    } else {
        desc
    };
    let translated;
    let substitute = proxy.and_then(|p| p.state.translated());
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let desc = match unsafe { desc.as_ref() } {
        Some(view) if super::super::format::view_format(substitute.is_some(), view.Format) != view.Format => {
            translated = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: super::super::format::view_format(substitute.is_some(), view.Format),
                ..*view
            };
            &raw const translated
        }
        None if substitute.is_some_and(super::super::format::is_depth) => {
            fail_call(format_args!("Scarlett depth SRV needs an explicit plane format"))
        }
        _ => desc,
    };
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    crate::diagnostics::display::texture_view(handle.ptr, resource, unsafe { desc.as_ref() }.map(|view| view.Format.0));
    let texture = proxy.and_then(|resource| resource.state.placed());
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let scene = device.state.blas.scene_view(proxy, unsafe { desc.as_ref() });
    device.state.blas.views.store(handle.ptr, scene);
    device.state.placements.views.set(handle.ptr, texture, false);
    if let Some((mode, offset, stride)) = byte_view {
        // SAFETY: `byte_view` is only set in the branch that required a buffer description (above), so `desc`
        // points to it or its translated copy.
        mode.create_srv(device, resource.expect("placed buffer"), unsafe { *desc }, offset, stride, handle)
            .unwrap_or_else(|e| fail_call(format_args!("placed SRV offset={offset} stride={stride}: {:?}", e.code())));
    } else {
        // SAFETY: the view description is null or readable (the title's or a local copy) and `handle` is a
        // CPU descriptor handle of this device (`# Safety`).
        unsafe {
            device.native.CreateShaderResourceView(
                alias.as_ref().map(|(native, _)| native).or(resource),
                Some(desc),
                handle,
            )
        };
    }
    let backing = alias
        .map(|(native, original)| DescriptorBacking::BufferAlias { native, original })
        .or_else(|| view_backing(proxy, resource, None, None));
    // SAFETY: the description is null or readable for this call.
    let backing = DescriptorBacking::srv(backing, access, unsafe { desc.as_ref() });
    device.state.imported_views.store(handle.ptr, backing);
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn uav(
    device: &Device,
    object: *mut c_void,
    counter: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    mut handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let _write = super::super::descriptor_paging::Write::new(&device.state.descriptor_arenas, &mut handle);
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let stride = unsafe { desc.as_ref() }
        .filter(|view| view.ViewDimension == D3D12_UAV_DIMENSION_BUFFER)
        // SAFETY: every arm of the view union is plain integers, so reading or writing one is defined
        // whichever arm the title filled.
        .and_then(|view| element_stride(view.Format.0, unsafe { view.Anonymous.Buffer }.StructureByteStride));
    record_stride(device, &_write, handle, stride);
    crate::diagnostics::display::texture_view(handle.ptr, None, None);
    let owner = identity(device).as_raw();
    // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
    // `resource_proxy` requires.
    let proxy = unsafe { super::super::resource_proxy(object, owner) };
    let placed = proxy.and_then(|p| p.state.placed());
    let window = proxy.and_then(|p| p.state.buffer_window());
    // SAFETY: `counter` is null or a live COM object (`# Safety`), and the owner is this device, as
    // `resource_proxy` requires.
    let counter_window = unsafe { super::super::resource_proxy(counter, owner) }.and_then(|p| p.state.buffer_window());
    // SAFETY: object and counter are null or live guest resources of this device.
    let (native, counter_native) = unsafe { (resource(object, owner), resource(counter, owner)) };
    // SAFETY: desc is null or readable under the proxy contract.
    let (access, counter_access) = match unsafe { desc.as_ref() } {
        Some(view) if view.ViewDimension == D3D12_UAV_DIMENSION_BUFFER => {
            // SAFETY: the UAV dimension selects the buffer member.
            let buffer = unsafe { view.Anonymous.Buffer };
            let prefix = window.map_or(0, |(offset, _)| offset);
            let counter_offset =
                counter_window.map_or(0, |(offset, _)| offset).saturating_add(buffer.CounterOffsetInBytes);
            (
                native.and_then(|r| {
                    BufferUse::elements(r, prefix, buffer.FirstElement, buffer.NumElements, stride, true)
                }),
                counter_native.and_then(|r| BufferUse::view(r, counter_offset, 4, true)),
            )
        }
        None => (native.and_then(|r| BufferUse::whole(r, true)), None),
        Some(_) => (None, None),
    };
    let mut adjusted;
    let mut uav_alias = None;
    let mut byte_view = None;
    let desc = if window.is_some() || counter_window.is_some() {
        // SAFETY: `desc` is null or the title's view description (`# Safety`).
        let Some(view) = (unsafe { desc.as_ref() }) else {
            fail_call(format_args!("placed buffer UAV requires a buffer description"));
        };
        if view.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
            fail_call(format_args!("placed buffer UAV has non-buffer dimension"));
        }
        adjusted = *view;
        // SAFETY: every arm of the view union is plain integers, so reading or writing one is defined
        // whichever arm the title filled.
        let b = unsafe { &mut adjusted.Anonymous.Buffer };
        if let Some(super::super::Backing::Addressed(address, original)) = proxy.map(|p| &p.state.backing)
            && window.is_some()
        {
            if !original.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
                fail_call(format_args!("placed buffer was not created for unordered access"));
            }
            match placed_view(
                device,
                address,
                original.Width,
                adjusted.Format.0,
                b.StructureByteStride,
                b.FirstElement,
                b.NumElements,
                b.Flags.0,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ) {
                PlacedView::Elements(first, alias) => {
                    b.FirstElement = first;
                    uav_alias = alias.map(|alias| (alias, address.clone()));
                }
                PlacedView::Displaced(mode, offset, stride) => byte_view = Some((mode, offset, stride)),
            }
        }
        if let Some((prefix, width)) = counter_window {
            if b.CounterOffsetInBytes.checked_add(4).is_none_or(|end| end > width) {
                fail_call(format_args!("placed UAV counter outside resource"));
            }
            b.CounterOffsetInBytes += prefix;
            if !b.CounterOffsetInBytes.is_multiple_of(D3D12_UAV_COUNTER_PLACEMENT_ALIGNMENT.into()) {
                fail_call(format_args!("unaligned placed UAV counter offset {}", b.CounterOffsetInBytes));
            }
        }
        &adjusted
    } else {
        desc
    };
    device.state.placements.views.set(handle.ptr, placed, true);
    device.state.blas.views.store(handle.ptr, None);
    // SAFETY: `object` is null or a live guest COM object of this device and `desc` null or readable (`#
    // Safety`), as `view_resource` requires.
    let buffer = unsafe { view_resource(device, object, desc, handle) };
    let buffer = uav_alias.as_ref().map(|(alias, _)| alias).or(buffer);
    // SAFETY: `counter` is null or a live COM object (`# Safety`), and the owner is this device, as
    // `resource_proxy` requires.
    let counter_proxy = unsafe { super::super::resource_proxy(counter, owner) };
    let counter = if counter.is_null() {
        None
    } else {
        if buffer.is_none() {
            fail_call(format_args!("null UAV resource with a counter"));
        }
        Some(
            // SAFETY: `counter` is non-null here and a live guest COM object of this device (`# Safety`), as
            // `resource` requires.
            unsafe { resource(counter, identity(device).as_raw()) }
                .unwrap_or_else(|| fail_call(format_args!("invalid UAV counter resource"))),
        )
    };
    // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
    // `resource_proxy` requires.
    let substitute =
        unsafe { super::super::resource_proxy(object, identity(device).as_raw()) }.and_then(|r| r.state.translated());
    let translated;
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let desc = match unsafe { desc.as_ref() } {
        Some(view) if super::super::format::view_format(substitute.is_some(), view.Format) != view.Format => {
            translated = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: super::super::format::view_format(substitute.is_some(), view.Format),
                ..*view
            };
            &raw const translated
        }
        _ => desc,
    };
    if let Some(guest) = substitute.filter(|g| super::super::format::is_depth(g)) {
        // The host depth image has no writable view yet. Keep the descriptor
        // defined (null: reads return zero, writes are dropped) and report it.
        // SAFETY: `desc` is null or the title's view description (`# Safety`).
        let Some(view) = (unsafe { desc.as_ref() }) else {
            fail_call(format_args!("UAV on Scarlett depth format {} needs a description", guest.Format.0));
        };
        static DEPTH_UAV: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&DEPTH_UAV, || {
            format!(
                "null UAV for Scarlett depth format={} {}x{}x{} flags={:#x}: view format={} dimension={}",
                guest.Format.0,
                guest.Width,
                guest.Height,
                guest.DepthOrArraySize,
                guest.Flags.0,
                view.Format.0,
                view.ViewDimension.0
            )
        });
        device.state.imported_views.store(handle.ptr, None);
        // SAFETY: the view description is null or readable (the title's or a local copy) and `handle` is a
        // CPU descriptor handle of this device (`# Safety`).
        unsafe { device.native.CreateUnorderedAccessView(None, None, Some(view), handle) };
        return;
    }
    let backing = uav_alias
        .as_ref()
        .map(|(alias, original)| DescriptorBacking::BufferAlias { native: alias.clone(), original: original.clone() })
        .or_else(|| view_backing(proxy, buffer, counter_proxy, counter));
    // An implicit UAV inherits the resource format. An explicit view can reinterpret a typeless resource.
    // SAFETY: desc is null or the live view passed to this call. GetDesc reads a live resource.
    let format = match unsafe { desc.as_ref() } {
        Some(view) if view.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE3D => Some(view.Format),
        None => buffer.and_then(|r| {
            // SAFETY: buffer is a borrowed live D3D12 resource.
            let resource = unsafe { r.GetDesc() };
            (resource.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D).then_some(resource.Format)
        }),
        _ => None,
    };
    let backing = match format.and_then(single_component) {
        Some(component) => {
            Some(DescriptorBacking::TextureStore { _owner: backing.map(std::sync::Arc::new), component })
        }
        None => DescriptorBacking::buffer(backing, access, counter_access),
    };
    device.state.imported_views.store(handle.ptr, backing);
    if let Some(pair) =
        // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
        // `resource_proxy` requires.
        unsafe { super::super::resource_proxy(object, identity(device).as_raw()) }.and_then(|r| r.state.depth())
    {
        // SAFETY: `desc` is null or the title's view description (`# Safety`).
        let Some(view) = (unsafe { desc.as_ref() }) else {
            fail_call(format_args!("depth UAV needs a typed plane view"));
        };
        let is_d16_stencil = pair.guest.Format == super::super::format::D16_UNORM_S8_UINT
            && match view.ViewDimension {
                // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
                D3D12_UAV_DIMENSION_TEXTURE2D => unsafe { view.Anonymous.Texture2D.PlaneSlice == 1 },
                // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY => unsafe { view.Anonymous.Texture2DArray.PlaneSlice == 1 },
                _ => false,
            };
        if is_d16_stencil {
            // The companion has no stencil. Keep the descriptor defined (null:
            // reads return zero, writes are dropped) and report it.
            static STENCIL_UAV: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&STENCIL_UAV, || {
                format!(
                    "null UAV for the Scarlett stencil plane of {}x{}: view format={}",
                    pair.guest.Width, pair.guest.Height, view.Format.0
                )
            });
            let null = if view.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D {
                D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
                    ..*view
                }
            } else {
                D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                            PlaneSlice: 0,
                            // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
                            ..unsafe { view.Anonymous.Texture2DArray }
                        },
                    },
                    ..*view
                }
            };
            device.state.imported_views.store(handle.ptr, None);
            // SAFETY: the view description is null or readable (the title's or a local copy) and `handle` is
            // a CPU descriptor handle of this device (`# Safety`).
            unsafe { device.native.CreateUnorderedAccessView(None, None, Some(&null), handle) };
            return;
        }
        let Some(host) = super::super::depth::host_uav_desc(pair.guest.Format, pair.slices, view, counter.is_some())
        else {
            fail_call(format_args!(
                "unsupported depth UAV plane view: format={} dimension={} mip/plane={:?} counter={} on {}x{}x{} fmt={}",
                view.Format.0,
                view.ViewDimension.0,
                match view.ViewDimension {
                    D3D12_UAV_DIMENSION_TEXTURE2D => {
                        // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
                        Some(unsafe { (view.Anonymous.Texture2D.MipSlice, view.Anonymous.Texture2D.PlaneSlice) })
                    }
                    // SAFETY: every arm of the view union is plain integers, so reading one is defined whichever arm the title filled.
                    D3D12_UAV_DIMENSION_TEXTURE2DARRAY => Some(unsafe {
                        (view.Anonymous.Texture2DArray.MipSlice, view.Anonymous.Texture2DArray.PlaneSlice)
                    }),
                    _ => None,
                },
                counter.is_some(),
                pair.guest.Width,
                pair.guest.Height,
                pair.guest.DepthOrArraySize,
                pair.guest.Format.0
            ));
        };
        // SAFETY: `pair.image` is live, the view is a local description and `handle` is a CPU descriptor
        // handle of this device (`# Safety`).
        unsafe { device.native.CreateUnorderedAccessView(&pair.image, None, Some(&host), handle) };
        return;
    }
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let packed_view = packed_uav_desc(device, buffer, unsafe { desc.as_ref() });
    let final_desc = packed_view.as_ref().map_or(desc, core::ptr::from_ref);
    if let Some((mode, offset, stride)) = byte_view {
        // SAFETY: `final_desc` is the packed copy or `desc`, which the `byte_view` branch required to be
        // present (above).
        mode.create_uav(
            device,
            buffer.expect("placed buffer"),
            counter,
            unsafe { *final_desc },
            offset,
            stride,
            handle,
        )
        .unwrap_or_else(|e| fail_call(format_args!("placed UAV offset={offset} stride={stride}: {:?}", e.code())));
    } else {
        // SAFETY: the view description is null or readable (the title's or a local copy) and `handle` is a
        // CPU descriptor handle of this device (`# Safety`).
        unsafe { device.native.CreateUnorderedAccessView(buffer, counter, Some(final_desc), handle) };
    }
}

/// On adapters without native typed UAV support for packed formats
/// (`B5G5R5A1_UNORM` -> `R16_UINT`, `R9G9B9E5_SHAREDEXP` -> `R32_UINT`),
/// default/UNKNOWN/packed UAV views either crash the driver (null desc) or
/// trigger device removal / debug-layer errors. Redirect them to the matching
/// raw integer castable format while leaving explicit `R32_UINT`/`R16_UINT`
/// views and natively capable adapters untouched.
fn packed_uav_desc(
    device: &Device,
    resource: Option<&ID3D12Resource>,
    view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
    if let Some(native) = resource {
        // SAFETY: `native` is a live resource; the call only reads its description.
        let rdesc = unsafe { native.GetDesc() };
        if rdesc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            let view = view?;
            let raw = super::super::allocation::packed_uav_raw_format(view.Format)?;
            if super::super::dxgi::supports_native_packed_uav(device, view.Format) {
                return None;
            }
            return Some(D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: raw, ..*view });
        }
        let raw = super::super::allocation::packed_uav_raw_format(rdesc.Format)?;
        if super::super::dxgi::supports_native_packed_uav(device, rdesc.Format) {
            return None;
        }
        return match view {
            Some(v) if v.Format == DXGI_FORMAT_UNKNOWN || v.Format == rdesc.Format => {
                Some(D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: raw, ..*v })
            }
            Some(_) => None,
            None => default_texture_uav_desc(&rdesc, raw),
        };
    }
    let view = view?;
    let raw = super::super::allocation::packed_uav_raw_format(view.Format)?;
    if super::super::dxgi::supports_native_packed_uav(device, view.Format) {
        return None;
    }
    Some(D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: raw, ..*view })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn default_texture_uav_desc(
    desc: &D3D12_RESOURCE_DESC,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    let layers = u32::from(desc.DepthOrArraySize);
    let mut view = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: format, ..Default::default() };
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if layers <= 1 => {
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            view.Anonymous.Texture1DArray =
                D3D12_TEX1D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if layers <= 1 => {
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            view.Anonymous.Texture2DArray =
                D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers, PlaneSlice: 0 };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            view.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: layers };
        }
        _ => return None,
    }
    Some(view)
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn rtv(
    device: &Device,
    object: *mut c_void,
    desc: *const D3D12_RENDER_TARGET_VIEW_DESC,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: `object` is null or a live guest COM object of this device and `desc` null or readable (`#
    // Safety`), as `view_resource` requires.
    let resource = unsafe { view_resource(device, object, desc, handle) };
    // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
    // `resource_proxy` requires.
    let proxy = unsafe { super::super::resource_proxy(object, identity(device).as_raw()) };
    crate::diagnostics::display::capture_target(handle.ptr, resource);
    crate::diagnostics::display::rtv(handle.ptr, proxy.map(|p| p.native.as_raw()));
    device.state.placements.targets.set(handle.ptr, proxy.and_then(|p| p.state.placed()));
    let substitute = proxy.is_some_and(|p| p.state.translated().is_some());
    let translated;
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let desc = match unsafe { desc.as_ref() } {
        Some(view) if super::super::format::view_format(substitute, view.Format) != view.Format => {
            translated = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: super::super::format::view_format(substitute, view.Format),
                ..*view
            };
            &raw const translated
        }
        _ => desc,
    };
    let mut adjusted;
    let desc = if let Some(window) = proxy.and_then(|p| p.state.buffer_window()) {
        // SAFETY: `desc` is null or the title's view description (`# Safety`).
        let Some(view) = (unsafe { desc.as_ref() }) else {
            fail_call(format_args!("placed buffer RTV requires a buffer description"));
        };
        if view.ViewDimension != D3D12_RTV_DIMENSION_BUFFER {
            fail_call(format_args!("placed buffer RTV has non-buffer dimension"));
        }
        adjusted = *view;
        // SAFETY: every arm of the view union is plain integers, so reading or writing one is defined
        // whichever arm the title filled.
        let b = unsafe { &mut adjusted.Anonymous.Buffer };
        b.FirstElement = rebase_view(window, adjusted.Format.0, 0, b.FirstElement, b.NumElements);
        &adjusted
    } else {
        desc
    };
    // SAFETY: the view description is null or readable (the title's or a local copy) and `handle` is a CPU
    // descriptor handle of this device (`# Safety`).
    unsafe { device.native.CreateRenderTargetView(resource, Some(desc), handle) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn dsv(
    device: &Device,
    object: *mut c_void,
    desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: `object` is null or a live guest COM object of this device and `desc` null or readable (`#
    // Safety`), as `view_resource` requires.
    let resource = unsafe { view_resource(device, object, desc, handle) };
    let translated;
    // SAFETY: `desc` is null or the title's view description (`# Safety`).
    let desc = match unsafe { desc.as_ref() } {
        Some(view) if super::super::format::host_format(view.Format) != view.Format => {
            translated =
                D3D12_DEPTH_STENCIL_VIEW_DESC { Format: super::super::format::host_format(view.Format), ..*view };
            &raw const translated
        }
        // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
        // `resource_proxy` requires.
        None if let Some(guest) = unsafe { super::super::resource_proxy(object, identity(device).as_raw()) }
            .and_then(|p| {
                p.state.translated().or_else(|| {
                    p.state
                        .depth()
                        .map(|pair| &pair.guest)
                        .filter(|guest| guest.Format == super::super::format::D16_UNORM_S8_UINT)
                })
            }) =>
        {
            // A typeless host image needs the typed depth format the guest implied.
            let mut view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: super::super::format::host_format(guest.Format),
                ..Default::default()
            };
            let layers = u32::from(guest.DepthOrArraySize);
            match (guest.Dimension, guest.SampleDesc.Count > 1) {
                (D3D12_RESOURCE_DIMENSION_TEXTURE1D, _) if layers == 1 => {
                    view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1D
                }
                (D3D12_RESOURCE_DIMENSION_TEXTURE1D, _) => {
                    view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1DARRAY;
                    view.Anonymous.Texture1DArray =
                        D3D12_TEX1D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
                }
                (_, false) if layers == 1 => view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D,
                (_, true) if layers == 1 => view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS,
                (_, false) => {
                    view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
                    view.Anonymous.Texture2DArray =
                        D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
                }
                (_, true) => {
                    view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                    view.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV { FirstArraySlice: 0, ArraySize: layers };
                }
            }
            translated = view;
            &raw const translated
        }
        _ => desc,
    };
    if super::super::stencil::needs_emulation(device) {
        // SAFETY: `object` is null or a live COM object (`# Safety`), and the owner is this device, as
        // `resource_proxy` requires.
        let source = unsafe { super::super::resource_proxy(object, identity(device).as_raw()) };
        let surface = source
            // SAFETY: `desc` is null or the title's view description (`# Safety`).
            .filter(|p| super::super::stencil::supported_view(&p.native, unsafe { desc.as_ref() }))
            .map(|p| {
                p.state.stencil.get_or_init(|| std::sync::Arc::new(super::super::stencil::Surface::new(&p.native)))
            });
        device.state.depth_views.set(handle.ptr, surface);
    }
    // SAFETY: the view description is null or readable (the title's or a local copy) and `handle` is a CPU
    // descriptor handle of this device (`# Safety`).
    unsafe { device.native.CreateDepthStencilView(resource, Some(desc), handle) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn sampler(
    device: &Device,
    desc: *const D3D12_SAMPLER_DESC,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    check_destination(handle);
    if desc.is_null() {
        fail_call(format_args!("null D3D12 sampler description"));
    }
    // SAFETY: `desc` was checked non-null and is the title's sampler description, and `handle` its CPU
    // descriptor handle (`# Safety`).
    unsafe { device.native.CreateSampler(desc, handle) };
}

// Xbox extended sampler state separates the minification, magnification and
// mip filters. Border color, LOD range and comparison are ordinary D3D values.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(in super::super) unsafe extern "system" fn sampler_x(
    device: &Device,
    words: *const u32,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    if words.is_null() {
        fail_call(format_args!("null extended sampler"));
    }
    // SAFETY: `words` was checked non-null, and an extended sampler is 21 dwords (`# Safety`).
    let w = unsafe { &*words.cast::<[u32; 21]>() };
    let host = xbox_sampler_desc(w).unwrap_or_else(|unsupported| fail_call(format_args!("{unsupported}")));
    // SAFETY: `host` is a local sampler description and `handle` the title's CPU descriptor handle, as
    // `sampler` requires.
    unsafe { sampler(device, &host, handle) };
}

/// The D3D12 sampler for the words of a `D3D12XBOX_SAMPLER_DESC`: flags,
/// then the magnification, minification and mip filters, the Z filter and
/// the filter mode (reduction), the three address modes, the LOD range and
/// biases, anisotropy, comparison and border colour.
pub(super) fn xbox_sampler_desc(w: &[u32; 21]) -> Result<D3D12_SAMPLER_DESC, String> {
    let comparison = w[16] != D3D12_COMPARISON_FUNC_NEVER.0 as u32 && w[16] != 0;
    let reduction = if comparison {
        1
    } else {
        match w[5] {
            0 => 0,
            1 => 2,
            2 => 3,
            other => return Err(format!("unsupported sampler reduction {other}")),
        }
    };
    // XY filters: point, bilinear, then the anisotropic point and bilinear
    // ones. D3D12 has no anisotropic point filter; its taps are points.
    let xy = |filter: u32| match filter {
        0 | 2 => Ok(0),
        1 | 3 => Ok(1),
        other => Err(format!("unsupported sampler filter {other}")),
    };
    // Mip filters: none, point, linear. With none only the first level of
    // the LOD range is read.
    let (mip, single_level) = match w[3] {
        0 => (0, true),
        1 => (0, false),
        2 => (1, false),
        other => return Err(format!("unsupported sampler mip filter {other}")),
    };
    let (mag, min) = (w[1], w[2]);
    let bits = if min == 3 { 0x55 } else { xy(min)? << 4 | xy(mag)? << 2 | mip };
    let min_lod = f32::from_bits(w[9]);
    Ok(D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(bits | reduction << 7),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[6].cast_signed()),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[7].cast_signed()),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[8].cast_signed()),
        MinLOD: min_lod,
        MaxLOD: if single_level { min_lod } else { f32::from_bits(w[10]) },
        MipLODBias: f32::from_bits(w[11]) + f32::from_bits(w[12]),
        MaxAnisotropy: w[13].clamp(1, 16),
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[16].cast_signed()),
        BorderColor: [w[17], w[18], w[19], w[20]].map(f32::from_bits),
    })
}
