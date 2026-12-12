//! CPU descriptor handles returned by our heaps are native on this device.
use super::Device;
use core::slice;
use windows::Win32::Graphics::Direct3D12::*;

struct Ranges<'a> {
    starts: &'a [D3D12_CPU_DESCRIPTOR_HANDLE],
    sizes: Option<&'a [u32]>,
}

impl<'a> Ranges<'a> {
    /// # Safety
    ///
    /// `starts` must be null or hold `count` handles, and `sizes` null or
    /// `count` sizes, for the duration of the synchronous device call.
    unsafe fn read(count: u32, starts: *const D3D12_CPU_DESCRIPTOR_HANDLE, sizes: *const u32) -> Option<Self> {
        if count == 0 {
            return Some(Self { starts: &[], sizes: None });
        }
        if starts.is_null() {
            return None;
        }
        let count = count as usize;
        Some(Self {
            // SAFETY: `starts` is non-null with a non-zero `count` and holds `count` handles (`# Safety`).
            starts: unsafe { slice::from_raw_parts(starts, count) },
            // SAFETY: `sizes` is non-null here and holds `count` sizes (`# Safety`).
            sizes: (!sizes.is_null()).then(|| unsafe { slice::from_raw_parts(sizes, count) }),
        })
    }

    fn spans(&self) -> impl Iterator<Item = (usize, u32)> + Clone + '_ {
        self.starts.iter().enumerate().map(|(i, handle)| (handle.ptr, self.sizes.map_or(1, |sizes| sizes[i])))
    }

    fn count(&self, stride: usize) -> Option<u64> {
        self.spans().filter(|(_, size)| *size > 0).try_fold(0u64, |total, (start, size)| {
            if start == 0 {
                return None;
            }
            start.checked_add(size as usize * stride)?;
            Some(total + u64::from(size))
        })
    }

    fn handles(&self, stride: usize) -> impl Iterator<Item = D3D12_CPU_DESCRIPTOR_HANDLE> + '_ {
        self.spans().flat_map(move |(start, size)| {
            (0..size).map(move |i| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * stride })
        })
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn ranges(
    device: &Device,
    dst_count: u32,
    dst: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    dst_sizes: *const u32,
    src_count: u32,
    src: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    src_sizes: *const u32,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    // SetUAVs copies N independent sources to one contiguous destination.
    // A size array can be omitted independently on either side (one per range).
    if (0..D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES.0).contains(&kind.0)
        && let (Some(to), Some(from)) =
            // SAFETY: each array is null or holds its count entries (the proxy contract), as `read` requires.
            (unsafe { Ranges::read(dst_count, dst, dst_sizes) }, unsafe {
                Ranges::read(src_count, src, src_sizes)
            })
    {
        let stride = super::guest_increment_size(device, kind) as usize;
        if stride != 0
            && let Some(count) = to.count(stride)
            && Some(count) == from.count(stride)
        {
            if kind == D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
                device.state.depth_views.copy(stride, to.spans(), from.spans());
            }
            for (destination, source) in to.handles(stride).zip(from.handles(stride)) {
                // SAFETY: `destination` and `source` are descriptors inside the title's ranges (the proxy
                // contract), as `copy_host_range` requires.
                unsafe { copy_host_range(device, 1, destination, source, kind) };
            }
            return;
        }
    }
    // Keep the native device's validation for malformed ranges.
    // SAFETY: the arguments are the title's own (the proxy contract), passed through unchanged.
    unsafe { device.native.CopyDescriptors(dst_count, dst, Some(dst_sizes), src_count, src, Some(src_sizes), kind) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn simple(
    device: &Device,
    count: u32,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    if kind == D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        // SAFETY: the device is live; the call only reads a constant.
        let stride = unsafe { device.native.GetDescriptorHandleIncrementSize(kind) } as usize;
        device.state.depth_views.copy(stride, std::iter::once((dst.ptr, count)), std::iter::once((src.ptr, count)));
    }
    // SAFETY: `dst` and `src` each name `count` descriptors in live heaps (the proxy contract), as
    // `copy_host_range` requires.
    unsafe {
        copy_host_range(device, count, dst, src, kind);
    }
}

/// # Safety
///
/// `dst` and `src` must each name `count` descriptors of type `kind` in live descriptor heaps.
unsafe fn copy_host_range(
    device: &Device,
    count: u32,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    let registry = &device.state.descriptor_arenas;
    let arena = registry.find(dst.ptr);
    let translated = arena.as_ref().map_or(dst, |a| a.cpu(dst.ptr));
    if count > 1
        && kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        && (arena.is_some() || registry.find(src.ptr).is_some())
    {
        let stride = super::guest_increment_size(device, kind) as usize;
        for i in 0..count as usize {
            let offset = i * stride;
            // SAFETY: each offset stays inside the `count` descriptors `dst` and `src` name (`# Safety`).
            unsafe {
                copy_host_range(
                    device,
                    1,
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst.ptr + offset },
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src.ptr + offset },
                    kind,
                )
            };
        }
        return;
    }
    if let Some(arena) = &arena {
        // A record the title copied may still name the views being replaced.
        arena.preserve(dst.ptr, count);
    }
    // The source's view and its owners are copied together: a kept view the
    // history replaced between them would leave the destination's descriptor
    // naming an image nothing holds.
    registry.with_copy_source(src, |from| {
        // SAFETY: forwarded from the caller (`# Safety`).
        unsafe { copy_resolved(device, count, dst, translated, from, src, kind, arena.as_deref()) }
    });
    if let Some(arena) = arena {
        arena.author(dst.ptr, count);
        arena.publish(dst.ptr, count);
    }
}

/// The part of `copy_host_range` that reads the resolved source `from`.
///
/// # Safety
///
/// `translated` and `from` name `count` descriptors of type `kind` in live heaps.
#[allow(clippy::too_many_arguments)]
unsafe fn copy_resolved(
    device: &Device,
    count: u32,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    translated: D3D12_CPU_DESCRIPTOR_HANDLE,
    from: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    arena: Option<&super::descriptor_paging::Arena>,
) {
    if kind == D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
        // SAFETY: the device is live; the call only reads a constant.
        let stride = unsafe { device.native.GetDescriptorHandleIncrementSize(kind) } as usize;
        device.state.placements.targets.copy(
            stride,
            std::iter::once((dst.ptr, count)),
            std::iter::once((src.ptr, count)),
        );
    }
    if kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        // SAFETY: the device is live; the call only reads a constant.
        let stride = unsafe { device.native.GetDescriptorHandleIncrementSize(kind) } as usize;
        let to = std::iter::once((translated.ptr, count));
        let source = std::iter::once((from.ptr, count));
        device.state.imported_views.copy(stride, to.clone(), source.clone());
        device.state.blas.views.copy(stride, to.clone(), source.clone());
        device.state.view_strides.copy(stride, to.clone(), source.clone());
        crate::diagnostics::display::copy_texture_views(translated.ptr, from.ptr, count, stride);
        device.state.placements.views.copy(stride, to, source);
        if let Some(arena) = arena {
            // A copied buffer view keeps its console stride at the destination slot.
            let strides: Vec<u32> = (0..count as usize)
                .map(|i| device.state.view_strides.lookup(translated.ptr + i * stride).unwrap_or(0))
                .collect();
            arena.set_strides(dst.ptr, &strides);
        }
    }
    // SAFETY: `translated` and `from` name `count` descriptors in live heaps: the title's, or the arena's
    // translation of them (`# Safety`).
    unsafe { device.native.CopyDescriptorsSimple(count, translated, from, kind) };
}
