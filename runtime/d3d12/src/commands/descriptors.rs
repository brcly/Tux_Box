//! Descriptor heap binding and compute/graphics root tables in the Xbox list.
use super::{List, parent, recording};
use crate::device;
use core::{ffi::c_void, ptr, slice};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use core::ops::Range;

pub(super) struct ResourceHeap {
    pub(super) cpu: Range<usize>,
    gpu: u64,
    stride: usize,
    // The guest heap owns its descriptor arena and placed-view metadata.
    guest: ID3D12Pageable,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(super) struct ScalarDescriptor {
    pub(super) index: u32,
    pub(super) cpu: usize,
}

impl ResourceHeap {
    pub(super) fn scalar_descriptor(
        &self,
        index: u32,
        arena: Option<&device::descriptor_paging::Arena>,
    ) -> Option<ScalarDescriptor> {
        let cpu = if let Some(arena) = arena {
            let offset = (index as usize).checked_mul(arena.guest_stride())?;
            let logical = arena.base().checked_add(offset)?;
            if !arena.contains(logical as u64) {
                return None;
            }
            arena.cpu(logical).ptr
        } else {
            let offset = (index as usize).checked_mul(self.stride)?;
            let handle = self.cpu.start.checked_add(offset)?;
            if !self.cpu.contains(&handle) {
                return None;
            }
            handle
        };
        Some(ScalarDescriptor { index, cpu })
    }

    pub(super) fn index_map(
        &self,
        list: &List,
        arena: Option<&device::descriptor_paging::Arena>,
        resources: &device::MediaResources,
    ) -> windows::core::Result<u64> {
        let parent = list.parent.as_ref().ok_or(E_INVALIDARG)?;
        // All command list proxies own a reference to their creating Device.
        // SAFETY: `parent` is the list's controlling guest device (commands module docs).
        let map = unsafe { device::descriptor_paging::index_map(parent, arena)? };
        // SAFETY: `map` is a live buffer; the call only reads its address.
        let address = unsafe { map.GetGPUVirtualAddress() };
        if address == 0 {
            return Err(E_INVALIDARG.into());
        }
        let mut held = resources.lock().unwrap_or_else(|e| e.into_inner());
        // SetDescriptorHeaps and command-list Reset can precede GPU execution.
        // The allocator keeps the map, shader-visible heap and its aliases alive.
        for object in [&self.guest, &ID3D12Pageable::from(map)] {
            if !held.contains(object) {
                held.try_reserve(1).map_err(|_| windows::Win32::Foundation::E_OUTOFMEMORY)?;
                held.push(object.clone());
            }
        }
        Ok(address)
    }

    /// The GPU address of the arena's buffer stride table, kept alive with
    /// this list's other resources like the index map.
    pub(super) fn stride_table(
        &self,
        arena: &device::descriptor_paging::Arena,
        resources: &device::MediaResources,
    ) -> windows::core::Result<u64> {
        let table = arena.stride_table()?;
        // SAFETY: `table` is a live buffer; the call only reads its address.
        let address = unsafe { table.GetGPUVirtualAddress() };
        if address == 0 {
            return Err(E_INVALIDARG.into());
        }
        let mut held = resources.lock().unwrap_or_else(|e| e.into_inner());
        for object in [&self.guest, &ID3D12Pageable::from(table)] {
            if !held.contains(object) {
                held.try_reserve(1).map_err(|_| windows::Win32::Foundation::E_OUTOFMEMORY)?;
                held.push(object.clone());
            }
        }
        Ok(address)
    }

    pub(super) fn table_stride(&self) -> usize {
        self.stride
    }

    pub(super) fn table(&self, base: u64, slots: &Range<u32>) -> Option<Range<usize>> {
        let offset = usize::try_from(base.checked_sub(self.gpu)?).ok()?;
        if self.stride == 0 || !offset.is_multiple_of(self.stride) {
            return None;
        }
        let base = self.cpu.start.checked_add(offset)?;
        let address = |slot: u32| base.checked_add((slot as usize).checked_mul(self.stride)?);
        let range = address(slots.start)?..address(slots.end)?;
        (range.end <= self.cpu.end).then_some(range)
    }
}

/// Keep submitted ranges sorted and coalesced even if a table is rebound.
pub(super) fn include_range(sampled: &mut Vec<Range<usize>>, range: Range<usize>) {
    let first = sampled.partition_point(|prior| prior.end < range.start);
    let count = sampled[first..].partition_point(|prior| prior.start <= range.end);
    if count == 0 {
        sampled.insert(first, range);
    } else {
        sampled[first].start = sampled[first].start.min(range.start);
        sampled[first].end = sampled[first + count - 1].end.max(range.end);
        sampled.drain(first + 1..first + count);
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn bind_heaps(list: &List, count: u32, heaps: *const *mut c_void) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if count > 2 || (count != 0 && heaps.is_null()) {
        state.error = E_INVALIDARG;
        return;
    }
    let guest = if count == 0 {
        &[]
    } else {
        // SAFETY: `heaps` is non-null with a non-zero `count` (checked above) and holds `count` pointers (the
        // proxy contract).
        unsafe { slice::from_raw_parts(heaps, count as usize) }
    };
    let mut native = [ptr::null_mut(); 2];
    let mut retained = [None, None];
    let mut previous = None;
    let mut resource_heap = None;
    let mut descriptor_arena = None;
    for (index, &object) in guest.iter().enumerate() {
        // SAFETY: `object` is null or a live guest heap (the proxy contract), and `parent(&list.parent)` is
        // the list's device (commands module docs).
        let Some(heap) = (unsafe { device::descriptor_heap(object, parent(&list.parent)) }) else {
            state.error = E_INVALIDARG;
            return;
        };
        let desc = &heap.state.desc;
        if desc.Flags != D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE || previous == Some(desc.Type) {
            state.error = E_INVALIDARG;
            return;
        }
        if let Some(views) = &heap.state.placed_views {
            descriptor_arena = heap.state.arena.clone();
            resource_heap = Some(ResourceHeap {
                // descriptor_heap validated this guest pageable and its device.
                // SAFETY: `descriptor_heap` found `object` a live guest heap of this device, which the title
                // keeps alive through the call.
                guest: unsafe { ID3D12Pageable::from_raw_borrowed(&object) }
                    .expect("validated non-null pageable")
                    .clone(),
                cpu: views.range.clone(),
                // SAFETY: the heap's native object is live; the call only reads its start.
                gpu: unsafe { heap.native.GetGPUDescriptorHandleForHeapStart() }.ptr,
                stride: device::descriptor_paging::view_stride(
                    views.range.len(),
                    // SAFETY: the heap's native object is live; `GetDesc` only reads it.
                    unsafe { heap.native.GetDesc() }.NumDescriptors,
                    heap.state.arena.as_deref(),
                ),
            });
        }
        previous = Some(desc.Type);
        native[index] = heap.native.as_raw();
        retained[index] = Some(heap.native.clone());
    }
    state.resource_heap = resource_heap;
    state.descriptor_arena = descriptor_arena;
    state.bindings.heaps(&retained[..count as usize]);
    let cmd = state.native();
    // SAFETY: `native` holds the `count` native heaps found above, kept alive by `retained`, and the list's
    // native list is open.
    unsafe { (cmd.vtable().SetDescriptorHeaps)(cmd.as_raw(), count, native.as_ptr()) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn table<const COMPUTE: bool>(
    list: &List,
    index: u32,
    base: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    let state = &mut *state;
    let logical = base;
    // Binding consumes no records and pins no storage. The selected consumer
    // may need less than the root declares, or be selected after this call.
    let base =
        if state.descriptor_arena.as_ref().is_some_and(|arena| arena.contains(base.ptr)) { None } else { Some(base) };
    state.bindings.table::<COMPUTE>(index, base, logical);
    if let Some(base) = base {
        if COMPUTE {
            // SAFETY: the list's native list is open, and the call takes values only.
            unsafe { state.native().SetComputeRootDescriptorTable(index, base) };
        } else {
            // SAFETY: the list's native list is open, and the call takes values only.
            unsafe { state.native().SetGraphicsRootDescriptorTable(index, base) };
        }
    }
}
