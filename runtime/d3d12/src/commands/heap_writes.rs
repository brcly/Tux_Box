//! A command list's heap write bitmap (see `tuxbox_dxbc::heap_writes`).
//!
//! A program that stores images through views it picks from the resource heap
//! at run time can write any texture with a view there. Its translation sets
//! one bit per guest heap slot it stores through in a buffer bound at an
//! appended root UAV. The list keeps one such buffer, clears it where a draw
//! or dispatch first binds it, and names the heaps those draws index. After
//! the batch the provider reads the bits back and publishes only the textures
//! at those slots (`placement::heap_writes`), where it published every
//! writable texture in the heap before.
use super::descriptors::ResourceHeap;
use core::ops::Range;
use std::sync::Mutex;
use windows::Win32::Foundation::E_POINTER;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Interface, Result};

/// One list's bitmap and the heaps its draws index while it records writes.
pub(crate) struct HeapWrites {
    bitmap: ID3D12Resource,
    /// The heaps draws that store through the bitmap index.
    heaps: Vec<Heap>,
    /// The heaps draws that note their reads in it index (`read_residency`).
    read_heaps: Vec<Heap>,
    /// The clear is recorded in the current recording.
    cleared: bool,
    /// A dispatch counts its loops in the region after the bitmap
    /// (`device::loop_report`).
    reported: bool,
}

/// What a submitted list's draws recorded: the bitmap to read back after the
/// batch and the heaps whose slots it names, for stores and for reads.
#[derive(Clone)]
pub(crate) struct Use {
    pub(crate) bitmap: ID3D12Resource,
    pub(crate) heaps: Vec<Heap>,
    pub(crate) read_heaps: Vec<Heap>,
}

/// A heap's CPU range and descriptor stride, and the arena that places guest
/// indices in it: guest slot `n` is the view at `start + slot * stride`,
/// where `slot` is the arena's resident slot for `n`, or `n` without one.
#[derive(Clone)]
pub(crate) struct Heap {
    pub(crate) range: Range<usize>,
    pub(crate) stride: usize,
    pub(crate) arena: Option<std::sync::Arc<crate::device::descriptor_paging::Arena>>,
}

impl Heap {
    fn same(&self, other: &Self) -> bool {
        self.range == other.range
            && self.arena.as_ref().map(std::sync::Arc::as_ptr) == other.arena.as_ref().map(std::sync::Arc::as_ptr)
    }

    /// The guest slot at `position` in this heap's range, the reverse of
    /// [`Self::position`], if any.
    pub(crate) fn guest_slot(&self, position: u32) -> Option<u32> {
        match &self.arena {
            Some(arena) => arena.guest_slot(position),
            None => Some(position),
        }
    }

    /// Where guest slot `slot` sits in this heap's range, if anywhere.
    pub(crate) fn position(&self, slot: u32) -> Option<u32> {
        match &self.arena {
            Some(arena) => arena.resident_slot(slot),
            None => Some(slot),
        }
    }
}

impl HeapWrites {
    /// Start a new recording: the bitmap is cleared again where it is first bound.
    pub(super) fn reset(slot: &mut Option<Self>) {
        if let Some(writes) = slot {
            writes.heaps.clear();
            writes.read_heaps.clear();
            writes.cleared = false;
            writes.reported = false;
        }
    }

    /// The bitmap's address for a draw or dispatch about to be recorded on
    /// `list` through `heap`. The first one in a recording clears the bitmap.
    /// `stores` says the program stores images through it; otherwise it only
    /// notes what it reads.
    pub(super) fn bind(
        slot: &mut Option<Self>,
        list: &ID3D12GraphicsCommandList,
        heap: &ResourceHeap,
        arena: Option<&std::sync::Arc<crate::device::descriptor_paging::Arena>>,
        resources: &crate::device::MediaResources,
        stores: bool,
    ) -> Result<u64> {
        let writes = Self::cleared(slot, list, resources)?;
        let used = Heap { range: heap.cpu.clone(), stride: heap.table_stride(), arena: arena.cloned() };
        let heaps = if stores { &mut writes.heaps } else { &mut writes.read_heaps };
        if !heaps.iter().any(|known| known.same(&used)) {
            heaps.try_reserve(1).map_err(|_| windows::Win32::Foundation::E_OUTOFMEMORY)?;
            heaps.push(used);
        }
        // SAFETY: `writes.bitmap` is a live buffer; the call only reads its address.
        Ok(unsafe { writes.bitmap.GetGPUVirtualAddress() })
    }

    /// The report UAV's slot and address for a dispatch whose table has one
    /// (`ComputeTable::loop_report`): the region after the bitmap.
    pub(super) fn report(
        slot: &mut Option<Self>,
        list: &ID3D12GraphicsCommandList,
        resources: &crate::device::MediaResources,
        root: Option<u32>,
    ) -> Result<Option<(u32, u64)>> {
        let Some(root) = root else { return Ok(None) };
        let writes = Self::cleared(slot, list, resources)?;
        writes.reported = true;
        // SAFETY: `writes.bitmap` is a live buffer; the call only reads its address.
        let address = unsafe { writes.bitmap.GetGPUVirtualAddress() };
        Ok(Some((root, address + tuxbox_dxbc::loop_report::OFFSET)))
    }

    /// This list's buffer, cleared in the current recording.
    fn cleared<'a>(
        slot: &'a mut Option<Self>,
        list: &ID3D12GraphicsCommandList,
        resources: &crate::device::MediaResources,
    ) -> Result<&'a mut Self> {
        let mut device = None::<ID3D12Device>;
        // SAFETY: `list` is a live native list, and `device` a local `Option` the call fills.
        unsafe { list.GetDevice(&mut device)? };
        let device = device.ok_or(E_POINTER)?;
        let writes = match slot {
            Some(writes) => writes,
            None => slot.insert(Self {
                bitmap: bitmap(&device)?,
                heaps: Vec::new(),
                read_heaps: Vec::new(),
                cleared: false,
                reported: false,
            }),
        };
        if !writes.cleared {
            // The bitmap decays to COMMON after every ExecuteCommandLists; the
            // copy promotes it, and the barrier hands it to the programs.
            let zero = zeros(&device)?;
            let bytes = width();
            // SAFETY: `list` is open, and the bitmap and the zero buffer are live buffers of at least
            // `bytes`.
            unsafe {
                list.CopyBufferRegion(&writes.bitmap, 0, &zero, 0, bytes);
                list.ResourceBarrier(&[transition(&writes.bitmap)]);
            }
            let mut held = resources.lock().unwrap_or_else(|e| e.into_inner());
            for object in [writes.bitmap.cast::<ID3D12Pageable>()?, zero.cast::<ID3D12Pageable>()?] {
                if !held.contains(&object) {
                    held.try_reserve(1).map_err(|_| windows::Win32::Foundation::E_OUTOFMEMORY)?;
                    held.push(object);
                }
            }
            writes.cleared = true;
        }
        Ok(writes)
    }

    /// What a submission must read back for this list, if a draw recorded writes.
    pub(crate) fn submitted(slot: &Option<Self>) -> Option<Use> {
        slot.as_ref()
            .filter(|writes| {
                writes.cleared && (writes.reported || !(writes.heaps.is_empty() && writes.read_heaps.is_empty()))
            })
            .map(|writes| Use {
                bitmap: writes.bitmap.clone(),
                heaps: writes.heaps.clone(),
                read_heaps: writes.read_heaps.clone(),
            })
    }
}

fn transition(bitmap: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: core::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: the barrier borrows the bitmap, which outlives the call.
                pResource: unsafe { core::mem::transmute_copy(bitmap) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            }),
        },
    }
}

fn buffer_desc(flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width(),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// Bytes of a list's buffer: the bitmap's two halves, then the loop report
/// while it is on.
pub(crate) fn width() -> u64 {
    tuxbox_dxbc::heap_writes::TOTAL + crate::device::loop_report::region()
}

fn bitmap(device: &ID3D12Device) -> Result<ID3D12Resource> {
    crate::device::placement::charged_buffer(
        device,
        crate::device::charges::Category::Staging,
        &buffer_desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    )
}

/// A buffer of zeros the clears copy from, one per device. A committed
/// buffer starts zeroed, and nothing writes this one.
fn zeros(device: &ID3D12Device) -> Result<ID3D12Resource> {
    static ZEROS: Mutex<Vec<(usize, ID3D12Resource)>> = Mutex::new(Vec::new());
    let key = device.as_raw().addr();
    let mut zeros = ZEROS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, zero)) = zeros.iter().find(|(owner, _)| *owner == key) {
        return Ok(zero.clone());
    }
    let zero = crate::device::placement::charged_buffer(
        device,
        crate::device::charges::Category::Staging,
        &buffer_desc(D3D12_RESOURCE_FLAG_NONE),
    )?;
    zeros.push((key, zero.clone()));
    Ok(zero)
}
