//! Memory the provider asks the driver for, by what it holds.
//!
//! The memory ledger (`placement::budget`) reports the driver's totals per
//! segment, which say nothing about who allocated. Each heap or committed
//! resource the provider creates carries a charge: its size, its category and
//! whether its heap lives in system or video memory. The charge rides on the
//! driver object as private data, so the driver drops it, and the bytes leave
//! the total, when the object's last reference goes.
use crate::proxy::Slots;
use core::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC, ID3D12Device, ID3D12Heap, ID3D12Object, ID3D12Resource,
};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What a charged allocation holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Category {
    /// A heap the title created.
    TitleHeap,
    /// A committed resource the title created.
    TitleCommitted,
    /// Memory behind a placed texture the provider backs itself.
    Placement,
    /// Staging for title texture bytes on their way to the card.
    TextureUpload,
    /// Readback of textures the GPU wrote, on their way to title memory.
    TextureReadback,
    /// Pages residency gives a texture near the video memory budget.
    Residency,
    /// Card memory behind render targets the title places in its own memory.
    RenderHeap,
    /// Depth and stencil planes the provider keeps beside the title's.
    DepthStencil,
    /// A copy of title memory for hosts that cannot import it.
    Shadow,
    /// A resource standing in for title memory that could not be imported.
    ImportCopy,
    /// Acceleration structures the provider rebuilds.
    Blas,
    /// Buffers mirroring descriptor views.
    Mirror,
    /// Staging for copies through title memory.
    Staging,
    /// Each queue's scratch for texture copies, as large as its largest copy.
    Scratch,
    /// Heap write bitmaps of command lists, and the zeros that clear them.
    Bitmaps,
    /// Video-memory copies of title pages the GPU reads through tiles.
    TileCopies,
    /// Presentation and the overlay.
    Present,
    /// Diagnostics and probes.
    Diagnostics,
}

const CATEGORIES: usize = 18;

impl Category {
    const ALL: [Category; CATEGORIES] = [
        Category::TitleHeap,
        Category::TitleCommitted,
        Category::Placement,
        Category::TextureUpload,
        Category::TextureReadback,
        Category::Residency,
        Category::RenderHeap,
        Category::DepthStencil,
        Category::Shadow,
        Category::ImportCopy,
        Category::Blas,
        Category::Mirror,
        Category::Staging,
        Category::Scratch,
        Category::Bitmaps,
        Category::TileCopies,
        Category::Present,
        Category::Diagnostics,
    ];

    fn name(self) -> &'static str {
        match self {
            Category::TitleHeap => "title heaps",
            Category::TitleCommitted => "title committed",
            Category::Placement => "placements",
            Category::TextureUpload => "texture uploads",
            Category::TextureReadback => "texture readback",
            Category::Residency => "residency",
            Category::RenderHeap => "render heaps",
            Category::DepthStencil => "depth/stencil",
            Category::Shadow => "shadows",
            Category::ImportCopy => "import copies",
            Category::Blas => "BLAS",
            Category::Mirror => "mirrors",
            Category::Staging => "staging",
            Category::Scratch => "copy scratch",
            Category::Bitmaps => "write bitmaps",
            Category::TileCopies => "tile copies",
            Category::Present => "present",
            Category::Diagnostics => "diagnostics",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Bytes and objects per category, each split [video, system].
struct Totals {
    bytes: [[AtomicU64; 2]; CATEGORIES],
    objects: [[AtomicU64; 2]; CATEGORIES],
}

static TOTALS: Totals = Totals {
    bytes: [const { [const { AtomicU64::new(0) }; 2] }; CATEGORIES],
    objects: [const { [const { AtomicU64::new(0) }; 2] }; CATEGORIES],
};

/// One allocation's share of the totals, returned when it drops.
pub(crate) struct Charge {
    category: Category,
    system: bool,
    bytes: u64,
}

impl Charge {
    pub(crate) fn new(category: Category, system: bool, bytes: u64) -> Self {
        let (c, s) = (category.index(), usize::from(system));
        TOTALS.bytes[c][s].fetch_add(bytes, Ordering::Relaxed);
        TOTALS.objects[c][s].fetch_add(1, Ordering::Relaxed);
        Self { category, system, bytes }
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        let (c, s) = (self.category.index(), usize::from(self.system));
        TOTALS.bytes[c][s].fetch_sub(self.bytes, Ordering::Relaxed);
        TOTALS.objects[c][s].fetch_sub(1, Ordering::Relaxed);
    }
}

/// Whether a heap with these properties lives in system memory on a card
/// with its own memory.
pub(crate) fn system_heap(properties: &D3D12_HEAP_PROPERTIES) -> bool {
    match properties.Type {
        D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK => true,
        D3D12_HEAP_TYPE_CUSTOM => properties.MemoryPoolPreference == D3D12_MEMORY_POOL_L0,
        _ => false,
    }
}

const CHARGE: GUID = GUID::from_u128(0x5b0c_93f1_4a2e_4c6b_9d1e_7f30_a8c2_e641);

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn charge_query(
    this: *mut crate::proxy::Proxy<(), Charge>,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null (checked above) and writable (the proxy contract).
    unsafe { out.write(core::ptr::null_mut()) };
    // SAFETY: `iid` is non-null here and points to a GUID (the proxy contract).
    if iid.is_null() || unsafe { iid.read_unaligned() } != IUnknown::IID {
        return E_NOINTERFACE;
    }
    // SAFETY: `this` is a live proxy, and `out` non-null and writable (the proxy contract).
    unsafe {
        crate::proxy::add_ref(this);
        out.write(this.cast());
    }
    S_OK
}

static SLOTS: Slots<3> = [
    crate::slot!(charge_query),
    crate::slot!(crate::proxy::add_ref::<(), Charge>),
    crate::slot!(crate::proxy::release::<(), Charge>),
];

/// Attach a charge to a driver object. The charge returns its bytes when the
/// object is destroyed; if it cannot be attached it returns them at once.
fn attach(object: &ID3D12Object, charge: Charge) {
    let mut out = core::ptr::null_mut();
    // SAFETY: `SLOTS` is an IUnknown table for `Proxy<(), Charge>`; the proxy
    // owns the charge and frees it on its final release.
    unsafe {
        if crate::proxy::allocate(&SLOTS, &[], (), None, charge, &mut out).is_err() || out.is_null() {
            return;
        }
        let marker = IUnknown::from_raw(out);
        let _ = object.SetPrivateDataInterface(&CHARGE, &marker);
    }
}

/// Charge a heap the provider created by its own size and properties.
pub(crate) fn heap(heap: &ID3D12Heap, category: Category) {
    // SAFETY: plain query of a live heap.
    let desc = unsafe { heap.GetDesc() };
    if let Ok(object) = heap.cast::<ID3D12Object>() {
        attach(&object, Charge::new(category, system_heap(&desc.Properties), desc.SizeInBytes));
    }
}

/// Charge a committed resource the provider created on a heap with these
/// properties.
pub(crate) fn committed(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    properties: &D3D12_HEAP_PROPERTIES,
    category: Category,
) {
    // SAFETY: plain query of a live resource.
    let Some(bytes) = allocation_bytes(device, &unsafe { resource.GetDesc() }) else {
        return;
    };
    if let Ok(object) = resource.cast::<ID3D12Object>() {
        attach(&object, Charge::new(category, system_heap(properties), bytes));
    }
}

/// The bytes the driver sets aside for a resource with this description, or
/// `None` when it cannot say. The driver answers `u64::MAX` then, even for
/// some resources it did create (an R9G9B9E5 texture with unordered access on
/// NVIDIA); charged, that would wrap the totals.
fn allocation_bytes(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    // SAFETY: plain query of a live device.
    let bytes = unsafe { device.GetResourceAllocationInfo(0, core::slice::from_ref(desc)) }.SizeInBytes;
    (bytes != u64::MAX).then_some(bytes)
}

/// Charge host memory the provider allocated itself, such as a shadow copy.
/// The charge returns its bytes when dropped.
pub(crate) fn host(category: Category, bytes: u64) -> Charge {
    Charge::new(category, true, bytes)
}

/// The categories holding memory, for the ledger: `name v/s MiB (objects)`.
pub(crate) fn text() -> String {
    let mib = |b: u64| b >> 20;
    let parts: Vec<String> = Category::ALL
        .iter()
        .filter_map(|&c| {
            let i = c.index();
            let [video, system] = [0, 1].map(|s| TOTALS.bytes[i][s].load(Ordering::Relaxed));
            let objects: u64 = (0..2).map(|s| TOTALS.objects[i][s].load(Ordering::Relaxed)).sum();
            (objects != 0).then(|| format!("{} {}/{} ({objects})", c.name(), mib(video), mib(system)))
        })
        .collect();
    if parts.is_empty() { "none".into() } else { parts.join(", ") }
}

/// Totals [video, system] in bytes over every category.
pub(crate) fn totals() -> [u64; 2] {
    [0, 1].map(|s| (0..CATEGORIES).map(|c| TOTALS.bytes[c][s].load(Ordering::Relaxed)).sum())
}

#[cfg(test)]
#[path = "../tests/device/charges.rs"]
mod tests;
