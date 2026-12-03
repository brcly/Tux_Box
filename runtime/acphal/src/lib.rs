//! Rust provider for the Xbox audio processor heap and AcpHal entry points Frosty imports.
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
#![cfg_attr(
    not(test),
    deny(
        clippy::undocumented_unsafe_blocks,
        clippy::unwrap_used,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_lossless
    )
)]

use core::{ffi::c_void, mem::offset_of, mem::size_of, ptr};
use std::collections::BTreeMap;
use std::sync::{Mutex, Once};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32.cast_signed();
const E_OUTOFMEMORY: i32 = 0x8007_000Eu32.cast_signed();
// The APU facility code is 0xACA in bits 16-27, so a heap result reads 0x8ACA0001, not
// 0x800ACA01. The control asserts the value against the Rust constant, and the title's own
// error paths report it.
const APU_E_HEAP_ALREADY_ALLOCATED: i32 = 0x8ACA_0001u32.cast_signed();
const APU_E_HEAP_NOT_ALLOCATED: i32 = 0x8ACA_0002u32.cast_signed();
// The two allocation flags; each names one of the heaps.
const APU_ALLOC_CACHED: u32 = 0x1;
const APU_ALLOC_NONCACHED: u32 = 0x2;
// A non-cached size of 0 asks for the default ~1MB region.
const DEFAULT_NON_CACHED_SIZE: usize = 0x10_0000;
// A call before ApuCreateHeap allocates the defaults first: 64MB cached, ~1MB non-cached.
const DEFAULT_CACHED_SIZE: u32 = 64 << 20;
const ACP_ALREADY_ALLOCATED: i32 = 0x8AC8_0001u32.cast_signed();
const ACP_NOT_ALLOCATED: i32 = 0x8AC8_0002u32.cast_signed();
const DEFAULT_ALIGNMENT: usize = 16;
const SHAPE_CONTEXT_COUNT: usize = 6;

/// The context-set record. `abi.h` declares it as `apu_context_set`, `abi.cpp`
/// pins every size and offset, and the field order here is the one the title reads.
#[repr(C, packed(1))]
pub struct ShapeContexts {
    /// SRC contexts the caller asks for.
    pub num_src_contexts: u32,
    /// EQ/Comp contexts the caller asks for.
    pub num_eq_comp_contexts: u32,
    /// Filter/volume contexts the caller asks for.
    pub num_filt_vol_contexts: u32,
    /// DMA contexts the caller asks for.
    pub num_dma_contexts: u32,
    /// XMA contexts the caller asks for.
    pub num_xma_contexts: u32,
    /// PCM contexts the caller asks for.
    pub num_pcm_contexts: u32,
    /// Host address of the SRC array, filled in by the provider.
    pub src_context_array: *mut c_void,
    /// Host address of the EQ/Comp array, filled in by the provider.
    pub eq_comp_context_array: *mut c_void,
    /// Host address of the filter/volume array, filled in by the provider.
    pub filt_vol_context_array: *mut c_void,
    /// Host address of the DMA array, filled in by the provider.
    pub dma_context_array: *mut c_void,
    /// Host address of the XMA array, filled in by the provider.
    pub xma_context_array: *mut c_void,
    /// Host address of the PCM array, filled in by the provider.
    pub pcm_context_array: *mut c_void,
    /// APU address of the SRC array, filled in by the provider.
    pub apu_src_context_array: u32,
    /// APU address of the EQ/Comp array, filled in by the provider.
    pub apu_eq_comp_context_array: u32,
    /// APU address of the filter/volume array, filled in by the provider.
    pub apu_filt_vol_context_array: u32,
    /// APU address of the DMA array, filled in by the provider.
    pub apu_dma_context_array: u32,
    /// APU address of the XMA array, filled in by the provider.
    pub apu_xma_context_array: u32,
    /// APU address of the PCM array, filled in by the provider.
    pub apu_pcm_context_array: u32,
}

const SHAPE_COUNT_OFFSETS: [usize; SHAPE_CONTEXT_COUNT] = [
    offset_of!(ShapeContexts, num_src_contexts),
    offset_of!(ShapeContexts, num_eq_comp_contexts),
    offset_of!(ShapeContexts, num_filt_vol_contexts),
    offset_of!(ShapeContexts, num_dma_contexts),
    offset_of!(ShapeContexts, num_xma_contexts),
    offset_of!(ShapeContexts, num_pcm_contexts),
];
const SHAPE_ARRAY_OFFSETS: [usize; SHAPE_CONTEXT_COUNT] = [
    offset_of!(ShapeContexts, src_context_array),
    offset_of!(ShapeContexts, eq_comp_context_array),
    offset_of!(ShapeContexts, filt_vol_context_array),
    offset_of!(ShapeContexts, dma_context_array),
    offset_of!(ShapeContexts, xma_context_array),
    offset_of!(ShapeContexts, pcm_context_array),
];
const SHAPE_APU_OFFSETS: [usize; SHAPE_CONTEXT_COUNT] = [
    offset_of!(ShapeContexts, apu_src_context_array),
    offset_of!(ShapeContexts, apu_eq_comp_context_array),
    offset_of!(ShapeContexts, apu_filt_vol_context_array),
    offset_of!(ShapeContexts, apu_dma_context_array),
    offset_of!(ShapeContexts, apu_xma_context_array),
    offset_of!(ShapeContexts, apu_pcm_context_array),
];
// SHAPE_SRC, EQCOMP, FILTVOL, DMA, XMA, PCM. `abi.cpp` checks each against abi.h.
const SHAPE_CONTEXT_SIZES: [usize; SHAPE_CONTEXT_COUNT] = [32, 160, 32, 16, 64, 32];
const SHAPE_MAX_COUNTS: [u32; SHAPE_CONTEXT_COUNT] = [4096, 4096, 4096, 4096, 512, 3584];

const _: () = {
    assert!(size_of::<ShapeContexts>() == 0x60);
    assert!(SHAPE_COUNT_OFFSETS[0] == 0x00 && SHAPE_COUNT_OFFSETS[1] == 0x04);
    assert!(SHAPE_COUNT_OFFSETS[2] == 0x08 && SHAPE_COUNT_OFFSETS[3] == 0x0c);
    assert!(SHAPE_COUNT_OFFSETS[4] == 0x10 && SHAPE_COUNT_OFFSETS[5] == 0x14);
    assert!(SHAPE_ARRAY_OFFSETS[0] == 0x18 && SHAPE_ARRAY_OFFSETS[1] == 0x20);
    assert!(SHAPE_ARRAY_OFFSETS[2] == 0x28 && SHAPE_ARRAY_OFFSETS[3] == 0x30);
    assert!(SHAPE_ARRAY_OFFSETS[4] == 0x38 && SHAPE_ARRAY_OFFSETS[5] == 0x40);
    assert!(SHAPE_APU_OFFSETS[0] == 0x48 && SHAPE_APU_OFFSETS[1] == 0x4c);
    assert!(SHAPE_APU_OFFSETS[2] == 0x50 && SHAPE_APU_OFFSETS[3] == 0x54);
    assert!(SHAPE_APU_OFFSETS[4] == 0x58 && SHAPE_APU_OFFSETS[5] == 0x5c);
};

/// The state `ApuHeapGetState` reports for one heap.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    /// Bytes not allocated.
    pub bytes_free: u32,
    /// Bytes allocated.
    pub bytes_allocated: u32,
    /// Bytes lost to fragmentation; always 0 here.
    pub bytes_lost: u32,
    /// The largest block that can still be allocated.
    pub maximum_block_size_available: u32,
    /// Number of live allocations.
    pub allocation_count: u32,
}

const _: () = assert!(size_of::<ApuHeapState>() == 20);

struct ApuHeap {
    base: usize,
    size: usize,
    used: usize,
    // Offset -> byte size of live allocations; coalescing free spans map offset -> length.
    allocations: BTreeMap<usize, usize>,
    free: BTreeMap<usize, usize>,
    // APU addresses of the six SHAPE context arrays once allocated.
    shape_offsets: Option<[Option<u32>; SHAPE_CONTEXT_COUNT]>,
}

impl ApuHeap {
    fn with_range(base: usize, size: usize) -> Self {
        Self::with_span(base, 0, size)
    }

    /// A heap whose free space starts at `start` of the shared APU address space.
    fn with_span(base: usize, start: usize, size: usize) -> Self {
        let mut free = BTreeMap::new();
        if size > 0 {
            free.insert(start, size);
        }
        Self { base, size, used: 0, allocations: BTreeMap::new(), free, shape_offsets: None }
    }

    fn alloc(&mut self, size: usize, alignment: usize) -> Option<(usize, u32)> {
        if size == 0 || !alignment.is_power_of_two() {
            return None;
        }
        let mut chosen = None;
        for (&span_start, &span_len) in &self.free {
            let abs_start = self.base.checked_add(span_start)?;
            let aligned = abs_start.checked_add(alignment - 1)? & !(alignment - 1);
            let pad = aligned - abs_start;
            let needed = pad.checked_add(size)?;
            if needed <= span_len {
                let offset = aligned - self.base;
                let apu_address = u32::try_from(offset).ok()?;
                chosen = Some((span_start, span_len, offset, pad, apu_address));
                break;
            }
        }
        let (span_start, span_len, offset, pad, apu_address) = chosen?;
        self.free.remove(&span_start);
        if pad > 0 {
            self.free.insert(span_start, pad);
        }
        let tail = span_len - pad - size;
        if tail > 0 {
            self.free.insert(offset + size, tail);
        }
        self.allocations.insert(offset, size);
        self.used += size;
        Some((self.base + offset, apu_address))
    }

    fn free_offset(&mut self, mut offset: usize) -> bool {
        let Some(mut len) = self.allocations.remove(&offset) else {
            return false;
        };
        self.used = self.used.saturating_sub(len);
        if let Some(next_len) = self.free.remove(&(offset + len)) {
            len += next_len;
        }
        if let Some((&prev_start, prev_len)) = self.free.range_mut(..offset).next_back()
            && prev_start + *prev_len == offset
        {
            *prev_len += len;
            offset = prev_start;
            let _ = offset;
        } else {
            self.free.insert(offset, len);
        }
        true
    }

    fn contains_offset(&self, offset: usize, size: usize) -> bool {
        let Some((&start, &alloc_size)) = self.allocations.range(..=offset).next_back() else {
            return false;
        };
        let delta = offset - start;
        delta < alloc_size && size <= alloc_size - delta
    }

    fn max_free_span(&self) -> usize {
        self.free.values().copied().max().unwrap_or(0)
    }
}

static APU_HEAPS: Mutex<Option<ApuHeaps>> = Mutex::new(None);

/// The cached and non-cached heaps, sharing one APU address space.
struct ApuHeaps {
    cached: ApuHeap,
    non_cached: ApuHeap,
}

impl ApuHeaps {
    fn with_base(base: usize, cached_size: usize, non_cached_size: usize) -> Self {
        Self {
            cached: ApuHeap::with_range(base, cached_size),
            // Non-cached addresses follow the cached region in the same space.
            non_cached: ApuHeap::with_span(base, cached_size, non_cached_size),
        }
    }

    fn heap(&self, flags: u32) -> Option<&ApuHeap> {
        match flags {
            APU_ALLOC_CACHED => Some(&self.cached),
            APU_ALLOC_NONCACHED => Some(&self.non_cached),
            _ => None,
        }
    }

    fn heap_mut(&mut self, flags: u32) -> Option<&mut ApuHeap> {
        match flags {
            APU_ALLOC_CACHED => Some(&mut self.cached),
            APU_ALLOC_NONCACHED => Some(&mut self.non_cached),
            _ => None,
        }
    }
}

/// Host memory for the APU heaps.
///
/// The provider only ships for Windows. The Linux target exists for the unit tests, which have
/// no Win32 allocator, so the default heaps cannot be created there.
#[cfg(windows)]
fn host_alloc(size: usize) -> Option<usize> {
    // SAFETY: A null base requests a fresh region; size and protection are valid Win32 values.
    let base = unsafe { VirtualAlloc(ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    (base != 0).then_some(base)
}

#[cfg(not(windows))]
fn host_alloc(_size: usize) -> Option<usize> {
    None
}

fn create_apu_heaps(
    heaps: &mut Option<ApuHeaps>,
    cached_size_bytes: u32,
    non_cached_size_bytes: u32,
    allocate: impl FnOnce(usize) -> Option<usize>,
) -> i32 {
    // A cached size of 0 is E_INVALIDARG: it is the required size, while only the non-cached
    // size has a default.
    if cached_size_bytes == 0 {
        return E_INVALIDARG;
    }
    // One heap set exists for the life of the process.
    if heaps.is_some() {
        return APU_E_HEAP_ALREADY_ALLOCATED;
    }
    let cached_size = cached_size_bytes as usize;
    let non_cached_size = match non_cached_size_bytes {
        0 => DEFAULT_NON_CACHED_SIZE,
        // A title's size is for its own blocks. ProjectScarlett leaves 0x4000 bytes over, and
        // then takes 0x5780 of SHAPE contexts (#554), so it doesn't count them: they get the
        // default heap's room on top.
        size => (size as usize).saturating_add(DEFAULT_NON_CACHED_SIZE),
    };
    let Some(base) = allocate(cached_size.saturating_add(non_cached_size)) else {
        return E_OUTOFMEMORY;
    };
    *heaps = Some(ApuHeaps::with_base(base, cached_size, non_cached_size));
    S_OK
}

/// Allocate the default heaps when an APU method runs before ApuCreateHeap.
///
/// The first ACP HAL or APU call of any kind allocates a 64MB cached heap and a ~1MB
/// non-cached one, and a later ApuCreateHeap then fails with APU_E_HEAP_ALREADY_ALLOCATED, which
/// is what the title and our control both observe. TuxBox allocates them from the methods that
/// use heap memory (ApuAlloc, ApuHeapGetState and AcpHalAllocateShapeContexts).
/// The address queries and ApuFree answer "nothing is allocated" without allocating, which
/// matches what a fresh default heap would answer and leaves a later ApuCreateHeap able to
/// honour the sizes a title asks for.
fn ensure_default_heaps(heaps: &mut Option<ApuHeaps>, allocate: impl FnOnce(usize) -> Option<usize>) -> bool {
    heaps.is_some() || create_apu_heaps(heaps, DEFAULT_CACHED_SIZE, 0, allocate) == S_OK
}

fn allocate_block(
    size: usize,
    alignment: usize,
    flags: u32,
    allocate: impl FnOnce(usize) -> Option<usize>,
) -> Option<(usize, u32)> {
    let mut heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !ensure_default_heaps(&mut heaps, allocate) {
        return None;
    }
    heaps.as_mut()?.heap_mut(flags)?.alloc(size, alignment)
}

/// Create the host-backed memory region shared by the cached and non-cached APU heaps.
#[unsafe(export_name = "ApuCreateHeap")]
pub extern "system" fn apu_create_heap(cached_size_bytes: u32, non_cached_size_bytes: u32) -> i32 {
    let mut heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    create_apu_heaps(&mut heaps, cached_size_bytes, non_cached_size_bytes, host_alloc)
}

/// Allocate a block from the heap the flags name and return its 32-bit APU address.
///
/// # Safety
/// Each non-null output must point to a writable pointer-sized or 32-bit value, respectively.
#[unsafe(export_name = "ApuAlloc")]
pub unsafe extern "system" fn apu_alloc(
    block_out: *mut *mut c_void,
    address_out: *mut u32,
    size: u32,
    alignment: u32,
    flags: u32,
) -> i32 {
    if block_out.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // An alignment of 0, below four, or not a power of two is E_INVALIDARG.
    let alignment = alignment as usize;
    if alignment < 4 || !alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    // Only the cached or non-cached flag names a heap.
    if flags != APU_ALLOC_CACHED && flags != APU_ALLOC_NONCACHED {
        return E_INVALIDARG;
    }
    let Some((block, address)) = allocate_block(size as usize, alignment, flags, host_alloc) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: The caller's output pointers are required writable by this function's contract.
    unsafe {
        ptr::write_unaligned(block_out, block as *mut c_void);
        if !address_out.is_null() {
            ptr::write_unaligned(address_out, address);
        }
    }
    S_OK
}

fn apu_offset(block: *const c_void, size: usize) -> Option<u32> {
    let heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let heaps = heaps.as_ref()?;
    for heap in [&heaps.cached, &heaps.non_cached] {
        let Some(offset) = (block as usize).checked_sub(heap.base) else {
            continue;
        };
        if heap.contains_offset(offset, size) {
            return u32::try_from(offset).ok();
        }
    }
    None
}

/// Whether `block` lies in an APU heap and, for an alignment above 1, whether its APU address is a
/// multiple of `physical_alignment`.
#[unsafe(export_name = "ApuIsVirtualAddressValid")]
#[must_use]
pub extern "system" fn apu_is_virtual_address_valid(block: *const c_void, physical_alignment: u32) -> bool {
    let Some(apu_addr) = apu_offset(block, 1) else {
        return false;
    };
    if physical_alignment <= 1 {
        return true;
    }
    physical_alignment.is_power_of_two() && (apu_addr & (physical_alignment - 1)) == 0
}

/// The APU address of `block`, or 0 when it is not in an APU heap.
#[unsafe(export_name = "ApuMapVirtualAddress")]
#[must_use]
pub extern "system" fn apu_map_virtual_address(block: *const c_void) -> u32 {
    apu_offset(block, 1).unwrap_or(0)
}

/// The CPU address of APU address `address`, or null when no heap holds it.
#[unsafe(export_name = "ApuMapApuAddress")]
pub extern "system" fn apu_map_apu_address(address: u32) -> *mut c_void {
    let heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(heaps) = heaps.as_ref() else {
        return ptr::null_mut();
    };
    for heap in [&heaps.cached, &heaps.non_cached] {
        if heap.contains_offset(address as usize, 1) {
            return (heap.base + address as usize) as *mut c_void;
        }
    }
    ptr::null_mut()
}

/// Read the state fields of the heap the flag names.
fn heap_state(
    heaps: &mut Option<ApuHeaps>,
    flags: u32,
    allocate: impl FnOnce(usize) -> Option<usize>,
) -> Result<ApuHeapState, i32> {
    // A flag that names neither heap is E_INVALIDARG.
    if flags != APU_ALLOC_CACHED && flags != APU_ALLOC_NONCACHED {
        return Err(E_INVALIDARG);
    }
    // A call before ApuCreateHeap allocates the defaults first. This query has no
    // out-of-memory result, so a default heap that cannot be allocated is reported as a heap
    // that has not been allocated.
    if !ensure_default_heaps(heaps, allocate) {
        return Err(APU_E_HEAP_NOT_ALLOCATED);
    }
    match heaps.as_ref().and_then(|heaps| heaps.heap(flags)) {
        Some(heap) => Ok(ApuHeapState {
            bytes_free: u32::try_from(heap.size.saturating_sub(heap.used)).unwrap_or(u32::MAX),
            bytes_allocated: u32::try_from(heap.used).unwrap_or(u32::MAX),
            bytes_lost: 0,
            maximum_block_size_available: u32::try_from(heap.max_free_span()).unwrap_or(u32::MAX),
            allocation_count: u32::try_from(heap.allocations.len()).unwrap_or(u32::MAX),
        }),
        None => Err(APU_E_HEAP_NOT_ALLOCATED),
    }
}

/// # Safety
/// `state_out`, when non-null, must point to a writable 20-byte `ApuHeapState`.
#[unsafe(export_name = "ApuHeapGetState")]
pub unsafe extern "system" fn apu_heap_get_state(state_out: *mut ApuHeapState, flags: u32) -> i32 {
    if state_out.is_null() {
        return E_INVALIDARG;
    }
    let mut heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let state = match heap_state(&mut heaps, flags, host_alloc) {
        Ok(state) => state,
        Err(status) => return status,
    };
    // SAFETY: The caller's contract provides a writable 20-byte `ApuHeapState`.
    unsafe { ptr::write_unaligned(state_out, state) };
    S_OK
}

/// Free a previously allocated block back into the free list of its heap.
#[unsafe(export_name = "ApuFree")]
pub extern "system" fn apu_free(block: *mut c_void) -> i32 {
    if block.is_null() {
        return S_OK;
    }
    let mut heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(heaps) = heaps.as_mut() else {
        return S_OK;
    };
    for heap in [&mut heaps.cached, &mut heaps.non_cached] {
        if let Some(offset) = (block as usize).checked_sub(heap.base)
            && heap.free_offset(offset)
        {
            break;
        }
    }
    S_OK
}

unsafe fn read_shape_counts(contexts: *const ShapeContexts) -> [u32; SHAPE_CONTEXT_COUNT] {
    let mut counts = [0; SHAPE_CONTEXT_COUNT];
    for (count, offset) in counts.iter_mut().zip(SHAPE_COUNT_OFFSETS) {
        // SAFETY: The caller's contract provides a readable SHAPE context record.
        *count = unsafe { ptr::read_unaligned(contexts.cast::<u8>().add(offset).cast::<u32>()) };
    }
    counts
}

unsafe fn write_shape_arrays(contexts: *mut ShapeContexts, arrays: [Option<(usize, u32)>; SHAPE_CONTEXT_COUNT]) {
    for (index, array) in arrays.into_iter().enumerate() {
        let (pointer, apu_address) = match array {
            Some((virtual_address, apu_address)) => (virtual_address as *mut c_void, apu_address),
            None => (ptr::null_mut(), 0),
        };
        // SAFETY: The caller's contract provides a writable SHAPE context record.
        unsafe {
            ptr::write_unaligned(contexts.cast::<u8>().add(SHAPE_ARRAY_OFFSETS[index]).cast::<*mut c_void>(), pointer);
            ptr::write_unaligned(contexts.cast::<u8>().add(SHAPE_APU_OFFSETS[index]).cast::<u32>(), apu_address);
        }
    }
}

/// Allocate every requested SHAPE context array in the APU heap.
///
/// # Safety
/// `contexts` must point to at least `0x60` readable and writable bytes.
#[unsafe(export_name = "AcpHalAllocateShapeContexts")]
pub unsafe extern "system" fn acp_hal_allocate_shape_contexts(contexts: *mut ShapeContexts) -> i32 {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: The caller promises a readable 0x60-byte SHAPE context record.
    let counts = unsafe { read_shape_counts(contexts) };
    if counts.iter().zip(SHAPE_MAX_COUNTS).any(|(&count, maximum)| count > maximum) {
        return E_INVALIDARG;
    }
    // The maxima guarantee this sum cannot overflow.
    if (counts[0] != 0 || counts[5] != 0) && counts[0] != counts[4] + counts[5] {
        return E_INVALIDARG;
    }

    let mut heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // acphal.h: the context arrays come from the non-cached heap, whose default size is
    // large enough for the maximum number of each context type.
    if !ensure_default_heaps(&mut heaps, host_alloc) {
        return E_OUTOFMEMORY;
    }
    let Some(heaps) = heaps.as_mut() else {
        return E_OUTOFMEMORY;
    };
    // SHAPE contexts and notifications are taken from the non-cached heap.
    let heap = &mut heaps.non_cached;
    if heap.shape_offsets.is_some() {
        return ACP_ALREADY_ALLOCATED;
    }

    let mut offsets: [Option<u32>; SHAPE_CONTEXT_COUNT] = [None; SHAPE_CONTEXT_COUNT];
    for index in 0..SHAPE_CONTEXT_COUNT {
        let count = counts[index] as usize;
        if count == 0 {
            continue;
        }
        // The maxima guarantee this product cannot overflow.
        let bytes = count * SHAPE_CONTEXT_SIZES[index];
        let Some((array, apu_address)) = heap.alloc(bytes, DEFAULT_ALIGNMENT) else {
            for offset in offsets.into_iter().flatten() {
                heap.free_offset(offset as usize);
            }
            return E_OUTOFMEMORY;
        };
        // SAFETY: `array` is a live allocation of `bytes` bytes in this heap.
        unsafe { ptr::write_bytes(array as *mut u8, 0, bytes) };
        offsets[index] = Some(apu_address);
    }

    let arrays =
        offsets.map(|apu_address| apu_address.map(|apu_address| (heap.base + apu_address as usize, apu_address)));
    heap.shape_offsets = Some(offsets);
    // SAFETY: The caller promises the context record is writable.
    unsafe { write_shape_arrays(contexts, arrays) };
    S_OK
}

type HalConnect = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;
type HalDisconnect = unsafe extern "system" fn(*mut c_void) -> i32;
type HalSubmitCommand = unsafe extern "system" fn(*mut c_void, u32, u64, u32, *const c_void, u32) -> i32;
type HalPopMessage = unsafe extern "system" fn(*mut c_void, *mut c_void) -> bool;
type HalGetNumMessages = unsafe extern "system" fn(*mut c_void) -> u32;
type HalRelease = unsafe extern "system" fn(*mut c_void);

#[repr(C)]
struct HalVtable {
    connect: HalConnect,
    disconnect: HalDisconnect,
    submit_command: HalSubmitCommand,
    pop_message: HalPopMessage,
    get_num_messages: HalGetNumMessages,
    release: HalRelease,
}

#[repr(C)]
struct HalObject {
    vtable: *const HalVtable,
}

/// Say once per channel call kind that the queue behind the channel does not exist.
/// Every channel call answers as earlier builds did, so a title's audio path keeps
/// working; these warnings are how the missing implementation stays visible.
fn warn_missing_queue(warned: &Once, detail: impl FnOnce() -> String) {
    warned.call_once(|| {
        eprintln!("acphal: WARNING: the ACP command queue is not implemented; {} is accepted without it", detail());
    });
}

// The title treats a failed Connect as fatal for audio initialisation, and earlier
// builds answered S_OK here, so this keeps that observable outcome instead of
// turning the missing queue into a failed startup. The absence is reported once in
// the log; the queue itself is still not implemented.
unsafe extern "system" fn hal_connect(_this: *mut c_void, num_commands: u32, num_messages: u32) -> i32 {
    static WARNED: Once = Once::new();
    warn_missing_queue(&WARNED, || format!("Connect(commands={num_commands}, messages={num_messages})"));
    S_OK
}

// Earlier builds answered S_OK here too; the channel has no queue to tear down.
unsafe extern "system" fn hal_disconnect(_this: *mut c_void) -> i32 {
    static WARNED: Once = Once::new();
    warn_missing_queue(&WARNED, || "Disconnect()".to_string());
    S_OK
}

// Earlier builds accepted every command and did nothing with it. That outcome is
// kept so the title's audio path proceeds; the command is discarded, and the
// missing queue is reported in the log rather than in the result.
unsafe extern "system" fn hal_submit_command(
    _this: *mut c_void,
    command: u32,
    command_id: u64,
    audio_frame: u32,
    _data: *const c_void,
    _notification: u32,
) -> i32 {
    static WARNED: Once = Once::new();
    warn_missing_queue(&WARNED, || {
        format!("SubmitCommand(command={command}, command_id={command_id}, audio_frame={audio_frame})")
    });
    S_OK
}

unsafe extern "system" fn hal_pop_message(_this: *mut c_void, _message: *mut c_void) -> bool {
    false
}

unsafe extern "system" fn hal_get_num_messages(_this: *mut c_void) -> u32 {
    0
}

unsafe extern "system" fn hal_release(this: *mut c_void) {
    if !this.is_null() {
        // SAFETY: `this` came from the `Box` created by `acp_hal_create` and is released once.
        drop(unsafe { Box::from_raw(this as *mut HalObject) });
    }
}

static HAL_VTABLE: HalVtable = HalVtable {
    connect: hal_connect,
    disconnect: hal_disconnect,
    submit_command: hal_submit_command,
    pop_message: hal_pop_message,
    get_num_messages: hal_get_num_messages,
    release: hal_release,
};

/// Create a real six-slot `acp_channel` object. Its channel keeps the previous success
/// results and warns that command processing is not implemented, so a title's audio
/// start-up behaves as it did before.
///
/// # Safety
/// `object_out` must point to a writable pointer-sized output.
#[unsafe(export_name = "AcpHalCreate")]
pub unsafe extern "system" fn acp_hal_create(object_out: *mut *mut c_void) -> i32 {
    if object_out.is_null() {
        return E_INVALIDARG;
    }
    let object = Box::new(HalObject { vtable: &HAL_VTABLE });
    // SAFETY: The caller's contract provides a writable pointer-sized output.
    unsafe { ptr::write_unaligned(object_out, Box::into_raw(object) as *mut c_void) };
    S_OK
}

/// Release every SHAPE context array back into the non-cached APU heap.
#[unsafe(export_name = "AcpHalReleaseShapeContexts")]
pub extern "system" fn acp_hal_release_shape_contexts() -> i32 {
    let mut heaps = APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(heaps) = heaps.as_mut() else {
        return ACP_NOT_ALLOCATED;
    };
    let heap = &mut heaps.non_cached;
    let Some(offsets) = heap.shape_offsets.take() else {
        return ACP_NOT_ALLOCATED;
    };
    for offset in offsets.into_iter().flatten() {
        heap.free_offset(offset as usize);
    }
    S_OK
}

#[cfg(test)]
#[path = "tests/lib.rs"]
mod tests;
