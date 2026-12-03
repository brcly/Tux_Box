use super::*;
use std::sync::{Mutex, MutexGuard};

/// Tests that touch the process-wide heaps take this lock; cargo runs tests in parallel.
static HEAP_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_heaps() -> MutexGuard<'static, ()> {
    HEAP_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[repr(align(4096))]
struct AlignedRegion([u8; 65536]);

fn install_heap(size: usize) -> Box<AlignedRegion> {
    assert!(size <= 65536);
    let mut backing = Box::new(AlignedRegion([0xAA; 65536]));
    let base = backing.0.as_mut_ptr() as usize;
    *APU_HEAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ApuHeaps::with_base(base, 0, size));
    backing
}

fn shape_record(counts: [u32; SHAPE_CONTEXT_COUNT]) -> [u8; 0x60] {
    let mut record = [0xAA; 0x60];
    for (count, offset) in counts.iter().zip(SHAPE_COUNT_OFFSETS) {
        record[offset..offset + 4].copy_from_slice(&count.to_le_bytes());
    }
    record
}

fn shape_pointer(record: &[u8], index: usize) -> usize {
    // SAFETY: `record` is a full apu_context_set byte image.
    unsafe { ptr::read_unaligned(record.as_ptr().add(SHAPE_ARRAY_OFFSETS[index]).cast::<usize>()) }
}

fn shape_apu_address(record: &[u8], index: usize) -> u32 {
    // SAFETY: `record` is a full apu_context_set byte image.
    unsafe { ptr::read_unaligned(record.as_ptr().add(SHAPE_APU_OFFSETS[index]).cast::<u32>()) }
}

fn assert_zeroed(pointer: usize, bytes: usize) {
    // SAFETY: The shape allocator returned this live allocation of `bytes` bytes.
    let data = unsafe { std::slice::from_raw_parts(pointer as *const u8, bytes) };
    assert!(data.iter().all(|&byte| byte == 0));
}

fn allocate_shape(record: &mut [u8; 0x60]) -> i32 {
    // SAFETY: `record` is a full writable apu_context_set byte image.
    unsafe { acp_hal_allocate_shape_contexts(record.as_mut_ptr().cast::<ShapeContexts>()) }
}

#[test]
fn apu_heap_frees_and_coalesces_adjacent_blocks() {
    let mut heap = ApuHeap::with_range(0x1000_0000, 4096);
    let (p0, a0) = heap.alloc(1024, 16).unwrap();
    let (p1, a1) = heap.alloc(1024, 16).unwrap();
    let (p2, a2) = heap.alloc(1024, 16).unwrap();
    assert_eq!((a0, a1, a2), (0, 1024, 2048));
    assert_eq!(heap.used, 3072);
    assert!(heap.contains_offset(a1 as usize, 1024));
    assert!(heap.free_offset(a1 as usize));
    assert!(!heap.contains_offset(a1 as usize, 1));
    assert_eq!(heap.used, 2048);
    assert!(heap.free_offset(a0 as usize));
    assert!(heap.free_offset(a2 as usize));
    assert_eq!(heap.used, 0);
    // Full 4096 bytes should now be coalesced and reusable in a single alloc.
    let (p_full, a_full) = heap.alloc(4096, 16).unwrap();
    assert_eq!((p_full, a_full), (p0, 0));
    let _ = (p1, p2);
}

/// One heap set persists for the process, so a second ApuCreateHeap reports the first.
#[test]
fn apu_create_heap_second_call_reports_already_allocated() {
    let mut heaps = None;
    assert_eq!(
        create_apu_heaps(&mut heaps, 4096, 0, |size| {
            // A zero non-cached size asks for the default ~1MB region.
            assert_eq!(size, 4096 + DEFAULT_NON_CACHED_SIZE);
            Some(0x1000_0000)
        }),
        S_OK
    );
    assert_eq!(
        create_apu_heaps(&mut heaps, 8192, 8192, |_| panic!("a second ApuCreateHeap must not allocate host memory")),
        APU_E_HEAP_ALREADY_ALLOCATED
    );
    // A failed allocation leaves no heap behind, so the next call is not "already allocated".
    let mut empty = None;
    assert_eq!(create_apu_heaps(&mut empty, 4096, 0, |_| None), E_OUTOFMEMORY);
    assert!(empty.is_none());
    assert_eq!(create_apu_heaps(&mut empty, 4096, 0, |_| Some(0x2000_0000)), S_OK);
}

/// A cached size of 0 is E_INVALIDARG: it is the required size, not a defaulted one.
#[test]
fn apu_create_heap_rejects_a_zero_cached_size() {
    let mut heaps = None;
    assert_eq!(
        create_apu_heaps(&mut heaps, 0, 65536, |_| panic!("an invalid cached size must not allocate host memory")),
        E_INVALIDARG
    );
    assert!(heaps.is_none());
    assert_eq!(
        create_apu_heaps(&mut heaps, 0, 0, |_| panic!("an invalid cached size must not allocate host memory")),
        E_INVALIDARG
    );
    assert!(heaps.is_none());
}

/// A call before ApuCreateHeap allocates 64MB cached and ~1MB non-cached first.
#[test]
fn apu_heap_get_state_allocates_the_default_heaps() {
    let mut heaps = None;
    let state = heap_state(&mut heaps, APU_ALLOC_CACHED, |size| {
        assert_eq!(size, DEFAULT_CACHED_SIZE as usize + DEFAULT_NON_CACHED_SIZE);
        Some(0x1000_0000)
    });
    assert_eq!(
        state,
        Ok(ApuHeapState {
            bytes_free: DEFAULT_CACHED_SIZE,
            bytes_allocated: 0,
            bytes_lost: 0,
            maximum_block_size_available: DEFAULT_CACHED_SIZE,
            allocation_count: 0,
        })
    );
    assert_eq!(
        heap_state(&mut heaps, APU_ALLOC_NONCACHED, |_| panic!("the heaps exist, so nothing may be allocated again")),
        Ok(ApuHeapState {
            bytes_free: DEFAULT_NON_CACHED_SIZE as u32,
            bytes_allocated: 0,
            bytes_lost: 0,
            maximum_block_size_available: DEFAULT_NON_CACHED_SIZE as u32,
            allocation_count: 0,
        })
    );
}

/// A heap that could not be allocated reports APU_E_HEAP_NOT_ALLOCATED, not a zeroed state.
#[test]
fn apu_heap_get_state_reports_a_heap_that_could_not_be_allocated() {
    let mut heaps = None;
    assert_eq!(heap_state(&mut heaps, APU_ALLOC_CACHED, |_| None), Err(APU_E_HEAP_NOT_ALLOCATED));
    assert!(heaps.is_none());
    // The value the title's error paths report, pinned by the control's static assert.
    assert_eq!(APU_E_HEAP_NOT_ALLOCATED, 0x8ACA_0002u32 as i32);
}

/// The cached and non-cached flags name separate heaps.
#[test]
fn apu_alloc_uses_the_heap_named_by_the_flags() {
    const CACHED: usize = 4096;
    const NON_CACHED: usize = 4096;

    let _guard = lock_heaps();
    #[repr(align(4096))]
    struct AlignedRegion([u8; CACHED + NON_CACHED]);

    let mut backing = Box::new(AlignedRegion([0; CACHED + NON_CACHED]));
    let base = backing.0.as_mut_ptr() as usize;
    *APU_HEAPS.lock().unwrap() = Some(ApuHeaps::with_base(base, CACHED, NON_CACHED));

    let mut cached = ptr::null_mut();
    let mut cached_addr = u32::MAX;
    assert_eq!(unsafe { apu_alloc(&mut cached, &mut cached_addr, 4096, 4096, APU_ALLOC_CACHED) }, S_OK);
    assert_eq!(cached_addr, 0);

    let mut non_cached = ptr::null_mut();
    let mut non_cached_addr = u32::MAX;
    assert_eq!(unsafe { apu_alloc(&mut non_cached, &mut non_cached_addr, 4096, 4096, APU_ALLOC_NONCACHED,) }, S_OK);
    // The non-cached heap follows the cached one in the shared APU address space.
    assert_eq!(non_cached_addr as usize, CACHED);

    // Each heap has its own budget, so filling one does not consume the other.
    let mut extra = ptr::null_mut();
    let mut extra_addr = u32::MAX;
    assert_eq!(unsafe { apu_alloc(&mut extra, &mut extra_addr, 16, 4, APU_ALLOC_CACHED) }, E_OUTOFMEMORY);
    assert_eq!(unsafe { apu_alloc(&mut extra, &mut extra_addr, 16, 4, APU_ALLOC_NONCACHED) }, E_OUTOFMEMORY);

    // Both views map through the one APU address space.
    assert_eq!(apu_map_virtual_address(non_cached), non_cached_addr);
    assert_eq!(apu_map_apu_address(non_cached_addr), non_cached);
    assert_eq!(apu_map_virtual_address(cached), 0);
    assert_eq!(apu_map_apu_address(0), cached);
    assert!(apu_is_virtual_address_valid(non_cached, 4096));

    let mut state = ApuHeapState::default();
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_CACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (4096, 1));
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (4096, 1));

    assert_eq!(apu_free(non_cached), S_OK);
    assert_eq!(apu_free(cached), S_OK);
    // Freeing a non-cached block again must not disturb the cached heap.
    assert_eq!(apu_free(non_cached), S_OK);
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (0, 0));
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_CACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (0, 0));

    *APU_HEAPS.lock().unwrap() = None;
}

/// An alignment of 0, below four, or not a power of two is E_INVALIDARG.
#[test]
fn apu_alloc_rejects_unsupported_arguments() {
    let _guard = lock_heaps();
    #[repr(align(4096))]
    struct AlignedRegion([u8; 8192]);

    let mut backing = Box::new(AlignedRegion([0; 8192]));
    let base = backing.0.as_mut_ptr() as usize;
    *APU_HEAPS.lock().unwrap() = Some(ApuHeaps::with_base(base, 8192, 0));

    let mut block = ptr::null_mut();
    let mut address = u32::MAX;
    for alignment in [0, 1, 2, 3, 6, 12, 4095] {
        assert_eq!(
            unsafe { apu_alloc(&mut block, &mut address, 64, alignment, APU_ALLOC_CACHED) },
            E_INVALIDARG,
            "alignment {alignment}"
        );
    }
    // Only the two allocation flags name a heap.
    for flags in [0, 3, APU_ALLOC_CACHED | APU_ALLOC_NONCACHED] {
        assert_eq!(unsafe { apu_alloc(&mut block, &mut address, 64, 4, flags) }, E_INVALIDARG, "flags {flags}");
    }
    assert_eq!(unsafe { apu_alloc(&mut block, &mut address, 0, 4, APU_ALLOC_CACHED) }, E_INVALIDARG);
    assert_eq!(unsafe { apu_alloc(ptr::null_mut(), &mut address, 64, 4, APU_ALLOC_CACHED) }, E_INVALIDARG);
    let mut state = ApuHeapState::default();
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_CACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (0, 0));

    // An alignment above four is honoured rather than clamped to the default.
    let mut first = ptr::null_mut();
    let mut first_addr = u32::MAX;
    assert_eq!(unsafe { apu_alloc(&mut first, &mut first_addr, 4, 4, APU_ALLOC_CACHED) }, S_OK);
    assert_eq!(first_addr, 0);
    for alignment in [8, 16, 64] {
        assert_eq!(unsafe { apu_alloc(&mut block, &mut address, 64, alignment, APU_ALLOC_CACHED) }, S_OK);
        assert_eq!(address as usize % alignment as usize, 0, "alignment {alignment}");
        assert!(address >= 4, "alignment {alignment}");
        assert_eq!(apu_free(block), S_OK);
    }
    assert_eq!(apu_free(first), S_OK);

    *APU_HEAPS.lock().unwrap() = None;
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn apu_abi_state_alignment_and_shape_contexts() {
    let _guard = lock_heaps();
    #[repr(align(4096))]
    struct AlignedRegion([u8; 65536]);

    let mut backing = Box::new(AlignedRegion([0; 65536]));
    let base = backing.0.as_mut_ptr() as usize;
    {
        let mut heaps = APU_HEAPS.lock().unwrap();
        *heaps = Some(ApuHeaps::with_base(base, 32768, 32768));
    }

    let mut ptr1 = ptr::null_mut();
    let mut addr1 = u32::MAX;
    assert_eq!(unsafe { apu_alloc(&mut ptr1, &mut addr1, 1024, 2048, APU_ALLOC_CACHED) }, S_OK);
    // Alignment query must validate APU physical alignment, not byte length.
    assert!(apu_is_virtual_address_valid(ptr1, 2048));
    assert!(apu_is_virtual_address_valid(ptr1, 0));
    assert!(!apu_is_virtual_address_valid(unsafe { ptr1.cast::<u8>().add(16).cast() }, 2048));
    assert!(!apu_is_virtual_address_valid(ptr1, 3));

    let mut state = ApuHeapState {
        bytes_free: u32::MAX,
        bytes_allocated: u32::MAX,
        bytes_lost: u32::MAX,
        maximum_block_size_available: u32::MAX,
        allocation_count: u32::MAX,
    };
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_CACHED) }, S_OK);
    assert_eq!(
        state,
        ApuHeapState {
            bytes_free: 32768 - 1024,
            bytes_allocated: 1024,
            bytes_lost: 0,
            maximum_block_size_available: 32768 - 1024,
            allocation_count: 1,
        }
    );
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!(
        state,
        ApuHeapState {
            bytes_free: 32768,
            bytes_allocated: 0,
            bytes_lost: 0,
            maximum_block_size_available: 32768,
            allocation_count: 0,
        }
    );
    // A flag that names neither heap is E_INVALIDARG.
    assert_eq!(unsafe { apu_heap_get_state(&mut state, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { apu_heap_get_state(ptr::null_mut(), 0) }, E_INVALIDARG);

    let mut shape = shape_record([0, 0, 0, 0, 2, 0]);
    assert_eq!(allocate_shape(&mut shape), S_OK);
    let xma_ptr = shape_pointer(&shape, 4);
    let xma_apu = shape_apu_address(&shape, 4);
    assert_ne!(xma_ptr, 0);
    assert_eq!(xma_ptr - base, xma_apu as usize);
    // SHAPE contexts come from the non-cached heap.
    assert!(xma_apu as usize >= 32768);
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (128, 1));
    assert_zeroed(xma_ptr, 2 * SHAPE_CONTEXT_SIZES[4]);

    // Only one allocation is allowed until the arrays are released.
    assert_eq!(allocate_shape(&mut shape), ACP_ALREADY_ALLOCATED);
    assert_eq!(acp_hal_release_shape_contexts(), S_OK);
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!((state.bytes_allocated, state.allocation_count), (0, 0));
    assert_eq!(acp_hal_release_shape_contexts(), ACP_NOT_ALLOCATED);
    assert_eq!(apu_free(ptr1), S_OK);

    #[cfg(windows)]
    {
        *APU_HEAPS.lock().unwrap() = None;
        // A cached size of 0 is E_INVALIDARG, so a non-cached-only heap is rejected.
        assert_eq!(apu_create_heap(0, 65536), E_INVALIDARG);
        // The first APU call before ApuCreateHeap allocates the default heaps.
        assert_eq!(unsafe { apu_alloc(&mut ptr1, &mut addr1, 16, 16, APU_ALLOC_CACHED) }, S_OK);
        assert_eq!(apu_free(ptr1), S_OK);
        // The real host region follows the same rules as the fake ones above.
        assert_eq!(apu_create_heap(4096, 65536), APU_E_HEAP_ALREADY_ALLOCATED);
        assert_eq!(unsafe { apu_alloc(&mut ptr1, &mut addr1, 32768, 16, APU_ALLOC_NONCACHED) }, S_OK);
        assert_eq!(apu_free(ptr1), S_OK);
    }
    *APU_HEAPS.lock().unwrap() = None;
}

/// ApuHeapGetState never reports a zeroed heap as a success.
#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn apu_heap_get_state_without_a_heap() {
    let _guard = lock_heaps();
    *APU_HEAPS.lock().unwrap() = None;
    let mut state = ApuHeapState {
        bytes_free: u32::MAX,
        bytes_allocated: u32::MAX,
        bytes_lost: u32::MAX,
        maximum_block_size_available: u32::MAX,
        allocation_count: u32::MAX,
    };

    #[cfg(windows)]
    {
        // The defaults are 64MB cached and ~1MB non-cached, so a later ApuCreateHeap is rejected.
        assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_CACHED) }, S_OK);
        assert_eq!(
            state,
            ApuHeapState {
                bytes_free: DEFAULT_CACHED_SIZE,
                bytes_allocated: 0,
                bytes_lost: 0,
                maximum_block_size_available: DEFAULT_CACHED_SIZE,
                allocation_count: 0,
            }
        );
        assert_eq!(apu_create_heap(4096, 65536), APU_E_HEAP_ALREADY_ALLOCATED);
    }
    #[cfg(not(windows))]
    {
        // The Linux test build has no Win32 allocator, so the default heaps cannot be created
        // and the query reports its not-allocated error instead of a zeroed state.
        assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_CACHED) }, APU_E_HEAP_NOT_ALLOCATED);
        assert!(APU_HEAPS.lock().unwrap().is_none());
        assert_eq!(state.bytes_free, u32::MAX);
    }
    *APU_HEAPS.lock().unwrap() = None;
}

/// ProjectScarlett's start-up (#554): 350 XMA contexts, then one large block, from a heap it
/// sizes for its blocks alone. A size that is already a multiple of 64 KiB works the same way.
#[test]
fn a_title_s_non_cached_size_is_for_its_own_blocks() {
    for (size, block) in [(0x22_6e00, 0x22_2e00), (0x23_0000, 0x23_0000)] {
        let mut heaps = None;
        assert_eq!(create_apu_heaps(&mut heaps, 0x1c70_0000, size, |_| Some(0x4000_0000)), S_OK);
        let heap = &mut heaps.as_mut().unwrap().non_cached;
        // 350 XMA contexts, each `SHAPE_CONTEXT_SIZES[4]` (64) bytes.
        assert!(heap.alloc(350 * SHAPE_CONTEXT_SIZES[4], DEFAULT_ALIGNMENT).is_some());
        assert!(heap.alloc(block, 0x800).is_some());
    }
}

#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
#[test]
fn shape_contexts_allocate_all_six_arrays_and_report_failures() {
    let _guard = lock_heaps();
    let backing = install_heap(65536);
    let base = backing.0.as_ptr() as usize;

    // An XMA-only request still passes, and its array is zeroed.
    let mut xma_only = shape_record([0, 0, 0, 0, 2, 0]);
    assert_eq!(allocate_shape(&mut xma_only), S_OK);
    let pointer = shape_pointer(&xma_only, 4);
    assert_eq!(pointer - base, shape_apu_address(&xma_only, 4) as usize);
    assert_zeroed(pointer, 2 * SHAPE_CONTEXT_SIZES[4]);
    assert_eq!(acp_hal_release_shape_contexts(), S_OK);

    // A zero-count record allocates nothing and clears every output field.
    let mut empty = [0xAA; 0x60];
    {
        for offset in SHAPE_COUNT_OFFSETS {
            empty[offset..offset + 4].fill(0);
        }
    }
    assert_eq!(allocate_shape(&mut empty), S_OK);
    for index in 0..SHAPE_CONTEXT_COUNT {
        assert_eq!(shape_pointer(&empty, index), 0);
        assert_eq!(shape_apu_address(&empty, index), 0);
    }
    assert_eq!(acp_hal_release_shape_contexts(), S_OK);

    // Counts beyond the declared maxima, and an inconsistent SRC total, are invalid.
    assert_eq!(allocate_shape(&mut shape_record([0, 0, 0, 0, 513, 0])), E_INVALIDARG);
    assert_eq!(allocate_shape(&mut shape_record([0, 0, 0, 0, 0, 3585])), E_INVALIDARG);
    assert_eq!(allocate_shape(&mut shape_record([2, 0, 0, 0, 0, 1])), E_INVALIDARG);

    // Every requested kind gets its own zeroed array and matching APU address.
    let mut full = shape_record([3, 2, 2, 2, 1, 2]);
    assert_eq!(allocate_shape(&mut full), S_OK);
    for index in 0..SHAPE_CONTEXT_COUNT {
        let pointer = shape_pointer(&full, index);
        assert_ne!(pointer, 0);
        assert_eq!(pointer - base, shape_apu_address(&full, index) as usize);
        let count = [3, 2, 2, 2, 1, 2][index];
        assert_zeroed(pointer, count * SHAPE_CONTEXT_SIZES[index]);
    }
    assert_eq!(acp_hal_release_shape_contexts(), S_OK);

    // The largest supported XMA request still passes.
    let mut largest_xma = shape_record([0, 0, 0, 0, 512, 0]);
    assert_eq!(allocate_shape(&mut largest_xma), S_OK);
    assert_eq!(shape_pointer(&largest_xma, 4) - base, shape_apu_address(&largest_xma, 4) as usize);
    assert_zeroed(shape_pointer(&largest_xma, 4), 512 * SHAPE_CONTEXT_SIZES[4]);
    assert_eq!(acp_hal_release_shape_contexts(), S_OK);
    assert_eq!(acp_hal_release_shape_contexts(), ACP_NOT_ALLOCATED);

    *APU_HEAPS.lock().unwrap() = None;
}

#[test]
fn shape_contexts_roll_back_a_partial_allocation() {
    let _guard = lock_heaps();
    let mut backing = install_heap(400);
    // The allocator hands back integer guest addresses; expose the backing so the
    // writes through them are allowed. This must happen after install_heap moves
    // the Box, because the move retags it.
    let _ = backing.0.as_mut_ptr().expose_provenance();

    // The SRC array fits; the EQ/Comp array after it does not.
    assert_eq!(allocate_shape(&mut shape_record([3, 2, 2, 2, 1, 2])), E_OUTOFMEMORY);
    let mut state = ApuHeapState::default();
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!(state.bytes_allocated, 0);
    assert_eq!(state.allocation_count, 0);
    assert_eq!(state.bytes_free, 400);

    // The heap is intact, so a smaller request still succeeds.
    let mut smaller = shape_record([1, 0, 0, 0, 1, 0]);
    assert_eq!(allocate_shape(&mut smaller), S_OK);
    assert_eq!(acp_hal_release_shape_contexts(), S_OK);
    assert_eq!(unsafe { apu_heap_get_state(&mut state, APU_ALLOC_NONCACHED) }, S_OK);
    assert_eq!(state.bytes_allocated, 0);

    *APU_HEAPS.lock().unwrap() = None;
}

type ConnectFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;
type DisconnectFn = unsafe extern "system" fn(*mut c_void) -> i32;
type SubmitCommandFn = unsafe extern "system" fn(*mut c_void, u32, u64, u32, *const c_void, u32) -> i32;
type PopMessageFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> bool;
type GetNumMessagesFn = unsafe extern "system" fn(*mut c_void) -> u32;
type ReleaseFn = unsafe extern "system" fn(*mut c_void);

#[repr(C)]
struct TestVtable {
    connect: ConnectFn,
    disconnect: DisconnectFn,
    submit_command: SubmitCommandFn,
    pop_message: PopMessageFn,
    get_num_messages: GetNumMessagesFn,
    release: ReleaseFn,
}

#[test]
fn acp_hal_vtable_keeps_the_previous_channel_results_and_reports_the_missing_queue() {
    let mut object = ptr::null_mut();
    assert_eq!(unsafe { acp_hal_create(&mut object) }, S_OK);
    assert!(!object.is_null());
    // SAFETY: `object` is a live `HalObject` whose first field is the vtable pointer.
    let vtable = unsafe { *(object as *const *const TestVtable) };

    // Earlier builds answered S_OK to Connect, SubmitCommand and Disconnect, and the
    // title's audio path needs those results; the missing queue is logged instead.
    assert_eq!(unsafe { ((*vtable).connect)(object, 0, 0) }, S_OK);
    assert_eq!(unsafe { ((*vtable).connect)(object, 4, 4) }, S_OK);
    assert_eq!(unsafe { ((*vtable).submit_command)(object, 2, 0, 0, ptr::null(), 0) }, S_OK);
    assert!(!unsafe { ((*vtable).pop_message)(object, ptr::null_mut()) });
    assert_eq!(unsafe { ((*vtable).get_num_messages)(object) }, 0);
    assert_eq!(unsafe { ((*vtable).disconnect)(object) }, S_OK);
    unsafe { ((*vtable).release)(object) };
}
