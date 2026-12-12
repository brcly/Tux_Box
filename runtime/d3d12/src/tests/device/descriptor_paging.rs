use super::*;

fn test_arena(count: u32, limit: u32) -> Arc<Arena> {
    Arc::new(Arena {
        base_address: 0x1000_0000,
        native: None,
        registry: Arc::default(),
        stride: 32,
        count,
        limit,
        inline: false,
        authored: authored::Authored::default(),
        tables: RwLock::new(Tables::default()),
        strides: Mutex::default(),
        in_flight: Mutex::default(),
        pins: Mutex::default(),
    })
}

fn slot_of(arena: &Arena, handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> u32 {
    ((handle.ptr - 0x2000_0000) / arena.stride as u64) as u32
}

fn addr_of(arena: &Arena, logical: u32) -> u64 {
    arena.base() as u64 + u64::from(logical) * arena.guest_stride() as u64
}

#[test]
fn free_spans_split_coalesce_and_shrink_used() {
    let mut free = FreeSpans::default();
    let mut used = 10;
    free.free(0, 2, &mut used);
    free.free(4, 3, &mut used);
    assert_eq!(used, 10);
    assert_eq!(free.free_slots(), 5);
    assert_eq!(free.largest_span(), 3);

    // Best-fit prefers the smaller fitting span (2) over (3).
    assert_eq!(free.alloc(2), Some(0));
    assert_eq!(free.free_slots(), 3);
    assert_eq!(free.largest_span(), 3);

    // Split remainder cleanly.
    assert_eq!(free.alloc(1), Some(4));
    assert_eq!(free.free_slots(), 2);
    assert_eq!(free.largest_span(), 2);

    // Freeing [2..4) coalesces [0..4), and freeing [7..10) merges left with [5..7)
    // to reach used=10 and shrink used down to 5!
    free.free(0, 2, &mut used);
    free.free(2, 2, &mut used);
    assert_eq!(free.free_slots(), 6);
    assert_eq!(free.largest_span(), 4);
    free.free(7, 3, &mut used);
    assert_eq!(used, 5);
    assert_eq!(free.free_slots(), 4);
    assert_eq!(free.largest_span(), 4);

    free.free(4, 1, &mut used); // merges [0..4) + [4..5) == used -> shrinks to 0!
    assert_eq!(used, 0);
    assert_eq!(free.free_slots(), 0);
    assert_eq!(free.largest_span(), 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn pin_blocks_eviction_and_out_of_order_multi_queue_fences_retire() {
    let arena = test_arena(100, 8);
    let direct_fence = Arc::new(AtomicU64::new(0));
    let compute_fence = Arc::new(AtomicU64::new(0));

    // Recording 1 on DIRECT uses slots [0..4)
    let mut l1 = DescriptorLeases::default();
    let h1 = arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut l1).unwrap();
    assert_eq!(slot_of(&arena, h1), 0);
    let mut p1 = PendingSubmissions::new();
    p1.pin_from(&l1).unwrap();
    p1.commit(RetireFence::Mock(direct_fence.clone()), 10);
    l1.clear(); // Recording reset while DIRECT GPU is still in flight!

    // Recording 2 on COMPUTE uses slots [4..8)
    let mut l2 = DescriptorLeases::default();
    let h2 = arena.gpu_table(addr_of(&arena, 10), 4, &[], &mut l2).unwrap();
    assert_eq!(slot_of(&arena, h2), 4);
    let mut p2 = PendingSubmissions::new();
    p2.pin_from(&l2).unwrap();
    p2.commit(RetireFence::Mock(compute_fence.clone()), 1);
    l2.clear();

    // Both batches are in-flight: heap full, eviction blocked by pins.
    let mut l3 = DescriptorLeases::default();
    assert_eq!(arena.gpu_table(addr_of(&arena, 20), 4, &[], &mut l3).unwrap_err().code(), E_OUTOFMEMORY);

    // COMPUTE completes BEFORE DIRECT (out of order! DIRECT is still at 0).
    compute_fence.store(1, Ordering::Release);
    let h3 = arena.gpu_table(addr_of(&arena, 20), 4, &[], &mut l3).unwrap();
    assert_eq!(slot_of(&arena, h3), 4);

    // DIRECT's slots [0..4) are still pinned, so asking for 4 more fails.
    assert_eq!(arena.gpu_table(addr_of(&arena, 30), 4, &[], &mut l3).unwrap_err().code(), E_OUTOFMEMORY);

    // Now DIRECT completes too.
    direct_fence.store(10, Ordering::Release);
    let h4 = arena.gpu_table(addr_of(&arena, 30), 4, &[], &mut l3).unwrap();
    assert_eq!(slot_of(&arena, h4), 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn device_removed_sentinel_never_retires_pins() {
    let arena = test_arena(64, 4);
    let fence = Arc::new(AtomicU64::new(0));
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut leases).unwrap();
    let mut pending = PendingSubmissions::new();
    pending.pin_from(&leases).unwrap();
    pending.commit(RetireFence::Mock(fence.clone()), 1);
    leases.clear();

    // u64::MAX indicates device removed — must NOT be treated as completed.
    fence.store(u64::MAX, Ordering::Release);
    let mut next = DescriptorLeases::default();
    assert_eq!(arena.gpu_table(addr_of(&arena, 10), 4, &[], &mut next).unwrap_err().code(), E_OUTOFMEMORY);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn execute_rollback_and_clear_state_pin_retention() {
    let arena = test_arena(64, 4);
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut leases).unwrap();

    // Simulate ExecuteCommandLists failing validation / placement::submit before commit.
    {
        let mut pending = PendingSubmissions::new();
        pending.pin_from(&leases).unwrap();
        let tables = arena.tables.read().unwrap();
        assert_eq!(tables.ranges.get(&(0, 4)).unwrap().pins.load(Ordering::Acquire), 2);
        // drop(pending) simulates Err unwind before commit!
    }
    {
        let tables = arena.tables.read().unwrap();
        assert_eq!(tables.ranges.get(&(0, 4)).unwrap().pins.load(Ordering::Acquire), 1);
    }

    // Simulate ClearState NOT clearing leases: table 0 stays pinned even after
    // bindings reset, so binding table 1 (size 4) cannot evict table 0 while list is open.
    let mut clear_state_survivor = leases;
    assert_eq!(
        arena.gpu_table(addr_of(&arena, 10), 4, &[], &mut clear_state_survivor).unwrap_err().code(),
        E_OUTOFMEMORY
    );

    // Only Reset() / Drop clears the lease so a new recording can reclaim [0..4).
    clear_state_survivor.clear();
    let mut after_reset = DescriptorLeases::default();
    let h = arena.gpu_table(addr_of(&arena, 10), 4, &[], &mut after_reset).unwrap();
    assert_eq!(slot_of(&arena, h), 0);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn direct_pinned_index_map_slots_are_never_evicted_while_unpinned_evicts() {
    let arena = test_arena(64, 8);
    let mut leases = DescriptorLeases::default();
    // Table A at [0..2) and unpinned Table B at [10..12).
    arena.gpu_table(addr_of(&arena, 0), 2, &[], &mut leases).unwrap();
    leases.clear(); // unpinned now, A has old tick, B will be newer
    arena.gpu_table(addr_of(&arena, 10), 2, &[], &mut leases).unwrap();
    leases.clear();

    // Mark Table A as direct_pinned (simulating index_map activation adopting A)
    // and mark direct.written / resident behavior.
    {
        let mut tables = arena.tables.write().unwrap();
        tables.ranges.get_mut(&(0, 2)).unwrap().direct_pinned = true;
    }

    // Request 6 slots: must evict unpinned B [2..4) and use remaining [4..8) -> wait:
    // used=4, limit=8 -> 4 free tail slots; evicting B frees [2..4), shrinking used? No, [0..2) is direct_pinned,
    // freeing [2..4) shrinks used from 4 -> 2, so bump used 2..8 gives 6 contiguous slots!
    let h = arena.gpu_table(addr_of(&arena, 20), 6, &[], &mut leases).unwrap();
    assert_eq!(slot_of(&arena, h), 2);
    {
        let tables = arena.tables.read().unwrap();
        assert!(tables.ranges.contains_key(&(0, 2)));
        assert!(!tables.ranges.contains_key(&(10, 2)));
    }

    // Asking for 1 more slot must NOT evict direct_pinned Table A (even though A.pins == 0).
    assert_eq!(arena.gpu_table(addr_of(&arena, 30), 1, &[], &mut leases).unwrap_err().code(), E_OUTOFMEMORY);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn sustained_turnover_exceeding_limit_and_pinned_oom() {
    let arena = test_arena(20_000, 64);
    let fence = Arc::new(AtomicU64::new(0));
    let mut prev_fence = 0u64;
    // Double-buffered batches churning 16 slots per submission across 1,000 submissions = 16,000 slots >> limit=64!
    for step in 1..=1_000u64 {
        let mut leases = DescriptorLeases::default();
        let base = ((step as u32 - 1) * 16) % 19_000;
        arena.gpu_table(addr_of(&arena, base), 16, &[], &mut leases).unwrap();
        let mut pending = PendingSubmissions::new();
        pending.pin_from(&leases).unwrap();
        pending.commit(RetireFence::Mock(fence.clone()), step);
        leases.clear();
        if step >= 2 {
            prev_fence += 1;
            fence.store(prev_fence, Ordering::Release);
        }
    }
    fence.store(1_000, Ordering::Release);

    // Genuine pinned > limit returns E_OUTOFMEMORY cleanly.
    let mut open = DescriptorLeases::default();
    for i in 0..4 {
        arena.gpu_table(addr_of(&arena, i * 16), 16, &[], &mut open).unwrap();
    }
    assert_eq!(arena.gpu_table(addr_of(&arena, 64), 1, &[], &mut open).unwrap_err().code(), E_OUTOFMEMORY);
    // in_flight should never leak across steady-state turnover.
    assert!(arena.in_flight.lock().unwrap().is_empty());
}

#[test]
fn leases_deduplicate_within_list_and_across_bundle_adoption() {
    let arena = test_arena(64, 8);
    let mut list_leases = DescriptorLeases::default();
    let h1 = arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut list_leases).unwrap();
    let h2 = arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut list_leases).unwrap();
    assert_eq!(h1.ptr, h2.ptr);
    assert_eq!(arena.tables.write().unwrap().ranges.get(&(0, 4)).unwrap().pins.load(Ordering::Acquire), 1);

    let mut bundle_leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut bundle_leases).unwrap();
    arena.gpu_table(addr_of(&arena, 8), 4, &[], &mut bundle_leases).unwrap();
    assert_eq!(arena.tables.write().unwrap().ranges.get(&(0, 4)).unwrap().pins.load(Ordering::Acquire), 2);

    list_leases.extend_from(&bundle_leases).unwrap();
    // (0, 4) already leased by list_leases -> still 2; (8, 4) newly adopted -> 2.
    assert_eq!(arena.tables.write().unwrap().ranges.get(&(0, 4)).unwrap().pins.load(Ordering::Acquire), 2);
    assert_eq!(arena.tables.write().unwrap().ranges.get(&(8, 4)).unwrap().pins.load(Ordering::Acquire), 2);

    bundle_leases.clear();
    assert_eq!(arena.tables.write().unwrap().ranges.get(&(0, 4)).unwrap().pins.load(Ordering::Acquire), 1);
    assert_eq!(arena.tables.write().unwrap().ranges.get(&(8, 4)).unwrap().pins.load(Ordering::Acquire), 1);
}

#[test]
fn inline_stride_mismatch_eviction_cleans_only_evicted_resident_records() {
    let arena = Arc::new(Arena {
        base_address: 0x1000_0000,
        native: None,
        registry: Arc::default(),
        stride: 64,
        count: 64,
        limit: 6,
        inline: true,
        authored: authored::Authored::default(),
        tables: RwLock::new(Tables::default()),
        strides: Mutex::default(),
        in_flight: Mutex::default(),
        pins: Mutex::default(),
    });
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 0), 3, &[], &mut leases).unwrap();
    leases.clear(); // slot 0..3, unpinned
    arena.gpu_table(addr_of(&arena, 10), 3, &[], &mut leases).unwrap();
    // Keep second table (slot 3..6) pinned, and populate synthetic resident_records.
    {
        let mut tables = arena.tables.write().unwrap();
        let rec = InlineDescriptor { source: 1, version: 1, reserved: [0; 2] };
        for slot in 0..6 {
            tables.resident_records.insert(slot, rec);
        }
    }
    // Allocate third table of size 3: evicts first table (slot 0..3), cleans 0..3 only!
    arena.gpu_table(addr_of(&arena, 20), 3, &[], &mut leases).unwrap();
    let tables = arena.tables.read().unwrap();
    for slot in 0..3 {
        assert!(!tables.resident_records.contains_key(&slot));
    }
    for slot in 3..6 {
        assert!(tables.resident_records.contains_key(&slot));
    }
}

#[test]
fn index_map_activation_and_publish_reclaim_unpinned_and_protect_direct_pinned() {
    let arena = test_arena(32, 4);
    let mut leases = DescriptorLeases::default();
    // Table A (0..2) -> slot 0..2, unpinned
    arena.gpu_table(addr_of(&arena, 0), 2, &[], &mut leases).unwrap();
    leases.clear();
    // Redundant alias (0..1) -> slot 2..3, unpinned (contributes 0 slots when 0..2 adopts first!)
    arena.gpu_table(addr_of(&arena, 0), 1, &[], &mut leases).unwrap();
    leases.clear();

    // Pre-activation direct writes on logical indices 4..6 (2 missing slots; used=3, limit=4 -> needs eviction of redundant alias!).
    arena.publish(addr_of(&arena, 4) as usize, 2);
    {
        let mut tables = arena.tables.write().unwrap();
        let mut retired = RetiredViews::default();
        index_map::activate_for_test(&arena, &mut tables, &mut retired).unwrap();
        assert!(tables.ranges.get(&(0, 2)).unwrap().direct_pinned);
        assert!(!tables.ranges.contains_key(&(0, 1)));
        // Table A (slot 0..2) stays untouched; direct indices 4..6 took slots 2 and 3.
        assert_eq!(tables.direct.contiguous(0, 2), Some(0));
        assert!(tables.direct.contiguous(4, 1).is_some());
        assert!(tables.direct.contiguous(5, 1).is_some());
    }

    // Now free one direct-compatible alias after activation (e.g. a limit=6 arena) to test post-activation publish eviction.
    let arena2 = test_arena(32, 6);
    let mut leases2 = DescriptorLeases::default();
    arena2.gpu_table(addr_of(&arena2, 0), 2, &[], &mut leases2).unwrap();
    leases2.clear();
    arena2.publish(addr_of(&arena2, 4) as usize, 2);
    {
        let mut tables = arena2.tables.write().unwrap();
        let mut retired = RetiredViews::default();
        index_map::activate_for_test(&arena2, &mut tables, &mut retired).unwrap();
    }
    // Allocate an unpinned non-contiguous root table (0..3? no, 10..12) after activation using the remaining 2 slots [4..6).
    arena2.gpu_table(addr_of(&arena2, 10), 2, &[], &mut leases2).unwrap();
    leases2.clear();

    // Publish a new direct descriptor (logical 6..7) when heap is full (used=6/6):
    // must evict unpinned (10, 2) and reuse its slot while leaving direct_pinned (0, 2) intact!
    arena2.publish(addr_of(&arena2, 6) as usize, 1);
    let tables = arena2.tables.read().unwrap();
    assert!(!tables.ranges.contains_key(&(10, 2)));
    assert!(tables.direct.contiguous(6, 1).is_some());
    assert!(tables.ranges.get(&(0, 2)).unwrap().direct_pinned);
}

#[test]
fn inline_arena_uses_32_byte_guest_stride_on_64_byte_native_heap() {
    let mut backing = vec![0u8; 64 * INLINE_BYTES];
    let base = backing.as_mut_ptr() as usize;
    let registry = Arc::new(Registry::default());
    {
        let arena = Arc::new(Arena {
            base_address: base,
            native: None,
            registry: registry.clone(),
            stride: 64,
            count: 64,
            limit: 16,
            inline: true,
            authored: authored::Authored::default(),
            tables: RwLock::new(Tables::default()),
            strides: Mutex::default(),
            in_flight: Mutex::default(),
            pins: Mutex::default(),
        });
        {
            let mut entries = registry.arenas.write().unwrap();
            entries.insert(base, Arc::downgrade(&arena));
            registry.count.store(entries.len(), Ordering::Release);
        }
        assert_eq!(arena.guest_stride(), INLINE_BYTES);
        assert!(arena.contains((base + 63 * INLINE_BYTES) as u64));
        assert!(!arena.contains((base + 64 * INLINE_BYTES) as u64));
        assert_eq!(arena.cpu(base + INLINE_BYTES).ptr - arena.cpu(base).ptr, 64);

        arena.author(base + INLINE_BYTES, 2);
        let first = arena.resolve_inline(arena.inline_record(base + INLINE_BYTES)).unwrap();
        let second = arena.resolve_inline(arena.inline_record(base + 2 * INLINE_BYTES)).unwrap();
        assert_eq!(first.ptr, 0x3000_0000 + 64);
        assert_eq!(second.ptr, 0x3000_0000 + 128);

        let mut leases = DescriptorLeases::default();
        let gpu = arena.gpu_table((base + INLINE_BYTES) as u64, 3, &[], &mut leases).unwrap();
        assert_eq!((gpu.ptr - 0x2000_0000) % 64, 0);
        {
            let mut tables = arena.tables.write().unwrap();
            let rec = InlineDescriptor { source: 1, version: 1, reserved: [0; 2] };
            for slot in 0..3 {
                tables.resident_records.insert(slot, rec);
            }
        }
        arena.publish(base + 2 * INLINE_BYTES, 1);
        let tables = arena.tables.read().unwrap();
        assert!(tables.resident_records.contains_key(&0));
        assert!(!tables.resident_records.contains_key(&1));
        assert!(tables.resident_records.contains_key(&2));
    }
    drop(backing);
}

#[test]
#[cfg_attr(miri, ignore = "takes too long under Miri")]
fn a_large_table_evicts_in_one_pass_over_the_use_order() {
    // Fill the visible heap with single-slot tables, oldest first, then ask
    // for a table half its size. Choosing each victim by scanning every
    // resident table would cost about n * n / 2 visits; one pass visits each
    // evicted table once.
    const N: u32 = 20_000;
    let arena = test_arena(2 * N, N);
    for logical in 0..N {
        let mut leases = DescriptorLeases::default();
        arena.gpu_table(addr_of(&arena, logical), 1, &[], &mut leases).unwrap();
    }
    let started = Instant::now();
    let mut leases = DescriptorLeases::default();
    let handle = arena.gpu_table(addr_of(&arena, N), N / 2, &[], &mut leases).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(slot_of(&arena, handle), 0);
    let tables = arena.tables.read().unwrap();
    assert_eq!(tables.ranges.len(), (N / 2 + 1) as usize);
    assert_eq!(tables.lru.len(), tables.ranges.len());
    assert!(elapsed < Duration::from_secs(1), "eviction of {} tables took {elapsed:?}", N / 2);
}

#[test]
#[cfg_attr(miri, ignore = "takes too long under Miri")]
fn allocations_behind_pinned_tables_do_not_each_walk_past_them() {
    // The oldest tables stay pinned while the GPU is behind, so every
    // eviction meets them first. A full heap that evicts just enough for each
    // new table walks past all of them again on every allocation: a title that
    // makes a thousand new tables a frame then spends its frame in here.
    const PINNED: u32 = 10_000;
    const LIMIT: u32 = 2 * PINNED;
    let arena = test_arena(8 * LIMIT, LIMIT);
    let mut held = DescriptorLeases::default();
    for logical in 0..PINNED {
        arena.gpu_table(addr_of(&arena, logical), 1, &[], &mut held).unwrap();
    }
    for logical in PINNED..LIMIT {
        arena.gpu_table(addr_of(&arena, logical), 1, &[], &mut DescriptorLeases::default()).unwrap();
    }
    let started = Instant::now();
    for logical in LIMIT..LIMIT + PINNED {
        arena.gpu_table(addr_of(&arena, logical), 1, &[], &mut DescriptorLeases::default()).unwrap();
    }
    let elapsed = started.elapsed();
    let tables = arena.tables.read().unwrap();
    assert!((0..PINNED).all(|logical| tables.ranges.contains_key(&(logical, 1))), "a pinned table was evicted");
    assert!(elapsed < Duration::from_secs(1), "{PINNED} allocations behind {PINNED} pinned tables took {elapsed:?}");
}

#[test]
fn eviction_skips_pinned_tables_and_keeps_the_use_order_in_step() {
    let arena = test_arena(64, 8);
    let mut held = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 0), 2, &[], &mut held).unwrap();
    for logical in [10, 20, 30] {
        let mut leases = DescriptorLeases::default();
        arena.gpu_table(addr_of(&arena, logical), 2, &[], &mut leases).unwrap();
    }
    // Reuse (20, 2) so (10, 2) becomes the oldest unpinned table.
    arena.gpu_table(addr_of(&arena, 20), 2, &[], &mut DescriptorLeases::default()).unwrap();
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 40), 2, &[], &mut leases).unwrap();
    let tables = arena.tables.read().unwrap();
    assert!(tables.ranges.contains_key(&(0, 2)), "a pinned table was evicted");
    assert!(!tables.ranges.contains_key(&(10, 2)), "the oldest unpinned table stayed");
    assert!(tables.ranges.contains_key(&(20, 2)));
    // The use order eviction follows: the set's order, with a table used since
    // it was queued taking its latest use (see `evict_until`).
    let mut order: Vec<_> =
        tables.ranges.iter().map(|(&key, entry)| (entry.used.load(Ordering::Relaxed), key)).collect();
    order.sort_unstable();
    let order: Vec<_> = order.into_iter().map(|(_, key)| key).collect();
    assert_eq!(order, [(0, 2), (30, 2), (20, 2), (40, 2)]);
}

#[test]
fn a_resident_table_is_found_while_another_thread_reads_the_tables() {
    let arena = test_arena(64, 32);
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut DescriptorLeases::default()).unwrap();
    // Another recording thread is looking up its own table.
    let reading = arena.tables.read().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let other = Arc::clone(&arena);
    let lookup = std::thread::spawn(move || {
        let mut leases = DescriptorLeases::default();
        let handle = other.gpu_table(addr_of(&other, 0), 4, &[], &mut leases).map(|h| h.ptr);
        sender.send(handle).unwrap();
        leases
    });
    let found = receiver.recv_timeout(Duration::from_secs(5));
    drop(reading);
    let leases = lookup.join().unwrap();
    assert!(found.is_ok_and(|handle| handle.is_ok()), "the lookup waited for another reader");
    // It pinned the table it found for as long as its leases last, as the locked path does.
    assert_eq!(arena.tables.write().unwrap().ranges[&(0, 4)].pins.load(Ordering::Acquire), 1);
    drop(leases);
    assert_eq!(arena.tables.write().unwrap().ranges[&(0, 4)].pins.load(Ordering::Acquire), 0);
}

#[test]
fn a_table_reused_without_the_write_lock_is_not_evicted_before_older_ones() {
    // Room for exactly two tables of four.
    let arena = test_arena(64, 8);
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut DescriptorLeases::default()).unwrap();
    arena.gpu_table(addr_of(&arena, 8), 4, &[], &mut DescriptorLeases::default()).unwrap();
    // (0, 4) is used again by a lookup that leaves the queued use order behind.
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut DescriptorLeases::default()).unwrap();
    assert_eq!(arena.tables.write().unwrap().lru.iter().next().map(|&(_, key)| key), Some((0, 4)));
    // A third table needs one evicted: the one used least recently, (8, 4).
    arena.gpu_table(addr_of(&arena, 16), 4, &[], &mut DescriptorLeases::default()).unwrap();
    let tables = arena.tables.read().unwrap();
    assert!(tables.ranges.contains_key(&(0, 4)), "the table used last was evicted");
    assert!(!tables.ranges.contains_key(&(8, 4)));
    assert_eq!(tables.lru.len(), tables.ranges.len());
}

#[test]
fn submission_does_not_wait_for_the_table_lock() {
    // An allocation that evicts holds `tables`. Committing a batch, and
    // pinning or unpinning its tables, must not wait for it.
    let arena = test_arena(64, 8);
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 0), 4, &[], &mut leases).unwrap();
    let fence = Arc::new(AtomicU64::new(0));
    let held = arena.tables.write().unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut pending = PendingSubmissions::new();
            pending.pin_from(&leases).unwrap();
            pending.commit(RetireFence::Mock(fence.clone()), 1);
            done.send(()).unwrap();
        });
        let result = finished.recv_timeout(Duration::from_secs(5));
        drop(held);
        assert!(result.is_ok(), "submission waited for the table lock");
    });
    let entry_pins = arena.tables.write().unwrap().ranges[&(0, 4)].pins.load(Ordering::Acquire);
    assert_eq!(entry_pins, 2);
    fence.store(1, Ordering::Release);
    arena.retire_completed();
    assert_eq!(arena.tables.write().unwrap().ranges[&(0, 4)].pins.load(Ordering::Acquire), 1);
}

/// Heaps from a host that refuses CPU view heaps above `most` for memory,
/// with every size it was asked for.
fn chunks_under(count: u32, split: bool, most: u32) -> (Result<(u32, Vec<u32>)>, Vec<u32>) {
    let mut asked = Vec::new();
    let made = staging::create_chunks(count, split, |size| {
        asked.push(size);
        if size > most { Err(E_OUTOFMEMORY.into()) } else { Ok(size) }
    });
    (made, asked)
}

#[test]
fn a_host_that_takes_the_whole_heap_gets_one_heap() {
    let (made, asked) = chunks_under(2_097_152, true, 4_194_304);
    assert_eq!(made.unwrap(), (2_097_152, vec![2_097_152]));
    assert_eq!(asked, [2_097_152]);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_refused_heap_is_halved_until_the_host_takes_it() {
    // An Intel UHD (8086:a78b) refuses 2,097,152 CPU view descriptors and takes 1,048,576.
    let (made, asked) = chunks_under(2_097_152, true, 1_048_576);
    assert_eq!(made.unwrap(), (1_048_576, vec![1_048_576; 2]));
    assert_eq!(asked, [2_097_152, 1_048_576, 1_048_576]);
    // A count that is not a power of two ends in a shorter chunk.
    let (made, _) = chunks_under(1_500_000, true, 400_000);
    assert_eq!(made.unwrap(), (375_000, vec![375_000; 4]));
    let (made, _) = chunks_under(1_000_001, true, 600_000);
    assert_eq!(made.unwrap(), (500_000, vec![500_000, 500_000, 1]));
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn only_a_memory_refusal_of_a_splittable_heap_is_halved() {
    let (made, asked) = chunks_under(2_097_152, false, 1_048_576);
    assert_eq!(made.unwrap_err().code(), E_OUTOFMEMORY);
    assert_eq!(asked, [2_097_152]);
    let mut asked = 0;
    let made: Result<(u32, Vec<()>)> = staging::create_chunks(2_097_152, true, |_| {
        asked += 1;
        Err(E_INVALIDARG.into())
    });
    assert_eq!((made.unwrap_err().code(), asked), (E_INVALIDARG, 1));
    // A host out of memory is not asked forever.
    let (made, asked) = chunks_under(2_097_152, true, staging::MIN_CHUNK - 1);
    assert_eq!(made.unwrap_err().code(), E_OUTOFMEMORY);
    assert_eq!(asked.last(), Some(&staging::MIN_CHUNK));
    assert_eq!(asked.len(), 6);
}

#[test]
fn slots_and_copies_stay_inside_their_chunk() {
    let chunks = staging::Chunks { starts: vec![0x10_0000, 0x90_0000, 0x40_0000], chunk: 1000 };
    assert_eq!(chunks.handle(0, 32), 0x10_0000);
    assert_eq!(chunks.handle(999, 32), 0x10_0000 + 999 * 32);
    assert_eq!(chunks.handle(1000, 32), 0x90_0000);
    assert_eq!(chunks.handle(2500, 32), 0x40_0000 + 500 * 32);
    assert_eq!(chunks.runs(10, 20).collect::<Vec<_>>(), [(10, 20)]);
    assert_eq!(chunks.runs(990, 1020).collect::<Vec<_>>(), [(990, 10), (1000, 1000), (2000, 10)]);
    assert_eq!(chunks.runs(1000, 1000).collect::<Vec<_>>(), [(1000, 1000)]);
    assert_eq!(chunks.runs(5, 0).count(), 0);
}

#[test]
fn index_map_follows_records_the_title_copies_with_ordinary_stores() {
    use index_map::Refresh;
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let base = backing.as_mut_ptr() as usize;
    let at = |index: usize| base + index * INLINE_BYTES;
    let registry = Arc::new(Registry::default());
    {
        let arena = Arc::new(Arena {
            base_address: base,
            native: None,
            registry: registry.clone(),
            stride: 32,
            count: 16,
            limit: 16,
            inline: true,
            authored: authored::Authored::default(),
            tables: RwLock::new(Tables::default()),
            strides: Mutex::default(),
            in_flight: Mutex::default(),
            pins: Mutex::default(),
        });
        {
            let mut entries = registry.arenas.write().unwrap();
            entries.insert(base, Arc::downgrade(&arena));
            registry.count.store(entries.len(), Ordering::Release);
        }
        // The API writes indices 1, 3 and 5, and the map gives each a slot.
        for index in [1, 3, 5] {
            arena.author(at(index), 1);
            arena.publish(at(index), 1);
        }
        {
            let mut tables = arena.tables.write().unwrap();
            let mut retired = RetiredViews::default();
            index_map::activate_for_test(&arena, &mut tables, &mut retired).unwrap();
        }
        assert_eq!(arena.refresh_index_map(), Refresh::default());
        // The title copies index 5's record over index 1 with ordinary stores.
        unsafe { core::ptr::copy_nonoverlapping(at(5) as *const u8, at(1) as *mut u8, INLINE_BYTES) };
        assert_eq!(arena.refresh_index_map(), Refresh { copies: 1, ..Refresh::default() });
        // A copy is followed once, and keeps its view when the source is written again.
        assert_eq!(arena.refresh_index_map(), Refresh::default());
        // A copy whose source is written again before the map sees it names a
        // descriptor that is gone.
        unsafe { core::ptr::copy_nonoverlapping(at(5) as *const u8, at(3) as *mut u8, INLINE_BYTES) };
        arena.author(at(5), 1);
        arena.publish(at(5), 1);
        assert_eq!(arena.refresh_index_map(), Refresh { stale: 1, ..Refresh::default() });
        // An empty record gets a null view.
        unsafe { core::ptr::write_bytes(at(5) as *mut u8, 0, INLINE_BYTES) };
        assert_eq!(arena.refresh_index_map(), Refresh { cleared: 1, ..Refresh::default() });
        // Bytes that are not a record leave the slot as it was.
        unsafe { (at(1) as *mut u64).write_unaligned(0x3f80_0000_3f80_0000) };
        assert_eq!(arena.refresh_index_map(), Refresh { unresolved: 1, ..Refresh::default() });
        // The API writes index 1 again: its slot holds that view once more.
        arena.author(at(1), 1);
        arena.publish(at(1), 1);
        assert_eq!(arena.refresh_index_map(), Refresh::default());
    }
    drop(backing);
}

#[test]
fn index_map_reads_again_only_the_chunks_a_write_reached() {
    use index_map::{CHUNK_RECORDS, ChunkWatch, Refresh};
    use std::sync::atomic::AtomicBool;
    struct Fake(Arc<AtomicBool>);
    impl ChunkWatch for Fake {
        fn take(&self) -> bool {
            self.0.swap(false, Ordering::AcqRel)
        }
    }
    let count = 2 * CHUNK_RECORDS;
    let mut backing = vec![0u8; count * INLINE_BYTES];
    let base = backing.as_mut_ptr() as usize;
    let at = |index: usize| base + index * INLINE_BYTES;
    let registry = Arc::new(Registry::default());
    {
        let arena = Arc::new(Arena {
            base_address: base,
            native: None,
            registry: registry.clone(),
            stride: 32,
            count: count as u32,
            limit: count as u32,
            inline: true,
            authored: authored::Authored::default(),
            tables: RwLock::new(Tables::default()),
            strides: Mutex::default(),
            in_flight: Mutex::default(),
            pins: Mutex::default(),
        });
        {
            let mut entries = registry.arenas.write().unwrap();
            entries.insert(base, Arc::downgrade(&arena));
            registry.count.store(entries.len(), Ordering::Release);
        }
        let (first, second) = (1, CHUNK_RECORDS + 1);
        for index in [first, 3, second] {
            arena.author(at(index), 1);
            arena.publish(at(index), 1);
        }
        {
            let mut tables = arena.tables.write().unwrap();
            let mut retired = RetiredViews::default();
            index_map::activate_for_test(&arena, &mut tables, &mut retired).unwrap();
        }
        // The first chunk is watched; XMem cannot watch the second.
        let written = Arc::new(AtomicBool::new(false));
        let watch = written.clone();
        index_map::watch_chunks_for_test(&arena, move |address, _| {
            (address == base as u64).then(|| Box::new(Fake(watch.clone())) as Box<dyn ChunkWatch>)
        });
        // The first refresh after watching reads every chunk.
        assert_eq!(arena.refresh_index_map(), Refresh::default());
        // A copy the watch did not see is not read: nothing wrote the chunk.
        unsafe { core::ptr::copy_nonoverlapping(at(3) as *const u8, at(first) as *mut u8, INLINE_BYTES) };
        assert_eq!(arena.refresh_index_map(), Refresh::default());
        // Once the watch says written, the chunk is read again, once.
        written.store(true, Ordering::Release);
        assert_eq!(arena.refresh_index_map(), Refresh { copies: 1, ..Refresh::default() });
        assert_eq!(arena.refresh_index_map(), Refresh::default());
        // A chunk without a watch is read every time.
        unsafe { core::ptr::copy_nonoverlapping(at(3) as *const u8, at(second) as *mut u8, INLINE_BYTES) };
        assert_eq!(arena.refresh_index_map(), Refresh { copies: 1, ..Refresh::default() });
    }
    drop(backing);
}

#[test]
fn an_index_nobody_wrote_does_not_read_a_tables_view() {
    let arena = test_arena(32, 16);
    let mut leases = DescriptorLeases::default();
    // A root table takes slot 0, which the map then keeps for index 4.
    let table = arena.gpu_table(addr_of(&arena, 4), 1, &[], &mut leases).unwrap();
    leases.clear();
    arena.publish(addr_of(&arena, 8) as usize, 1);
    let mut tables = arena.tables_mut();
    let mut retired = RetiredViews::default();
    index_map::activate_for_test(&arena, &mut tables, &mut retired).unwrap();
    assert_eq!(slot_of(&arena, table), 0);
    assert_eq!(tables.map_word(4), 0);
    // Nothing was written at 20: on console the shader reads an empty record.
    assert_ne!(tables.map_word(20), 0, "an unwritten index reads the view of index 4");
}

#[test]
fn an_index_whose_table_was_evicted_does_not_read_the_table_that_took_its_slot() {
    let arena = test_arena(32, 4);
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 4), 4, &[], &mut leases).unwrap();
    leases.clear();
    // The table at 12 takes the slots of the one at 4.
    let table = arena.gpu_table(addr_of(&arena, 12), 4, &[], &mut leases).unwrap();
    assert_eq!(slot_of(&arena, table), 0);
    let mut tables = arena.tables_mut();
    index_map::activate_for_test(&arena, &mut tables, &mut RetiredViews::default()).unwrap();
    assert_eq!(tables.map_word(12), 0);
    for index in 4..8 {
        assert!(tables.map_word(index) >= 4, "index {index} reads slot {}", tables.map_word(index));
    }
}

#[test]
fn a_resident_slot_names_the_guest_index_that_holds_it() {
    let arena = test_arena(32, 16);
    // Without an index map a slot is its guest index.
    assert_eq!(arena.guest_slot(9), Some(9));
    let mut leases = DescriptorLeases::default();
    arena.gpu_table(addr_of(&arena, 4), 1, &[], &mut leases).unwrap();
    leases.clear();
    arena.publish(addr_of(&arena, 8) as usize, 1);
    index_map::activate_for_test(&arena, &mut arena.tables_mut(), &mut RetiredViews::default()).unwrap();
    for logical in [4, 8] {
        let slot = arena.resident_slot(logical).unwrap();
        assert_eq!(arena.guest_slot(slot), Some(logical), "slot {slot} of index {logical}");
    }
    // A slot no index holds names none.
    assert_eq!(arena.guest_slot(15), None);
}

#[test]
fn a_paged_heaps_stride_is_the_hosts_though_it_has_a_descriptor_more_than_its_range() {
    // Eight tracked slots of 32 bytes, and the null view after them.
    let arena = test_arena(32, 8);
    assert_eq!(view_stride(8 * 32, 9, Some(&arena)), 32);
    // A heap of the host's largest size: its range covers the null view too.
    assert_eq!(view_stride(8 * 32, 8, Some(&arena)), 32);
    // Without paging the range covers the heap.
    assert_eq!(view_stride(64 * 32, 64, None), 32);
}

fn inline_arena(backing: &mut [u8], registry: &Arc<Registry>) -> Arc<Arena> {
    let base = backing.as_mut_ptr() as usize;
    let count = (backing.len() / INLINE_BYTES) as u32;
    let arena = Arc::new(Arena {
        base_address: base,
        native: None,
        registry: registry.clone(),
        stride: 32,
        count,
        limit: count,
        inline: true,
        authored: authored::Authored::default(),
        tables: RwLock::new(Tables::default()),
        strides: Mutex::default(),
        in_flight: Mutex::default(),
        pins: Mutex::default(),
    });
    let mut entries = registry.arenas.write().unwrap();
    entries.insert(base, Arc::downgrade(&arena));
    registry.count.store(entries.len(), Ordering::Release);
    arena
}

const KEPT_AT: usize = 0x5000_0000;

#[test]
fn a_record_never_resolves_to_a_slot_being_written() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let _ = registry.history.set(Some(history::History::at(None, KEPT_AT, 32)));
    let arena = inline_arena(&mut backing, &registry);
    let at = arena.base();
    arena.author(at, 1);
    // The title copies the record, then starts to reuse the slot.
    let record = arena.inline_record(at);
    assert_eq!(arena.resolve_inline(record), Some(arena.cpu(at)));
    arena.preserve(at, 1);
    // The host now writes the new view into the slot's descriptor, up to
    // `author`. The record's view is the kept one before and after that.
    let kept = arena.resolve_inline(record).expect("the replaced view is kept");
    assert!(kept.ptr >= KEPT_AT && kept.ptr < KEPT_AT + (1 << 16) * 32, "resolved to {:#x}", kept.ptr);
    arena.author(at, 1);
    assert_eq!(arena.resolve_inline(record), Some(kept));
    assert_eq!(arena.resolve_inline(arena.inline_record(at)), Some(arena.cpu(at)));
}

#[test]
fn a_view_in_its_slot_is_not_replaced_during_its_copy() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let _ = registry.history.set(Some(history::History::at(None, KEPT_AT, 32)));
    let arena = inline_arena(&mut backing, &registry);
    let at = arena.base();
    arena.author(at, 1);
    let record = arena.inline_record(at);
    let mut sources = Vec::new();
    let copied = arena.copy_record(record, |from| {
        // `preserve` would wait here before another thread wrote the slot.
        assert!(arena.authored.try_slot(at).is_none(), "the slot could be reused during its copy");
        sources.push(from);
    });
    assert!(copied);
    assert_eq!(sources, [arena.cpu(at)]);
}

#[test]
fn a_copy_from_one_slot_does_not_hold_back_writes_to_the_next() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let _ = registry.history.set(Some(history::History::at(None, KEPT_AT, 32)));
    let arena = inline_arena(&mut backing, &registry);
    let at = arena.base();
    let next = at + INLINE_BYTES;
    arena.author(at, 2);
    let record = arena.inline_record(at);
    let copied = arena.copy_record(record, |_| {
        // Another thread may replace, resolve or copy the next slot meanwhile.
        assert!(arena.authored.try_slot(next).is_some(), "a copy held back every slot of its heap");
    });
    assert!(copied);
}

#[test]
fn heaps_are_found_while_another_thread_finds_one() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let arena = inline_arena(&mut backing, &registry);
    // Every descriptor copy finds its source's heap.
    let finding = registry.arenas.read().unwrap();
    assert!(registry.find(arena.base()).is_some_and(|found| Arc::ptr_eq(&found, &arena)));
    drop(finding);
}

#[test]
fn a_kept_view_is_not_replaced_during_its_copy() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let _ = registry.history.set(Some(history::History::at(None, KEPT_AT, 32)));
    let history = registry.history.get().unwrap().as_ref().unwrap();
    let arena = inline_arena(&mut backing, &registry);
    let at = arena.base();
    arena.author(at, 1);
    let record = arena.inline_record(at);
    arena.preserve(at, 1);
    arena.author(at, 1);
    let kept = arena.resolve_inline(record).expect("the replaced view is kept");
    let mut sources = Vec::new();
    let copied = arena.copy_record(record, |from| {
        // The ring wraps within a second: another write could take this entry.
        assert!(!history.replaceable(record.version), "the kept view could be replaced during its copy");
        sources.push(from);
    });
    assert!(copied);
    assert_eq!(sources, [kept]);
}

/// Every descriptor write keeps the view it replaces, and every new table
/// that names a replaced view copies it from the ring: one lock for the whole
/// ring held each while it copied (run 526). Only the entry being copied waits.
#[test]
fn a_view_is_kept_while_another_kept_view_is_copied() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let _ = registry.history.set(Some(history::History::at(None, KEPT_AT, 32)));
    let arena = inline_arena(&mut backing, &registry);
    let at = arena.base();
    let next = at + INLINE_BYTES;
    arena.author(at, 2);
    let record = arena.inline_record(at);
    arena.preserve(at, 1);
    arena.author(at, 1);
    let address = arena.base();
    let (done, finished) = std::sync::mpsc::channel();
    let mut kept = None;
    let copied = arena.copy_record(record, |_| {
        // Another thread writes the next slot meanwhile.
        let other = registry.find(address).unwrap();
        let writer = std::thread::spawn(move || {
            other.preserve(next, 1);
            done.send(()).unwrap();
        });
        kept = Some(finished.recv_timeout(Duration::from_secs(5)));
        writer.join().unwrap();
    });
    assert!(copied);
    assert!(kept.unwrap().is_ok(), "keeping one view waited for the copy of another");
}

#[test]
fn a_kept_view_the_title_copies_is_not_replaced_during_the_copy() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let _ = registry.history.set(Some(history::History::at(None, KEPT_AT, 32)));
    let history = registry.history.get().unwrap().as_ref().unwrap();
    let arena = inline_arena(&mut backing, &registry);
    let at = arena.base();
    let copy = at + 3 * INLINE_BYTES;
    arena.author(at, 1);
    // The title copies the record with a store, then reuses the slot.
    let record = arena.inline_record(at);
    // SAFETY: `copy` is a whole record inside the arena's backing.
    unsafe { (copy as *mut InlineDescriptor).write_unaligned(record) };
    arena.preserve(at, 1);
    arena.author(at, 1);
    let kept = arena.resolve_inline(record).expect("the replaced view is kept");
    // CopyDescriptors from the copied record reads the kept view.
    let from = registry.with_copy_source(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: copy }, |from| {
        assert!(!history.replaceable(record.version), "the kept view could be replaced during the title's copy");
        from
    });
    assert_eq!(from, kept);
}

#[test]
fn a_write_to_a_resident_index_is_published_while_another_thread_reads_the_tables() {
    let arena = test_arena(32, 8);
    // Index 4 gets a resident slot in the index map.
    arena.publish(addr_of(&arena, 4) as usize, 1);
    {
        let mut tables = arena.tables.write().unwrap();
        let mut retired = RetiredViews::default();
        index_map::activate_for_test(&arena, &mut tables, &mut retired).unwrap();
    }
    let slot = arena.tables.read().unwrap().direct.contiguous(4, 1);
    assert!(slot.is_some());
    // A recording thread is looking up a table while index 4 is written again.
    let reading = arena.tables.read().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let other = Arc::clone(&arena);
    let writer = std::thread::spawn(move || {
        other.publish(addr_of(&other, 4) as usize, 1);
        sender.send(()).unwrap();
    });
    let published = receiver.recv_timeout(Duration::from_secs(5));
    drop(reading);
    writer.join().unwrap();
    assert!(published.is_ok(), "the write waited for a reader");
    // Nothing about the map changed: the index keeps its slot.
    assert_eq!(arena.tables.read().unwrap().direct.contiguous(4, 1), slot);
    // An index without a slot still goes through the write lock and gets one.
    arena.publish(addr_of(&arena, 9) as usize, 1);
    assert!(arena.tables.read().unwrap().direct.contiguous(9, 1).is_some());
}

/// Slot 0 of a shader-visible heap is what a translated program reads for a
/// heap index past the index map's count. Kept, no table, index-map slot or
/// published index is given it, also once tables were evicted again.
#[test]
fn a_kept_slot_zero_is_never_given_out() {
    let plain = test_arena(32, 8);
    let mut leases = DescriptorLeases::default();
    let first = plain.gpu_table(addr_of(&plain, 0), 2, &[], &mut leases).unwrap();
    assert_eq!(slot_of(&plain, first), 0, "without the kept slot the first table takes slot 0");
    leases.clear();

    let tables = test_arena(32, 8);
    *tables.tables.write().unwrap() = Tables::starting(true);
    let mut given = Vec::new();
    // More tables than the heap holds: eviction frees their spans again.
    for round in 0..4 {
        for first in 0..6 {
            let handle = tables.gpu_table(addr_of(&tables, first + round), 2, &[], &mut leases).unwrap();
            given.push(slot_of(&tables, handle));
            leases.clear();
        }
    }

    let indices = test_arena(32, 8);
    *indices.tables.write().unwrap() = Tables::starting(true);
    indices.publish(addr_of(&indices, 20) as usize, 2);
    {
        let mut tables = indices.tables.write().unwrap();
        index_map::activate_for_test(&indices, &mut tables, &mut RetiredViews::default()).unwrap();
    }
    indices.publish(addr_of(&indices, 24) as usize, 1);
    let handle = indices.gpu_table(addr_of(&indices, 4), 2, &[], &mut leases).unwrap();
    given.push(slot_of(&indices, handle));
    let map = indices.tables.read().unwrap();
    given.extend([20, 21, 24].map(|index| map.map_word(index)));
    assert!(given.iter().all(|&slot| slot != 0), "slot 0 was given out: {given:?}");
}

/// A guest device and an inline arena of 64 views on its hardware device, or
/// `None` (and why) where the host cannot make one.
fn inline_native_arena() -> Option<(windows::core::IUnknown, Arc<Arena>)> {
    use windows::core::Interface;
    let mut raw = core::ptr::null_mut();
    // SAFETY: the profile and IID are valid and the factory initializes the output.
    let status = unsafe {
        crate::create_device(
            core::ptr::null_mut(),
            crate::PROFILE_20004_DEFAULT.as_ptr().cast(),
            &ID3D12Device11::IID,
            &mut raw,
        )
    };
    if status.is_err() {
        eprintln!("skipped: creating the hardware device failed: {status:?}");
        return None;
    }
    // SAFETY: the factory returns a guest device proxy with one owned COM reference.
    let owner = unsafe { windows::core::IUnknown::from_raw(raw) };
    // SAFETY: the factory allocated this exact device proxy and the owner keeps it live.
    let device = unsafe { &*owner.as_raw().cast::<crate::device::Device>() };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 64,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    let arena = Arena::create(device, &desc, 64).unwrap();
    if !arena.inline {
        eprintln!("skipped: the host's descriptors are too small for inline records");
        return None;
    }
    Some((owner, arena))
}

thread_local! {
    static TABLES_FREE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run 500: new tables copied their records under the tables write lock, held
/// half of all wall time, so the title's recording threads waited on each
/// other. A new inline table copies its records with the lock free.
#[cfg_attr(miri, ignore = "creates a hardware device")]
#[test]
fn gpu_a_new_inline_table_copies_its_records_without_the_tables_lock() {
    let Some((_owner, arena)) = inline_native_arena() else { return };
    lookup::ON_COPY.set(Some(|arena| TABLES_FREE.set(Some(arena.tables.try_write().is_ok()))));
    let mut leases = DescriptorLeases::default();
    let handle = arena.gpu_table(addr_of(&arena, 4), 3, &[0..3], &mut leases);
    lookup::ON_COPY.set(None);
    handle.unwrap();
    assert_eq!(TABLES_FREE.get(), Some(true), "the records were copied with the tables lock free");
    // The table is resident now: a second use finds it and copies nothing.
    TABLES_FREE.set(None);
    lookup::ON_COPY.set(Some(|_| TABLES_FREE.set(Some(false))));
    arena.gpu_table(addr_of(&arena, 4), 3, &[0..3], &mut leases).unwrap();
    lookup::ON_COPY.set(None);
    assert_eq!(TABLES_FREE.get(), None, "a resident table copies nothing");
}

/// Two threads that make the same new table at once: the one that publishes
/// second gives its slots back and uses the first one's table.
#[cfg_attr(miri, ignore = "creates a hardware device")]
#[test]
fn gpu_a_table_another_thread_published_during_the_copy_is_used_and_the_copy_freed() {
    let Some((_owner, arena)) = inline_native_arena() else { return };
    thread_local! {
        static OTHER: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }
    lookup::ON_COPY.set(Some(|arena| {
        if OTHER.get().is_some() {
            return;
        }
        let arena = arena.clone();
        // The other thread has no hook, so it publishes the table at once.
        let handle = std::thread::spawn(move || {
            let mut leases = DescriptorLeases::default();
            arena.gpu_table(addr_of(&arena, 8), 2, &[0..2], &mut leases).unwrap().ptr
        });
        OTHER.set(Some(handle.join().unwrap()));
    }));
    let room = arena.tables.read().unwrap().room(&arena);
    let mut leases = DescriptorLeases::default();
    let handle = arena.gpu_table(addr_of(&arena, 8), 2, &[0..2], &mut leases);
    lookup::ON_COPY.set(None);
    assert_eq!(Some(handle.unwrap().ptr), OTHER.get(), "both threads use one table");
    let tables = arena.tables.read().unwrap();
    assert_eq!(tables.ranges.len(), 1);
    assert_eq!(tables.room(&arena), room - 2, "the second copy's slots went back");
}

/// The title writes descriptors into heap ranges that inline tables it used
/// before still cover. A slot such a table resolved from a record keeps the
/// view that record names: the write gave the cell a new version, so the
/// table's next lookup sees the change and resolves it again. The write must
/// not wait for threads looking up tables, as it did for most descriptor
/// writes (run 523).
#[test]
fn a_write_under_a_resolved_inline_table_is_published_while_another_thread_reads_the_tables() {
    let mut backing = vec![0u8; 16 * INLINE_BYTES];
    let registry = Arc::new(Registry::default());
    let arena = inline_arena(&mut backing, &registry);
    let at = |index: usize| arena.base() + index * INLINE_BYTES;
    {
        let mut tables = arena.tables.write().unwrap();
        let mut retired = RetiredViews::default();
        index_map::activate_for_test(&arena, &mut tables, &mut retired).unwrap();
    }
    // The indices get slots of their own in the map, then a table covers them.
    arena.author(at(2), 3);
    arena.publish(at(2), 3);
    let mut leases = DescriptorLeases::default();
    let gpu = arena.gpu_table(at(2) as u64, 3, &[], &mut leases).unwrap();
    let slot = slot_of(&arena, gpu) as usize;
    {
        let mut tables = arena.tables.write().unwrap();
        for index in 0..3 {
            let record = arena.inline_record(at(2 + index));
            tables.resident_records.insert(slot + index, record);
        }
    }
    let resolved = arena.tables.read().unwrap().resident_records.clone();
    arena.author(at(3), 1);
    let reading = arena.tables.read().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let other = Arc::clone(&arena);
    let address = at(3);
    let writer = std::thread::spawn(move || {
        other.publish(address, 1);
        sender.send(()).unwrap();
    });
    let published = receiver.recv_timeout(Duration::from_secs(5));
    drop(reading);
    writer.join().unwrap();
    assert!(published.is_ok(), "the write waited for a reader");
    let tables = arena.tables.read().unwrap();
    assert!(tables.resident_records == resolved, "each resolved slot keeps its record");
    drop(tables);
    drop(backing);
}

/// Every command list that binds the heap asks for its index map, ~120k
/// times a window in run 523, each under the tables write lock though the map
/// was made long before. A made map is found under the read lock.
#[cfg_attr(miri, ignore = "creates a hardware device")]
#[test]
fn gpu_a_made_index_map_is_found_while_another_thread_reads_the_tables() {
    use windows::core::Interface;
    let Some((owner, arena)) = inline_native_arena() else { return };
    // SAFETY: `owner` is the live guest device the arena belongs to.
    let made = unsafe { index_map::index_map(&owner, Some(&arena)) }.unwrap();
    let reading = arena.tables.read().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let other = Arc::clone(&arena);
    let device = owner.as_raw() as usize;
    let finder = std::thread::spawn(move || {
        let device = device as *mut core::ffi::c_void;
        // SAFETY: `owner` keeps the device live until this thread is joined.
        let device = unsafe { windows::core::IUnknown::from_raw_borrowed(&device) }.unwrap();
        // SAFETY: `device` is the live guest device the arena belongs to.
        let found = unsafe { index_map::index_map(device, Some(&other)) }.unwrap();
        sender.send(found.as_raw() as usize).unwrap();
    });
    let found = receiver.recv_timeout(Duration::from_secs(5));
    drop(reading);
    finder.join().unwrap();
    assert_eq!(found.ok(), Some(made.as_raw() as usize), "the map was found without waiting for the reader");
}

/// An eviction pass for a new table clears the evicted slots' view tracking
/// with the tables lock free, then frees the slots: ~385 ms per 5 s under
/// the write lock in run 524, with every recording thread waiting.
#[test]
fn an_eviction_pass_clears_view_tracking_with_the_tables_lock_free() {
    let arena = test_arena(64, 16);
    for logical in 0..16 {
        let mut leases = DescriptorLeases::default();
        arena.gpu_table(addr_of(&arena, logical), 1, &[], &mut leases).unwrap();
    }
    detached::ON_CLEAR.set(Some(|arena| TABLES_FREE.set(Some(arena.tables.try_write().is_ok()))));
    let mut retired = RetiredViews::default();
    let slot = arena.fresh_slots(4, &mut retired);
    detached::ON_CLEAR.set(None);
    let slot = slot.unwrap();
    assert_eq!(TABLES_FREE.get(), Some(true), "the tracking was cleared with the tables lock free");
    let tables = arena.tables.read().unwrap();
    assert_eq!(tables.ranges.len(), 12, "the four oldest tables went");
    assert!((0..4).all(|logical| !tables.ranges.contains_key(&(logical, 1))));
    assert!(tables.ranges.values().all(|entry| entry.slot < slot || entry.slot >= slot + 4));
}
