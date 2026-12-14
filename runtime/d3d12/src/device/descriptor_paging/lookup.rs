//! Finding or materialising the shader-visible copy of a guest table.
use super::*;

#[cfg(test)]
thread_local! {
    /// Called as a table copies each record, to see which locks it holds.
    pub(super) static ON_COPY: std::cell::Cell<Option<fn(&Arc<Arena>)>> = const { std::cell::Cell::new(None) };
}

impl Arena {
    pub(crate) fn gpu(
        self: &Arc<Self>,
        address: u64,
        length: u32,
        leases: &mut DescriptorLeases,
    ) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE> {
        self.gpu_table(address, length, &[0..length], leases)
    }

    pub(crate) fn resident_gpu(&self, address: u64, length: u32) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let offset = usize::try_from(address).expect("64-bit usize").checked_sub(self.base())?;
        let first = u32::try_from(offset / self.guest_stride()).ok()?;
        let tables = self.tables();
        let slot = tables
            .ranges
            .get(&(first, length))
            .map(|entry| entry.slot)
            .or_else(|| (!self.inline).then(|| tables.direct.contiguous(first, length)).flatten())?;
        Some(self.gpu_handle(slot))
    }

    pub(super) fn gpu_handle(&self, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let base = self.native.as_ref().map_or(0x2000_0000, |n| n.visible_gpu_start);
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base + u64::from(slot) * self.stride as u64 }
    }

    /// A table that is already resident, found under the read lock so that
    /// threads recording draws at once do not wait for each other: its use
    /// time is taken atomically, and an inline table qualifies only while
    /// every record it reads is the one its slots already hold. `None` sends
    /// the caller to `gpu_table`'s path under the write lock.
    fn resident_table(
        self: &Arc<Self>,
        address: u64,
        first: u32,
        length: u32,
        active: &[std::ops::Range<u32>],
        leases: &mut DescriptorLeases,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let tables = self.tables();
        let key = (first, length);
        let (entry, resident) = if let Some(entry) = tables.ranges.get(&key) {
            (Some(entry), entry.slot)
        } else if !self.inline
            && let Some(index) = tables.direct.contiguous(first, length)
        {
            (None, index)
        } else {
            return None;
        };
        if self.inline && self.native.is_some() {
            for index in active.iter().flat_map(|range| range.clone().take_while(|&i| i < length)) {
                let cell = usize::try_from(address).expect("64-bit usize") + index as usize * INLINE_BYTES;
                let slot = resident as usize + index as usize;
                if tables.resident_records.get(&slot) != Some(&self.inline_record(cell)) {
                    return None;
                }
            }
        }
        if let Some(entry) = entry {
            entry.used.store(tables.next_tick(), Ordering::Relaxed);
            if !leases.contains(self, entry.id) {
                entry.pins.fetch_add(1, Ordering::AcqRel);
                leases.insert_reserved(self, entry.id);
            }
        }
        Some(self.gpu_handle(resident))
    }

    pub(crate) fn gpu_table(
        self: &Arc<Self>,
        address: u64,
        length: u32,
        active: &[std::ops::Range<u32>],
        leases: &mut DescriptorLeases,
    ) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let offset = usize::try_from(address).expect("64-bit usize").checked_sub(self.base()).ok_or(E_INVALIDARG)?;
        if length == 0 || !offset.is_multiple_of(self.guest_stride()) {
            return Err(E_INVALIDARG.into());
        }
        let first = u32::try_from(offset / self.guest_stride()).map_err(|_| E_INVALIDARG)?;
        if first.checked_add(length).is_none_or(|end| end > self.count) {
            return Err(E_INVALIDARG.into());
        }
        leases.reserve_slot(self)?;
        if let Some(handle) = self.resident_table(address, first, length, active, leases) {
            return Ok(handle);
        }
        if self.inline
            && self.native.is_some()
            && let Some(result) = self.fresh_inline_table(address, first, length, active, leases)
        {
            return result;
        }
        let mut retired = RetiredViews::default();
        let result = (|| -> Result<D3D12_GPU_DESCRIPTOR_HANDLE> {
            let mut tables_guard = self.tables_mut();
            let tables = &mut *tables_guard;
            let key = (first, length);
            let tick = tables.next_tick();
            let (entry_id, resident, fresh) = if let Some(entry) = tables.ranges.get(&key) {
                let found = (Some(entry.id), entry.slot, false);
                super::lock_stats::SLOW_FOUND.fetch_add(1, Ordering::Relaxed);
                tables.touch(key, tick);
                found
            } else if !self.inline
                && let Some(index) = tables.direct.contiguous(first, length)
            {
                super::lock_stats::SLOW_DIRECT.fetch_add(1, Ordering::Relaxed);
                (None, index, false)
            } else {
                super::lock_stats::SLOW_FRESH.fetch_add(1, Ordering::Relaxed);
                super::lock_stats::LENGTH.fetch_add(u64::from(length), Ordering::Relaxed);
                let alloc_started = Instant::now();
                let slot = tables.allocate_contiguous(self, length, &mut retired)?;
                super::lock_stats::ALLOC_NS
                    .fetch_add(super::lock_stats::nanos(alloc_started.elapsed()), Ordering::Relaxed);
                if !self.inline {
                    self.copy(first, slot, length, &mut retired);
                }
                let id = tables.alloc_id();
                tables.insert_entry(
                    self,
                    key,
                    TableEntry {
                        id,
                        slot,
                        pins: Arc::default(),
                        direct_pinned: false,
                        last_used: tick,
                        used: AtomicU64::new(tick),
                    },
                );
                (Some(id), slot, true)
            };
            if self.inline {
                let inline_result = (|| -> Result<()> {
                    let Some(native) = &self.native else {
                        return Ok(());
                    };
                    let start = native.visible_cpu_start;
                    let inline_started = Instant::now();
                    struct Done(Instant);
                    impl Drop for Done {
                        fn drop(&mut self) {
                            super::lock_stats::INLINE_NS
                                .fetch_add(super::lock_stats::nanos(self.0.elapsed()), Ordering::Relaxed);
                        }
                    }
                    let _done = Done(inline_started);
                    let mut materialized = 0;
                    for index in active.iter().flat_map(|range| range.clone().take_while(|&i| i < length)) {
                        let index = index as usize;
                        let cell = usize::try_from(address).expect("64-bit usize") + index * INLINE_BYTES;
                        let record = self.inline_record(cell);
                        let slot = resident as usize + index;
                        if tables.resident_records.get(&slot) == Some(&record) {
                            super::lock_stats::SKIPPED.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        super::lock_stats::COPIED.fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        if let Some(hook) = ON_COPY.get() {
                            hook(self);
                        }
                        let destination = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + slot * self.stride };
                        if self.copy_record(record, |source| self.copy_native_view(destination, source, &mut retired)) {
                            materialized += usize::from(record.source != cell || INLINE_BYTES != self.stride);
                        } else if record == InlineDescriptor::default() {
                            self.null_view(destination, &mut retired);
                        } else {
                            if crate::diagnostics::display::trace_views() {
                                crate::diagnostics::log_once(&std::sync::Once::new(), || {
                                    format!(
                                        "unresolved inline descriptor at {cell:#x}, source {:#x}, version {} (table entry {index}/{length})",
                                        record.source, record.version,
                                    )
                                });
                            }
                            return Err(E_INVALIDARG.into());
                        }
                        tables.resident_records.insert(slot, record);
                    }
                    if materialized != 0 {
                        static FIRST: std::sync::Once = std::sync::Once::new();
                        crate::diagnostics::log_once(&FIRST, || {
                            format!(
                                "materialized {materialized} CPU-authored descriptor records (table length {length}, native stride {})",
                                self.stride
                            )
                        });
                    }
                    Ok(())
                })();
                if let Err(error) = inline_result {
                    if fresh && let Some(entry) = tables.remove_entry(self, key) {
                        let slot_start = entry.slot as usize;
                        let slot_end = slot_start + length as usize;
                        tables.resident_records.extract_if(slot_start..slot_end, |_, _| true).for_each(drop);
                        self.clear_host_tracking(entry.slot, length, &mut retired);
                        tables.free.free(entry.slot, length, &mut tables.used);
                    }
                    return Err(error);
                }
            }
            if let Some(id) = entry_id
                && !leases.contains(self, id)
            {
                let entry = tables.ranges.get(&key).expect("resident table entry present for pinning");
                entry.pins.fetch_add(1, Ordering::AcqRel);
                leases.insert_reserved(self, id);
            }
            Ok(self.gpu_handle(resident))
        })();
        drop(retired);
        result
    }

    /// A new inline table, with its records copied while no lock is held: the
    /// title writes thousands of new tables a frame, and copying them under
    /// the write lock held it half of all wall time (run 500). Its slots are
    /// taken under the write lock, are this thread's alone until the table is
    /// published under it again, and no eviction reaches them before that.
    /// `None` when the table is resident before or after the copy, for the
    /// caller's path under the write lock.
    fn fresh_inline_table(
        self: &Arc<Self>,
        address: u64,
        first: u32,
        length: u32,
        active: &[std::ops::Range<u32>],
        leases: &mut DescriptorLeases,
    ) -> Option<Result<D3D12_GPU_DESCRIPTOR_HANDLE>> {
        let key = (first, length);
        let mut retired = RetiredViews::default();
        // A resident table whose records changed is refreshed in place on
        // `gpu_table`'s path.
        if self.tables().ranges.contains_key(&key) {
            return None;
        }
        super::lock_stats::SLOW_FRESH.fetch_add(1, Ordering::Relaxed);
        super::lock_stats::LENGTH.fetch_add(u64::from(length), Ordering::Relaxed);
        let alloc_started = Instant::now();
        let slot = self.fresh_slots(length, &mut retired);
        super::lock_stats::ALLOC_NS.fetch_add(super::lock_stats::nanos(alloc_started.elapsed()), Ordering::Relaxed);
        let slot = match slot {
            Ok(slot) => slot,
            Err(error) => return Some(Err(error)),
        };
        let copied = self.copy_inline_records(address, slot, length, active, &mut retired);
        let mut tables = self.tables_mut();
        let result = match copied {
            Ok(_) if tables.ranges.contains_key(&key) => {
                // Another thread published the same table meanwhile.
                tables.release_slots(self, slot, length, &mut retired);
                None
            }
            Ok(records) => {
                let id = tables.alloc_id();
                let tick = tables.next_tick();
                let pins: Arc<AtomicU32> = Arc::default();
                pins.fetch_add(1, Ordering::AcqRel);
                tables.insert_entry(
                    self,
                    key,
                    TableEntry { id, slot, pins, direct_pinned: false, last_used: tick, used: AtomicU64::new(tick) },
                );
                tables.resident_records.extend(records);
                leases.insert_reserved(self, id);
                Some(Ok(self.gpu_handle(slot)))
            }
            Err(error) => {
                tables.release_slots(self, slot, length, &mut retired);
                Some(Err(error))
            }
        };
        drop(tables);
        drop(retired);
        result
    }

    /// Copy the records of the guest table at `address` that `active` names
    /// into the visible slots from `slot`, and return them by slot.
    fn copy_inline_records(
        self: &Arc<Self>,
        address: u64,
        slot: u32,
        length: u32,
        active: &[std::ops::Range<u32>],
        retired: &mut RetiredViews,
    ) -> Result<Vec<(usize, InlineDescriptor)>> {
        let Some(native) = &self.native else {
            return Ok(Vec::new());
        };
        let inline_started = Instant::now();
        let mut records = Vec::new();
        // These slots are private until fresh_inline_table publishes the table.
        // Capture the tracking data under the same version guard as the native
        // copy, then update each map once with no source or table locks held.
        let (mut imported, mut placed, mut scenes) = (Vec::new(), Vec::new(), Vec::new());
        let mut materialized = 0;
        for index in active.iter().flat_map(|range| range.clone().take_while(|&i| i < length)) {
            let index = index as usize;
            let cell = usize::try_from(address).expect("64-bit usize") + index * INLINE_BYTES;
            let record = self.inline_record(cell);
            let at = slot as usize + index;
            super::lock_stats::COPIED.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            if let Some(hook) = ON_COPY.get() {
                hook(self);
            }
            let destination = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: native.visible_cpu_start + at * self.stride };
            if self.copy_record(record, |source| {
                imported.push((destination.ptr, native.imported.capture(source.ptr)));
                placed.push((destination.ptr, native.placed.capture(source.ptr)));
                scenes.push((destination.ptr, native.scenes.capture(source.ptr)));
                self.write_view(native, destination, source);
            }) {
                materialized += usize::from(record.source != cell || INLINE_BYTES != self.stride);
            } else if record == InlineDescriptor::default() {
                imported.push((destination.ptr, None));
                placed.push((destination.ptr, None));
                scenes.push((destination.ptr, None));
                Self::write_null(native, destination);
            } else {
                if crate::diagnostics::display::trace_views() {
                    crate::diagnostics::log_once(&std::sync::Once::new(), || {
                        format!(
                            "unresolved inline descriptor at {cell:#x}, source {:#x}, version {} (table entry {index}/{length})",
                            record.source, record.version,
                        )
                    });
                }
                return Err(E_INVALIDARG.into());
            }
            records.push((at, record));
        }
        retired.imported.extend(native.imported.publish_slots(imported));
        retired.placed.extend(native.placed.publish_slots(placed));
        retired.scenes.extend(native.scenes.publish_slots(scenes));
        super::lock_stats::INLINE_NS.fetch_add(super::lock_stats::nanos(inline_started.elapsed()), Ordering::Relaxed);
        if materialized != 0 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FIRST, || {
                format!(
                    "materialized {materialized} CPU-authored descriptor records (table length {length}, native stride {})",
                    self.stride
                )
            });
        }
        Ok(records)
    }
}
