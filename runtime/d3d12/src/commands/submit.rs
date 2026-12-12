//! Submitting command lists to a queue, and queue fences.
use super::*;

// Validate and translate the entire batch before submission. Small batches use
// stack storage and larger ones can report E_OUTOFMEMORY to the guest.
pub(super) fn translate_batch<T: Default, G, C>(
    guest: &[G],
    mut context: C,
    mut translate: impl FnMut(&G, &mut C) -> Result<T, HRESULT>,
    submit: impl FnOnce(&[T], C) -> Result<(), HRESULT>,
) -> Result<(), HRESULT> {
    let mut stack: [T; 8];
    let mut heap = Vec::new();
    let host = if guest.len() <= 8 {
        stack = std::array::from_fn(|_| T::default());
        &mut stack[..guest.len()]
    } else {
        heap.try_reserve_exact(guest.len()).map_err(|_| E_OUTOFMEMORY)?;
        heap.resize_with(guest.len(), T::default);
        heap.as_mut_slice()
    };
    for (dst, src) in host.iter_mut().zip(guest) {
        *dst = translate(src, &mut context)?;
    }
    submit(host, context)
}

/// Submit guest lists together until the next private transfer. Each private
/// copy requires its own execute scope for the raw buffer and scratch to decay.
fn interleaved<T: Copy>(
    guest: &[T],
    copies: impl Iterator<Item = (usize, T)> + Clone,
    mut run: impl FnMut(&[T], bool),
) -> windows::core::Result<()> {
    let mut start = 0;
    for (at, _) in copies.clone() {
        if at < start || at > guest.len() {
            return Err(windows::core::Error::from_hresult(E_INVALIDARG));
        }
        start = at;
    }
    start = 0;
    for (at, copy) in copies {
        if start < at {
            run(&guest[start..at], false);
        }
        run(std::slice::from_ref(&copy), true);
        start = at;
    }
    if start < guest.len() {
        run(&guest[start..], false);
    }
    Ok(())
}

#[derive(Default)]
struct ListUses {
    all: Option<placement::Phase>,
    phases: Vec<placement::Phase>,
    /// Closed prefixes paired with the index of their original guest list.
    prefixes: Vec<(usize, ID3D12CommandList)>,
    needs_single_scope: bool,
}

impl ListUses {
    fn include(&mut self, mut next: placement::Phase, keep_phase: bool) -> Result<(), HRESULT> {
        if keep_phase {
            self.phases.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
            self.phases.push(next.clone());
        }
        let Some(all) = &mut self.all else {
            self.all = Some(next);
            return Ok(());
        };
        all.reads.try_reserve(next.reads.len()).map_err(|_| E_OUTOFMEMORY)?;
        all.writes.try_reserve(next.writes.len()).map_err(|_| E_OUTOFMEMORY)?;
        all.reads.append(&mut next.reads);
        all.writes.append(&mut next.writes);
        all.heaps.append(&mut next.heaps);
        all.read_heaps.append(&mut next.read_heaps);
        all.fed_heaps.append(&mut next.fed_heaps);
        all.bitmaps.append(&mut next.bitmaps);
        all.copies.extend(next.copies);
        all.buffers.extend(&next.buffers);
        Ok(())
    }
}

/// Preserve native execution order even if validation needs no transfers.
/// Prefixes and the original tails can still run in one native execute scope.
fn expand_prefixes<T: Copy>(
    tails: &[T],
    prefixes: impl ExactSizeIterator<Item = (usize, T)>,
) -> Result<Vec<T>, HRESULT> {
    let count = tails.len().checked_add(prefixes.len()).ok_or(E_OUTOFMEMORY)?;
    u32::try_from(count).map_err(|_| E_OUTOFMEMORY)?;
    let mut expanded = Vec::new();
    expanded.try_reserve_exact(count).map_err(|_| E_OUTOFMEMORY)?;
    let mut begin = 0;
    for (at, prefix) in prefixes {
        if at < begin || at >= tails.len() {
            return Err(E_INVALIDARG);
        }
        expanded.extend_from_slice(&tails[begin..at]);
        expanded.push(prefix);
        begin = at;
    }
    expanded.extend_from_slice(&tails[begin..]);
    Ok(expanded)
}

pub(super) fn reject(queue: &Queue, error: HRESULT) {
    let _ = queue.state.placement.error.compare_exchange(S_OK.0, error.0, Ordering::AcqRel, Ordering::Acquire);
    let text = rejection_text(queue.state.kind, error);
    // SAFETY: `text` ends in a NUL (`rejection_text`) and lives through the call.
    unsafe { OutputDebugStringA(windows::core::PCSTR(text.as_ptr())) };
}

/// The report of a rejected batch, NUL-terminated. The queue keeps the error,
/// so every later batch submitted to it is dropped as well.
fn rejection_text(kind: D3D12_COMMAND_LIST_TYPE, error: HRESULT) -> String {
    let queue = match kind {
        D3D12_COMMAND_LIST_TYPE_DIRECT => "direct",
        D3D12_COMMAND_LIST_TYPE_COMPUTE => "compute",
        D3D12_COMMAND_LIST_TYPE_COPY => "copy",
        _ => "other",
    };
    format!(
        "Project TuxBox: {queue} queue rejected a guest command-list batch ({:#010x}); its later batches are dropped\n\0",
        error.0.cast_unsigned()
    )
}

/// The lists of a batch its queue does not run write no labels, so they hold
/// no queue that waits on one.
///
/// # Safety
///
/// Each entry of `guest` must be null or a live COM object, and `queue` a live guest queue (the proxy
/// contract).
unsafe fn forget_label_writes(queue: &Queue, guest: &[*mut c_void]) {
    for &item in guest {
        // SAFETY: each entry is null or a live COM object (`# Safety`), and `parent(&queue.parent)` is the
        // queue's live guest device (`commands` module docs), as `guest_list` requires.
        if let Some(list) = unsafe { guest_list(item, parent(&queue.parent)) } {
            recording(list).label_writes = None;
        }
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn execute_frame(
    queue: &Queue,
    count: u32,
    lists: *const *mut c_void,
    frame_token: u64,
    flags: u32,
) {
    // Both flags select how the console assembles its GPU packets. Bit 0
    // suppresses a hardware buffer switch and bit 1 chains indirect buffers.
    // The desktop queue owns its packet storage and takes the ordered list
    // array in one submission. The frame token labels that submission.
    // Direct and compute queues both submit this way. Each list's type is
    // checked against the queue with the rest of the batch.
    if flags & !3 != 0 {
        crate::diagnostics::recording_error(format_args!("extended command-list submission flags {flags:#x}"));
        reject(queue, E_NOTIMPL);
        if !lists.is_null() {
            // SAFETY: `lists` is non-null here and holds `count` entries, each null or a live COM object (`#
            // Safety`).
            unsafe { forget_label_writes(queue, slice::from_raw_parts(lists, count as usize)) };
        }
        return;
    }
    // SAFETY: the slot's contract (`# Safety`) is what `execute_batch` requires.
    unsafe { execute_batch(queue, count, lists, Some((frame_token, flags))) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn execute(queue: &Queue, count: u32, lists: *const *mut c_void) {
    // SAFETY: the slot's contract (`# Safety`) is what `execute_batch` requires.
    unsafe { execute_batch(queue, count, lists, None) };
}

/// # Safety
///
/// `lists` must be null or point to `count` entries, each null or a live COM object, as for
/// `ExecuteCommandLists` (the proxy contract).
pub(super) unsafe fn execute_batch(queue: &Queue, count: u32, lists: *const *mut c_void, frame: Option<(u64, u32)>) {
    let kind = queue.state.kind.0;
    let timer = crate::submit_profile::batch_start(kind, count);
    // SAFETY: forwarded from the caller (`# Safety`).
    unsafe { execute_locked(queue, count, lists, frame) };
    crate::submit_profile::batch_end(kind, timer);
}

/// # Safety
///
/// As `execute_batch`.
unsafe fn execute_locked(queue: &Queue, count: u32, lists: *const *mut c_void, frame: Option<(u64, u32)>) {
    use crate::submit_profile::{Stage, start, time};
    let kind = queue.state.kind.0;
    let mut submitted = time(kind, Stage::Lock, || queue.state.submission.lock().unwrap_or_else(|e| e.into_inner()));
    let mut previous = std::mem::replace(&mut *submitted, super::page_mapping::QueueActivity::Work);
    let dropped = queue.state.placement.error.load(Ordering::Acquire) < 0;
    if count == 0 || (dropped && lists.is_null()) {
        return;
    }
    if lists.is_null() {
        reject(queue, E_INVALIDARG);
        return;
    }
    // SAFETY: `lists` is non-null here and holds `count` entries (`# Safety`).
    let guest = unsafe { slice::from_raw_parts(lists, count as usize) };
    if dropped {
        // SAFETY: `guest` holds the title's entries, each null or a live COM object (`# Safety`).
        unsafe { forget_label_writes(queue, guest) };
        return;
    }
    // SAFETY: parent is the controlling guest device retained by this queue.
    let device = unsafe { &*parent(&queue.parent).cast::<device::Device>() };
    if let Err(error) = device.state.gpu_mappings.refresh(device) {
        reject(queue, error.code());
        // SAFETY: guest entries satisfy the slot contract and the batch did not execute.
        unsafe { forget_label_writes(queue, guest) };
        return;
    }
    // Pages the CPU touched or a host import reached leave video memory
    // before GPU work that may read them (`page_mapping::buffers::vram`).
    if let Err(error) = device.state.gpu_mappings.vram_before_batch(device) {
        reject(queue, error.code());
        // SAFETY: guest entries satisfy the slot contract and the batch did not execute.
        unsafe { forget_label_writes(queue, guest) };
        return;
    }
    // Page buffers made since this queue's last batch had their tiles bound
    // without a CPU wait. Everything this batch runs here, and every copy
    // worker that waits for this queue, comes after that.
    if let Err(error) = device::order_after_tile_binds(device, &queue.native) {
        reject(queue, error.code());
        // SAFETY: guest entries satisfy the slot contract and the batch did not execute.
        unsafe { forget_label_writes(queue, guest) };
        return;
    }
    // Mirrors exist only when a constant-buffer or address-SRV import failed.
    // The count is zero for every boot that has not hit that path.
    crate::device::snapshot_cbv_mirrors();
    if crate::device::has_shadow_imports() {
        time(kind, Stage::Shadow, crate::device::sync_shadow_imports);
    }
    let device_key = parent(&queue.parent).addr();
    // A guest Reset can replace the tail of a split recording. Hold every
    // such tail through ExecuteCommandLists just as each wait owns its prefix.
    let mut tails = Vec::new();
    let mut list_index = 0usize;
    let trace_samples = std::cell::RefCell::new(Vec::new());
    let tracks_textures = device.state.gpu_mappings.tracks_textures();
    // Arenas whose index map the batch's programs read.
    let indexed = std::cell::RefCell::new(Vec::<std::sync::Arc<device::descriptor_paging::Arena>>::new());
    // The lists in this batch that write or wait on fence labels.
    let batch = std::cell::RefCell::new(String::new());
    // Their label writes, which hold the other queues' waits on those labels
    // until this batch has run. A batch that is rejected writes none.
    let label_writes = std::cell::RefCell::new(Vec::new());
    let timing_enabled = crate::gpu_timing::enabled();
    let timestamp_frequency = if timing_enabled {
        // SAFETY: the queue is live; the call only reads its timestamp frequency.
        unsafe { queue.native.GetTimestampFrequency() }.unwrap_or(0)
    } else {
        0
    };
    let timing = std::cell::RefCell::new(Vec::<crate::gpu_timing::Batch>::new());
    let result = translate_batch(
        guest,
        (
            ListUses::default(),
            Vec::new(),
            memory_wait::Splits::new(),
            memory_wait::WrittenRanges::default(),
            device::descriptor_paging::PendingSubmissions::new(),
        ),
        |&item, (uses, scene_lists, splits, batch_writes, pending)| {
            // SAFETY: each entry is null or a live COM object (`# Safety`), and `parent(&queue.parent)` is
            // the queue's live guest device (`commands` module docs), as `guest_list` requires.
            let list = unsafe { guest_list(item, parent(&queue.parent)) }.ok_or(E_INVALIDARG)?;
            let mut state = recording(list);
            if !matches!(state.phase, ListState::Closed) || state.error.is_err() || state.list_type != queue.state.kind
            {
                return Err(E_INVALIDARG);
            }
            // A descriptor write after Close can exhaust the map's native
            // heap. Never submit an indexed access with an unpublished entry.
            for arena in &state.indexed_arenas {
                arena.check_index_capacity().map_err(|e| e.code())?;
                let mut indexed = indexed.borrow_mut();
                if !indexed.iter().any(|known| std::sync::Arc::ptr_eq(known, arena)) {
                    indexed.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
                    indexed.push(arena.clone());
                }
            }
            for descriptor in &state.scalar_descriptors {
                let owner = list.parent.as_ref().ok_or(E_INVALIDARG)?;
                // SAFETY: `owner` is the list's parent, the live guest device (`commands` module docs), as
                // `is_constant_buffer` requires.
                if !unsafe { device::is_constant_buffer(owner, descriptor.cpu) } {
                    crate::diagnostics::recording_error(format_args!(
                        "indexed shader scalar load requires a CBV at logical resource descriptor {}",
                        descriptor.index
                    ));
                    return Err(E_INVALIDARG);
                }
            }
            time(kind, Stage::Pin, || pending.pin_from(&state.descriptor_leases)).map_err(|e| e.code())?;
            memory_wait::note_list(
                ptr::from_ref(list).addr(),
                memory_wait::Fate::Submitted(queue.state.kind.0),
                &state.labels,
            );
            label_writes.borrow_mut().extend(state.label_writes.take());
            if !state.labels.is_empty() {
                use std::fmt::Write;
                let _ = write!(batch.borrow_mut(), " {:#x}", ptr::from_ref(list).addr());
            }
            let keep_phases = tracks_textures
                && (guest.len() > 1 || !state.alias_segments.is_empty() || state.phase_command.certified());
            let first = list_index.checked_add(uses.prefixes.len()).ok_or(E_OUTOFMEMORY)?;
            splits.try_reserve(state.segments.len()).map_err(|_| E_OUTOFMEMORY)?;
            for (wait, segment) in state.segments.iter().enumerate() {
                if segment.can_elide(device_key, batch_writes) {
                    memory_wait::note_elided();
                } else {
                    let prefixes = state.alias_segments.partition_point(|prefix| prefix.before_wait <= wait);
                    splits.push((first.checked_add(prefixes).ok_or(E_OUTOFMEMORY)?, segment.clone()));
                }
            }
            uses.needs_single_scope |=
                state.single_scope || !state.scene_commands.is_empty() || state.active_queries != 0;
            uses.prefixes.try_reserve(state.alias_segments.len()).map_err(|_| E_OUTOFMEMORY)?;
            for segment in &state.alias_segments {
                uses.prefixes.push((list_index, segment.native.clone()));
                uses.include(segment.uses.clone(), keep_phases)?;
            }
            uses.include(state.tail_phase(), keep_phases)?;
            batch_writes.extend_from(&state.written_ranges);
            list_index += 1;
            if !state.scene_commands.is_empty() {
                scene_lists.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
                scene_lists.push(list);
            }
            trace_samples.borrow_mut().extend(state.trace_samples.iter().cloned());
            if let Some(batch) = state.gpu_timer.as_ref().and_then(|timer| timer.batch(timestamp_frequency)) {
                let mut timing = timing.borrow_mut();
                timing.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
                timing.push(batch);
            }
            if state.native() != &list.native {
                tails.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
                tails.push(state.native().clone());
            }
            Ok(state.native().as_raw())
        },
        |tails, (mut uses, scene_lists, splits, batch_writes, mut pending)| {
            let expanded;
            let host = if uses.prefixes.is_empty() {
                tails
            } else {
                expanded = expand_prefixes(tails, uses.prefixes.iter().map(|(at, list)| (*at, list.as_raw())))?;
                &expanded
            };
            let phases = if uses.needs_single_scope || !splits.is_empty() { &[][..] } else { &uses.phases[..] };
            let all = uses.all.as_mut().ok_or(E_INVALIDARG)?;
            // The title's CPU writes before this submission, for the index maps
            // and placement's plans alike (`scan_for_submission`).
            let _scan = placement::scan_for_submission();
            // Follow records the title copied into a mapped heap since the last
            // batch, before the views its programs can read are gathered.
            for arena in indexed.borrow().iter() {
                arena.refresh_index_map();
            }
            let holds = (!splits.is_empty()).then(|| placement::held::Waits::new(splits.len().into()));
            let label_gate = holds.is_some();
            let waits = holds.clone();
            let placement = start();
            let mut tally = crate::submit_profile::Tally::new();
            // SAFETY: `parent(&queue.parent)` is the live guest device that owns the queue (`commands` module
            // docs), as `placement::submit` requires.
            let result = unsafe {
                placement::submit(
                    parent(&queue.parent),
                    &queue.native,
                    &queue.state.placement,
                    &mut all.reads,
                    &mut all.writes,
                    &all.heaps,
                    &all.read_heaps,
                    &all.fed_heaps,
                    &all.bitmaps,
                    all.copies,
                    &all.buffers,
                    phases,
                    holds,
                    || super::page_mapping::guest_gate_open(queue),
                    || previous.retired(queue),
                    &mut tally,
                    |handoffs, around| {
                        placement.stop(kind, Stage::Placement);
                        let pending_waits = memory_wait::PendingWaits::new(waits, splits.len());
                        // Placement dependencies are settled. Publish scene writes and
                        // snapshot each instance table in recorded order across lists.
                        let submission = if scene_lists.is_empty() {
                            None
                        } else {
                            let owner = queue.parent.as_ref().ok_or(E_INVALIDARG)?;
                            Some(device::blas::begin_submission(owner))
                        };
                        for list in scene_lists {
                            let state = recording(list);
                            for command in &state.scene_commands {
                                command.prepare(list)?;
                            }
                        }
                        let retire =
                            if !pending.is_empty() { Some(queue.state.retire_fence(&queue.native)?) } else { None };
                        // A texture regathered behind another queue's label
                        // wait checks these writes once the label is written,
                        // which the lists can do before this thread returns.
                        let gpu_writes = (!batch_writes.is_empty()).then(|| {
                            let recorded = batch_writes.recorded();
                            placement::gpu_writes::submitting(recorded.named, recorded.lost, recorded.unknown)
                        });
                        time(kind, Stage::Host, || {
                            if handoffs.is_empty() {
                                return memory_wait::submit(queue, host, splits, pending_waits, around);
                            }
                            if !splits.is_empty() {
                                return Err(windows::core::Error::from_hresult(E_INVALIDARG));
                            }
                            let copies = handoffs.iter().map(|handoff| (handoff.at, handoff.list.as_raw()));
                            interleaved(host, copies, |lists, handoff| {
                                memory_wait::run(
                                    queue,
                                    if handoff {
                                        "ordered texture copy"
                                    } else {
                                        crate::diagnostics::queue_time::GUEST_LISTS
                                    },
                                    lists,
                                )
                            })
                        })?;
                        let mut completed_fence: Option<(ID3D12Fence, u64)> = None;
                        if let Some(rf) = retire {
                            let val = rf.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                            let val = if val == u64::MAX { 1 } else { val };
                            if let Err(error) = device::gpu_order::queue_signal(&queue.native, &rf.fence, val) {
                                // Native work already reached the queue; retain pins rather than
                                // exposing live GPU reads to immediate reuse.
                                pending.disarm();
                                return Err(error);
                            }
                            completed_fence = Some((rf.fence.clone(), val));
                            time(kind, Stage::Commit, || {
                                pending.commit(device::descriptor_paging::RetireFence::Native(rf.fence.clone()), val)
                            });
                        }
                        let progress = queue_trace::note(
                            &queue.native,
                            queue.state.kind.0,
                            format!("batch of {count} lists, with labels:{}", batch.borrow()),
                            None,
                        );
                        let mut signal_batch_fence = || -> windows::core::Result<(ID3D12Fence, u64)> {
                            if let Some(pair) = progress.as_ref().or(completed_fence.as_ref()) {
                                return Ok(pair.clone());
                            }
                            let rf = queue.state.retire_fence(&queue.native)?;
                            let val = rf.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                            let val = if val == u64::MAX { 1 } else { val };
                            device::gpu_order::queue_signal(&queue.native, &rf.fence, val)?;
                            let pair = (rf.fence.clone(), val);
                            completed_fence = Some(pair.clone());
                            Ok(pair)
                        };
                        if let Some(gpu_writes) = gpu_writes {
                            let (fence, value) = signal_batch_fence()?;
                            gpu_writes.submitted(&fence, value);
                            memory_wait::label_writes_submitted(label_writes.take(), &queue.native, &fence, value);
                            memory_wait::record_in_flight_writes(device_key, fence, value, batch_writes);
                        }
                        if timing_enabled {
                            let batches = std::mem::take(&mut *timing.borrow_mut());
                            if batches.is_empty() {
                                crate::gpu_timing::reap();
                            } else {
                                let (fence, value) = signal_batch_fence()?;
                                crate::gpu_timing::submit(fence, value, batches);
                            }
                        }
                        if !trace_samples.borrow().is_empty() {
                            let mut device: Option<ID3D12Device> = None;
                            queue.native.GetDevice(&mut device)?;
                            let device = device.ok_or(E_INVALIDARG)?;
                            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                            device::gpu_order::queue_signal(&queue.native, &fence, 1)?;
                            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())?;
                            for (label, sample) in trace_samples.borrow().iter() {
                                sample.report(label);
                            }
                        }
                        if let Some(submission) = submission {
                            submission.commit();
                        }
                        crate::diagnostics::submitted(queue.state.kind, count);
                        Ok(())
                    },
                )
            };
            tally.finish();
            if result.is_ok() && label_gate {
                super::page_mapping::note_guest_gate(queue).map_err(|e| e.code())?;
            }
            result.map_err(|error| error.code())
        },
    );
    if let Err(error) = result {
        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: the queue is live; `GetDevice` only writes an interface to `dev`.
        if unsafe { queue.native.GetDevice(&mut dev) }.is_ok()
            && let Some(dev) = dev
            // SAFETY: `dev` is the queue's live device; the call only reads its status.
            && let Err(reason) = unsafe { dev.GetDeviceRemovedReason() }
        {
            crate::diagnostics::gpu_trace::flush_on_device_lost(&format!(
                "queue submit failed ({:#010x}, reason {:#010x})",
                error.0,
                reason.code().0
            ));
        }
        // SAFETY: `guest` holds the title's entries, each null or a live COM object (`# Safety`).
        unsafe { forget_label_writes(queue, guest) };
        reject(queue, error);
    } else if let Some((token, flags)) = frame {
        static FIRST: [std::sync::Once; 4] = [const { std::sync::Once::new() }; 4];
        crate::diagnostics::log_once(&FIRST[flags as usize], || {
            format!(
                "submitted frame batch flags={flags:#x} token={token} count={count} first_lists={:?}",
                &guest[..guest.len().min(4)]
            )
        });
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn queue_fence<const WAIT: bool>(
    queue: &Queue,
    fence: *mut c_void,
    value: u64,
) -> HRESULT {
    let kind = queue.state.kind.0;
    // SAFETY: forwarded from the caller (`# Safety`).
    crate::submit_profile::time(kind, crate::submit_profile::Stage::Fence, || unsafe {
        queue_fence_locked::<WAIT>(queue, fence, value)
    })
}

/// # Safety
///
/// `fence` must be null or a live COM object, as for `Signal` and `Wait` (the proxy contract).
unsafe fn queue_fence_locked<const WAIT: bool>(queue: &Queue, fence: *mut c_void, value: u64) -> HRESULT {
    let mut submitted = queue.state.submission.lock().unwrap_or_else(|e| e.into_inner());
    *submitted = super::page_mapping::QueueActivity::Work;
    let hr = HRESULT(queue.state.placement.error.load(Ordering::Acquire));
    if hr.is_err() {
        return hr;
    }
    let owner = parent(&queue.parent);
    let native;
    // SAFETY: `fence` is null or a live COM object (`# Safety`), and `owner` the queue's guest device, as
    // `device::fence` requires.
    let fence = match unsafe { device::fence(fence, owner) } {
        Some(fence) => fence,
        None => {
            // SAFETY: `fence` is null or a live COM object (`# Safety`), and `owner` the queue's live guest
            // device, as `native_child` requires.
            native = match unsafe { device::media::native_child::<ID3D12Fence>(fence, owner) } {
                Ok(fence) => fence,
                Err(error) => return error.code(),
            };
            &native
        }
    };
    if !WAIT {
        // SAFETY: owner is the controlling device retained by the queue.
        let device = unsafe { &*owner.cast::<device::Device>() };
        if device.state.gpu_mappings.needs_signal_checkpoint() {
            match super::page_mapping::checkpoint(queue) {
                Ok(value) => *submitted = super::page_mapping::QueueActivity::Checkpoint(value),
                Err(error) => return error.code(),
            }
        }
    }
    let method = if WAIT { queue.native.vtable().Wait } else { queue.native.vtable().Signal };
    // SAFETY: `method` is the queue's own Signal or Wait, called on its live native with a live native fence.
    let native = || unsafe { method(queue.native.as_raw(), fence.as_raw(), value) }.ok();
    let ordered = if WAIT {
        device::gpu_order::wait(&queue.native, fence, value, native)
    } else {
        device::gpu_order::signal(&queue.native, fence, value, native)
    };
    let status = ordered.map_or_else(|error| error.code(), |()| S_OK);
    if WAIT
        && status.is_ok()
        && let Err(error) = super::page_mapping::note_guest_gate(queue)
    {
        return error.code();
    }
    if status.is_ok() {
        let _ = queue_trace::note(
            &queue.native,
            queue.state.kind.0,
            if WAIT { "title wait".into() } else { "title signal".into() },
            Some((fence.clone(), value)),
        );
    }
    if !WAIT && status.is_ok() {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&FIRST, || {
            format!(
                "queued guest fence signal value={value} queue_type={} fence={:p}",
                queue.state.kind.0,
                fence.as_raw()
            )
        });
    }
    status
}

// Frosty's direct/compute path requests its flush before the fence and the
// copy path passes zero. Native queue Signal orders completion of prior work.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn signal_x(queue: &Queue, fence: *mut c_void, value: u64, flush: u32) -> HRESULT {
    if !matches!(flush, 0 | 0x0800_0000) {
        return E_NOTIMPL;
    }
    // SAFETY: the slot's contract (`# Safety`) is what `queue_fence` requires.
    unsafe { queue_fence::<false>(queue, fence, value) }
}

#[cfg(test)]
#[path = "../tests/commands/submit.rs"]
mod tests;
