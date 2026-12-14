//! State changes, active segment management, and checks shared by recorded commands.
use super::*;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;

/// Currently open native command list segment and its cached interface casts.
pub(super) struct ActiveList {
    pub(super) native: ID3D12GraphicsCommandList,
    extended: OnceLock<Option<ID3D12GraphicsCommandList1>>,
    enhanced_barriers: OnceLock<Option<ID3D12GraphicsCommandList7>>,
    mesh: OnceLock<Option<ID3D12GraphicsCommandList6>>,
    raytracing: Option<ID3D12GraphicsCommandList4>,
    pub(super) has_commands: bool,
    pub(super) trace_begin: u32,
    /// Whether an `ExecuteIndirect` recorded now reads its arguments in order.
    pub(super) indirect: indirect_order::Order,
    pub(super) address_copy_writes: std::collections::HashMap<usize, Range<u64>>,
}

impl ActiveList {
    pub(super) fn new(native: ID3D12GraphicsCommandList, compact: bool) -> Self {
        let raytracing = (!compact).then(|| native.cast::<ID3D12GraphicsCommandList4>().ok()).flatten();
        Self {
            native,
            extended: OnceLock::new(),
            enhanced_barriers: OnceLock::new(),
            mesh: OnceLock::new(),
            raytracing,
            has_commands: false,
            trace_begin: 0,
            indirect: Default::default(),
            address_copy_writes: Default::default(),
        }
    }

    pub(super) fn extended(&self) -> Option<&ID3D12GraphicsCommandList1> {
        self.extended.get_or_init(|| self.native.cast::<ID3D12GraphicsCommandList1>().ok()).as_ref()
    }

    pub(super) fn enhanced_barriers(&self) -> Option<&ID3D12GraphicsCommandList7> {
        self.enhanced_barriers.get_or_init(|| enhanced_barriers(&self.native)).as_ref()
    }

    pub(super) fn mesh(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.mesh.get_or_init(|| self.native.cast::<ID3D12GraphicsCommandList6>().ok()).as_ref()
    }

    pub(super) fn raytracing(&self) -> Option<&ID3D12GraphicsCommandList4> {
        self.raytracing.as_ref()
    }
}

#[derive(Clone)]
pub(super) struct Predication {
    pub(super) resource: ID3D12Resource,
    pub(super) offset: u64,
    pub(super) operation: D3D12_PREDICATION_OP,
}

/// CPU-side snapshot of bound RTV and DSV descriptors so mid-list splits on
/// direct lists can replay `OMSetRenderTargets` even if the guest later rewrites
/// its own descriptor heap slots.
struct RenderTargetSnapshot {
    device: ID3D12Device,
    _rtv_heap: ID3D12DescriptorHeap,
    _dsv_heap: ID3D12DescriptorHeap,
    rtv_handles: [D3D12_CPU_DESCRIPTOR_HANDLE; D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize],
    dsv_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    rtv_count: u32,
    has_dsv: bool,
}

impl RenderTargetSnapshot {
    fn new(device: ID3D12Device) -> windows::core::Result<Self> {
        let create = |kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: count,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: `desc` is a local heap description.
            unsafe { device.CreateDescriptorHeap(&desc) }
        };
        let rtv_heap = create(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT)?;
        let dsv_heap = create(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1)?;
        // SAFETY: `device` is a live device; the call only reads a constant.
        let stride = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize;
        // SAFETY: the heap is live; the call only reads its start handle.
        let base = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let mut rtv_handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize];
        for (i, slot) in rtv_handles.iter_mut().enumerate() {
            slot.ptr = base + i * stride;
        }
        // SAFETY: the heap is live; the call only reads its start handle.
        let dsv_handle = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
        Ok(Self {
            device,
            _rtv_heap: rtv_heap,
            _dsv_heap: dsv_heap,
            rtv_handles,
            dsv_handle,
            rtv_count: 0,
            has_dsv: false,
        })
    }

    fn clear(&mut self) {
        self.rtv_count = 0;
        self.has_dsv = false;
    }

    /// # Safety
    ///
    /// `rtvs` must be null or point to `count` handles (one when `contiguous`), and `dsv` null or point to
    /// one handle, as for `OMSetRenderTargets`.
    unsafe fn capture(
        &mut self,
        count: u32,
        rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        contiguous: bool,
        dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> bool {
        if count > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT {
            return false;
        }
        if count > 0 {
            if contiguous {
                // SAFETY: `count` is not zero, so `rtvs` points to at least one handle (`# Safety`).
                let first = unsafe { *rtvs };
                if first.ptr == 0 {
                    return false;
                }
                // SAFETY: `first` begins `count` contiguous RTV handles of the title's (`# Safety`), and
                // `rtv_handles` holds eight local handles.
                unsafe {
                    self.device.CopyDescriptorsSimple(
                        count,
                        self.rtv_handles[0],
                        first,
                        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    );
                }
            } else {
                for i in 0..count as usize {
                    // SAFETY: `i < count`, and `rtvs` points to `count` handles (`# Safety`).
                    let src = unsafe { *rtvs.add(i) };
                    if src.ptr == 0 {
                        return false;
                    }
                    // SAFETY: `src` is a non-null RTV handle of the title's, and `rtv_handles[i]` a local
                    // handle (`i < count <= 8`).
                    unsafe {
                        self.device.CopyDescriptorsSimple(1, self.rtv_handles[i], src, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
                    }
                }
            }
        }
        // SAFETY: `dsv` is null or points to one handle (`# Safety`).
        let has_dsv = if let Some(src) = unsafe { dsv.as_ref() } {
            if src.ptr == 0 {
                return false;
            }
            // SAFETY: `src` is a non-null DSV handle of the title's, and `dsv_handle` a local handle.
            unsafe {
                self.device.CopyDescriptorsSimple(1, self.dsv_handle, *src, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
            }
            true
        } else {
            false
        };
        self.rtv_count = count;
        self.has_dsv = has_dsv;
        true
    }

    /// # Safety
    ///
    /// `native` must be open for recording on the device that created the captured descriptors.
    unsafe fn replay(&self, native: &ID3D12GraphicsCommandList) {
        if self.rtv_count > 0 || self.has_dsv {
            // SAFETY: `native` is open for recording on the device that made the snapshot's descriptors (`#
            // Safety`), and the handles are this snapshot's.
            unsafe {
                native.OMSetRenderTargets(
                    self.rtv_count,
                    (self.rtv_count > 0).then_some(self.rtv_handles.as_ptr()),
                    false,
                    self.has_dsv.then_some(&self.dsv_handle),
                );
            }
        }
    }
}

/// Tracked direct command-list pipeline state replayed across mid-list splits.
#[derive(Default)]
pub(super) struct GraphicsState {
    pub(super) topology: Option<D3D_PRIMITIVE_TOPOLOGY>,
    pub(super) index_buffer: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub(super) vertex_buffers: [Option<D3D12_VERTEX_BUFFER_VIEW>; D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT as usize],
    pub(super) stream_output: [Option<D3D12_STREAM_OUTPUT_BUFFER_VIEW>; D3D12_SO_BUFFER_SLOT_COUNT as usize],
    pub(super) viewports: Vec<D3D12_VIEWPORT>,
    pub(super) scissors: Vec<RECT>,
    pub(super) shading_rate: Option<(D3D12_SHADING_RATE, Option<[D3D12_SHADING_RATE_COMBINER; 2]>)>,
    pub(super) blend_factor: Option<[f32; 4]>,
    pub(super) stencil_ref: Option<u32>,
    pub(super) depth_bounds: Option<(f32, f32)>,
    render_targets: Option<RenderTargetSnapshot>,
    pub(super) rt_unknown: bool,
}

impl GraphicsState {
    pub(super) fn shader_buffers(&self, buffers: &mut device::shader_buffers::ShaderBuffers) {
        let mut add = |address, bytes, write| {
            if address != 0 && bytes != 0 {
                buffers.uses.insert(device::shader_buffers::BufferUse::new(address, bytes, write));
            }
        };
        for view in self.vertex_buffers.iter().flatten() {
            add(view.BufferLocation, u64::from(view.SizeInBytes), false);
        }
        if let Some(view) = self.index_buffer {
            add(view.BufferLocation, u64::from(view.SizeInBytes), false);
        }
        for view in self.stream_output.iter().flatten() {
            add(view.BufferLocation, view.SizeInBytes, true);
            add(view.BufferFilledSizeLocation, 4, true);
        }
    }

    pub(super) fn clear(&mut self) {
        self.topology = None;
        self.index_buffer = None;
        self.vertex_buffers = [None; D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT as usize];
        self.stream_output = [None; D3D12_SO_BUFFER_SLOT_COUNT as usize];
        self.viewports.clear();
        self.scissors.clear();
        self.shading_rate = None;
        self.blend_factor = None;
        self.stencil_ref = None;
        self.depth_bounds = None;
        if let Some(rt) = &mut self.render_targets {
            rt.clear();
        }
        self.rt_unknown = false;
    }

    /// # Safety
    ///
    /// As `capture`, and `native` must be open for recording.
    pub(super) unsafe fn set_render_targets(
        &mut self,
        native: &ID3D12GraphicsCommandList,
        count: u32,
        rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        contiguous: bool,
        dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        if count == 0 && dsv.is_null() {
            if let Some(rt) = &mut self.render_targets {
                rt.clear();
            }
            self.rt_unknown = false;
            return;
        }
        if self.render_targets.is_none() {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: `native` is a live command list; `GetDevice` only writes an interface to `device`.
            let created = unsafe { native.GetDevice(&mut device) }
                .ok()
                .and(device)
                .and_then(|dev| RenderTargetSnapshot::new(dev).ok());
            self.render_targets = created;
        }
        if let Some(rt) = &mut self.render_targets {
            // SAFETY: `rtvs` and `dsv` are the title's handles, valid as `capture` requires (`# Safety`).
            if unsafe { rt.capture(count, rtvs, contiguous, dsv) } {
                self.rt_unknown = false;
            } else {
                rt.clear();
                self.rt_unknown = true;
            }
        } else {
            self.rt_unknown = true;
        }
    }

    /// # Safety
    ///
    /// `native` must be open for recording on the device that created the captured descriptors.
    pub(super) unsafe fn replay(&self, active: &ActiveList) {
        let native = &active.native;
        // SAFETY: `native` is open for recording (`# Safety`), and every state replayed was recorded on its
        // device.
        unsafe {
            if let Some(topology) = self.topology {
                native.IASetPrimitiveTopology(topology);
            }
            if let Some(index_buffer) = &self.index_buffer {
                native.IASetIndexBuffer(Some(index_buffer));
            }
            for (slot, view) in self.vertex_buffers.iter().enumerate() {
                if let Some(view) = view {
                    native.IASetVertexBuffers(
                        u32::try_from(slot).expect("one of 32 vertex buffer slots"),
                        Some(slice::from_ref(view)),
                    );
                }
            }
            for (slot, view) in self.stream_output.iter().enumerate() {
                if let Some(view) = view {
                    (native.vtable().SOSetTargets)(
                        native.as_raw(),
                        u32::try_from(slot).expect("one of 32 vertex buffer slots"),
                        1,
                        ptr::from_ref(view),
                    );
                }
            }
            if !self.viewports.is_empty() {
                native.RSSetViewports(&self.viewports);
            }
            if !self.scissors.is_empty() {
                native.RSSetScissorRects(&self.scissors);
            }
            if let Some((rate, combiners)) = &self.shading_rate
                && let Ok(list5) = native.cast::<ID3D12GraphicsCommandList5>()
            {
                list5.RSSetShadingRate(*rate, combiners.as_ref().map(|c| c.as_ptr()));
            }
            if let Some(factor) = &self.blend_factor {
                native.OMSetBlendFactor(Some(factor));
            }
            if let Some(reference) = self.stencil_ref {
                native.OMSetStencilRef(reference);
            }
            if let Some((min, max)) = self.depth_bounds
                && let Some(ext) = active.extended()
            {
                ext.OMSetDepthBounds(min, max);
            }
            if let Some(rt) = &self.render_targets {
                rt.replay(native);
            }
        }
    }
}

/// A closed portion of the guest command list ending at a buffer/image barrier.
/// Its accesses may be checked independently from later commands on every replay.
pub(super) struct AliasSegment {
    pub(super) native: ID3D12CommandList,
    _allocator: ID3D12CommandAllocator,
    pub(super) uses: placement::Phase,
    pub(super) before_wait: usize,
}

impl Recording {
    pub(super) fn tail_phase(&self) -> placement::Phase {
        placement::Phase {
            reads: self.placed_reads.clone(),
            writes: self.placed_writes.clone(),
            heaps: self.sampled_heaps.clone(),
            read_heaps: self.read_heaps.clone(),
            fed_heaps: self.fed_heaps.clone(),
            bitmaps: heap_writes::HeapWrites::submitted(&self.heap_writes).into_iter().collect(),
            buffers: self.shader_buffers.clone(),
            copies: self.buffer_copies,
            command: self.phase_command.clone(),
        }
    }

    pub(super) fn can_split_for_alias(&self) -> bool {
        self.can_split_mid_list() && self.segments.is_empty() && !self.single_scope
    }

    pub(super) fn finish_alias_phase(&mut self) -> windows::core::Result<()> {
        self.alias_segments.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
        // Disjoint phases can run together in one native ExecuteCommandLists.
        // A later address copy still needs to order its reads after this prefix.
        let copy_writes = std::mem::take(&mut self.active.address_copy_writes);
        let (native, allocator) = self.split_active()?;
        self.active.address_copy_writes = copy_writes;
        let uses = self.tail_phase();
        self.alias_segments.push(AliasSegment {
            native,
            _allocator: allocator,
            uses,
            before_wait: self.segments.len(),
        });
        self.placed_reads.clear();
        self.placed_writes.clear();
        self.sampled_heaps.clear();
        self.read_heaps.clear();
        self.fed_heaps.clear();
        self.shader_buffers = Default::default();
        self.buffer_copies = Default::default();
        self.phase_command = Default::default();
        // Each portion that records writes needs its own bitmap: a second
        // clear cannot wipe the first portion's evidence during replay.
        self.heap_writes = None;
        Ok(())
    }

    pub(super) fn note_shader_buffers<const COMPUTE: bool>(&mut self) {
        self.bindings.shader_buffers::<COMPUTE>(&mut self.shader_buffers);
        if !COMPUTE {
            self.graphics_state.shader_buffers(&mut self.shader_buffers);
        }
        if let Some(pred) = &self.predication {
            self.shader_buffers.uses.extend(device::shader_buffers::BufferUse::view(
                &pred.resource,
                pred.offset,
                8,
                false,
            ));
        }
    }

    pub(super) fn native(&self) -> &ID3D12GraphicsCommandList {
        &self.active.native
    }

    pub(super) fn extended(&self) -> Option<&ID3D12GraphicsCommandList1> {
        self.active.extended()
    }

    pub(super) fn enhanced_barriers(&self) -> Option<&ID3D12GraphicsCommandList7> {
        self.active.enhanced_barriers()
    }

    pub(super) fn mesh(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.active.mesh()
    }

    pub(super) fn raytracing(&self) -> Option<&ID3D12GraphicsCommandList4> {
        self.active.raytracing()
    }

    pub(super) fn record_write(&mut self, address: u64, bytes: u64) {
        self.active.indirect.written();
        self.written_ranges.record(address, bytes);
    }

    /// Note a fence label write this list makes once a queue runs it. Until
    /// then a queue waiting on the label holds for it.
    pub(super) fn label_written(&mut self, address: u64, value: u64) {
        // Waits and the title's CPU read labels in host memory: the page may
        // not keep a video-memory copy that the write would land in.
        crate::device::vram_tiles::claim_guest(address, 8);
        self.labels.push(memory_wait::Label::write(address, value));
        let list = self.label_writes.get_or_insert_with(Default::default);
        memory_wait::note_recorded_write(list, address, value);
    }

    /// Whether the bound program can store to memory. One that cannot writes
    /// no imported buffer, label or indirect argument: counting its command
    /// as an unknown write had every texture under a writable import gathered
    /// again on every batch (run 510). `TUXBOX_PRECISE_WRITES=0` counts every
    /// draw and dispatch as before.
    fn program_may_write_memory(&self) -> bool {
        static PRECISE: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("TUXBOX_PRECISE_WRITES").as_deref() != Ok("0"));
        !(*PRECISE && self.bindings.writes_no_memory)
    }

    pub(super) fn record_unknown_write(&mut self) {
        self.active.indirect.written();
        self.written_ranges.record_unknown();
    }

    pub(super) fn can_split_mid_list(&self) -> bool {
        match self.list_type {
            D3D12_COMMAND_LIST_TYPE_COPY | D3D12_COMMAND_LIST_TYPE_COMPUTE => self.active_queries == 0,
            D3D12_COMMAND_LIST_TYPE_DIRECT => {
                self.active_queries == 0 && !self.bundle_executed && !self.graphics_state.rt_unknown
            }
            _ => false,
        }
    }

    pub(super) fn split_fallback_reason(&self) -> &'static str {
        if self.list_type == D3D12_COMMAND_LIST_TYPE_BUNDLE {
            "bundle command list"
        } else if self.active_queries != 0 {
            "open non-timestamp query"
        } else if self.bundle_executed {
            "prior ExecuteBundle"
        } else if self.graphics_state.rt_unknown {
            "unsnapshotted render targets"
        } else {
            "unsupported command list type"
        }
    }

    /// Close the currently active native segment, open a fresh segment on the
    /// guest's command allocator, and replay all tracked bound state onto it.
    pub(super) fn split_active(&mut self) -> windows::core::Result<(ID3D12CommandList, ID3D12CommandAllocator)> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: `native` is a live command list; `GetDevice` only writes an interface to `device`.
        unsafe { self.active.native.GetDevice(&mut device)? };
        let device = device.ok_or(E_FAIL)?;
        crate::diagnostics::gpu_trace::end_list(&self.active.native, self.active.trace_begin);
        // SAFETY: the active list is live and open; closing it is valid.
        let close = unsafe { self.active.native.Close() };
        self.phase = ListState::Open { native_open: false };
        close?;
        let next: ID3D12GraphicsCommandList =
            // SAFETY: `self.allocator` is the title's live allocator, which the closed list released.
            unsafe { device.CreateCommandList(0, self.list_type, &self.allocator, None)? };
        let closed: ID3D12CommandList = self.active.native.clone().into();
        self.active = ActiveList::new(next, self.compact);
        self.active.trace_begin = crate::diagnostics::gpu_trace::begin_list(&self.active.native, self.list_type);
        self.phase = ListState::Open { native_open: true };
        match self.list_type {
            // SAFETY: the new active list was just created open for recording, as `replay` requires.
            D3D12_COMMAND_LIST_TYPE_COMPUTE => unsafe {
                self.bindings.replay(&self.active, false)?;
            },
            // SAFETY: the new active list was just created open for recording, as `replay` requires.
            D3D12_COMMAND_LIST_TYPE_DIRECT => unsafe {
                self.bindings.replay(&self.active, true)?;
                self.graphics_state.replay(&self.active);
            },
            _ => {}
        }
        if let Some(pred) = &self.predication {
            // SAFETY: the new active list is open, and the predication buffer is retained by this list.
            unsafe {
                self.active.native.SetPredication(&pred.resource, pred.offset, pred.operation);
            }
        }
        Ok((closed, self.allocator.clone()))
    }

    pub(super) fn track_texture(accesses: &mut Vec<Arc<Texture>>, texture: &Arc<Texture>) -> Result<(), HRESULT> {
        if !accesses.iter().any(|known| Arc::ptr_eq(known, texture)) {
            accesses.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
            accesses.push(Arc::clone(texture));
        }
        Ok(())
    }

    pub(super) fn prepare_copy(
        &mut self,
        destination: Option<&Arc<Texture>>,
        source: Option<&Arc<Texture>>,
    ) -> Result<(), HRESULT> {
        if let Some(texture) = destination {
            texture.note_write(crate::device::placement::WriteSource::Copy);
        }
        for (accesses, texture) in [(&mut self.placed_reads, source), (&mut self.placed_writes, destination)] {
            if let Some(texture) = texture {
                Self::track_texture(accesses, texture)?;
            }
        }
        Ok(())
    }

    /// Leave out one command TuxBox cannot express. Failing the list instead
    /// would also drop its other work, including the fence writes other queues
    /// wait for, and a stalled queue trips the title's GPU watchdog.
    pub(super) fn skip(what: &str, error: HRESULT) {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 16 || count.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "skipped {what} ({:#010x}, #{count}, guest caller {:#x})",
                error.0,
                crate::survey::title_rva().unwrap_or(0),
            ));
        }
    }

    // Deferred tables acquire their pins here rather than at binding. Pin
    // exhaustion still fails Close; other refusals skip only this consumer,
    // preserving the list's later work and queue-label completion.
    fn table_refusal(&mut self, what: &str, error: HRESULT) {
        if error == E_OUTOFMEMORY {
            self.error = error;
        } else {
            Self::skip(what, error);
        }
    }

    pub(super) fn consume_tables<const COMPUTE: bool>(&mut self, what: &str) -> bool {
        if self.descriptor_arena.is_some()
            && let Some(gap) = self.bindings.paged_layout_gap::<COMPUTE>()
        {
            Self::skip(&format!("{what}: pipeline has no paged descriptor layout: {gap}"), E_NOTIMPL);
            return false;
        }
        if let Err(error) = self.bindings.refresh_tables::<COMPUTE>(
            &self.active.native,
            self.descriptor_arena.as_ref(),
            &mut self.descriptor_leases,
        ) {
            self.table_refusal(&format!("{what}: descriptor table refresh"), error.code());
            return false;
        }
        true
    }

    /// `TUXBOX_GPU_TIMING`: open a timed call of `groups` thread groups
    /// (zero when not known) on the active native list.
    pub(super) fn timer_begin(&mut self, groups: u64) -> Option<u32> {
        if crate::gpu_timing::markers() {
            crate::gpu_timing::marker_begin(&self.active.native, self.bindings.trace_name.as_ref(), self.pipeline_id());
        }
        if !crate::gpu_timing::enabled() || self.error.is_err() {
            return None;
        }
        if self.gpu_timer.is_none() {
            if !matches!(self.list_type, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE) {
                return None;
            }
            let queue = if self.list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE { "compute" } else { "direct" };
            self.gpu_timer = self.timer_pool.acquire(&self.active.native, queue).ok();
        }
        let pipeline = self.pipeline_id();
        let label = self.bindings.trace_name.as_ref();
        self.gpu_timer.as_mut()?.begin(&self.active.native, label, pipeline, groups)
    }

    /// The bound pipeline's address, which names it where it has no label.
    fn pipeline_id(&self) -> usize {
        match &self.bindings.pipeline {
            Some(compute_bindings::Pipeline::Regular(pso, ..)) => pso.as_raw().addr(),
            Some(compute_bindings::Pipeline::Ray(object)) => object.as_raw().addr(),
            None => 0,
        }
    }

    pub(super) fn timer_end(&self, index: Option<u32>) {
        if crate::gpu_timing::markers() {
            crate::gpu_timing::marker_end(&self.active.native);
        }
        if let (Some(index), Some(timer)) = (index, &self.gpu_timer) {
            timer.end(&self.active.native, index);
        }
    }

    /// `groups`: the dispatch's thread groups, for GPU timing; zero when not
    /// known (an indirect dispatch).
    pub(super) fn compute_dispatch(
        &mut self,
        list: &List,
        groups: u64,
        dispatch: impl FnOnce(&ID3D12GraphicsCommandList),
    ) {
        let timed = self.timer_begin(groups);
        // The split path binds its own specialized pipeline inside the dispatch.
        let variant = if self.bindings.split_root.is_none() { self.static_view_pipeline() } else { Ok(None) };
        match variant {
            Ok(Some((original, specialized))) => self.compute_dispatch_untimed(list, |native| {
                // SAFETY: both live pipeline objects belong to this open list's device.
                unsafe { native.SetPipelineState(&specialized) };
                dispatch(native);
                // SAFETY: restore the guest pipeline while the same list is open.
                unsafe { native.SetPipelineState(&original) };
            }),
            Ok(None) => self.compute_dispatch_untimed(list, dispatch),
            Err(reason) => {
                crate::diagnostics::recording_error(format_args!("static compute descriptor: {reason}"));
                self.error = E_INVALIDARG;
            }
        }
        self.timer_end(timed);
    }

    fn static_view_pipeline(&mut self) -> Result<Option<(ID3D12PipelineState, ID3D12PipelineState)>, String> {
        let Some((original, base)) = self.bindings.group_base() else { return Ok(None) };
        let views = self
            .bindings
            .dispatch_views(base, self.descriptor_arena.as_ref(), &mut self.descriptor_leases)
            .map_err(|e| format!("could not resolve the descriptor ({:#010x})", e.code().0))?;
        if views.component.is_none() && views.strides.is_empty() {
            return Ok(None);
        }
        let variant = base.variant(views, false)?;
        Ok(Some((original.clone(), variant.pipeline)))
    }

    fn compute_dispatch_untimed(&mut self, list: &List, dispatch: impl FnOnce(&ID3D12GraphicsCommandList)) {
        self.note_shader_buffers::<true>();
        if self.program_may_write_memory() {
            self.record_unknown_write();
        }
        let null_usage = self.bindings.null_usage.clone();
        let native = self.active.native.clone();
        let trace_name = self.bindings.trace_name.clone();
        let owner = core::ptr::from_ref(list).addr();
        let dispatch = move || {
            crate::diagnostics::gpu_trace::around(&native, owner, "dispatch", trace_name.as_ref(), || {
                dispatch(&native)
            });
            if let Some(tag) = &null_usage {
                crate::diagnostics::display::record_null(tag, false);
            }
        };
        if self.bindings.reflected_table::<true>().is_some() {
            // A ray-query program can also need the reflected table layout:
            // its scene root then extends the reflected root.
            let scenes = if self.bindings.scene_root().is_some() {
                match self.inline_scenes(list) {
                    Ok(scenes) => Some(scenes),
                    Err(error) => {
                        self.table_refusal("compute dispatch: inline ray scene binding", error.code());
                        return;
                    }
                }
            } else {
                None
            };
            let Some(table) = self.bindings.reflected_table::<true>() else { return };
            // As for a draw, submission checks and refreshes the map of an
            // arena the program indexes.
            if table.index_map.is_some()
                && let Some(arena) = &self.descriptor_arena
                && !self.indexed_arenas.iter().any(|used| Arc::ptr_eq(used, arena))
            {
                if self.indexed_arenas.try_reserve(1).is_err() {
                    self.error = E_OUTOFMEMORY;
                    return;
                }
                self.indexed_arenas.push(arena.clone());
            }
            let scene = scenes.as_ref().and_then(|(vas, geometry, console)| {
                self.bindings.scene_root().map(|root| (root, vas.as_slice(), *geometry, *console))
            });
            if let Err(error) = self.bindings.with_reflected_table::<true>(
                table,
                list,
                &self.active.native,
                self.descriptor_arena.as_ref(),
                &mut self.descriptor_leases,
                self.resource_heap.as_ref(),
                &mut self.sampled_heaps,
                &mut self.read_heaps,
                &mut self.shader_buffers.cbv_tables,
                &mut self.fed_heaps,
                &mut self.heap_writes,
                &self.resources,
                scene,
                dispatch,
            ) {
                self.table_refusal("compute dispatch with a reflected table", error.code());
            } else if let Some((root, vas, ..)) = scene {
                crate::diagnostics::log_once(&root.program.first_dispatch, || {
                    format!(
                        "recorded inline compute shader {} dispatch with scene GPU VA {:#x} through a reflected table",
                        root.program.source_hash,
                        vas.first().copied().unwrap_or(0)
                    )
                });
            }
            return;
        }
        if !self.consume_tables::<true>("compute dispatch") {
            return;
        }
        self.sample_tables::<true>();
        if let Some(root) = self.bindings.sampler_root() {
            // SAFETY: the active native segment is open, as `dispatch_with_root` requires.
            unsafe { self.bindings.dispatch_with_root(&self.active.native, root, dispatch) };
            return;
        }
        if self.bindings.scene_root().is_none() {
            match self.bindings.split_root.clone() {
                // A split dispatch extends the bound root (see `compute::record_split_dispatch`).
                // SAFETY: the active list is open, as `dispatch_with_root` requires.
                Some(root) => unsafe { self.bindings.dispatch_with_root(&self.active.native, &root, dispatch) },
                None => dispatch(),
            }
            return;
        }
        let result = self.inline_scenes(list).map(|(vas, geometry, console)| {
            let Some(root) = self.bindings.scene_root() else { return };
            // SAFETY: the active list is open, as `dispatch_scene` requires.
            unsafe { self.bindings.dispatch_scene(&self.active.native, root, &vas, geometry, console, dispatch) };
            crate::diagnostics::log_once(&root.program.first_dispatch, || {
                format!(
                    "recorded inline compute shader {} dispatch with scene GPU VA {:#x}",
                    root.program.source_hash,
                    vas.first().copied().unwrap_or(0)
                )
            });
        });
        if let Err(error) = result {
            self.table_refusal("compute dispatch: inline ray scene binding", error.code());
        }
    }

    /// Resolve the native scenes the bound ray-query program reads and keep
    /// them alive with the list: their GPU addresses, in private register
    /// order, and the geometry tables of a single scene.
    fn inline_scenes(&mut self, list: &List) -> windows::core::Result<super::compute_bindings::BoundScenes> {
        let scene = self.bindings.scene_resource(list, self.descriptor_arena.as_ref(), &mut self.descriptor_leases)?;
        let bvh: Vec<ID3D12Resource> = self
            .bindings
            .scene_root()
            .and_then(|root| root.bvh.as_ref())
            .map(|bvh| bvh.resources().into_iter().cloned().collect())
            .unwrap_or_default();
        let mut held: Vec<&ID3D12Resource> = scene.scenes.iter().map(|s| &s.0).collect();
        held.extend(scene.geometry.iter().flatten().map(|g| &g.0));
        held.extend(&bvh);
        raytracing::retain(self, &held)?;
        let vas: Vec<u64> = scene.scenes.iter().map(|s| s.1).collect();
        let geometry = scene.geometry.as_ref().map(|[instances, normals]| [instances.1, normals.1]);
        if scene.recheck_on_submit()
            && !matches!(
                self.scene_commands.last(),
                Some(raytracing::SceneCommand::Check(last)) if *last == scene
            )
        {
            self.scene_commands.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
            self.scene_commands.push(raytracing::SceneCommand::Check(scene));
        }
        let root = self.bindings.scene_root().ok_or(E_INVALIDARG)?;
        let console = self.bindings.console_binding(
            list,
            root,
            self.descriptor_arena.as_ref(),
            &self.resources,
            &mut self.scene_commands,
        )?;
        Ok((vas, geometry, console))
    }

    pub(super) fn draw(&mut self, list: &List, rasterizes: bool, draw: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // A pipeline with a shader named in TUXBOX_SKIP_SHADERS draws nothing.
        if self.bindings.skip_draws {
            return;
        }
        let timed = self.timer_begin(0);
        self.draw_untimed(list, rasterizes, draw);
        self.timer_end(timed);
    }

    fn draw_untimed(&mut self, list: &List, rasterizes: bool, draw: impl FnOnce(&ID3D12GraphicsCommandList)) {
        self.note_shader_buffers::<false>();
        // Unlike a dispatch or a copy, a draw is not taken as a writer of
        // indirect arguments: a barrier before each indirect draw would end
        // the host's render pass every time.
        if self.program_may_write_memory() {
            self.written_ranges.record_unknown();
        }
        let null_usage = self.bindings.null_usage.clone();
        let display_bound = self.display_bound;
        let native = self.active.native.clone();
        let trace_name = self.bindings.trace_name.clone();
        let owner = core::ptr::from_ref(list).addr();
        let draw = move || {
            crate::diagnostics::gpu_trace::around(&native, owner, "draw", trace_name.as_ref(), || draw(&native));
            if rasterizes {
                crate::diagnostics::display::draw(display_bound, null_usage.is_some());
                if let Some(tag) = &null_usage {
                    crate::diagnostics::display::record_null(tag, display_bound);
                }
            }
        };
        if rasterizes {
            for target in &self.bound_placed_targets {
                target.note_write(crate::device::placement::WriteSource::RenderTarget);
                if let Err(error) = Self::track_texture(&mut self.placed_writes, target) {
                    self.error = error;
                    return;
                }
            }
        }
        let trace = |state: &mut Self| {
            if rasterizes && let Some(trace) = &state.bindings.draw_trace {
                trace.recorded(|| {
                    state.bindings.raster_inputs(
                        state.resource_heap.as_ref(),
                        state.descriptor_arena.as_deref(),
                        state.display_bound,
                    )
                });
                if let Some(target) = &state.trace_target
                    && let Some(label) = trace.sample_label()
                    && let Some(sample) = crate::present::sampler::record(
                        &state.active.native,
                        target,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    )
                {
                    state.trace_samples.push((label, sample));
                }
            }
        };
        if let Some(table) = self.bindings.reflected_table::<false>() {
            if self.stencil_slot.is_some() {
                Self::skip("draw: stencil export with a reflected table", E_NOTIMPL);
                return;
            }
            if let Some(binding) = table.index_map {
                // When `scalar_mask != 0`, the native ISA selects its scalar
                // buffer with a word from graphics root constants slot 1.
                // General direct-indexed roots (`scalar_mask == 0`) only need
                // the paged index map and arena retention.
                if binding.scalar_mask != 0 {
                    let descriptor = self.bindings.graphics_constant(1, binding.scalar_word).and_then(|word| {
                        self.resource_heap
                            .as_ref()?
                            .scalar_descriptor(word & binding.scalar_mask, self.descriptor_arena.as_deref())
                    });
                    let Some(descriptor) = descriptor else {
                        Self::skip("draw: no scalar descriptor for the indexed load", E_INVALIDARG);
                        return;
                    };
                    if self.scalar_descriptors.try_reserve(1).is_err() {
                        self.error = E_OUTOFMEMORY;
                        return;
                    }
                    self.scalar_descriptors.insert(descriptor);
                }
                if let Some(arena) = &self.descriptor_arena
                    && !self.indexed_arenas.iter().any(|used| Arc::ptr_eq(used, arena))
                {
                    if self.indexed_arenas.try_reserve(1).is_err() {
                        self.error = E_OUTOFMEMORY;
                        return;
                    }
                    self.indexed_arenas.push(arena.clone());
                }
            }
            if let Err(error) = self.bindings.with_reflected_table::<false>(
                table,
                list,
                &self.active.native,
                self.descriptor_arena.as_ref(),
                &mut self.descriptor_leases,
                self.resource_heap.as_ref(),
                &mut self.sampled_heaps,
                &mut self.read_heaps,
                &mut self.shader_buffers.cbv_tables,
                &mut self.fed_heaps,
                &mut self.heap_writes,
                &self.resources,
                None,
                draw,
            ) {
                self.table_refusal("draw with a reflected table", error.code());
            } else {
                trace(self);
            }
            return;
        }
        if !self.consume_tables::<false>("draw") {
            return;
        }
        self.sample_tables::<false>();
        if let Some(slot) = self.stencil_slot
            && self.dsv_bound
        {
            let status = self
                .stencil_targets
                .as_ref()
                .ok_or_else(|| windows::core::Error::from(E_NOTIMPL))
                .and_then(|t| t.draw(&self.active.native, slot, draw));
            if let Err(e) = status {
                Self::skip("draw: stencil export", e.code());
            } else {
                trace(self);
            }
        } else {
            draw();
            trace(self);
        }
    }

    pub(super) fn sample_tables<const COMPUTE: bool>(&mut self) {
        if let Some(heap) = &self.resource_heap
            && self
                .bindings
                .sample_tables::<COMPUTE>(heap, &mut self.sampled_heaps, &mut self.shader_buffers.cbv_tables)
                .is_none()
        {
            // A program that indexes the heap can reach any view in it, but its
            // image stores, when they all trace to table slots, write only the
            // descriptors there. Treating the whole heap as written read back
            // every writable texture in it after each batch: gigabytes of
            // unchanged copies in ProjectScarlett.
            match self.bindings.written_slots::<COMPUTE>(heap) {
                Some(written) => {
                    for range in written {
                        descriptors::include_range(&mut self.sampled_heaps, range);
                    }
                    descriptors::include_range(&mut self.read_heaps, heap.cpu.clone());
                }
                None => self.sample_heap(),
            }
        }
    }

    pub(super) fn sample_heap(&mut self) {
        if let Some(heap) = &self.resource_heap {
            descriptors::include_range(&mut self.sampled_heaps, heap.cpu.clone());
        }
    }

    /// Ensure the active native segment is open for state-binding commands that
    /// execute no GPU work on their own.
    pub(super) fn prepare_state(&mut self) -> bool {
        self.ensure_open()
    }

    /// Ensure the active native segment is open and mark that GPU work has been
    /// recorded into it, so a later memory wait splits before subsequent work.
    pub(super) fn can_record(&mut self) -> bool {
        if !self.ensure_open() {
            return false;
        }
        self.note_other_work();
        true
    }

    pub(super) fn note_other_work(&mut self) {
        self.active.has_commands = true;
        self.phase_command = placement::PhaseCommand::Other;
    }

    pub(super) fn can_record_command(&mut self, candidate: impl FnOnce(&Self) -> placement::PhaseCommand) -> bool {
        if !self.ensure_open() {
            return false;
        }
        self.active.has_commands = true;
        self.phase_command = self.phase_command.record(|| candidate(self));
        true
    }

    pub(super) fn ensure_open(&mut self) -> bool {
        if self.error.is_err() {
            return false;
        }
        match &self.phase {
            ListState::Fresh(allocator, initial) => {
                // The factory closed the empty native list to release its allocator.
                // Reopen with its original bindings when the first operation records.
                // SAFETY: `allocator` and `initial` are the live objects the list was created with, held in
                // its fresh state.
                if let Err(error) = unsafe { self.active.native.Reset(allocator, initial.as_ref()) } {
                    self.error = error.code();
                    return false;
                }
                self.active.trace_begin =
                    crate::diagnostics::gpu_trace::begin_list(&self.active.native, self.list_type);
                self.phase = ListState::Open { native_open: true };
            }
            ListState::Open { native_open: true } => {}
            ListState::Open { native_open: false } | ListState::Closed => self.error = E_FAIL,
        }
        self.error.is_ok()
    }
}
