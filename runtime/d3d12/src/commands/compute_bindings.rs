//! Save the guest bindings displaced by an internal compute pass. Graphics
//! root arguments other than tables and IA/OM/RS state survive the pass.
use crate::device::compute::{ComputeTable, GroupBase, RootSource, SceneRoot, SceneSource};
use crate::device::late_pipeline::Resolved;
use std::collections::BTreeMap;
use std::sync::Arc;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Result};

mod console;
pub(super) use console::{ConsoleBinding, IndexedScenes};

pub(super) type BoundScenes = (Vec<u64>, Option<[u64; 2]>, Option<ConsoleBinding>);
type SceneArgs<'a> = (&'a SceneRoot, &'a [u64], Option<[u64; 2]>, Option<ConsoleBinding>);

#[derive(Default)]
pub(super) struct Bindings {
    pub(super) pipeline: Option<Pipeline>,
    pub(super) draw_trace: Option<Arc<crate::diagnostics::RasterDraw>>,
    pub(super) null_usage: Option<Arc<crate::diagnostics::null_usage::Tag>>,
    pub(super) trace_name: Option<Arc<str>>,
    pub(super) skip_draws: bool,
    heaps: Vec<Option<ID3D12DescriptorHeap>>,
    compute: Option<ID3D12RootSignature>,
    layout: Option<RootSource>,
    graphics: Option<ID3D12RootSignature>,
    graphics_layout: Option<RootSource>,
    compute_args: BTreeMap<u32, Argument>,
    graphics_buffers: BTreeMap<u32, BufferView>,
    graphics_constants: BTreeMap<(u32, u32), u32>,
    graphics_tables: BTreeMap<u32, DescriptorTable>,
    /// The root a split dispatch binds in place of the pipeline's, which it
    /// extends with the group base (see `compute::record_split_dispatch`).
    pub(super) split_root: Option<ID3D12RootSignature>,
}

// A private root descriptor captures its value when recording. A guest
// descriptor table may change until submission, especially under root v1.0.
#[derive(Clone, Copy, PartialEq)]
enum SceneLocation {
    Table(D3D12_CPU_DESCRIPTOR_HANDLE),
    Address(u64),
}

impl SceneLocation {
    /// Whether a submission keeps the scene recorded here although the
    /// location now names `current`. A heap descriptor may be rewritten until
    /// the list runs, and the recorded list cannot follow it; a root view's
    /// address is fixed in the recorded list.
    fn keeps_recorded<T: PartialEq>(self, current: Option<&T>, recorded: &T) -> bool {
        matches!(self, Self::Table(_)) && current != Some(recorded)
    }

    /// # Safety
    ///
    /// `owner` must be the list's controlling guest device.
    unsafe fn resolve(self, owner: &IUnknown) -> Result<crate::device::blas::SceneView> {
        // SAFETY: `owner` is the list's controlling guest device (`# Safety`), as each scene helper requires.
        unsafe {
            match self {
                Self::Table(cpu) => crate::device::blas::inline_scene(owner, cpu),
                Self::Address(va) => crate::device::blas::inline_scene_address(owner, va),
            }
        }
    }
}

#[derive(PartialEq)]
pub(super) struct SceneCheck {
    locations: Vec<(SceneLocation, crate::device::blas::SceneView)>,
    /// One native scene per private scene register, in register order.
    pub(super) scenes: Vec<(ID3D12Resource, u64)>,
    pub(super) geometry: Option<[(ID3D12Resource, u64); 2]>,
}

impl SceneCheck {
    pub(super) fn recheck_on_submit(&self) -> bool {
        !self.locations.is_empty() || self.geometry.is_some()
    }

    pub(super) fn validate(&self, list: &super::List) -> Result<()> {
        let owner = list.parent.as_ref().ok_or(E_INVALIDARG)?;
        for ((location, recorded), scene) in self.locations.iter().zip(&self.scenes) {
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            let current = unsafe { location.resolve(owner) };
            if location.keeps_recorded(current.as_ref().ok(), recorded) {
                // The dispatch reads the scene it recorded, whose storage
                // `scenes` holds, rather than the batch being refused.
                static FIRST: std::sync::Once = std::sync::Once::new();
                crate::diagnostics::log_once(&FIRST, || {
                    "inline ray scene descriptor rewritten after recording, keeping the recorded scene".into()
                });
                continue;
            }
            if current? != *recorded
                // SAFETY: `owner` is the list's controlling guest device (commands module docs).
                || unsafe { recorded.submitted_address(owner)? } != scene.1
            {
                return Err(E_INVALIDARG.into());
            }
        }
        if let Some(geometry) = &self.geometry
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            && unsafe { crate::device::blas::inline_geometry(owner, self.scenes[0].1)? } != *geometry
        {
            return Err(E_INVALIDARG.into());
        }
        Ok(())
    }
}

pub(super) enum PipelineOrder {
    SingleRasterView,
    ImageBeforeBufferStore,
    Unknown,
}

// Not boxed: a pipeline is set on every compute bind, and boxing would allocate
// there, while only one of these exists per command list.
#[allow(clippy::large_enum_variant)]
pub(super) enum Pipeline {
    /// The last two fields are `PipelineData::image_writes` and `group_base`.
    Regular(
        ID3D12PipelineState,
        Option<SceneRoot>,
        Option<Arc<ComputeTable>>,
        Option<Arc<ComputeTable>>,
        Option<[u32; 3]>,
        PipelineOrder,
        Option<ID3D12RootSignature>,
        Option<Arc<[(u32, u32)]>>,
        Option<Arc<GroupBase>>,
    ),
    Ray(ID3D12StateObject),
}

#[derive(Clone, Copy)]
pub(super) enum BufferView {
    Cbv(u64),
    Srv(u64),
    Uav(u64),
}

impl BufferView {
    /// # Safety
    ///
    /// `list` must be open for recording.
    pub(super) unsafe fn apply<const COMPUTE: bool>(self, list: &ID3D12GraphicsCommandList, slot: u32) {
        // SAFETY: `list` is open (`# Safety`), and each call takes values only.
        unsafe {
            match (COMPUTE, self) {
                (true, Self::Cbv(va)) => list.SetComputeRootConstantBufferView(slot, va),
                (true, Self::Srv(va)) => list.SetComputeRootShaderResourceView(slot, va),
                (true, Self::Uav(va)) => list.SetComputeRootUnorderedAccessView(slot, va),
                (false, Self::Cbv(va)) => list.SetGraphicsRootConstantBufferView(slot, va),
                (false, Self::Srv(va)) => list.SetGraphicsRootShaderResourceView(slot, va),
                (false, Self::Uav(va)) => list.SetGraphicsRootUnorderedAccessView(slot, va),
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DescriptorTable {
    // Paged tables acquire a native handle only when consumed.
    native: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    logical: D3D12_GPU_DESCRIPTOR_HANDLE,
}

pub(super) enum Argument {
    Table(DescriptorTable),
    Buffer(BufferView),
    Constants(BTreeMap<u32, u32>),
}

impl From<Resolved<'_>> for Pipeline {
    fn from((native, state): Resolved<'_>) -> Self {
        Self::Regular(
            native.clone(),
            state.scene_root.clone(),
            state.reflected.clone(),
            state.raster_table.clone(),
            state.compute_threads,
            if state.reads_image_before_buffer_store {
                PipelineOrder::ImageBeforeBufferStore
            } else if !state.multiple_raster_views && state.compute_threads.is_none() {
                PipelineOrder::SingleRasterView
            } else {
                PipelineOrder::Unknown
            },
            state.sampler_root.clone(),
            state.image_writes.clone(),
            state.group_base.clone(),
        )
    }
}

/// The descriptor ranges a list's draws and dispatches reach.
struct ViewSets<'a> {
    /// A writable view here counts as written by the batch.
    reads: &'a mut Vec<std::ops::Range<usize>>,
    /// Ranges the batch only reads, whatever its views allow.
    heap_reads: &'a mut Vec<std::ops::Range<usize>>,
    /// Ranges only programs that note their reads reach (`read_residency`).
    fed: &'a mut Vec<std::ops::Range<usize>>,
}

impl ViewSets<'_> {
    /// Adds what a program with a reflected table reaches in `heap`: the whole
    /// heap when it has the index map or indexes directly, and its `tables`.
    /// `written` holds the views it can store images through, when all are
    /// known; `bitmap` says its translation records the heap slots it stores
    /// through. A table is `None` when it lies outside the heap.
    fn include(
        &mut self,
        heap: std::ops::Range<usize>,
        indexed: bool,
        direct: bool,
        bitmap: bool,
        written: Option<Vec<std::ops::Range<usize>>>,
        tables: impl Iterator<Item = Option<std::ops::Range<usize>>>,
    ) -> Result<()> {
        // A program with the bitmap notes the views it reads, so its reach of
        // the whole heap can be narrowed to those. Its stores, when it has
        // any, are noted too and published from the writable views.
        let whole_heap = if bitmap && crate::device::placement::read_residency_enabled() {
            &mut *self.fed
        } else if written.is_some() || bitmap {
            &mut *self.heap_reads
        } else {
            &mut *self.reads
        };
        // Global indices originate in shader data. Any resident SRV can
        // sample placed textures and needs the usual pre-submit upload.
        if indexed || direct {
            super::descriptors::include_range(whole_heap, heap.clone());
        }
        if !indexed {
            for range in tables {
                super::descriptors::include_range(self.reads, range.ok_or(E_INVALIDARG)?);
            }
        } else if bitmap && written.is_none() {
            // The bitmap has no bit for a store through a table descriptor, so
            // the program's own table views still count as written.
            for range in tables {
                super::descriptors::include_range(self.reads, range.unwrap_or_else(|| heap.clone()));
            }
        }
        for range in written.into_iter().flatten() {
            super::descriptors::include_range(self.reads, range);
        }
        Ok(())
    }
}

impl Bindings {
    pub(super) fn new(initial: Option<Resolved<'_>>) -> Self {
        Self {
            pipeline: initial.map(Pipeline::from),
            draw_trace: initial.and_then(|(_, state)| state.draw_trace.clone()),
            null_usage: initial.and_then(|(_, state)| state.null_usage.clone()),
            trace_name: initial.and_then(|(_, state)| state.trace_name.clone()),
            skip_draws: initial.is_some_and(|(_, state)| state.skip_draws),
            ..Default::default()
        }
    }

    pub(super) fn compute_root(&mut self, root: Option<&ID3D12RootSignature>, layout: Option<&RootSource>) {
        if self.compute.as_ref() != root {
            self.compute_args.clear();
            self.layout = layout.cloned();
            self.compute = root.cloned();
        }
    }

    pub(super) fn graphics_root(&mut self, root: Option<&ID3D12RootSignature>, layout: Option<&RootSource>) {
        if self.graphics.as_ref() != root {
            self.graphics_layout = layout.cloned();
            self.graphics_tables.clear();
            self.graphics_constants.clear();
            self.graphics_buffers.clear();
            self.graphics = root.cloned();
        }
    }

    pub(super) fn heaps(&mut self, heaps: &[Option<ID3D12DescriptorHeap>]) {
        if self.heaps.len() != heaps.len() || heaps.iter().any(|heap| !self.heaps.contains(heap)) {
            self.compute_args.retain(|_, arg| !matches!(arg, Argument::Table(_)));
            self.graphics_tables.clear();
            self.heaps.clear();
            self.heaps.extend_from_slice(heaps);
        }
    }

    pub(super) fn table<const COMPUTE: bool>(
        &mut self,
        slot: u32,
        base: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
        logical: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        let table = DescriptorTable { native: base, logical };
        if COMPUTE {
            self.arg(slot, Argument::Table(table));
        } else {
            self.graphics_tables.insert(slot, table);
        }
    }

    pub(super) fn shader_buffers<const COMPUTE: bool>(&self, used: &mut crate::device::shader_buffers::ShaderBuffers) {
        use crate::device::shader_buffers::BufferUse;
        let mut record = |view| {
            let (address, bytes, write) = match view {
                BufferView::Cbv(va) => (va, 65536, false),
                BufferView::Srv(va) => (va, u64::MAX, false),
                BufferView::Uav(va) => (va, u64::MAX, true),
            };
            if address != 0 {
                used.uses.insert(BufferUse::new(address, bytes, write));
            }
        };
        if COMPUTE {
            for arg in self.compute_args.values() {
                if let Argument::Buffer(view) = arg {
                    record(*view);
                }
            }
        } else {
            self.graphics_buffers.values().copied().for_each(record);
        }
    }

    pub(super) fn buffer<const COMPUTE: bool>(&mut self, slot: u32, view: BufferView) {
        if COMPUTE {
            self.compute_args.insert(slot, Argument::Buffer(view));
        } else {
            self.graphics_buffers.insert(slot, view);
        }
    }

    fn arg(&mut self, slot: u32, arg: Argument) {
        self.compute_args.insert(slot, arg);
    }

    pub(super) fn constants(&mut self, slot: u32, offset: u32, words: &[u32]) {
        let arg = self.compute_args.entry(slot).or_insert_with(|| Argument::Constants(Default::default()));
        if !matches!(arg, Argument::Constants(_)) {
            *arg = Argument::Constants(Default::default());
        }
        if let Argument::Constants(values) = arg {
            values.extend((offset..).zip(words.iter().copied()));
        }
    }

    /// # Safety
    ///
    /// `host` must be open for recording.
    unsafe fn apply_compute_args(
        &self,
        host: &ID3D12GraphicsCommandList,
        overrides: &[Option<D3D12_GPU_DESCRIPTOR_HANDLE>],
    ) {
        // SAFETY: `host` is open (`# Safety`), and each call takes values only.
        unsafe {
            for (&slot, arg) in &self.compute_args {
                match arg {
                    Argument::Table(table) => {
                        if let Some(base) = overrides.get(slot as usize).copied().flatten().or(table.native) {
                            host.SetComputeRootDescriptorTable(slot, base);
                        }
                    }
                    Argument::Buffer(view) => view.apply::<true>(host, slot),
                    Argument::Constants(words) => {
                        for (&index, &value) in words {
                            host.SetComputeRoot32BitConstant(slot, value, index);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn paged_layout<const COMPUTE: bool>(&self) -> Option<&[Option<u32>]> {
        let root = if COMPUTE { &self.layout } else { &self.graphics_layout };
        root.as_ref()?.paged_tables.as_deref()
    }

    pub(super) fn has_tables<const COMPUTE: bool>(&self) -> bool {
        if COMPUTE {
            self.compute_args.values().any(|arg| matches!(arg, Argument::Table(_)))
        } else {
            !self.graphics_tables.is_empty()
        }
    }

    /// Why the bound pipeline's root cannot be served from the paged arena,
    /// or `None` when it can.
    pub(super) fn paged_layout_gap<const COMPUTE: bool>(&self) -> Option<&'static str> {
        let root = if COMPUTE { &self.layout } else { &self.graphics_layout };
        paged_layout_gap(root.as_ref())
    }

    pub(super) fn graphics_constants(&mut self, slot: u32, first: u32, words: &[u32]) {
        self.graphics_constants.extend((first..).zip(words).map(|(offset, &value)| ((slot, offset), value)));
    }
    pub(super) fn graphics_constant(&self, slot: u32, offset: u32) -> Option<u32> {
        self.graphics_constants.get(&(slot, offset)).copied()
    }
    /// # Safety
    ///
    /// `list` must be open for recording.
    unsafe fn apply_graphics_arguments(&self, list: &ID3D12GraphicsCommandList) {
        for (&slot, &view) in &self.graphics_buffers {
            // SAFETY: `list` is open (`# Safety`), as `apply` requires.
            unsafe {
                view.apply::<false>(list, slot);
            }
        }
        for (&(slot, offset), &value) in &self.graphics_constants {
            // SAFETY: `list` is open (`# Safety`), and the call takes values only.
            unsafe {
                list.SetGraphicsRoot32BitConstant(slot, value, offset);
            }
        }
    }

    pub(super) fn reads_image_before_buffer_store(&self) -> bool {
        matches!(
            &self.pipeline,
            Some(Pipeline::Regular(_, None, _, _, Some([1, 1, 1]), PipelineOrder::ImageBeforeBufferStore, ..))
        )
    }

    pub(super) fn compute_threads(&self) -> Option<[u32; 3]> {
        match self.pipeline.as_ref() {
            Some(Pipeline::Regular(_, _, _, _, threads, ..)) => *threads,
            _ => None,
        }
    }

    pub(super) fn reflected_table<const COMPUTE: bool>(&self) -> Option<&ComputeTable> {
        match &self.pipeline {
            Some(Pipeline::Regular(_, _, compute, raster, ..)) => {
                if COMPUTE {
                    compute.as_deref()
                } else {
                    raster.as_deref()
                }
            }
            _ => None,
        }
    }

    /// The view handles the bound pipeline can write an image through, when
    /// they are all known table descriptors resident in `heap`. `None` when
    /// the pipeline may write any texture it picks from the whole heap.
    fn written_views(
        &self,
        table: &ComputeTable,
        heap: &super::descriptors::ResourceHeap,
        bases: &[Option<D3D12_GPU_DESCRIPTOR_HANDLE>],
    ) -> Option<Vec<std::ops::Range<usize>>> {
        let Some(Pipeline::Regular(.., Some(slots), _)) = &self.pipeline else { return None };
        slots
            .iter()
            .map(|&(guest, slot)| {
                // The table is resident at its own parameter, or at an appended
                // parameter that binds the same guest table with another length.
                let host = (0..table.lengths.len()).find(|&host| {
                    let bound = table
                        .mirrors
                        .iter()
                        .find(|(mirror, _)| *mirror as usize == host)
                        .map_or(u32::try_from(host).expect("a root parameter index"), |&(_, guest)| guest);
                    bound == guest && slot < table.lengths[host] && bases.get(host).is_some_and(Option::is_some)
                })?;
                heap.table(bases[host]?.ptr, &(slot..slot + 1))
            })
            .collect()
    }

    /// The heap ranges of the table slots the bound pipeline writes images
    /// through: none for console code with no image store, the bound tables'
    /// descriptors at its slots otherwise (`image_writes::table_image_writes`).
    /// `None` when that is not known or a slot's table is not bound in `heap`;
    /// the pipeline may then write any texture it reaches.
    pub(super) fn written_slots<const COMPUTE: bool>(
        &self,
        heap: &super::descriptors::ResourceHeap,
    ) -> Option<Vec<std::ops::Range<usize>>> {
        let Some(Pipeline::Regular(.., Some(slots), _)) = &self.pipeline else { return None };
        slots
            .iter()
            .map(|&(parameter, slot)| {
                let base = if COMPUTE {
                    let Argument::Table(base) = self.compute_args.get(&parameter)? else { return None };
                    base
                } else {
                    self.graphics_tables.get(&parameter)?
                };
                heap.table(base.native?.ptr, &(slot..slot + 1))
            })
            .collect()
    }

    fn note_cbv_tables(
        heap: &super::descriptors::ResourceHeap,
        layout: Option<&RootSource>,
        mut base: impl FnMut(u32) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
        cbvs: &mut Vec<std::ops::Range<usize>>,
    ) {
        if let Some(ranges) = layout.and_then(|root| root.cbv_tables.as_deref()) {
            for (slot, offsets) in ranges {
                let Some(range) = base(*slot).and_then(|base| heap.table(base.ptr, offsets)) else {
                    super::descriptors::include_range(cbvs, heap.cpu.clone());
                    return;
                };
                super::descriptors::include_range(cbvs, range);
            }
        } else {
            super::descriptors::include_range(cbvs, heap.cpu.clone());
        }
    }

    pub(super) fn with_reflected_table<const COMPUTE: bool>(
        &self,
        table: &ComputeTable,
        guest: &super::List,
        list: &ID3D12GraphicsCommandList,
        arena: Option<&Arc<crate::device::descriptor_paging::Arena>>,
        leases: &mut crate::device::descriptor_paging::DescriptorLeases,
        heap: Option<&super::descriptors::ResourceHeap>,
        reads: &mut Vec<std::ops::Range<usize>>,
        heap_reads: &mut Vec<std::ops::Range<usize>>,
        cbvs: &mut Vec<std::ops::Range<usize>>,
        fed: &mut Vec<std::ops::Range<usize>>,
        heap_writes: &mut Option<super::heap_writes::HeapWrites>,
        resources: &crate::device::MediaResources,
        scene: Option<SceneArgs<'_>>,
        dispatch: impl FnOnce(),
    ) -> Result<()> {
        let layout = if COMPUTE { &self.layout } else { &self.graphics_layout };
        if !layout.as_ref().is_some_and(|l| l.matches(&table.original)) {
            return Err(E_INVALIDARG.into());
        }
        let mut storage = [None; 64]; // no root signature can consume more than 64 DWORDs
        let bases = storage.get_mut(..table.lengths.len()).ok_or(E_INVALIDARG)?;
        for (index, &length) in table.lengths.iter().enumerate().filter(|(_, len)| **len != 0) {
            let slot = table
                .mirrors
                .iter()
                .find(|(host, _)| *host as usize == index)
                .map_or(u32::try_from(index).expect("a root parameter index"), |&(_, guest)| guest);
            let bound = if COMPUTE {
                let Some(Argument::Table(table)) = self.compute_args.get(&slot) else {
                    return Err(E_INVALIDARG.into());
                };
                table
            } else {
                self.graphics_tables.get(&slot).ok_or(E_INVALIDARG)?
            };
            bases[index] = Some(match arena.filter(|a| a.contains(bound.logical.ptr)) {
                Some(arena) => {
                    arena.gpu_table(bound.logical.ptr, length, table.materialization_ranges(index), leases)?
                }
                None => bound.native.ok_or(E_INVALIDARG)?,
            });
        }
        let heap = heap.ok_or(E_INVALIDARG)?;
        Self::note_cbv_tables(heap, Some(&table.layout), |slot| bases.get(slot as usize).copied().flatten(), cbvs);
        // A program that picks views from the whole heap can write any
        // writable texture in it, unless every image store it has goes
        // through a known table descriptor. Then the rest of the heap is only
        // read, and only the textures at those descriptors need publishing.
        let written = self.written_views(table, heap, bases);
        // A translation with the heap write bitmap names the slots it stored
        // through: the heap is read, and only those textures are published.
        let bitmap = match table.heap_writes {
            Some(slot) => {
                let stores = table.heap_stores;
                Some((slot, super::heap_writes::HeapWrites::bind(heap_writes, list, heap, arena, resources, stores)?))
            }
            None => None,
        };
        // The program's own table views, where its tables are in this heap.
        let tables = table.accessed_views.iter().map(|(slot, range)| heap.table((*bases.get(*slot)?)?.ptr, range));
        ViewSets { reads, heap_reads, fed }.include(
            heap.cpu.clone(),
            table.index_map.is_some(),
            table.layout.direct_resources,
            bitmap.is_some(),
            written,
            tables,
        )?;
        let index_map = match table.index_map {
            Some(binding) => Some((binding.slot, heap.index_map(guest, arena.map(Arc::as_ref), resources)?)),
            None => None,
        };
        // Only paged heaps keep strides; a program that needs them cannot run on another.
        let strides = match table.heap_strides {
            Some(slot) => Some((slot, heap.stride_table(arena.ok_or(E_INVALIDARG)?, resources)?)),
            None => None,
        };
        // SAFETY: `list` is open and the root signatures are live; the other calls take values only, which is
        // all `apply_compute_args` needs.
        unsafe {
            if COMPUTE {
                // A ray-query program's scene root is the reflected root with
                // its private scene SRVs appended.
                list.SetComputeRootSignature(
                    self.split_root.as_ref().unwrap_or(scene.map_or(&table.native, |(root, ..)| &root.native)),
                );
                // Changing root signatures invalidates the native arguments. Replay
                // constants and descriptors, then substitute each reflected table.
                self.apply_compute_args(list, bases);
                if let Some((root, scenes, geometry, console)) = scene {
                    for (slot, &va) in (root.appended..).zip(scenes.iter().chain(geometry.iter().flatten())) {
                        list.SetComputeRootShaderResourceView(slot, va);
                    }
                    if let Some(bvh) = &root.bvh {
                        bvh.bind(list, root.bvh_slot());
                        if let Some(binding) = console {
                            binding.bind(list, root);
                        }
                    }
                }
                if let Some((slot, address)) = bitmap {
                    list.SetComputeRootUnorderedAccessView(slot, address);
                }
                if let Some((slot, address)) = strides {
                    list.SetComputeRootShaderResourceView(slot, address);
                    static IDENTITY: std::sync::Once = std::sync::Once::new();
                    static PAGED: std::sync::Once = std::sync::Once::new();
                    let (site, kind) = if arena.is_some() { (&PAGED, "paged") } else { (&IDENTITY, "identity") };
                    crate::diagnostics::log_once(site, || {
                        format!("bound {kind} resource descriptor stride table at compute root slot {slot}")
                    });
                }
                if let Some((slot, address)) = index_map {
                    list.SetComputeRootShaderResourceView(slot, address);
                    static IDENTITY: std::sync::Once = std::sync::Once::new();
                    static PAGED: std::sync::Once = std::sync::Once::new();
                    let (site, kind) = if arena.is_some() { (&PAGED, "paged") } else { (&IDENTITY, "identity") };
                    crate::diagnostics::log_once(site, || {
                        format!("bound {kind} resource descriptor index map at compute root slot {slot}")
                    });
                }
                dispatch();
                list.SetComputeRootSignature(self.compute.as_ref());
                self.apply_compute_args(list, &[]);
            } else {
                list.SetGraphicsRootSignature(&table.native);
                self.apply_graphics_arguments(list);
                for (&slot, bound) in &self.graphics_tables {
                    if let Some(base) = bases.get(slot as usize).copied().flatten().or(bound.native) {
                        list.SetGraphicsRootDescriptorTable(slot, base);
                    }
                }
                for &(host, guest) in &table.mirrors {
                    if let Some(bound) = self.graphics_tables.get(&guest)
                        && let Some(base) = bases.get(host as usize).copied().flatten().or(bound.native)
                    {
                        list.SetGraphicsRootDescriptorTable(host, base);
                    }
                }
                if let Some((slot, address)) = bitmap {
                    list.SetGraphicsRootUnorderedAccessView(slot, address);
                }
                if let Some((slot, address)) = strides {
                    list.SetGraphicsRootShaderResourceView(slot, address);
                    static STRIDES_IDENTITY: std::sync::Once = std::sync::Once::new();
                    static STRIDES_PAGED: std::sync::Once = std::sync::Once::new();
                    let (site, kind) =
                        if arena.is_some() { (&STRIDES_PAGED, "paged") } else { (&STRIDES_IDENTITY, "identity") };
                    crate::diagnostics::log_once(site, || {
                        format!("bound {kind} resource descriptor stride table at graphics root slot {slot}")
                    });
                }
                if let Some((slot, address)) = index_map {
                    list.SetGraphicsRootShaderResourceView(slot, address);
                    static IDENTITY: std::sync::Once = std::sync::Once::new();
                    static PAGED: std::sync::Once = std::sync::Once::new();
                    let (site, kind) = if arena.is_some() { (&PAGED, "paged") } else { (&IDENTITY, "identity") };
                    crate::diagnostics::log_once(site, || {
                        format!("bound {kind} resource descriptor index map at graphics root slot {slot}")
                    });
                }
                dispatch();
                list.SetGraphicsRootSignature(self.graphics.as_ref());
                self.apply_graphics_arguments(list);
                for (&slot, handle) in &self.graphics_tables {
                    if let Some(base) = handle.native {
                        list.SetGraphicsRootDescriptorTable(slot, base);
                    }
                }
            }
        }
        Ok(())
    }

    /// The address of the structure the title has bound where `source` says.
    fn scene_address(
        &self,
        owner: &IUnknown,
        source: SceneSource,
        arena: Option<&Arc<crate::device::descriptor_paging::Arena>>,
    ) -> Option<u64> {
        match source {
            SceneSource::RootSrv(slot) => match self.compute_args.get(&slot) {
                Some(Argument::Buffer(BufferView::Srv(address))) => Some(*address),
                _ => None,
            },
            SceneSource::Table { slot, offset } => {
                let Some(Argument::Table(table)) = self.compute_args.get(&slot) else { return None };
                let view = match arena.filter(|arena| arena.contains(table.logical.ptr)) {
                    Some(arena) => arena.view(
                        usize::try_from(table.logical.ptr).ok()?.checked_add(offset as usize * arena.guest_stride())?,
                    )?,
                    // Not a paged table: nothing is leased to read its entry.
                    None => self
                        .table_entry(
                            slot,
                            offset,
                            None,
                            &mut crate::device::descriptor_paging::DescriptorLeases::default(),
                        )
                        .ok()?,
                };
                // SAFETY: `owner` is the list's controlling guest device.
                unsafe { crate::device::blas::scene_view_address(owner, view) }
            }
        }
    }

    /// What to bind for the console walk of `root` when console-format
    /// structures are placed (`device::console_heap`): the buffer, and for a
    /// walk that declares them the block of offsets of the scenes the title
    /// has bound. A scene the title has not bound, or that is not placed, is
    /// the scene of no instance.
    pub(super) fn console_scenes(
        &self,
        guest: &super::List,
        root: &SceneRoot,
        arena: Option<&Arc<crate::device::descriptor_paging::Arena>>,
        resources: &crate::device::MediaResources,
    ) -> Option<(u64, Option<u64>)> {
        use crate::device::console_heap::{self, EMPTY_SCENE, SCENES};
        // The list holds the buffer it binds by address: a larger buffer may
        // replace it before the list has run, and the smaller one is given
        // back after a while. Without room to hold it the walk keeps its
        // empty buffer.
        let hold = |buffer: &ID3D12Resource| {
            let mut held = resources.lock().unwrap_or_else(|e| e.into_inner());
            let room = held.try_reserve(1).is_ok();
            if room {
                held.push(ID3D12Pageable::from(buffer.clone()));
            }
            room
        };
        let declares_offsets = root.bvh.as_ref()?.offsets();
        if !console_heap::enabled() {
            return None;
        }
        if !console_heap::walks(&root.program.source_hash) {
            crate::diagnostics::log_once(&root.program.first_console, || {
                format!(
                    "console walk {}: not listed in TUXBOX_CONSOLE_WALKS, it keeps its empty buffer",
                    root.program.source_hash
                )
            });
            return None;
        }
        let owner = guest.parent.as_ref()?;
        // SAFETY: `owner` is the list's controlling guest device.
        let (heap, device) = unsafe { crate::device::blas::console(owner) };
        if !declares_offsets {
            // The walk reaches its nodes from what another pass left it: an
            // address in the buffer the scenes are in.
            let nodes = heap.buffer_held().filter(|(buffer, _)| hold(buffer));
            crate::diagnostics::log_once(&root.program.first_console, || {
                format!(
                    "console walk {}: it declares no scene offsets and is given {}",
                    root.program.source_hash,
                    if nodes.is_some() { "the buffer alone" } else { "nothing yet: it keeps its empty buffer" }
                )
            });
            return nodes.map(|(_, nodes)| (nodes, None));
        }
        let mut offsets = [EMPTY_SCENE; SCENES];
        let mut found = Vec::with_capacity(root.console.len());
        for (index, source) in root.console.iter().enumerate().take(SCENES) {
            let address = source.and_then(|source| self.scene_address(owner, source, arena));
            // A place in the buffer is an offset of 32 bits.
            let at = address.and_then(|address| heap.scene_at(address)).and_then(|at| u32::try_from(at).ok());
            if let Some(at) = at {
                offsets[index] = at;
            }
            found.push((*source, address, at));
        }
        let bound = heap.bind(device, offsets).filter(|(buffer, ..)| hold(buffer));
        crate::diagnostics::log_once(&root.program.first_console, || {
            let mut text = format!("console walk {}: {} scenes", root.program.source_hash, found.len());
            for (index, (source, address, at)) in found.iter().enumerate() {
                text += &match (source, address, at) {
                    (None, ..) => format!("; scene {index} is not in the title's root"),
                    (Some(source), None, _) => format!("; scene {index} at {source:?} names no structure"),
                    (Some(_), Some(address), None) => {
                        format!("; scene {index} is the title's {address:#x}, which is not placed")
                    }
                    (Some(_), Some(address), Some(at)) => {
                        format!("; scene {index} is the title's {address:#x}, at offset {at:#x}")
                    }
                };
            }
            if bound.is_none() {
                text += "; nothing is placed yet, the walk keeps its empty buffer";
            }
            text
        });
        bound.map(|(_, nodes, offsets)| (nodes, Some(offsets)))
    }

    pub(super) fn scene_root(&self) -> Option<&SceneRoot> {
        match self.pipeline.as_ref() {
            Some(Pipeline::Regular(_, root, ..)) => root.as_ref(),
            _ => None,
        }
    }

    pub(super) fn scene_resource(
        &self,
        list: &super::List,
        arena: Option<&Arc<crate::device::descriptor_paging::Arena>>,
        leases: &mut crate::device::descriptor_paging::DescriptorLeases,
    ) -> Result<SceneCheck> {
        let scene = self.scene_root().ok_or(E_INVALIDARG)?;
        if !self.layout.as_ref().is_some_and(|layout| layout.matches(&scene.original)) {
            return Err(E_INVALIDARG.into());
        }
        let owner = list.parent.as_ref().ok_or(E_INVALIDARG)?;
        let mut locations = Vec::with_capacity(scene.sources.len());
        let mut scenes = Vec::with_capacity(scene.sources.len());
        for source in scene.sources.iter() {
            let location = match *source {
                SceneSource::Table { slot, offset } => {
                    SceneLocation::Table(self.table_entry(slot, offset, arena, leases)?)
                }
                SceneSource::RootSrv(slot) => {
                    let Some(Argument::Buffer(BufferView::Srv(address))) = self.compute_args.get(&slot) else {
                        return Err(E_INVALIDARG.into());
                    };
                    SceneLocation::Address(*address)
                }
            };
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            let view = unsafe { location.resolve(owner)? };
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            scenes.push(unsafe { view.resolve(owner)? });
            locations.push((location, view));
        }
        let geometry = match (scene.program.triangle_geometry, scenes.as_slice()) {
            (false, _) => None,
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            (true, [only]) => Some(unsafe { crate::device::blas::inline_geometry(owner, only.1)? }),
            (true, _) => return Err(E_INVALIDARG.into()),
        };
        Ok(SceneCheck { locations, scenes, geometry })
    }

    /// Without corroborated shader metadata, consume the declared spans.
    /// Reflected consumers instead materialize their exact footprint.
    pub(super) fn refresh_tables<const COMPUTE: bool>(
        &mut self,
        host: &ID3D12GraphicsCommandList,
        arena: Option<&Arc<crate::device::descriptor_paging::Arena>>,
        leases: &mut crate::device::descriptor_paging::DescriptorLeases,
    ) -> Result<()> {
        let Some(arena) = arena else {
            return Ok(());
        };
        let root = if COMPUTE { self.layout.clone() } else { self.graphics_layout.clone() };
        let Some(root) = root else {
            return Ok(());
        };
        let Some(lengths) = root.paged_tables.as_ref() else {
            return Ok(());
        };
        for (slot, length) in (0u32..).zip(lengths.iter()) {
            let Some(length) = length else {
                continue;
            };
            let bound = if COMPUTE {
                match self.compute_args.get_mut(&slot) {
                    Some(Argument::Table(bound)) => Some(bound),
                    _ => None,
                }
            } else {
                self.graphics_tables.get_mut(&slot)
            };
            if let Some(bound) = bound.filter(|bound| arena.contains(bound.logical.ptr)) {
                let base = arena.gpu_table(bound.logical.ptr, *length, root.inline_ranges(slot as usize), leases)?;
                bound.native = Some(base);
                // SAFETY: `host` is open, and the call takes values only.
                unsafe {
                    if COMPUTE {
                        host.SetComputeRootDescriptorTable(slot, base);
                    } else {
                        host.SetGraphicsRootDescriptorTable(slot, base);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn raster_inputs(
        &self,
        heap: Option<&super::descriptors::ResourceHeap>,
        arena: Option<&crate::device::descriptor_paging::Arena>,
        display: bool,
    ) -> String {
        use crate::diagnostics::display;
        if !display::trace_views() {
            return String::new();
        }
        let mut views = Vec::new();
        let mut describe = |slot: u32, offsets: &std::ops::Range<u32>| {
            let Some(heap) = heap else {
                return;
            };
            let Some(base) = self.graphics_tables.get(&slot) else {
                return;
            };
            let native = match arena.filter(|arena| arena.contains(base.logical.ptr)) {
                Some(arena) => {
                    let length = self
                        .reflected_table::<false>()
                        .and_then(|table| table.lengths.get(slot as usize).copied())
                        .or_else(|| self.paged_layout::<false>()?.get(slot as usize).copied().flatten());
                    let Some(handle) = length.and_then(|length| arena.resident_gpu(base.logical.ptr, length)) else {
                        return;
                    };
                    handle
                }
                None => {
                    let Some(base) = base.native else {
                        return;
                    };
                    base
                }
            };
            if let Some(cpu) = heap.table(native.ptr, offsets) {
                views.extend(display::texture_views(cpu, heap.table_stride()).into_iter().map(|view| (slot, view)));
            }
        };
        if let Some(table) = self.reflected_table::<false>() {
            for (slot, offsets) in &table.accessed_views {
                describe(u32::try_from(*slot).expect("a root parameter index"), offsets);
            }
        } else if let Some(ranges) = self.graphics_layout.as_ref().and_then(|layout| layout.placed_tables.as_ref()) {
            for (slot, offsets) in ranges.iter() {
                describe(*slot, offsets);
            }
        }
        format!(" display={display} texture views {views:?}")
    }

    pub(super) fn sample_tables<const COMPUTE: bool>(
        &self,
        heap: &super::descriptors::ResourceHeap,
        sampled: &mut Vec<std::ops::Range<usize>>,
        cbvs: &mut Vec<std::ops::Range<usize>>,
    ) -> Option<()> {
        let layout = if COMPUTE { self.layout.as_ref() } else { self.graphics_layout.as_ref() };
        let base = |slot| {
            if COMPUTE {
                let Argument::Table(bound) = self.compute_args.get(&slot)? else { return None };
                bound.native
            } else {
                self.graphics_tables.get(&slot)?.native
            }
        };
        Self::note_cbv_tables(heap, layout, base, cbvs);
        for (slot, range) in layout?.placed_tables.as_ref()?.iter() {
            super::descriptors::include_range(sampled, heap.table(base(*slot)?.ptr, range)?);
        }
        Some(())
    }

    fn table_entry(
        &self,
        slot: u32,
        table_offset: u32,
        arena: Option<&Arc<crate::device::descriptor_paging::Arena>>,
        leases: &mut crate::device::descriptor_paging::DescriptorLeases,
    ) -> Result<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let Some(Argument::Table(base)) = self.compute_args.get(&slot) else {
            return Err(E_INVALIDARG.into());
        };
        // Inline scenes are resolved before the reflected dispatch tables.
        // Consume only the actual scene descriptor, not the root's unused tail.
        let base = match arena.filter(|arena| arena.contains(base.logical.ptr)) {
            Some(arena) => {
                let length = table_offset.checked_add(1).ok_or(E_INVALIDARG)?;
                arena.gpu_table(base.logical.ptr, length, &[table_offset..length], leases)?
            }
            None => base.native.ok_or(E_INVALIDARG)?,
        };
        let heap = self
            .heaps
            .iter()
            .flatten()
            // SAFETY: `heap` is a live descriptor heap; `GetDesc` only reads it.
            .find(|heap| unsafe { heap.GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV })
            .ok_or(E_INVALIDARG)?;
        let mut native = None::<ID3D12Device>;
        // SAFETY: `heap` is live, and `native` a local `Option` the call fills.
        unsafe { heap.GetDevice(&mut native)? };
        // SAFETY: the device is live; the call only reads a constant.
        let stride = u64::from(unsafe {
            native.ok_or(E_INVALIDARG)?.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        });
        // SAFETY: `heap` is live; the call only reads its start.
        let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let offset = base.ptr.checked_sub(start).ok_or(E_INVALIDARG)?;
        if stride == 0 || !offset.is_multiple_of(stride) {
            return Err(E_INVALIDARG.into());
        }
        let slot = (offset / stride).checked_add(u64::from(table_offset)).ok_or(E_INVALIDARG)?;
        // SAFETY: `heap` is live; `GetDesc` only reads it.
        if slot >= u64::from(unsafe { heap.GetDesc().NumDescriptors }) {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: `heap` is live; the call only reads its start.
        let cpu_start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let offset = slot.checked_mul(stride).and_then(|n| usize::try_from(n).ok()).ok_or(E_INVALIDARG)?;
        let ptr = cpu_start.ptr.checked_add(offset).ok_or(E_INVALIDARG)?;
        Ok(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
    }

    pub(super) fn sampler_root(&self) -> Option<&ID3D12RootSignature> {
        match self.pipeline.as_ref() {
            Some(Pipeline::Regular(.., root, _, _)) => root.as_ref(),
            _ => None,
        }
    }

    /// The bound pipeline and how it splits a dispatch, when it can.
    pub(super) fn group_base(&self) -> Option<(ID3D12PipelineState, Arc<GroupBase>)> {
        match self.pipeline.as_ref() {
            Some(Pipeline::Regular(pso, .., Some(base))) => Some((pso.clone(), base.clone())),
            _ => None,
        }
    }

    /// Dispatch under a pipeline root that extends the bound guest root with
    /// static samplers only, then restore the guest root.
    ///
    /// # Safety
    ///
    /// `host` must be open for recording.
    pub(super) unsafe fn dispatch_with_root(
        &self,
        host: &ID3D12GraphicsCommandList,
        root: &ID3D12RootSignature,
        dispatch: impl FnOnce(),
    ) {
        // SAFETY: `host` is open (`# Safety`) and the root signature live; the other calls take values only.
        unsafe {
            host.SetComputeRootSignature(self.split_root.as_ref().unwrap_or(root));
            self.apply_compute_args(host, &[]);
            dispatch();
            host.SetComputeRootSignature(self.compute.as_ref());
            self.apply_compute_args(host, &[]);
        }
    }

    /// # Safety
    ///
    /// `host` must be open for recording.
    pub(super) unsafe fn dispatch_scene(
        &self,
        host: &ID3D12GraphicsCommandList,
        root: &SceneRoot,
        scenes: &[u64],
        geometry: Option<[u64; 2]>,
        console: Option<ConsoleBinding>,
        dispatch: impl FnOnce(),
    ) {
        // SAFETY: `host` is open (`# Safety`) and the root signature live; the other calls take values only.
        unsafe {
            host.SetComputeRootSignature(&root.native);
            self.apply_compute_args(host, &[]);
            // Private root SRVs follow the title's parameters: scenes in
            // register order, then the geometry tables of a single scene.
            for (slot, &va) in (root.appended..).zip(scenes.iter().chain(geometry.iter().flatten())) {
                host.SetComputeRootShaderResourceView(slot, va);
            }
            if let Some(bvh) = &root.bvh {
                bvh.bind(host, root.bvh_slot());
            }
            if let Some(binding) = console {
                binding.bind(host, root);
            }
            dispatch();
            host.SetComputeRootSignature(self.compute.as_ref());
            self.apply_compute_args(host, &[]);
        }
    }

    /// # Safety
    ///
    /// `host` must be open for recording.
    pub(super) unsafe fn replay(&self, active: &super::recording::ActiveList, include_graphics: bool) -> Result<()> {
        let host = &active.native;
        // SAFETY: `host` is the active open list, and the heaps and root signatures it sets are live objects
        // this list holds; the other calls take values only.
        unsafe {
            if !self.heaps.is_empty() {
                host.SetDescriptorHeaps(&self.heaps);
            }
            if let Some(compute) = &self.compute {
                host.SetComputeRootSignature(compute);
                self.apply_compute_args(host, &[]);
            }
            if include_graphics && let Some(graphics) = &self.graphics {
                host.SetGraphicsRootSignature(graphics);
                self.apply_graphics_arguments(host);
                for (&slot, &base) in &self.graphics_tables {
                    if let Some(base) = base.native {
                        host.SetGraphicsRootDescriptorTable(slot, base);
                    }
                }
            }
            match self.pipeline.as_ref() {
                Some(Pipeline::Regular(pso, ..)) => host.SetPipelineState(pso),
                Some(Pipeline::Ray(pso)) => {
                    let rt = active.raytracing().ok_or(windows::Win32::Foundation::E_NOINTERFACE)?;
                    rt.SetPipelineState1(pso);
                }
                None => {}
            }
        }
        Ok(())
    }

    /// # Safety
    ///
    /// `host` must be open for recording.
    pub(super) unsafe fn restore(&self, host: &ID3D12GraphicsCommandList4) {
        // SAFETY: `host` is open (`# Safety`), and the heaps and root signatures it sets are live objects
        // this list holds.
        unsafe {
            host.SetDescriptorHeaps(&self.heaps);
            host.SetComputeRootSignature(self.compute.as_ref());
            self.apply_compute_args(host, &[]);
            for (&slot, &base) in &self.graphics_tables {
                if let Some(base) = base.native {
                    host.SetGraphicsRootDescriptorTable(slot, base);
                }
            }
            match self.pipeline.as_ref() {
                Some(Pipeline::Regular(pso, ..)) => host.SetPipelineState(pso),
                Some(Pipeline::Ray(pso)) => host.SetPipelineState1(pso),
                None => {}
            }
        }
    }
}

/// The three ways a root falls outside descriptor paging. They need
/// different fixes, so the skip log names which one it was.
pub(super) fn paged_layout_gap(root: Option<&RootSource>) -> Option<&'static str> {
    match root {
        None => Some("no root signature was recorded for the pipeline"),
        Some(root) if root.direct_resources => Some("its root indexes the resource heap directly"),
        Some(root) if root.paged_tables.is_none() => Some("its root signature could not be parsed"),
        Some(_) => None,
    }
}

#[cfg(test)]
#[path = "../tests/commands/compute_bindings.rs"]
mod tests;
