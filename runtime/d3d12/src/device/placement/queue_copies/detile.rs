//! Move a whole mip between Xbox page order and its linear footprint in one
//! dispatch. A swizzled mip breaks into thousands of element-sized runs, and
//! one copy command per run costs the GPU far more than the bytes it moves.
use super::*;
use crate::device::charges::Category;
use core::{ffi::c_void, slice};
use std::collections::HashMap;
use std::sync::LazyLock;
use windows::Win32::Foundation::{CloseHandle, FreeLibrary};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{s, w};

/// One thread copies at most this many bytes of a run.
const CHUNK: u64 = 64;
/// Fewer runs than this stay as copy commands.
const MIN_RUNS: usize = 256;
/// Bytes of run tables kept for reuse before the cache starts over.
const BUDGET: u64 = 128 << 20;
const GROUP: u32 = 64;

/// A mip's runs as (page-order offset, footprint offset, bytes) word triples,
/// both offsets relative to the mip's first byte. `None` when a run is not
/// whole 32-bit words.
pub(super) fn table(runs: &[Run]) -> Option<Vec<u32>> {
    let mut words = Vec::with_capacity(runs.len() * 3);
    for run in runs {
        if (run.tiled | run.linear | run.bytes) % 4 != 0 {
            return None;
        }
        let mut done = 0;
        while done < run.bytes {
            let bytes = CHUNK.min(run.bytes - done);
            words.extend([run.tiled + done, run.linear + done, bytes].map(|value| u32::try_from(value).ok()));
            done += bytes;
        }
    }
    words.into_iter().collect()
}

pub(super) struct Table {
    buffer: ID3D12Resource,
    count: u32,
    /// The bytes the kernel's runs cover in page order, sorted and merged,
    /// relative to its page base: exactly what a scatter writes in the
    /// pages. Empty unless scatters stage through card memory (`staged`).
    pub(super) written: Vec<Range<u64>>,
    /// `Some` for a separable table: the mip's offset in its plane, and the
    /// kernel's `low`, `columns`, `runBytes` and `rowBytes`.
    separable: Option<(u64, [u32; 4])>,
}

/// `ranges` sorted, with touching and overlapping ones joined.
pub(super) fn merged(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.retain(|range| !range.is_empty());
    ranges.sort_unstable_by_key(|range| range.start);
    let mut out: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match out.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => out.push(range),
        }
    }
    out
}

/// The page-order bytes a run table covers, relative to the mip's first byte.
pub(super) fn written_by_runs(runs: &[Run]) -> Vec<Range<u64>> {
    merged(runs.iter().map(|run| run.tiled..run.tiled + run.bytes).collect())
}

/// The page-order bytes a separable table covers, relative to its page base,
/// computed in 32 bits as the kernel computes them: `words` holds the column
/// terms then the row terms; `shape` is `[low, columns, runBytes, rowBytes]`.
pub(super) fn written_separable(words: &[u32], [low, columns, run_bytes, row_bytes]: [u32; 4]) -> Vec<Range<u64>> {
    let Some((cols, rows)) = words.split_at_checked(columns as usize) else { return Vec::new() };
    let mut ranges = Vec::with_capacity(cols.len() * rows.len());
    for &r in rows {
        for (q, &c) in (0u32..).zip(cols) {
            let page = (c & !low).wrapping_add(r & !low).wrapping_add((c ^ r) & low);
            let bytes = run_bytes.min(row_bytes.wrapping_sub(q.wrapping_mul(run_bytes)));
            ranges.push(u64::from(page)..u64::from(page) + u64::from(bytes));
        }
    }
    merged(ranges)
}

/// A mip's column and row terms as kernel words, with the kernel constants.
/// `None` when the formula does not hold in whole 32-bit words.
pub(super) fn separable(terms: &tuxbox_xg_layout::Terms<'_>, run: u32) -> Option<(Vec<u32>, u64, [u32; 4])> {
    let run_bytes = run.checked_mul(terms.element)?;
    let row_bytes = terms.width.checked_mul(terms.element)?;
    let whole = |value: u64| value.is_multiple_of(4);
    if !(whole(terms.base) && whole(run_bytes.into()) && whole(row_bytes.into())) {
        return None;
    }
    let words: Vec<u32> = terms
        .columns
        .iter()
        .chain(terms.rows)
        .map(|&term| u32::try_from(term).ok().filter(|_| whole(term)))
        .collect::<Option<_>>()?;
    let low = u32::try_from(terms.low).ok()?;
    let columns = u32::try_from(terms.columns.len()).ok()?;
    Some((words, terms.base, [low, columns, run_bytes, row_bytes]))
}

#[derive(Clone)]
pub(super) struct Kernel {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

struct Cache {
    device: usize,
    /// Whether scatters stage through card memory on this device (`staged`).
    staged: bool,
    kernel: Option<Option<Kernel>>,
    tables: HashMap<super::super::addresses::Key, Option<Arc<Table>>>,
    bytes: u64,
    uploads: Option<(ID3D12CommandQueue, ID3D12Fence, u64)>,
}

static CACHE: LazyLock<Mutex<Option<Cache>>> = LazyLock::new(|| Mutex::new(None));

/// The kernel and the mip's run table, built at the mip shape's first use.
/// `None` when copy commands should move this mip.
pub(super) fn prepare(
    device: &ID3D12Device,
    texture: &Texture,
    level: usize,
    collect: impl FnOnce() -> Result<Vec<Run>>,
) -> Result<Option<(Kernel, Arc<Table>)>> {
    let Some(key) = texture.shape_key(level) else { return Ok(None) };
    let mut cache = lock(&CACHE);
    let id = device.as_raw().addr();
    if cache.as_ref().is_none_or(|cache| cache.device != id) {
        let staged = !crate::device::host_profile::unified_memory(device);
        *cache = Some(Cache { device: id, staged, kernel: None, tables: HashMap::new(), bytes: 0, uploads: None });
    }
    let cache = cache.as_mut().expect("cache made above");
    if cache.kernel.is_none() {
        let kernel = Kernel::new(device);
        if let Err(error) = &kernel {
            crate::diagnostics::log(&format!("queue texture detile kernel unavailable: {error}"));
        }
        cache.kernel = Some(kernel.ok());
    }
    let Some(Some(kernel)) = cache.kernel.clone() else { return Ok(None) };
    if let Some(table) = cache.tables.get(&key) {
        return Ok(table.clone().map(|table| (kernel, table)));
    }
    let separable = texture.addresses(level).and_then(|table| {
        let terms = table.terms();
        let runs = terms.columns.len() * terms.rows.len();
        (runs >= MIN_RUNS).then(|| separable(&terms, table.run())).flatten()
    });
    let staged = cache.staged;
    let table = if let Some((words, base, shape)) = separable {
        let rows = u32::try_from(words.len()).map_err(|_| E_INVALIDARG)? - shape[1];
        let count = shape[1].checked_mul(rows).ok_or(E_INVALIDARG)?;
        let written = if staged { written_separable(&words, shape) } else { Vec::new() };
        Some(Table { count, separable: Some((base, shape)), written, ..cache.upload(device, &words)? })
    } else {
        let runs = collect()?;
        let words = (runs.len() >= MIN_RUNS).then(|| table(&runs)).flatten();
        let written = || if staged { written_by_runs(&runs) } else { Vec::new() };
        words
            .map(|words| cache.upload(device, &words).map(|table| Table { written: written(), ..table }))
            .transpose()?
    }
    .map(Arc::new);
    if cache.bytes > BUDGET {
        cache.tables.clear();
        cache.bytes = 0;
    }
    cache.tables.insert(key, table.clone());
    Ok(table.map(|table| (kernel, table)))
}

impl Cache {
    /// Tables are rare and small: copy each once into card memory and wait.
    fn upload(&mut self, device: &ID3D12Device, words: &[u32]) -> Result<Table> {
        let bytes = u64::try_from(words.len() * 4).map_err(|_| E_INVALIDARG)?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let staging = committed(
            device,
            Category::TextureUpload,
            D3D12_HEAP_TYPE_UPLOAD,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )?;
        let mut mapped = core::ptr::null_mut();
        // SAFETY: `staging` is a live upload buffer of `bytes` bytes; mapping subresource 0 writes only the
        // CPU address, and the copy stays inside it.
        unsafe {
            staging.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))?;
            core::ptr::copy_nonoverlapping(words.as_ptr(), mapped.cast::<u32>(), words.len());
            staging.Unmap(0, None);
        }
        let buffer = charged_buffer(device, Category::TextureUpload, &desc)?;
        if self.uploads.is_none() {
            let queue_desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() };
            // SAFETY: `device` is live, and the description is a local.
            let queue = unsafe { device.CreateCommandQueue(&queue_desc)? };
            // SAFETY: `device` is live, and the call takes values only.
            let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            self.uploads = Some((queue, fence, 0));
        }
        let (queue, fence, value) = self.uploads.as_mut().expect("queue made above");
        let (_allocator, list) = writeback::recording(device, D3D12_COMMAND_LIST_TYPE_COPY)?;
        *value += 1;
        // SAFETY: both buffers are live and `bytes` long; the list is ours, closed once, and the wait below
        // keeps the allocator, list and staging alive until the copy completes.
        unsafe {
            list.CopyBufferRegion(&buffer, 0, &staging, 0, bytes);
            list.Close()?;
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            queue.Signal(&*fence, *value)?;
            if fence.GetCompletedValue() < *value {
                let event = CreateEventW(None, false, false, None)?;
                let set = fence.SetEventOnCompletion(*value, event);
                if set.is_ok() {
                    WaitForSingleObject(event, INFINITE);
                }
                let _ = CloseHandle(event);
                set?;
            }
        }
        self.bytes += bytes;
        let count = u32::try_from(words.len() / 3).map_err(|_| E_INVALIDARG)?;
        Ok(Table { buffer, count, written: Vec::new(), separable: None })
    }
}

/// Record one mip's move. `gather` reads the texture's `pages`, where its
/// plane starts at `plane` and this mip at `mip`, into `footprint` at its
/// offset, with rows `pitch` bytes apart; otherwise the reverse.
pub(super) fn record(
    list: &ID3D12GraphicsCommandList,
    (kernel, table): &(Kernel, Arc<Table>),
    (pages, plane, mip): (&ID3D12Resource, u64, u64),
    (footprint, offset, pitch): (&ID3D12Resource, u64, u32),
    gather: bool,
) -> Result<()> {
    let base = word(page_base(table, plane, mip)?)?;
    dispatch(list, (kernel, table), base, (footprint, word(offset)?, pitch), pages, gather)
}

fn word(offset: u64) -> Result<u32> {
    u32::try_from(offset).map_err(|_| E_INVALIDARG.into())
}

/// Where the kernel's page offsets start in the pages: the mip's offset, or
/// for a separable table its plane's offset plus the table's base.
pub(super) fn page_base(table: &Table, plane: u64, mip: u64) -> Result<u64> {
    match table.separable {
        Some((base, _)) => plane.checked_add(base).ok_or_else(|| E_INVALIDARG.into()),
        None => Ok(mip),
    }
}

/// A scatter whose kernel writes `staging` instead of the pages, each word
/// at its page-order offset from the page base (`Table::written` says which
/// bytes); the caller copies those bytes into the pages.
pub(super) fn record_staged(
    list: &ID3D12GraphicsCommandList,
    (kernel, table): &(Kernel, Arc<Table>),
    staging: &ID3D12Resource,
    (footprint, offset, pitch): (&ID3D12Resource, u64, u32),
) -> Result<()> {
    dispatch(list, (kernel, table), 0, (footprint, word(offset)?, pitch), staging, false)
}

fn dispatch(
    list: &ID3D12GraphicsCommandList,
    (kernel, table): (&Kernel, &Table),
    page_base: u32,
    (footprint, offset, pitch): (&ID3D12Resource, u32, u32),
    pages: &ID3D12Resource,
    gather: bool,
) -> Result<()> {
    let groups = table.count.div_ceil(GROUP);
    let x = groups.min(65_535);
    let y = groups.div_ceil(x.max(1));
    let shape = table.separable.map_or([0; 4], |(_, shape)| shape);
    let constants = [
        table.count,
        x,
        page_base,
        offset,
        u32::from(gather),
        u32::from(table.separable.is_some()),
        shape[0],
        shape[1],
        shape[2],
        shape[3],
        pitch,
    ];
    let (source, target) = if gather { (pages, footprint) } else { (footprint, pages) };
    // SAFETY: the list is an open compute-capable recording; the root signature matches the pipeline, the
    // constants are a local array, and every resource stays alive with the recording's holds.
    unsafe {
        list.SetComputeRootSignature(&kernel.root);
        list.SetPipelineState(&kernel.pipeline);
        list.SetComputeRoot32BitConstants(0, 11, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, table.buffer.GetGPUVirtualAddress());
        list.SetComputeRootShaderResourceView(2, source.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(3, target.GetGPUVirtualAddress());
        let kind = if gather { "texture gather" } else { "texture scatter" };
        crate::diagnostics::gpu_trace::around(list, list.as_raw().addr(), kind, None, || list.Dispatch(x, y, 1));
    }
    Ok(())
}

fn shader() -> Result<Vec<u8>> {
    type Compile = unsafe extern "system" fn(
        *const c_void,
        usize,
        *const u8,
        *const c_void,
        *const c_void,
        *const u8,
        *const u8,
        u32,
        u32,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HRESULT;
    let library =
        // SAFETY: a NUL-terminated literal, loaded from System32; the library is freed below, after its last
        // use.
        unsafe { LoadLibraryExW(w!("d3dcompiler_47.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)? };
    // SAFETY: the library exports `D3DCompile` with the `Compile` signature; the source is passed with its
    // length, the names are NUL-terminated literals, and the blob is read within its size while it is alive.
    let result = (|| unsafe {
        let entry = GetProcAddress(library, s!("D3DCompile")).ok_or(E_NOTIMPL)?;
        let compile: Compile = core::mem::transmute(entry);
        let text = include_bytes!("detile.hlsl");
        let mut raw = core::ptr::null_mut();
        compile(
            text.as_ptr().cast(),
            text.len(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            s!("main").as_ptr(),
            s!("cs_5_0").as_ptr(),
            0,
            0,
            &mut raw,
            core::ptr::null_mut(),
        )
        .ok()?;
        let blob = ID3DBlob::from_raw(raw);
        Ok(slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec())
    })();
    // SAFETY: `library` was loaded above, and nothing from it is used after.
    let _ = unsafe { FreeLibrary(library) };
    result
}

impl Kernel {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let view = |kind, register| D3D12_ROOT_PARAMETER {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: register, RegisterSpace: 0 },
            },
            ..Default::default()
        };
        let args = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { Num32BitValues: 11, ..Default::default() },
                },
                ..Default::default()
            },
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let rs = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: u32::try_from(args.len()).expect("a few root parameters"),
            pParameters: args.as_ptr(),
            ..Default::default()
        };
        let mut blob = None;
        // SAFETY: `rs` is a local description whose parameters outlive the call, and `blob` a local the call
        // fills.
        unsafe {
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        }
        let blob = blob.ok_or(E_NOTIMPL)?;
        // SAFETY: `device` is live, and the call reads the serialized blob, alive here.
        let root: ID3D12RootSignature = unsafe {
            device
                .CreateRootSignature(0, slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()))?
        };
        let shader = shader()?;
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
            ..Default::default()
        };
        // SAFETY: `desc` is a local whose shader bytes and root signature outlive the call.
        let pipeline = unsafe { device.CreateComputePipelineState(&desc) };
        // SAFETY: the descriptor's cloned root signature is dropped once, after creation.
        unsafe {
            ManuallyDrop::drop(&mut desc.pRootSignature);
        }
        Ok(Self { root, pipeline: pipeline? })
    }
}
