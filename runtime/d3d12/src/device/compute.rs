//! Wrapped root signatures and the Xbox extended compute pipeline factory.
use super::{Device, Out, identity, wrap_pageable};
use crate::proxy::{Proxy, Slots, allocate, check_output, child_slots, unwrap};
use core::{ffi::c_void, mem::ManuallyDrop, slice};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, Interface};

pub(crate) use super::compute_scene::{RootSource, SceneRoot, SceneSource};
pub(crate) use super::compute_split::{DispatchViews, GroupBase};
pub(crate) use super::compute_table::ComputeTable;

static ROOT: Slots<8> = child_slots::<ID3D12RootSignature, RootSource, 8>();
pub(crate) type Root = Proxy<ID3D12RootSignature, RootSource>;
pub(crate) type Pipeline = Proxy<ID3D12PipelineState, PipelineData>;
// Inline console SetPipelineState copies 32 bytes starting at +0x10 from
// this object to the guest command list. Desktop command lists use slot 25
// with an empty packet buffer, so no Xbox command packets are advertised.
#[repr(C)]
#[derive(Default)]
pub(crate) struct PipelineData {
    reserved: usize,
    packets: [u8; 32],
    pub(crate) stencil_slot: Option<u32>,
    pub(crate) multiple_raster_views: bool,
    pub(crate) draw_trace: Option<std::sync::Arc<crate::diagnostics::RasterDraw>>,
    pub(crate) scene_root: Option<SceneRoot>,
    pub(crate) reflected: Option<std::sync::Arc<ComputeTable>>,
    pub(crate) raster_table: Option<std::sync::Arc<ComputeTable>>,
    pub(crate) null_usage: Option<std::sync::Arc<crate::diagnostics::null_usage::Tag>>,
    /// The pipeline's name in the GPU fault trace (see `diagnostics::gpu_trace`).
    pub(crate) trace_name: Option<std::sync::Arc<str>>,
    /// A graphics pipeline using a shader named in `TUXBOX_SKIP_SHADERS`:
    /// its draws are not recorded (see `fallback::skipped_stage`).
    pub(crate) skip_draws: bool,
    /// The compiled shader reads images before storing to raw buffers in one invocation.
    pub(crate) reads_image_before_buffer_store: bool,
    pub(crate) compute_threads: Option<[u32; 3]>,
    /// The guest root with the literal samplers the program needs and the root
    /// leaves out; set around each dispatch (see `compute_table::sampler_root`).
    pub(crate) sampler_root: Option<ID3D12RootSignature>,
    /// The table descriptors (root parameter, slot) the pipeline's stages can
    /// write an image through, when every stage is console code whose image
    /// stores all trace to such descriptors. `None` when that is not known:
    /// the pipeline may then write any texture it can reach.
    pub(crate) image_writes: Option<std::sync::Arc<[tuxbox_dxbc::image_writes::TableSlot]>>,
    /// Every stage is console code with no memory store or atomic
    /// (`tuxbox_dxbc::memory_writes`): its draws and dispatches write no
    /// buffer, so they need not count as writing every imported one.
    pub(crate) writes_no_memory: bool,
    /// How a translated program runs a dispatch over 65,535 groups in a dimension.
    pub(crate) group_base: Option<std::sync::Arc<super::compute_split::GroupBase>>,
    /// Set on a stand-in whose real compile is still running (see `late_pipeline`).
    pub(crate) late: Option<Box<super::late_pipeline::Late>>,
    /// Set on a released pipeline, rebuilt at its first bind (see `deferred`).
    pub(crate) lazy: Option<Box<super::deferred::Lazy>>,
}

const _: () = assert!(
    core::mem::offset_of!(Proxy<ID3D12PipelineState, PipelineData>, state)
        + core::mem::offset_of!(PipelineData, packets)
        == 0x10
);
// GetInformationX is slot 11. Two methods follow it. A shorter table would
// read off the end, so those calls fail closed.
pub(super) static PIPELINE: Slots<14> = {
    let mut slots = child_slots::<ID3D12PipelineState, PipelineData, 14>();
    slots[11] = crate::slot!(scratch_info);
    slots
};

// FidelityFX queries a blob for the console pipeline's scratch size. Desktop
// pipelines manage their own scratch. The caller skips the blob on failure.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn scratch_info(
    _this: &Proxy<ID3D12PipelineState, PipelineData>,
    _arg1: usize,
    _arg2: usize,
    blob: Out,
) -> HRESULT {
    if blob.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller provided storage for one COM interface pointer.
    unsafe { blob.write(core::ptr::null_mut()) };
    E_NOTIMPL
}

/// Translate with the same descriptor layout that will be bound at dispatch.
pub(super) fn reflected_translation(
    device: &ID3D12Device,
    bytes: &[u8],
    node_mask: u32,
    table: &mut std::sync::Arc<ComputeTable>,
) -> Option<super::shader_cache::ComputeTranslation> {
    use super::compute_table::{Program, TableLayout};
    let root = table.layout.payload();
    if let Some(code) = super::shader_cache::compute_with_root(bytes, root) {
        return Some(code);
    }
    // Without the index map a root-independent translation can still fit.
    if table.index_map.is_none()
        && let Some(code) = super::shader_cache::prepared_compute(bytes)
    {
        return Some(code);
    }
    if !super::shader_cache::refused_for_heap_strides(bytes, root) {
        return None;
    }
    let TableLayout::Reflected(strided) =
        super::compute_table::reflected_with_strides(device, &table.original, Program::Compute(bytes), node_mask)
            .ok()?
    else {
        return None;
    };
    let code = super::shader_cache::compute_with_root(bytes, strided.layout.payload())?;
    *table = strided;
    static FIRST: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST, || "translated a compute shader with the heap stride table".to_string());
    Some(code)
}

fn report_reflected_table(table: &ComputeTable) {
    static FIRST: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST, || {
        format!(
            "created compute pipeline with {} reflected FSSM descriptor slots",
            table.lengths.iter().map(|&v| u64::from(v)).sum::<u64>()
        )
    });
}

/// Choose the table and optional replacement bytecode for a compute-only stream.
pub(super) fn stream_table(
    device: &ID3D12Device,
    root: &RootSource,
    native: &ID3D12RootSignature,
    code: &[u8],
    prepared: bool,
    node_mask: u32,
) -> windows::core::Result<Option<(std::sync::Arc<ComputeTable>, Option<Vec<u8>>)>> {
    use super::compute_table::{Program, TableLayout, reflected};
    match reflected(device, root, Program::Compute(code), node_mask)? {
        TableLayout::Original(table) if prepared => {
            let table = table.with_root(native.clone(), root);
            report_reflected_table(&table);
            Ok(Some((table, None)))
        }
        TableLayout::Reflected(mut table) => {
            let translated = reflected_translation(device, code, node_mask, &mut table);
            Ok(translated.map(|t| (table, Some(t.code))))
        }
        TableLayout::Unsupported | TableLayout::Original(_) => Ok(None),
    }
}

// A null root signature is valid for a shader with an embedded signature.
// The caller keeps every non-null guest object alive for the returned borrow.
/// # Safety
///
/// `guest` must be null or a live guest COM object, and `device` the guest device that would own it.
pub(crate) unsafe fn root_proxy<'a>(guest: *mut c_void, device: *mut c_void) -> Result<Option<&'a Root>, HRESULT> {
    if guest.is_null() {
        return Ok(None);
    }
    // SAFETY: unwrap checks both the guest vtable and device identity.
    unsafe { unwrap::<ID3D12RootSignature, RootSource>(guest, device, &ROOT) }.map(Some).ok_or(E_INVALIDARG)
}

/// # Safety
///
/// As `root_proxy`: `guest` must be null or a live guest COM object, and `device` the guest device that would
/// own it.
pub(crate) unsafe fn root_signature<'a>(
    guest: *mut c_void,
    device: *mut c_void,
) -> Result<Option<&'a ID3D12RootSignature>, HRESULT> {
    // SAFETY: `guest` is null or a live guest COM object, and `device` the guest device (`# Safety`).
    unsafe { root_proxy(guest, device) }.map(|root| root.map(|p| &p.native))
}

/// # Safety
///
/// `guest` must be null or a live guest COM object, and `device` the guest device that would own it.
pub(crate) unsafe fn pipeline<'a>(
    guest: *mut c_void,
    device: *mut c_void,
) -> Result<Option<&'a Proxy<ID3D12PipelineState, PipelineData>>, HRESULT> {
    if guest.is_null() {
        return Ok(None);
    }
    // SAFETY: as with root_signature, the caller owns the live guest reference.
    unsafe { unwrap::<ID3D12PipelineState, PipelineData>(guest, device, &PIPELINE) }.map(Some).ok_or(E_INVALIDARG)
}

fn sanitize_static_sampler_address(mode: D3D12_TEXTURE_ADDRESS_MODE) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode.0 {
        1..=5 => mode,
        6 => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        7 | 8 => D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Console-only root signature flags: the memory-based ABI (0x0100_0000) and the
/// second compute spill area (0x0200_0000). The desktop deserializer rejects
/// both, and neither changes what the host root binds.
const XBOX_ROOT_FLAGS: u32 = 0x0300_0000;

fn needs_root_sanitization(bytes: &[u8]) -> bool {
    let payload = tuxbox_dxbc::Dxbc::parse(bytes)
        .ok()
        .and_then(|dxbc| dxbc.chunk(b"RTS0").map(|c| &bytes[c.offset..c.offset + c.size]))
        .unwrap_or(bytes);
    let Ok(parsed) = tuxbox_dxbc::rootsig::parse_rts0(payload) else {
        return false;
    };
    let bad_samplers = parsed.static_samplers.iter().any(|s| s[1] > 5 || s[2] > 5 || s[3] > 5);
    let console_flags = parsed.flags & XBOX_ROOT_FLAGS != 0;
    bad_samplers || console_flags
}

/// Strip Xbox-only flags and sanitize static sampler address modes on `desc`.
/// Returns `Some(samplers)` backing the updated `pStaticSamplers` pointer when valid.
///
/// # Safety
/// If `desc.Version` is `1_0` or `1_1` with `NumStaticSamplers > 0` and non-null
/// `pStaticSamplers`, that array must be readable for `NumStaticSamplers` entries.
unsafe fn sanitize_root_signature_desc(
    desc: &mut D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> Option<Vec<D3D12_STATIC_SAMPLER_DESC>> {
    let mut samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = Vec::new();
    let keep = D3D12_ROOT_SIGNATURE_FLAGS(!XBOX_ROOT_FLAGS.cast_signed());
    // SAFETY: caller guarantees the active union variant matches `desc.Version`
    // and its `pStaticSamplers` array has `NumStaticSamplers` readable entries.
    unsafe {
        match desc.Version {
            D3D_ROOT_SIGNATURE_VERSION_1_0 => {
                let s = &mut desc.Anonymous.Desc_1_0;
                if s.NumStaticSamplers != 0 && !s.pStaticSamplers.is_null() {
                    samplers = slice::from_raw_parts(s.pStaticSamplers, s.NumStaticSamplers as usize).to_vec();
                }
                s.Flags = D3D12_ROOT_SIGNATURE_FLAGS(s.Flags.0 & keep.0);
            }
            D3D_ROOT_SIGNATURE_VERSION_1_1 => {
                let s = &mut desc.Anonymous.Desc_1_1;
                if s.NumStaticSamplers != 0 && !s.pStaticSamplers.is_null() {
                    samplers = slice::from_raw_parts(s.pStaticSamplers, s.NumStaticSamplers as usize).to_vec();
                }
                s.Flags = D3D12_ROOT_SIGNATURE_FLAGS(s.Flags.0 & keep.0);
            }
            _ => return None,
        }
        for sampler in &mut samplers {
            sampler.AddressU = sanitize_static_sampler_address(sampler.AddressU);
            sampler.AddressV = sanitize_static_sampler_address(sampler.AddressV);
            sampler.AddressW = sanitize_static_sampler_address(sampler.AddressW);
        }
        if !samplers.is_empty() {
            match desc.Version {
                D3D_ROOT_SIGNATURE_VERSION_1_0 => desc.Anonymous.Desc_1_0.pStaticSamplers = samplers.as_ptr(),
                _ => desc.Anonymous.Desc_1_1.pStaticSamplers = samplers.as_ptr(),
            }
        }
    }
    Some(samplers)
}

fn sanitize_root_signature(bytes: &[u8]) -> Option<Vec<u8>> {
    if !needs_root_sanitization(bytes) {
        return None;
    }
    // SAFETY: `bytes` is a valid serialized root signature blob for the duration of this call,
    // and `_samplers` outlives `D3D12SerializeVersionedRootSignature(&desc, ...)`.
    unsafe {
        let mut reader = None::<ID3D12VersionedRootSignatureDeserializer>;
        D3D12CreateVersionedRootSignatureDeserializer(
            bytes.as_ptr().cast(),
            bytes.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID,
            (&raw mut reader).cast(),
        )
        .ok()?;
        let reader = reader?;
        let mut desc = *reader.GetUnconvertedRootSignatureDesc();
        let _samplers = sanitize_root_signature_desc(&mut desc)?;
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).ok()?;
        let blob = blob?;
        Some(slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()).to_vec())
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_root_signature(
    this: &Device,
    node: u32,
    blob: *const u8,
    length: usize,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: the guest supplies a readable IID and writable output slot.
    let hr = unsafe { check_output::<ID3D12RootSignature>(iid, out) };
    if hr.is_err() {
        return hr;
    }
    if blob.is_null() || length == 0 || length > isize::MAX as usize {
        return E_INVALIDARG;
    }
    // SAFETY: serialized signature bytes are borrowed only for this call.
    let raw_bytes = unsafe { slice::from_raw_parts(blob, length) };
    let sanitized = sanitize_root_signature(raw_bytes);
    let bytes = sanitized.as_deref().unwrap_or(raw_bytes);
    // SAFETY: `this.native` is the live device, and `bytes` the serialized signature, borrowed for the call.
    match unsafe { this.native.CreateRootSignature::<ID3D12RootSignature>(node, bytes) } {
        // SAFETY: the returned guest child owns both its native interface and device.
        Ok(native) => unsafe {
            allocate(
                &ROOT,
                &[ID3D12DeviceChild::IID, ID3D12RootSignature::IID],
                native,
                Some(&identity(this)),
                RootSource::new(bytes),
                out,
            )
        },
        Err(error) => error.code(),
    }
}

// Slot 67 receives a serialized console PSO. FidelityFX retries slot 62 with a
// shader descriptor if its precompiled ACO pipeline cannot be deserialized.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn deserialize_pipeline_x(
    _this: &Device,
    _desc: *const c_void,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: the guest supplies a readable IID and writable output slot.
    let hr = unsafe { check_output::<ID3D12PipelineState>(iid, out) };
    if hr.is_err() { hr } else { E_NOTIMPL }
}

// Slot 62 takes a compute descriptor followed by an array of Xbox extensions.
// Portable DXIL and a standard serialized root signature work with zero extensions.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_pipeline_x(
    this: &Device,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    extension_count: u32,
    _extensions: *const c_void,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    let started = std::time::Instant::now();
    // The progress panel counts one pipeline per call from the title.
    let building = crate::progress::building();
    crate::failures::begin();
    // SAFETY: a non-null guest descriptor is readable for this call.
    if let Some(desc) = unsafe { desc.as_ref() } {
        crate::failures::stage("CS", desc.CS.pShaderBytecode.cast(), desc.CS.BytecodeLength);
    }
    // SAFETY: the arguments are passed through unchanged.
    let status = unsafe { create_pipeline_x_inner(this, desc, extension_count, _extensions, iid, out) };
    building.finish(status.is_ok());
    // SAFETY: the guest shaders noted above stay readable for this whole call.
    unsafe { super::record_pipeline("slot62", status, started) };
    status
}

/// # Safety
///
/// The proxy contract (`proxy` module docs), for the slot that calls this.
unsafe fn create_pipeline_x_inner(
    this: &Device,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    extension_count: u32,
    _extensions: *const c_void,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: the guest supplies a readable IID and writable output slot.
    let hr = unsafe { check_output::<ID3D12PipelineState>(iid, out) };
    if hr.is_err() {
        return hr;
    }
    // SAFETY: `desc` is null or the title's pipeline description (the proxy contract).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if extension_count != 0 || desc.CachedPSO.CachedBlobSizeInBytes != 0 {
        return E_NOTIMPL;
    }
    if desc.CS.pShaderBytecode.is_null() || desc.CS.BytecodeLength == 0 || desc.CS.BytecodeLength > isize::MAX as usize
    {
        return E_INVALIDARG;
    }
    let guest = desc.pRootSignature.as_ref().map_or(core::ptr::null_mut(), Interface::as_raw);
    // SAFETY: the descriptor borrows its root signature for pipeline creation.
    let root = match unsafe { root_proxy(guest, identity(this).as_raw()) } {
        Ok(root) => root,
        Err(error) => return error,
    };
    // SAFETY: the guest retains its shader bytes until this synchronous call returns.
    let bytes = unsafe { slice::from_raw_parts(desc.CS.pShaderBytecode.cast(), desc.CS.BytecodeLength) };
    super::shader_cache::note_host_doubles(super::host_profile::doubles(this));
    if let Some(source) = super::shader_cache::source_digest(bytes)
        && super::fallback::skipped(&source)
    {
        crate::diagnostics::log(&format!(
            "CS {} left out: named in TUXBOX_SKIP_SHADERS",
            &source[..8.min(source.len())]
        ));
        let threads = tuxbox_dxbc::shader_compute_threads(bytes);
        // SAFETY: `out` was checked by `check_output` above (the proxy contract), as `null_compute` requires.
        return unsafe { null_compute(this, root.map(|p| &p.native), desc, threads, None, out) }.unwrap_or(E_NOTIMPL);
    }
    use super::compute_table::{Program, TableLayout};
    let layout = match root
        .map(|r| super::compute_table::reflected(&this.native, &r.state, Program::Compute(bytes), desc.NodeMask))
        .transpose()
    {
        Ok(layout) => layout,
        Err(error) => return error.code(),
    };
    let guest_threads = tuxbox_dxbc::shader_compute_threads(bytes);
    let mut sampler_root = None;
    let mut sampler_layout = None;
    let (translation, reflected) = match layout {
        Some(TableLayout::Reflected(table)) => {
            let mut table = table;
            let Some(code) = reflected_translation(&this.native, bytes, desc.NodeMask, &mut table) else {
                super::compute_table::capture_stage_root(bytes, &table.original);
                crate::diagnostics::compute_failure(bytes, E_NOTIMPL.0);
                // SAFETY: `out` was checked by `check_output` above (the proxy contract), as `null_compute`
                // requires.
                return unsafe { null_compute(this, root.map(|p| &p.native), desc, guest_threads, None, out) }
                    .unwrap_or(E_NOTIMPL);
            };
            (Some(code), Some(table))
        }
        Some(TableLayout::Original(table)) => {
            let code = root.and_then(|r| super::shader_cache::compute_for_original_root(bytes, r.state.payload()));
            // The guest root fits, but a heap-indexed IDXEN access still needs
            // each slot's stride: the same root with the stride table appended.
            match (code, root) {
                (Some(code), Some(root)) => (Some(code), Some(table.with_root(root.native.clone(), &root.state))),
                (Some(code), None) => (Some(code), None),
                (None, Some(root)) if super::shader_cache::refused_for_heap_strides(bytes, root.state.payload()) => {
                    match super::compute_table::reflected_with_strides(
                        &this.native,
                        &root.state,
                        Program::Compute(bytes),
                        desc.NodeMask,
                    ) {
                        Ok(TableLayout::Reflected(strided)) => {
                            let code = super::shader_cache::compute_with_root(bytes, strided.layout.payload());
                            let table = code.is_some().then_some(strided);
                            (code, table)
                        }
                        _ => (None, None),
                    }
                }
                (None, _) => (None, None),
            }
        }
        _ => {
            // A root the reflected tables cannot describe may still lack the
            // samplers the program builds from constants. Translate against the
            // root with them, which keeps every parameter of the guest's.
            let extended = root.and_then(|r| {
                super::compute_table::sampler_root(&this.native, &r.state, bytes, desc.NodeMask).ok().flatten()
            });
            match extended.and_then(|(native, layout)| {
                super::shader_cache::compute_with_root(bytes, layout.payload()).map(|code| (code, native, layout))
            }) {
                Some((code, native, layout)) => {
                    sampler_root = Some(native);
                    sampler_layout = Some(layout);
                    (Some(code), None)
                }
                // Only the pipeline root binds a program without an embedded one.
                // Its root-less translation takes registers from the program's
                // own reflection, which this root need not declare; the host then
                // rejects the pipeline. Without a translation for the root, the
                // stand-in keeps the translator's refusal on record.
                None => match root {
                    Some(r) if super::shader_cache::rootless_compute(bytes) => {
                        let mut strided_table: Option<std::sync::Arc<ComputeTable>> = None;
                        let code = super::shader_cache::compute_with_root(bytes, r.state.payload()).or_else(|| {
                            // A heap-indexed IDXEN access can only be expressed
                            // with each slot's buffer stride: retry on the same
                            // root with the stride table appended.
                            if !super::shader_cache::refused_for_heap_strides(bytes, r.state.payload()) {
                                return None;
                            }
                            let Ok(TableLayout::Reflected(strided)) = super::compute_table::reflected_with_strides(
                                &this.native,
                                &r.state,
                                Program::Compute(bytes),
                                desc.NodeMask,
                            ) else {
                                return None;
                            };
                            let code = super::shader_cache::compute_with_root(bytes, strided.layout.payload())?;
                            static FIRST: std::sync::Once = std::sync::Once::new();
                            crate::diagnostics::log_once(&FIRST, || {
                                "translated a compute shader with the heap stride table".to_string()
                            });
                            strided_table = Some(strided);
                            Some(code)
                        });
                        let Some(code) = code else {
                            super::compute_table::capture_stage_root(bytes, &r.state);
                            crate::diagnostics::compute_failure(bytes, E_NOTIMPL.0);
                            // SAFETY: `out` was checked by `check_output` above (the proxy contract), as
                            // `null_compute` requires.
                            return unsafe { null_compute(this, Some(&r.native), desc, guest_threads, None, out) }
                                .unwrap_or(E_NOTIMPL);
                        };
                        (Some(code), strided_table)
                    }
                    _ => (
                        super::shader_cache::prepared_compute(bytes)
                            .or_else(|| super::shader_cache::compute_with_root(bytes, root?.state.payload())),
                        None,
                    ),
                },
            }
        }
    };
    let compute_threads =
        guest_threads.or_else(|| translation.as_ref().and_then(|t| tuxbox_dxbc::shader_compute_threads(&t.code)));
    // The group size above is the console's. A narrow-wave translation runs the
    // same group on half as many host threads, so it is chosen only now.
    let translation = translation.map(|mut translated| {
        if let Some((code, request)) = narrow_translation(this, &translated.code) {
            translated.code = code;
            translated.request = request;
        }
        translated
    });
    let code = translation.as_ref().map_or(bytes, |t| t.code.as_slice());
    if let Some(refusal) = unsupported_wave_size(this, code) {
        crate::diagnostics::compute_wave_failure(bytes, &refusal.detail);
        crate::failures::refusal("CS", &refusal.tag);
        // SAFETY: `out` was checked by `check_output` above (the proxy contract), as `null_compute` requires.
        return unsafe { null_compute(this, root.map(|p| &p.native), desc, compute_threads, None, out) }
            .unwrap_or(E_INVALIDARG);
    }
    let scene_root = if let Some(translated) = &translation {
        match super::compute_scene::private_root(
            &this.native,
            bytes,
            &translated.code,
            root.map(|p| &p.state),
            reflected.as_ref().map(|t| &t.layout).or(sampler_layout.as_ref()),
            desc.NodeMask,
        ) {
            Ok(root) => root,
            Err(e) => return e.code(),
        }
    } else {
        None
    };
    if scene_root.is_some() {
        sampler_root = None;
    }
    // A split dispatch runs the program on its pipeline root with the group
    // base appended. A ray-query program's scene root is not extended.
    let mut group_base = translation.as_ref().filter(|_| scene_root.is_none()).map(|_| {
        let root = reflected
            .as_ref()
            .map(|t| t.layout.clone())
            .or(sampler_layout.clone())
            .or_else(|| root.map(|r| r.state.clone()))
            .unwrap_or_else(|| RootSource::new(bytes));
        let waves = super::host_profile::wave_range(this);
        std::sync::Arc::new(super::compute_split::GroupBase::new(
            &this.native,
            bytes,
            root,
            desc.NodeMask,
            desc.Flags,
            waves,
            &this.state.imported_views,
        ))
    });
    let source = super::shader_cache::source_digest(bytes);
    let label = compute_compile_label(source.as_deref(), translation.as_ref().map(|t| t.request.as_str()), code.len());
    let original_label = compute_compile_label(source.as_deref(), None, bytes.len());
    // The root this pipeline is created with, which is the one its shader was
    // translated against. Recording the title's root instead described a shader
    // the driver then could not bind: `dxil-spirv: Failed to remap`.
    let pipeline_root: Option<&[u8]> = scene_root
        .as_ref()
        .map(|root| &root.serialized[..])
        .or_else(|| reflected.as_ref().map(|table| table.layout.serialized()))
        .or_else(|| sampler_layout.as_ref().map(|layout| layout.serialized()))
        .or_else(|| root.map(|program| program.state.serialized()));
    let mut host = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(
            scene_root
                .as_ref()
                .map(|s| &s.native)
                .or_else(|| reflected.as_ref().map(|t| &t.native))
                .or(sampler_root.as_ref())
                .or(root.map(|p| &p.native))
                .cloned(),
        ),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        NodeMask: desc.NodeMask,
        Flags: desc.Flags,
        ..Default::default()
    };
    // The driver compile must own its device, root signature, and shader bytes:
    // a deadline can return while that compile is still writing the GPU cache.
    let signature = core::mem::ManuallyDrop::into_inner(host.pRootSignature.clone());
    // The bindings of the compiled pipeline. A stand-in keeps them for its
    // compile to take over (see `late_pipeline`).
    let compiled = |scene_root, reflected, sampler_root, group_base, executable: &[u8]| PipelineData {
        reads_image_before_buffer_store: super::shader_cache::ordered_buffer_store(bytes, executable),
        scene_root,
        reflected,
        compute_threads,
        sampler_root,
        trace_name: crate::diagnostics::gpu_trace::name(&label),
        image_writes: tuxbox_dxbc::image_writes::table_image_writes(bytes).map(Into::into),
        writes_no_memory: !tuxbox_dxbc::memory_writes::may_write_memory(bytes),
        group_base,
        ..Default::default()
    };
    let slot = super::late_pipeline::Slot::<ID3D12PipelineState>::default();
    let compile = |shader: &[u8], label: &str| {
        let slot = slot.clone();
        let device = this.native.clone();
        let signature = signature.clone();
        let shader = shader.to_vec();
        let node_mask = desc.NodeMask;
        let flags = desc.Flags;
        let name = label.to_owned();
        crate::big_stack::run_deadline(label, move || {
            // Large programs queue here so the driver does not compile them
            // all at once. The queue is on the detached compile thread, so the
            // title's own thread still returns at the deadline.
            let job = crate::progress::background(&name);
            let _slot = crate::compile_gate::large_compile(shader.len(), |slots| {
                job.queued();
                crate::diagnostics::log(&format!("{name} waits for one of {slots} large compile slots"));
            });
            job.compiling();
            let result = named_compile(&name, device, signature, shader, node_mask, flags);
            if let Ok(pipeline) = &result {
                slot.fill(pipeline.clone());
            }
            result
        })
    };
    // Boot 174727 substituted null pipelines for translated shaders whose
    // driver compile passed 20s. Those null pipelines have no paged layout, so
    // the dispatch that precedes the account-picker draws was dropped.
    // Large translated programs are the exception: the driver can take longer
    // than any load will wait, so they get the deadline and a stand-in too.
    // Record what the title asked for, not what this translator emitted: the
    // record then survives a translator rebuild (see pso_record). A program this
    // translator refused has no pipeline to warm, so it is not recorded.
    if translation.is_some() {
        super::pso_record::capture_compute_guest(
            bytes,
            code,
            pipeline_root,
            translation.as_ref().map(|t| t.request.as_str()),
            desc.NodeMask,
            desc.Flags.0,
        );
    }
    let mut executable = code;
    let mut native = if translation.is_some() && !crate::compile_gate::is_large(code.len()) {
        static WAIT: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&WAIT, || "translated compute pipelines wait for the driver compile".to_string());
        let device = this.native.clone();
        let signature = signature.clone();
        let shader = code.to_vec();
        let node_mask = desc.NodeMask;
        let flags = desc.Flags;
        let name = label.clone();
        crate::big_stack::run_logged(&label, move || named_compile(&name, device, signature, shader, node_mask, flags))
    } else {
        match compile(code, &label) {
            crate::big_stack::PipelineWait::Ready(result) => result,
            crate::big_stack::PipelineWait::Deferred => {
                // The original guest shader would be a second long driver compile.
                crate::failures::refusal("CS", "driver compile deadline");
                // SAFETY: each path drops `host`'s cloned root signature exactly once, and this one returns
                // right after.
                unsafe { ManuallyDrop::drop(&mut host.pRootSignature) };
                let data = compiled(scene_root, reflected, sampler_root, group_base, executable);
                let late = Some(Box::new(super::late_pipeline::Late { slot: slot.clone(), data }));
                // SAFETY: `out` was checked by `check_output` above (the proxy contract), as `null_compute`
                // requires.
                return unsafe { null_compute(this, root.map(|p| &p.native), desc, compute_threads, late, out) }
                    .unwrap_or(E_NOTIMPL);
            }
        }
    };
    if translation.is_some() && reflected.is_none() && scene_root.is_none() && native.is_err() {
        // Structural checks cannot validate DXIL instructions or root bindings.
        // Let the adapter handle the original guest shader if it rejects the cache.
        group_base = None;
        executable = bytes;
        native = match compile(bytes, &original_label) {
            crate::big_stack::PipelineWait::Ready(result) => result,
            crate::big_stack::PipelineWait::Deferred => {
                crate::failures::refusal("CS", "driver compile deadline");
                // SAFETY: each path drops `host`'s cloned root signature exactly once, and this one returns
                // right after.
                unsafe { ManuallyDrop::drop(&mut host.pRootSignature) };
                let data = compiled(scene_root, reflected, sampler_root, group_base, executable);
                let late = Some(Box::new(super::late_pipeline::Late { slot: slot.clone(), data }));
                // SAFETY: `out` was checked by `check_output` above (the proxy contract), as `null_compute`
                // requires.
                return unsafe { null_compute(this, root.map(|p| &p.native), desc, compute_threads, late, out) }
                    .unwrap_or(E_NOTIMPL);
            }
        };
    }
    // SAFETY: each path drops `host`'s cloned root signature exactly once; `host` is not used after.
    unsafe { ManuallyDrop::drop(&mut host.pRootSignature) };
    if let Err(error) = &native {
        if let Some(root) = root {
            super::compute_table::capture_stage_root(bytes, &root.state);
        }
        crate::diagnostics::compute_failure(bytes, error.code().0);
        crate::failures::refusal("CS", &format!("driver compile failed: {:#010x}", error.code().0));
        // SAFETY: `out` was checked by `check_output` above (the proxy contract), as `null_compute` requires.
        if let Some(status) = unsafe { null_compute(this, root.map(|p| &p.native), desc, compute_threads, None, out) } {
            return status;
        }
    } else if let Some(table) = &reflected {
        report_reflected_table(table);
    }
    // SAFETY: `PIPELINE` is the table for pipeline proxies with this state, and `out` was checked above (the
    // proxy contract).
    unsafe {
        wrap_pageable(
            native,
            &PIPELINE,
            this,
            compiled(scene_root, reflected, sampler_root, group_base, executable),
            out,
        )
    }
}

/// Compile one compute pipeline from copies the helper thread owns.
///
/// Compile a large translated program on a detached thread, a few at a time,
/// and stop waiting at the pipeline deadline. The compile owns everything it
/// reads and carries on, so the driver can cache its result.
pub(super) fn large_deferred(
    label: &str,
    device: ID3D12Device,
    root: Option<ID3D12RootSignature>,
    shader: Vec<u8>,
    node_mask: u32,
    flags: D3D12_PIPELINE_STATE_FLAGS,
) -> crate::big_stack::PipelineWait<windows::core::Result<ID3D12PipelineState>> {
    let name = label.to_owned();
    crate::big_stack::run_deadline(label, move || {
        let job = crate::progress::background(&name);
        let _slot = crate::compile_gate::large_compile(shader.len(), |slots| {
            job.queued();
            crate::diagnostics::log(&format!("{name} waits for one of {slots} large compile slots"));
        });
        job.compiling();
        owned_compile(&device, root, &shader, node_mask, flags)
    })
}

/// The guest descriptor can be released as soon as the caller returns. A
/// deadline does that while the driver is still compiling, so the bytes and
/// the root signature in that descriptor must not be the ones the driver reads.
/// [`owned_compile`], naming a rejected pipeline on the compiling thread. The
/// driver logs its reason (a dxil-spirv binding it cannot remap, say) on that
/// thread just before, so the two lines can be paired.
fn named_compile(
    label: &str,
    device: ID3D12Device,
    root: Option<ID3D12RootSignature>,
    shader: Vec<u8>,
    node_mask: u32,
    flags: D3D12_PIPELINE_STATE_FLAGS,
) -> windows::core::Result<ID3D12PipelineState> {
    let result = owned_compile(&device, root, &shader, node_mask, flags);
    if let Err(error) = &result {
        crate::diagnostics::log(&format!("{label} rejected by the driver: {:#010x}", error.code().0));
    }
    result
}

pub(super) fn owned_compile(
    device: &ID3D12Device,
    root: Option<ID3D12RootSignature>,
    shader: &[u8],
    node_mask: u32,
    flags: D3D12_PIPELINE_STATE_FLAGS,
) -> windows::core::Result<ID3D12PipelineState> {
    let mut descriptor = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(root),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
        NodeMask: node_mask,
        Flags: flags,
        ..Default::default()
    };
    // SAFETY: `shader` and `descriptor.pRootSignature` stay alive until this
    // call returns. `device` is an AddRef held by this thread.
    let result = unsafe { device.CreateComputePipelineState(&descriptor) };
    // SAFETY: the descriptor's cloned root signature is dropped once, after creation.
    unsafe { ManuallyDrop::drop(&mut descriptor.pRootSignature) };
    result
}

/// Create a resource-free compute pipeline on the guest root (see `fallback`).
///
/// # Safety
///
/// `out` must be writable for the created interface pointer.
unsafe fn null_compute(
    this: &Device,
    root: Option<&ID3D12RootSignature>,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    compute_threads: Option<[u32; 3]>,
    late: Option<Box<super::late_pipeline::Late>>,
    out: Out,
) -> Option<HRESULT> {
    use super::fallback::{Stage, bytecode, enabled, shader, substituted};
    if !enabled() {
        return None;
    }
    let mut host = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(root.cloned()),
        CS: bytecode(shader(Stage::Compute)?),
        NodeMask: desc.NodeMask,
        Flags: desc.Flags,
        ..Default::default()
    };
    // SAFETY: `host` is a local description whose shader bytes and root signature outlive the call.
    let native = crate::big_stack::run_logged("null CS", || unsafe {
        this.native.CreateComputePipelineState::<ID3D12PipelineState>(&host)
    });
    // SAFETY: `host`'s cloned root signature is dropped once, after creation.
    unsafe { ManuallyDrop::drop(&mut host.pRootSignature) };
    if native.is_err() {
        return None;
    }
    let null_usage = crate::diagnostics::display::enabled().then(|| {
        let digest = if !desc.CS.pShaderBytecode.is_null() && desc.CS.BytecodeLength <= 64 * 1024 * 1024 {
            // SAFETY: the title's shader bytes are non-null and at most 64 MiB (checked above), and readable
            // for this call (the proxy contract).
            let code =
                unsafe { std::slice::from_raw_parts(desc.CS.pShaderBytecode.cast::<u8>(), desc.CS.BytecodeLength) };
            super::shader_cache::source_digest(code)
        } else {
            None
        };
        std::sync::Arc::new(crate::diagnostics::null_usage::Tag {
            kind: "compute",
            stages: format!("CS={}", digest.as_deref().unwrap_or("unknown")),
        })
    });
    substituted("compute");
    // SAFETY: `PIPELINE` is the table for pipeline proxies with this state, and `out` is writable (`#
    // Safety`).
    Some(unsafe {
        wrap_pageable(
            native,
            &PIPELINE,
            this,
            PipelineData {
                null_usage,
                compute_threads,
                late,
                trace_name: crate::diagnostics::gpu_trace::name("null CS"),
                ..Default::default()
            },
            out,
        )
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct WaveRefusal {
    pub(super) detail: String,
    pub(super) tag: String,
}

/// Returns `Some(WaveRefusal)` when `required` `[min, max]` has no overlap with `host`.
pub(super) fn check_wave_range(required: (u32, u32), host: (u32, u32)) -> Option<WaveRefusal> {
    let (req_min, req_max) = required;
    let (host_min, host_max) = host;
    if host_min == 0 || host_max < host_min || req_min > req_max {
        return None;
    }
    if req_min <= host_max && host_min <= req_max {
        return None;
    }
    let (detail, tag) = if req_min == req_max {
        (
            format!("host lacks wave{req_min} (supported wave range [{host_min}, {host_max}])"),
            format!("host-lacks-wave{req_min}"),
        )
    } else {
        (
            format!("host wave range [{host_min}, {host_max}] excludes WaveSize [{req_min}, {req_max}]"),
            format!("host-wave-range-{host_min}-{host_max}-excludes-{req_min}-{req_max}"),
        )
    };
    Some(WaveRefusal { detail, tag })
}

/// `translation`, or the narrow-wave translation of the same program when this
/// host cannot run it and the compiler can produce one.
pub(super) fn fitting_translation(device: &Device, translation: Vec<u8>) -> Vec<u8> {
    narrow_translation(device, &translation).map(|(code, _)| code).unwrap_or(translation)
}

fn narrow_translation(device: &Device, translation: &[u8]) -> Option<(Vec<u8>, String)> {
    let host = super::host_profile::wave_range(device)?;
    if !needs_narrow_waves(super::shader_cache::portable_wave_range(translation), host) {
        return None;
    }
    super::shader_cache::narrow_wave_variant(translation)
}

/// Keep the familiar short guest hash, but identify the exact compiler
/// request selected for this attempt, including rooted and narrow variants.
/// A retry with original guest bytes must never name a translated cache file.
fn compute_compile_label(source: Option<&str>, request: Option<&str>, bytes: usize) -> String {
    let short = source.and_then(|s| s.get(..8)).unwrap_or("unknown");
    match request {
        Some(key) => format!("CS {short} request={key} bytes={bytes}"),
        None => format!("CS {short} request=original bytes={bytes}"),
    }
}

/// Whether a program that needs exactly 64 lanes meets a host that has fewer.
pub(super) fn needs_narrow_waves(required: Option<(u32, u32)>, (_, host_max): (u32, u32)) -> bool {
    required == Some((64, 64)) && host_max == 32
}

/// Returns a refusal if `shader` is portable DXIL whose required wave size is
/// unsupported by `device`'s `D3D12_FEATURE_D3D12_OPTIONS1` wave lane range.
pub(super) fn unsupported_wave_size(device: &Device, shader: &[u8]) -> Option<WaveRefusal> {
    let required = super::shader_cache::portable_wave_range(shader)?;
    let host = super::host_profile::wave_range(device)?;
    check_wave_range(required, host)
}

#[cfg(test)]
#[path = "../tests/device/compute.rs"]
mod tests;
