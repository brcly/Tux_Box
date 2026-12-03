use super::{Device, Out, compute, identity, rectangle, wrap_pageable};
use crate::proxy::check_output;
use core::{ffi::c_void, mem::ManuallyDrop, slice};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, Interface};

// Frosty's device slot 60 takes a graphics descriptor and an extension array
// before the IID/output pair (retail call at RVA 0x5759a60).
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_pipeline(
    this: &Device,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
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
        for (name, code) in [("VS", &desc.VS), ("PS", &desc.PS), ("DS", &desc.DS), ("HS", &desc.HS), ("GS", &desc.GS)] {
            crate::failures::stage(name, code.pShaderBytecode.cast(), code.BytecodeLength);
        }
    }
    // SAFETY: the arguments are passed through unchanged.
    let status = unsafe { create_pipeline_inner(this, desc, extension_count, _extensions, iid, out) };
    building.finish(status.is_ok());
    // SAFETY: the guest shaders noted above stay readable for this whole call.
    unsafe { super::record_pipeline("slot60", status, started) };
    status
}

/// # Safety
///
/// The proxy contract (`proxy` module docs), for the slot that calls this.
unsafe fn create_pipeline_inner(
    this: &Device,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    extension_count: u32,
    _extensions: *const c_void,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let checked = unsafe { check_output::<ID3D12PipelineState>(iid, out) };
    if checked.is_err() {
        return checked;
    }
    // SAFETY: `desc` is null or the title's pipeline description (the proxy contract).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if extension_count != 0 || desc.CachedPSO.CachedBlobSizeInBytes != 0 {
        return E_NOTIMPL;
    }
    if desc.VS.pShaderBytecode.is_null() || desc.VS.BytecodeLength == 0 {
        return E_INVALIDARG;
    }
    let guest_root = desc.pRootSignature.as_ref().map_or(core::ptr::null_mut(), Interface::as_raw);
    // SAFETY: `guest_root` is null or a live guest root signature (the proxy contract), and the identity is
    // this device's.
    let root = match unsafe { compute::root_proxy(guest_root, identity(this).as_raw()) } {
        Ok(root) => root,
        Err(error) => return error,
    };
    // A root that indexes the resource heap directly cannot be served by the
    // guest root unchanged once descriptors are paged: the draw path would have
    // no layout to bind and the draw is dropped ("its root indexes the resource
    // heap directly"). Build the reflected table — the guest root with the index
    // map appended, served by the paged layout — exactly as the slot-86 stream
    // path does, and give the pipeline its native root and table. Any stage
    // this cannot translate against the reflected root keeps the previous
    // behaviour (the guest root and the draw-skip).
    let mut reflected = None;
    // The screen-rectangle path substitutes its own translated stages and uses a
    // different record, so it keeps the guest root as before.
    if desc.PrimitiveTopologyType.0 != rectangle::PIPELINE_TYPE
        && let Some(root) = root
        && root.state.direct_resources
        && !desc.PS.pShaderBytecode.is_null()
        && desc.PS.BytecodeLength != 0
        && desc.DS.pShaderBytecode.is_null()
        && desc.HS.pShaderBytecode.is_null()
        && desc.GS.pShaderBytecode.is_null()
    {
        // SAFETY: the guest retains both shader blobs until CreatePipelineState returns.
        let vertex = unsafe { slice::from_raw_parts(desc.VS.pShaderBytecode.cast::<u8>(), desc.VS.BytecodeLength) };
        // SAFETY: the guest retains the pixel blob until CreatePipelineState returns.
        let pixel = unsafe { slice::from_raw_parts(desc.PS.pShaderBytecode.cast::<u8>(), desc.PS.BytecodeLength) };
        if let Ok(signature) = tuxbox_dxbc::rootsig::parse_rts0(root.state.payload())
            && tuxbox_dxbc::compute_table::leading_tables(&signature) <= 1
            && !tuxbox_dxbc::exports_stencil_reference(pixel)
        {
            use super::compute_table::{Program, TableLayout};
            let layout = super::compute_table::reflected(
                &this.native,
                &root.state,
                Program::Raster { vertex, pixel: Some(pixel) },
                0,
            );
            if let Ok(TableLayout::Reflected(table)) = layout {
                let payload = table.layout.payload().to_vec();
                let translated = |payload: &[u8]| {
                    (
                        super::shader_cache::raster_with_root(vertex, payload),
                        super::shader_cache::raster_with_root(pixel, payload),
                    )
                };
                let (vertex_stage, pixel_stage) = translated(&payload);
                // A heap-indexed IDXEN access needs each slot's buffer stride: retry
                // on the same root with the stride table appended. Only a stage
                // whose refusal reason matches the missing stride takes that retry.
                if vertex_stage.is_none() || pixel_stage.is_none() {
                    let strides_retry = [vertex, pixel]
                        .into_iter()
                        .any(|source| super::shader_cache::refused_for_heap_strides(source, &payload));
                    if strides_retry
                        && let Ok(TableLayout::Reflected(strided)) = super::compute_table::reflected_with_strides(
                            &this.native,
                            &root.state,
                            Program::Raster { vertex, pixel: Some(pixel) },
                            0,
                        )
                    {
                        let payload = strided.layout.payload().to_vec();
                        if let (Some(v), Some(p)) = translated(&payload) {
                            reflected = Some((strided, v, p));
                        }
                    }
                }
                if reflected.is_none()
                    && let (Some(vertex_stage), Some(pixel_stage)) = (vertex_stage, pixel_stage)
                {
                    reflected = Some((table, vertex_stage, pixel_stage));
                }
            }
        }
    }
    // The descriptor borrows its shader blobs, layout arrays and root signature
    // for this synchronous call. Replace its guest pointer without taking a
    // reference on the guest object. Release only the new native reference.
    // SAFETY: `desc` is a valid description; the copy's root signature is replaced below without releasing
    // the title's, since `pRootSignature` is `ManuallyDrop`.
    let mut native_desc = unsafe { core::ptr::read(desc) };
    if let Some((table, vertex_stage, pixel_stage)) = reflected.as_ref() {
        // The reflected table is the pipeline's root signature: its descriptor layout
        // is what the draw path binds, so the stages are translated against it and
        // the native pipeline is created with the translated code. The blobs stay
        // alive in `reflected` for the synchronous call below.
        native_desc.VS = rectangle::bytecode(vertex_stage);
        native_desc.PS = rectangle::bytecode(pixel_stage);
        native_desc.pRootSignature = ManuallyDrop::new(Some(table.native.clone()));
    } else {
        native_desc.pRootSignature = ManuallyDrop::new(root.as_ref().map(|r| r.native.clone()));
    }
    super::format::host_targets(&mut native_desc.RTVFormats, &mut native_desc.DSVFormat);
    let count = (native_desc.NumRenderTargets as usize).min(8);
    if let Some(blend) = super::format::host_blend(&native_desc.BlendState, &native_desc.RTVFormats[..count]) {
        native_desc.BlendState = blend;
    }
    let label = graphics_label(desc);
    let native = if native_desc.PrimitiveTopologyType.0 == rectangle::PIPELINE_TYPE {
        // SAFETY: `native_desc` borrows the title's live shader blobs and layout arrays for this synchronous
        // call (the proxy contract), as `create_pipeline` requires.
        crate::big_stack::run_logged(&label, || unsafe { rectangle::create_pipeline(&this.native, &mut native_desc) })
    } else {
        // SAFETY: `native_desc` borrows the title's live shader blobs and layout arrays for this call (the
        // proxy contract), and its root signature is a live clone.
        crate::big_stack::run_logged(&label, || unsafe {
            this.native.CreateGraphicsPipelineState::<ID3D12PipelineState>(&native_desc)
        })
    };
    // SAFETY: the cloned native root signature is dropped once, after creation.
    unsafe { ManuallyDrop::drop(&mut native_desc.pRootSignature) };
    let mut state = compute::PipelineData::default();
    state.trace_name = crate::diagnostics::gpu_trace::name(&label);
    state.raster_table = reflected.as_ref().map(|(table, _, _)| table.clone());
    if super::fallback::skipping() {
        let sources: Vec<String> =
            [&desc.VS, &desc.PS, &desc.DS, &desc.HS, &desc.GS].into_iter().filter_map(shader_digest).collect();
        if let Some(source) = super::fallback::skipped_stage(&sources) {
            state.skip_draws = true;
            crate::diagnostics::log(&format!(
                "{label}: draws left out, {} named in TUXBOX_SKIP_SHADERS",
                &source[..8.min(source.len())]
            ));
        }
    }
    // SAFETY: `PIPELINE` is the table for pipeline proxies with this state, and `out` was checked above (the
    // proxy contract).
    unsafe { wrap_pageable(native, &compute::PIPELINE, this, state, out) }
}

fn graphics_label(desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> String {
    let mut label = String::from("graphics");
    let Some(vertex) = shader_prefix(&desc.VS) else { return label };
    label = format!("VS {vertex}");
    if let Some(pixel) = shader_prefix(&desc.PS) {
        label = format!("VS {vertex} PS {pixel}");
    }
    label
}

fn shader_prefix(code: &D3D12_SHADER_BYTECODE) -> Option<String> {
    shader_digest(code).map(|hash| hash[..8].to_string())
}

fn shader_digest(code: &D3D12_SHADER_BYTECODE) -> Option<String> {
    if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
        return None;
    }
    // SAFETY: the guest retains this bytecode until CreatePipelineState returns.
    let bytes = unsafe { core::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) };
    super::shader_cache::source_digest(bytes)
}
