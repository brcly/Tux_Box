//! Frosty binds a state object at list slot 120, then supplies the 104-byte
//! dispatch at slot 121 (retail RVAs 0x57b812e and 0x57b8187).
use super::{List, parent, recording};
use core::ffi::c_void;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn pipeline(list: &List, object: *mut c_void) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    let Some(host) = state.raytracing().cloned() else {
        state.error = E_NOTIMPL;
        return;
    };
    // SAFETY: `object` is null or a live COM object (`# Safety`), and `parent(&list.parent)` the list's live
    // guest device (`commands` module docs), as `ray_state` requires.
    let Some(native) = (unsafe { crate::device::ray_state(object, parent(&list.parent)) }) else {
        state.error = E_INVALIDARG;
        return;
    };
    state.bindings.pipeline = Some(super::compute_bindings::Pipeline::Ray(native.clone()));
    state.bindings.draw_trace = None;
    state.bindings.null_usage = None;
    state.bindings.trace_name = None;
    state.bindings.writes_no_memory = false;
    state.bindings.skip_draws = false;
    // SAFETY: `native` is a live state object this list keeps in its bindings, and `host` is open.
    unsafe {
        host.SetPipelineState1(native);
    }
}

const _: () = assert!(size_of::<D3D12_DISPATCH_RAYS_DESC>() == 104);

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn dispatch(list: &List, desc: *const D3D12_DISPATCH_RAYS_DESC) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    let Some(host) = state.raytracing().cloned() else {
        state.error = E_NOTIMPL;
        return;
    };
    // SAFETY: `desc` is null or the title's description (`# Safety`).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        state.error = E_INVALIDARG;
        return;
    };
    let table_alignment = u64::from(D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT);
    let record_alignment = u64::from(D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT);
    let raygen = desc.RayGenerationShaderRecord;
    let threads = u64::from(desc.Width).saturating_mul(desc.Height.into()).saturating_mul(desc.Depth.into());
    if threads > D3D12_RAYTRACING_MAX_RAY_GENERATION_SHADER_THREADS.into()
        || !raygen.StartAddress.is_multiple_of(table_alignment)
        || [desc.MissShaderTable, desc.HitGroupTable, desc.CallableShaderTable].iter().any(|t| {
            t.SizeInBytes != 0
                && (!t.StartAddress.is_multiple_of(table_alignment)
                    || !t.StrideInBytes.is_multiple_of(record_alignment)
                    || t.StrideInBytes > u64::from(D3D12_RAYTRACING_MAX_SHADER_RECORD_STRIDE))
        })
    {
        state.error = E_INVALIDARG;
        return;
    }
    if state.bindings.has_tables::<true>() && !state.consume_tables::<true>("ray dispatch") {
        return;
    }
    state.shader_buffers.indirect = true;
    state.sample_heap();
    state.record_unknown_write();
    let label = crate::diagnostics::gpu_trace::enabled().then(|| {
        std::sync::Arc::<str>::from(format!(
            "{}x{}x{} raygen={:#x}",
            desc.Width, desc.Height, desc.Depth, desc.RayGenerationShaderRecord.StartAddress
        ))
    });
    let timed = state.timer_begin(0);
    crate::diagnostics::gpu_trace::around(
        &host,
        host.as_raw().addr(),
        "dispatch_rays",
        label.as_ref(),
        // SAFETY: `desc` is the title's dispatch description, whose tables this list retained, and `host` is
        // open.
        || unsafe { host.DispatchRays(desc) },
    );
    state.timer_end(timed);
}
