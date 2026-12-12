use super::{List, parent, recording};
use crate::device::compute::root_proxy;
use core::ffi::c_void;
use windows::Win32::Foundation::{E_INVALIDARG, RECT};
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{BOOL, Interface};

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn root(list: &List, signature: *mut c_void) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    // SAFETY: `signature` is null or a live guest root signature (the proxy contract), and the device is the
    // list's device (commands module docs).
    match unsafe { root_proxy(signature, parent(&list.parent)) } {
        Ok(root) => {
            let native = root.map(|r| &r.native);
            state.bindings.graphics_root(native, root.map(|r| &r.state));
            // SAFETY: the list's native list is open, and `native` is null or a live root signature.
            unsafe { state.native().SetGraphicsRootSignature(native) };
        }
        Err(error) => state.error = error,
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn topology(list: &List, primitive: D3D_PRIMITIVE_TOPOLOGY) {
    let mut state = recording(list);
    if state.prepare_state() {
        let native =
            if primitive.0 == crate::device::rectangle::LIST { D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST } else { primitive };
        state.graphics_state.topology = Some(native);
        // SAFETY: the list's native list is open, and the call takes values only.
        unsafe { state.native().IASetPrimitiveTopology(native) };
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn pipeline(list: &List, guest: *mut c_void) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    // SAFETY: `guest` is null or a live guest pipeline (the proxy contract), and the device is the list's
    // device (commands module docs).
    match unsafe { crate::device::compute::pipeline(guest, parent(&list.parent)) } {
        Ok(Some(host)) => {
            let (native, data) = crate::device::late_pipeline::current(host);
            state.stencil_slot = data.stencil_slot;
            state.bindings.null_usage = data.null_usage.clone();
            state.bindings.trace_name = data.trace_name.clone();
            state.bindings.skip_draws = data.skip_draws;
            state.bindings.writes_no_memory = data.writes_no_memory;
            state.bindings.pipeline = Some((native, data).into());
            state.bindings.draw_trace = data.draw_trace.clone();
            // SAFETY: the list's native list is open, and `native` is a live pipeline state.
            unsafe { state.native().SetPipelineState(native) };
        }
        _ => state.error = E_INVALIDARG,
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn viewports(list: &List, count: u32, views: *const D3D12_VIEWPORT) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if count > D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE || (count != 0 && views.is_null()) {
        state.error = E_INVALIDARG;
        return;
    }
    state.graphics_state.viewports.clear();
    if count != 0 {
        state
            .graphics_state
            .viewports
            // SAFETY: `views` is non-null with a non-zero `count` (checked above) and holds `count` viewports
            // (the proxy contract).
            .extend_from_slice(unsafe { core::slice::from_raw_parts(views, count as usize) });
    }
    let cmd = state.native();
    // SAFETY: `views` holds `count` viewports, or `count` is zero (the proxy contract), and `cmd` is open.
    unsafe { (cmd.vtable().RSSetViewports)(cmd.as_raw(), count, views) };
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn scissors(list: &List, count: u32, rects: *const RECT) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if count > D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE || (count != 0 && rects.is_null()) {
        state.error = E_INVALIDARG;
        return;
    }
    state.graphics_state.scissors.clear();
    if count != 0 {
        state
            .graphics_state
            .scissors
            // SAFETY: `rects` is non-null with a non-zero `count` (checked above) and holds `count`
            // rectangles (the proxy contract).
            .extend_from_slice(unsafe { core::slice::from_raw_parts(rects, count as usize) });
    }
    let cmd = state.native();
    // SAFETY: `rects` holds `count` rectangles, or `count` is zero (the proxy contract), and `cmd` is open.
    unsafe { (cmd.vtable().RSSetScissorRects)(cmd.as_raw(), count, rects) };
}

// At RVA 0x5790ccf the title passes the count and handle array in RDX/R8,
// the range flag in R9, and a pointer to an optional DSV on the stack.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn targets(
    list: &List,
    count: u32,
    rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    contiguous: BOOL,
    dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if count > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT || (count != 0 && rtvs.is_null()) {
        state.error = E_INVALIDARG;
        return;
    }
    // CPU RTV descriptors are consumed by OMSetRenderTargets immediately.
    // Capture their resources now even if the guest overwrites a slot before drawing.
    // SAFETY: `rtvs` holds `count` handles (one when contiguous) (the proxy contract), and the device is the
    // list's device (commands module docs).
    if let Err(error) = unsafe {
        crate::device::placement::render_targets(
            parent(&list.parent),
            count,
            rtvs,
            contiguous.as_bool(),
            &mut state.bound_placed_targets,
        )
    } {
        state.error = error.code();
        return;
    }
    state.dsv_bound = !dsv.is_null();
    if crate::diagnostics::display::capture_draws() {
        state.trace_target = if count == 1 {
            // SAFETY: `count` is 1, so `rtvs` is non-null (checked above) and holds one handle (the proxy
            // contract).
            crate::diagnostics::display::draw_target(unsafe { (*rtvs).ptr })
        } else {
            None
        };
    }
    if crate::diagnostics::display::enabled() {
        // Contiguous ranges: the display target is bound alone in practice.
        let handles: Vec<usize> = (0..count as usize)
            // SAFETY: `rtvs` holds `count` handles (one when contiguous), non-null with a non-zero `count`
            // (the proxy contract).
            .map(|i| unsafe { (*rtvs.add(if contiguous.as_bool() { 0 } else { i })).ptr })
            .collect();
        state.display_bound = crate::diagnostics::display::bound(&handles);
    }
    // SAFETY: `dsv` is null or one handle (the proxy contract).
    let binding = unsafe { dsv.as_ref() }
        // SAFETY: the parent is the list's device (commands module docs), which `binding` asks for.
        .and_then(|h| unsafe { crate::device::stencil::binding(parent(&list.parent), h.ptr) });
    if let Some((native, surface)) = binding {
        if state.stencil_targets.is_none() {
            match super::stencil::Targets::new(native) {
                Ok(targets) => state.stencil_targets = Some(targets),
                Err(e) => {
                    state.error = e.code();
                    return;
                }
            }
        }
        if let Some(targets) = &mut state.stencil_targets {
            // SAFETY: `rtvs` holds `count` handles (one when contiguous) and `dsv` is one handle (the proxy
            // contract), as `snapshot` requires.
            unsafe {
                targets.snapshot(surface, count, rtvs, contiguous.as_bool(), *dsv);
            }
        }
    } else if let Some(targets) = &mut state.stencil_targets {
        targets.unbind();
    }
    let cmd = state.native().clone();
    // SAFETY: `rtvs` holds `count` handles (one when contiguous) and `dsv` is null or one handle (the proxy
    // contract), which is all both calls read; `cmd` is open.
    unsafe {
        state.graphics_state.set_render_targets(&cmd, count, rtvs, contiguous.as_bool(), dsv);
        (cmd.vtable().OMSetRenderTargets)(cmd.as_raw(), count, rtvs, contiguous, dsv)
    };
}

fn single_primitive(topology: Option<D3D_PRIMITIVE_TOPOLOGY>, vertices: u32, instances: u32) -> bool {
    use windows::Win32::Graphics::Direct3D::*;
    instances == 1
        && matches!(
            (topology, vertices),
            (Some(D3D_PRIMITIVE_TOPOLOGY_POINTLIST), 1)
                | (Some(D3D_PRIMITIVE_TOPOLOGY_LINELIST | D3D_PRIMITIVE_TOPOLOGY_LINESTRIP), 2)
                | (Some(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST | D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP), 3)
        )
}

fn draw_command(
    state: &super::Recording,
    vertices: u32,
    instances: u32,
    indexed: bool,
) -> super::placement::PhaseCommand {
    use super::placement::PhaseCommand;
    if !single_primitive(state.graphics_state.topology, vertices, instances)
        || state.bound_placed_targets.is_empty()
        || !(state.graphics_state.vertex_buffers.iter().any(Option::is_some)
            || indexed && state.graphics_state.index_buffer.is_some())
        || state.graphics_state.stream_output.iter().any(Option::is_some)
        || state.dsv_bound
        || state.predication.is_some()
        || state.bindings.skip_draws
        || state.bindings.null_usage.is_some()
        || state.bindings.draw_trace.is_some()
        || !matches!(
            state.bindings.pipeline,
            Some(super::compute_bindings::Pipeline::Regular(
                _,
                _,
                _,
                _,
                _,
                super::compute_bindings::PipelineOrder::SingleRasterView,
                ..
            ))
        )
    {
        return PhaseCommand::Other;
    }
    // IA must assemble this one primitive before it can write color. A root
    // buffer can name those same bytes during shading: keep those uses separate.
    let mut shader = Default::default();
    state.bindings.shader_buffers::<false>(&mut shader);
    PhaseCommand::SingleDraw(shader)
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn draw(
    list: &List,
    vertices: u32,
    instances: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    let mut state = recording(list);
    if state.can_record_command(|s| draw_command(s, vertices, instances, false)) {
        // SAFETY: `native` is the list's open native list, and the draw takes values only.
        state.draw(list, vertices != 0 && instances != 0, |native| unsafe {
            native.DrawInstanced(vertices, instances, start_vertex, start_instance);
            static FIRST: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FIRST, || {
                format!("recorded DrawInstanced list={list:p} vertices={vertices} instances={instances}")
            });
        });
    }
}

// Series slot 126 takes a base rate and two D3D12_SHADING_RATE_COMBINERs.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn shading_rate(
    list: &List,
    rate: D3D12_SHADING_RATE,
    combiners: *const D3D12_SHADING_RATE_COMBINER,
) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if !matches!(rate, D3D12_SHADING_RATE_1X1 | D3D12_SHADING_RATE_1X2 | D3D12_SHADING_RATE_2X1 |
        D3D12_SHADING_RATE_2X2 | D3D12_SHADING_RATE_2X4 | D3D12_SHADING_RATE_4X2 | D3D12_SHADING_RATE_4X4)
        // SAFETY: `combiners` is non-null here and points at the two combiners the call takes (the proxy
        // contract).
        || (!combiners.is_null() && unsafe { std::slice::from_raw_parts(combiners, 2) }.iter()
            .any(|op| !(0..=4).contains(&op.0)))
    {
        state.error = E_INVALIDARG;
        return;
    }
    let native = match state.native().cast::<ID3D12GraphicsCommandList5>() {
        Ok(native) => native,
        Err(error) => {
            state.error = error.code();
            return;
        }
    };
    // SAFETY: `combiners` is non-null here and points at the two combiners the call takes (the proxy
    // contract).
    let saved_combiners =
        (!combiners.is_null()).then(|| unsafe { *combiners.cast::<[D3D12_SHADING_RATE_COMBINER; 2]>() });
    state.graphics_state.shading_rate = Some((rate, saved_combiners));
    // SAFETY: `combiners` is null or two combiners (the proxy contract), and `native` is open.
    unsafe { native.RSSetShadingRate(rate, (!combiners.is_null()).then_some(combiners)) };
}

// SET_CONTEXT_REG DB_RENDER_OVERRIDE.FORCE_SHADER_Z_ORDER tells the DB to
// obey the bound shader's Z_ORDER. The translated PS carries the observable
// ordering in DXIL, including earlydepthstencil for early-depth color shaders.
// Desktop D3D12 always honors this shader contract; it has no dynamic override.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn force_shader_depth_order(list: &List, enable: u32) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if enable > 1 || state.list_type != D3D12_COMMAND_LIST_TYPE_DIRECT {
        state.error = E_INVALIDARG;
        return;
    }
    static MODES: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    crate::diagnostics::log_once(&MODES[enable as usize], || {
        format!("SetPixelShaderDepthForceZOrderX({enable}): bound pixel shader controls depth ordering")
    });
}

// SetSampleMaskX programs an additional 16-bit coverage mask per pixel in a
// 2x2 quad. Enabling every sample preserves the coverage of the bound PSO.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn sample_mask(list: &List, mask: u64) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    // A mask that differs between the four pixels of a quad, such as the
    // checkerboard 0x0000ffffffff0000, has no desktop equivalent: the host has
    // one pipeline sample mask for every pixel. Draw with full coverage. Pixels
    // the title meant to leave untouched are shaded too. Failing the list here
    // would poison the queue and fail the title's Present.
    if mask != u64::MAX {
        let mut masks = IGNORED_MASKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(message) = ignored_mask(&mut masks, mask) {
            crate::diagnostics::log(&message);
        }
    }
}

/// How often each quad mask `sample_mask` ignored was set.
static IGNORED_MASKS: std::sync::Mutex<std::collections::BTreeMap<u64, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The masks counted one by one. Past these, the rest share one count.
const COUNTED_MASKS: usize = 64;

/// Count one ignored mask. Returns the line to log the first time a mask is set
/// and whenever its count reaches a power of two, so every mask a title uses is
/// seen with how often it was used.
fn ignored_mask(masks: &mut std::collections::BTreeMap<u64, u64>, mask: u64) -> Option<String> {
    let key = if masks.contains_key(&mask) || masks.len() < COUNTED_MASKS { mask } else { u64::MAX };
    let count = masks.entry(key).or_insert(0);
    *count += 1;
    let count = *count;
    count.is_power_of_two().then(|| {
        if key == u64::MAX {
            format!("SetSampleMaskX: {count} other quad masks ignored; drawing with full coverage")
        } else {
            format!("SetSampleMaskX quad mask {mask:#018x} ignored ({count} times); drawing with full coverage")
        }
    })
}

// FD3D12CommandContext::RHIDispatchMeshShader calls slot 127 at Frosty
// RVA 0x578f241 with X/Y/Z group counts in the standard register order.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn dispatch_mesh(list: &List, x: u32, y: u32, z: u32) {
    let mut state = recording(list);
    if !state.can_record() {
        return;
    }
    if x.max(y).max(z) > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION
        || u64::from(x) * u64::from(y) * u64::from(z) > 1 << 22
        || !matches!(state.list_type, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_BUNDLE)
    {
        state.error = E_INVALIDARG;
        return;
    }
    let Some(native) = state.mesh().cloned() else {
        state.error = windows::Win32::Foundation::E_NOINTERFACE;
        return;
    };
    // SAFETY: `native` is the list's open mesh list, and the dispatch takes values only.
    state.draw(list, x != 0 && y != 0 && z != 0, |_| unsafe { native.DispatchMesh(x, y, z) });
    static FIRST_MESH: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST_MESH, || format!("recorded Xbox slot 127 DispatchMesh ({x}, {y}, {z})"));
}

// Frosty's RHIDrawIndexedPrimitive chooses DXGI_FORMAT_R16_UINT or R32_UINT
// at RVA 0x578ec32 and sends the packed GPU address, size and format to slot 47.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn index_buffer(list: &List, view: *const D3D12_INDEX_BUFFER_VIEW) {
    let mut state = recording(list);
    if state.prepare_state() {
        // SAFETY: `view` is null or an index buffer view (the proxy contract).
        let mut host = unsafe { view.as_ref() }.copied();
        if let Some(v) = &mut host {
            let Some(address) = super::compute::address(list, &mut state, v.BufferLocation, v.SizeInBytes.into())
            else {
                return;
            };
            v.BufferLocation = address;
        }
        state.graphics_state.index_buffer = host;
        // SAFETY: the list's native list is open, and the view is a local or null.
        unsafe { state.native().IASetIndexBuffer(host.as_ref().map(core::ptr::from_ref)) };
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn vertex_buffers(
    list: &List,
    start: u32,
    count: u32,
    views: *const D3D12_VERTEX_BUFFER_VIEW,
) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    if start > D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT || count > D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT - start {
        state.error = E_INVALIDARG;
        return;
    }
    if views.is_null() || count == 0 {
        if views.is_null() {
            for slot in start as usize..(start + count) as usize {
                state.graphics_state.vertex_buffers[slot] = None;
            }
        }
        let cmd = state.native();
        // SAFETY: `views` is null or `count` zero here, so the call reads no views (the proxy contract);
        // `cmd` is open.
        unsafe { (cmd.vtable().IASetVertexBuffers)(cmd.as_raw(), start, count, views) };
        return;
    }
    let mut translated = [D3D12_VERTEX_BUFFER_VIEW::default(); D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT as usize];
    let host = &mut translated[..count as usize];
    // SAFETY: `views` is non-null with a non-zero `count` here and holds `count` views (the proxy contract).
    host.copy_from_slice(unsafe { core::slice::from_raw_parts(views, count as usize) });
    for v in host.iter_mut() {
        let Some(address) = super::compute::address(list, &mut state, v.BufferLocation, v.SizeInBytes.into()) else {
            return;
        };
        v.BufferLocation = address;
    }
    for (i, &v) in host.iter().enumerate() {
        state.graphics_state.vertex_buffers[start as usize + i] = Some(v);
    }
    // SAFETY: the list's native list is open, and `host` is a local slice of views.
    unsafe { state.native().IASetVertexBuffers(start, Some(host)) };
}

// Slot 13 at Frosty RVA 0x578ecf6 uses the desktop five-argument ordering.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn draw_indexed(
    list: &List,
    indices: u32,
    instances: u32,
    first: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let mut state = recording(list);
    if state.can_record_command(|s| draw_command(s, indices, instances, true)) {
        // SAFETY: `native` is the list's open native list, and the draw takes values only.
        state.draw(list, indices != 0 && instances != 0, |native| unsafe {
            native.DrawIndexedInstanced(indices, instances, first, base_vertex, first_instance);
            static FIRST: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FIRST, || {
                format!("recorded DrawIndexedInstanced list={list:p} indices={indices} instances={instances}")
            });
        });
    }
}

// Frosty's ApplyState records these output-merger values at RVAs 0x57f0356 and 0x57f0398.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn blend_factor(list: &List, factor: *const f32) {
    let mut state = recording(list);
    if state.prepare_state() {
        // Direct3D specifies NULL BlendFactor as [1.0, 1.0, 1.0, 1.0]. Pass an
        // explicit pointer to the host because some drivers dereference it.
        let saved = if factor.is_null() {
            [1.0; 4]
        } else {
            // SAFETY: `factor` is non-null here and points at four floats (the proxy contract).
            unsafe { *factor.cast::<[f32; 4]>() }
        };
        state.graphics_state.blend_factor = Some(saved);
        // SAFETY: the list's native list is open, and `saved` is a local.
        unsafe { state.native().OMSetBlendFactor(Some(&saved)) };
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn stencil_ref(list: &List, reference: u32) {
    let mut state = recording(list);
    if state.prepare_state() {
        state.graphics_state.stencil_ref = Some(reference);
        // SAFETY: the list's native list is open, and the call takes values only.
        unsafe { state.native().OMSetStencilRef(reference) };
    }
}

// ApplyState loads the depth minimum and maximum into XMM1/XMM2 before the
// slot 68 call returning at title RVA 0x57f03ed.
/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn depth_bounds(list: &List, minimum: f32, maximum: f32) {
    let mut state = recording(list);
    if !state.prepare_state() {
        return;
    }
    match state.extended().cloned() {
        Some(native) => {
            state.graphics_state.depth_bounds = Some((minimum, maximum));
            // SAFETY: the list's extended native list is open, and the call takes values only.
            unsafe { native.OMSetDepthBounds(minimum, maximum) };
        }
        None => state.error = windows::Win32::Foundation::E_NOINTERFACE,
    }
}

#[cfg(test)]
#[path = "../tests/commands/graphics.rs"]
mod tests;
