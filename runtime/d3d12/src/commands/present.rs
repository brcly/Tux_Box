//! Presenting the title's frames.
use super::*;

/// # Safety
///
/// The proxy contract (`proxy` module docs): the PresentX arguments, as `present_planes` describes them.
pub(super) unsafe extern "system" fn present<const SERIES: bool>(
    queue: &Queue,
    count: u32,
    planes: *const PresentPlane,
    params: *const PresentParameters,
) -> HRESULT {
    crate::device::placement::FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the planes and parameters are the title's PresentX arguments (the proxy contract), as
    // `present_planes` requires.
    let result = unsafe { present_planes::<SERIES>(queue, count, planes, params) };
    if result.is_err() {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&FIRST, || format!("PresentX failed planes={count} HRESULT={:#010x}", result.0));
        if result == windows::Win32::Graphics::Dxgi::DXGI_ERROR_ACCESS_LOST {
            // The desktop window was closed. A console title has no such event
            // and would otherwise wait for this frame's flip until its own
            // watchdog fires. Treat the close as a request to quit.
            crate::diagnostics::log_once(&std::sync::Once::new(), || {
                "presentation window closed; exiting title".into()
            });
            use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            // SAFETY: the pseudo-handle names this process; ending it is the intended response to a closed
            // window.
            let _ = unsafe { TerminateProcess(GetCurrentProcess(), 0) };
        }
        // A rejected present still ends this frame for the title's pacing.
        if count >= 1
            // SAFETY: `planes` is null or holds `count >= 1` planes (the proxy contract).
            && let Some(plane) = unsafe { planes.as_ref() }
        {
            // SAFETY: `parent(&queue.parent)` is the queue's live guest device (commands module docs).
            unsafe { device::frame_events::display_flip(parent(&queue.parent), plane.token) };
        }
    }
    result
}

/// Several planes. Only the retail record has a size that lets a second plane follow it.
///
/// # Safety
///
/// As `present_planes`, with `count >= 2` full plane records.
unsafe fn present_composed(
    queue: &Queue,
    count: u32,
    planes: *const PresentPlane,
    params: Option<&PresentParameters>,
    previous: &mut page_mapping::QueueActivity,
) -> HRESULT {
    use crate::present::{Layer, MAX_LAYERS};
    if count as usize > MAX_LAYERS {
        return E_NOTIMPL;
    }
    // SAFETY: `planes` holds `count >= 2` retail records (`# Safety`).
    let plane = unsafe { &*planes };
    let mut layers = Vec::with_capacity(count as usize);
    let mut textures = Vec::new();
    for index in 0..count as usize {
        // SAFETY: `planes` holds `count` full records (`# Safety`), and `index < count`.
        let full = unsafe { &*planes.cast::<RetailPresentPlane>().add(index) };
        let prefix = &full.prefix;
        if prefix.resource_count == 0 || prefix.resources.is_null() {
            // A later plane without a texture shows nothing.
            if index != 0 {
                continue;
            }
            return E_INVALIDARG;
        }
        if prefix.resource_count != 1 {
            return E_NOTIMPL;
        }
        // SAFETY: the plane's one resource pointer is a live guest resource (`# Safety`), and
        // `parent(&queue.parent)` is the queue's live guest device (commands module docs).
        let Some(resource) = (unsafe { device::resource_proxy(*prefix.resources, parent(&queue.parent)) }) else {
            return E_INVALIDARG;
        };
        if let Some(texture) = resource.state.placed().filter(|texture| texture.has_page_table()) {
            textures.push(texture.clone());
        }
        let source = &resource.native;
        // SAFETY: the source rectangle is null or one rectangle (`# Safety`).
        let from = unsafe { full.source_rects.as_ref() }.copied();
        // SAFETY: the destination is null or four floats (`# Safety`).
        let to = unsafe { full.destination.as_ref() }.copied();
        static SEEN: [std::sync::Once; MAX_LAYERS] = [const { std::sync::Once::new() }; MAX_LAYERS];
        // SAFETY: `source` is a live native resource; `GetDesc` only reads it.
        let desc = unsafe { source.GetDesc() };
        crate::diagnostics::log_once(&SEEN[index], || {
            format!(
                "present plane {index} of {count} {}x{} format {} token {} source {from:?} destination {to:?} color {} flags {} parameters {params:?}",
                desc.Width, desc.Height, desc.Format.0, prefix.token, full.color_space, full.flags
            )
        });
        layers.push(Layer { source, from, to });
    }
    let result = present_layers(queue, previous, &layers, textures);
    if result == S_OK {
        frame_heartbeat(plane.token);
    }
    // Frame pacing must advance even if the host present failed.
    // SAFETY: `parent(&queue.parent)` is the queue's live guest device (commands module docs).
    unsafe { device::frame_events::display_flip(parent(&queue.parent), plane.token) };
    result
}

/// Say every ten seconds how many frames reached the screen.
pub(super) fn frame_heartbeat(token: u64) {
    static FRAMES: Mutex<Option<(std::time::Instant, u64, u64)>> = Mutex::new(None);
    let mut state = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let (since, recent, total) = state.get_or_insert_with(|| (std::time::Instant::now(), 0, 0));
    *recent += 1;
    *total += 1;
    let elapsed = since.elapsed().as_secs_f32();
    if elapsed >= 10.0 {
        crate::diagnostics::log(&format!(
            "presented {recent} frames in {elapsed:.0}s, {total} in total, token={token}"
        ));
        *since = std::time::Instant::now();
        *recent = 0;
    }
}

/// # Safety
///
/// `planes` must be null or hold `count` plane records, full records on Series or when `params` is non-null, each with
/// `resource_count` live guest resource pointers; `params` must be null or one parameter record.
unsafe fn present_planes<const SERIES: bool>(
    queue: &Queue,
    count: u32,
    planes: *const PresentPlane,
    params: *const PresentParameters,
) -> HRESULT {
    let mut submitted = queue.state.submission.lock().unwrap_or_else(|e| e.into_inner());
    let mut previous = mem::replace(&mut *submitted, page_mapping::QueueActivity::Work);
    let hr = HRESULT(queue.state.placement.error.load(Ordering::Acquire));
    if hr.is_err() {
        return hr;
    }
    if queue.state.kind != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return E_NOTIMPL;
    }
    if count == 0 || planes.is_null() || (SERIES && count > 2) {
        return E_INVALIDARG;
    }
    // SAFETY: `params` is null or one parameter record (`# Safety`).
    let params = unsafe { params.as_ref() };
    if params.is_some_and(|p| !(0.0..=100.0).contains(&p.immediate_threshold_percent)) {
        return E_INVALIDARG;
    }
    let full_planes = SERIES || params.is_some();
    if count > 1 {
        if !full_planes {
            return E_NOTIMPL;
        }
        // SAFETY: the full plane layout applies, and `count >= 2` (`# Safety`).
        return unsafe { present_composed(queue, count, planes, params, &mut previous) };
    }
    // SAFETY: `planes` is non-null with a non-zero `count` (checked above) and holds `count` planes (`#
    // Safety`).
    let plane = unsafe { &*planes };
    if plane.resource_count == 0 || plane.resources.is_null() {
        return E_INVALIDARG;
    }
    if plane.resource_count != 1 {
        return E_NOTIMPL;
    }
    // SAFETY: the plane's one resource pointer is a live guest resource (`# Safety`), and
    // `parent(&queue.parent)` is the queue's live guest device (commands module docs).
    let Some(resource) = (unsafe { device::resource_proxy(*plane.resources, parent(&queue.parent)) }) else {
        return E_INVALIDARG;
    };
    let source = &resource.native;
    if full_planes {
        // SAFETY: the full plane layout applies (`# Safety`).
        let full = unsafe { &*planes.cast::<RetailPresentPlane>() };
        // SAFETY: `source` is a live native resource; `GetDesc` only reads it.
        let desc = unsafe { source.GetDesc() };
        // SAFETY: the source rectangle is null or one rectangle (`# Safety`).
        let rect = unsafe { full.source_rects.as_ref() };
        // SAFETY: the destination is null or four floats (`# Safety`).
        let destination = unsafe { full.destination.as_ref() };
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&FIRST, || {
            format!(
                "present plane {}x{} source {rect:?} destination {destination:?} color {} parameters {params:?}",
                desc.Width, desc.Height, full.color_space
            )
        });
        if rect.is_some_and(|r| {
            r.left != 0
                || r.top != 0
                || u64::try_from(r.right).ok() != Some(desc.Width)
                || r.bottom.cast_unsigned() != desc.Height
        }) || destination.is_some_and(|r| *r != [0.0, 0.0, 1.0, 1.0])
            || full.color_space != 0
            || (!SERIES && full.scale_filter != 0)
            || full.extension_count != 0
            || full.flags != 0
            || params.is_some_and(|p| p.view_count > 1 || p.extension_count != 0 || p.flags != 0)
        {
            return E_NOTIMPL;
        }
    }
    let layers = [crate::present::Layer { source, from: None, to: None }];
    let textures = resource.state.placed().filter(|texture| texture.has_page_table()).cloned().into_iter().collect();
    let result = present_layers(queue, &mut previous, &layers, textures);
    if result == S_OK {
        frame_heartbeat(plane.token);
    }
    // Frame pacing must advance even if the host present failed; the title
    // otherwise waits forever for this token's flip.
    // SAFETY: `parent(&queue.parent)` is the queue's live guest device (commands module docs).
    unsafe { device::frame_events::display_flip(parent(&queue.parent), plane.token) };
    if result == S_OK {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static EARLY: [std::sync::Once; 4] = [const { std::sync::Once::new() }; 4];
        if COUNT.load(Ordering::Relaxed) < EARLY.len() {
            let index = COUNT.fetch_add(1, Ordering::Relaxed);
            if let Some(site) = EARLY.get(index) {
                crate::diagnostics::log_once(site, || {
                    // SAFETY: the plane's resources array is non-null and has one entry (checked above).
                    format!("completed PresentX #{} token={} source={:p}", index + 1, plane.token, unsafe {
                        *plane.resources
                    })
                });
            }
        }
    }
    result
}

/// Prepare the presented image at the point that its native list is submitted.
/// Swap-chain pacing and DXGI Present can block and must stay outside the
/// placement submission lock so another queue can satisfy the title's waits.
fn present_layers(
    queue: &Queue,
    previous: &mut page_mapping::QueueActivity,
    layers: &[crate::present::Layer<'_>],
    mut textures: Vec<Arc<Texture>>,
) -> HRESULT {
    queue.state.presentation.present(&queue.native, layers, |list| {
        let execute = || {
            // SAFETY: the presentation session holds its closed list and allocator.
            unsafe { queue.state.placement.trace.list(&queue.native, "present composition", &list, 0) };
            Ok(())
        };
        if textures.is_empty() {
            return execute();
        }
        let owner = parent(&queue.parent);
        // SAFETY: the queue retains its controlling device.
        let device = unsafe { &*owner.cast::<device::Device>() };
        device.state.gpu_mappings.refresh(device)?;
        let mut tally = crate::submit_profile::Tally::new();
        // SAFETY: owner is the controlling device of this queue. Only the copy
        // or composition of these planes reads the placed textures here.
        let result = unsafe {
            placement::submit(
                owner,
                &queue.native,
                &queue.state.placement,
                &mut textures,
                &mut Vec::new(),
                &[],
                &[],
                &[],
                &[],
                super::BufferCopies::default(),
                &Default::default(),
                &[],
                None,
                || page_mapping::guest_gate_open(queue),
                || previous.retired(queue),
                &mut tally,
                |_, _| execute(),
            )
        };
        tally.finish();
        result
    })
}
