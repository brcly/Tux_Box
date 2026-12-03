//! Xbox device slot 86. Standard x64 state subobjects use desktop D3D12 layout;
//! the console also appends a stencil subobject and embeds guest object handles.
use super::{Device, Out, compute, identity, rectangle, shader_cache, stencil, wrap_pageable};
use crate::proxy::check_output;
use core::{ffi::c_void, mem::MaybeUninit, ptr, slice};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
use windows::core::{GUID, HRESULT, Interface};

mod heavy_stages;
mod pso_cache;
use heavy_stages::largest_heavy_stage_lock;
mod root_trace;
pub(super) use pso_cache::purge_device;
use root_trace::{multi_table_trace, raster_root_diagnostic, report_pairing, unresolved_reason};

// In the packaged mesh builder at RVA 0x57577d0, Xbox AS and MS are one
// lower than the corresponding desktop subobject tags.
const AMPLIFICATION_X: i32 = 23;
const MESH_X: i32 = 24;
const STENCIL_X: i32 = 26;

fn subobject<T>() -> (usize, usize) {
    let payload = size_of::<u32>().next_multiple_of(align_of::<T>());
    (payload, (payload + size_of::<T>()).next_multiple_of(align_of::<usize>()))
}

/// Whether a subobject holds shader bytecode.
pub(super) fn is_shader(tag: i32) -> bool {
    matches!(tag, 1..=6 | AMPLIFICATION_X | MESH_X)
        || tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0
        || tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0
}

pub(super) fn layout(tag: i32) -> Option<(usize, usize)> {
    Some(match tag {
        0 => subobject::<*mut c_void>(), // root signature
        1..=6 | AMPLIFICATION_X | MESH_X => subobject::<D3D12_SHADER_BYTECODE>(),
        7 => subobject::<D3D12_STREAM_OUTPUT_DESC>(),
        8 => subobject::<D3D12_BLEND_DESC>(),
        9 | 13 | 14 | 16 | 18 | 20 => subobject::<u32>(), // mask, strip cut, topology, DSV, node, flags
        10 => subobject::<D3D12_RASTERIZER_DESC>(),
        11 => subobject::<D3D12_DEPTH_STENCIL_DESC>(),
        12 => subobject::<D3D12_INPUT_LAYOUT_DESC>(),
        15 => subobject::<D3D12_RT_FORMAT_ARRAY>(),
        17 => subobject::<DXGI_SAMPLE_DESC>(),
        19 => subobject::<D3D12_CACHED_PIPELINE_STATE>(),
        21 => subobject::<D3D12_DEPTH_STENCIL_DESC1>(),
        22 => subobject::<D3D12_VIEW_INSTANCING_DESC>(),
        STENCIL_X => (8, 32),
        _ => return None,
    })
}

// The retail builder at RVA 0x57572f0 repeats depth/stencil masks and per-face
// enables at the end of the stream. Dropping that record preserves state only
// when it agrees with DEPTH_STENCIL1 and all extra state fields are inactive.
/// # Safety
///
/// `payload` must point to 18 readable bytes.
unsafe fn equivalent_stencil(payload: *const u8, depth: &D3D12_DEPTH_STENCIL_DESC1) -> bool {
    let enabled = u8::from(depth.StencilEnable.as_bool());
    let mut expected = [0; 18];
    expected[12..18].copy_from_slice(&[depth.StencilReadMask, depth.StencilWriteMask, 0, 0, enabled, enabled]);
    // SAFETY: the caller guarantees 18 readable bytes at `payload` (`# Safety`); the read is unaligned.
    unsafe { payload.cast::<[u8; 18]>().read_unaligned() == expected }
}

fn stream_label(original: &[Option<(&[u8], Option<usize>)>; 8]) -> String {
    const NAMES: [&str; 8] = ["VS", "PS", "DS", "HS", "GS", "CS", "AS", "MS"];
    let mut label = String::new();
    for (name, stage) in NAMES.iter().zip(original) {
        let Some((code, _)) = stage else { continue };
        let Some(hash) = shader_cache::source_digest(code) else { continue };
        if !label.is_empty() {
            label.push(' ');
        }
        label.push_str(name);
        label.push(' ');
        label.push_str(&hash[..8]);
    }
    if label.is_empty() { "stream".to_string() } else { label }
}

/// # Safety
///
/// `desc` must describe the title's stream: `pPipelineStateSubobjectStream` readable for `SizeInBytes` bytes,
/// and every pointer in it valid for this call, with a root field null or a live guest root signature (the
/// proxy contract).
pub(super) unsafe fn create(
    device: &Device,
    desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    pipeline: &mut compute::PipelineData,
) -> windows::core::Result<ID3D12PipelineState> {
    let host = device.state.pipeline_device.as_ref().ok_or(E_NOINTERFACE)?;
    let mut size = desc.SizeInBytes;
    let input = desc.pPipelineStateSubobjectStream.cast::<u8>();
    if input.is_null() {
        return Err(E_POINTER.into());
    }
    // A compute stage below may be translated with native double adds.
    super::shader_cache::note_host_doubles(super::host_profile::doubles(device));
    // Even a stream containing every supported subobject once fits in 4 KiB.
    if size == 0 || size > 4096 || !size.is_multiple_of(size_of::<usize>()) || !input.cast::<usize>().is_aligned() {
        return Err(E_INVALIDARG.into());
    }
    // Guest structures can have uninitialized alignment padding. Copy their
    // representation verbatim and only interpret the fields selected by tags.
    let (gs_offset, gs_size) = subobject::<D3D12_SHADER_BYTECODE>();
    let mut storage = vec![MaybeUninit::<usize>::uninit(); (size + gs_size) / size_of::<usize>()];
    let output = storage.as_mut_ptr().cast::<u8>();
    // SAFETY: `input` was checked non-null and the title's stream is readable for `size` bytes (`# Safety`);
    // `storage` is a fresh allocation of `size + gs_size` bytes.
    unsafe { ptr::copy_nonoverlapping(input, output, size) };
    let mut depth: *mut D3D12_DEPTH_STENCIL_DESC1 = ptr::null_mut();
    let mut formats: *mut D3D12_RT_FORMAT_ARRAY = ptr::null_mut();
    let mut blend: *mut D3D12_BLEND_DESC = ptr::null_mut();
    let mut samples = 1;
    let mut rectangles = false;
    let mut stream_output = false;
    let mut geometry_record = ptr::null_mut::<D3D12_SHADER_BYTECODE>();
    let mut stages = Vec::new();
    let mut original = [None; 8];
    let mut fields = [None; 8];
    let mut root_record = None;
    let mut guest_root = None;
    // Where a replay has to put the addresses this stream holds.
    let mut graphics_root = None;
    // The title's root itself, to tell a reflected root from the title's by payload.
    let mut title_root = None;
    // The root a raster pipeline really uses when it is not the title's: a
    // reflected table root replaces it in the stream, and a record must keep
    // that one, or its replay asks for resources the root does not carry.
    let mut used_root: Option<Vec<u8>> = None;
    let mut graphics_layout = None;
    let mut graphics_output = None;
    let mut node_mask = 0;
    let mut seen = 0u32;
    let mut at = 0;
    while at < size {
        // Each validated subobject begins on an x64 pointer boundary.
        // SAFETY: `at < size`, and `storage` holds more than `size` bytes, so `record` stays inside it.
        let record = unsafe { output.add(at) };
        // SAFETY: `record` is inside `storage` at a multiple of 8 (every subobject size is), with at least 8
        // bytes left, so the tag read is aligned and in bounds.
        let tag = unsafe { record.cast::<i32>().read() };
        let (offset, bytes) = layout(tag).ok_or(E_NOTIMPL)?;
        if bytes > size - at || seen & (1 << tag) != 0 {
            return Err(E_INVALIDARG.into());
        }
        seen |= 1 << tag;
        // SAFETY: `layout(tag)` puts `offset` inside the record, and `bytes <= size - at` was checked above,
        // so `payload` stays inside `storage`.
        let payload = unsafe { record.add(offset) };
        match tag {
            0 => {
                let handle = payload.cast::<*mut c_void>();
                let root =
                    // SAFETY: `handle` is this record's root field inside `storage`, holding the title's root
                    // pointer: null or a live guest object (`# Safety`); `device` is the guest device
                    // creating the pipeline, as `root_proxy` requires.
                    unsafe { compute::root_proxy(handle.read(), identity(device).as_raw()) }?;
                root_record = Some(handle);
                graphics_root = root.map(|p| (p.state.serialized(), at + offset));
                title_root = root.map(|p| &p.state);
                guest_root = root.map(|p| &p.state);
                // The guest keeps its root (and therefore this native interface)
                // alive until CreatePipelineState returns.
                // SAFETY: `handle` is the record's aligned pointer field inside the writable `storage`.
                unsafe { handle.write(root.map_or(ptr::null_mut(), |p| p.native.as_raw())) };
            }
            1..=6 | AMPLIFICATION_X | MESH_X => {
                let index = match tag {
                    AMPLIFICATION_X | MESH_X => {
                        let native = if tag == AMPLIFICATION_X {
                            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
                        } else {
                            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
                        };
                        // SAFETY: `record` is this record's aligned tag inside the writable `storage`.
                        unsafe { record.cast::<i32>().write(native.0) };
                        usize::try_from(6 + tag - AMPLIFICATION_X).expect("AS or MS")
                    }
                    _ => usize::try_from(tag - 1).expect("a shader tag of 1 to 6"),
                };
                // SAFETY: `payload` is the record's aligned D3D12_SHADER_BYTECODE inside `storage`, and
                // nothing else refers to it while `shader` lives.
                let shader = unsafe { &mut *payload.cast::<D3D12_SHADER_BYTECODE>() };
                if tag == 5 {
                    geometry_record = shader;
                }
                if shader.BytecodeLength != 0 {
                    if shader.pShaderBytecode.is_null() || shader.BytecodeLength > isize::MAX as usize {
                        return Err(E_INVALIDARG.into());
                    }
                    // SAFETY: the length was checked above and the pointer non-null; the title's bytecode is
                    // readable for that length (`# Safety`).
                    let code = unsafe { slice::from_raw_parts(shader.pShaderBytecode.cast(), shader.BytecodeLength) };
                    const NAMES: [&str; 8] = ["VS", "PS", "DS", "HS", "GS", "CS", "AS", "MS"];
                    crate::failures::stage(NAMES[index], code.as_ptr(), code.len());
                    fields[index] = Some(ptr::from_mut(shader));
                    let compiled = match tag {
                        1 | 2 | AMPLIFICATION_X | MESH_X => None,
                        _ => shader_cache::prepared(code),
                    };
                    original[index] = Some((code, compiled.as_ref().map(|_| stages.len())));
                    if let Some(compiled) = compiled {
                        shader.pShaderBytecode = compiled.as_ptr().cast();
                        shader.BytecodeLength = compiled.len();
                        stages.push(compiled);
                    }
                }
            }
            16 => {
                // Depth-stencil format; Scarlett-only depth formats use a host family.
                let format = payload.cast::<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>();
                // SAFETY: `format` is the record's aligned 4-byte field inside the writable `storage`.
                unsafe { format.write(super::format::host_format(format.read())) };
            }
            7 => {
                let output = payload.cast::<D3D12_STREAM_OUTPUT_DESC>();
                // SAFETY: `output` is the record's aligned D3D12_STREAM_OUTPUT_DESC inside `storage`.
                stream_output = unsafe { (*output).NumEntries != 0 };
                graphics_output = Some((output.cast_const(), at + offset));
            }
            8 => blend = payload.cast(),
            // SAFETY: `payload` is the record's aligned 4-byte field inside `storage`.
            14 if unsafe { payload.cast::<i32>().read() } == rectangle::PIPELINE_TYPE => {
                rectangles = true;
                // SAFETY: `payload` is the record's aligned 4-byte field inside the writable `storage`.
                unsafe { payload.cast::<i32>().write(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0) };
            }
            15 => {
                formats = payload.cast();
                // SAFETY: `formats` is the record's aligned D3D12_RT_FORMAT_ARRAY inside `storage`, with no
                // other reference to it.
                let targets = unsafe { &mut *formats };
                let mut none = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
                super::format::host_targets(&mut targets.RTFormats, &mut none);
            }
            // SAFETY: `payload` is the record's aligned DXGI_SAMPLE_DESC inside `storage`.
            17 => samples = unsafe { (*payload.cast::<DXGI_SAMPLE_DESC>()).Count },
            // SAFETY: `payload` is the record's aligned 4-byte field inside `storage`.
            18 => node_mask = unsafe { payload.cast::<u32>().read() },
            12 => graphics_layout = Some((payload.cast::<D3D12_INPUT_LAYOUT_DESC>().cast_const(), at + offset)),
            // Cached native Xbox PSOs are hints, specific to the console driver.
            // SAFETY: `payload` is the record's aligned D3D12_CACHED_PIPELINE_STATE inside the writable
            // `storage`.
            19 => unsafe { payload.cast::<D3D12_CACHED_PIPELINE_STATE>().write(Default::default()) },
            21 => depth = payload.cast(),
            // SAFETY: tag 22 starts with the aligned ViewInstanceCount in D3D12_VIEW_INSTANCING_DESC.
            22 => pipeline.multiple_raster_views = unsafe { payload.cast::<u32>().read() > 1 },
            STENCIL_X => {
                // SAFETY: `depth` is null or the DEPTH_STENCIL1 record inside `storage`, only read here.
                let depth = unsafe { depth.as_ref() }.ok_or(E_NOTIMPL)?;
                // SAFETY: `payload` is the STENCIL_X record's payload inside `storage`; its layout leaves 24
                // bytes, more than the 18 `equivalent_stencil` reads.
                if at + bytes != size || !unsafe { equivalent_stencil(payload, depth) } {
                    return Err(E_NOTIMPL.into());
                }
                size = at;
                break;
            }
            _ => {}
        }
        at += bytes;
    }

    let guest_compute = original[5].map(|(shader, _)| shader);
    // Decided from the title's own stages, before any of them is replaced.
    pipeline.image_writes = original
        .iter()
        .flatten()
        .try_fold(Vec::new(), |mut slots, (code, _)| {
            for slot in tuxbox_dxbc::image_writes::table_image_writes(code)? {
                if !slots.contains(&slot) {
                    slots.push(slot);
                }
            }
            Some(slots)
        })
        .map(Into::into);
    if let (Some((mesh, _)), Some(root), Some(field)) = (original[7], guest_root, root_record)
        && original[2..7].iter().all(Option::is_none)
        && original[0].is_none()
        && let Some(table) = super::mesh_table::chosen(
            &device.native,
            root,
            original[6].map(|(code, _)| code),
            mesh,
            original[1].map(|(pixel, _)| pixel),
            node_mask,
        )?
    {
        // SAFETY: `field` is this stream's root field inside the writable `storage`.
        unsafe { field.write(table.native.as_raw()) };
        pipeline.raster_table = Some(table);
    }
    // A table with the resource index map, or the stride table too, has every
    // stage translated on a root that holds them (`mesh_table::chosen`).
    let mapped = pipeline.raster_table.as_deref().map_or(shader_cache::MeshRoot::Title, super::mesh_table::root_gains);
    for (index, stage) in [(6, shader_cache::Stage::Amplification), (7, shader_cache::Stage::Mesh)] {
        let Some((code, _)) = original[index] else { continue };
        let compiled = shader_cache::mesh_stage(code, stage, guest_root.map(|root| root.payload()), mapped);
        if compiled.is_err()
            && let Some(root) = guest_root
        {
            super::compute_table::capture_stage_root(code, root);
        }
        if let Some(compiled) = compiled? {
            let field = fields[index].ok_or(E_INVALIDARG)?;
            // SAFETY: `field` comes from `fields`, which point at shader fields inside the live, writable
            // `storage`.
            unsafe { field.write(rectangle::bytecode(&compiled)) };
            original[index] = Some((code, Some(stages.len())));
            stages.push(compiled);
        }
    }

    let guest_pixel = original[1].map(|(pixel, _)| pixel);
    pipeline.draw_trace = crate::diagnostics::RasterDraw::trace(
        original[0].map(|(vertex, _)| vertex),
        guest_pixel,
        shader_cache::source_digest,
    );
    if let Some(pixel) = guest_pixel
        && let Some(vertex) = original[0].map(|(code, _)| code)
        && let Some(root) = guest_root
        && let Some(filter) = std::env::var_os("TUXBOX_CAPTURE_RASTER_PAIR")
        && let Some(filter) = filter.to_str()
        && shader_cache::source_digest(pixel)
            .is_some_and(|digest| filter.split(',').any(|prefix| !prefix.is_empty() && digest.starts_with(prefix)))
    {
        super::compute_table::capture_stage_root(vertex, root);
        super::compute_table::capture_stage_root(pixel, root);
    }
    let mut rooted = [None, None];
    // A mesh pipeline's pixel stage runs under the guest root too (its
    // parameters are unchanged by the mesh table). Translate it against that
    // root, as a vertex/pixel pair is, so its constant buffers and views use the
    // root's registers rather than the root-less private space. Where the pixel
    // program reads a table at other slots than the root declares, the mesh
    // table carries a root that follows the program instead.
    if let (Some(root), Some((pixel, _)), Some(_)) = (guest_root, original[1], original[7])
        && original[0].is_none()
        && let Some(variant) = shader_cache::raster_with_root(
            pixel,
            pipeline.raster_table.as_ref().and_then(|table| table.pixel_root.as_ref()).unwrap_or(root).payload(),
        )
        && shader_cache::prepared(&variant).is_some()
    {
        rooted[1] = Some(variant);
    }
    // The console builds a sampler from literal words, so the title's root need
    // not hold that state; the translation binds a literal only to a static
    // sampler with the same state, or, when the program declares one sampler,
    // to that register whatever its state. Build the mesh table again with the
    // missing states as private static samplers, as the vertex/pixel roots do,
    // and keep the root as declared only if the program does not translate then.
    // Against a root with no static samplers the translation names private
    // samplers instead, which the root needs just the same.
    if original[0].is_none()
        && let (Some(root), Some((pixel, _)), Some((mesh, _)), Some(field), Some(table)) =
            (guest_root, original[1], original[7], root_record, pipeline.raster_table.as_ref())
        && let Some((extended, variant)) =
            super::mesh_table::with_samplers(&device.native, root, mesh, pixel, node_mask, table)
    {
        // SAFETY: `field` is this stream's root field inside the writable `storage`.
        unsafe { field.write(extended.native.as_raw()) };
        pipeline.raster_table = Some(extended);
        rooted[1] = Some(variant);
    }
    // A mesh pipeline's pixel stage that kept its root-less translation does not
    // write the heap write bitmap its table appends. Its draws count the whole
    // heap as written instead, as before the bitmap. Without a pixel stage the
    // bitmap stays: a mesh or amplification translation never indexes the
    // heap, so the empty bitmap is the whole truth.
    if original[0].is_none()
        && original[1].is_some()
        && rooted[1].is_none()
        && let Some(table) = pipeline.raster_table.as_mut().and_then(std::sync::Arc::get_mut)
    {
        table.heap_writes = None;
    }
    if let Some(root) = guest_root
        && original[0].is_some()
        && original[1].is_some()
        && (root_record.is_none() || original[2..].iter().any(Option::is_some))
    {
        raster_root_diagnostic(root.payload(), if root_record.is_none() { "no root record" } else { "extra stages" });
    }
    // A vertex stage with or without a pixel stage: a depth-only stream has
    // none, and its vertex stage still reads the pipeline root's tables.
    if let (Some(root), Some((vertex, _)), Some(field)) = (guest_root, original[0], root_record)
        && original[2..].iter().all(Option::is_none)
    {
        use super::compute_table::{Program, TableLayout};
        let pixel = original[1].map(|(pixel, _)| pixel);
        let exports_stencil = pixel.is_some_and(tuxbox_dxbc::exports_stencil_reference);
        // Roots with several tables were left to the guest root and the root-less
        // translations before their tables could be reflected. Keep that whenever
        // the reflected root cannot be built, or either stage has no translation
        // against it, so a pipeline that worked before is never refused now.
        let multi_table = tuxbox_dxbc::rootsig::parse_rts0(root.payload())
            .is_ok_and(|sig| tuxbox_dxbc::compute_table::leading_tables(&sig) > 1);
        let mut not_built = false;
        let layout =
            match super::compute_table::reflected(&device.native, root, Program::Raster { vertex, pixel }, node_mask) {
                Err(_) if multi_table => {
                    not_built = true;
                    TableLayout::Unsupported
                }
                layout => layout?,
            };
        let layout = match layout {
            // Stencil export is redirected after this, and draws refuse it with a
            // reflected table, so those pixel shaders keep the guest root.
            TableLayout::Original(_) | TableLayout::Reflected(_) if multi_table && exports_stencil => {
                multi_table_trace("stencil export, kept guest root");
                TableLayout::Unsupported
            }
            TableLayout::Original(_) | TableLayout::Reflected(_) if multi_table => {
                let payload = match &layout {
                    TableLayout::Reflected(table) => table.layout.payload(),
                    TableLayout::Unsupported | TableLayout::Original(_) => root.payload(),
                };
                let untranslated = [Some(vertex), pixel].into_iter().flatten().position(|source| {
                    shader_cache::raster_with_root(source, payload)
                        .is_none_or(|variant| shader_cache::prepared(&variant).is_none())
                });
                multi_table_trace(match (&layout, untranslated) {
                    (_, Some(0)) => "vertex untranslated, kept guest root",
                    (_, Some(_)) => "pixel untranslated, kept guest root",
                    (TableLayout::Reflected(_), None) => "reflected",
                    _ => "original",
                });
                if untranslated.is_none() { layout } else { TableLayout::Unsupported }
            }
            TableLayout::Unsupported if multi_table => {
                multi_table_trace(if not_built {
                    "root not built, kept guest root"
                } else {
                    unresolved_reason(root.payload(), vertex, pixel)
                });
                TableLayout::Unsupported
            }
            layout @ (TableLayout::Unsupported | TableLayout::Original(_) | TableLayout::Reflected(_)) => layout,
        };
        // A depth-only stream kept its root-less translation before its root was
        // reflected, and some work that way. Take the root only when the vertex
        // stage has a translation against it; otherwise the stream is built
        // exactly as before.
        let layout = match layout {
            TableLayout::Original(_) | TableLayout::Reflected(_) if pixel.is_none() => {
                let payload = match &layout {
                    TableLayout::Reflected(table) => table.layout.payload(),
                    TableLayout::Unsupported | TableLayout::Original(_) => root.payload(),
                };
                let translated = shader_cache::raster_with_root(vertex, payload)
                    .is_some_and(|variant| shader_cache::prepared(&variant).is_some());
                if translated { layout } else { TableLayout::Unsupported }
            }
            layout @ (TableLayout::Unsupported | TableLayout::Original(_) | TableLayout::Reflected(_)) => layout,
        };
        let root = match layout {
            TableLayout::Original(table) => {
                // Keep a corroborated raster footprint even when no register
                // needs renaming. Stencil redirection keeps its existing path.
                if !exports_stencil {
                    // SAFETY: `field` is this stream's root field inside `storage`.
                    let raw = unsafe { field.read() };
                    // SAFETY: the root field holds the native root signature this stream already selected,
                    // alive for this call; `from_raw_borrowed` only borrows it before the clone takes a
                    // reference.
                    let native = unsafe { ID3D12RootSignature::from_raw_borrowed(&raw) }.ok_or(E_POINTER)?.clone();
                    pipeline.raster_table = Some(table.with_root(native, root));
                }
                Some(root)
            }
            TableLayout::Reflected(table) => {
                let payload = table.layout.payload().to_vec();
                // A heap-indexed IDXEN access needs each slot's buffer stride:
                // retry on the same root with the stride table appended, as
                // the direct compute path does. Only a stage whose refusal
                // reason matches the missing stride (and whose translation
                // succeeds against that root) takes that retry.
                let untranslated = [Some(vertex), pixel].into_iter().flatten().any(|source| {
                    shader_cache::raster_with_root(source, &payload)
                        .is_none_or(|variant| shader_cache::prepared(&variant).is_none())
                });
                let strides_retry = if untranslated
                    && [Some(vertex), pixel]
                        .into_iter()
                        .flatten()
                        .any(|source| shader_cache::refused_for_heap_strides(source, &payload))
                {
                    let retry = super::compute_table::reflected_with_strides(
                        &device.native,
                        root,
                        Program::Raster { vertex, pixel },
                        node_mask,
                    )
                    .ok()
                    .and_then(|layout| match layout {
                        TableLayout::Reflected(strided) => Some(strided),
                        TableLayout::Unsupported | TableLayout::Original(_) => None,
                    });
                    retry.filter(|strided| {
                        let payload = strided.layout.payload().to_vec();
                        [Some(vertex), pixel].into_iter().flatten().all(|source| {
                            shader_cache::raster_with_root(source, &payload)
                                .is_some_and(|variant| shader_cache::prepared(&variant).is_some())
                        })
                    })
                } else {
                    None
                };
                let table = strides_retry.unwrap_or(table);
                // SAFETY: `field` is this stream's root field inside the writable `storage`.
                unsafe { field.write(table.native.as_raw()) };
                Some(&pipeline.raster_table.insert(table).layout)
            }
            TableLayout::Unsupported => {
                raster_root_diagnostic(root.payload(), "unsupported table layout");
                // Experimental: translate against the guest root unchanged. A
                // depth-only stream keeps its root-less translation.
                std::env::var_os("TUXBOX_RASTER_ROOT_FALLBACK").filter(|_| pixel.is_some()).map(|_| root)
            }
        };
        // A native root table can combine descriptors from both raster stages.
        if let Some(root) = root {
            // Compared like `CompiledRoot::matches`, by payload: the container
            // around it (hash, chunk order) can differ for the same root, as
            // the unchanged-root fallback above shows, and then the title's
            // bytes are kept. Recording the native bytes there would be harmless.
            if title_root.is_some_and(|title| title.payload() != root.payload()) {
                used_root = Some(root.serialized().to_vec());
            }
            for (i, source) in [Some(vertex), pixel].into_iter().enumerate() {
                rooted[i] = source.and_then(|source| shader_cache::raster_with_root(source, root.payload()));
            }
            // Which code each raster stage of this pipeline was built from: a
            // variant grafted onto the pipeline root, or the stage's own code.
            // A "Failed to remap" from dxil-spirv means the code in use names a
            // resource the root does not carry, so say which code that was.
            if crate::diagnostics::logging() {
                let stages = [(Some(vertex), rooted[0].as_deref()), (pixel, rooted[1].as_deref())];
                report_pairing(stages, root.payload());
            }
        }
    }
    for (i, variant) in rooted.iter().enumerate() {
        let Some((code, _)) = original[i] else {
            continue;
        };
        let source = variant.as_deref().unwrap_or(code);
        let Some(compiled) = shader_cache::prepared(source) else {
            if variant.is_some() {
                return Err(E_NOTIMPL.into());
            }
            continue;
        };
        let target = fields[i].ok_or(E_INVALIDARG)?;
        // SAFETY: `target` comes from `fields`, which point at shader fields inside the live, writable
        // `storage`.
        unsafe { target.write(rectangle::bytecode(&compiled)) };
        original[i] = Some((source, Some(stages.len())));
        stages.push(compiled);
    }
    if let Some((code, compiled_idx)) = original[5] {
        pipeline.compute_threads = tuxbox_dxbc::shader_compute_threads(code)
            .or_else(|| compiled_idx.and_then(|index| tuxbox_dxbc::shader_compute_threads(&stages[index])));
    }
    // Chosen after the console's group size is known, as on the direct compute path.
    if let (Some((_, Some(index))), Some(field)) = (original[5], fields[5]) {
        let fitting = compute::fitting_translation(device, core::mem::take(&mut stages[index]));
        stages[index] = fitting;
        // SAFETY: the field points into the stream storage, and `stages` outlives it.
        unsafe { field.write(rectangle::bytecode(&stages[index])) };
    }
    if let Some(cs_ptr) = fields[5] {
        // SAFETY: `fields[5]` points into `storage`, which stays live for this call.
        let cs = unsafe { &*cs_ptr };
        if !cs.pShaderBytecode.is_null() && cs.BytecodeLength != 0 && cs.BytecodeLength <= 64 << 20 {
            // SAFETY: the length was checked above, and the bound compute stage (guest bytecode or a
            // translation in `stages`) stays readable for this call.
            let code = unsafe { slice::from_raw_parts(cs.pShaderBytecode.cast::<u8>(), cs.BytecodeLength) };
            pipeline.reads_image_before_buffer_store =
                guest_compute.is_some_and(|guest| shader_cache::ordered_buffer_store(guest, code));
            if let Some(refusal) = compute::unsupported_wave_size(device, code) {
                let guest_cs = original[5].map_or(code, |(guest, _)| guest);
                crate::diagnostics::compute_wave_failure(guest_cs, &refusal.detail);
                crate::failures::refusal("CS", &refusal.tag);
                let hashes = original.map(|stage| {
                    stage.and_then(|(bytes, prepared)| {
                        shader_cache::source_digest(bytes).map(|hash| (hash, prepared.is_some()))
                    })
                });
                let native_desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size,
                    pPipelineStateSubobjectStream: output.cast(),
                };
                // SAFETY: `storage` and `fields` stay live throughout `null_pipeline`.
                return unsafe {
                    null_pipeline(host, &native_desc, &fields, stream_output, geometry_record, pipeline, &hashes)
                }
                .unwrap_or_else(|| Err(E_INVALIDARG.into()));
            }
        }
    }
    if let (Some((code, Some(_))), Some(root), Some(field)) = (original[5], guest_root, root_record)
        && original.iter().enumerate().all(|(stage, code)| stage == 5 || code.is_none())
        && let Ok(super::compute_table::TableLayout::Original(table)) = super::compute_table::reflected(
            &device.native,
            root,
            super::compute_table::Program::Compute(code),
            node_mask,
        )
    {
        // Matching compute roots need their footprint too. Keep the actual
        // native root already selected in the stream; do not rewrite it here.
        // SAFETY: `field` is this stream's root field inside `storage`.
        let raw = unsafe { field.read() };
        // SAFETY: the root field holds the native root signature this stream already selected, alive for this
        // call; `from_raw_borrowed` only borrows it before the clone takes a reference.
        let native = unsafe { ID3D12RootSignature::from_raw_borrowed(&raw) }.ok_or(E_POINTER)?.clone();
        let table = table.with_root(native, root);
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&FIRST, || {
            format!(
                "created compute pipeline with {} reflected FSSM descriptor slots",
                table.lengths.iter().map(|&v| u64::from(v)).sum::<u64>()
            )
        });
        pipeline.reflected = Some(table);
    }
    if let Some((code, Some(index))) = original[5]
        && let Some(root) =
            super::compute_scene::private_root(&device.native, code, &stages[index], guest_root, None, node_mask)?
    {
        if fields.iter().enumerate().any(|(i, field)| i != 5 && field.is_some()) {
            return Err(E_INVALIDARG.into());
        }
        let field = *root_record.get_or_insert_with(|| {
            // A compute stream may rely solely on its embedded root. The spare
            // subobject storage reserved above also fits a root signature pointer.
            let (offset, bytes) = subobject::<*mut c_void>();
            // SAFETY: `storage` reserves `gs_size` bytes past the title's `size`, room for one extra record
            // (a root record is smaller), and only one extra record is ever appended: a root for compute
            // streams or a geometry stage for rectangle streams.
            let record = unsafe { output.add(size) };
            // SAFETY: `record` is the aligned start of the reserved record inside the writable `storage`.
            unsafe { record.cast::<i32>().write(0) };
            size += bytes;
            // SAFETY: `offset` lies inside the reserved record, inside `storage`.
            unsafe { record.add(offset).cast() }
        });
        // SAFETY: `field` is the root field inside the writable `storage`, the guest's or the one appended
        // above.
        unsafe { field.write(root.native.as_raw()) };
        pipeline.scene_root = Some(root);
    }
    let stencil_code;
    if let (Some(depth), Some(formats), Some(blend), Some((ps, Some(_))), Some(field)) = (
        // SAFETY: `depth` is null or its record inside `storage`; the three records are distinct, so the
        // mutable references do not alias.
        unsafe { depth.as_mut() },
        // SAFETY: `formats` is null or its record inside `storage`, distinct from the other two.
        unsafe { formats.as_mut() },
        // SAFETY: `blend` is null or its record inside `storage`, distinct from the other two.
        unsafe { blend.as_mut() },
        original[1],
        fields[1],
    ) && let Some((slot, code)) = stencil::redirect(device, ps, samples, depth, formats, blend)?
    {
        stencil_code = code;
        // SAFETY: `field` is the pixel field inside the writable `storage`; `stencil_code` outlives pipeline
        // creation.
        unsafe {
            field.write(D3D12_SHADER_BYTECODE {
                pShaderBytecode: stencil_code.as_ptr().cast(),
                BytecodeLength: stencil_code.len(),
            });
        }
        pipeline.stencil_slot = Some(slot);
    }
    let pixel_bytecode = || {
        fields[1]
            // SAFETY: `fields` point at shader fields inside the live `storage`.
            .and_then(|p| unsafe { p.as_ref() })
            .copied()
            .unwrap_or_default()
    };
    if fields[7].is_some()
        && let Some(table) = pipeline.raster_table.as_mut().and_then(std::sync::Arc::get_mut)
    {
        let pixel = pixel_bytecode();
        if !pixel.pShaderBytecode.is_null() && pixel.BytecodeLength != 0 && pixel.BytecodeLength <= 64 << 20 {
            // The selected/redirected stage remains live through PSO creation.
            // SAFETY: the length was checked above, and the selected or redirected pixel stage stays readable
            // through pipeline creation.
            let bytes = unsafe { slice::from_raw_parts(pixel.pShaderBytecode.cast::<u8>(), pixel.BytecodeLength) };
            super::mesh_table::refine_pixel_tables(table, bytes);
        }
    }
    let rectangle_geometry;
    if rectangles {
        if fields[2..].iter().any(Option::is_some) || stream_output {
            return Err(E_NOTIMPL.into());
        }
        // SAFETY: `fields` point at shader fields inside the live `storage`.
        let vertex = unsafe { fields[0].ok_or(E_INVALIDARG)?.as_ref() }.ok_or(E_INVALIDARG)?;
        // SAFETY: the vertex and pixel stages are empty or readable: guest bytecode (`# Safety`) or
        // translations held in `stages`, as `geometry` requires.
        rectangle_geometry = unsafe { rectangle::geometry(vertex, &pixel_bytecode()) }?;
        if geometry_record.is_null() {
            // The storage reserves one extra subobject before taking field pointers.
            // SAFETY: `storage` reserves `gs_size` bytes past the title's `size`, and a rectangle stream
            // appends no root record, so `output + size` starts the reserved record.
            let record = unsafe { output.add(size) };
            // SAFETY: `record` is the aligned start of the reserved record inside the writable `storage`.
            unsafe { record.cast::<i32>().write(5) };
            // SAFETY: `gs_offset` lies inside the reserved record, inside `storage`.
            geometry_record = unsafe { record.add(gs_offset).cast() };
            size += gs_size;
        }
        // SAFETY: `geometry_record` is the geometry field inside the writable `storage`, the guest's or the
        // one appended above.
        unsafe { geometry_record.write(rectangle::bytecode(&rectangle_geometry)) };
    }
    let native_desc =
        D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: size, pPipelineStateSubobjectStream: output.cast() };
    let label = stream_label(&original);
    pipeline.trace_name = crate::diagnostics::gpu_trace::name(&label);
    if fields[5].is_none() && super::fallback::skipping() {
        let sources: Vec<String> =
            original.iter().flatten().filter_map(|(code, _)| shader_cache::source_digest(code)).collect();
        if let Some(source) = super::fallback::skipped_stage(&sources) {
            pipeline.skip_draws = true;
            crate::diagnostics::log(&format!(
                "{label}: draws left out, {} named in TUXBOX_SKIP_SHADERS",
                &source[..8.min(source.len())]
            ));
        }
    }
    // A large translated compute program can compile for longer than any load
    // will wait. It runs on a detached, queued compile with a deadline; past
    // that the title gets the stand-in, as on the direct compute path.
    let compute_code = original[5]
        .and_then(|(_, translated)| translated.map(|index| &stages[index]))
        .filter(|code| crate::compile_gate::is_large(code.len()));
    let root_source = if pipeline.scene_root.is_some() {
        None
    } else if let Some(table) = &pipeline.raster_table {
        Some(&table.layout)
    } else {
        guest_root
    };
    let root_digest = root_source.map(|root| {
        let payload = root.payload();
        (pso_cache::fnv1a_64(payload), payload.len())
    });
    let input_layout_offset = graphics_layout.map(|(_, offset)| offset);
    let mut dedup_key = if compute_code.is_none() && !stream_output && seen & (1 << 22) == 0 {
        // SAFETY: `output` holds the `size` stream bytes; every record and field pointer points into it, and
        // the bytecode, input elements and names they reference are the title's (`# Safety`) or translations
        // in `stages`, alive for this call, as `build_stream_pso_key` requires.
        unsafe {
            pso_cache::build_stream_pso_key(
                host,
                output,
                size,
                root_record,
                root_digest,
                input_layout_offset,
                &fields,
                geometry_record,
                pipeline.reads_image_before_buffer_store,
            )
        }
    } else {
        None
    };
    if let Some(key) = &dedup_key {
        let cached = pso_cache::lookup_stream_pso(key);
        pso_cache::STREAM_PSO_LOOKUPS[usize::from(cached.is_none())].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(cached) = cached {
            return Ok(cached);
        }
    }
    let initial = if let Some(code) = compute_code {
        let signature = match (&pipeline.scene_root, root_record) {
            (Some(root), _) => Some(root.native.clone()),
            // SAFETY: the record holds the native root written above, which the
            // guest keeps alive until this call returns. Cloning takes a reference.
            (None, Some(field)) => unsafe { ID3D12RootSignature::from_raw_borrowed(&*field).cloned() },
            (None, None) => None,
        };
        match compute::large_deferred(
            &label,
            device.native.clone(),
            signature,
            code.clone(),
            node_mask,
            D3D12_PIPELINE_STATE_FLAG_NONE,
        ) {
            crate::big_stack::PipelineWait::Ready(result) => result,
            crate::big_stack::PipelineWait::Deferred => {
                let hashes = original.map(|stage| {
                    stage.and_then(|(code, prepared)| {
                        shader_cache::source_digest(code).map(|hash| (hash, prepared.is_some()))
                    })
                });
                // SAFETY: the stream storage and its field pointers are still live.
                return unsafe {
                    null_pipeline(host, &native_desc, &fields, stream_output, geometry_record, pipeline, &hashes)
                }
                .unwrap_or_else(|| Err(E_NOTIMPL.into()));
            }
        }
    } else {
        let flight = dedup_key.as_ref().map(pso_cache::join_stream_flight);
        if let Some(pso_cache::FlightRole::Follower(Some(native))) = &flight {
            dedup_key = None;
            Ok(native.clone())
        } else {
            // When concurrent threads submit PSO variants sharing a large stage,
            // serialize on that stage's digest so the first compile warms the
            // driver's cache before peers enter CreatePipelineState.
            let stage_lock = largest_heavy_stage_lock(&stages);
            let _stage_guard = stage_lock.as_ref().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
            // SAFETY: the stream storage, translated shaders, and guest-owned inputs
            // all stay alive throughout this synchronous call on the desktop Device2.
            // The title's bytecode per stage, where the runtime kept it: a stage
            // this pass generated (a mesh program, the screen-rectangle geometry)
            // has none, and keeps the bytes the stream now holds.
            let guest = original.map(|stage| stage.map(|(code, _)| code));
            // Mesh and amplification stages hold the program this runtime generated,
            // not the title's, so a record keeps those bytes as they are.
            let mut guest = [guest[0], guest[1], guest[2], guest[3], guest[4], guest[5], None, None];
            // The screen-rectangle geometry is generated here and has no title
            // bytecode, so its own bytes stand for it. Left out, the record kept
            // the stage's address in this process, and the replay handed that to
            // the driver.
            let mut recorded = fields;
            if rectangles && recorded[4].is_none() && !geometry_record.is_null() {
                recorded[4] = Some(geometry_record);
                // SAFETY: `rectangles` means `geometry_record` is the geometry field inside the live `storage`,
                // written above with the generated stage, whose bytes outlive pipeline creation.
                let code = unsafe { *geometry_record };
                if !code.pShaderBytecode.is_null() && code.BytecodeLength != 0 {
                    // SAFETY: the field names the generated stage's bytes, readable for their length.
                    guest[4] =
                        Some(unsafe { slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) });
                }
            }
            let rooted = [rooted[0].is_some(), rooted[1].is_some()];
            super::pso_record::capture(
                &native_desc,
                &recorded,
                super::pso_record::Graphics {
                    root: graphics_root.map(|(title, at)| (used_root.as_deref().unwrap_or(title), at)),
                    layout: graphics_layout,
                    stream_output: graphics_output,
                    guest,
                    rooted,
                },
            );
            // SAFETY: `native_desc` describes `storage`, whose pointers (title data and translated stages)
            // stay valid through this synchronous call.
            let result = crate::big_stack::run_logged(&label, || unsafe { host.CreatePipelineState(&native_desc) });
            if let Some(pso_cache::FlightRole::Leader(lead)) = flight {
                // Publish before waking waiters. Move the original key into the cache
                // and keep it on failure for the linked retry.
                if let Ok(native) = &result
                    && let Some(key) = dedup_key.take()
                {
                    pso_cache::store_stream_pso(key, native);
                }
                lead.finish(result.as_ref().ok());
            }
            result
        }
    };
    let Err(error) = &initial else {
        if let (Some(key), Ok(native)) = (dedup_key, &initial) {
            pso_cache::store_stream_pso(key, native);
        }
        if rectangles {
            static FIRST_RECTANGLE: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FIRST_RECTANGLE, || {
                "created Xbox screen-rectangle pipeline with three-vertex input".into()
            });
        }
        if let Some(table) = &pipeline.raster_table {
            static FIRST: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FIRST, || {
                format!(
                    "created raster pipeline with {} reflected FSSM descriptor slots",
                    table.lengths.iter().map(|&v| u64::from(v)).sum::<u64>()
                )
            });
        }
        if fields[7].is_some() {
            static FIRST_MESH: std::sync::Once = std::sync::Once::new();
            crate::diagnostics::log_once(&FIRST_MESH, || {
                format!(
                    "created Xbox mesh pipeline ({}-byte stream, amplification={})",
                    desc.SizeInBytes,
                    fields[6].is_some()
                )
            });
        }
        return initial;
    };
    let status = error.code();
    if let (Some(pixel), Some(root)) = (guest_pixel, guest_root) {
        super::compute_table::capture_stage_root(pixel, root);
    }
    // Do not hash normal successful submissions twice. The consumer layout
    // only matters when the desktop driver rejects the ordinary stage pair.
    let hashes = original.map(|stage| {
        stage.and_then(|(code, prepared)| shader_cache::source_digest(code).map(|hash| (hash, prepared.is_some())))
    });
    // Pixel inputs come from the last active raster stage. Geometry outputs
    // take precedence over vertex outputs, even in a stream that has both.
    let producer = if fields[4].is_some() { 4 } else { 0 };
    let direct = fields[5..].iter().all(Option::is_none) && (producer == 4 || fields[2..4].iter().all(Option::is_none));
    if direct
        && let (Some(field), Some((source, _)), Some((pixel, _))) = (fields[producer], &hashes[producer], &hashes[1])
        && let Some(linked) = (if producer == 4 {
            shader_cache::linked_geometry(source, pixel)
        } else {
            shader_cache::linked_vertex(source, pixel)
        })
        .or_else(|| {
            if status != E_INVALIDARG {
                return None;
            }
            let (producer_code, Some(i)) = original[producer]? else {
                return None;
            };
            let (pixel_code, _) = original[1]?;
            let bound = pixel_bytecode();
            if bound.pShaderBytecode.is_null() || bound.BytecodeLength == 0 || bound.BytecodeLength > 64 * 1024 * 1024 {
                return None;
            }
            // All original and prepared stages (including a redirected stencil
            // variant) remain live for the entire synchronous stream call.
            // Hash and check the actual consumer, not the pre-redirection variant.
            // SAFETY: the length was checked above, and the bound stage stays readable for this synchronous
            // call.
            let consumer = unsafe { slice::from_raw_parts(bound.pShaderBytecode.cast::<u8>(), bound.BytecodeLength) };
            shader_cache::link_on_demand((source, producer_code), (pixel, pixel_code), &stages[i], consumer)
        })
    {
        // Use this producer only for this exact consumer. It retains the
        // semantics of the original raster producer with a compatible output signature.
        // SAFETY: `field` is the pixel field inside the writable `storage`; `linked` outlives the retry
        // below.
        unsafe {
            field.write(D3D12_SHADER_BYTECODE { pShaderBytecode: linked.as_ptr().cast(), BytecodeLength: linked.len() })
        };
        let linked_rectangle;
        if rectangles {
            // SAFETY: `field` is inside `storage` and now names `linked`, and the pixel stage is readable, as
            // `geometry` requires.
            linked_rectangle = unsafe { rectangle::geometry(&*field, &pixel_bytecode())? };
            // SAFETY: `rectangles` means `geometry_record` was set to the geometry field inside the writable
            // `storage`.
            unsafe { geometry_record.write(rectangle::bytecode(&linked_rectangle)) };
        }
        let linked_label = format!("linked {label}");
        // SAFETY: `native_desc` describes `storage`, whose pointers stay valid through this synchronous call.
        let retry = crate::big_stack::run_logged(&linked_label, || unsafe { host.CreatePipelineState(&native_desc) });
        match &retry {
            Ok(_) => {
                static VERTEX: std::sync::Once = std::sync::Once::new();
                static GEOMETRY: std::sync::Once = std::sync::Once::new();
                let (name, site) = if producer == 4 { ("GS", &GEOMETRY) } else { ("VS", &VERTEX) };
                crate::diagnostics::log_once(site, || format!("linked slot 86 {name}={source} PS={pixel}"));
            }
            Err(error) => crate::diagnostics::pipeline_stages(&hashes, error.code().0, true),
        }
        if let Ok(native) = &retry {
            if let Some(key) = dedup_key {
                pso_cache::store_stream_pso(key, native);
            }
            return retry;
        }
        capture_failed_stages(&original, guest_root);
        // SAFETY: `native_desc` and `fields` describe the live `storage`, and `geometry_record` is null or
        // inside it, as `null_pipeline` requires.
        return unsafe {
            null_pipeline(host, &native_desc, &fields, stream_output, geometry_record, pipeline, &hashes)
        }
        .unwrap_or(retry);
    }
    // Mesh pipelines: retranslate the mesh program against this exact pixel
    // consumer's input layout, as the VS/GS path above does.
    if status == E_INVALIDARG
        && let (Some(mesh_field), Some((mesh_code, Some(mi))), Some((pixel_code, _)), Some((pixel, _))) =
            (fields[7], original[7], original[1], &hashes[1])
        && fields[6].is_none()
        && !stream_output
    {
        let bound = pixel_bytecode();
        if !bound.pShaderBytecode.is_null() && bound.BytecodeLength != 0 && bound.BytecodeLength <= 64 * 1024 * 1024 {
            // SAFETY: the length was checked above, and the bound stage stays readable for this synchronous
            // call.
            let consumer = unsafe { slice::from_raw_parts(bound.pShaderBytecode.cast::<u8>(), bound.BytecodeLength) };
            let source = shader_cache::mesh_link_source(mesh_code, guest_root.map(|root| root.payload()), mapped);
            if let Some(linked) = shader_cache::link_mesh(&source, (pixel, pixel_code), &stages[mi], consumer) {
                // SAFETY: `mesh_field` is the mesh field inside the writable `storage`; `linked` outlives the
                // retry below.
                unsafe {
                    mesh_field.write(D3D12_SHADER_BYTECODE {
                        pShaderBytecode: linked.as_ptr().cast(),
                        BytecodeLength: linked.len(),
                    })
                };
                // SAFETY: `native_desc` describes `storage`, whose pointers stay valid through this
                // synchronous call.
                let retry = crate::big_stack::run_logged(&format!("linked {label}"), || unsafe {
                    host.CreatePipelineState(&native_desc)
                });
                match &retry {
                    Ok(_) => {
                        static MESH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        let n = MESH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 8 || n.is_power_of_two() {
                            crate::diagnostics::log(&format!("linked slot 86 MS for PS={pixel} (#{})", n + 1));
                        }
                        if let (Some(key), Ok(native)) = (dedup_key, &retry) {
                            pso_cache::store_stream_pso(key, native);
                        }
                        return retry;
                    }
                    Err(error) => {
                        capture_failed_stages(&original, guest_root);
                        crate::diagnostics::pipeline_stages(&hashes, error.code().0, true)
                    }
                }
                return retry;
            }
        }
    }
    capture_failed_stages(&original, guest_root);
    crate::diagnostics::pipeline_stages(&hashes, status.0, false);
    // SAFETY: `native_desc` and `fields` describe the live `storage`, and `geometry_record` is null or inside
    // it, as `null_pipeline` requires.
    unsafe { null_pipeline(host, &native_desc, &fields, stream_output, geometry_record, pipeline, &hashes) }
        .unwrap_or(initial)
}

/// With `TUXBOX_CAPTURE_RASTER_ROOTS` or `TUXBOX_CAPTURE_SHADER_INPUTS`, keep
/// the guest root and every guest stage of a stream the host rejected, so the
/// register layout behind a "Failed to remap" can be compared offline.
fn capture_failed_stages(
    original: &[Option<(&[u8], Option<usize>)>; 8],
    root: Option<&super::compute_scene::RootSource>,
) {
    let Some(root) = root else { return };
    for (code, _) in original.iter().flatten() {
        super::compute_table::capture_stage_root(code, root);
    }
}

/// Retry a rejected stream with resource-free shaders (see `fallback`). Mesh
/// and stream-output pipelines keep their original failure.
///
/// # Safety
///
/// `desc` must describe a live, writable stream whose pointers are valid for this call; `fields` must point
/// at its shader fields, and `geometry` be null or its geometry field.
unsafe fn null_pipeline(
    host: &ID3D12Device2,
    desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    fields: &[Option<*mut D3D12_SHADER_BYTECODE>; 8],
    stream_output: bool,
    geometry: *mut D3D12_SHADER_BYTECODE,
    state: &mut compute::PipelineData,
    hashes: &[Option<(String, bool)>; 8],
) -> Option<windows::core::Result<ID3D12PipelineState>> {
    use super::fallback::{Stage, bytecode, enabled, shader, substituted};
    if !enabled() || stream_output || fields[6].is_some() || fields[7].is_some() {
        return None;
    }
    let compute = fields[5].is_some();
    let replacement = |index: usize| match index {
        0 => shader(Stage::Vertex).map(bytecode),
        1 => shader(Stage::Pixel).map(bytecode),
        5 => shader(Stage::Compute).map(bytecode),
        _ => Some(D3D12_SHADER_BYTECODE::default()),
    };
    // Compute shaders first, so a missing compiler leaves the stream untouched.
    let codes: Vec<_> = (0..6).map(|i| fields[i].map(|_| replacement(i))).collect();
    if codes.iter().any(|c| matches!(c, Some(None))) {
        return None;
    }
    for (i, code) in codes.into_iter().enumerate() {
        if let (Some(field), Some(Some(code))) = (fields[i], code) {
            // SAFETY: `field` points at a shader field of the caller's stream, writable (`# Safety`).
            unsafe { field.write(code) };
        }
    }
    if !geometry.is_null() {
        // SAFETY: `geometry` is non-null here, so it is the caller's geometry field (`# Safety`).
        unsafe { geometry.write(D3D12_SHADER_BYTECODE::default()) };
    }
    // SAFETY: `desc` describes the caller's stream, whose pointers stay valid for this call (`# Safety`); the
    // stages written above are static fallbacks.
    let result = unsafe { host.CreatePipelineState::<ID3D12PipelineState>(desc) };
    if result.is_ok() {
        // A stand-in is not the program whose accesses were corroborated.
        state.reflected = None;
        state.reads_image_before_buffer_store = false;
        if crate::diagnostics::display::enabled() {
            let stages = ["VS", "PS", "DS", "HS", "GS", "CS", "AS", "MS"]
                .iter()
                .enumerate()
                .filter(|(i, _)| fields[*i].is_some())
                .map(|(i, name)| {
                    format!("{name}={}", hashes[i].as_ref().map(|(digest, _)| digest.as_str()).unwrap_or("unknown"))
                })
                .collect::<Vec<_>>()
                .join(" ");
            state.null_usage = Some(std::sync::Arc::new(crate::diagnostics::null_usage::Tag {
                kind: if compute { "compute" } else { "raster" },
                stages,
            }));
        }
        substituted(if compute { "compute stream" } else { "raster stream" });
    }
    Some(result)
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create_pipeline(
    device: &Device,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    let started = std::time::Instant::now();
    // The progress panel counts one pipeline per call from the title.
    let building = crate::progress::building();
    crate::failures::begin();
    // SAFETY: the arguments are passed through unchanged.
    let status = unsafe { create_pipeline_inner(device, desc, iid, out) };
    building.finish(status.is_ok());
    // SAFETY: the guest shaders noted above stay readable for this whole call.
    unsafe { super::record_pipeline("slot86", status, started) };
    status
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe fn create_pipeline_inner(
    device: &Device,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are the title's, null or valid (`# Safety`), as `check_output` requires.
    let status = unsafe { check_output::<ID3D12PipelineState>(iid, out) };
    if status.is_err() {
        return status;
    }
    // SAFETY: `desc` is null or the title's stream description (`# Safety`).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_POINTER;
    };
    // SAFETY: `desc` is the title's stream description, readable for this call (`# Safety`), as `defer`
    // requires.
    if let Some((native, state)) = unsafe { super::deferred::defer(device, desc) } {
        // SAFETY: `out` is the title's output, checked by `check_output` above.
        return unsafe { wrap_pageable(Ok(native), &compute::PIPELINE, device, state, out) };
    }
    let mut state = compute::PipelineData::default();
    // SAFETY: `desc` is the title's stream description, whose stream and inputs stay readable for this call
    // (`# Safety`), as `create` requires.
    let native = unsafe { create(device, desc, &mut state) };
    crate::diagnostics::pipeline_stream(desc.SizeInBytes, native.as_ref().err().map(|e| e.code().0));
    let (native, state) = match native {
        Ok(native) => {
            // SAFETY: the title keeps the stream and its inputs until this call returns, as `release`
            // requires.
            let (native, state) = unsafe { super::deferred::release(device, desc, native, state) };
            (Ok(native), state)
        }
        Err(error) => (Err(error), state),
    };
    // SAFETY: `out` is the title's output, checked by `check_output` above.
    unsafe { wrap_pageable(native, &compute::PIPELINE, device, state, out) }
}
