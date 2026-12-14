//! Graphics pipelines built when first bound.
//!
//! A title can create far more pipelines while loading than it ever draws with.
//! ProjectScarlett creates over 80,000 and draws with a few thousand. The
//! NVIDIA driver keeps host memory for every pipeline it is asked to build,
//! even after the pipeline is released: building each one and releasing it
//! grew the driver's memory by about 5 GiB in the first three minutes. Past the
//! first 512, a pipeline is therefore not built at all. What is
//! needed to build it is kept, and its first bind builds it; preparation's
//! replay fills the driver's cache ahead of that.

use super::{Device, compute::PipelineData, late_pipeline::Resolved, stream};
use core::{ffi::c_void, ptr};
use std::collections::HashSet;
use std::ffi::CStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface, PCSTR};

/// Graphics pipelines built when the title creates them; later ones wait for
/// their first bind. Building 4096 up front held ProjectScarlett at one frame a
/// second for its first 34 seconds; with 512 that phase lasted 2 seconds, and
/// the first binds that build the rest added no measurable frame time.
const RESIDENT: usize = 512;

/// `TUXBOX_RESIDENT_PIPELINES`: how many stay resident. `0` releases every one
/// after the first; `all` keeps them all.
static LIMIT: LazyLock<usize> =
    LazyLock::new(|| parse_limit(std::env::var("TUXBOX_RESIDENT_PIPELINES").ok().as_deref()));

/// `TUXBOX_LAZY_PIPELINES`: `0` builds every pipeline when the title creates
/// it and releases those past the limit, as before.
static LAZY: LazyLock<bool> = LazyLock::new(|| parse_lazy(std::env::var("TUXBOX_LAZY_PIPELINES").ok().as_deref()));

fn parse_lazy(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// What becomes of a graphics pipeline the title creates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// Built now and kept.
    Keep,
    /// Built now, so the driver caches it, then released until first use.
    Release,
    /// Not built until first use.
    Defer,
}

/// The plan for the `created`-th pipeline. A deferred pipeline's proxy holds an
/// earlier pipeline's host object, so nothing is deferred before one exists.
pub(super) fn plan(created: usize, limit: usize, lazy: bool, placeholder: bool) -> Plan {
    if created < limit {
        Plan::Keep
    } else if lazy && placeholder {
        Plan::Defer
    } else {
        Plan::Release
    }
}

fn parse_limit(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        Some("all") => usize::MAX,
        value => value.and_then(|text| text.parse().ok()).unwrap_or(RESIDENT),
    }
}

/// One device's record of the pipelines it has released.
#[derive(Default)]
pub(super) struct Deferred {
    created: AtomicUsize,
    /// The host object every released pipeline's proxy holds. It is never
    /// bound: binding one rebuilds it first.
    placeholder: OnceLock<ID3D12PipelineState>,
    /// Shader bytes and semantic names, kept once however many streams use them.
    shared: Mutex<HashSet<Arc<[u8]>>>,
}

impl Deferred {
    fn share(&self, bytes: &[u8]) -> Arc<[u8]> {
        let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = shared.get(bytes) {
            return held.clone();
        }
        let held: Arc<[u8]> = bytes.into();
        shared.insert(held.clone());
        held
    }
}

/// A copy of a title's pipeline stream that owns everything it points at.
pub(super) struct Recipe {
    stream: Box<[usize]>,
    size: usize,
    _root: Option<IUnknown>,
    _shared: Vec<Arc<[u8]>>,
    // A Vec, not a Box: the copied stream points into it, and moving a Box would assert it is unaliased.
    _layout: Vec<D3D12_INPUT_ELEMENT_DESC>,
}

impl Recipe {
    /// Copy a stream the title can still change or free. `None` for a stream
    /// that cannot be kept: a compute program, stream output, view instancing,
    /// or a subobject this does not know.
    ///
    /// # Safety
    /// `desc` and everything it points at must be readable, and its root
    /// signature handle must be null or a live COM object.
    pub(super) unsafe fn capture(
        desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
        mut share: impl FnMut(&[u8]) -> Arc<[u8]>,
    ) -> Option<Self> {
        let size = desc.SizeInBytes;
        let input = desc.pPipelineStateSubobjectStream.cast::<u8>();
        if input.is_null() || size == 0 || size > 4096 || !size.is_multiple_of(size_of::<usize>()) {
            return None;
        }
        let mut copy = vec![0usize; size / size_of::<usize>()].into_boxed_slice();
        let output = copy.as_mut_ptr().cast::<u8>();
        // SAFETY: `input` is non-null and readable for `size` bytes (`# Safety`), and `copy` holds `size`
        // bytes.
        unsafe { ptr::copy_nonoverlapping(input, output, size) };
        let mut root = None;
        let mut shared = Vec::new();
        let mut layout: Vec<D3D12_INPUT_ELEMENT_DESC> = Vec::new();
        let mut at = 0;
        while at < size {
            // SAFETY: `at < size`, so the record starts inside `copy`.
            let record = unsafe { output.add(at) };
            // SAFETY: records start at word boundaries of the word buffer `copy`, so the tag read is aligned
            // and inside it.
            let tag = unsafe { record.cast::<i32>().read() };
            let (offset, bytes) = stream::layout(tag)?;
            if bytes > size - at {
                return None;
            }
            // SAFETY: `offset < bytes <= size - at` (`stream::layout`, checked above), so the payload is
            // inside `copy`.
            let payload = unsafe { record.add(offset) };
            match tag {
                0 => {
                    // SAFETY: a root signature subobject holds one pointer at its pointer-aligned payload,
                    // inside `copy`.
                    let handle = unsafe { payload.cast::<*mut c_void>().read() };
                    // SAFETY: the root signature handle is null or a live COM object (`# Safety`).
                    root = unsafe { IUnknown::from_raw_borrowed(&handle) }.cloned();
                }
                tag if stream::is_shader(tag) => {
                    // SAFETY: a shader subobject's payload is a pointer-aligned `D3D12_SHADER_BYTECODE`
                    // inside `copy`, which nothing else borrows.
                    let shader = unsafe { &mut *payload.cast::<D3D12_SHADER_BYTECODE>() };
                    if shader.BytecodeLength != 0 {
                        // The compute stage compiles on its own deadline.
                        if tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0
                            || shader.pShaderBytecode.is_null()
                            || shader.BytecodeLength > 64 << 20
                        {
                            return None;
                        }
                        // SAFETY: the bytecode is non-null and at most 64 MiB (checked above), and readable
                        // (`# Safety`).
                        let code = share(unsafe {
                            core::slice::from_raw_parts(shader.pShaderBytecode.cast(), shader.BytecodeLength)
                        });
                        shader.pShaderBytecode = code.as_ptr().cast();
                        shared.push(code);
                    }
                }
                tag if tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT.0 => {
                    // SAFETY: a stream-output subobject's payload is that description, inside `copy`.
                    if unsafe { (*payload.cast::<D3D12_STREAM_OUTPUT_DESC>()).NumEntries } != 0 {
                        return None;
                    }
                    // SAFETY: a stream-output subobject's payload is that description, inside `copy`.
                    unsafe { payload.cast::<D3D12_STREAM_OUTPUT_DESC>().write(Default::default()) };
                }
                tag if tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING.0 => {
                    // SAFETY: a view-instancing subobject's payload is that description, inside `copy`.
                    if unsafe { (*payload.cast::<D3D12_VIEW_INSTANCING_DESC>()).ViewInstanceCount } != 0 {
                        return None;
                    }
                    // SAFETY: a view-instancing subobject's payload is that description, inside `copy`.
                    unsafe { payload.cast::<D3D12_VIEW_INSTANCING_DESC>().write(Default::default()) };
                }
                tag if tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 => {
                    // SAFETY: an input-layout subobject's payload is that description, inside `copy`, which
                    // nothing else borrows.
                    let guest = unsafe { &mut *payload.cast::<D3D12_INPUT_LAYOUT_DESC>() };
                    let count = guest.NumElements as usize;
                    if count != 0 {
                        if guest.pInputElementDescs.is_null() || count > 64 {
                            return None;
                        }
                        let mut elements: Vec<D3D12_INPUT_ELEMENT_DESC> =
                            // SAFETY: the elements are non-null, at most 64 (checked above) and readable (`#
                            // Safety`).
                            unsafe { core::slice::from_raw_parts(guest.pInputElementDescs, count) }.into();
                        for element in &mut elements {
                            if element.SemanticName.is_null() {
                                return None;
                            }
                            // SAFETY: each semantic name is non-null (checked above) and a readable
                            // NUL-terminated string (`# Safety`).
                            let name = unsafe { CStr::from_ptr(element.SemanticName.0.cast()) };
                            let name = share(name.to_bytes_with_nul());
                            element.SemanticName = PCSTR(name.as_ptr());
                            shared.push(name);
                        }
                        guest.pInputElementDescs = elements.as_ptr();
                        layout = elements;
                    }
                }
                // The console's cached blob is only a hint, and is not used.
                // SAFETY: a cached-PSO subobject's payload is that description, inside `copy`.
                tag if tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO.0 => unsafe {
                    payload.cast::<D3D12_CACHED_PIPELINE_STATE>().write(Default::default())
                },
                // Every other known subobject holds values only.
                _ => {}
            }
            at += bytes;
        }
        Some(Self { stream: copy, size, _root: root, _shared: shared, _layout: layout })
    }

    pub(super) fn desc(&self) -> D3D12_PIPELINE_STATE_STREAM_DESC {
        D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: self.size,
            pPipelineStateSubobjectStream: self.stream.as_ptr().cast_mut().cast(),
        }
    }
}

type Built = (ID3D12PipelineState, Box<PipelineData>);

/// A released pipeline.
pub(crate) struct Lazy {
    recipe: Recipe,
    /// The device that owns the pipeline's proxy, which keeps it alive.
    device: *const Device,
    built: OnceLock<Option<Built>>,
    /// What a bind uses when the pipeline cannot be built: its draws are left
    /// out, as for a stand-in, rather than drawn with the placeholder.
    pub(super) unbuildable: PipelineData,
}

// SAFETY: the stream and everything it points at are owned and never written
// after capture (creation works on its own copy), the root is a free-threaded
// COM object, and the device is free-threaded and outlives the pipeline.
unsafe impl Send for Lazy {}
// SAFETY: as for `Send` above: the stream is owned and never written after capture, and the root and device
// are free-threaded.
unsafe impl Sync for Lazy {}

impl Lazy {
    pub(super) fn new(recipe: Recipe, device: *const Device) -> Self {
        let mut unbuildable = PipelineData::default();
        unbuildable.skip_draws = true;
        Self { recipe, device, built: OnceLock::new(), unbuildable }
    }

    /// The pipeline and its bindings, created now if this is its first bind.
    /// If it cannot be created, the proxy's host object with no draws.
    pub(super) fn resolve<'a>(&'a self, released: Resolved<'a>) -> Resolved<'a> {
        let built = self.built.get_or_init(|| {
            // SAFETY: see the Send and Sync implementations.
            let device = unsafe { &*self.device };
            crate::failures::begin();
            let started = std::time::Instant::now();
            let mut data = Box::<PipelineData>::default();
            // SAFETY: the recipe owns everything its stream points at.
            let result = unsafe { stream::create(device, &self.recipe.desc(), &mut data) };
            // The title's creation call only captured the recipe. Count the
            // build once, on the thread that actually performed it.
            let status = result.as_ref().map_or_else(|error| error.code(), |_| windows::Win32::Foundation::S_OK);
            // SAFETY: the recipe still owns all shader bytes noted by create.
            unsafe { super::record_pipeline("first-bind", status, started) };
            match result {
                Ok(native) => {
                    static REBUILT: AtomicUsize = AtomicUsize::new(0);
                    let count = REBUILT.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_power_of_two() {
                        crate::diagnostics::log(&format!(
                            "rebuilt a released graphics pipeline on first use ({count} so far)"
                        ));
                    }
                    Some((native, data))
                }
                Err(error) => {
                    crate::diagnostics::log(&format!(
                        "a released graphics pipeline could not be rebuilt: {:#010x}; its draws are left out",
                        error.code().0
                    ));
                    None
                }
            }
        });
        match built {
            Some((native, data)) => (native, data),
            None => (released.0, &self.unbuildable),
        }
    }
}

/// Keep `native` for the title's proxy, or release it and keep a recipe.
///
/// # Safety
/// As `Recipe::capture`, for the stream `native` was just created from.
pub(super) unsafe fn release(
    device: &Device,
    desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    native: ID3D12PipelineState,
    data: PipelineData,
) -> (ID3D12PipelineState, PipelineData) {
    let deferred = &device.state.deferred;
    if plan(deferred.created.fetch_add(1, Ordering::Relaxed), *LIMIT, false, false) == Plan::Keep {
        return (native, data);
    }
    // SAFETY: `desc` and what it points at are readable, with a null or live root (`# Safety`), as `capture`
    // requires.
    let Some(recipe) = (unsafe { Recipe::capture(desc, |bytes| deferred.share(bytes)) }) else {
        return (native, data);
    };
    static FIRST: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST, || {
        format!("graphics pipelines past the first {} are released until first use", *LIMIT)
    });
    let placeholder = deferred.placeholder.get_or_init(|| native.clone()).clone();
    drop(native);
    let mut released = PipelineData::default();
    released.lazy = Some(Box::new(Lazy::new(recipe, ptr::from_ref(device))));
    (placeholder, released)
}

/// A pipeline past the resident limit, not built until its first bind: the
/// proxy's host object and its recipe. `None` builds it now, as `release`
/// then decides.
///
/// # Safety
/// As `Recipe::capture`, for the title's stream.
pub(super) unsafe fn defer(
    device: &Device,
    desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
) -> Option<(ID3D12PipelineState, PipelineData)> {
    let deferred = &device.state.deferred;
    let created = deferred.created.load(Ordering::Relaxed);
    if plan(created, *LIMIT, *LAZY, deferred.placeholder.get().is_some()) != Plan::Defer {
        return None;
    }
    let placeholder = deferred.placeholder.get()?.clone();
    // SAFETY: `desc` and what it points at are readable, with a null or live root (`# Safety`).
    let recipe = unsafe { Recipe::capture(desc, |bytes| deferred.share(bytes)) }?;
    deferred.created.fetch_add(1, Ordering::Relaxed);
    static FIRST: std::sync::Once = std::sync::Once::new();
    crate::diagnostics::log_once(&FIRST, || {
        format!("graphics pipelines past the first {} are built at their first use", *LIMIT)
    });
    let mut data = PipelineData::default();
    data.lazy = Some(Box::new(Lazy::new(recipe, ptr::from_ref(device))));
    Some((placeholder, data))
}

#[cfg(test)]
#[path = "../tests/device/deferred.rs"]
mod tests;
