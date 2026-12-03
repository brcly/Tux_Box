//! Do-nothing pipelines for Xbox shaders that do not translate yet.
//!
//! A title treats pipeline creation failure as fatal or takes error paths that
//! never run on the console (ProjectScarlett later dereferences a freed object).
//! Returning a valid pipeline whose draws and dispatches have no effect keeps
//! the title on its normal path; the failure itself is still logged with the
//! shader hashes for preparation. Disable with `TUXBOX_NULL_PIPELINES=0`.
//! `TUXBOX_SKIP_SHADERS` gives named compute shaders the same stand-in, and
//! drops the draws of graphics pipelines that use a named shader.
//!
//! The shaders bind no resources, so they are compatible with any root
//! signature. The vertex shader emits a clipped position (w = 0); the pixel
//! shader writes nothing.
use std::sync::{LazyLock, Mutex, OnceLock};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::core::{Interface, s, w};

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Vertex,
    Pixel,
    Compute,
}

/// Guest shaders to leave out even though they translate, named in
/// `TUXBOX_SKIP_SHADERS` by the start of their source digest: the hex that
/// `TUXBOX_TRACE_GPU_FAULT` and the pipeline labels print. Leaving a suspect
/// out shows whether it is what hangs or faults the GPU.
static LISTED: LazyLock<Vec<String>> =
    LazyLock::new(|| skip_list(std::env::var("TUXBOX_SKIP_SHADERS").as_deref().unwrap_or("")));

pub(super) fn skipped(source: &str) -> bool {
    listed(&LISTED, source)
}

/// Whether anything is named, so pipelines that can't match skip hashing.
pub(super) fn skipping() -> bool {
    !LISTED.is_empty()
}

/// The first of a pipeline's stage digests that the list names.
pub(super) fn first_listed<'a>(list: &[String], sources: &'a [String]) -> Option<&'a str> {
    sources.iter().find(|source| listed(list, source)).map(String::as_str)
}

/// The named stage of a graphics pipeline whose draws are left out.
pub(super) fn skipped_stage(sources: &[String]) -> Option<&str> {
    first_listed(&LISTED, sources)
}

/// The prefixes in a comma-separated list. A prefix shorter than the eight
/// digits the labels print would leave out shaders nobody named, so it is
/// ignored, as is anything that is not hex.
pub(super) fn skip_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|entry| entry.trim().to_ascii_lowercase())
        .filter(|entry| (8..=64).contains(&entry.len()) && entry.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

pub(super) fn listed(list: &[String], source: &str) -> bool {
    list.iter().any(|prefix| source.starts_with(prefix.as_str()))
}

pub(super) fn enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("TUXBOX_NULL_PIPELINES").is_none_or(|v| v != "0"));
    *ENABLED
}

/// DXBC for a resource-free shader of this stage, compiled once.
pub(super) fn shader(stage: Stage) -> Option<&'static [u8]> {
    static CODE: [OnceLock<Option<Vec<u8>>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let (index, source, profile) = match stage {
        Stage::Vertex => (0, "float4 main() : SV_Position { return 0; }", s!("vs_5_0")),
        Stage::Pixel => (1, "void main() { }", s!("ps_5_0")),
        Stage::Compute => (2, "[numthreads(1, 1, 1)] void main() { }", s!("cs_5_0")),
    };
    CODE[index].get_or_init(|| compile(source, profile)).as_deref()
}

pub(crate) fn compile(source: &str, profile: windows::core::PCSTR) -> Option<Vec<u8>> {
    type Compile = unsafe extern "system" fn(
        *const core::ffi::c_void,
        usize,
        *const i8,
        *const core::ffi::c_void,
        *const core::ffi::c_void,
        *const u8,
        *const u8,
        u32,
        u32,
        *mut *mut core::ffi::c_void,
        *mut *mut core::ffi::c_void,
    ) -> windows::core::HRESULT;
    // Serialize: compilation happens at most three times per process.
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the library comes from System32 and `D3DCompile` has the `Compile` signature; the source is
    // passed with its length, the names are NUL-terminated literals, and the blob the call returns is owned
    // here and read within its size.
    unsafe {
        let library = LoadLibraryExW(w!("d3dcompiler_47.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
        let compile: Compile = core::mem::transmute(GetProcAddress(library, s!("D3DCompile"))?);
        let mut raw = core::ptr::null_mut();
        compile(
            source.as_ptr().cast(),
            source.len(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            s!("main").as_ptr(),
            profile.as_ptr(),
            0,
            0,
            &mut raw,
            core::ptr::null_mut(),
        )
        .ok()
        .ok()?;
        let blob = windows::Win32::Graphics::Direct3D::ID3DBlob::from_raw(raw);
        Some(core::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec())
    }
}

pub(crate) fn bytecode(code: &[u8]) -> windows::Win32::Graphics::Direct3D12::D3D12_SHADER_BYTECODE {
    windows::Win32::Graphics::Direct3D12::D3D12_SHADER_BYTECODE {
        pShaderBytecode: code.as_ptr().cast(),
        BytecodeLength: code.len(),
    }
}

/// Count and occasionally report substituted pipelines. Counts are per kind
/// so each "so far" label describes the pipelines it names.
pub(super) fn substituted(kind: &'static str) {
    crate::progress::stand_in();
    crate::failures::stand_in();
    static COUNTS: Mutex<Vec<(&str, u64)>> = Mutex::new(Vec::new());
    let count = bump(&mut COUNTS.lock().unwrap_or_else(|e| e.into_inner()), kind);
    if count.is_power_of_two() {
        crate::diagnostics::log_once(&std::sync::Once::new(), || {
            format!("substituted null {kind} pipeline for an untranslated shader ({count} so far)")
        });
    }
}

fn bump(counts: &mut Vec<(&'static str, u64)>, kind: &'static str) -> u64 {
    match counts.iter_mut().find(|(seen, _)| *seen == kind) {
        Some((_, count)) => {
            *count += 1;
            *count
        }
        None => {
            counts.push((kind, 1));
            1
        }
    }
}

#[cfg(test)]
#[path = "../tests/device/fallback.rs"]
mod tests;
