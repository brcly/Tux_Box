//! Load desktop DXC for generated rectangle shaders and executable DXIL inspection.
use core::{ffi::c_void, ptr, slice};
use std::sync::Arc;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, FreeLibrary};
use windows::Win32::Graphics::Direct3D::Dxc::*;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows::core::{GUID, HRESULT, Interface, Result, s, w};

fn with_compiler<T>(run: impl FnOnce(&IDxcCompiler3) -> Result<T>) -> Result<T> {
    type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
    // Both callers copy out their result before this optional DLL is unloaded.
    // SAFETY: a NUL-terminated literal name; the module is released below, after the compiler and every blob.
    let module = unsafe {
        LoadLibraryExW(w!("dxcompiler.dll"), None, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
    }
    .inspect_err(|error| {
        static FAILED: std::sync::Once = std::sync::Once::new();
        crate::diagnostics::log_once(&FAILED, || {
            format!(
                "dxcompiler.dll load failed {:#010x}; stage matching x64 dxcompiler.dll and dxil.dll",
                error.code().0
            )
        });
    })?;
    // SAFETY: the loaded DLL exports DxcCreateInstance with this signature. A
    // successful call returns one owned IDxcCompiler3 reference.
    let result = (|| unsafe {
        let entry = GetProcAddress(module, s!("DxcCreateInstance")).ok_or(E_NOTIMPL)?;
        let create: Create = core::mem::transmute(entry);
        let mut raw = ptr::null_mut();
        create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw).ok()?;
        let compiler = IDxcCompiler3::from_raw(raw);
        run(&compiler)
    })();
    // SAFETY: `module` was loaded above, and the compiler and blobs are released by now.
    let _ = unsafe { FreeLibrary(module) };
    result
}

pub(super) fn compile_rectangle(hlsl: &str) -> Result<Arc<[u8]>> {
    // SAFETY: the arguments and source live through compilation. The output is
    // copied from the COM blob before its last reference and the DLL are released.
    with_compiler(|compiler| unsafe {
        let source = DxcBuffer { Ptr: hlsl.as_ptr().cast(), Size: hlsl.len(), Encoding: DXC_CP_UTF8.0 };
        let result: IDxcResult =
            compiler.Compile(&source, Some(&[w!("-T"), w!("gs_6_0"), w!("-E"), w!("main")]), None)?;
        result.GetStatus()?.ok()?;
        let blob = result.GetResult()?;
        Ok(Arc::from(slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())))
    })
}

/// Disassemble the actual DXIL program part. Disassembling the container could
/// select its debug module, which can differ from the shader the driver executes.
pub(super) fn ordered_buffer_store(program: &[u8]) -> bool {
    // SAFETY: the program lives through Disassemble, and the UTF-8 listing is
    // borrowed within its buffer size while the blob and DLL are still alive.
    with_compiler(|compiler| unsafe {
        let object = DxcBuffer { Ptr: program.as_ptr().cast(), Size: program.len(), Encoding: 0 };
        let result: IDxcResult = compiler.Disassemble(&object)?;
        result.GetStatus()?.ok()?;
        let blob = result.GetResult()?;
        let ptr = blob.GetBufferPointer();
        let len = blob.GetBufferSize();
        if ptr.is_null() || len > isize::MAX as usize {
            return Err(E_INVALIDARG.into());
        }
        let bytes = slice::from_raw_parts(ptr.cast::<u8>(), len);
        let listing = std::str::from_utf8(bytes).map_err(|_| E_INVALIDARG)?;
        Ok(tuxbox_dxbc::ordered_dxil::reads_image_before_buffer_store(listing.trim_end_matches('\0')))
    })
    .unwrap_or(false)
}
