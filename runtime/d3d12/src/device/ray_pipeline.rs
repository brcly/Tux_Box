//! Link Xbox ray collections through the host device. Associations refer to
//! elements of the caller's array and must point into the translated array.
use super::{Device, Out, compute::root_signature, identity, shader_cache, state_object};
use core::{ffi::c_void, ptr, slice};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, Interface, Result};

#[repr(C)]
struct Collection {
    object: *mut c_void,
    count: u32,
    exports: *const D3D12_EXPORT_DESC,
}
const _: () = assert!(size_of::<Collection>() == size_of::<D3D12_EXISTING_COLLECTION_DESC>());

enum Payload {
    Root(*mut c_void),
    Collection(Collection),
    Association(D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION),
    Guest(*const c_void),
}
impl Payload {
    fn address(&self) -> *const c_void {
        match self {
            Self::Root(v) => ptr::from_ref(v).cast(),
            Self::Collection(v) => ptr::from_ref(v).cast(),
            Self::Association(v) => ptr::from_ref(v).cast(),
            Self::Guest(v) => *v,
        }
    }
}

/// # Safety
///
/// `desc` must be null or a state object description whose subobjects, payloads and everything they point at
/// stay readable until return, naming only this device's objects.
unsafe fn link(
    device: &Device,
    desc: *const D3D12_STATE_OBJECT_DESC,
    previous: Option<&ID3D12StateObject>,
) -> Result<ID3D12StateObject> {
    // SAFETY: `desc` is null or the title's state object description (`# Safety`).
    let desc = unsafe { desc.as_ref() }.ok_or(E_POINTER)?;
    let n = desc.NumSubobjects as usize;
    if !matches!(desc.Type, D3D12_STATE_OBJECT_TYPE_COLLECTION | D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE)
        || (n != 0 && desc.pSubobjects.is_null())
    {
        return Err(E_INVALIDARG.into());
    }
    let inputs = if n == 0 {
        &[]
    } else {
        // SAFETY: `pSubobjects` holds `NumSubobjects` subobjects (`# Safety`), `n` being non-zero here.
        unsafe { slice::from_raw_parts(desc.pSubobjects, n) }
    };
    let mut host = Vec::new();
    host.try_reserve_exact(n).map_err(|_| E_OUTOFMEMORY)?;
    host.extend_from_slice(inputs);
    // Associations can target later subobjects. The array has its final size,
    // and all pointers into it share the allocation used for the host call.
    let base = host.as_mut_ptr();
    let mut payloads = Vec::new();
    payloads.try_reserve_exact(n).map_err(|_| E_OUTOFMEMORY)?;
    let owner = identity(device).as_raw();
    for sub in inputs {
        let data = sub.pDesc;
        if data.is_null() {
            return Err(E_INVALIDARG.into());
        }
        let body = match sub.Type {
            D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE | D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE => {
                // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: a root signature
                // pointer (`# Safety`).
                let guest = unsafe { *data.cast::<*mut c_void>() };
                // SAFETY: `guest` is null or a live guest root signature (`# Safety`), and `owner` this
                // device.
                let native = unsafe { root_signature(guest, owner) }?;
                Payload::Root(native.map_or(ptr::null_mut(), Interface::as_raw))
            }
            D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION => {
                // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: a collection
                // description (`# Safety`).
                let guest = unsafe { &*data.cast::<Collection>() };
                let object =
                    // SAFETY: the collection is null or a live guest state object (`# Safety`), and `owner`
                    // this device.
                    unsafe { state_object::native(guest.object, owner) }.ok_or(E_INVALIDARG)?;
                if guest.count != 0 && guest.exports.is_null() {
                    return Err(E_INVALIDARG.into());
                }
                Payload::Collection(Collection { object: object.as_raw(), count: guest.count, exports: guest.exports })
            }
            D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION => {
                // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: an association
                // description (`# Safety`).
                let mut assoc = unsafe { *data.cast::<D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION>() };
                let offset =
                    (assoc.pSubobjectToAssociate as usize).checked_sub(inputs.as_ptr() as usize).ok_or(E_INVALIDARG)?;
                let stride = size_of::<D3D12_STATE_SUBOBJECT>();
                if !offset.is_multiple_of(stride)
                    || offset / stride >= n
                    || (assoc.NumExports != 0 && assoc.pExports.is_null())
                {
                    return Err(E_INVALIDARG.into());
                }
                assoc.pSubobjectToAssociate = base.wrapping_add(offset / stride);
                Payload::Association(assoc)
            }
            D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY => {
                // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: a DXIL library
                // description (`# Safety`).
                let library = unsafe { &*data.cast::<D3D12_DXIL_LIBRARY_DESC>() };
                let code = library.DXILLibrary;
                if code.pShaderBytecode.is_null()
                    || code.BytecodeLength == 0
                    || (library.NumExports != 0 && library.pExports.is_null())
                {
                    return Err(E_INVALIDARG.into());
                }
                // SAFETY: the library's bytecode is non-null with a sane length (checked above) and readable
                // (`# Safety`).
                if !shader_cache::portable_library(unsafe {
                    slice::from_raw_parts(code.pShaderBytecode.cast(), code.BytecodeLength)
                }) {
                    return Err(E_NOTIMPL.into());
                }
                Payload::Guest(data)
            }
            D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG
            | D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK
            | D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION
            | D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG
            | D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG
            | D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP
            | D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1 => Payload::Guest(data),
            _ => return Err(E_NOTIMPL.into()),
        };
        payloads.push(body);
    }
    for (i, payload) in payloads.iter().enumerate() {
        // SAFETY: `base` points at `host`, which holds `n` subobjects, and `i < payloads.len() == n`.
        unsafe { (*base.add(i)).pDesc = payload.address() };
    }
    let translated = D3D12_STATE_OBJECT_DESC { pSubobjects: host.as_ptr(), ..*desc };
    crate::diagnostics::log_once(&std::sync::Once::new(), || {
        let mut collections = 0;
        let mut root_count = 0;
        let mut payload_bytes = None;
        let mut attribute_bytes = None;
        let mut recursion = None;
        for sub in inputs {
            match sub.Type {
                D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION => collections += 1,
                D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE => root_count += 1,
                D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG => {
                    // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: a shader
                    // config (`# Safety`).
                    let config = unsafe { &*sub.pDesc.cast::<D3D12_RAYTRACING_SHADER_CONFIG>() };
                    payload_bytes = Some(config.MaxPayloadSizeInBytes);
                    attribute_bytes = Some(config.MaxAttributeSizeInBytes);
                }
                D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG => {
                    // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: a pipeline
                    // config (`# Safety`).
                    recursion =
                        Some(unsafe { (*sub.pDesc.cast::<D3D12_RAYTRACING_PIPELINE_CONFIG>()).MaxTraceRecursionDepth });
                }
                D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1 => {
                    // SAFETY: a subobject of this type has this payload at its non-null `pDesc`: a pipeline
                    // config1 (`# Safety`).
                    recursion = Some(unsafe {
                        (*sub.pDesc.cast::<D3D12_RAYTRACING_PIPELINE_CONFIG1>()).MaxTraceRecursionDepth
                    });
                }
                _ => {}
            }
        }
        format!(
            "DXR state link type={} add={} collections={collections} global_roots={root_count} payload_bytes={payload_bytes:?} attribute_bytes={attribute_bytes:?} recursion={recursion:?}",
            desc.Type.0,
            previous.is_some()
        )
    });
    let result =
        // SAFETY: every pointer in `translated` reaches `host`, `payloads` or the title's description, all
        // alive until this returns (`# Safety`), as `compile` requires.
        unsafe { super::ray_compile::compile(&device.native.cast()?, &translated, previous) };
    if let Err(e) = &result {
        crate::diagnostics::recording_error(format_args!(
            "DXR pipeline link failed ({:#x}); subobject types {:?}",
            e.code().0,
            inputs.iter().map(|s| s.Type.0).collect::<Vec<_>>()
        ));
    }
    result
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn create(
    device: &Device,
    desc: *const D3D12_STATE_OBJECT_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let check = unsafe { crate::proxy::check_output::<ID3D12StateObject>(iid, out) };
    if check.is_err() {
        return check;
    }
    // SAFETY: `desc` is null or the title's state object description (the proxy contract), as `link`
    // requires.
    match unsafe { link(device, desc, None) } {
        // SAFETY: `out` was checked above (the proxy contract), and `desc` is the title's description, as
        // `wrap_pipeline` requires.
        Ok(native) => unsafe { state_object::wrap_pipeline(device, native, desc, ptr::null_mut(), out) },
        Err(err) => err.code(),
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn add(
    device: &Device,
    desc: *const D3D12_STATE_OBJECT_DESC,
    previous: *mut c_void,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: `iid` and `out` are null or valid (the proxy contract), as `check_output` requires.
    let check = unsafe { crate::proxy::check_output::<ID3D12StateObject>(iid, out) };
    if check.is_err() {
        return check;
    }
    let previous_guest = previous;
    let Some(previous) =
        // SAFETY: `previous_guest` is null or a live guest state object (the proxy contract), and the
        // identity is this device's.
        (unsafe { state_object::native(previous_guest, identity(device).as_raw()) })
    else {
        return E_INVALIDARG;
    };
    // SAFETY: `desc` is null or the title's state object description (the proxy contract), as `link`
    // requires.
    match unsafe { link(device, desc, Some(previous)) } {
        // SAFETY: `out` was checked above (the proxy contract), and `desc` is the title's description, as
        // `wrap_pipeline` requires.
        Ok(native) => unsafe { state_object::wrap_pipeline(device, native, desc, previous_guest, out) },
        Err(err) => err.code(),
    }
}
