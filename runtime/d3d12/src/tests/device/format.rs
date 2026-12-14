use super::*;

#[test]
fn integer_targets_lose_blending_and_others_keep_it() {
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].BlendEnable = true.into();
    assert!(host_blend(&blend, &[DXGI_FORMAT_R8G8B8A8_UNORM]).is_none());
    let host = host_blend(&blend, &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UINT]).unwrap();
    assert!(host.IndependentBlendEnable.as_bool());
    assert!(host.RenderTarget[0].BlendEnable.as_bool());
    assert!(!host.RenderTarget[1].BlendEnable.as_bool());
}

/// A stream record as the title lays it out: the tag, then the payload at its
/// own alignment, padded to a pointer.
#[repr(C, align(8))]
struct Record<T> {
    tag: i32,
    value: T,
}

#[repr(C)]
struct BlendStream {
    root: Record<*mut core::ffi::c_void>,
    mesh: Record<D3D12_SHADER_BYTECODE>,
    pixel: Record<D3D12_SHADER_BYTECODE>,
    blend: Record<D3D12_BLEND_DESC>,
    topology: Record<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    targets: Record<D3D12_RT_FORMAT_ARRAY>,
}

/// DXIL for `source` with entry `main`, from the DXC staged beside the tests.
fn compile(source: &str, target: windows::core::PCWSTR) -> Vec<u8> {
    use windows::Win32::Graphics::Direct3D::Dxc::*;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{GUID, HRESULT, Interface, s, w};
    // SAFETY: loading the staged compiler has no preconditions.
    let module = unsafe { LoadLibraryW(w!("dxcompiler.dll")) }.expect("stage x64 DXC beside the GPU tests");
    // SAFETY: the module is loaded and the name is a valid C string.
    let entry = unsafe { GetProcAddress(module, s!("DxcCreateInstance")) }.expect("DxcCreateInstance export");
    type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut core::ffi::c_void) -> HRESULT;
    // SAFETY: DxcCreateInstance has this signature.
    let create: Create = unsafe { core::mem::transmute(entry) };
    let mut raw = core::ptr::null_mut();
    // SAFETY: the class and interface ids are valid and the output a local.
    unsafe { create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw) }.unwrap();
    // SAFETY: the call returned one owned reference.
    let compiler = unsafe { IDxcCompiler3::from_raw(raw) };
    let input = DxcBuffer { Ptr: source.as_ptr().cast(), Size: source.len(), Encoding: DXC_CP_UTF8.0 };
    // SAFETY: the source buffer and arguments are live for the call.
    let result: IDxcResult = unsafe { compiler.Compile(&input, Some(&[w!("-T"), target, w!("-E"), w!("main")]), None) }
        .expect("DXC compile");
    // SAFETY: the result is live.
    unsafe { result.GetStatus() }.unwrap().ok().expect("the shader compiles");
    // SAFETY: the result is live and compiled.
    let blob = unsafe { result.GetResult() }.unwrap();
    // SAFETY: the blob owns this many readable bytes.
    unsafe { core::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) }.to_vec()
}

#[cfg_attr(miri, ignore = "builds a pipeline on a GPU")]
#[test]
fn a_stream_that_blends_into_an_integer_target_builds() {
    use core::ffi::c_void;
    use windows::core::{Interface, w};
    // ProjectScarlett's mesh G-buffer pipelines leave blending on for an
    // R8_UINT target. The console ignores it there; vkd3d-proton refuses the
    // whole pipeline with E_INVALIDARG, and every draw with it is left out.
    let mut raw = core::ptr::null_mut();
    // SAFETY: the profile and IID are valid and the factory initializes the output.
    let status = unsafe {
        crate::create_device(
            core::ptr::null_mut(),
            crate::PROFILE_20004_DEFAULT.as_ptr().cast(),
            &ID3D12Device11::IID,
            &mut raw,
        )
    };
    if status.is_err() {
        eprintln!("skipped: creating the hardware device failed: {status:?}");
        return;
    }
    // SAFETY: the factory returns a guest device proxy with one owned COM reference.
    let device = unsafe { windows::core::IUnknown::from_raw(raw) };
    let slot = |index: usize| {
        // SAFETY: the guest device's vtable has at least `index + 1` slots.
        unsafe { *(*device.as_raw().cast::<*const *const c_void>()).add(index) }
    };
    let root_desc = D3D12_ROOT_SIGNATURE_DESC::default();
    let mut blob = None;
    // SAFETY: the description is a local and the output a local.
    unsafe { D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
    let blob = blob.expect("root signature blob");
    type CreateRoot = unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const c_void,
        usize,
        *const windows::core::GUID,
        *mut *mut c_void,
    ) -> windows::core::HRESULT;
    // SAFETY: slot 16 is CreateRootSignature.
    let create_root: CreateRoot = unsafe { core::mem::transmute(slot(16)) };
    let mut root = core::ptr::null_mut();
    // SAFETY: the blob is live and the output a local.
    let status = unsafe {
        create_root(
            device.as_raw(),
            0,
            blob.GetBufferPointer(),
            blob.GetBufferSize(),
            &ID3D12RootSignature::IID,
            &mut root,
        )
    };
    assert!(status.is_ok(), "CreateRootSignature: {status:?}");
    // SAFETY: the call returned one owned reference.
    let root = unsafe { windows::core::IUnknown::from_raw(root) };
    let mesh = compile(
        "struct V { float4 p : SV_Position; };\n\
         [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]\n\
         void main(out vertices V v[3], out indices uint3 t[1]) {\n\
             SetMeshOutputCounts(3, 1);\n\
             v[0].p = float4(0, 0, 0, 1); v[1].p = float4(1, 0, 0, 1); v[2].p = float4(0, 1, 0, 1);\n\
             t[0] = uint3(0, 1, 2);\n\
         }",
        w!("ms_6_5"),
    );
    let pixel = compile("uint main() : SV_Target0 { return 1; }", w!("ps_6_5"));
    let code =
        |code: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ONE,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ONE,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
    targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
    let stream = BlendStream {
        root: Record { tag: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0, value: root.as_raw() },
        // The console's own mesh-shader tag, which the host path rewrites.
        mesh: Record { tag: 24, value: code(&mesh) },
        pixel: Record { tag: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0, value: code(&pixel) },
        blend: Record { tag: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0, value: blend },
        topology: Record {
            tag: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0,
            value: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        },
        targets: Record { tag: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0, value: targets },
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<BlendStream>(),
        pPipelineStateSubobjectStream: core::ptr::from_ref(&stream).cast_mut().cast(),
    };
    // The title's entry point stands in a pipeline that draws nothing when
    // the host refuses a mesh pipeline, so build the host pipeline directly.
    // SAFETY: the factory allocated this exact device proxy and `device` keeps it live.
    let guest = unsafe { &*device.as_raw().cast::<crate::device::Device>() };
    let mut data = crate::device::compute::PipelineData::default();
    // SAFETY: the stream and everything it points at are live locals, and its root a live guest root.
    let built = unsafe { super::super::stream::create(guest, &desc, &mut data) };
    assert!(built.is_ok(), "the host refused the stream pipeline: {:?}", built.err());

    // The same stream can be built on first bind. With frame logging enabled
    // that work belongs to the binding frame, and a repeat bind adds nothing.
    use crate::device::deferred::{Lazy, Recipe};
    use crate::diagnostics::frame_breakdown::{self, Part};
    let native = built.unwrap();
    // SAFETY: the original stream and guest root are still live.
    let recipe = unsafe { Recipe::capture(&desc, |bytes| bytes.into()) }.unwrap();
    let lazy = Lazy::new(recipe, guest);
    if frame_breakdown::enabled() {
        frame_breakdown::take();
    }
    let first = lazy.resolve((&native, &data));
    assert!(!first.1.skip_draws);
    let second = lazy.resolve((&native, &data));
    assert!(core::ptr::eq(first.1, second.1));
    if frame_breakdown::enabled() {
        let frame = frame_breakdown::take();
        assert_eq!(frame.totals[Part::Pipelines as usize], 1);
        assert!(frame.pipeline.what.starts_with("first-bind "));
        assert!(frame.pipeline.ns > 0);
        assert_eq!(frame.totals[Part::Pipeline as usize], frame.pipeline.ns);
    }
}
