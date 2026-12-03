//! Exercise the real guest-memory allocator and submission check, independently
//! of console-program recognition. The captured scene is also queried on the GPU.
use super::*;
use crate::device::blas;
use core::{ffi::c_void, ptr};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
use windows::core::{GUID, HRESULT, Interface};

unsafe fn slot<F: Copy>(object: *mut c_void, index: usize) -> F {
    let table = unsafe { *object.cast::<*const *const c_void>() };
    unsafe { core::mem::transmute_copy(&*table.add(index)) }
}

struct Fixture {
    object: IUnknown,
    _allocator: IUnknown,
    owner: IUnknown,
    memory: *mut c_void,
}

impl Fixture {
    fn new() -> Self {
        let mut raw = ptr::null_mut();
        unsafe { crate::device::create(ptr::null_mut(), ID3D12Device::IID, &mut raw) }
            .ok()
            .expect("hardware device required");
        let owner = unsafe { IUnknown::from_raw(raw) };
        let create: unsafe extern "system" fn(
            *mut c_void,
            D3D12_COMMAND_LIST_TYPE,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT = unsafe { slot(owner.as_raw(), 9) };
        unsafe { create(owner.as_raw(), D3D12_COMMAND_LIST_TYPE_DIRECT, &ID3D12CommandAllocator::IID, &mut raw) }
            .ok()
            .unwrap();
        let allocator = unsafe { IUnknown::from_raw(raw) };
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const u32,
            *mut c_void,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT = unsafe { slot(owner.as_raw(), 73) };
        let desc = [D3D12_COMMAND_LIST_TYPE_DIRECT.0 as u32, 0, 1, 0];
        unsafe {
            create(
                owner.as_raw(),
                desc.as_ptr(),
                allocator.as_raw(),
                ptr::null_mut(),
                &ID3D12GraphicsCommandList::IID,
                &mut raw,
            )
        }
        .ok()
        .unwrap();
        let object = unsafe { IUnknown::from_raw(raw) };
        let memory = unsafe { VirtualAlloc(None, 4 * 1024 * 1024, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!memory.is_null());
        Self { object, _allocator: allocator, owner, memory }
    }

    fn list(&self) -> &crate::commands::List {
        unsafe { crate::commands::guest_list(self.object.as_raw(), self.owner.as_raw()) }.unwrap()
    }

    fn device(&self) -> ID3D12Device {
        let mut device = None;
        unsafe { self.list().native.GetDevice(&mut device) }.unwrap();
        device.unwrap()
    }

    fn address(&self) -> u64 {
        self.memory.addr() as u64
    }

    fn target(&self, bytes: u64) -> ID3D12Resource {
        unsafe { blas::build_destination(&self.owner, self.address(), bytes, 0, false) }.unwrap().unwrap().0
    }

    fn publish(&self, resource: &ID3D12Resource) {
        let submission = unsafe { blas::begin_submission(&self.owner) };
        unsafe {
            blas::publish_destination(
                &self.owner,
                self.address(),
                resource.GetGPUVirtualAddress(),
                Some(resource),
                Some(resource.GetDesc().Width),
            )
        };
        submission.commit();
    }

    fn capture(&self) -> SceneCheck {
        let location = SceneLocation::Address(self.address());
        let view = unsafe { location.resolve(&self.owner) }.unwrap();
        let scene = unsafe { view.resolve(&self.owner) }.unwrap();
        SceneCheck { locations: vec![(location, view)], scenes: vec![scene], geometry: None }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.memory, 0, MEM_RELEASE) }.unwrap();
    }
}

fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let properties = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut resource = None;
    unsafe { device.CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }
        .unwrap();
    resource.unwrap()
}

fn upload(device: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
    let resource = buffer(device, bytes.len() as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    blas::fill_upload(&resource, bytes).unwrap();
    resource
}

fn bytes<T>(value: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts(ptr::from_ref(value).cast(), size_of::<T>()) }
}

fn submit(device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    unsafe {
        list.Close().unwrap();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let wait = WaitForSingleObject(event, 10_000);
        CloseHandle(event).unwrap();
        assert_eq!(wait, WAIT_OBJECT_0, "scene GPU work did not complete");
    }
}

fn list(device: &ID3D12Device) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }.unwrap();
    (allocator, list)
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// A real one-triangle scene, in storage chosen by the production allocator.
fn build_scene(fixture: &Fixture) -> (ID3D12Resource, ID3D12Resource) {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT;
    let device = fixture.device();
    let device5: ID3D12Device5 = device.cast().unwrap();
    let vertices = upload(&device, bytes(&[0f32, 0., 0., 1., 0., 0., 0., 1., 0.]));
    let mut geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        ..Default::default()
    };
    geometry.Anonymous.Triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
        VertexCount: 3,
        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
            StartAddress: unsafe { vertices.GetGPUVirtualAddress() },
            StrideInBytes: 12,
        },
        ..Default::default()
    };
    let mut bottom = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    bottom.Anonymous.pGeometryDescs = &geometry;
    let mut size = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&bottom, &mut size) };
    let blas = buffer(
        &device,
        size.ResultDataMaxSizeInBytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    );
    // Native instance layout: 3x4 transform, ID/mask, contribution/flags, BLAS VA.
    let mut instance = [0u32; 16];
    for index in [0, 5, 10] {
        instance[index] = 1f32.to_bits();
    }
    instance[12] = 37 | (255 << 24);
    let address = unsafe { blas.GetGPUVirtualAddress() };
    instance[14] = address as u32;
    instance[15] = (address >> 32) as u32;
    let instances = upload(&device, bytes(&instance));
    let mut top = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    top.Anonymous.InstanceDescs = unsafe { instances.GetGPUVirtualAddress() };
    let mut top_size = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&top, &mut top_size) };
    let scene = fixture.target(top_size.ResultDataMaxSizeInBytes);
    let scratch = buffer(
        &device,
        size.ScratchDataSizeInBytes.max(top_size.ScratchDataSizeInBytes),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let (_allocator, list) = list(&device);
    let list4: ID3D12GraphicsCommandList4 = list.cast().unwrap();
    for (inputs, destination) in [(bottom, &blas), (top, &scene)] {
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            Inputs: inputs,
            DestAccelerationStructureData: unsafe { destination.GetGPUVirtualAddress() },
            ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
            ..Default::default()
        };
        unsafe { list4.BuildRaytracingAccelerationStructure(&build, None) };
        uav_barrier(&list);
    }
    submit(&device, &list);
    fixture.publish(&scene);
    (scene, blas)
}

fn ray_shader() -> Vec<u8> {
    use windows::Win32::Graphics::Direct3D::Dxc::*;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{s, w};
    let source = b"RaytracingAccelerationStructure scene:register(t0); RWByteAddressBuffer result:register(u0);\n\
        [numthreads(1,1,1)] void main() { RayDesc ray; ray.Origin=float3(.25,.25,-1); ray.Direction=float3(0,0,1);\
        ray.TMin=0; ray.TMax=10; RayQuery<RAY_FLAG_FORCE_OPAQUE> query; query.TraceRayInline(scene,0,255,ray);\
        while(query.Proceed()){} result.Store(0,query.CommittedStatus()==COMMITTED_TRIANGLE_HIT?query.CommittedInstanceID():0xffffffff);\
        result.Store(4,asuint(query.CommittedRayT())); }";
    let module = unsafe { LoadLibraryW(w!("dxcompiler.dll")) }.expect("stage matching x64 DXC for scene GPU test");
    let entry = unsafe { GetProcAddress(module, s!("DxcCreateInstance")) }.unwrap();
    let create: unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT =
        unsafe { core::mem::transmute(entry) };
    let mut raw = ptr::null_mut();
    unsafe { create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw) }.ok().unwrap();
    let compiler = unsafe { IDxcCompiler3::from_raw(raw) };
    let input = DxcBuffer { Ptr: source.as_ptr().cast(), Size: source.len(), Encoding: DXC_CP_UTF8.0 };
    let result: IDxcResult =
        unsafe { compiler.Compile(&input, Some(&[w!("-T"), w!("cs_6_5"), w!("-E"), w!("main")]), None) }.unwrap();
    unsafe { result.GetStatus() }.unwrap().ok().unwrap();
    let blob = unsafe { result.GetResult() }.unwrap();
    let code = unsafe { core::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()) }.to_vec();
    drop((blob, result, compiler));
    unsafe { windows::Win32::Foundation::FreeLibrary(module) }.unwrap();
    code
}

fn query_captured_scene(fixture: &Fixture, scene: &SceneCheck) {
    query_scene(fixture, scene, 37);
}

fn query_scene(fixture: &Fixture, scene: &SceneCheck, id: u32) {
    let device = fixture.device();
    let mut params = [D3D12_ROOT_PARAMETER::default(); 2];
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), ..Default::default() };
    let mut serialized: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut serialized, None) }.unwrap();
    let serialized = serialized.unwrap();
    let root: ID3D12RootSignature = unsafe {
        device.CreateRootSignature(
            0,
            core::slice::from_raw_parts(serialized.GetBufferPointer().cast(), serialized.GetBufferSize()),
        )
    }
    .unwrap();
    let code = ray_shader();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: core::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc) }.unwrap();
    // pRootSignature uses ManuallyDrop in the Windows bindings.
    drop(core::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    let output = buffer(&device, 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    let readback = buffer(&device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    let seed = upload(&device, bytes(&[0xdeadbeefu32; 4]));
    let (_allocator, list) = list(&device);
    let transition = |from, to| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: core::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: core::mem::ManuallyDrop::new(Some(output.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
        ..Default::default()
    };
    unsafe {
        list.CopyBufferRegion(&output, 0, &seed, 0, 16);
        let mut barrier = transition(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list.ResourceBarrier(core::slice::from_ref(&barrier));
        core::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootShaderResourceView(0, scene.scenes[0].1);
        list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        let mut barrier = transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.ResourceBarrier(core::slice::from_ref(&barrier));
        core::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
        list.CopyBufferRegion(&readback, 0, &output, 0, 16);
    }
    submit(&device, &list);
    let mut mapped = ptr::null_mut();
    unsafe { readback.Map(0, None, Some(&mut mapped)) }.unwrap();
    let found: [u32; 4] = unsafe { mapped.cast::<[u32; 4]>().read() };
    unsafe { readback.Unmap(0, None) };
    assert_eq!(found, [id, 1f32.to_bits(), 0xdeadbeef, 0xdeadbeef], "captured scene hit and output guards");
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn a_later_recording_allocation_does_not_replace_the_published_inline_scene() {
    let fixture = Fixture::new();
    let (old, _blas) = build_scene(&fixture);
    let captured = fixture.capture();
    let later = fixture.target(unsafe { old.GetDesc() }.Width + 65536);
    assert_ne!(
        unsafe { old.GetGPUVirtualAddress() },
        unsafe { later.GetGPUVirtualAddress() },
        "real allocator replacement required"
    );
    assert_eq!(
        unsafe { blas::submitted_address(&fixture.owner, fixture.address()) },
        captured.scenes[0].1,
        "allocation alone must not publish the later recording"
    );
    captured.validate(fixture.list()).expect("the earlier published scene must survive a later recording allocation");
    query_captured_scene(&fixture, &captured);
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn root_scene_checks_are_replayed_and_refuse_a_published_successor_or_removal() {
    let fixture = Fixture::new();
    let old = fixture.target(256);
    fixture.publish(&old);
    let captured = fixture.capture();
    assert!(captured.recheck_on_submit(), "root scenes need queue-ordered checks too");
    let later = fixture.target(unsafe { old.GetDesc() }.Width + 65536);
    assert_ne!(
        unsafe { old.GetGPUVirtualAddress() },
        unsafe { later.GetGPUVirtualAddress() },
        "a real successor is required"
    );
    fixture.publish(&later);
    assert!(captured.validate(fixture.list()).is_err(), "a submitted successor is not the recorded scene");
    fixture.publish(&old);
    captured.validate(fixture.list()).unwrap();
    unsafe { blas::publish_release(&fixture.owner, fixture.address(), old.GetGPUVirtualAddress()) };
    assert!(captured.validate(fixture.list()).is_err(), "retaining storage must not resurrect a removed scene");
}

/// Record a top-level build of `count` instances at the fixture's address, as
/// a title does. Returns the storage it writes. The recording is not executed.
fn record_scene(fixture: &Fixture, count: u32, instances: &ID3D12Resource) -> ID3D12Resource {
    let device: ID3D12Device5 = fixture.device().cast().unwrap();
    let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        NumDescs: count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    inputs.Anonymous.InstanceDescs = unsafe { instances.GetGPUVirtualAddress() };
    let mut size = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut size) };
    let scratch =
        buffer(&device, size.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        Inputs: inputs,
        DestAccelerationStructureData: fixture.address(),
        ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
        ..Default::default()
    };
    unsafe { crate::commands::build_raytracing::single(fixture.list(), &desc, 0, ptr::null()) };
    let storage = unsafe { blas::resolve(&fixture.owner, fixture.address()) }.unwrap().expect("the build was recorded");
    assert!(size.ResultDataMaxSizeInBytes <= unsafe { storage.GetDesc() }.Width);
    // The recorded commands name these, although they never run.
    core::mem::forget(scratch);
    storage
}

/// `count` overlapping instances of `bottom` that all report `id`.
fn instance_records(device: &ID3D12Device, bottom: &ID3D12Resource, count: usize, id: u32) -> ID3D12Resource {
    let address = unsafe { bottom.GetGPUVirtualAddress() };
    let mut record = [0u32; 16];
    for index in [0, 5, 10] {
        record[index] = 1f32.to_bits();
    }
    record[12] = id | (255 << 24);
    record[14] = address as u32;
    record[15] = (address >> 32) as u32;
    let data: Vec<u8> = (0..count).flat_map(|_| bytes(&record).to_vec()).collect();
    upload(device, &data)
}

#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn a_list_recorded_before_a_larger_rebuild_reads_the_rebuilt_scene() {
    const GROWN: u32 = 2000;
    let fixture = Fixture::new();
    let device = fixture.device();
    // The first scene's storage is chosen by the recorded build, then filled.
    let placeholder = buffer(&device, 64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let first = record_scene(&fixture, 1, &placeholder);
    let (scene, bottom) = build_scene(&fixture);
    assert_eq!(scene, first, "build_scene fills the recorded storage");
    let captured = fixture.capture();

    let records = instance_records(&device, &bottom, GROWN as usize, 41);
    let device5: ID3D12Device5 = device.cast().unwrap();
    let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        NumDescs: GROWN,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    inputs.Anonymous.InstanceDescs = unsafe { records.GetGPUVirtualAddress() };
    let mut size = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut size) };
    assert!(size.ResultDataMaxSizeInBytes > 65536, "the rebuild must outgrow one placement unit");
    let rebuilt = record_scene(&fixture, GROWN, &records);
    assert_eq!(unsafe { rebuilt.GetGPUVirtualAddress() }, captured.scenes[0].1, "the scene must not move");

    let scratch =
        buffer(&device, size.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let (_allocator, commands) = list(&device);
    let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        Inputs: inputs,
        DestAccelerationStructureData: unsafe { rebuilt.GetGPUVirtualAddress() },
        ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
        ..Default::default()
    };
    unsafe {
        commands.cast::<ID3D12GraphicsCommandList4>().unwrap().BuildRaytracingAccelerationStructure(&build, None)
    };
    uav_barrier(&commands);
    submit(&device, &commands);
    fixture.publish(&rebuilt);
    captured.validate(fixture.list()).expect("the rebuilt scene is the one the list recorded");
    query_scene(&fixture, &captured, 41);
}
