// One opaque triangle and the translated BVH64 walk. The walk stores CommittedRayT.
#include "../independent-shaders/context.h"
#include <array>
#include <cstdint>

using namespace shader_control;

static ComPtr<ID3D12Resource> as_buffer(ID3D12Device* device, UINT64 bytes, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES props{};
    props.Type = D3D12_HEAP_TYPE_DEFAULT;
    props.VisibleNodeMask = props.CreationNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.MipLevels = desc.DepthOrArraySize = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> result;
    check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                          IID_PPV_ARGS(&result)), "acceleration structure");
    return result;
}

int main() {
    FILE* receipt{};
    if (fopen_s(&receipt, "result.txt", "wb")) return 2;
    int code = 0;
    try {
        Context ctx(receipt);
        ComPtr<ID3D12Device5> device;
        check(ctx.device.As(&device), "device5");
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 tier{};
        check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &tier, sizeof(tier)), "raytracing tier");
        if (tier.RaytracingTier == D3D12_RAYTRACING_TIER_NOT_SUPPORTED)
            throw std::runtime_error("raytracing is not supported");

        const float vertices[] = {0, 0, 0, 0, 1, 0, 1, 0, 0};
        auto vertex_upload = buffer(device.Get(), sizeof(vertices), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload(vertex_upload.Get(), vertices, sizeof(vertices));

        D3D12_RAYTRACING_GEOMETRY_DESC geometry{};
        geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        geometry.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        geometry.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        geometry.Triangles.VertexCount = 3;
        geometry.Triangles.VertexBuffer.StartAddress = vertex_upload->GetGPUVirtualAddress();
        geometry.Triangles.VertexBuffer.StrideInBytes = 12;

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bottom_inputs{};
        bottom_inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        bottom_inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        bottom_inputs.NumDescs = 1;
        bottom_inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        bottom_inputs.pGeometryDescs = &geometry;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bottom_info{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&bottom_inputs, &bottom_info);
        auto blas = as_buffer(device.Get(), bottom_info.ResultDataMaxSizeInBytes,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        auto scratch = as_buffer(device.Get(), bottom_info.ScratchDataSizeInBytes,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        D3D12_RAYTRACING_INSTANCE_DESC instance{};
        instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1;
        instance.InstanceMask = 1;
        instance.AccelerationStructure = blas->GetGPUVirtualAddress();
        auto instance_upload = buffer(device.Get(), sizeof(instance), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload(instance_upload.Get(), &instance, sizeof(instance));

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS top_inputs{};
        top_inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        top_inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        top_inputs.NumDescs = 1;
        top_inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        top_inputs.InstanceDescs = instance_upload->GetGPUVirtualAddress();
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO top_info{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs, &top_info);
        auto tlas = as_buffer(device.Get(), top_info.ResultDataMaxSizeInBytes,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        auto top_scratch = as_buffer(device.Get(), top_info.ScratchDataSizeInBytes,
                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        D3D12_DESCRIPTOR_RANGE ranges[] = {
            {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0},
            {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 900, 1},
        };
        D3D12_ROOT_PARAMETER table{};
        table.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        table.DescriptorTable = {2, ranges};
        D3D12_ROOT_SIGNATURE_DESC description{1, &table, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> serialized;
        check(D3D12SerializeRootSignature(&description, D3D_ROOT_SIGNATURE_VERSION_1, &serialized, nullptr), "serialize root");
        ComPtr<ID3D12RootSignature> root;
        check(device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(), IID_PPV_ARGS(&root)), "root");
        const auto code = read_shader("query");
        D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc{};
        pipeline_desc.pRootSignature = root.Get();
        pipeline_desc.CS = {code.data(), code.size()};
        ComPtr<ID3D12PipelineState> pipeline;
        check(device->CreateComputePipelineState(&pipeline_desc, IID_PPV_ARGS(&pipeline)), "pipeline");

        constexpr UINT words = 16;
        std::array<UINT, words> seed{};
        for (UINT i = 0; i < words; ++i) seed[i] = 0x76540000u + i;
        auto upload_buf = buffer(device.Get(), sizeof(seed), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto output = buffer(device.Get(), sizeof(seed), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto readback = buffer(device.Get(), sizeof(seed), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        upload(upload_buf.Get(), seed.data(), sizeof(seed));

        D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        ComPtr<ID3D12DescriptorHeap> heap;
        check(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)), "heap");
        auto cpu = heap->GetCPUDescriptorHandleForHeapStart();
        const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Format = DXGI_FORMAT_R32_TYPELESS;
        uav.Buffer = {0, words, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW};
        device->CreateUnorderedAccessView(output.Get(), nullptr, &uav, cpu);
        cpu.ptr += step;
        D3D12_SHADER_RESOURCE_VIEW_DESC scene{};
        scene.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        scene.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        scene.RaytracingAccelerationStructure.Location = tlas->GetGPUVirtualAddress();
        device->CreateShaderResourceView(nullptr, &scene, cpu);

        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList4> list;
        check(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&allocator)), "allocator");
        check(device->CreateCommandList(0, queue_desc.Type, allocator.Get(), pipeline.Get(), IID_PPV_ARGS(&list)), "list");
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bottom{};
        bottom.Inputs = bottom_inputs;
        bottom.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
        bottom.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        list->BuildRaytracingAccelerationStructure(&bottom, 0, nullptr);
        D3D12_RESOURCE_BARRIER built{};
        built.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        built.UAV.pResource = blas.Get();
        list->ResourceBarrier(1, &built);
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC top{};
        top.Inputs = top_inputs;
        top.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
        top.ScratchAccelerationStructureData = top_scratch->GetGPUVirtualAddress();
        list->BuildRaytracingAccelerationStructure(&top, 0, nullptr);
        built.UAV.pResource = tlas.Get();
        list->ResourceBarrier(1, &built);
        list->CopyBufferRegion(output.Get(), 0, upload_buf.Get(), 0, sizeof(seed));
        transition(list.Get(), output.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ID3D12DescriptorHeap* heaps[] = {heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
        list->Dispatch(1, 1, 1);
        transition(list.Get(), output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, sizeof(seed));
        submit_and_wait(device.Get(), ctx.queue.Get(), list.Get());
        write_buffer(readback.Get(), "query", sizeof(seed));
        std::fprintf(receipt, "query_words=%u\n", words);
    } catch (const std::exception& error) {
        std::fprintf(receipt, "error=%s\n", error.what());
        code = 1;
    }
    return fclose(receipt) ? 2 : code;
}
