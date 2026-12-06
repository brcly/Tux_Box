#include "frame_stream.h"
#include <fstream>
#include <vector>
#include <cstring>
using frame_abi::check;
using frame_abi::ComPtr;

using Stream = frame_abi::MeshPipelineStream;

static ComPtr<ID3D12Resource> buffer(ID3D12Device* d, D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = 8 * 8 * 4;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (type == D3D12_HEAP_TYPE_DEFAULT)
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> result;
    check(d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                     type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ
                                              : D3D12_RESOURCE_STATE_COPY_DEST,
                                     nullptr, IID_PPV_ARGS(&result)),
          "create buffer");
    return result;
}

static std::vector<char> load(const char* path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = stream.tellg();
    if (size <= 0 || size > 16 * 1024 * 1024)
        throw std::runtime_error("invalid shader file");
    std::vector<char> data(static_cast<size_t>(size));
    stream.seekg(0);
    if (!stream.read(data.data(), size))
        throw std::runtime_error("shader read");
    return data;
}

static void run(const char* name, bool draw, bool clipped, FILE* file) {
    const auto mesh = load((std::string(name) + ".cso").c_str());
    const std::string id(name);
    const bool clipAttributes = id.find("clip-attributes-") != std::string::npos;
    const auto pixel = load(clipAttributes ? "clip-pixel.cso" : id.find("widest-") != std::string::npos ? "widest-pixel.cso" :
                            id.find("wide-") != std::string::npos ? "wide-pixel.cso" : "pixel.cso");
    ComPtr<ID3D12Device> provider;
    check(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&provider)), "desktop device");
    const bool bound = id.find("bound-") != std::string::npos;
    const bool heapRead = id.find("heap-") != std::string::npos;
    D3D12_ROOT_PARAMETER params[3]{};
    auto& parameter = params[0];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].Descriptor = {9, 3};
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants = {33, 1, 2};
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
    D3D12_ROOT_SIGNATURE_DESC desc{bound ? 3u : 1u, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    if (heapRead) desc.Flags = static_cast<D3D12_ROOT_SIGNATURE_FLAGS>(0x400);
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr), "serialize root");
    ComPtr<ID3D12RootSignature> root;
    check(provider->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)),
          "create root");
    ComPtr<ID3D12Device2> owner;
    check(root->GetDevice(IID_PPV_ARGS(&owner)), "get owning device");
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 gpu{};
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "DXGI factory");
    check(factory->EnumAdapterByLuid(owner->GetAdapterLuid(), IID_PPV_ARGS(&adapter)), "DXGI adapter");
    check(adapter->GetDesc1(&gpu), "GPU description");
    std::fprintf(file, "%s_%s_adapter=%04x:%04x\n", name, clipped ? "clipped" : "full", gpu.VendorId, gpu.DeviceId);
    Stream stream;
    stream.root.payload = root.Get();
    stream.ms.payload = {mesh.data(), mesh.size()};
    stream.ps.payload = {pixel.data(), pixel.size()};
    stream.raster.payload.FillMode = D3D12_FILL_MODE_SOLID;
    stream.raster.payload.CullMode = D3D12_CULL_MODE_NONE;
    stream.raster.payload.DepthClipEnable = TRUE;
    stream.ms.tag = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
    stream.as.tag = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS;
    D3D12_PIPELINE_STATE_STREAM_DESC pipelineDesc{offsetof(Stream, extension), &stream};
    ComPtr<ID3D12PipelineState> pso;
    check(owner->CreatePipelineState(&pipelineDesc, IID_PPV_ARGS(&pso)), "desktop mesh pipeline");
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList6> list;
    D3D12_COMMAND_QUEUE_DESC q{};
    check(owner->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "queue");
    check(owner->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator)), "allocator");
    check(owner->CreateCommandList(0, q.Type, allocator.Get(), pso.Get(), IID_PPV_ARGS(&list)), "list6");
    auto output = buffer(owner.Get(), D3D12_HEAP_TYPE_DEFAULT);
    auto readback = buffer(owner.Get(), D3D12_HEAP_TYPE_READBACK);
    auto upload = buffer(owner.Get(), D3D12_HEAP_TYPE_UPLOAD);
    constexpr UINT seed = 0x13572468;
    void* mapped{};
    D3D12_RANGE none{};
    check(upload->Map(0, &none, &mapped), "map seed");
    for (UINT i = 0; i < 64; ++i) static_cast<UINT*>(mapped)[i] = seed;
    upload->Unmap(0, nullptr);
    list->CopyResource(output.Get(), upload.Get());
    D3D12_RESOURCE_BARRIER before{};
    before.Transition = {output.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
    list->ResourceBarrier(1, &before);
    list->SetGraphicsRootSignature(root.Get());
    list->SetGraphicsRootUnorderedAccessView(0, output->GetGPUVirtualAddress());
    D3D12_VIEWPORT viewport{0, 0, 8, 8, 0, 1};
    D3D12_RECT scissor = clipped ? D3D12_RECT{2, 1, 6, 5} : D3D12_RECT{0, 0, 8, 8};
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &scissor);
    ComPtr<ID3D12Resource> raw;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (heapRead) {
        raw = buffer(owner.Get(), D3D12_HEAP_TYPE_UPLOAD);
        const float data[]{3.f, -1.f};
        void* address{};
        check(raw->Map(0, &none, &address), "map mesh heap SRV");
        std::memcpy(address, data, sizeof(data));
        raw->Unmap(0, nullptr);
        D3D12_DESCRIPTOR_HEAP_DESC heapDesc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 101,
                                          D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        check(owner->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)), "mesh descriptor heap");
        auto handle = heap->GetCPUDescriptorHandleForHeapStart();
        const UINT increment = owner->GetDescriptorHandleIncrementSize(heapDesc.Type);
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_TYPELESS;
        view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        view.Buffer.NumElements = 1;
        view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        for (UINT slot = 0; slot <= 100; ++slot) {
            view.Buffer.FirstElement = slot == 100 && id.find("heap-empty-") == std::string::npos ? 0 : 1;
            owner->CreateShaderResourceView(raw.Get(), &view, handle);
            handle.ptr += increment;
        }
        ID3D12DescriptorHeap* heaps[]{heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
    }
    if (bound) {
        raw = buffer(owner.Get(), D3D12_HEAP_TYPE_UPLOAD);
        const float data[]{-19.f, id.find("bound-raw-") != std::string::npos ? -3.f : 1.f};
        void* address{};
        check(raw->Map(0, &none, &address), "map mesh raw SRV");
        std::memcpy(address, data, sizeof(data));
        raw->Unmap(0, nullptr);
        const float rootWords[]{0.75f, id.find("bound-constants-") != std::string::npos ? -2.75f : 1.25f};
        list->SetGraphicsRootShaderResourceView(1, raw->GetGPUVirtualAddress());
        list->SetGraphicsRoot32BitConstants(2, 2, rootWords, 0);
    }
    list->DispatchMesh(1, 1, 1);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Transition = {output.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE};
    list->ResourceBarrier(1, &barrier);
    list->CopyResource(readback.Get(), output.Get());
    check(list->Close(), "close");
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);
    ComPtr<ID3D12Fence> fence;
    check(owner->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
    check(queue->Signal(fence.Get(), 1), "signal");
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event)
        throw std::runtime_error("event");
    HRESULT hr = fence->SetEventOnCompletion(1, event);
    DWORD wait = SUCCEEDED(hr) ? WaitForSingleObject(event, 15000) : WAIT_FAILED;
    CloseHandle(event);
    check(hr, "signal event");
    if (wait != WAIT_OBJECT_0 || fence->GetCompletedValue() != 1)
        throw std::runtime_error("GPU fence");
    void* data{};
    D3D12_RANGE range{0, 256};
    check(readback->Map(0, &range, &data), "readback");
    UINT matched = 0;
    for (UINT i = 0; i < 64; ++i) {
        const UINT x = i % 8, y = i / 8;
        const bool covered = draw && (!clipAttributes || x >= 4) && (!clipped || (x >= 2 && x < 6 && y >= 1 && y < 5));
        const UINT expected = covered ? 0x2468ace0 : seed;
        matched += static_cast<const UINT*>(data)[i] == expected;
    }
    readback->Unmap(0, &none);
    std::fprintf(file, "%s_%s=%u\n", name, clipped ? "clipped" : "full", matched);
    std::fflush(file);
    if (matched != 64)
        throw std::runtime_error("mesh/pixel readback mismatch");
}

int main() {
    FILE* file{};
    if (fopen_s(&file, "result.txt", "wb")) return 2;
    int exit = 0;
    try {
        for (const char* name : {"plain-3", "swizzle-3", "plain-67", "swizzle-67",
                                 "plain-128", "swizzle-128", "plain-0", "swizzle-0",
                                 "plain-129", "swizzle-129", "bad-index", "half-3", "half-67", "half-128",
                                 "loop-3", "loop-67", "loop-128", "lds-128", "own-3", "wide-128", "widest-128",
                                 "bound-3", "bound-raw-3", "bound-constants-3", "clip-attributes-3", "scratch-3", "branch-3", "branch-67", "bound-first-3",
                                 "bound-first-varying-67", "count-scc0-3", "count-scc1-67", "guard-first-3", "guard-first-67", "scalar-first-3", "scalar-first-67", "scalar-branch-first-67", "heap-3", "heap-empty-3"}) {
            const std::string id(name);
            const bool draw = id != "bad-index" && id.find("-0") == std::string::npos
                && id.find("-129") == std::string::npos && id != "bound-raw-3" && id != "bound-constants-3" && id != "heap-empty-3";
            run(name, draw, false, file);
            run(name, draw, true, file);
            if (id.rfind("plain-", 0) == 0 || id == "bad-index" || id == "clip-attributes-3" || id == "scratch-3"
                || id.rfind("branch-", 0) == 0 || id.rfind("count-", 0) == 0 || id.rfind("guard-first-", 0) == 0 || id.rfind("scalar-", 0) == 0
                || id == "wide-128" || id == "widest-128" || id.rfind("bound-", 0) == 0 || id.rfind("heap-", 0) == 0) {
                // Direct DXIL is staged only when the check runs the retired
                // direct backend (`--direct`).
                const auto direct = "direct-" + id;
                if (std::ifstream(direct + ".cso", std::ios::binary)) {
                    run(direct.c_str(), draw, false, file);
                    run(direct.c_str(), draw, true, file);
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(file, "error=%s\n", e.what());
        exit = 1;
    }
    return fclose(file) ? 2 : exit;
}
