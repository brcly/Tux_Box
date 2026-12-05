#include "../independent-shaders/context.h"

using namespace shader_control;

static void run(FILE *receipt) {
    using Create = HRESULT(WINAPI *)(IUnknown *, const void *, REFIID, void **);
    auto factory = reinterpret_cast<Create>(GetProcAddress(LoadLibraryW(L"d3d12_xs.dll"), "D3D12XboxCreateDevice"));
    if (!factory) throw std::runtime_error("provider device factory");
    ComPtr<ID3D12Device> dev;
    check(factory(nullptr, frame_abi::series_release_profile.data(), IID_PPV_ARGS(&dev)), "device");
    auto shader = read_shader("read");
    ComPtr<ID3D12RootSignature> root;
    check(dev->CreateRootSignature(0, shader.data(), shader.size(), IID_PPV_ARGS(&root)), "root");
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.CS = {shader.data(), shader.size()};
    desc.pRootSignature = root.Get();
    using Pso = HRESULT(WINAPI *)(ID3D12Device *, const D3D12_COMPUTE_PIPELINE_STATE_DESC *, UINT, const void *, REFIID, void **);
    ComPtr<ID3D12PipelineState> pipeline;
    check(frame_abi::method<Pso>(dev.Get(), 62)(dev.Get(), &desc, 0, nullptr, IID_PPV_ARGS(&pipeline)), "pipeline");

    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    D3D12_COMMAND_QUEUE_DESC q{};
    check(dev->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "queue");
    check(dev->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator)), "allocator");
    const UINT params[]{UINT(q.Type), 0, 1, 0};
    check(frame_abi::method<frame_abi::CreateList>(dev.Get(), 73)(dev.Get(), params, allocator.Get(), pipeline.Get(), IID_PPV_ARGS(&list)), "list");
    check(list->Reset(allocator.Get(), pipeline.Get()), "reset");

    constexpr std::array<UINT, 6> strides{16, 4, 28, 4, 16, 28};
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, UINT(2 * strides.size()), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap, staging;
    check(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "visible heap");
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    hd.NumDescriptors = 1;
    check(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&staging)), "staging heap");
    const auto cpu = frame_abi::method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get());
    const D3D12_CPU_DESCRIPTOR_HANDLE source{frame_abi::method<frame_abi::CpuHandle>(staging.Get(), 9)(staging.Get())};
    using Gpu = UINT64(WINAPI *)(ID3D12DescriptorHeap *);
    const auto gpu = frame_abi::method<Gpu>(heap.Get(), 10)(heap.Get());
    const auto stride = dev->GetDescriptorHandleIncrementSize(hd.Type);
    using Heaps = void(WINAPI *)(ID3D12GraphicsCommandList *, UINT, ID3D12DescriptorHeap *const *);
    using Root = void(WINAPI *)(ID3D12GraphicsCommandList *, ID3D12RootSignature *);
    using Table = void(WINAPI *)(ID3D12GraphicsCommandList *, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
    frame_abi::method<Heaps>(list.Get(), 32)(list.Get(), 1, heap.GetAddressOf());
    frame_abi::method<Root>(list.Get(), 33)(list.Get(), root.Get());

    std::array<UINT, 128> words{};
    for (UINT i = 0; i < words.size(); ++i) words[i] = 0xabc00000u + i;
    auto input = buffer(dev.Get(), sizeof(words), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    upload(input.Get(), words.data(), sizeof(words));
    auto read = buffer(dev.Get(), 16 * UINT(strides.size() + 1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    std::array<ComPtr<ID3D12Resource>, strides.size()> results;
    for (UINT i = 0; i < strides.size(); ++i) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Buffer.FirstElement = 1;
        srv.Buffer.NumElements = 4;
        srv.Buffer.StructureByteStride = strides[i];
        dev->CreateShaderResourceView(input.Get(), &srv, source);
        dev->CopyDescriptorsSimple(1, {cpu + 2 * i * stride}, source, hd.Type);
        const bool split = i + 1 == strides.size();
        const UINT resultBytes = split ? 32 : 16;
        results[i] = buffer(dev.Get(), resultBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.NumElements = resultBytes / sizeof(UINT);
        uav.Buffer.StructureByteStride = 4;
        dev->CreateUnorderedAccessView(results[i].Get(), nullptr, &uav, {cpu + (2 * i + 1) * stride});
        frame_abi::method<Table>(list.Get(), 35)(list.Get(), 0, {gpu + 2 * i * stride});
        frame_abi::method<Table>(list.Get(), 35)(list.Get(), 1, {gpu + (2 * i + 1) * stride});
        list->Dispatch(1, 1, split ? 65536 : 1);
        transition(list.Get(), results[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(read.Get(), 16 * i, results[i].Get(), 0, resultBytes);
    }
    submit_and_wait(dev.Get(), queue.Get(), list.Get());
    write_buffer(read.Get(), "strides", 16 * (strides.size() + 1));
    std::fprintf(receipt, "status=ok\n");
}
int main() {
    FILE *receipt{};
    if (fopen_s(&receipt, "result.txt", "w")) return 2;
    try {
        run(receipt);
    } catch (const std::exception &error) {
        std::fprintf(receipt, "error=%s\n", error.what());
        std::fclose(receipt);
        return 1;
    }
    return std::fclose(receipt) ? 1 : 0;
}
