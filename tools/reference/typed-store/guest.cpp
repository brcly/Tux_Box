#include "../independent-shaders/context.h"

using namespace shader_control;

static void run(FILE *receipt) {
    using Create = HRESULT(WINAPI *)(IUnknown *, const void *, REFIID, void **);
    auto factory = reinterpret_cast<Create>(GetProcAddress(LoadLibraryW(L"d3d12_xs.dll"), "D3D12XboxCreateDevice"));
    if (!factory) throw std::runtime_error("provider device factory");
    ComPtr<ID3D12Device> dev;
    check(factory(nullptr, frame_abi::series_release_profile.data(), IID_PPV_ARGS(&dev)), "device");
    auto shader = read_shader("store");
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

    constexpr std::array formats{DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R16_FLOAT};
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, UINT(3 * formats.size()), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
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

    std::array<ComPtr<ID3D12Resource>, formats.size()> textures;
    auto read = buffer(dev.Get(), 512 * UINT(formats.size()), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    std::array<unsigned char, 512 * formats.size()> sentinel;
    sentinel.fill(0xcc);
    auto seed = buffer(dev.Get(), UINT(sentinel.size()), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    upload(seed.Get(), sentinel.data(), sentinel.size());
    list->CopyBufferRegion(read.Get(), 0, seed.Get(), 0, sentinel.size());
    for (UINT i = 0; i < formats.size(); ++i) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        hp.CreationNodeMask = hp.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC texture{};
        texture.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        texture.Width = 4;
        texture.Height = texture.DepthOrArraySize = texture.MipLevels = texture.SampleDesc.Count = 1;
        const bool split = i == formats.size() - 1;
        texture.DepthOrArraySize = split ? 2 : 1;
        texture.Format = formats[i] == DXGI_FORMAT_R16_FLOAT ? DXGI_FORMAT_R16_TYPELESS : DXGI_FORMAT_R32_TYPELESS;
        texture.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&textures[i])), "texture");
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
        view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        view.Format = formats[i];
        view.Texture3D.WSize = texture.DepthOrArraySize;
        dev->CreateUnorderedAccessView(textures[i].Get(), nullptr, &view, source);
        dev->CopyDescriptorsSimple(1, {cpu + (3 * i + 2) * stride}, source, hd.Type);
        frame_abi::method<Table>(list.Get(), 35)(list.Get(), 0, {gpu + 3 * i * stride});
        list->Dispatch(1, 1, split ? 65536 : 1);
        transition(list.Get(), textures[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = textures[i].Get();
        dst.pResource = read.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = 512 * i;
        dst.PlacedFootprint.Footprint = {formats[i], 4, 1, texture.DepthOrArraySize, 256};
        frame_abi::method<frame_abi::Copy>(list.Get(), 83)(list.Get(), &dst, 0, 0, 0, &src, nullptr, 0);
    }
    submit_and_wait(dev.Get(), queue.Get(), list.Get());
    write_buffer(read.Get(), "views", 512 * formats.size());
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
