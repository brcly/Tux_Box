#include "triangle_input_vs.h"
#include "triangle_ps.h"

// A draw fetches the first vertex from the same physical word it subsequently paints red.
void queue_alias_draw(ID3D12Device* device, UINT64 address, ID3D12Resource* vertices, UINT* source) {
    constexpr UINT side = 16, words = 65536 / sizeof(UINT);
    constexpr DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = desc.Height = side;
    desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Format = format;
    desc.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(0x105);
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    ComPtr<ID3D12Resource> target;
    check(method<Place>(device, device_place)(device, address, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                              nullptr, IID_PPV_ARGS(&target)), "place aliased draw target");
    D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)), "create aliased draw RTV heap");
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv{method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get())};
    device->CreateRenderTargetView(target.Get(), nullptr, rtv);

    D3D12_ROOT_SIGNATURE_DESC signature{};
    signature.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr),
          "serialize aliased draw root signature");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)),
          "create aliased draw root signature");
    const D3D12_INPUT_ELEMENT_DESC position{"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0,
                                             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
    frame_abi::RasterPipelineStream parts;
    parts.root.payload = root.Get();
    parts.layout.payload = {&position, 1};
    parts.vs.payload = {triangle_input_vs, sizeof(triangle_input_vs)};
    parts.ps.payload = {triangle_ps, sizeof(triangle_ps)};
    parts.blend.payload.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    parts.raster.payload.FillMode = D3D12_FILL_MODE_SOLID;
    parts.raster.payload.CullMode = D3D12_CULL_MODE_NONE;
    parts.raster.payload.DepthClipEnable = TRUE;
    parts.dsv.payload = DXGI_FORMAT_UNKNOWN;
    parts.formats.payload.NumRenderTargets = 1;
    parts.formats.payload.RTFormats[0] = format;
    D3D12_PIPELINE_STATE_STREAM_DESC stream{sizeof(parts), &parts};
    ComPtr<ID3D12PipelineState> pipeline;
    check(method<CreateStreamPipeline>(device, device_create_stream)(device, &stream, IID_PPV_ARGS(&pipeline)),
          "create aliased draw pipeline");

    constexpr float triangle[3][2]{{-1, -1}, {-1, 3}, {3, -1}};
    UINT saved[sizeof(triangle) / sizeof(UINT)];
    std::memcpy(saved, source, sizeof(saved));
    std::memcpy(source, triangle, sizeof(triangle));
    const std::vector<UINT> before(source, source + words);
    const D3D12_VERTEX_BUFFER_VIEW view{vertices->GetGPUVirtualAddress(), sizeof(triangle), sizeof(triangle[0])};
    auto record = [&](Queue& direct, UINT instances) {
        auto* list = direct.list.Get();
        method<SetRoot>(list, slot_graphics_root)(list, root.Get());
        method<SetTargets>(list, slot_targets)(list, 1, &rtv, FALSE, nullptr);
        const D3D12_VIEWPORT viewport{0, 0, float(side), float(side), 0, 1};
        const D3D12_RECT scissor{0, 0, 1, 1};
        list->RSSetViewports(1, &viewport);
        list->RSSetScissorRects(1, &scissor);
        list->SetPipelineState(pipeline.Get());
        list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        using SetVertices = void (WINAPI*)(ID3D12GraphicsCommandList*, UINT, UINT, const D3D12_VERTEX_BUFFER_VIEW*);
        method<SetVertices>(list, 48)(list, 0, 1, &view);
        list->DrawInstanced(3, instances, 0, 0);
    };
    Queue direct(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    record(direct, 1);
    direct.submit();
    direct.finish("one triangle reading positions from its render target");
    if (source[0] != 0xff0000ffu || !std::equal(before.begin() + 1, before.end(), source + 1))
        throw std::runtime_error("aliased triangle did not paint exactly the first physical word red");

    // Two instances that read their vertices from the word they paint race on
    // the console too. The batch runs in whole-submission order rather than
    // being refused: a refusal drops every later batch on the queue, which
    // stopped ProjectScarlett. Only the queue's survival and the words beside
    // the painted one are checked, not which instance's value wins.
    Queue twice(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    std::memcpy(source, triangle, sizeof(triangle));
    record(twice, 2);
    twice.submit();
    twice.finish("two instances over overlapping vertex data and render target");
    if (!std::equal(before.begin() + 1, before.end(), source + 1))
        throw std::runtime_error("aliased draw over two instances changed words beside the painted one");
    std::memcpy(source, saved, sizeof(saved));
}
