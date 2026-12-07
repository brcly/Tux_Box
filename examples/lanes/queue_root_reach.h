// A root SRV 256 bytes below a 4 MiB boundary of a GPU reservation that has no
// CPU pages, read 256 bytes past the boundary. A console shader reads title
// memory as far past a root as the title placed data, and the profiled title's
// mesh programs read tens of KiB past theirs. A host buffer that ends at the
// boundary returns whatever the driver placed after it, or loses the device.
void root_reach_reservation(ID3D12Device* device) {
    constexpr UINT page = 65536, words = page / sizeof(UINT), back = 0x100, ahead = 0x200;
    constexpr UINT64 window = 4ull << 20;
    constexpr UINT at_root = 0x5eed0001u, past_boundary = 0x5eed0002u, unwritten = 0x0badf00du;
    UINT64 pages[2]{};
    SIZE_T count = 2;
    auto* source = static_cast<UINT*>(XMemVirtualAlloc(nullptr, 2 * page, 0x20402000, 0x23, 0x2404));
    if (!source || !XMemAllocatePhysicalPages(0x20400000, &count, pages) || count != 2 ||
        XMemMapPhysicalPages(source, 2, pages) != source)
        throw std::runtime_error("back the root reach pages");
    // Two windows, so that a boundary has a page on each side wherever the reservation starts.
    auto* reserved = static_cast<BYTE*>(XMemVirtualAlloc(nullptr, 2 * window, 0x20402000, 0x23, 0x2404));
    if (!reserved) throw std::runtime_error("reserve GPU addresses for the root reach");
    const UINT64 boundary = (reinterpret_cast<UINT64>(reserved) + window) & ~(window - 1);
    const UINT64 root_address = boundary - back;
    std::fill_n(source, 2 * words, unwritten);
    source[words - back / sizeof(UINT)] = at_root;
    source[words + (ahead - back) / sizeof(UINT)] = past_boundary;
    using Register = HRESULT (WINAPI*)(ID3D12Device*, UINT64, UINT, HANDLE*);
    using Unregister = void (WINAPI*)(ID3D12Device*, HANDLE);
    HANDLE token{};
    check(method<Register>(device, 74)(device, reinterpret_cast<UINT64>(source), 2, &token), "register root reach pages");
    Queue mapping(device, D3D12_COMMAND_LIST_TYPE_COPY);
    const QueueMappingRange both{0, 0, 2};
    check(method<CopyQueuePages>(mapping.queue.Get(), 29)(mapping.queue.Get(), boundary - page, 1, &both,
          reinterpret_cast<UINT64>(source), 2, 0), "map a page on each side of the boundary");
    mapping.signal();
    mapping.finish("retire the root reach mapping");

    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    D3D12_ROOT_SIGNATURE_DESC signature{2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr),
          "serialize root reach signature");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)),
          "create root reach signature");
    D3D12_COMPUTE_PIPELINE_STATE_DESC shader{};
    shader.pRootSignature = root.Get();
    shader.CS = {root_reach_dxil, sizeof(root_reach_dxil)};
    ComPtr<ID3D12PipelineState> pipeline;
    check(method<CreateComputePipeline>(device, device_create_compute)(device, &shader, 0, nullptr,
                                                                       IID_PPV_ARGS(&pipeline)),
          "create root reach pipeline");
    constexpr UINT64 bytes = 2 * sizeof(UINT);
    auto output = buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto readback = buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    Queue direct(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    auto* list = direct.list.Get();
    method<SetRoot>(list, slot_compute_root)(list, root.Get());
    list->SetPipelineState(pipeline.Get());
    method<SetUav>(list, slot_root_srv)(list, 0, root_address);
    method<SetUav>(list, slot_root_uav)(list, 1, output->GetGPUVirtualAddress());
    list->Dispatch(1, 1, 1);
    compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, bytes);
    direct.submit();
    direct.finish("dispatch reading past a boundary behind its root SRV");

    UINT got[2]{};
    D3D12_RANGE read{0, sizeof(got)}, empty{};
    void* mapped = nullptr;
    check(readback->Map(0, &read, &mapped), "map root reach readback");
    std::memcpy(got, mapped, sizeof(got));
    readback->Unmap(0, &empty);
    char message[200];
    if (got[0] != at_root) {
        std::snprintf(message, sizeof(message), "the word at a root SRV in a GPU reservation read %#x, expected %#x",
                      got[0], at_root);
        throw std::runtime_error(message);
    }
    if (got[1] != past_boundary) {
        std::snprintf(message, sizeof(message),
                      "the word %#x past a root SRV, across the 4 MiB boundary %#x after it, read %#x, expected %#x: "
                      "the root's buffer ends at the boundary", ahead, back, got[1], past_boundary);
        throw std::runtime_error(message);
    }
    method<Unregister>(device, 75)(device, token);
    if (XMemMapPhysicalPages(source, 2, nullptr) != source || !XMemFreePhysicalPages(2, pages) ||
        !VirtualFree(source, 0, MEM_RELEASE) || !VirtualFree(reserved, 0, MEM_RELEASE))
        throw std::runtime_error("release the root reach pages");
}
