// One shader reads a texel and writes its float bits to the same physical word
// through a sparse buffer. Replaying the list after a CPU write needs a fresh gather.
void queue_alias_dispatch(ID3D12Device* device, ID3D12Resource* texture, ID3D12Resource* output, UINT* source) {
    D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable = {1, &range};
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    D3D12_ROOT_SIGNATURE_DESC signature{2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr),
          "serialize aliased dispatch root signature");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)),
          "create aliased dispatch root signature");
    D3D12_COMPUTE_PIPELINE_STATE_DESC shader{};
    shader.pRootSignature = root.Get();
    shader.CS = {alias_pixel_dxil, sizeof(alias_pixel_dxil)};
    ComPtr<ID3D12PipelineState> pipeline;
    check(method<CreateComputePipeline>(device, device_create_compute)(device, &shader, 0, nullptr,
                                                                       IID_PPV_ARGS(&pipeline)),
          "create aliased dispatch pipeline");
    D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)), "create aliased texture SRV heap");
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    device->CreateShaderResourceView(texture, &srv, {method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get())});
    const D3D12_GPU_DESCRIPTOR_HANDLE gpu{method<GpuHandle>(heap.Get(), 10)(heap.Get())};
    auto record = [&](Queue& on, UINT groups) {
        auto* list = on.list.Get();
        ID3D12DescriptorHeap* heaps[]{heap.Get()};
        method<BindHeaps>(list, slot_bind_heaps)(list, 1, heaps);
        method<SetRoot>(list, slot_compute_root)(list, root.Get());
        list->SetPipelineState(pipeline.Get());
        method<SetTable>(list, slot_compute_table)(list, 0, gpu);
        method<SetUav>(list, slot_root_uav)(list, 1, output->GetGPUVirtualAddress());
        list->Dispatch(groups, 1, 1);
        on.close();
        ID3D12CommandList* batch[]{list};
        on.queue->ExecuteCommandLists(1, batch);
    };

    const std::vector<UINT> rest(source + 1, source + 65536 / sizeof(UINT));
    // Say which word went wrong: the one the shader writes, or one beside it.
    auto fail = [&](const char* what, UINT expected) {
        const auto changed = std::mismatch(rest.begin(), rest.end(), source + 1);
        char message[200];
        if (source[0] != expected)
            std::snprintf(message, sizeof(message), "%s: the word read %#x, expected %#x", what, source[0], expected);
        else
            std::snprintf(message, sizeof(message), "%s: word %zu beside it changed from %#x to %#x", what,
                          size_t(changed.first - rest.begin()) + 1, *changed.first, *changed.second);
        throw std::runtime_error(message);
    };
    Queue compute(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    source[0] = 0x123456ff;
    record(compute, 1);
    compute.signal();
    compute.finish("one invocation reading and overwriting the same physical word");
    if (source[0] != 0x3f800000 || !std::equal(rest.begin(), rest.end(), source + 1))
        fail("aliased dispatch lost its input or overwrote adjacent bytes", 0x3f800000);

    source[0] = 0x12345600;
    ID3D12CommandList* replay[]{compute.list.Get()};
    compute.queue->ExecuteCommandLists(1, replay);
    compute.signal();
    compute.finish("replay of aliased dispatch");
    if (source[0] != 0 || !std::equal(rest.begin(), rest.end(), source + 1))
        fail("aliased dispatch replay missed a change to the physical page", 0);

    // Several workgroups that read the texture and write the buffer over the
    // same word race on the console too. The batch runs in whole-submission
    // order rather than being refused: a refusal drops every later batch on
    // the queue, which stopped ProjectScarlett. Only the queue's survival is
    // checked, not which workgroup's value wins.
    Queue multiple(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    source[0] = 0x123456ff;
    record(multiple, 2);
    multiple.signal();
    multiple.finish("several workgroups over an aliased texture and buffer");
    if (!std::equal(rest.begin(), rest.end(), source + 1))
        throw std::runtime_error("aliased dispatch over several workgroups overwrote adjacent bytes");
}
