// Included inside selftest.cpp's private namespace after its queue helpers.
// Binding consumes no descriptors. The program, not a wider declaration, owns
// the access footprint. Refused consumers must not discard later queue labels.
void descriptor_tail_with(ID3D12Device* device, bool original, bool streamed = false) {
    D3D12_DESCRIPTOR_RANGE1 ranges[]{
        {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0},
        {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 1, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0}};
    if (original)
        ranges[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 10, 3, 2,
                     D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, 0};
    D3D12_ROOT_PARAMETER1 params[2]{};
    for (UINT i = 0; i < 2; ++i) {
        params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[i].DescriptorTable = {1, &ranges[i]};
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC signature{D3D_ROOT_SIGNATURE_VERSION_1_1};
    signature.Desc_1_1 = {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ComPtr<ID3DBlob> serialized;
    check(D3D12SerializeVersionedRootSignature(&signature, &serialized, nullptr), "serialize descriptor-tail root");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(),
                                      IID_PPV_ARGS(&root)), "create descriptor-tail root");
    ComPtr<ID3D12PipelineState> narrow, wide, poisoned_consumer;
    auto create = [&](D3D12_SHADER_BYTECODE code, ComPtr<ID3D12PipelineState>& pipeline) {
        if (streamed) {
            struct alignas(void*) ComputeStream {
                int root_tag = 0;
                UINT pad0 = 0;
                ID3D12RootSignature* root = nullptr;
                int cs_tag = 6;
                UINT pad1 = 0;
                D3D12_SHADER_BYTECODE cs{};
            } parts{};
            static_assert(sizeof(ComputeStream) == 40);
            parts.root = root.Get();
            parts.cs = code;
            D3D12_PIPELINE_STATE_STREAM_DESC stream{sizeof(parts), &parts};
            check(method<CreateStreamPipeline>(device, device_create_stream)(device, &stream,
                                                                              IID_PPV_ARGS(&pipeline)),
                  "create descriptor-tail compute stream");
        } else {
            D3D12_COMPUTE_PIPELINE_STATE_DESC shader{};
            shader.pRootSignature = root.Get();
            shader.CS = code;
            check(method<CreateComputePipeline>(device, device_create_compute)(device, &shader, 0, nullptr,
                                                                               IID_PPV_ARGS(&pipeline)),
                  "create descriptor-tail pipeline");
        }
    };
    create({descriptor_tail_shader, sizeof(descriptor_tail_shader)}, narrow);
    create(original ? D3D12_SHADER_BYTECODE{descriptor_tail_original_wide_shader, sizeof(descriptor_tail_original_wide_shader)}
                    : D3D12_SHADER_BYTECODE{descriptor_tail_wide_shader, sizeof(descriptor_tail_wide_shader)}, wide);
    if (original) create({descriptor_tail_seven_shader, sizeof(descriptor_tail_seven_shader)}, poisoned_consumer);
    constexpr UINT views = 16, view_words = 64, decoy = 0xd0000000;
    constexpr UINT64 bytes = views * view_words * sizeof(UINT);
    std::vector<UINT> expected(views * view_words, decoy);
    auto seed = buffer(device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    compute_fixture::upload(seed.Get(), expected.data(), size_t(bytes));
    auto output = buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COPY_DEST,
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto proof = buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, views,
                                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)), "create descriptor-tail heap");
    const UINT stride = device->GetDescriptorHandleIncrementSize(desc.Type);
    const SIZE_T cpu = method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get());
    const UINT64 gpu = method<GpuHandle>(heap.Get(), 10)(heap.Get());
    for (UINT i = 0; i < views; ++i) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_TYPELESS;
        view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        view.Buffer = {UINT64(i) * view_words, view_words, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW};
        device->CreateUnorderedAccessView(output.Get(), nullptr, &view, {cpu + SIZE_T(i) * stride});
    }
    if (original) {
        // Slot 7 relative to base 6 is not authored. Narrow consumers never read it.
        const UINT64 poison[]{0, 0, 0xa5a5a5a5, 0};
        if (stride != sizeof(poison)) throw std::runtime_error("expected console descriptor stride");
        std::memcpy(reinterpret_cast<void*>(cpu + SIZE_T(13) * stride), poison, sizeof(poison));
    }
    auto bind = [&](ID3D12GraphicsCommandList* list, bool compute, UINT first) {
        ID3D12DescriptorHeap* heaps[]{heap.Get()};
        method<BindHeaps>(list, slot_bind_heaps)(list, 1, heaps);
        method<SetRoot>(list, compute ? slot_compute_root : slot_graphics_root)(list, root.Get());
        method<SetTable>(list, compute ? slot_compute_table : slot_graphics_table)(list, 1,
            {gpu + UINT64(first) * stride});
    };
    for (bool compute : {true, false}) {
        Queue unused(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        Memory label(65536);
        bind(unused.list.Get(), compute, views - 1);
        unused.write64(label.address(), 7);
        unused.submit();
        unused.finish("unused table does not lose queue labels");
        expect_value(label, 0, 7, "unused table label");
    }
    auto verify = [&](const char* what) {
        D3D12_RANGE read{0, SIZE_T(bytes)}, empty{};
        void* mapped{};
        check(proof->Map(0, &read, &mapped), "map descriptor-tail proof");
        const bool matches = std::memcmp(mapped, expected.data(), size_t(bytes)) == 0;
        proof->Unmap(0, &empty);
        if (!matches) throw std::runtime_error(what);
    };
    for (UINT pass = 0; pass < 5; ++pass) {
        Queue direct(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        auto list = direct.list.Get();
        if (pass) compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                              D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(output.Get(), 0, seed.Get(), 0, bytes);
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const bool wider = (pass & 1) != 0;
        const UINT first = original && pass == 0 ? 6 : (wider || pass == 4) ? views - 2 : views - 1;
        auto pipeline = wider ? wide.Get() : narrow.Get();
        if (pass & 2) list->SetPipelineState(pipeline);
        bind(list, true, first);
        if (!(pass & 2)) list->SetPipelineState(pipeline);
        Memory label(65536);
        if (pass & 2) {
            direct.write64(label.address(), 1);
            direct.wait64(label.address(), 1); // Replay logical bindings into another native segment.
        }
        list->Dispatch(1, 1, 1);
        if (pass == 4) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = output.Get();
            list->ResourceBarrier(1, &barrier);
            list->SetPipelineState(wide.Get()); // A larger requirement, with no table rebind.
            list->Dispatch(1, 1, 1);
        }
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(proof.Get(), 0, output.Get(), 0, bytes);
        direct.submit();
        direct.finish("descriptor-tail dispatch and replay");
        std::fill(expected.begin(), expected.end(), decoy);
        expected[(first + UINT(wider)) * view_words] = root_shader_expected;
        if (pass == 4) expected[(first + 1) * view_words] = root_shader_expected;
        verify("descriptor-tail output or guard differs");
    }
    for (UINT invalid = 0; invalid < (original ? 2u : 1u); ++invalid) {
        Queue direct(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        auto list = direct.list.Get();
        Memory label(65536);
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(output.Get(), 0, seed.Get(), 0, bytes);
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const UINT first = invalid ? 6 : views - 1;
        bind(list, true, first);
        list->SetPipelineState(invalid ? poisoned_consumer.Get() : wide.Get());
        list->Dispatch(1, 1, 1); // Actually consumed invalid/OOB record: skip only this dispatch.
        direct.write64(label.address(), 9);
        list->SetPipelineState(narrow.Get());
        list->Dispatch(1, 1, 1); // This smaller consumer is valid without a rebind.
        compute_fixture::transition(list, output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(proof.Get(), 0, output.Get(), 0, bytes);
        direct.submit();
        direct.finish("refused consumer preserves later work");
        expect_value(label, 0, 9, "label following a refused consumer");
        std::fill(expected.begin(), expected.end(), decoy);
        expected[first * view_words] = root_shader_expected;
        verify("invalid consumer ran or later valid work was lost");
    }
}

void descriptor_tail(ID3D12Device* device) { descriptor_tail_with(device, false); }
void descriptor_tail_original(ID3D12Device* device) { descriptor_tail_with(device, true); }
void descriptor_tail_stream(ID3D12Device* device) { descriptor_tail_with(device, true, true); }
