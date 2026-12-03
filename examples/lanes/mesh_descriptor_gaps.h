// A mesh-rewritten table has a pixel mirror whose actual final accesses may
// be empty or sparse. Poison the holes to catch eager materialization.
void mesh_descriptor_gaps_with(ID3D12Device* device, bool sparse) {
    auto root = two_table_root(device, nullptr, 1, false, 9);
    D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 32,
                                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)), "create mesh gap heap");
    const UINT stride = device->GetDescriptorHandleIncrementSize(desc.Type);
    const SIZE_T cpu = method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get());
    auto input = buffer(device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
    const UINT expected = raster_expected;
    compute_fixture::upload(input.Get(), &expected, sizeof(expected));
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R32_TYPELESS;
    srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Buffer = {0, 1, 0, D3D12_BUFFER_SRV_FLAG_RAW};
    device->CreateShaderResourceView(input.Get(), &srv, {cpu + SIZE_T(8) * stride});
    if (stride != 32) throw std::runtime_error("expected console descriptor records");
    std::memset(reinterpret_cast<void*>(cpu + SIZE_T(9) * stride), 0xa5, SIZE_T(8) * stride);
    device->CreateShaderResourceView(input.Get(), &srv, {cpu + SIZE_T(10) * stride});
    const auto pixel = sparse ? D3D12_SHADER_BYTECODE{mesh_descriptor_gap_pixel, sizeof(mesh_descriptor_gap_pixel)}
                              : D3D12_SHADER_BYTECODE{heap_stride_pixel, sizeof(heap_stride_pixel)};
    const auto texels = draw_console_raster(device, root.Get(), pixel, DXGI_FORMAT_R32_UINT,
        heap.Get(), {0, 8}, {mesh_descriptor_gap_mesh, sizeof(mesh_descriptor_gap_mesh)});
    const UINT reference = sparse ? raster_expected : heap_stride_expected;
    for (UINT texel : texels)
        if (texel != reference)
            throw std::runtime_error(sparse ? "sparse pixel mirror reference differs"
                                            : "resource-free pixel mirror reference differs");
}

void mesh_descriptor_empty(ID3D12Device* device) { mesh_descriptor_gaps_with(device, false); }
void mesh_descriptor_sparse(ID3D12Device* device) { mesh_descriptor_gaps_with(device, true); }
