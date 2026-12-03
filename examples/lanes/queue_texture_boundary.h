// A tiled texture starts in ordinary memory and ends 12 KiB into a GPU reservation.
void queue_texture_boundary(ID3D12Device* device) {
    constexpr UINT page = 65536, tail = 12 * 1024, width = 128, words = page / sizeof(UINT);
    constexpr UINT original = 0x19a3bc4du, first = 0x283749abu, second = 0x96aa3210u;
    UINT64 pages[3]{};
    SIZE_T count = 3;
    auto* source = static_cast<UINT*>(XMemVirtualAlloc(nullptr, 2 * page, 0x20402000, 0x23, 0x2404));
    if (!source || !XMemAllocatePhysicalPages(0x20400000, &count, pages) || count != 3 ||
        XMemMapPhysicalPages(source, 2, pages) != source)
        throw std::runtime_error("back the texture remap sources");
    using Register = HRESULT (WINAPI*)(ID3D12Device*, UINT64, UINT, HANDLE*);
    using Unregister = void (WINAPI*)(ID3D12Device*, HANDLE);
    HANDLE token{};
    check(method<Register>(device, 74)(device, reinterpret_cast<UINT64>(source), 2, &token), "register texture sources");
    constexpr SIZE_T prefix_bytes = 11 * page;
    auto* base = static_cast<BYTE*>(VirtualAlloc(nullptr, prefix_bytes + page, MEM_RESERVE, PAGE_NOACCESS));
    if (!base || !VirtualFree(base, 0, MEM_RELEASE) ||
        VirtualAlloc(base, prefix_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) != base)
        throw std::runtime_error("reserve the ordinary texture prefix");
    auto* boundary = base + prefix_bytes;
    if (XMemVirtualAlloc(boundary, page, 0x20402000, 0x23, 0x2404) != boundary ||
        XMemMapPhysicalPages(boundary, 1, pages + 2) != boundary)
        throw std::runtime_error("reserve the adjacent XMem page");
    std::fill_n(reinterpret_cast<UINT*>(base), prefix_bytes / sizeof(UINT), original);
    std::fill_n(reinterpret_cast<UINT*>(boundary), words, original);
    std::fill_n(source, words, first);
    std::fill_n(source + words, words, second);
    Queue queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
    auto map_tail = [&](UINT index) {
        const QueueMappingRange one{0, index, 1};
        check(method<CopyQueuePages>(queue.queue.Get(), 29)(queue.queue.Get(), reinterpret_cast<UINT64>(boundary),
              1, &one, reinterpret_cast<UINT64>(source), 2, 0), "map the texture tail");
        queue.signal();
        queue.finish("retire the texture tail mapping");
    };
    map_tail(0);
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = desc.Height = width;
    desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(0x105);
    // The 9-mip BC1 layout occupies 0xab000 bytes, with its last 12 KiB in the pool.
    // Exercise the address-only SRV call as well as the live resource copies below.
    {
        auto bc1 = desc;
        bc1.Width = bc1.Height = 1024;
        bc1.Format = DXGI_FORMAT_BC1_UNORM;
        bc1.MipLevels = 9;
        bc1.Flags = static_cast<D3D12_RESOURCE_FLAGS>(0x300000);
        struct AddressSrv { D3D12_SHADER_RESOURCE_VIEW_DESC view; UINT64 address; } srv{};
        static_assert(offsetof(AddressSrv, address) == 40);
        srv.address = reinterpret_cast<UINT64>(boundary - 0xa8000);
        srv.view.Format = bc1.Format;
        srv.view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.view.Texture2D.MipLevels = bc1.MipLevels;
        D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1};
        ComPtr<ID3D12DescriptorHeap> heap;
        check(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)), "create address-only texture SRV heap");
        using CreateAddressSrv = void (WINAPI*)(ID3D12Device*, const D3D12_RESOURCE_DESC*, const AddressSrv*,
                                                D3D12_CPU_DESCRIPTOR_HANDLE);
        const D3D12_CPU_DESCRIPTOR_HANDLE cpu{method<frame_abi::CpuHandle>(heap.Get(), 9)(heap.Get())};
        method<CreateAddressSrv>(device, 70)(device, &bc1, &srv, cpu);
    }
    ComPtr<ID3D12Resource> image;
    check(method<Place>(device, device_place)(device, reinterpret_cast<UINT64>(boundary - page + tail), &desc,
          D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&image)), "place texture across the page-pool boundary");
    auto out = buffer(device, D3D12_HEAP_TYPE_READBACK, page, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.pResource = image.Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst.pResource = out.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint = {desc.Format, width, width, 1, width * sizeof(UINT)};
    auto read = [&](UINT prefix, UINT expected) {
        method<frame_abi::Copy>(queue.list.Get(), slot_copy_texture)(queue.list.Get(), &dst, 0, 0, 0, &src, nullptr, 0);
        queue.submit();
        queue.finish("read both sides of the texture boundary");
        D3D12_RANGE bytes{0, page}, empty{};
        void* mapped{};
        check(out->Map(0, &bytes, &mapped), "map texture boundary readback");
        const auto* pixels = static_cast<const UINT*>(mapped);
        const bool correct = std::count(pixels, pixels + words, prefix) == (page - tail) / sizeof(UINT) &&
                             std::count(pixels, pixels + words, expected) == tail / sizeof(UINT);
        out->Unmap(0, &empty);
        if (!correct || *reinterpret_cast<UINT*>(boundary) != original)
            throw std::runtime_error("texture boundary lost original, remapped, or CPU-visible bytes");
        queue.reopen();
    };
    read(original, first);
    map_tail(1);
    read(original, second);

    constexpr UINT drawn = 0xcf298435u;
    std::vector<UINT> pixels(words, drawn);
    auto upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, page, D3D12_RESOURCE_STATE_GENERIC_READ);
    compute_fixture::upload(upload.Get(), pixels.data(), page);
    auto upload_view = dst;
    upload_view.pResource = upload.Get();
    method<frame_abi::Copy>(queue.list.Get(), slot_copy_texture)(queue.list.Get(), &src, 0, 0, 0, &upload_view, nullptr, 0);
    queue.submit();
    queue.finish("publish the texture on both sides of the boundary");
    auto* prefix = reinterpret_cast<UINT*>(boundary - page);
    if (std::count(prefix, prefix + tail / sizeof(UINT), original) != tail / sizeof(UINT) ||
        std::count(prefix + tail / sizeof(UINT), prefix + words, drawn) != (page - tail) / sizeof(UINT) ||
        std::count(source + words, source + words + tail / sizeof(UINT), drawn) != tail / sizeof(UINT) ||
        std::count(source + words + tail / sizeof(UINT), source + 2 * words, second) != (page - tail) / sizeof(UINT) ||
        *reinterpret_cast<UINT*>(boundary) != original)
        throw std::runtime_error("texture publication wrote the wrong page or changed bytes outside the view");

    // Reset the CPU mapping of just the last page. Its explicit GPU override must disappear.
    if (XMemMapPhysicalPages(boundary, 1, nullptr) != boundary || XMemMapPhysicalPages(boundary, 1, pages + 2) != boundary)
        throw std::runtime_error("reset the texture tail to its original CPU page");
    queue.reopen();
    read(drawn, original);
    image.Reset();
    method<Unregister>(device, 75)(device, token);
    if (XMemMapPhysicalPages(source, 2, nullptr) != source || !VirtualFree(source, 0, MEM_RELEASE) ||
        XMemMapPhysicalPages(boundary, 1, nullptr) != boundary || !VirtualFree(boundary, 0, MEM_RELEASE) ||
        !VirtualFree(base, 0, MEM_RELEASE) || !XMemFreePhysicalPages(3, pages))
        throw std::runtime_error("release texture boundary pages");
}
