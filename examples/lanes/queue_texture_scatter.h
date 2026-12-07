// A texture over queue-mapped pages is written whole on the GPU, and its
// scatter must put exactly its texels' bytes into the pages: nothing on a
// page outside the texture, nothing in the padding between its rows and mips.
// Each format is written twice, once over pages filled with one byte and
// once over another; a byte the scatter writes ends up the same both times,
// any other byte keeps its fill. A second texture at another address then
// reads the pages back, which must give the written texels.
//
// A GPU with memory of its own stages scatters through card memory, one with
// the system's memory does not; `TUXBOX_HOST_PROFILE=memory=unified` or
// `memory=discrete` runs the other path.
void queue_texture_scatter(ID3D12Device* device) {
    // 16 pages hold the largest texture (RGBA16, 256x256, 4 mips: ~700 KB)
    // after its 4 KiB lead.
    constexpr UINT page = 65536, pages = 16, bytes_all = pages * page;
    constexpr UINT width = 256, height = 256, mips = 4, lead = 4096;
    constexpr BYTE fills[]{0xcd, 0x5a};
    struct Format {
        DXGI_FORMAT format;
        UINT bytes;
    };
    const Format formats[]{{DXGI_FORMAT_R32_FLOAT, 4},          {DXGI_FORMAT_R32_UINT, 4},
                           {DXGI_FORMAT_R16G16B16A16_FLOAT, 8}, {DXGI_FORMAT_R8G8B8A8_UNORM, 4},
                           {DXGI_FORMAT_R11G11B10_FLOAT, 4},    {DXGI_FORMAT_R10G10B10A2_UNORM, 4}};
    std::array<UINT64, pages * 3> tokens{};
    SIZE_T count = tokens.size();
    if (!XMemAllocatePhysicalPages(0x20400000, &count, tokens.data()) || count != tokens.size())
        throw std::runtime_error("allocate scatter test pages");
    auto reserve = [] { return static_cast<BYTE*>(XMemVirtualAlloc(nullptr, bytes_all, 0x20402000, 0x23, 0x2404)); };
    auto* source = reserve();
    auto* dest = reserve();
    auto* other = reserve();
    if (!source || !dest || !other || XMemMapPhysicalPages(source, pages, tokens.data()) != source ||
        XMemMapPhysicalPages(dest, pages, tokens.data() + pages) != dest ||
        XMemMapPhysicalPages(other, pages, tokens.data() + 2 * pages) != other)
        throw std::runtime_error("map scatter test pages");
    const UINT64 pool = reinterpret_cast<UINT64>(source);
    using Register = HRESULT (WINAPI*)(ID3D12Device*, UINT64, UINT, HANDLE*);
    using Unregister = void (WINAPI*)(ID3D12Device*, HANDLE);
    HANDLE token{};
    check(method<Register>(device, 74)(device, pool, pages, &token), "register scatter test pool");
    for (const auto& f : formats) {
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = mips;
        desc.SampleDesc.Count = 1;
        desc.Format = f.format;
        desc.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(0x105);
        // Each mip's linear footprint, one after another in one buffer.
        std::array<D3D12_PLACED_SUBRESOURCE_FOOTPRINT, mips> footprints{};
        UINT64 linear_bytes = 0, texel_bytes = 0;
        for (UINT m = 0; m < mips; ++m) {
            const UINT w = width >> m, h = height >> m, pitch = (w * f.bytes + 255) & ~255u;
            footprints[m] = {linear_bytes, {f.format, w, h, 1, pitch}};
            linear_bytes = (linear_bytes + UINT64(pitch) * h + 511) & ~UINT64(511);
            texel_bytes += UINT64(w) * h * f.bytes;
        }
        auto copy_mips = [&](ID3D12GraphicsCommandList* list, ID3D12Resource* texture, ID3D12Resource* linear,
                             bool to_texture) {
            for (UINT m = 0; m < mips; ++m) {
                D3D12_TEXTURE_COPY_LOCATION image{}, rows{};
                image.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                image.pResource = texture;
                image.SubresourceIndex = m;
                rows.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                rows.pResource = linear;
                rows.PlacedFootprint = footprints[m];
                if (to_texture)
                    method<frame_abi::Copy>(list, slot_copy_texture)(list, &image, 0, 0, 0, &rows, nullptr, 0);
                else
                    method<frame_abi::Copy>(list, slot_copy_texture)(list, &rows, 0, 0, 0, &image, nullptr, 0);
            }
        };
        auto readback = buffer(device, D3D12_HEAP_TYPE_READBACK, linear_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        // Place a texture at `at` + lead, use it once on its own pages, then
        // give the GPU the pool's pages there.
        auto place = [&](BYTE* at, const char* what) {
            ComPtr<ID3D12Resource> texture;
            check(method<Place>(device, device_place)(device, reinterpret_cast<UINT64>(at) + lead, &desc,
                                                      D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&texture)),
                  what);
            Queue first(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            copy_mips(first.list.Get(), texture.Get(), readback.Get(), false);
            first.submit();
            first.finish("first use of a scatter test texture");
            Queue mapper(device, D3D12_COMMAND_LIST_TYPE_COPY);
            const QueueMappingRange all{0, 0, pages};
            check(method<CopyQueuePages>(mapper.queue.Get(), 29)(mapper.queue.Get(), reinterpret_cast<UINT64>(at), 1,
                                                                 &all, pool, pages, 0),
                  "map a scatter test texture to the pool");
            mapper.signal();
            mapper.finish("map the scatter test pages");
            return texture;
        };
        auto texture = place(dest, "place the written texture");
        // A pattern every byte of which depends on its place and mip.
        std::vector<BYTE> pattern(linear_bytes);
        for (UINT64 i = 0; i < linear_bytes; ++i) pattern[i] = static_cast<BYTE>(i * 131 + (i >> 9) * 7 + f.format);
        auto upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, linear_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        compute_fixture::upload(upload.Get(), pattern.data(), linear_bytes);
        std::array<std::vector<BYTE>, 2> seen;
        for (UINT run = 0; run < 2; ++run) {
            std::fill_n(source, bytes_all, fills[run]);
            Queue writer(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            copy_mips(writer.list.Get(), texture.Get(), upload.Get(), true);
            writer.submit();
            writer.finish("write the scatter test texture");
            seen[run].assign(source, source + bytes_all);
        }
        char message[200];
        for (UINT i = 0; i < lead; ++i)
            if (seen[0][i] != fills[0] || seen[1][i] != fills[1]) {
                std::snprintf(message, sizeof(message), "format %d: a scatter wrote byte %u before its texture",
                              int(f.format), i);
                throw std::runtime_error(message);
            }
        UINT64 written = 0;
        for (UINT i = 0; i < bytes_all; ++i) written += seen[0][i] == seen[1][i];
        if (written != texel_bytes) {
            std::snprintf(message, sizeof(message), "format %d: a scatter wrote %llu bytes of the pages, its texels are %llu",
                          int(f.format), static_cast<unsigned long long>(written),
                          static_cast<unsigned long long>(texel_bytes));
            throw std::runtime_error(message);
        }
        // Back through the pages: another texture over them reads the texels.
        auto copy = place(other, "place the reading texture");
        Queue reader(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        copy_mips(reader.list.Get(), copy.Get(), readback.Get(), false);
        reader.submit();
        reader.finish("read the scattered pages through another texture");
        D3D12_RANGE range{0, SIZE_T(linear_bytes)}, empty{};
        void* data{};
        check(readback->Map(0, &range, &data), "map the scatter test readback");
        const auto* back = static_cast<const BYTE*>(data);
        bool same = true;
        for (UINT m = 0; m < mips && same; ++m) {
            const auto& at = footprints[m];
            for (UINT y = 0; y < at.Footprint.Height && same; ++y) {
                const UINT64 row = at.Offset + UINT64(y) * at.Footprint.RowPitch;
                same = std::memcmp(back + row, pattern.data() + row, SIZE_T(at.Footprint.Width) * f.bytes) == 0;
            }
        }
        readback->Unmap(0, &empty);
        if (!same) {
            std::snprintf(message, sizeof(message), "format %d: the pages did not read back as the written texels",
                          int(f.format));
            throw std::runtime_error(message);
        }
        copy.Reset();
        texture.Reset();
    }
    method<Unregister>(device, 75)(device, token);
    if (XMemMapPhysicalPages(source, pages, nullptr) != source || XMemMapPhysicalPages(dest, pages, nullptr) != dest ||
        XMemMapPhysicalPages(other, pages, nullptr) != other || !XMemFreePhysicalPages(tokens.size(), tokens.data()) ||
        !VirtualFree(source, 0, MEM_RELEASE) || !VirtualFree(dest, 0, MEM_RELEASE) || !VirtualFree(other, 0, MEM_RELEASE))
        throw std::runtime_error("release scatter test pages");
}
