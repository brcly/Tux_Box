#include "queue_mapping_order.h"
#include "queue_texture_mapping.h"

// Read four pages through the same resource before and after queue mappings.
// The CPU sees separate pages at the destination throughout.
void queue_page_mappings(ID3D12Device* device) {
    constexpr UINT page = 65536, source_pages = 2, dest_pages = 4;
    constexpr UINT words_per_page = page / sizeof(UINT);
    // The last destination page hosts a translated texture outside the buffer.
    std::array<UINT64, source_pages + dest_pages + 1> tokens{};
    SIZE_T count = tokens.size();
    if (!XMemAllocatePhysicalPages(0x20400000, &count, tokens.data()) || count != tokens.size())
        throw std::runtime_error("allocate mapping test pages");
    auto reserve = [](UINT pages) {
        return static_cast<UINT*>(XMemVirtualAlloc(nullptr, pages * page, 0x20402000, 0x23, 0x2404));
    };
    auto* source = reserve(source_pages);
    auto* dest = reserve(dest_pages + 1);
    if (!source || !dest || XMemMapPhysicalPages(source, source_pages, tokens.data()) != source ||
        XMemMapPhysicalPages(dest, dest_pages + 1, tokens.data() + source_pages) != dest)
        throw std::runtime_error("map CPU source and destination pages");
    for (UINT i = 0; i < source_pages; ++i) {
        source[i * words_per_page] = 0x12340000u + i;
        source[i * words_per_page + 1] = 0x56780000u + i;
    }
    for (UINT i = 0; i < dest_pages; ++i) {
        dest[i * words_per_page] = 0xabcd0000u + i;
        dest[i * words_per_page + 1] = 0xcdef0000u + i;
    }

    const UINT64 pool = reinterpret_cast<UINT64>(source), address = reinterpret_cast<UINT64>(dest);
    using Register = HRESULT (WINAPI*)(ID3D12Device*, UINT64, UINT, HANDLE*);
    using Unregister = void (WINAPI*)(ID3D12Device*, HANDLE);
    HANDLE token{};
    check(method<Register>(device, 74)(device, pool, source_pages, &token), "register source pages");
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = dest_pages * page;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    Queue direct(device, D3D12_COMMAND_LIST_TYPE_DIRECT), dma(device, D3D12_COMMAND_LIST_TYPE_COPY);
    auto resource = mapping_order(device, direct, dma, address, pool, desc);
    auto readback = buffer(device, D3D12_HEAP_TYPE_READBACK, dest_pages * sizeof(UINT), D3D12_RESOURCE_STATE_COPY_DEST);
    // Null tiles read as zero on tier 2 and above. Leave them untouched on tier 1.
    std::array<UINT, 16> options{};
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, options.data(), sizeof(options)), "tiled resources tier");
    const bool read_null = options[3] >= D3D12_TILED_RESOURCES_TIER_2;
    auto read = [&](Queue& queue, std::array<int, dest_pages> expected) {
        for (UINT i = 0; i < dest_pages; ++i) {
            if (expected[i] >= 0 || read_null)
                queue.list->CopyBufferRegion(readback.Get(), i * sizeof(UINT), resource.Get(), i * page, sizeof(UINT));
        }
        queue.submit();
        queue.finish("page mapping readback");
        std::array<UINT, dest_pages> actual{};
        D3D12_RANGE range{0, sizeof(actual)}, empty{};
        void* data{};
        check(readback->Map(0, &range, &data), "read mapped GPU pages");
        std::memcpy(actual.data(), data, sizeof(actual));
        readback->Unmap(0, &empty);
        for (UINT i = 0; i < dest_pages; ++i) {
            const UINT wanted = expected[i] >= 0 ? 0x12340000u + UINT(expected[i]) : 0;
            if ((expected[i] >= 0 || read_null) && actual[i] != wanted) {
                char message[128];
                std::snprintf(message, sizeof(message), "mapped GPU page %u: expected %#x, got %#x",
                              i, wanted, actual[i]);
                throw std::runtime_error(message);
            }
            MEMORY_BASIC_INFORMATION info{};
            const auto* cpu = dest + i * words_per_page;
            if (!VirtualQuery(cpu, &info, sizeof(info)) || info.State != MEM_COMMIT ||
                info.Protect == PAGE_NOACCESS || *cpu != 0xabcd0000u + i)
                throw std::runtime_error("GPU mapping changed CPU destination page " + std::to_string(i));
        }
        for (UINT i = 0; i < source_pages; ++i)
            if (source[i * words_per_page] != 0x12340000u + i)
                throw std::runtime_error("GPU mapping changed CPU source page " + std::to_string(i));
        queue.reopen();
    };
    // The same closed list is executed twice. Its source page changes between executions.
    Queue replay(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    replay.list->CopyBufferRegion(readback.Get(), 0, resource.Get(), page, sizeof(UINT));
    replay.close();
    auto replay_page = [&](UINT expected) {
        ID3D12CommandList* batch[]{replay.list.Get()};
        replay.queue->ExecuteCommandLists(1, batch);
        replay.signal();
        replay.finish("replay the recorded page read");
        D3D12_RANGE range{0, sizeof(UINT)}, empty{};
        void* data{};
        check(readback->Map(0, &range, &data), "read replayed page");
        const UINT actual = *static_cast<const UINT*>(data);
        readback->Unmap(0, &empty);
        if (actual != expected) throw std::runtime_error("recorded copy read stale page contents");
    };
    using Range = QueueMappingRange;
    using Copy = CopyQueuePages;
    using Clear = HRESULT (WINAPI*)(ID3D12CommandQueue*, UINT64, UINT, UINT);
    const Range mixed[]{{0, 0, 2}, {3, UINT_MAX, 123}, {1, 1, 2}};
    check(method<Copy>(direct.queue.Get(), 29)(direct.queue.Get(), address, UINT(std::size(mixed)), mixed,
                                                pool, source_pages, 0), "increment, skip and repeat source pages");
    if (resource->GetGPUVirtualAddress() != address) throw std::runtime_error("placed VA differs");
    read(direct, {0, 1, 1, 1});
    replay_page(0x12340001u);
    auto clear = method<Clear>(dma.queue.Get(), 30);
    // Both calls must enqueue before the CPU releases the DMA queue.
    const Range one{0, 0, 1};
    while_mapping_queue_waits(device, dma, [&] {
        check(clear(dma.queue.Get(), address + page, 2, 0), "clear two interior GPU pages");
        check(method<Copy>(dma.queue.Get(), 29)(dma.queue.Get(), address + 2 * page, 1, &one, pool, source_pages, 0),
              "rebind the second cleared page");
    });
    read(dma, {0, -1, 0, 1});
    const Range refill{1, 0, 2};
    check(method<Copy>(dma.queue.Get(), 29)(dma.queue.Get(), address + page, 1, &refill, pool, source_pages, 1),
          "rebind the two cleared pages on DMA");
    read(dma, {0, 0, 0, 1});
    replay_page(0x12340000u);
    // Page 2 now aliases source page 0. A GPU write must reach that physical page,
    // leaving its CPU neighbor and every independent destination CPU page alone.
    const UINT written = 0xfedc1234u;
    auto upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, sizeof(written), D3D12_RESOURCE_STATE_GENERIC_READ);
    compute_fixture::upload(upload.Get(), &written, sizeof(written));
    dma.list->CopyBufferRegion(resource.Get(), 2 * page + sizeof(UINT), upload.Get(), 0, sizeof(written));
    dma.submit();
    dma.finish("write through an aliased GPU page");
    if (source[1] != written || source[words_per_page + 1] != 0x56780001u)
        throw std::runtime_error("GPU write did not reach its physical source page");
    for (UINT i = 0; i < dest_pages; ++i)
        if (dest[i * words_per_page + 1] != 0xcdef0000u + i)
            throw std::runtime_error("GPU write changed the CPU destination");
    const Range nulls{2, UINT_MAX, dest_pages};
    check(method<Copy>(direct.queue.Get(), 29)(direct.queue.Get(), address, 1, &nulls, 0, 0, 0),
          "clear all GPU mappings with a null range and no pool");
    read(direct, {-1, -1, -1, -1});
    if (clear(dma.queue.Get(), address, 0, 0) != E_INVALIDARG ||
        clear(dma.queue.Get(), address + 1, 1, 0) != E_INVALIDARG)
        throw std::runtime_error("clear accepted an empty or misaligned range");
    Queue compute(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    if (method<Copy>(compute.queue.Get(), 29)(compute.queue.Get(), address, 1, &one, pool, source_pages, 0) != E_NOTIMPL ||
        method<Clear>(compute.queue.Get(), 30)(compute.queue.Get(), address, 1, 0) != E_NOTIMPL)
        throw std::runtime_error("unsupported compute queue page mappings");
    compute.signal();
    compute.finish("signal a compute queue after rejecting mapping calls");
    resource.Reset();
    queue_texture_mapping(device, dest + dest_pages * words_per_page, source, read_null);
    method<Unregister>(device, 75)(device, token);
    if (XMemMapPhysicalPages(source, source_pages, nullptr) != source ||
        XMemMapPhysicalPages(dest, dest_pages + 1, nullptr) != dest || !XMemFreePhysicalPages(tokens.size(), tokens.data()) ||
        !VirtualFree(source, 0, MEM_RELEASE) || !VirtualFree(dest, 0, MEM_RELEASE))
        throw std::runtime_error("release mapping test pages");
}
