// Run title code while this queue is held. A watchdog releases it on a failure
// so that a caller waiting synchronously for its own queue cannot hang the guest.
template<typename Work>
void while_mapping_queue_waits(ID3D12Device* device, Queue& queue, Work work) {
    ComPtr<ID3D12Fence> gate;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)), "mapping gate");
    struct Event {
        HANDLE value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        ~Event() { if (value) CloseHandle(value); }
    } queued;
    if (!queued.value) throw std::runtime_error("create mapping watchdog event");
    auto watchdog = std::async(std::launch::async, [&] {
        const DWORD wait = WaitForSingleObject(queued.value, deadline_ms);
        check(gate->Signal(1), "release mapping gate");
        return wait;
    });
    try {
        check(method<WaitQueue>(queue.queue.Get(), queue_wait)(queue.queue.Get(), gate.Get(), 1), "gate mapping queue");
        work();
    } catch (...) {
        SetEvent(queued.value);
        throw;
    }
    SetEvent(queued.value);
    if (watchdog.get() != WAIT_OBJECT_0) throw std::runtime_error("CPU submission waited on the gated mapping queue");
}

struct QueueMappingRange { UINT kind, source_index, count; };
static_assert(sizeof(QueueMappingRange) == 12);
using CopyQueuePages = HRESULT (WINAPI*)(ID3D12CommandQueue*, UINT64, UINT, const QueueMappingRange*, UINT64, UINT, UINT);

// Resource creation and copies of mappings observe the page table in GPU queue order.
// The consumer is free to finish while the producer is gated, then the roles reverse.
ComPtr<ID3D12Resource> mapping_order(ID3D12Device* device, Queue& producer, Queue& consumer, UINT64 destination,
                                      UINT64 pool, const D3D12_RESOURCE_DESC& desc) {
    constexpr UINT page = 65536;
    const auto x = destination + page, y = destination + 2 * page, z = destination + 3 * page;
    auto copy = [&](Queue& q, UINT64 to, UINT64 source, UINT source_pages, UINT index) {
        const QueueMappingRange one{0, index, 1};
        check(method<CopyQueuePages>(q.queue.Get(), 29)(q.queue.Get(), to, 1, &one, source, source_pages, 0),
              "copy ordered GPU mapping");
    };
    ComPtr<ID3D12Resource> resource;
    constexpr UINT a = 0x12340000u, b = 0x12340001u;
    constexpr std::array<UINT, 6> expected{0xabcd0001u, a, a, a, b, a};
    auto output = buffer(device, D3D12_HEAP_TYPE_READBACK, sizeof(expected), D3D12_RESOURCE_STATE_COPY_DEST);
    auto read = [&](UINT sample, UINT64 address) {
        consumer.list->CopyBufferRegion(output.Get(), sample * sizeof(UINT), resource.Get(), address - destination, sizeof(UINT));
        consumer.submit();
        consumer.finish("observe ordered page mapping");
        consumer.reopen();
    };

    // The resource comes into existence after the call, before the GPU executes it.
    while_mapping_queue_waits(device, producer, [&] {
        copy(producer, x, pool, 2, 0);
        producer.signal();
        check(method<Place>(device, device_place)(device, destination, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                  nullptr, IID_PPV_ARGS(&resource)), "place while a mapping is queued");
        read(0, x);
    });
    producer.finish("publish mapping to new resource");
    read(1, x);

    // Y copies the still-current A. Z copies B because its queue first changes X to B.
    while_mapping_queue_waits(device, producer, [&] {
        copy(producer, x, pool, 2, 1);
        copy(producer, z, x, 1, 0);
        producer.signal();
        copy(consumer, y, x, 1, 0);
        read(2, y);
    });
    producer.finish("publish source and same-queue copy");
    read(3, y);
    read(4, z);

    // The consumer queues its copy first, but a fence orders the producer's remap ahead of it.
    while_mapping_queue_waits(device, consumer, [&] {
        copy(consumer, y, x, 1, 0);
        copy(producer, x, pool, 2, 0);
        producer.signal();
        producer.finish("update source before gated copy");
    });
    read(5, y);

    std::array<UINT, expected.size()> actual{};
    D3D12_RANGE range{0, sizeof(actual)}, empty{};
    void* data{};
    check(output->Map(0, &range, &data), "read mapping order");
    std::memcpy(actual.data(), data, sizeof(actual));
    output->Unmap(0, &empty);
    for (UINT i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            char message[128];
            std::snprintf(message, sizeof(message), "mapping order sample %u: expected %#x, got %#x", i, expected[i], actual[i]);
            throw std::runtime_error(message);
        }
    }
    return resource;
}
