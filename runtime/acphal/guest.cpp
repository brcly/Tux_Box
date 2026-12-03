// Guest control for the ABI in abi.h: SHAPE context allocation and the channel.
#include <cstdio>
#include <cstring>
#include "abi.h"

#define CHECK(condition) do { if (!(condition)) { \
    std::printf("acphal failed at line %d: %s (hr=0x%08lx)\n", __LINE__, #condition, \
                static_cast<unsigned long>(hr)); return 1; } } while (0)

static bool zeroed(const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

static bool mapped(const apu_context_set& shape, int index) {
    void* pointers[6] = {
        shape.src_host, shape.eq_comp_host, shape.filter_volume_host,
        shape.dma_host, shape.xma_host, shape.pcm_host,
    };
    apu_address addresses[6] = {
        shape.src_apu, shape.eq_comp_apu, shape.filter_volume_apu,
        shape.dma_apu, shape.xma_apu, shape.pcm_apu,
    };
    return pointers[index] != nullptr && ApuMapVirtualAddress(pointers[index]) == addresses[index];
}

int main(int argc, char** argv) {
    HRESULT hr = S_OK;

    hr = ApuCreateHeap(1u << 20, 1u << 20);
    CHECK(hr == S_OK);

    // The XMA-only shape Frosty asks for still allocates a zeroed array.
    apu_context_set xma{};
    xma.xma_count = 2;
    hr = AcpHalAllocateShapeContexts(&xma);
    CHECK(hr == S_OK);
    CHECK(mapped(xma, 4));
    CHECK(zeroed(xma.xma_host, 2 * sizeof(xma_context)));

    // A second allocation without a release is the provider's error, not S_OK.
    hr = AcpHalAllocateShapeContexts(&xma);
    CHECK(hr == ACP_ALREADY_ALLOCATED);
    hr = AcpHalReleaseShapeContexts();
    CHECK(hr == S_OK);
    hr = AcpHalReleaseShapeContexts();
    CHECK(hr == ACP_NOT_ALLOCATED);

    // Counts outside the declared limits and an inconsistent SRC total are invalid.
    apu_context_set too_many_xma{};
    too_many_xma.xma_count = MAX_XMA_CONTEXTS + 1;
    hr = AcpHalAllocateShapeContexts(&too_many_xma);
    CHECK(hr == E_INVALIDARG);
    apu_context_set too_many_pcm{};
    too_many_pcm.pcm_count = MAX_PCM_CONTEXTS + 1;
    hr = AcpHalAllocateShapeContexts(&too_many_pcm);
    CHECK(hr == E_INVALIDARG);
    apu_context_set bad_src{};
    bad_src.src_count = 2;
    bad_src.pcm_count = 1;
    hr = AcpHalAllocateShapeContexts(&bad_src);
    CHECK(hr == E_INVALIDARG);

    // Every kind of context gets its own array, APU address and zero fill.
    apu_context_set all{};
    all.src_count = 3;
    all.eq_comp_count = 2;
    all.filter_volume_count = 2;
    all.dma_count = 2;
    all.xma_count = 1;
    all.pcm_count = 2;
    hr = AcpHalAllocateShapeContexts(&all);
    CHECK(hr == S_OK);
    const size_t bytes[6] = {
        3 * sizeof(src_context), 2 * sizeof(eq_comp_context),
        2 * sizeof(filter_volume_context), 2 * sizeof(dma_context),
        1 * sizeof(xma_context), 2 * sizeof(pcm_context),
    };
    void* pointers[6] = {
        all.src_host, all.eq_comp_host, all.filter_volume_host,
        all.dma_host, all.xma_host, all.pcm_host,
    };
    for (int i = 0; i < 6; ++i) {
        CHECK(mapped(all, i));
        CHECK(zeroed(pointers[i], bytes[i]));
    }
    apu_heap_state state{};
    hr = ApuHeapGetState(&state, APU_HEAP_NONCACHED);
    CHECK(hr == S_OK);
    UINT32 expected = 0;
    for (size_t size : bytes) {
        expected += static_cast<UINT32>(size);
    }
    // The provider's own allocation sizes must equal the declared sizeof values.
    CHECK(state.allocated_bytes == expected);
    hr = AcpHalReleaseShapeContexts();
    CHECK(hr == S_OK);

    // The largest supported XMA request is still accepted.
    apu_context_set largest{};
    largest.xma_count = MAX_XMA_CONTEXTS;
    hr = AcpHalAllocateShapeContexts(&largest);
    CHECK(hr == S_OK);
    CHECK(mapped(largest, 4));
    CHECK(zeroed(largest.xma_host, MAX_XMA_CONTEXTS * sizeof(xma_context)));
    hr = AcpHalReleaseShapeContexts();
    CHECK(hr == S_OK);

    // The vtable has six real methods. connect, submit and disconnect keep the
    // S_OK results earlier builds reported, so the title's audio path proceeds and the
    // missing queue only shows in the provider's warning; messages and counts stay empty.
    acp_channel* hal = nullptr;
    hr = AcpHalCreate(&hal);
    CHECK(hr == S_OK && hal != nullptr);
    CHECK(hal->connect(0, 0) == S_OK);
    CHECK(hal->connect(4, 4) == S_OK);
    CHECK(hal->submit(COMMAND_REGISTER_MESSAGE, 0, 0, nullptr, 0) == S_OK);
    CHECK(!hal->pop(nullptr));
    CHECK(hal->count() == 0);
    CHECK(hal->disconnect() == S_OK);
    hal->release();

    const char* message = "acphal PASS shapes=xma,all-six,invalid,max-xma channel=honest";
    if (argc == 2) {
        FILE* receipt = nullptr;
        CHECK(fopen_s(&receipt, argv[1], "w") == 0);
        CHECK(receipt != nullptr);
        CHECK(std::fputs(message, receipt) >= 0 && std::fclose(receipt) == 0);
    }
    std::puts(message);
    return 0;
}
