// The audio provider's call ABI, written out so the C++ witness (abi.cpp) and
// the Rust implementation (src/lib.rs) check one declaration.
//
// Nothing here is copied from a vendor header. Every size, offset and value is
// a fact about what the title and this provider exchange, and each one is
// stated next to the thing it describes. The type, field and constant names are
// the repository's own.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// The entry points keep the names the title's import table uses; those strings
// are the ABI. Everything else in this file is named by this repository.

// An offset from the start of the APU address space, not a host pointer.
typedef UINT32 apu_address;

// The two heaps the provider exposes. ApuCreateHeap creates one of each and
// ApuAlloc names which one it takes its bytes from; SHAPE contexts are taken
// from the non-cached heap, which is the one the audio path uses.
#define APU_HEAP_CACHED 0x1u
#define APU_HEAP_NONCACHED 0x2u

// Results for the shape and channel calls. All three carry the ACP facility
// code, so a caller testing FAILED(hr) sees them as errors.
#define ACP_ALREADY_ALLOCATED ((HRESULT)0x8AC80001u)
#define ACP_NOT_ALLOCATED ((HRESULT)0x8AC80002u)
#define ACP_NOT_CONNECTED ((HRESULT)0x8AC8000Au)

// ApuHeapGetState's output. Five 32-bit counts of bytes and blocks.
typedef struct apu_heap_state {
    UINT32 free_bytes;         // 0x00
    UINT32 allocated_bytes;    // 0x04
    UINT32 lost_bytes;         // 0x08
    UINT32 largest_free_block; // 0x0c
    UINT32 live_allocations;   // 0x10
} apu_heap_state;

// The record AcpHalAllocateShapeContexts fills. The field order is the layout
// the title reads: the six counts first, then a host pointer for each kind,
// then the matching APU address for each kind in the same order. The kinds are
// source, EQ and compressor, filter and volume, DMA, XMA, PCM.
typedef struct apu_context_set {
    UINT32 src_count;           // 0x00
    UINT32 eq_comp_count;       // 0x04
    UINT32 filter_volume_count; // 0x08
    UINT32 dma_count;           // 0x0c
    UINT32 xma_count;           // 0x10
    UINT32 pcm_count;           // 0x14
    void* src_host;             // 0x18
    void* eq_comp_host;         // 0x20
    void* filter_volume_host;   // 0x28
    void* dma_host;             // 0x30
    void* xma_host;             // 0x38
    void* pcm_host;             // 0x40
    apu_address src_apu;            // 0x48
    apu_address eq_comp_apu;        // 0x4c
    apu_address filter_volume_apu;  // 0x50
    apu_address dma_apu;            // 0x54
    apu_address xma_apu;            // 0x58
    apu_address pcm_apu;            // 0x5c
} apu_context_set;

// One context of each kind. Only the size is shared with the title: the
// provider allocates and zeroes these arrays and never looks inside them.
typedef BYTE src_context[32];
typedef BYTE eq_comp_context[160];
typedef BYTE filter_volume_context[32];
typedef BYTE dma_context[16];
typedef BYTE xma_context[64];
typedef BYTE pcm_context[32];

// The largest count AcpHalAllocateShapeContexts accepts for each kind. A count
// above its maximum is E_INVALIDARG.
#define MAX_SRC_CONTEXTS 4096u
#define MAX_EQ_COMP_CONTEXTS 4096u
#define MAX_FILTER_VOLUME_CONTEXTS 4096u
#define MAX_DMA_CONTEXTS 4096u
#define MAX_XMA_CONTEXTS 512u
#define MAX_PCM_CONTEXTS 3584u

// A message on the channel. The provider never queues one, so only the leading
// fields have a meaning here; the trailing bytes complete the 28-byte record
// and are not interpreted.
#pragma pack(push, 4)
typedef struct acp_message {
    UINT32 kind;              // 0x00
    UINT32 dropped;           // 0x04
    UINT64 timestamp_usec;    // 0x08
    BYTE rest[12];            // 0x10
} acp_message;
#pragma pack(pop)

// SubmitCommand's first argument. A disconnected channel rejects a command
// without reading it, so this value only labels the call the control makes.
#define COMMAND_REGISTER_MESSAGE 1u

// The six-slot channel AcpHalCreate hands back. The slot order is the contract:
// connect, disconnect, submit, pop, count, release. The names are labels only.
struct acp_channel {
    virtual HRESULT connect(UINT32 command_limit, UINT32 message_limit) = 0;
    virtual HRESULT disconnect() = 0;
    virtual HRESULT submit(UINT32 command, UINT64 command_id, UINT32 audio_frame,
                           const void* data, UINT32 notification) = 0;
    virtual bool pop(acp_message* message) = 0;
    virtual UINT32 count() = 0;
    virtual void release() = 0;
};

extern "C" {
// The title resolves these by name from its import table.
__declspec(dllimport) HRESULT AcpHalCreate(acp_channel** channel);
__declspec(dllimport) HRESULT AcpHalAllocateShapeContexts(apu_context_set* contexts);
__declspec(dllimport) HRESULT AcpHalReleaseShapeContexts();
__declspec(dllimport) HRESULT ApuCreateHeap(UINT32 cached_bytes, UINT32 non_cached_bytes);
__declspec(dllimport) apu_address ApuMapVirtualAddress(const void* block);
__declspec(dllimport) HRESULT ApuHeapGetState(apu_heap_state* state, UINT32 flags);
}
