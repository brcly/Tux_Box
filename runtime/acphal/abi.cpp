// Compile-time witness for abi.h: every size and offset the Rust provider
// relies on is asserted here, so a changed declaration fails this build instead
// of shifting a field the provider writes.
#include <cstddef>
#include "abi.h"

static_assert(sizeof(apu_heap_state) == 20, "apu_heap_state size");
static_assert(offsetof(apu_heap_state, free_bytes) == 0x00, "free_bytes offset");
static_assert(offsetof(apu_heap_state, allocated_bytes) == 0x04, "allocated_bytes offset");
static_assert(offsetof(apu_heap_state, lost_bytes) == 0x08, "lost_bytes offset");
static_assert(offsetof(apu_heap_state, largest_free_block) == 0x0c, "largest_free_block offset");
static_assert(offsetof(apu_heap_state, live_allocations) == 0x10, "live_allocations offset");

static_assert(sizeof(apu_context_set) == 0x60, "apu_context_set size");
static_assert(offsetof(apu_context_set, src_count) == 0x00, "src_count offset");
static_assert(offsetof(apu_context_set, eq_comp_count) == 0x04, "eq_comp_count offset");
static_assert(offsetof(apu_context_set, filter_volume_count) == 0x08, "filter_volume_count offset");
static_assert(offsetof(apu_context_set, dma_count) == 0x0c, "dma_count offset");
static_assert(offsetof(apu_context_set, xma_count) == 0x10, "xma_count offset");
static_assert(offsetof(apu_context_set, pcm_count) == 0x14, "pcm_count offset");
static_assert(offsetof(apu_context_set, src_host) == 0x18, "src_host offset");
static_assert(offsetof(apu_context_set, eq_comp_host) == 0x20, "eq_comp_host offset");
static_assert(offsetof(apu_context_set, filter_volume_host) == 0x28, "filter_volume_host offset");
static_assert(offsetof(apu_context_set, dma_host) == 0x30, "dma_host offset");
static_assert(offsetof(apu_context_set, xma_host) == 0x38, "xma_host offset");
static_assert(offsetof(apu_context_set, pcm_host) == 0x40, "pcm_host offset");
static_assert(offsetof(apu_context_set, src_apu) == 0x48, "src_apu offset");
static_assert(offsetof(apu_context_set, eq_comp_apu) == 0x4c, "eq_comp_apu offset");
static_assert(offsetof(apu_context_set, filter_volume_apu) == 0x50, "filter_volume_apu offset");
static_assert(offsetof(apu_context_set, dma_apu) == 0x54, "dma_apu offset");
static_assert(offsetof(apu_context_set, xma_apu) == 0x58, "xma_apu offset");
static_assert(offsetof(apu_context_set, pcm_apu) == 0x5c, "pcm_apu offset");

static_assert(sizeof(src_context) == 32, "src_context size");
static_assert(sizeof(eq_comp_context) == 160, "eq_comp_context size");
static_assert(sizeof(filter_volume_context) == 32, "filter_volume_context size");
static_assert(sizeof(dma_context) == 16, "dma_context size");
static_assert(sizeof(xma_context) == 64, "xma_context size");
static_assert(sizeof(pcm_context) == 32, "pcm_context size");

static_assert(MAX_SRC_CONTEXTS == 4096, "source context maximum");
static_assert(MAX_EQ_COMP_CONTEXTS == 4096, "EQ/compressor context maximum");
static_assert(MAX_FILTER_VOLUME_CONTEXTS == 4096, "filter/volume context maximum");
static_assert(MAX_DMA_CONTEXTS == 4096, "DMA context maximum");
static_assert(MAX_XMA_CONTEXTS == 512, "XMA context maximum");
static_assert(MAX_PCM_CONTEXTS == 3584, "PCM context maximum");

static_assert((unsigned long)ACP_ALREADY_ALLOCATED == 0x8AC80001ul, "ACP_ALREADY_ALLOCATED value");
static_assert((unsigned long)ACP_NOT_ALLOCATED == 0x8AC80002ul, "ACP_NOT_ALLOCATED value");
static_assert((unsigned long)ACP_NOT_CONNECTED == 0x8AC8000Aul, "ACP_NOT_CONNECTED value");

static_assert(sizeof(acp_message) == 28, "acp_message size");
static_assert(offsetof(acp_message, kind) == 0, "kind offset");
static_assert(offsetof(acp_message, dropped) == 4, "dropped offset");
static_assert(offsetof(acp_message, timestamp_usec) == 8, "timestamp_usec offset");

static_assert(sizeof(acp_channel) == sizeof(void*), "acp_channel object size");
