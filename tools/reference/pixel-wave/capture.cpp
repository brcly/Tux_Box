// Offscreen 16x16 membership probe. The builder embeds shaders for the target.
#ifdef _GAMING_XBOX_SCARLETT
#include <d3d12_xs.h>
#include <XGameRuntimeInit.h>
#include <XSystem.h>
#define CAPTURE_IID IID_GRAPHICS_PPV_ARGS
#else
#include <d3d12.h>
#include <dxgi1_4.h>
#define CAPTURE_IID IID_PPV_ARGS
#endif
#include <wrl/client.h>
#include <cstdio>
#include <cstring>
#include "capture_shaders.h"

using Microsoft::WRL::ComPtr;
using Pixels = UINT[256][4];
constexpr unsigned repeats = 4;
using Draws = Pixels[repeats][6];

struct CaptureError {
    const char* operation;
    HRESULT status;
};

static void require(HRESULT hr, const char* operation) {
    if (FAILED(hr)) throw CaptureError{operation, hr};
}

static void capture(ID3D12Device* device, ID3D12CommandQueue* queue, D3D12_SHADER_BYTECODE pixel,
                    unsigned requested_width, Draws& output) {
    ComPtr<ID3D12RootSignature> root;
    require(device->CreateRootSignature(0, root_bytes, sizeof(root_bytes), CAPTURE_IID(root.GetAddressOf())), "root");
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 1;
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    ComPtr<ID3D12DescriptorHeap> heap;
    require(device->CreateDescriptorHeap(&hd, CAPTURE_IID(heap.GetAddressOf())), "RTV heap");
    const auto handle = heap->GetCPUDescriptorHandleForHeapStart();

    D3D12_HEAP_PROPERTIES props{};
    props.Type = D3D12_HEAP_TYPE_DEFAULT;
    props.CreationNodeMask = props.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = desc.Height = 16;
    desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_R32G32B32A32_UINT;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    ComPtr<ID3D12Resource> target, readback;
    require(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                            nullptr, CAPTURE_IID(target.GetAddressOf())), "target");
    device->CreateRenderTargetView(target.Get(), nullptr, handle);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 bytes{};
    device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);
    props.Type = D3D12_HEAP_TYPE_READBACK;
    desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    require(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                            nullptr, CAPTURE_IID(readback.GetAddressOf())), "readback");

    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    require(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, CAPTURE_IID(alloc.GetAddressOf())), "allocator");
    require(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr,
                                      CAPTURE_IID(list.GetAddressOf())), "list");
    require(list->Close(), "initial close");
    require(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, CAPTURE_IID(fence.GetAddressOf())), "fence");
    UINT64 completed = 0;
    const D3D12_VIEWPORT viewport{0, 0, 16, 16, 0, 1};
    const D3D12_RECT rects[] = {{0, 0, 16, 16}, {3, 3, 11, 11}};
    const float clear[] = {17, 29, 43, 71};
    D3D12_TEXTURE_COPY_LOCATION from{}, to{};
    from.pResource = target.Get();
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    to.pResource = readback.Get();
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint = footprint;
    for (unsigned shape = 0; shape < 3; ++shape) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = root.Get();
        pd.VS = vertex_code[shape];
        pd.PS = pixel;
        pd.SampleMask = UINT_MAX;
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.DepthClipEnable = TRUE;
        pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.NumRenderTargets = pd.SampleDesc.Count = 1;
        pd.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_UINT;
        ComPtr<ID3D12PipelineState> pso;
        require(device->CreateGraphicsPipelineState(&pd, CAPTURE_IID(pso.GetAddressOf())), "pipeline");
        for (unsigned scissor = 0; scissor < 2; ++scissor) {
            for (auto& batch : output) {
                require(alloc->Reset(), "reset allocator");
                require(list->Reset(alloc.Get(), pso.Get()), "reset list");
                list->SetGraphicsRootSignature(root.Get());
                list->OMSetRenderTargets(1, &handle, FALSE, nullptr);
                list->ClearRenderTargetView(handle, clear, 0, nullptr);
                list->RSSetViewports(1, &viewport);
                list->RSSetScissorRects(1, &rects[scissor]);
                list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list->DrawInstanced(shape == 2 ? 6 : 3, 1, 0, 0);
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Transition = {target.Get(), 0, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE};
                list->ResourceBarrier(1, &barrier);
                list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
                barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
                barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
                list->ResourceBarrier(1, &barrier);
                require(list->Close(), "close");
                ID3D12CommandList* lists[] = {list.Get()};
                queue->ExecuteCommandLists(1, lists);
                require(queue->Signal(fence.Get(), ++completed), "signal");
                require(fence->SetEventOnCompletion(completed, nullptr), "wait for readback");
                void* mapped{};
                D3D12_RANGE read{0, static_cast<SIZE_T>(bytes)}, none{};
                require(readback->Map(0, &read, &mapped), "map");
                auto& pixels = batch[2 * shape + scissor];
                for (unsigned y = 0; y < 16; ++y)
                    std::memcpy(&pixels[y * 16], static_cast<const char*>(mapped) + footprint.Offset + y * footprint.Footprint.RowPitch,
                                16 * sizeof(pixels[0]));
                readback->Unmap(0, &none);
                // (4,4) is covered in all six draws. Fail before labelling a capture.
                unsigned width = pixels[4 * 16 + 4][0];
                if ((width != 32 && width != 64) || (requested_width && width != requested_width))
                    throw CaptureError{"unexpected measured raster wave width", E_UNEXPECTED};
            }
        }
    }
}

static int run(FILE* receipt) {
#ifdef _GAMING_XBOX_SCARLETT
    require(XGameRuntimeInitialize(), "initialize game runtime");
    struct Runtime { ~Runtime() { XGameRuntimeUninitialize(); } } runtime;
    const auto sku = XSystemGetDeviceType();
    if (sku != XSystemDeviceType::XboxScarlettDevkit && sku != XSystemDeviceType::XboxScarlettLockhart &&
        sku != XSystemDeviceType::XboxScarlettAnaconda) throw CaptureError{"expected a Scarlett device", E_UNEXPECTED};
    char adapter[40];
    std::snprintf(adapter, sizeof(adapter), "scarlett-device-%u", static_cast<unsigned>(sku));
    D3D12XBOX_CREATE_DEVICE_PARAMETERS params{};
    params.Version = D3D12_SDK_VERSION;
    params.GraphicsCommandQueueRingSizeBytes = D3D12XBOX_DEFAULT_SIZE_BYTES;
    params.GraphicsScratchMemorySizeBytes = params.ComputeScratchMemorySizeBytes = D3D12XBOX_DEFAULT_SIZE_BYTES;
    ComPtr<ID3D12Device> device;
    require(D3D12XboxCreateDevice(nullptr, &params, CAPTURE_IID(device.GetAddressOf())), "Scarlett device");
    char path[MAX_PATH];
    std::snprintf(path, sizeof(path), "D:\\TuxBoxPixelWaves-%llu.json", GetTickCount64());
#else
    ComPtr<ID3D12Device> device;
    require(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, CAPTURE_IID(device.GetAddressOf())), "desktop device");
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> gpu;
    require(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())), "factory");
    require(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(gpu.GetAddressOf())), "adapter");
    DXGI_ADAPTER_DESC1 desc{};
    require(gpu->GetDesc1(&desc), "adapter description");
    char adapter[40];
    std::snprintf(adapter, sizeof(adapter), "%04x:%04x", desc.VendorId, desc.DeviceId);
    std::fprintf(receipt, "adapter=%s\n", adapter);
    const char* path = "membership.json";
#endif
    D3D12_COMMAND_QUEUE_DESC qd{};
    ComPtr<ID3D12CommandQueue> queue;
    require(device->CreateCommandQueue(&qd, CAPTURE_IID(queue.GetAddressOf())), "queue");
    // Collect all GPU results before publishing any records.
    static Draws draws[ARRAYSIZE(pixel_code)];
    for (unsigned i = 0; i < ARRAYSIZE(pixel_code); ++i)
        capture(device.Get(), queue.Get(), pixel_code[i], requested_widths[i], draws[i]);
    FILE* out{};
    if (fopen_s(&out, path, "wb")) throw CaptureError{"open membership output", E_FAIL};
    std::fputs("{\"format\":\"pixel-wave-vcc-v1\",\"devices\":[", out);
    const char* shapes[] = {"full", "edge", "split"};
    for (unsigned i = 0; i < ARRAYSIZE(pixel_code); ++i) {
        for (unsigned repeat = 0; repeat < repeats; ++repeat) {
            std::fprintf(out, "%s{\"adapter\":\"%s\",\"repeat\":%u,\"draws\":{", i || repeat ? "," : "", adapter, repeat);
            for (unsigned k = 0; k < 6; ++k) {
                std::fprintf(out, "%s\"wave_replay_%s_%s\":[", k ? "," : "", shapes[k / 2], k % 2 ? "clipped" : "full");
                bool first = true;
                for (auto p : draws[i][repeat][k]) {
                    std::fprintf(out, "%s[%u,%u,%u,%u]", first ? "" : ",", p[0], p[1], p[2], p[3]);
                    first = false;
                }
                std::fputc(']', out);
            }
            std::fputs("}}", out);
        }
    }
    std::fputs("]}\n", out);
    const bool failed = std::ferror(out) != 0;
    if (std::fclose(out) || failed) throw CaptureError{"finish membership output", E_FAIL};
    std::fprintf(receipt, "capture=%s\n", path);
    return 0;
}

#ifdef _GAMING_XBOX_SCARLETT
int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    FILE* receipt{};
    fopen_s(&receipt, "D:\\TuxBoxPixelWaves.log", "a");
#else
int main() {
    FILE* receipt{};
    fopen_s(&receipt, "result.txt", "w");
#endif
    if (!receipt) return 1;
    int status = 1;
    try { status = run(receipt); }
    catch (const CaptureError& e) {
        std::fprintf(receipt, "error=%s (%08x)\n", e.operation, static_cast<unsigned>(e.status));
    }
    return std::fclose(receipt) ? 1 : status;
}
