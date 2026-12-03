// Measure reads through views at every 16-byte offset an Xbox title can use.
// The default mode compares constant buffers with raw buffer views of the same
// bytes in a compute dispatch, and reports what a read past the view returns.
// --graphics and --mesh read a root constant buffer in a raster pipeline.
#include "mesh_fixture.h"
#include "frame_cli.h"
#include "cbv_reads.h"
#include "cbv_reads_srv.h"
#include "cbv_reads_vs.h"
#include "cbv_reads_ms.h"
#include "cbv_reads_ps.h"
#include <vector>

namespace {
using namespace mesh_fixture;
using Pipeline = HRESULT(WINAPI*)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, UINT, const void*, REFIID,
                                  void**);
using View = void(WINAPI*)(ID3D12GraphicsCommandList*, UINT, UINT64);
using Constant = void(WINAPI*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
constexpr UINT step = 16, offsets = 17, window = 48, slice = 64, sentinel = 0xdeadbeef;
constexpr UINT source_words = 65536 / 4;
enum Mode { Views, Graphics, Mesh };

UINT source_word(UINT index) { return 0x12340000u + index * 13u; }

// Slices of words written through a root UAV, with guard words after each.
struct Output {
    std::vector<UINT> initial;
    ComPtr<ID3D12Resource> seed, result, readback;
    Output(ID3D12Device* device, ID3D12GraphicsCommandList* list, UINT slices) : initial(slices * slice, sentinel) {
        const UINT64 bytes = initial.size() * sizeof(UINT);
        seed = buffer(device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload(seed.Get(), initial.data(), size_t(bytes));
        result = buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        readback = buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(result.Get(), 0, seed.Get(), 0, bytes);
        transition(list, result.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    UINT64 address(UINT index) const { return result->GetGPUVirtualAddress() + UINT64(index) * slice * sizeof(UINT); }
    std::vector<UINT> read(Context& ctx) const {
        const size_t bytes = initial.size() * sizeof(UINT);
        transition(ctx.list.Get(), result.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        ctx.list->CopyBufferRegion(readback.Get(), 0, result.Get(), 0, bytes);
        ctx.submit();
        std::vector<UINT> words(initial.size());
        D3D12_RANGE range{0, bytes}, empty{};
        void* mapped = nullptr;
        check(readback->Map(0, &range, &mapped), "map reads");
        std::memcpy(words.data(), mapped, bytes);
        readback->Unmap(0, &empty);
        return words;
    }
};

ComPtr<ID3D12Resource> source(ID3D12Device* device) {
    std::vector<UINT> words(source_words);
    for (UINT i = 0; i < source_words; ++i) words[i] = source_word(i);
    auto resource = buffer(device, D3D12_HEAP_TYPE_UPLOAD, source_words * sizeof(UINT),
                           D3D12_RESOURCE_STATE_GENERIC_READ);
    upload(resource.Get(), words.data(), words.size() * sizeof(UINT));
    return resource;
}

// `view` is the parameter read by the shader. The rest is the same for every root.
ComPtr<ID3D12RootSignature> root(const Context& ctx, D3D12_ROOT_PARAMETER view) {
    D3D12_ROOT_PARAMETER params[3]{view, {}, {}};
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants = {1, 0, 1};
    return ctx.root({3, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
}

// What the row after the window reads as: "next" is the memory that follows,
// as through a view without a length, and "zero" is a bounded view.
std::string past(const UINT* words, UINT first) {
    bool next = true, zero = true;
    for (UINT set = 0; set < 2; ++set)
        for (UINT i = 0; i < 4; ++i) {
            const UINT word = words[16 * set + window / 4 + i];
            next &= word == source_word(first + window / 4 + i);
            zero &= word == 0;
        }
    return next ? "next" : zero ? "zero" : "mixed";
}

std::string views(const wchar_t* adapter) {
    constexpr UINT kinds = 4;
    const char* const names[kinds]{"root-cbv", "table-cbv", "root-srv", "table-srv"};
    Context ctx(adapter, 2 * offsets);
    auto* device = ctx.device.Get();
    auto* list = ctx.list.Get();
    const auto data = source(device);

    D3D12_DESCRIPTOR_HEAP_DESC heap{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2 * offsets,
                                    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 1};
    ComPtr<ID3D12DescriptorHeap> staging;
    check(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&staging)), "staging heap");
    const auto staged = [&](UINT index) {
        return D3D12_CPU_DESCRIPTOR_HANDLE{method<CpuHandle>(staging.Get(), 9)(staging.Get()) +
                                           SIZE_T(index) * ctx.stride};
    };
    // Every second offset is created in another heap and copied.
    for (UINT i = 0; i < offsets; ++i) {
        const bool copied = i % 2;
        const auto target = [&](UINT index) { return copied ? staged(index) : ctx.cpu(index); };
        // Xbox gives the length in bytes. The view's own length is the window.
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{data->GetGPUVirtualAddress() + step * i, window};
        device->CreateConstantBufferView(&cbv, target(i));
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_R32_TYPELESS;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Buffer.FirstElement = step * i / 4;
        srv.Buffer.NumElements = window / 4;
        srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(data.Get(), &srv, target(offsets + i));
        if (copied)
            for (UINT index : {i, offsets + i})
                device->CopyDescriptorsSimple(1, ctx.cpu(index), staged(index), heap.Type);
    }

    ComPtr<ID3D12RootSignature> roots[kinds];
    ComPtr<ID3D12PipelineState> pipelines[kinds];
    for (UINT kind = 0; kind < kinds; ++kind) {
        const bool srv = kind >= 2;
        D3D12_DESCRIPTOR_RANGE range{srv ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV : D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 0, 0,
                                     0};
        D3D12_ROOT_PARAMETER view{};
        if (kind % 2)
            view.DescriptorTable = {1, &range};
        else
            view.ParameterType = srv ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_CBV;
        roots[kind] = root(ctx, view);
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = roots[kind].Get();
        desc.CS = srv ? D3D12_SHADER_BYTECODE{cbv_reads_srv, sizeof(cbv_reads_srv)}
                      : D3D12_SHADER_BYTECODE{cbv_reads, sizeof(cbv_reads)};
        check(method<Pipeline>(device, 62)(device, &desc, 0, nullptr, IID_PPV_ARGS(&pipelines[kind])),
              "view pipeline");
    }

    Output output(device, list, kinds * offsets);
    ID3D12DescriptorHeap* bound[]{ctx.views.Get()};
    method<BindHeaps>(list, 32)(list, 1, bound);
    for (UINT kind = 0; kind < kinds; ++kind) {
        list->SetPipelineState(pipelines[kind].Get());
        method<BindRoot>(list, 33)(list, roots[kind].Get());
        method<Constant>(list, 37)(list, 2, 0, 0);
        for (UINT i = 0; i < offsets; ++i) {
            if (kind % 2) {
                const UINT index = (kind / 2) * offsets + i;
                D3D12_GPU_DESCRIPTOR_HANDLE handle{method<GpuHandle>(ctx.views.Get(), 10)(ctx.views.Get()) +
                                                   UINT64(index) * ctx.stride};
                method<SetTable>(list, 35)(list, 0, handle);
            } else {
                method<View>(list, kind ? 43 : 41)(list, 0, data->GetGPUVirtualAddress() + step * i);
            }
            method<View>(list, 45)(list, 1, output.address(kind * offsets + i));
            list->Dispatch(1, 1, 1);
        }
    }
    const auto words = output.read(ctx);

    std::string counts, after, wrong;
    UINT right[kinds]{};
    std::string ends[kinds];
    for (UINT kind = 0; kind < kinds; ++kind) {
        for (UINT i = 0; i < offsets; ++i) {
            const UINT* at = words.data() + (kind * offsets + i) * slice;
            for (UINT k = 32; k < slice; ++k)
                if (at[k] != sentinel) throw std::runtime_error(std::string(names[kind]) + " overwrote a guard word");
            bool equal = true;
            for (UINT set = 0; set < 2; ++set)
                for (UINT k = 0; k < window / 4; ++k) equal &= at[16 * set + k] == source_word(step * i / 4 + k);
            if (!equal) {
                wrong += std::string(wrong.empty() ? "" : ",") + names[kind] + "@" + std::to_string(step * i);
                continue;
            }
            ++right[kind];
            const auto end = past(at, step * i / 4);
            ends[kind] = ends[kind].empty() || ends[kind] == end ? end : "mixed";
        }
        if (ends[kind].empty()) ends[kind] = "none";
        counts += std::string(" ") + names[kind] + "=" + std::to_string(right[kind]) + "/" + std::to_string(offsets);
        after += std::string(" ") + names[kind] + "-past=" + ends[kind];
    }
    const std::string measured = "window=48 step=16 copied=16" + counts + after;
    // Constant buffers are what is being measured. The raw buffer views must be
    // exact, and the one with a length must not return the memory after it.
    if (right[2] != offsets || right[3] != offsets || ends[3] != "zero")
        throw std::runtime_error("raw buffer views are not exact: " + measured + " wrong=" + wrong);
    char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "d3d12-cbv-views PASS pci=%04x:%04x ", ctx.adapter.VendorId,
                  ctx.adapter.DeviceId);
    return prefix + measured;
}

std::string raster(const wchar_t* adapter, bool mesh) {
    Context ctx(adapter, 1);
    auto* device = ctx.device.Get();
    auto* list = ctx.list.Get();
    const auto data = source(device);
    D3D12_ROOT_PARAMETER view{};
    view.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    const auto signature = root(ctx, view);
    const D3D12_SHADER_BYTECODE pixel{cbv_reads_ps, sizeof(cbv_reads_ps)};
    ComPtr<ID3D12PipelineState> pipeline;
    if (mesh) {
        auto parts = stream(signature.Get(), {cbv_reads_ms, sizeof(cbv_reads_ms)}, pixel);
        check(ctx.create_pipeline(parts, pipeline), "mesh root CBV pipeline");
    } else {
        RasterPipelineStream parts;
        parts.root.payload = signature.Get();
        parts.vs.payload = {cbv_reads_vs, sizeof(cbv_reads_vs)};
        parts.ps.payload = pixel;
        parts.raster.payload.FillMode = D3D12_FILL_MODE_SOLID;
        parts.raster.payload.CullMode = D3D12_CULL_MODE_NONE;
        parts.raster.payload.DepthClipEnable = TRUE;
        parts.dsv.payload = DXGI_FORMAT_UNKNOWN;
        D3D12_PIPELINE_STATE_STREAM_DESC desc{sizeof(parts), &parts};
        check(method<CreateStream>(ctx.device2.Get(), 86)(ctx.device2.Get(), &desc, IID_PPV_ARGS(&pipeline)),
              "vertex root CBV pipeline");
    }
    Output output(device, list, offsets);
    ctx.bind(signature.Get(), 8, 8);
    list->SetPipelineState(pipeline.Get());
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    method<Constant>(list, 38)(list, 2, 0, 0);
    for (UINT i = 0; i < offsets; ++i) {
        method<View>(list, 42)(list, 0, data->GetGPUVirtualAddress() + step * i);
        method<View>(list, 46)(list, 1, output.address(i));
        if (mesh)
            ctx.dispatch(1, 1, 1);
        else
            list->DrawInstanced(3, 1, 0, 0);
    }
    const auto words = output.read(ctx);

    // Four sets of twelve words: the first stage and the pixel stage, each with
    // fixed and dynamic indices.
    std::string wrong;
    UINT right = 0;
    for (UINT i = 0; i < offsets; ++i) {
        const UINT* at = words.data() + i * slice;
        std::string bad;
        const char* const sets[]{"first-fixed", "first-dynamic", "pixel-fixed", "pixel-dynamic"};
        for (UINT set = 0; set < 4; ++set)
            for (UINT k = 0; k < 12; ++k)
                if (at[12 * set + k] != source_word(step * i / 4 + k)) {
                    bad += std::string(bad.empty() ? "" : "+") + sets[set];
                    break;
                }
        for (UINT k = 48; k < slice; ++k)
            if (at[k] != sentinel) throw std::runtime_error("root CBV draw overwrote a guard word");
        if (bad.empty())
            ++right;
        else
            wrong += std::string(wrong.empty() ? "" : ",") + std::to_string(step * i) + ":" + bad;
    }
    if (right != offsets)
        throw std::runtime_error("root CBV offsets=" + std::to_string(right) + "/" + std::to_string(offsets) +
                                 " wrong=" + wrong);
    char receipt[128];
    std::snprintf(receipt, sizeof(receipt), "d3d12-root-cbv-%s PASS pci=%04x:%04x offsets=17/17 step=16 words=816/816",
                  mesh ? "mesh" : "graphics", ctx.adapter.VendorId, ctx.adapter.DeviceId);
    return receipt;
}
}

int wmain(int argc, wchar_t** argv) {
    Mode mode = Views;
    if (argc > 1 && !std::wcscmp(argv[1], L"--graphics")) mode = Graphics;
    if (argc > 1 && !std::wcscmp(argv[1], L"--mesh")) mode = Mesh;
    if (mode != Views) {
        argv[1] = argv[0];
        ++argv;
        --argc;
    }
    const char* names[]{"d3d12-cbv-views", "d3d12-root-cbv-graphics", "d3d12-root-cbv-mesh"};
    return tuxbox_test::frame_main(argc, argv, names[mode], false, [mode](const wchar_t* adapter, bool) {
        return mode == Views ? views(adapter) : raster(adapter, mode == Mesh);
    });
}
