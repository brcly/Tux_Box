// Synthetic uint render-target readback for nonheap FI=1 DPP16 axis swaps.
// Shared control headers include a static upload helper unused by this draw-only guest.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#endif
#include "../independent-shaders/context.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
using namespace shader_control;
#include "vertex_texture.h"
#include "typed_buffer.h"
static constexpr UINT side = 16, pitch = 256, bytes = side * pitch;

// Create a fixed-size color or depth/stencil attachment for readback.
static ComPtr<ID3D12Resource> target_image(ID3D12Device* device, DXGI_FORMAT format,
                                          D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                          UINT width = side, UINT height = side, UINT16 mips = 1, UINT16 layers = 1, bool volume = false, bool line = false) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = line ? D3D12_RESOURCE_DIMENSION_TEXTURE1D : volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = width;
    d.Height = height;
    d.DepthOrArraySize = layers;
    d.SampleDesc.Count = 1;
    d.MipLevels = mips;
    d.Format = format;
    d.Flags = flags;
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    hp.CreationNodeMask = hp.VisibleNodeMask = 1;
    ComPtr<ID3D12Resource> target;
    check(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
          state, nullptr, IID_PPV_ARGS(&target)), "target");
    return target;
}

// A surviving fragment writes depth 0.25 and stencil 7. Copy both planes
// separately so a depth match cannot conceal a stencil mismatch.
static void draw_depth(Context& ctx, ID3D12GraphicsCommandList* list, const std::string& name) {
    auto device = ctx.device.Get();
    auto ds = target_image(device, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                           D3D12_RESOURCE_STATE_DEPTH_WRITE);
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "DSV heap");
    auto handle = heap->GetCPUDescriptorHandleForHeapStart();
    device->CreateDepthStencilView(ds.Get(), nullptr, handle);
    list->ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, .75f, 3, 0, nullptr);
    list->OMSetRenderTargets(0, nullptr, FALSE, &handle);
    list->OMSetStencilRef(7);
    list->DrawInstanced(3, 1, 0, 0);

    transition(list, ds.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE);
    auto desc = ds->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT planes[2]{};
    UINT64 row_bytes[2]{}, size{};
    device->GetCopyableFootprints(&desc, 0, 2, 0, planes, nullptr, row_bytes, &size);
    if (row_bytes[0] != side * sizeof(float) || row_bytes[1] != side || size > UINT_MAX)
        throw std::runtime_error("unexpected D32S8 readback layout");
    auto readback = buffer(device, UINT(size), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    for (UINT i = 0; i < 2; ++i) {
        D3D12_TEXTURE_COPY_LOCATION from{}, to{};
        from.pResource = ds.Get();
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        from.SubresourceIndex = i;
        to.pResource = readback.Get();
        to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        to.PlacedFootprint = planes[i];
        list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    }
    submit_and_wait(device, ctx.queue.Get(), list);
    void* mapped{};
    D3D12_RANGE read{0, SIZE_T(size)}, none{};
    check(readback->Map(0, &read, &mapped), "map D32S8");
    std::ofstream out(name + ".bin", std::ios::binary);
    for (UINT i = 0; i < 2; ++i)
        for (UINT y = 0; y < side; ++y)
            out.write(static_cast<const char*>(mapped) + planes[i].Offset + y * planes[i].Footprint.RowPitch,
                      std::streamsize(row_bytes[i]));
    readback->Unmap(0, &none);
    out.close();
    if (!out) throw std::runtime_error("write D32S8 readback");
}

// Two adjacent texels with distinct values distinguish linear filtering from a point sample.
struct SampleTexture {
    ComPtr<ID3D12Resource> image, heap_first;
    ComPtr<ID3D12DescriptorHeap> rtv, srv, samplers;

    void bind(ID3D12Device* device, ID3D12GraphicsCommandList* list, bool indexed, bool sampler_heap, bool clipped,
              const std::string& shader) {
        const bool wide = shader.rfind("uav_wide_", 0) == 0;
        if (wide) {
            D3D12_FEATURE_DATA_D3D12_OPTIONS9 options{};
            check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &options, sizeof(options)), "typed uint64 atomic options");
            if (!options.AtomicInt64OnTypedResourceSupported) throw std::runtime_error("typed uint64 atomics unavailable");
        }
        const bool atomic = wide || shader.rfind("uav_atomic_", 0) == 0 || shader.rfind("uav_extremum_", 0) == 0;
        const bool volume_sample = shader.rfind("sample_volume_", 0) == 0 || shader.rfind("sample_load_volume_", 0) == 0 || shader.rfind("sample_heap_load_volume_", 0) == 0;
        const bool line = shader.rfind("sample_line_", 0) == 0 || shader.rfind("sample_load_line_", 0) == 0 || shader.rfind("sample_heap_load_line_", 0) == 0;
        const bool volume = volume_sample || (shader.rfind("uav_extremum_", 0) == 0 && shader.find("_2_") != std::string::npos);
        const bool store = shader.rfind("uav_store", 0) == 0 || atomic;
        const bool uav = store || shader == "uav_texel";
        const bool comparison = shader == "sample_compare_zero" || shader.rfind("sample_array_compare_", 0) == 0;
        const bool array = shader.rfind("sample_array", 0) == 0;
        const bool cube = shader.rfind("sample_cube", 0) == 0 || shader.rfind("sample_heap_cube_", 0) == 0;
        const bool cube_mip = cube && (shader.find("_lod") != std::string::npos || shader.find("_grad") != std::string::npos);
        const bool array_mip = shader == "sample_array_texel_mip_half" || shader.rfind("sample_array_resinfo_", 0) == 0;
        const bool mipped = cube_mip || shader.rfind("sample_grad_cl_", 0) == 0 || shader.rfind("sample_waterfall_lane_implicit_", 0) == 0 || shader.rfind("sample_heap_waterfall_lane_heapimplicit_", 0) == 0 || shader.rfind("sample_heap_resinfo_", 0) == 0 || shader.rfind("sample_resinfo_", 0) == 0 || shader == "sample_heap_mip" || array_mip || shader.rfind("sample_masked", 0) == 0 || shader == "sample_bias" || shader == "sample_bias_zero" || shader == "sample_lod" ||
                            shader == "sample_grad" || shader == "sample_grad_half";
        const auto state = comparison ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_RENDER_TARGET;
        auto flags = comparison ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (uav) flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const auto format = wide ? DXGI_FORMAT_R32G32_UINT : atomic ? DXGI_FORMAT_R32_UINT : store ? DXGI_FORMAT_R32G32B32A32_FLOAT : comparison ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_R32_FLOAT;
        image = target_image(device, format, flags, state, store ? side : 2, line ? 1 : store ? side : 2, mipped ? 2 : 1, volume ? 2 : cube ? 6 : array ? 2 : 1, volume, line);
        D3D12_DESCRIPTOR_HEAP_DESC heap{comparison ? D3D12_DESCRIPTOR_HEAP_TYPE_DSV : D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                                       cube_mip ? 12u : cube ? 6u : array_mip ? 4u : (volume_sample || mipped || array ? 2u : 1u), D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
        check(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&rtv)), "sample attachment heap");
        auto attachment = rtv->GetCPUDescriptorHandleForHeapStart();
        for (UINT slice = 0; slice < (cube ? 6u : volume_sample || (comparison && array) ? 2u : 1u); ++slice) {
            if (slice) attachment.ptr += device->GetDescriptorHandleIncrementSize(heap.Type);
            if (comparison) {
                D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
                dsv.Format = DXGI_FORMAT_D32_FLOAT;
                dsv.ViewDimension = array ? D3D12_DSV_DIMENSION_TEXTURE2DARRAY : D3D12_DSV_DIMENSION_TEXTURE2D;
                if (array) dsv.Texture2DArray = {0, slice, 1};
                device->CreateDepthStencilView(image.Get(), &dsv, attachment);
            } else if (cube) {
                D3D12_RENDER_TARGET_VIEW_DESC face{};
                face.Format = DXGI_FORMAT_R32_FLOAT;
                face.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                face.Texture2DArray = {0, slice, 1, 0};
                device->CreateRenderTargetView(image.Get(), &face, attachment);
            } else if (volume) {
                D3D12_RENDER_TARGET_VIEW_DESC view{};
                view.Format = format;
                view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                view.Texture3D = {0, volume_sample ? slice : 0, volume_sample ? 1u : 2u};
                device->CreateRenderTargetView(image.Get(), &view, attachment);
            } else {
                device->CreateRenderTargetView(image.Get(), nullptr, attachment);
            }
            if (store) {
                const float clear[]{17, wide ? 1.f : 29.f, 43, 71};
                list->ClearRenderTargetView(attachment, clear, 0, nullptr);
                continue;
            }
            for (LONG y = 0; y < (line ? 1 : 2); ++y) {
                for (LONG x = 0; x < 2; ++x) {
                    const D3D12_RECT rect{x, y, x + 1, y + 1};
                    if (comparison) {
                        list->ClearDepthStencilView(attachment, D3D12_CLEAR_FLAG_DEPTH, array && slice ? 1.f : float(x + y) * 0.5f, 0, 1, &rect);
                    } else {
                        const float value[]{cube ? float(10 * (slice + 1) + x + 2 * y) : float(2 * (x + y) + (volume_sample ? 8 * slice : 0)), 0, 0, 0};
                        list->ClearRenderTargetView(attachment, value, 1, &rect);
                    }
                }
            }
            if (cube_mip) {
                attachment.ptr += device->GetDescriptorHandleIncrementSize(heap.Type);
                D3D12_RENDER_TARGET_VIEW_DESC face{};
                face.Format = format;
                face.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                face.Texture2DArray = {1, slice, 1, 0};
                device->CreateRenderTargetView(image.Get(), &face, attachment);
                const float value[]{float(70 + slice), 0, 0, 0};
                list->ClearRenderTargetView(attachment, value, 0, nullptr);
            }
        }
        if ((mipped || array) && !comparison && !cube) {
            attachment.ptr += device->GetDescriptorHandleIncrementSize(heap.Type);
            D3D12_RENDER_TARGET_VIEW_DESC mip{};
            mip.Format = DXGI_FORMAT_R32_FLOAT;
            mip.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            mip.Texture2D.MipSlice = 1;
            if (array) {
                mip.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                mip.Texture2DArray = {0, 1, 1, 0};
            }
            device->CreateRenderTargetView(image.Get(), &mip, attachment);
            const float value[]{9, 0, 0, 0};
            list->ClearRenderTargetView(attachment, value, 0, nullptr);
            if (array_mip) {
                for (UINT slice = 0; slice < 2; ++slice) {
                    attachment.ptr += device->GetDescriptorHandleIncrementSize(heap.Type);
                    mip.Texture2DArray = {1, slice, 1, 0};
                    device->CreateRenderTargetView(image.Get(), &mip, attachment);
                    const float color[]{13.f + 4.f * slice, 0, 0, 0};
                    list->ClearRenderTargetView(attachment, color, 0, nullptr);
                }
            }
        }
        transition(list, image.Get(), state, uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        heap.NumDescriptors = indexed ? 2 : 1;
        check(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&srv)), "sample SRV heap");
        auto slot = srv->GetCPUDescriptorHandleForHeapStart();
        if (indexed) {
            D3D12_SHADER_RESOURCE_VIEW_DESC one{};
            one.Format = DXGI_FORMAT_R32_FLOAT;
            one.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            one.Texture2D.MipLevels = mipped ? 2 : 1;
            if (line) {
                one.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                one.Texture1D = {0, 1, 0};
            } else if (volume_sample) {
                one.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                one.Texture3D = {0, 1, 0};
            }
            if (cube) {
                one.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                one.TextureCube = {0, cube_mip ? 2u : 1u, 0};
            }
            one.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(5, 5, 5, 5);
            if (shader.rfind("sample_heap_resinfo_", 0) == 0) {
                heap_first = target_image(device, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE,
                                          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, 1, 1);
                one.Texture2D.MipLevels = 1;
                device->CreateShaderResourceView(heap_first.Get(), &one, slot);
            } else {
                device->CreateShaderResourceView(image.Get(), &one, slot);
            }
            slot.ptr += device->GetDescriptorHandleIncrementSize(heap.Type);
        }
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_FLOAT;
        view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        view.Texture2D.MipLevels = mipped ? 2 : 1;
        if (array) {
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            view.Texture2DArray = {0, mipped ? 2u : 1u, 0, 2, 0, 0};
        }
        if (line) {
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            view.Texture1D = {0, 1, 0};
        } else if (volume_sample) {
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            view.Texture3D = {0, 1, 0};
        }
        if (cube) {
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            view.TextureCube = {0, cube_mip ? 2u : 1u, 0};
        }
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (uav) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC storage{};
            storage.Format = format;
            storage.ViewDimension = volume ? D3D12_UAV_DIMENSION_TEXTURE3D : D3D12_UAV_DIMENSION_TEXTURE2D;
            if (volume) storage.Texture3D = {0, 0, 2};
            device->CreateUnorderedAccessView(image.Get(), nullptr, &storage, slot);
        } else {
            device->CreateShaderResourceView(image.Get(), &view, slot);
        }
        if (sampler_heap) {
            heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            heap.NumDescriptors = 2;
            check(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&samplers)), "sample heap");
            auto handle = samplers->GetCPUDescriptorHandleForHeapStart();
            for (UINT i = 0; i < 2; ++i) {
                D3D12_SAMPLER_DESC desc{};
                desc.Filter = (i == 1) != clipped ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
                desc.AddressU = desc.AddressV = desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
                desc.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
                desc.MaxAnisotropy = 1;
                desc.MaxLOD = 12;
                device->CreateSampler(&desc, handle);
                handle.ptr += device->GetDescriptorHandleIncrementSize(heap.Type);
            }
        }
        ID3D12DescriptorHeap* heaps[]{srv.Get(), samplers.Get()};
        list->SetDescriptorHeaps(sampler_heap ? 2 : 1, heaps);

    }
};

// Draw the named translated shader with full or clipped scissor coverage, then
// save its uint pixels under a name derived from the shader and coverage mode.
// The oversized triangle covers scissor helper lanes, so their position inputs
// remain defined while the clear color identifies pixels outside the scissor.
static void draw(Context& ctx, const std::string& shader, bool clipped, UINT targets = 1) {
    auto device = ctx.device.Get();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rd{};
    rd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    D3D12_ROOT_PARAMETER1 params[2]{};
    auto& srv = params[0];
    const bool packed_position = shader == "snorm_position" || shader == "unorm_position";
    const bool rooted_position = shader == "rooted_raw_position";
    const bool vertex_condition = shader == "first_vertex" || shader == "arms_vertex" || shader == "select_vertex" || shader == "mask_logic_vertex" || shader == "xor_vertex" || shader == "complement_vertex" || shader == "unskipped_vertex"
                               || shader == "uniform_compare_vertex" || shader == "reciprocal_vertex" || shader == "offset_vertex" || shader == "arm_scalar_vertex";
    const bool raw_position = packed_position || rooted_position || vertex_condition
                           || shader == "raw_position" || shader == "mask_raw_position";
    const bool packed_srv = shader.rfind("raw_rgb10a2", 0) == 0 || shader.rfind("raw_unorm8", 0) == 0
                         || shader.rfind("raw_unorm16", 0) == 0 || shader.rfind("raw_snorm16", 0) == 0 || shader == "raw_rgba8" || shader == "raw_rgba16";
    const bool count_srv = shader == "raw_count";
    const bool conditional_load = shader == "conditional_load" || shader.rfind("conditional_word_", 0) == 0;
    const bool range_election = shader.rfind("wave_range_", 0) == 0;
    const bool has_srv = range_election || shader.rfind("uniform_buffer_", 0) == 0 || count_srv || packed_srv || shader == "guarded_raw" || shader == "guarded_scalar_raw" || shader == "guarded_scalar_struct" || shader == "first_buffer" || shader == "raw_table" || shader == "table_constants";
    const bool rooted_geometry = shader == "rooted_geometry";
    const bool geometry = shader == "triangle_geometry" || shader == "reference_geometry" || rooted_geometry;
    D3D12_DESCRIPTOR_RANGE1 transform_range{D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 37, 4,
                                            D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 2};
    if (geometry) {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {6, 2, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_GEOMETRY;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[1].Constants = {502, 1, 1};
        if (rooted_geometry) {
            params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[0].DescriptorTable = {1, &transform_range};
            params[1].Constants = {51, 7, 1};
        }
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_GEOMETRY;
        rd.Desc_1_1.NumParameters = 2;
        rd.Desc_1_1.pParameters = params;
    }
    D3D12_DESCRIPTOR_RANGE1 count_range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 2, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
    if (has_srv) {
        srv.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        srv.Descriptor = {3, 2, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC};
        srv.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1.NumParameters = 1;
        rd.Desc_1_1.pParameters = params;
        if (count_srv) {
            srv.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            srv.DescriptorTable = {1, &count_range};
        }
        if (shader == "table_constants") {
            rd.Desc_1_1.NumParameters = 2;
            params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            params[1].Constants = {500, 0, 4};
            params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }
    }
    if (shader.rfind("waterfall_lane_cbv_", 0) == 0 || shader.rfind("uniform_cbv_", 0) == 0 || shader == "scalar_cbv" || shader.rfind("counted_cbv", 0) == 0 || shader.rfind("masked_cbv", 0) == 0 || conditional_load || shader == "indexed_cbv") {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {5, 1, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1.NumParameters = 1;
        rd.Desc_1_1.pParameters = params;
    }
    if (conditional_load) {
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[1].Constants = {500, 0, 1};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1.NumParameters = 2;
    }
    const bool conditional_alu = shader.rfind("guarded_discard_", 0) == 0 || shader.rfind("quad_sum_branch_", 0) == 0 || shader.rfind("crossing_nested_", 0) == 0 || shader.rfind("joined_validity_", 0) == 0 || shader.rfind("waterfall_uniform_", 0) == 0 || shader.rfind("shared_backup_", 0) == 0 || shader.rfind("scalar_limits_", 0) == 0 || shader.rfind("crossing_selection_", 0) == 0 || shader.rfind("relative_join_", 0) == 0 || shader.rfind("loop_parent_predicate_", 0) == 0 || shader.rfind("joined_mask_", 0) == 0 || shader.rfind("parent_predicate_", 0) == 0 || shader.rfind("nested_vcc_", 0) == 0 || shader.rfind("vcc_scratch_", 0) == 0 || shader.rfind("backward_diamond_", 0) == 0 || shader.rfind("wave32_scalar_hi", 0) == 0 || shader.rfind("uniform_chain_", 0) == 0 || shader.rfind("guarded_combine_", 0) == 0 || shader == "conditional_alu" || shader == "integer_flags" || shader == "mask_branch" || shader == "difference_branch" || shader.rfind("forward_join_", 0) == 0 ||
                                 shader == "broadcast_branch" || shader == "nested_branch" || shader == "first_uniform" || shader == "first_bytes" || shader == "first_half_median" || shader == "shift_min" || shader == "uniform_accumulate" || shader == "uniform_join" || shader == "same_vcc_arm" || shader.rfind("selected_first_lane_", 0) == 0 || shader.rfind("relative_vote_", 0) == 0 || shader.rfind("quad_sign_", 0) == 0 || shader.rfind("same_first_lane_", 0) == 0 ||
                                 shader == "early_return" || shader == "joined_export" || shader == "kill_branch" || shader == "kill_at_join" || shader == "uniform_loop" || shader.rfind("uniform_subset_kill", 0) == 0 || shader == "covered_subset_kill" || shader == "survivor_branch" ||
                                 shader == "survivor_first" || shader == "survivor_first_alu";
    if (conditional_alu) {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {500, 0, 1};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1 = {1, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    }
    const bool dynamic_sampler = shader == "sample_branch_sampler" || shader == "sample_dynamic_sampler" || shader == "sample_root_sampler";
    const bool sampler_heap = shader.rfind("sample_heap_sampler", 0) == 0 || dynamic_sampler;
    const bool sample_constant = shader.rfind("sample_private_layout_", 0) == 0 || dynamic_sampler || shader == "sample_conditional" || shader == "sample_else" || shader.rfind("sample_array", 0) == 0 ||
                                 shader == "sample_grad" || shader == "sample_grad_half";
    const bool indexed = shader.rfind("sample_heap_cube_", 0) == 0 || shader.rfind("sample_heap_load_", 0) == 0 || shader.rfind("sample_heap_waterfall_lane_", 0) == 0 || shader.rfind("sample_heap_resinfo_", 0) == 0 || shader == "sample_heap" || shader.rfind("sample_heap_nested", 0) == 0 || shader == "sample_heap_texel" || shader == "sample_heap_mip";
    const bool sampled = shader.rfind("sample_", 0) == 0;
    D3D12_STATIC_SAMPLER_DESC sampler{}, private_samplers[2]{};
    D3D12_DESCRIPTOR_RANGE1 range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 1, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
    const bool volume_atomic = shader.rfind("uav_extremum_", 0) == 0 && shader.find("_2_") != std::string::npos;
    const bool texture_update = shader.rfind("uav_wide_", 0) == 0 || shader.rfind("uav_store", 0) == 0 || shader.rfind("uav_atomic_", 0) == 0 || shader.rfind("uav_extremum_", 0) == 0;
    const bool storage_texture = shader == "uav_texel" || texture_update;
    if (storage_texture) {
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {1, &range};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1 = {1, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    }
    if (sampled) {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {1, &range};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        if (shader == "sample_compare_zero" || shader.rfind("sample_array_compare_", 0) == 0) {
            sampler.Filter = D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR;
            sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        }
        sampler.MaxLOD = 12;
        sampler.MaxAnisotropy = 1;
        sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1 = {1, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (shader.rfind("sample_private_layout_", 0) == 0) {
            private_samplers[0] = private_samplers[1] = sampler;
            private_samplers[0].RegisterSpace = private_samplers[1].RegisterSpace = 32765;
            private_samplers[1].ShaderRegister = 1;
            // Recovery sorts literal descriptor words: point precedes linear.
            private_samplers[0].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            rd.Desc_1_1.NumStaticSamplers = 2;
            rd.Desc_1_1.pStaticSamplers = private_samplers;
        }
        if (sampler_heap) {
            rd.Desc_1_1.NumStaticSamplers = 0;
            rd.Desc_1_1.pStaticSamplers = nullptr;
            rd.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        }
        if (sample_constant) {
            params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            params[1].Constants = {500, 0, 1};
            params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            rd.Desc_1_1.NumParameters = 2;
        }
        if (indexed) {
            params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            params[0].Constants = {500, 0, 1};
            rd.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        }
    }
    const bool has_input_layout = shader == "fetched" || shader == "merged_fetched";
    if (has_input_layout) rd.Desc_1_1.Flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    const bool heap_raw = shader == "heap_raw_vertex";
    const bool heap_uint = shader == "heap_uint_vertex";
    const bool heap_texel = shader.rfind("heap_texel_vertex", 0) == 0;
    const bool heap_vertex = heap_raw || heap_uint || shader == "heap_float_vertex" || heap_texel;
    if (heap_vertex) {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {500, 0, 1};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        rd.Desc_1_1 = {1, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED};
    }
    const bool vertex_store = shader == "store_one_vertex" || shader == "store_empty_vertex";
    const bool use_uav = shader == "atomic_mask" || shader.rfind("buffer_extremum_", 0) == 0 || shader.rfind("typed_extremum_", 0) == 0 || vertex_store;
    if (use_uav) {
        range = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 18, 1, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {1, &range};
        params[0].ShaderVisibility = vertex_store ? D3D12_SHADER_VISIBILITY_VERTEX : D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1 = {1, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    }
    const bool typed_store = shader.rfind("typed_store_", 0) == 0;
    const bool typed_read = shader.rfind("typed_read_", 0) == 0 || shader.rfind("remaining_mask_srv_", 0) == 0;
    const bool typed_read_uav = shader.rfind("typed_read_uav_", 0) == 0;
    if (typed_read || typed_store) {
        range = {typed_read_uav || typed_store ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                 1, 3, 2, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {1, &range};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rd.Desc_1_1 = {1, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    }
    if (raw_position) {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[0].Descriptor = {rooted_position ? 11u : 7u, rooted_position ? 5u : 3u,
                                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        rd.Desc_1_1 = {1, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    }
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeVersionedRootSignature(&rd, &blob, nullptr), "serialize root");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                     IID_PPV_ARGS(&root)), "root");
    const char* vertex = shader == "facing" ? "clipping_vertex" : shader.rfind("wqm", 0) == 0 ? "edge_vertex" : "vertex";
    if (shader == "wave_replay_split") vertex = "wave_split_vertex";
    if (shader == "wave_replay_edge" || shader == "half_delta" || shader == "half_rtz" || shader == "half_reset" || shader == "half_consumers") vertex = "wide_vertex";
    if (has_input_layout) vertex = shader == "merged_fetched" ? "merged_vertex" : "fetch_vertex";
    if (shader == "flat_half_p0") vertex = "flat_half_vertex";
    if (shader == "flat_p0") vertex = "flat_vertex";
    if (raw_position) vertex = rooted_position ? "rooted_raw_vertex" : "raw_vertex";
    if (packed_position) vertex = shader == "snorm_position" ? "snorm_vertex" : "unorm_vertex";
    if (vertex_condition) vertex = shader.c_str();
    if (shader == "mask_raw_position") vertex = "mask_raw_vertex";
    if (vertex_store || heap_vertex) vertex = shader.c_str();
    auto vs = read_shader(vertex), ps = read_shader(geometry || raw_position || vertex_store || heap_vertex ? "e64" : shader);
    std::vector<char> gs;
    if (geometry) gs = read_shader(shader);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root.Get();
    D3D12_INPUT_ELEMENT_DESC fetched[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32_UINT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 1, DXGI_FORMAT_R32G32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    };
    if (has_input_layout) pd.InputLayout = {fetched, 3};
    if (geometry) pd.GS = {gs.data(), gs.size()};
    pd.VS = {vs.data(), vs.size()};
    pd.PS = {ps.data(), ps.size()};
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.RasterizerState.FrontCounterClockwise = shader == "facing" && clipped;
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.SampleDesc.Count = 1;
    pd.SampleMask = UINT_MAX;
    pd.NumRenderTargets = targets;
    pd.BlendState.IndependentBlendEnable = targets > 1;
    for (UINT i = 0; i < targets; ++i) {
        pd.RTVFormats[i] = DXGI_FORMAT_R32G32B32A32_UINT;
        // The sparse MRT fixture suppresses target 1.
        pd.BlendState.RenderTarget[i].RenderTargetWriteMask = i == 1 && shader == "sparse"
            ? 0 : D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    if (targets == 0) {
        pd.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        auto& depth = pd.DepthStencilState;
        depth.DepthEnable = depth.StencilEnable = TRUE;
        depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        depth.StencilReadMask = depth.StencilWriteMask = 255;
        depth.FrontFace = depth.BackFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                                           D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
    }
    ComPtr<ID3D12PipelineState> pipeline;
    check(device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pipeline)), "pipeline");
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "allocator");
    check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), pipeline.Get(),
                                   IID_PPV_ARGS(&list)), "list");
    SampleTexture texture;
    if (sampled || storage_texture) texture.bind(device, list.Get(), indexed, sampler_heap, clipped && !dynamic_sampler, shader);
    list->SetGraphicsRootSignature(root.Get());
    if (sample_constant) list->SetGraphicsRoot32BitConstant(1, clipped ? 0 : 1, 0);
    if (conditional_alu || indexed) {
        const UINT value = shader.rfind("forward_join_", 0) == 0
            ? 2 * UINT(shader == "forward_join_high") + UINT(clipped) : UINT(!clipped);
        list->SetGraphicsRoot32BitConstant(0, value, 0);
    }
    else if (sampled || storage_texture) list->SetGraphicsRootDescriptorTable(0, texture.srv->GetGPUDescriptorHandleForHeapStart());
    constexpr UINT row_count = side + 2;
    constexpr UINT row_bytes = row_count * sizeof(UINT);
    ComPtr<ID3D12Resource> rows, row_seed, row_readback;
    ComPtr<ID3D12DescriptorHeap> row_heap;
    if (use_uav) {
        rows = buffer(device, row_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        row_seed = buffer(device, row_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        const std::vector<UINT> seed(row_count, 0xa55aaaaau);
        upload(row_seed.Get(), seed.data(), row_bytes);
        list->CopyResource(rows.Get(), row_seed.Get());
        transition(list.Get(), rows.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        row_readback = buffer(device, row_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                     D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&row_heap)), "atomic UAV heap");
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
        view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        view.Buffer.NumElements = row_count;
        if (shader.rfind("typed_extremum_", 0) == 0) view.Format = DXGI_FORMAT_R32_UINT;
        else view.Buffer.StructureByteStride = sizeof(UINT);
        device->CreateUnorderedAccessView(rows.Get(), nullptr, &view, row_heap->GetCPUDescriptorHandleForHeapStart());
        ID3D12DescriptorHeap* heaps[]{row_heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetGraphicsRootDescriptorTable(0, row_heap->GetGPUDescriptorHandleForHeapStart());
    }
    ComPtr<ID3D12Resource> raw;
    ComPtr<ID3D12DescriptorHeap> vertex_heap;
    VertexTexture vertex_texture;
    if (heap_texel) vertex_texture.bind(device, list.Get(), clipped);
    if (heap_vertex && !heap_texel) {
        float positions[2][16]{
            {-1, 1, 0, 1, .5f, 1, 0, 1, -1, -3, 0, 1, .25f},
            {-1, 1, 0, 1, 3.f, 1, 0, 1, -1, -3, 0, 1, .5f},
        };
        raw = buffer(device, sizeof(positions), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (heap_uint) {
            const UINT indices[2][16]{{0, 24, 0}, {0, 64, 0}};
            upload(raw.Get(), indices, sizeof(indices));
        } else {
            if (heap_raw) {
                for (auto& row : positions)
                    for (UINT v = 0; v < 3; ++v) row[4 * v] -= row[12];
            }
            upload(raw.Get(), positions, sizeof(positions));
        }
        const D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2,
                                             D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        check(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&vertex_heap)), "vertex heap");
        auto slot = vertex_heap->GetCPUDescriptorHandleForHeapStart();
        for (UINT i = 0; i < 2; ++i) {
            D3D12_SHADER_RESOURCE_VIEW_DESC view{};
            view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            view.Format = heap_raw ? DXGI_FORMAT_R32_TYPELESS : heap_uint ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R32G32B32A32_FLOAT;
            const UINT count = heap_raw || heap_uint ? 16 : 4;
            view.Buffer = {count * i, count, 0, heap_raw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE};
            device->CreateShaderResourceView(raw.Get(), &view, slot);
            slot.ptr += device->GetDescriptorHandleIncrementSize(desc.Type);
        }
        ID3D12DescriptorHeap* heaps[]{vertex_heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetGraphicsRoot32BitConstant(0, UINT(!clipped), 0);
    }
    if (raw_position) {
        const float positions[]{-1, 1, 0, 1, clipped ? .5f : 3.f, 1, 0, 1, -1, -3, 0, 1, clipped ? 1.f : 0.f};
        raw = buffer(device, sizeof(positions), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (packed_position) {
            // One packed position per 16-byte guest vertex.
            const bool signed_xy = shader == "snorm_position";
            const UINT packed[]{signed_xy ? 0x7fff8000u : 0xff00ff00u, 0, 0, 0,
                                signed_xy ? 0x7fff7fffu : 0xff00ffffu, 0, 0, 0,
                                signed_xy ? 0x80008000u : 0xff000000u, 0, 0, 0};
            upload(raw.Get(), packed, sizeof(packed));
        } else {
            upload(raw.Get(), positions, sizeof(positions));
        }
        list->SetGraphicsRootShaderResourceView(0, raw->GetGPUVirtualAddress());
    }
    ComPtr<ID3D12DescriptorHeap> transforms;
    if (geometry) {
        const float offset[]{-.5f, .5f};
        raw = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload(raw.Get(), offset, sizeof(offset));
        if (rooted_geometry) {
            D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3,
                                             D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
            check(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&transforms)), "geometry descriptor heap");
            auto handle = transforms->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += 2 * device->GetDescriptorHandleIncrementSize(desc.Type);
            D3D12_CONSTANT_BUFFER_VIEW_DESC view{raw->GetGPUVirtualAddress(), 256};
            device->CreateConstantBufferView(&view, handle);
            ID3D12DescriptorHeap* heaps[]{transforms.Get()};
            list->SetDescriptorHeaps(1, heaps);
            list->SetGraphicsRootDescriptorTable(0, transforms->GetGPUDescriptorHandleForHeapStart());
        } else {
            list->SetGraphicsRootConstantBufferView(0, raw->GetGPUVirtualAddress());
        }
        list->SetGraphicsRoot32BitConstant(1, clipped ? 0x3e800000 : 0x3f000000, 0);
    }
    if (has_srv) {
        const UINT value = clipped ? 0x971413e3u : 0x7ab1e001u;
        raw = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (range_election) {
            UINT records[4][4]{};
            std::ifstream input(shader + ".input", std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(records), sizeof(records)))
                throw std::runtime_error("missing range records for " + shader);
            upload(raw.Get(), records, sizeof(records));
        } else if (packed_srv) {
            const UINT elements[]{0x4ddfb811u, 0x8e1c70d3u, 0x1a0f7c20u, 0xa3218976u};
            upload(raw.Get(), elements, sizeof(elements));
        } else {
            const UINT values[]{value, 0x7243a18bu, value ^ 0xff00ff00u};
            upload(raw.Get(), values, sizeof(values));
        }
        if (count_srv) {
            D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                         D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
            check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&row_heap)), "raw count SRV heap");
            D3D12_SHADER_RESOURCE_VIEW_DESC view{};
            view.Format = DXGI_FORMAT_R32_TYPELESS;
            view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            view.Buffer.NumElements = clipped ? 17 : 49;
            device->CreateShaderResourceView(raw.Get(), &view, row_heap->GetCPUDescriptorHandleForHeapStart());
            ID3D12DescriptorHeap* heaps[]{row_heap.Get()};
            list->SetDescriptorHeaps(1, heaps);
            list->SetGraphicsRootDescriptorTable(0, row_heap->GetGPUDescriptorHandleForHeapStart());
        } else {
            list->SetGraphicsRootShaderResourceView(0, raw->GetGPUVirtualAddress());
        }
        if (shader == "table_constants") {
            const UINT values[]{0x1234, 0x67000, 0x8900000, 0xab000000};
            list->SetGraphicsRoot32BitConstants(1, 4, values, 0);
        }
    }
    if (shader.rfind("waterfall_lane_cbv_", 0) == 0 || shader.rfind("uniform_cbv_", 0) == 0 || shader == "scalar_cbv" || shader.rfind("counted_cbv", 0) == 0 || shader.rfind("masked_cbv", 0) == 0 || conditional_load || shader == "indexed_cbv") {
        std::vector<UINT> values{1, 2, 3, 4, 0xff0022, 8, 34, 0xacab, 0xbedded};
        if (shader == "indexed_cbv") {
            values.resize(16384);
            values.back() = 0x99173a4e;
        }
        const UINT size = UINT(values.size() * sizeof(UINT));
        raw = buffer(device, (size + 255) & ~255u, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload(raw.Get(), values.data(), size);
        list->SetGraphicsRootConstantBufferView(0, raw->GetGPUVirtualAddress());
        if (conditional_load) list->SetGraphicsRoot32BitConstant(1, clipped ? 0 : 1, 0);
    }
    TypedPixelBuffer typed_buffer;
    if (typed_read || typed_store) typed_buffer.bind(device, list.Get(), typed_read_uav || typed_store, typed_store);
    const bool fixed_depth = targets == 0 && shader.rfind("depth_", 0) != 0;
    D3D12_VIEWPORT vp{0, 0, side, side, fixed_depth ? .25f : 0.f, fixed_depth ? .25f : 1.f};
    D3D12_RECT rect = clipped ? D3D12_RECT{3, 3, 11, 11} : D3D12_RECT{0, 0, side, side};
    list->RSSetViewports(1, &vp);
    list->RSSetScissorRects(1, &rect);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    if (targets == 0) {
        draw_depth(ctx, list.Get(), shader + (clipped ? "_clipped" : "_full"));
        return;
    }
    std::vector<ComPtr<ID3D12Resource>> images;
    const UINT readbacks = targets + (texture_update ? (volume_atomic ? 2u : 1u) : 0u);
    auto readback = buffer(device, bytes * readbacks, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, targets, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ComPtr<ID3D12DescriptorHeap> rtv;
    check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv)), "RTV heap");
    auto rt = rtv->GetCPUDescriptorHandleForHeapStart();
    auto handle = rt;
    const auto stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    for (UINT i = 0; i < targets; ++i) {
        images.push_back(target_image(device, DXGI_FORMAT_R32G32B32A32_UINT,
                                      D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET));
        device->CreateRenderTargetView(images.back().Get(), nullptr, handle);
        handle.ptr += stride;
    }
    const float guard[]{17, 29, 43, 71};
    handle = rt;
    for (UINT i = 0; i < targets; ++i) {
        list->ClearRenderTargetView(handle, guard, 0, nullptr);
        handle.ptr += stride;
    }
    list->OMSetRenderTargets(targets, &rt, TRUE, nullptr);
    ComPtr<ID3D12Resource> vertices;
    if (has_input_layout) {
        struct Vertex { float x, y; UINT color; float u, v; };
        const Vertex tri[] = {{-1, -1, 91, 0, -1}, {-1, 3, 19, 0, 3}, {3, -1, 27, 2, -1}};
        vertices = buffer(device, sizeof(tri), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload(vertices.Get(), tri, sizeof(tri));
        D3D12_VERTEX_BUFFER_VIEW view{vertices->GetGPUVirtualAddress(), sizeof(tri), sizeof(Vertex)};
        list->IASetVertexBuffers(0, 1, &view);
    }
    list->DrawInstanced(shader == "wave_replay_split" ? 6 : 3, 1, 0, 0);
    if (texture_update) images.push_back(texture.image);
    if (volume_atomic) images.push_back(texture.image);
    for (UINT i = 0; i < readbacks; ++i) {
        const auto state = i >= targets ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (!(volume_atomic && i > targets))
            transition(list.Get(), images[i].Get(), state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION from{}, to{};
        from.pResource = images[i].Get();
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        to.pResource = readback.Get();
        to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        to.PlacedFootprint = {i * bytes, {images[i]->GetDesc().Format, side, side, 1, pitch}};
        const UINT z = i >= targets ? i - targets : 0;
        D3D12_BOX slice{0, 0, z, side, side, z + 1};
        list->CopyTextureRegion(&to, 0, 0, 0, &from, volume_atomic && i >= targets ? &slice : nullptr);
    }
    if (use_uav) {
        transition(list.Get(), rows.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyResource(row_readback.Get(), rows.Get());
    }
    if (typed_store) {
        row_readback = buffer(device, typed_buffer.data->GetDesc().Width, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        transition(list.Get(), typed_buffer.data.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyResource(row_readback.Get(), typed_buffer.data.Get());
    }
    submit_and_wait(device, ctx.queue.Get(), list.Get());
    if (typed_store) write_buffer(row_readback.Get(), shader + "_uav" + (clipped ? "_clipped" : "_full"), UINT(typed_buffer.data->GetDesc().Width));
    if (use_uav) write_buffer(row_readback.Get(), shader + "_uav" + (clipped ? "_clipped" : "_full"), row_bytes);
    write_buffer(readback.Get(), shader + (clipped ? "_clipped" : "_full"), bytes * readbacks);
}

// Run both register layouts in full and clipped coverage modes. Write adapter
// and guest errors to result.txt, and return nonzero when setup or drawing fails.
int main() {
    FILE* report{};
    if (fopen_s(&report, "result.txt", "wb")) return 2;
    int status = 0;
    try {
        Context ctx(report);
        const auto full_and_clipped = [&](const char* shader) {
            const UINT targets = std::string(shader).rfind("terminal_export_", 0) == 0 ? UINT(shader[16] - '0') :
                                 std::string(shader).rfind("guarded_discard_", 0) == 0 ? 2u : 1u;
            draw(ctx, shader, false, targets);
            draw(ctx, shader, true, targets);
            if (std::string(shader).rfind("loop_complement_", 0) == 0 || std::string(shader).rfind("rotated_copy_", 0) == 0 || std::string(shader).rfind("vector_limits_", 0) == 0 || std::string(shader).rfind("typed_store_", 0) == 0 || std::string(shader).rfind("predicate_loop_", 0) == 0 || std::string(shader).rfind("alias_first_", 0) == 0 || std::string(shader).rfind("sample_array_compare_", 0) == 0 || std::string(shader).rfind("carry_guard_", 0) == 0 || std::string(shader).rfind("rotated_test_", 0) == 0 || std::string(shader).rfind("round_guard_", 0) == 0 || std::string(shader).rfind("uav_wide_", 0) == 0 || std::string(shader).rfind("nested_partial_", 0) == 0 || std::string(shader).rfind("crossing_nested_", 0) == 0 || std::string(shader).rfind("covered_alu_", 0) == 0 || std::string(shader).rfind("strongest_definition_", 0) == 0 || std::string(shader).rfind("alias_guard_", 0) == 0 || std::string(shader).rfind("joined_validity_", 0) == 0 || std::string(shader).rfind("partial_mask_", 0) == 0 || std::string(shader).rfind("sample_load_", 0) == 0 || std::string(shader).rfind("sample_heap_load_", 0) == 0 || std::string(shader).rfind("rotated_mask_", 0) == 0 || std::string(shader).rfind("sdwa_compare_", 0) == 0 || std::string(shader).rfind("carry_chain_", 0) == 0 || std::string(shader).rfind("pair_shift_", 0) == 0 || std::string(shader).rfind("waterfall_lane_", 0) == 0 || std::string(shader).rfind("sample_waterfall_lane_", 0) == 0 || std::string(shader).rfind("sample_heap_waterfall_lane_", 0) == 0 || std::string(shader).rfind("sample_private_layout_", 0) == 0 || std::string(shader).rfind("waterfall_uniform_", 0) == 0 || std::string(shader).rfind("quad_validity_", 0) == 0 || std::string(shader).rfind("accumulated_validity_", 0) == 0 || std::string(shader).rfind("narrow_compare_", 0) == 0 || std::string(shader).rfind("sample_line_", 0) == 0 || std::string(shader).rfind("sample_volume_", 0) == 0 || std::string(shader).rfind("half_convert_", 0) == 0 || std::string(shader).rfind("uniform_cbv_", 0) == 0 || std::string(shader).rfind("loop_uniform_safe_", 0) == 0 || std::string(shader).rfind("unskipped_chain_", 0) == 0 || std::string(shader).rfind("terminal_export_", 0) == 0 || std::string(shader).rfind("masked_cbv_nested_live_", 0) == 0 || std::string(shader).rfind("shared_backup_", 0) == 0 || std::string(shader).rfind("uniform_buffer_", 0) == 0 || std::string(shader).rfind("scalar_limits_", 0) == 0 || std::string(shader).rfind("sample_uniform_", 0) == 0 || std::string(shader).rfind("crossing_selection_", 0) == 0 || std::string(shader).rfind("relative_join_", 0) == 0 || std::string(shader).rfind("masked_cbv_covered_", 0) == 0 || std::string(shader).rfind("loop_parent_predicate_", 0) == 0 || std::string(shader).rfind("joined_mask_", 0) == 0 || std::string(shader).rfind("typed_read_", 0) == 0 || std::string(shader).rfind("uav_extremum_", 0) == 0 || std::string(shader).rfind("parent_predicate_", 0) == 0 || std::string(shader).rfind("sample_heap_resinfo_", 0) == 0 || std::string(shader).rfind("nested_vcc_", 0) == 0 || std::string(shader).rfind("sample_resinfo_", 0) == 0 || std::string(shader).rfind("sample_array_resinfo_", 0) == 0 || std::string(shader).rfind("sample_descriptor_loop_", 0) == 0 || std::string(shader).rfind("vcc_scratch_", 0) == 0 || std::string(shader).rfind("backward_diamond_", 0) == 0 || std::string(shader).rfind("subset_restore_", 0) == 0 || std::string(shader).rfind("typed_extremum_", 0) == 0 || std::string(shader).rfind("buffer_extremum_", 0) == 0 || std::string(shader).rfind("complement_kill_", 0) == 0 || std::string(shader).rfind("narrow_restore_", 0) == 0 || std::string(shader).rfind("aliased_saveexec_", 0) == 0 || std::string(shader).rfind("retiring_loop_", 0) == 0 || std::string(shader).rfind("sample_retiring_loop_", 0) == 0 || std::string(shader).rfind("remaining_mask_", 0) == 0 || std::string(shader).rfind("raster_pack_", 0) == 0 || std::string(shader).rfind("wave32_scalar_hi", 0) == 0 || std::string(shader).rfind("masked_scalar_", 0) == 0 || std::string(shader).rfind("nested_counted_", 0) == 0 || std::string(shader).rfind("shrinking_loop_", 0) == 0 || std::string(shader).rfind("mask_difference_", 0) == 0 || std::string(shader).rfind("unskipped_counter_", 0) == 0 || std::string(shader).rfind("selected_counted_", 0) == 0 || std::string(shader).rfind("uav_atomic_", 0) == 0 || std::string(shader).rfind("guarded_quad_", 0) == 0 || std::string(shader).rfind("guarded_combine_", 0) == 0 || std::string(shader).rfind("heap_texel_vertex", 0) == 0 || std::string(shader).rfind("counted_", 0) == 0 || std::string(shader).rfind("sample_counted_", 0) == 0 || std::string(shader).rfind("mask_select_", 0) == 0 ||
                std::string(shader).rfind("selected_first_lane_", 0) == 0 || std::string(shader).rfind("relative_vote_", 0) == 0 || std::string(shader).rfind("quad_sign_", 0) == 0 || std::string(shader).rfind("same_first_lane_", 0) == 0 || std::string(shader).rfind("uniform_subset_kill_low_", 0) == 0 || std::string(shader).rfind("unskipped_mask_", 0) == 0 || std::string(shader).rfind("guarded_vcc_", 0) == 0 || std::string(shader).rfind("guarded_cmpk", 0) == 0 || std::string(shader).rfind("sample_heap_sampler_nested", 0) == 0 || std::string(shader).rfind("sample_nested_lod", 0) == 0) {
                const auto reference = std::string(shader) + "_reference";
                draw(ctx, reference, false, targets);
                draw(ctx, reference, true, targets);
            }
        };
        for (const char* name : {"quad_sum_branch_0", "quad_sum_branch_1", "scheduled_kill_0_0", "scheduled_kill_0_1",
                                 "scheduled_kill_1_0", "scheduled_kill_1_1", "scheduled_retire_0_0", "scheduled_retire_0_1",
                                 "scheduled_retire_1_0", "scheduled_retire_1_1", "guarded_discard_0_none", "guarded_discard_0_mixed",
                                 "guarded_discard_0_all", "guarded_discard_1_none", "guarded_discard_1_mixed", "guarded_discard_1_all",
                                 "guarded_discard_0_shared", "guarded_discard_1_shared"}) {
            if (GetFileAttributesA((std::string(name) + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES) {
                full_and_clipped(name);
                full_and_clipped((std::string(name) + "_reference").c_str());
            }
        }
        for (const char* kind : {"buffer", "image", "or", "indexed", "clamped"})
        for (const char* variant : {"near", "far", "bounded", "center", "lower", "upper"}) {
            const auto name = std::string("wave_range_") + kind + "_" + variant;
            if (GetFileAttributesA((name + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES)
                full_and_clipped(name.c_str());
        }
        for (const char* shader : {"wave_replay_full", "wave_replay_edge", "wave_replay_split", "copy", "inplace", "half_delta", "half_rtz", "half_reset", "half_consumers", "smooth", "flat", "half", "position", "light_loop"}) {
            if (GetFileAttributesA((std::string(shader) + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES)
                full_and_clipped(shader);
        }
        for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"}) {
            for (const char* lane : {"0", "1", "2", "3"}) {
                const auto name = std::string("guarded_quad_") + lane + "_" + narrow + "_" + empty;
                if (GetFileAttributesA((name + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES)
                    full_and_clipped(name.c_str());
            }
            for (const char* op : {"and", "or", "xor", "andn", "select", "notor"})
                for (const char* first : {"0", "1"}) for (const char* second : {"0", "1"})
                    for (const char* lane : {"0", "1"}) {
                        const auto name = std::string("guarded_combine_") + op + "_" + first + "_" + second + "_" + narrow + "_" + empty + "_" + lane;
                        if (GetFileAttributesA((name + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES)
                            full_and_clipped(name.c_str());
                    }
        }
        for (const char* shader : {"heap_texel_vertex", "heap_texel_vertex_mip", "heap_texel_vertex_sparse", "heap_texel_vertex_sparse_mip", "heap_texel_vertex_guarded", "heap_texel_vertex_guarded_nested", "heap_texel_vertex_guarded_deferred", "heap_texel_vertex_guarded_nested_deferred", "heap_texel_vertex_shared", "heap_texel_vertex_guarded_flat"}) {
            if (GetFileAttributesA((std::string(shader) + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES)
                full_and_clipped(shader);
        }
        if (GetFileAttributesA("sample_zero.cso") != INVALID_FILE_ATTRIBUTES) {
            for (UINT array : {0u, 1u}) for (UINT mip : {0u, 1u}) {
                for (UINT mask : {1u, 3u, 4u, 8u, 9u, 11u, 15u}) {
                    const bool allowed = array ? (mask == 4 || mask == 15 || mask == 9 || mask == 8)
                                               : (mask == 1 || mask == 3 || mask == 8 || mask == 11);
                    if (allowed) full_and_clipped((std::string(array ? "sample_array_resinfo_" : "sample_resinfo_") + std::to_string(mask) + "_" + std::to_string(mip) + "_0_full").c_str());
                }
                for (const char* mode : {"odd", "empty"})
                    full_and_clipped((std::string(array ? "sample_array_resinfo_15_" : "sample_resinfo_11_") + std::to_string(mip) + (*mode == 'e' ? "_1_" : "_0_") + mode).c_str());
            }
            for (const char* mask : {"3", "8", "11"}) for (const char* mode : {"full", "odd", "empty"})
                full_and_clipped((std::string("sample_heap_resinfo_") + mask + "_0_" + (*mode == 'e' ? "1_" : "0_") + mode).c_str());
            for (const char* source : {"sample_load_", "sample_heap_load_"})
                for (const char* kind : {"line", "volume"}) for (const char* narrow : {"0", "1"})
                    for (const char* mode : {"full", "odd", "empty"})
                        full_and_clipped((std::string(source) + kind + "_" + narrow + "_" + mode).c_str());
            for (const char* kind : {"line", "volume"}) for (const char* narrow : {"0", "1"})
                for (const char* mode : {"full", "odd", "empty"})
                    full_and_clipped((std::string("sample_") + kind + "_" + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                full_and_clipped((std::string("sample_waterfall_lane_sample_") + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                full_and_clipped((std::string("sample_heap_waterfall_lane_heap_") + narrow + "_" + mode).c_str());
            full_and_clipped("sample_retiring_loop_0_3");
            full_and_clipped("sample_retiring_loop_1_3");
            for (const char* shader : {"sample_descriptor_retirement_0", "sample_descriptor_retirement_1"}) {
                full_and_clipped(shader);
                full_and_clipped((std::string(shader) + "_reference").c_str());
            }
            full_and_clipped("sample_private_layout_0");
            full_and_clipped("sample_private_layout_1");
            full_and_clipped("sample_descriptor_loop_0");
            full_and_clipped("sample_descriptor_loop_1");
            for (const char* kind : {"lz", "l", "d", "implicit", "mix", "survivor_lz"})
                full_and_clipped((std::string("sample_counted_") + kind + "_vcc").c_str());
            for (const char* kind : {"lz", "l", "d", "implicit", "mix", "survivor_mix", "survivor_lz"}) {
                full_and_clipped((std::string("sample_counted_") + kind + "_full").c_str());
                if (std::string(kind) != "implicit" && std::string(kind) != "mix" && std::string(kind).rfind("survivor_", 0) != 0)
                    for (const char* coverage : {"covered", "plain"})
                        full_and_clipped((std::string("sample_counted_") + kind + "_" + coverage).c_str());
            }
            full_and_clipped("sample_zero");
            full_and_clipped("sample_auto");
            full_and_clipped("sample_compare_zero");
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                for (const char* nsa : {"0", "1"})
                    full_and_clipped((std::string("sample_array_compare_") + narrow + "_" + mode + "_" + nsa).c_str());
            full_and_clipped("sample_masked");
            full_and_clipped("sample_masked_empty");
            for (const char* narrow : {"0", "1"})
                full_and_clipped((std::string("sample_heap_waterfall_lane_heapimplicit_") + narrow + "_joined").c_str());
            full_and_clipped("sample_masked_texel");
            full_and_clipped("sample_masked_texel_empty");
            full_and_clipped("sample_masked_compare");
            full_and_clipped("sample_masked_compare_empty");
            full_and_clipped("sample_bias");
            full_and_clipped("sample_bias_zero");
            full_and_clipped("sample_lod");
            full_and_clipped("sample_conditional");
            full_and_clipped("sample_else");
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"}) {
                full_and_clipped((std::string("sample_waterfall_lane_implicit_") + narrow + "_" + mode).c_str());
                full_and_clipped((std::string("sample_heap_waterfall_lane_heapimplicit_") + narrow + "_" + mode).c_str());
            }
            for (const char* narrow : {"0", "1"}) for (const char* half : {"0", "1"})
                for (const char* mode : {"full", "odd", "empty"})
                    full_and_clipped((std::string("sample_uniform_") + narrow + "_" + half + "_" + mode).c_str());
            full_and_clipped("sample_cube");
            full_and_clipped("sample_cube_guard");
            full_and_clipped("sample_cube_lod");
            for (const char* narrow : {"0", "1"}) {
                const auto name = std::string("sample_grad_cl_") + narrow;
                full_and_clipped(name.c_str());
                full_and_clipped((name + "_reference").c_str());
            }
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"0", "1", "lod", "grad", "grad_cl"}) {
                const auto name = std::string("sample_heap_cube_") + narrow + "_" + mode;
                full_and_clipped(name.c_str());
                full_and_clipped((name + "_reference").c_str());
            }
            for (const char* shader : {"sample_nested_lod"})
                full_and_clipped(shader);
            full_and_clipped("sample_nested_cmpx");
            full_and_clipped("sample_nested_save");
            full_and_clipped("sample_nested_shared");
            full_and_clipped("sample_nested_grad");
            full_and_clipped("sample_nested_grad_shared");
            full_and_clipped("sample_heap_nested");
            full_and_clipped("sample_heap_nested_load");
            full_and_clipped("sample_array");
            full_and_clipped("sample_array_texel");
            full_and_clipped("sample_array_texel_mip_half");
            full_and_clipped("sample_grad");
            full_and_clipped("sample_grad_half");
            full_and_clipped("sample_array_grad");
            full_and_clipped("sample_heap");
            full_and_clipped("sample_heap_texel");
            full_and_clipped("sample_heap_mip");
            full_and_clipped("sample_offset");
            full_and_clipped("sample_half");
            full_and_clipped("sample_nsa");
            full_and_clipped("sample_gather");
            full_and_clipped("sample_guarded_gather");
            full_and_clipped("sample_guarded_gather_empty");
            full_and_clipped("sample_texel");
            full_and_clipped("sample_texel_mip");
            full_and_clipped("sample_texel_half");
        }
        if (GetFileAttributesA("sample_heap_sampler.cso") != INVALID_FILE_ATTRIBUTES) {
            for (const char* shader : {"sample_heap_sampler", "sample_heap_sampler_counter_0", "sample_heap_sampler_counter_1",
                                       "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler",
                                       "sample_heap_sampler_nested", "sample_heap_sampler_nested_load", "sample_heap_sampler_nested_grad"})
                full_and_clipped(shader);
        }
        if (GetFileAttributesA("raw_table.cso") != INVALID_FILE_ATTRIBUTES) {
            for (const char* mode : {"full", "mask", "empty", "bounded", "primitive"}) for (const char* narrow : {"0", "1"}) {
                const auto name = std::string("uav_atomic_") + mode + "_" + narrow;
                full_and_clipped(name.c_str());
            }
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("masked_cbv_nested_live_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                full_and_clipped((std::string("uniform_buffer_") + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                full_and_clipped((std::string("uniform_cbv_") + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "empty", "twice", "join"})
                full_and_clipped((std::string("masked_cbv_covered_") + narrow + "_" + mode).c_str());
            for (const char* shader : {"bytes_and_product", "packed_byte", "word_coords", "scaled_words", "snorm_position", "unorm_position", "mask_raw_position", "first_vertex", "arms_vertex", "select_vertex", "mask_logic_vertex", "xor_vertex", "complement_vertex", "unskipped_vertex", "uniform_compare_vertex", "reciprocal_vertex", "offset_vertex", "arm_scalar_vertex", "raw_position", "rooted_raw_position", "heap_raw_vertex", "heap_float_vertex", "heap_uint_vertex", "raw_rgb10a2", "raw_rgb10a2_reference", "raw_snorm16", "raw_snorm16_reference", "raw_unorm16", "raw_unorm16_reference", "raw_unorm8", "raw_unorm8_reference", "raw_rgba8", "raw_rgba16", "raw_table", "raw_count", "guarded_raw", "guarded_scalar_raw", "guarded_scalar_struct", "first_buffer", "uav_texel", "uav_store", "uav_store_mask", "uav_store_nsa", "mask_cascade", "mask_cascade_vcc", "nested_lane_masks", "uniform_accumulate", "uniform_join", "same_vcc_arm", "masked_compare_alu", "xor_pixel", "bit_count", "shift_min", "table_constants", "atomic_mask", "store_one_vertex", "store_empty_vertex", "scalar_cbv", "masked_cbv", "masked_cbv_empty", "masked_cbv_arms", "masked_cbv_kill", "masked_cbv_kill_empty", "masked_cbv_kill_twice", "indexed_cbv", "interleaved", "interleaved_reference", "facing", "fetched", "merged_fetched"}) {
                full_and_clipped(shader);
            }
        }
        if (GetFileAttributesA("triangle_geometry.cso") != INVALID_FILE_ATTRIBUTES) {
            full_and_clipped("triangle_geometry");
            full_and_clipped("rooted_geometry");
            full_and_clipped("reference_geometry");
        }
        if (GetFileAttributesA("conditional_alu.cso") != INVALID_FILE_ATTRIBUTES) {
            full_and_clipped("conditional_alu");
            full_and_clipped("mask_branch");
            full_and_clipped("difference_branch");
            full_and_clipped("forward_join_low");
            full_and_clipped("forward_join_high");
            full_and_clipped("quad_range_32");
            full_and_clipped("quad_range_64");
            full_and_clipped("quad_range_32_reference");
            full_and_clipped("quad_range_64_reference");
            full_and_clipped("quad_range_reference");
            full_and_clipped("swizzle");
            full_and_clipped("swizzle_selected");
            full_and_clipped("swizzle_reference");
            full_and_clipped("mask_else");
            full_and_clipped("mask_scalar");
            full_and_clipped("mask_scalar_empty");
            full_and_clipped("mask_else_skip");
            full_and_clipped("save_mask32");
            full_and_clipped("save_mask64");
            full_and_clipped("invert_mask32");
            full_and_clipped("invert_mask64");
            full_and_clipped("difference_mask32");
            full_and_clipped("difference_mask64");
            full_and_clipped("broadcast_branch");
            full_and_clipped("first_uniform");
            full_and_clipped("first_bytes");
            full_and_clipped("first_half_median");
            full_and_clipped("early_return");
            full_and_clipped("joined_export");
            full_and_clipped("nested_branch");
            full_and_clipped("conditional_load");
        }
        for (const char* narrow : {"0", "1"}) for (const char* mode : {"guarded", "masked", "both", "wqm", "reuse"}) {
            const auto name = std::string("conditional_word_") + narrow + "_" + mode;
            if (GetFileAttributesA((name + ".cso").c_str()) != INVALID_FILE_ATTRIBUTES) {
                full_and_clipped(name.c_str());
                full_and_clipped((name + "_reference").c_str());
            }
        }
        if (GetFileAttributesA("alias_guard_0_quad.cso") != INVALID_FILE_ATTRIBUTES) {
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"quad", "odd", "empty"})
                for (const char* family : {"alias_guard_", "alias_first_"})
                    full_and_clipped((std::string(family) + narrow + "_" + mode).c_str());
        }
        if (GetFileAttributesA("kill32.cso") != INVALID_FILE_ATTRIBUTES) {
            draw(ctx, "scratch_registers", false);
            draw(ctx, "arithmetic", false);
            draw(ctx, "bitfields", false);
            draw(ctx, "ternary_int", false);
            draw(ctx, "flat_p0", false);
            draw(ctx, "flat_half_p0", false);
            draw(ctx, "e64", false);
            draw(ctx, "predicate", false);
            draw(ctx, "kill32", false);
            draw(ctx, "kill64", false);
            draw(ctx, "kill_saved32", false);
            draw(ctx, "kill_saved64", false);
            draw(ctx, "kill_lt", false);
            draw(ctx, "kill_pair", false);
            draw(ctx, "kill_nan", false);
            full_and_clipped("kill_twice");
            full_and_clipped("kill_branch");
            full_and_clipped("kill_at_join");
            full_and_clipped("survivor_branch");
            full_and_clipped("kill_cold_return");
            full_and_clipped("integer_flags");
            full_and_clipped("survivor_saved");
            full_and_clipped("survivor_execz");
            full_and_clipped("survivor_wait");
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                for (const char* kind : {"aliased_saveexec_", "narrow_restore_", "complement_kill_"})
                    full_and_clipped((std::string(kind) + narrow + "_" + empty).c_str());
            full_and_clipped("survivor_vcc");
            full_and_clipped("subset_kill");
            full_and_clipped("uniform_subset_kill");
            full_and_clipped("uniform_subset_kill_low_0");
            full_and_clipped("uniform_subset_kill_low_1");
            full_and_clipped("same_first_lane_0");
            full_and_clipped("same_first_lane_1");
            full_and_clipped("quad_sign_survivors_0_3");
            full_and_clipped("quad_sign_survivors_1_3");
            full_and_clipped("selected_first_lane_0");
            full_and_clipped("selected_first_lane_1");
            for (const char* narrow : {"0", "1"}) for (const char* equal : {"0", "1"})
                full_and_clipped((std::string("relative_vote_") + narrow + "_" + equal).c_str());
            for (const char* narrow : {"0", "1"}) for (unsigned input = 0; input < 8; ++input)
                full_and_clipped((std::string("quad_sign_") + narrow + "_" + std::to_string(input)).c_str());
            full_and_clipped("covered_subset_kill");
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "mask", "empty"})
                for (const char* nsa : {"0", "1"})
                    full_and_clipped((std::string("uav_wide_") + narrow + "_" + mode + "_" + nsa).c_str());
            for (const char* op : {"smin", "umin", "smax", "umax", "or"}) for (const char* dim : {"1", "2"})
                for (const char* mode : {"full", "mask", "empty"}) {
                    const bool narrow = *mode == 'e' || std::string(op).find("max") != std::string::npos;
                    const bool nsa = *dim == '2' && *mode == 'm';
                    full_and_clipped((std::string("uav_extremum_") + op + "_" + dim + (narrow ? "_1_" : "_0_") + mode + (nsa ? "_1" : "_0")).c_str());
                }
            for (const char* kind : {"srv", "uav"}) for (const char* channels : {"1", "2", "3", "4"})
                for (const char* mode : {"full", "odd", "empty", "zero", "zeroodd", "zeroempty"}) {
                    const bool narrow = *kind == 'u' || std::string(mode).find("empty") != std::string::npos;
                    full_and_clipped((std::string("typed_read_") + kind + "_" + channels + (narrow ? "_1_" : "_0_") + mode).c_str());
                }
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("shared_backup_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* sgpr : {"0", "1"})
                for (const char* kind : {"add", "sub"}) for (const char* bias : {"0", "24", "56"})
                    for (const char* mode : {"full", "odd", "empty"})
                        full_and_clipped((std::string("carry_chain_") + narrow + "_" + sgpr + "_" + kind + "_" + bias + "_" + mode).c_str());
            for (const char* bias : {"0", "24", "56"})
                full_and_clipped((std::string("carry_chain_1_1_add_") + bias + "_full_hi").c_str());
            for (const char* op : {"left", "right", "arith"}) for (const char* narrow : {"0", "1"})
                for (const char* bias : {"0", "24", "56", "64"}) for (const char* mode : {"full", "odd", "empty"})
                    full_and_clipped((std::string("pair_shift_") + op + "_" + narrow + "_" + bias + "_" + mode).c_str());
            for (const char* kind : {"numeric", "cbv", "reset"}) for (const char* narrow : {"0", "1"})
                for (const char* mode : {"full", "odd", "empty"})
                    full_and_clipped((std::string("waterfall_lane_") + kind + "_" + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* scalar : {"0", "1"})
                full_and_clipped((std::string("waterfall_uniform_") + narrow + "_" + scalar).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* family : {"quad_validity_", "accumulated_validity_"})
                full_and_clipped((std::string(family) + narrow).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* half : {"0", "1"})
                full_and_clipped((std::string("joined_validity_") + narrow + "_" + half).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* kind : {"sgpr", "vcc", "compact"})
                full_and_clipped((std::string("carry_guard_") + narrow + "_" + kind).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                for (const char* family : {"rotated_test_", "rotated_test_select_", "rotated_test_scratch_", "rotated_test_select_scratch_", "rotated_test_covered_", "rotated_test_driver_off_", "rotated_test_driver_on_"})
                    full_and_clipped((std::string(family) + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"odd", "quad", "empty"})
                full_and_clipped((std::string("round_guard_") + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* family : {"nested_partial_", "strongest_definition_", "covered_alu_", "covered_alu_kill_", "crossing_nested_"})
                full_and_clipped((std::string(family) + narrow).c_str());
            for (const char* narrow : {"0", "1"})
                full_and_clipped((std::string("partial_mask_") + narrow).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* leading : {"0", "1"})
                full_and_clipped((std::string("rotated_mask_") + narrow + "_" + leading).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* kind : {"byte", "saved", "select", "signed", "arms"})
                for (const char* mode : {"full", "odd", "empty"})
                    full_and_clipped((std::string("sdwa_compare_") + narrow + "_" + kind + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* kind : {"half", "saved", "select", "pair"})
                full_and_clipped((std::string("narrow_compare_") + narrow + "_" + kind).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"low", "move", "pack"})
                for (const char* value : {"1069547520", "3223322624", "864026624", "1199562752"})
                    full_and_clipped((std::string("half_convert_") + narrow + "_" + mode + "_" + value).c_str());
            for (const char* narrow : {"0", "1"})
                full_and_clipped((std::string("loop_uniform_safe_") + narrow).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "first_empty", "second_empty"})
                full_and_clipped((std::string("unskipped_chain_") + narrow + "_" + mode).c_str());
            for (const char* targets : {"1", "3"}) for (const char* narrow : {"0", "1"})
                for (const char* expand : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                    full_and_clipped((std::string("terminal_export_") + targets + "_" + narrow + "_" + expand + "_" + mode).c_str());
            for (const char* op : {"imin", "umin", "imax", "umax"}) for (const char* limit : {"0", "2147483648"})
                full_and_clipped((std::string("scalar_limits_") + op + "_" + limit).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("crossing_selection_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("relative_join_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* vcc : {"0", "1"})
                full_and_clipped((std::string("joined_mask_") + narrow + "_" + vcc).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* shape : {"0_0", "1_0", "0_1"})
                for (const char* rounds : {"1", "3"})
                    full_and_clipped((std::string("loop_parent_predicate_") + narrow + "_" + shape + "_" + rounds).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* rounds : {"1", "3"})
                full_and_clipped((std::string("rotated_copy_") + narrow + "_" + rounds).c_str());
            for (const char* narrow : {"0", "1"})
                full_and_clipped((std::string("loop_complement_") + narrow).c_str());
            full_and_clipped("uniform_loop");
            for (const char* narrow : {"0", "1"}) for (const char* high : {"0", "1"})
                for (const char* after : {"0", "1"})
                    if (*after == '0' || (*narrow == '1' && *high == '1'))
                        full_and_clipped((std::string("vcc_scratch_") + narrow + "_" + high + "_" + after).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* shape : {"0_0", "1_0", "0_1"})
                full_and_clipped((std::string("parent_predicate_") + narrow + "_" + shape).c_str());
            full_and_clipped("nested_vcc_0");
            full_and_clipped("nested_vcc_1");
            full_and_clipped("backward_diamond_0");
            full_and_clipped("backward_diamond_1");
            full_and_clipped("backward_diamond_loop_0");
            full_and_clipped("backward_diamond_loop_1");
            for (const char* narrow : {"0", "1"}) full_and_clipped((std::string("subset_restore_") + narrow).c_str());
            for (const char* op : {"smin", "umin", "smax", "umax"})
                for (const char* narrow : {"0", "1"})
                    full_and_clipped((std::string("buffer_extremum_") + op + "_" + narrow + "_loop").c_str());
            for (const char* op : {"smin", "umin", "smax", "umax"})
                for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty"})
                    for (const char* kind : {"buffer_extremum_", "typed_extremum_"})
                        full_and_clipped((std::string(kind) + op + "_" + narrow + "_" + mode).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* limit : {"0", "1", "3", "8"})
                full_and_clipped((std::string("retiring_loop_") + narrow + "_" + limit).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("remaining_mask_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"})
                full_and_clipped((std::string("remaining_mask_srv_") + narrow).c_str());
            for (const char* mode : {"0", "1", "2", "3"})
                full_and_clipped((std::string("raster_pack_") + mode).c_str());
            full_and_clipped("wave32_scalar_hi");
            for (const char* narrow : {"0", "1"}) for (const char* rounds : {"0", "1", "3"})
                for (const char* guarded : {"0", "1"}) for (const char* empty : {"0", "1"})
                    full_and_clipped((std::string("masked_scalar_") + narrow + "_" + rounds + "_" + guarded + "_" + empty).c_str());
            for (const char* form : {"and", "cmpx", "save", "branch", "split"})
                for (const char* narrow : {"0", "1"}) for (const char* limit : {"0", "1", "3", "7"})
                    full_and_clipped((std::string("shrinking_loop_") + form + "_" + narrow + "_" + limit).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                for (const char* shape : {"2_3", "0_3", "2_0"})
                    full_and_clipped((std::string("nested_counted_") + narrow + "_" + empty + "_" + shape).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("mask_difference_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                full_and_clipped((std::string("unskipped_counter_") + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* empty : {"0", "1"})
                for (const char* rounds : {"0", "1", "3"})
                    full_and_clipped((std::string("selected_counted_") + narrow + "_" + empty + "_" + rounds).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* update : {"0", "1"})
                full_and_clipped((std::string("predicate_loop_") + narrow + "_" + update).c_str());
            for (const char* narrow : {"0", "1"}) for (const char* mode : {"full", "odd", "empty", "zero"})
                full_and_clipped((std::string("typed_store_") + narrow + "_" + mode).c_str());
            for (const char* op : {"max", "mulhi", "median"})
                full_and_clipped((std::string("vector_limits_") + op).c_str());
            for (const char* sense : {"scc0", "scc1"})
                for (const char* coverage : {"full", "covered", "plain"})
                    for (const char* rounds : {"0", "1", "3"})
                        full_and_clipped((std::string("counted_") + sense + "_" + coverage + "_" + rounds).c_str());
            full_and_clipped("counted_cbv_full");
            full_and_clipped("counted_cbv_vcc");
            full_and_clipped("counted_cbv_covered");
            full_and_clipped("counted_cbv_plain");
            full_and_clipped("guarded_first_lane");
            full_and_clipped("guarded_scalar");
            for (const char* narrow : {"0", "1"})
                for (const char* empty : {"0", "1"}) {
                    const auto name = std::string("forward_mask_") + narrow + "_" + empty;
                    full_and_clipped(name.c_str());
                    full_and_clipped((name + "_reference").c_str());
                    const auto chain = std::string("uniform_chain_") + narrow + "_" + empty;
                    full_and_clipped(chain.c_str());
                    full_and_clipped((chain + "_reference").c_str());
                    const auto nested = std::string("uniform_chain_nested_") + narrow + "_" + empty;
                    full_and_clipped(nested.c_str());
                    full_and_clipped((nested + "_reference").c_str());
                    for (const char* kind : {"lane", "quad"}) {
                        const auto join = std::string("mask_join_") + kind + "_" + narrow + "_" + empty;
                        full_and_clipped(join.c_str());
                        full_and_clipped((join + "_reference").c_str());
                    }
                }
            full_and_clipped("signed_minmax");
            full_and_clipped("guarded_branch");
            full_and_clipped("guarded_branch_skip");
            full_and_clipped("guarded_cmpk");
            full_and_clipped("guarded_cmpk_skip");
            for (const char* shader : {"guarded_join", "guarded_join_skip"}) {
                full_and_clipped(shader);
                full_and_clipped((std::string(shader) + "_reference").c_str());
            }
            for (const char* kind : {"skip", "plain", "wide", "late"})
                for (const char* narrow : {"0", "1"})
                    for (const char* empty : {"0", "1"}) {
                        const auto name = std::string("shared_restore_") + kind + "_" + narrow + "_" + empty;
                        full_and_clipped(name.c_str());
                        full_and_clipped((name + "_reference").c_str());
                    }
            for (const char* taken : {"0", "1"})
                for (const char* narrow : {"0", "1"})
                    for (const char* empty : {"0", "1"})
                        full_and_clipped((std::string("guarded_vcc_") + taken + "_" + narrow + "_" + empty).c_str());
            for (const char* condition : {"0", "1"})
                for (const char* invert : {"0", "1"})
                    for (const char* narrow : {"0", "1"})
                        for (const char* empty : {"0", "1"})
                            full_and_clipped((std::string("mask_select_") + condition + "_" + invert + "_" + narrow + "_" + empty).c_str());
            for (const char* narrow : {"0", "1"})
                for (const char* empty : {"0", "1"})
                    {
                        full_and_clipped((std::string("unskipped_mask_") + narrow + "_" + empty).c_str());
                        full_and_clipped((std::string("unskipped_mask_mixed_") + narrow + "_" + empty).c_str());
                    }
            for (const char* shader : {"nested_guard_cmpx", "nested_guard_save", "nested_guard_cmpx_else",
                                      "nested_guard_save_else", "nested_guard_empty", "nested_guard_save_empty",
                                      "nested_guard_cmpx32", "nested_guard_save_else32", "nested_guard_shared"})
                full_and_clipped(shader);
            full_and_clipped("complement_first_lane");
            full_and_clipped("survivor_intersection");
            full_and_clipped("survivor_first");
            full_and_clipped("survivor_first_alu");
            full_and_clipped("kill_quad");
            full_and_clipped("kill_all");
        }
        if (GetFileAttributesA("wqm64.cso") != INVALID_FILE_ATTRIBUTES) {
            draw(ctx, "wqm32", false);
            draw(ctx, "wqm64", false);
            draw(ctx, "wqm_selected", false);
        }
        if (GetFileAttributesA("early.cso") != INVALID_FILE_ATTRIBUTES) {
            D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
            check(ctx.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)), "stencil support");
            std::fprintf(report, "stencil_export=%u\n", unsigned(options.PSSpecifiedStencilRefSupported));
            for (const char* shader : {"early", "late", "keep", "depth_export", "depth_stencil", "depth_le", "depth_le_reference",
                                       "depth_ge", "depth_ge_reference", "depth_position", "depth_position_reference"}) {
                if (std::string(shader) == "depth_stencil" && !options.PSSpecifiedStencilRefSupported) continue;
                draw(ctx, shader, false, 0);
                draw(ctx, shader, true, 0);
            }
        }
        if (GetFileAttributesA("sparse.cso") != INVALID_FILE_ATTRIBUTES) {
            draw(ctx, "sparse", false, 3);
            draw(ctx, "sparse", true, 3);
        }
    } catch (const std::exception& e) {
        std::fprintf(report, "error=%s\n", e.what());
        status = 1;
    }
    return std::fclose(report) ? 2 : status;
}
