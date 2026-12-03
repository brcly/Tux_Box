#include "queue_alias_dispatch.h"
#include "queue_alias_draw.h"

ComPtr<ID3D12PipelineState> compute_pipeline(ID3D12Device* device, ComPtr<ID3D12RootSignature>& root,
                                            D3D12_SHADER_BYTECODE bytecode);

// Exercise queue mappings through one placed, swizzled texture and its original CPU view.
void queue_texture_mapping(ID3D12Device* device, UINT* destination, UINT* source, bool read_null) {
    constexpr UINT width = 100, height = 60, pitch = 512, words = 65536 / sizeof(UINT);
    constexpr UINT destination_color = 0xa174031eu, source_color = 0x6914c70fu, drawn = 0x254e673bu;
    constexpr UINT rows_bytes = pitch * height;
    std::fill_n(destination, words, destination_color);
    std::fill_n(source, words, source_color);
    const auto address = reinterpret_cast<UINT64>(destination);
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(0x105);
    ComPtr<ID3D12Resource> texture;
    check(method<Place>(device, device_place)(device, address, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                              IID_PPV_ARGS(&texture)), "place texture before changing its GPU pages");
    D3D12_TEXTURE_COPY_LOCATION image{}, linear{};
    image.pResource = texture.Get();
    image.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    linear.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    linear.PlacedFootprint.Footprint = {desc.Format, width, height, 1, pitch};
    Queue queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
    auto record_copy = [](ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                          const D3D12_TEXTURE_COPY_LOCATION& from) {
        method<frame_abi::Copy>(list, slot_copy_texture)(list, &to, 0, 0, 0, &from, nullptr, 0);
    };
    auto enqueue_copy = [&](Queue& on, const D3D12_TEXTURE_COPY_LOCATION& to, const D3D12_TEXTURE_COPY_LOCATION& from) {
        record_copy(on.list.Get(), to, from);
        on.submit();
    };
    auto finish_copy = [&] {
        queue.finish("copy translated texture after queue mapping");
        queue.reopen();
    };
    auto readback = buffer(device, D3D12_HEAP_TYPE_READBACK, rows_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    // The step a failed read names, so a failure says which read went wrong.
    const char* step = "first read";
    auto verify_read = [&](ID3D12Resource* result, UINT expected, UINT first_pixel) {
        D3D12_RANGE range{0, rows_bytes}, empty{};
        void* mapped{};
        check(result->Map(0, &range, &mapped), "map translated texture readback");
        const auto* pixels = static_cast<const UINT*>(mapped);
        const UINT first = pixels[0];
        bool matches = first == first_pixel;
        UINT wrong = 0, found = first;
        for (UINT y = 0; y < height; ++y) {
            const UINT skip = y == 0 ? 1 : 0;
            const UINT* row = pixels + y * pitch / sizeof(UINT);
            for (const UINT* texel = row + skip; texel != row + width; ++texel) {
                if (*texel == expected) continue;
                if (!wrong++) found = *texel;
            }
        }
        matches = matches && !wrong;
        result->Unmap(0, &empty);
        if (!matches) {
            char message[200];
            std::snprintf(message, sizeof(message),
                          "texture readback used the wrong GPU page at %s: first texel %#x (expected %#x), "
                          "%u other texels differ from %#x, one is %#x",
                          step, first, first_pixel, wrong, expected, found);
            throw std::runtime_error(message);
        }
    };
    auto read = [&](UINT expected) {
        linear.pResource = readback.Get();
        enqueue_copy(queue, linear, image);
        finish_copy();
        verify_read(readback.Get(), expected, expected);
    };
    auto upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, rows_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto write = [&](UINT color) {
        std::vector<UINT> pixels(rows_bytes / sizeof(UINT), color);
        compute_fixture::upload(upload.Get(), pixels.data(), rows_bytes);
        linear.pResource = upload.Get();
        enqueue_copy(queue, image, linear);
        finish_copy();
    };

    read(destination_color);
    const QueueMappingRange one{0, 0, 1};
    auto remap = [&] {
        check(method<CopyQueuePages>(queue.queue.Get(), 29)(queue.queue.Get(), address, 1, &one,
              reinterpret_cast<UINT64>(source), 1, 0), "remap live texture");
    };
    if (read_null) {
        // Tier 2 supports queue copies through a sparse resource, including
        // tiles without backing. Two 32 KiB images fit in this 64 KiB page.
        Queue observer(device, D3D12_COMMAND_LIST_TYPE_COPY);
        ComPtr<ID3D12Resource> later;
        D3D12_TEXTURE_COPY_LOCATION later_image = image;
        linear.pResource = readback.Get();
        auto observer_readback = buffer(device, D3D12_HEAP_TYPE_READBACK, rows_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        auto observer_linear = linear;
        observer_linear.pResource = observer_readback.Get();
        auto observe = [&](const D3D12_TEXTURE_COPY_LOCATION& from, UINT color) {
            enqueue_copy(observer, observer_linear, from);
            observer.finish("read translated texture from an independent queue");
            observer.reopen();
            verify_read(observer_readback.Get(), color, color);
        };
        std::fill_n(source, words, ~source_color);
        step = "a remap behind a queue wait";
        while_mapping_queue_waits(device, queue, [&] {
            remap();
            check(method<Place>(device, device_place)(device, address + 32768, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                      nullptr, IID_PPV_ARGS(&later)), "place texture during queued remap");
            later_image.pResource = later.Get();
            // Its pages still hold the old data on this independent queue.
            observe(later_image, destination_color);
            enqueue_copy(queue, linear, image);
            // The queued read of this same image must not block its independent reader.
            observe(image, destination_color);
            std::fill_n(source, words, source_color);
        });
        finish_copy();
        step = "the read queued behind the remap";
        verify_read(readback.Get(), source_color, source_color);
        step = "the later texture after the remap";
        observe(later_image, source_color);

        // A shader writes through a buffer at the source VA. The following
        // submission reads the translated texture through the destination VA.
        D3D12_RESOURCE_DESC output_desc{};
        output_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        output_desc.Width = 65536;
        output_desc.Height = output_desc.DepthOrArraySize = output_desc.MipLevels = output_desc.SampleDesc.Count = 1;
        output_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        output_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> output;
        check(method<Place>(device, device_place)(device, reinterpret_cast<UINT64>(source), &output_desc,
                  D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&output)), "place shader output at the source VA");
        ComPtr<ID3D12RootSignature> root;
        auto pipeline = compute_pipeline(device, root, {course_dxil, sizeof(course_dxil)});
        auto dispatch_pixel = [&](ID3D12GraphicsCommandList* list, UINT seed) {
            const UINT constants[]{seed, 1}; // write only course row zero, the first physical texel
            method<SetRoot>(list, slot_compute_root)(list, root.Get());
            list->SetPipelineState(pipeline.Get());
            method<SetConstants>(list, slot_root_constants)(list, 0, 2, constants, 0);
            method<SetUav>(list, slot_root_uav)(list, 1, output->GetGPUVirtualAddress());
            list->Dispatch(1, 1, 1);
        };
        // First word produced by the synthetic course shader for seeds 0, 1 and 2.
        constexpr UINT pixel[]{0x200u, 0x201u, 0x002u};
        Queue writer(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        dispatch_pixel(writer.list.Get(), 0);
        while_mapping_queue_waits(device, writer, [&] {
            writer.submit();
            check(method<WaitQueue>(queue.queue.Get(), queue_wait)(queue.queue.Get(), writer.fence.Get(),
                      writer.submitted), "order texture read after the shader wrote its physical page");
            enqueue_copy(queue, linear, image);
        });
        finish_copy();
        step = "a read after a shader wrote the source page";
        verify_read(readback.Get(), source_color, pixel[0]);

        auto handoff = [](ID3D12GraphicsCommandList* list, ID3D12Resource* before, ID3D12Resource* after) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
            barrier.Aliasing = {before, after};
            list->ResourceBarrier(1, &barrier);
        };
        Queue forward(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        dispatch_pixel(forward.list.Get(), 1);
        handoff(forward.list.Get(), output.Get(), texture.Get());
        record_copy(forward.list.Get(), linear, image);
        forward.submit();
        forward.finish("read a shader buffer write through a texture in the same list");
        step = "a buffer-to-texture handoff in one list";
        verify_read(readback.Get(), source_color, pixel[1]);

        Queue reverse(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        const std::vector<UINT> fill(rows_bytes / sizeof(UINT), drawn);
        compute_fixture::upload(upload.Get(), fill.data(), rows_bytes);
        auto from_upload = linear;
        from_upload.pResource = upload.Get();
        record_copy(reverse.list.Get(), image, from_upload);
        handoff(reverse.list.Get(), texture.Get(), output.Get());
        auto probe = buffer(device, D3D12_HEAP_TYPE_READBACK, sizeof(UINT), D3D12_RESOURCE_STATE_COPY_DEST);
        reverse.list->CopyBufferRegion(probe.Get(), 0, output.Get(), 0, sizeof(UINT));
        compute_fixture::transition(reverse.list.Get(), output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dispatch_pixel(reverse.list.Get(), 2);
        reverse.submit();
        reverse.finish("publish a texture before the aliased buffer is read and written");
        D3D12_RANGE first{0, sizeof(UINT)}, empty{};
        void* data{};
        check(probe->Map(0, &first, &data), "map buffer read after texture handoff");
        const UINT via_buffer = *static_cast<const UINT*>(data);
        probe->Unmap(0, &empty);
        if (via_buffer != drawn || source[0] != pixel[2] ||
            std::count(source, source + words, drawn) != width * height - 1 ||
            std::count(source, source + words, source_color) != words - width * height)
            throw std::runtime_error("texture handoff lost the partial buffer write or changed page padding");

        // Re-execute the closed forward list against the texture contents from the reverse pass.
        ID3D12CommandList* replay[]{forward.list.Get()};
        forward.queue->ExecuteCommandLists(1, replay);
        forward.signal();
        forward.finish("replay a recorded buffer/texture handoff");
        step = "a replayed handoff";
        verify_read(readback.Get(), drawn, pixel[1]);

        // The handoff can also be the first command in a second list of one ExecuteCommandLists.
        forward.reopen();
        dispatch_pixel(forward.list.Get(), 0);
        forward.close();
        reverse.reopen();
        handoff(reverse.list.Get(), output.Get(), texture.Get());
        record_copy(reverse.list.Get(), linear, image);
        reverse.close();
        ID3D12CommandList* pair[]{forward.list.Get(), reverse.list.Get()};
        forward.queue->ExecuteCommandLists(2, pair);
        forward.signal();
        forward.finish("order buffer and texture across two lists in one submission");
        step = "a handoff across two lists";
        verify_read(readback.Get(), drawn, pixel[0]);

        queue_alias_dispatch(device, texture.Get(), output.Get(), source);
        queue_alias_draw(device, address, output.Get(), source);
    } else {
        // Tier 1 can publish a remap after the previous texture use retires.
        remap();
        step = "a read after the remap";
        read(source_color);
    }
    void* cpu{};
    D3D12_RANGE first_word{0, sizeof(UINT)}, empty{};
    check(texture->Map(0, &first_word, &cpu), "map CPU view of remapped texture");
    const bool cpu_view_preserved = cpu == destination && destination[0] == destination_color;
    texture->Unmap(0, &empty);
    if (!cpu_view_preserved) throw std::runtime_error("texture Map lost its original CPU address or contents");
    write(drawn);
    if (std::count(source, source + words, drawn) != width * height ||
        std::count(source, source + words, source_color) != words - width * height)
        throw std::runtime_error("remapped texture write did not preserve physical page padding");
    if (read_null) {
        using Clear = HRESULT (WINAPI*)(ID3D12CommandQueue*, UINT64, UINT, UINT);
        check(method<Clear>(queue.queue.Get(), 30)(queue.queue.Get(), address, 1, 0), "clear live texture page");
        step = "a read of the cleared page";
        read(0);
        const std::vector<UINT> before(source, source + words);
        write(0x78b05a32u);
        step = "a read after writing the cleared page";
        read(0);
        if (!std::equal(before.begin(), before.end(), source))
            throw std::runtime_error("write to NULL texture page changed the previous physical page");
    }
    if (std::count(destination, destination + words, destination_color) != words)
        throw std::runtime_error("GPU texture remapping changed the independent CPU destination");
}
