// Rebuild the pipelines a run recorded, so the caches hold them before the
// title asks for them. The provider writes the records (TUXBOX_RECORD_PSOS);
// this guest recreates each one through the same Xbox device a title would use,
// which is what puts it in vkd3d-proton's and the driver's caches.
//
// A record holds the subobject stream the provider handed to the device, the
// bytecode of every stage it names, and the parts of the stream that hold
// addresses: the root signature, the input layout and the stream-output
// declaration. Those addresses mean nothing in another process, so each record
// also says where the field sits and keeps the data a replay rebuilds it from.
#include "frame_cli.h"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <chrono>
#include <cstring>
#include <process.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        char code[16];
        std::snprintf(code, sizeof(code), "0x%08lx", static_cast<unsigned long>(hr));
        throw std::runtime_error(std::string(operation) + " failed: " + code);
    }
}

std::vector<unsigned char> read_bytes(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::string read_text(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

/// The words of one recipe line.
std::vector<std::string> words(const std::string& line) {
    std::vector<std::string> found;
    std::size_t at = 0;
    while (at < line.size()) {
        while (at < line.size() && line[at] == ' ') ++at;
        const std::size_t end = line.find(' ', at);
        if (at < line.size()) found.push_back(line.substr(at, end == std::string::npos ? end : end - at));
        at = end == std::string::npos ? line.size() : end + 1;
    }
    return found;
}

struct Stage {
    std::string file;
    std::size_t offset = 0;
};

struct Recipe {
    bool compute = false;
    UINT node_mask = 0;
    UINT flags = 0;
    std::size_t size = 0;
    std::string shader_file;
    std::string root_file;
    std::vector<Stage> stages;
    bool has_root_at = false;
    std::size_t root_at = 0;
    bool has_layout = false;
    std::size_t layout_at = 0;
    bool has_so = false;
    std::size_t so_at = 0;
};

Recipe parse(const std::string& text) {
    Recipe recipe;
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        const std::vector<std::string> line = words(text.substr(at, end - at));
        at = end + 1;
        if (line.empty()) continue;
        const std::string& key = line[0];
        if (key == "compute") {
            recipe.compute = true;
        } else if (key == "node_mask" && line.size() > 1) {
            recipe.node_mask = static_cast<UINT>(std::stoul(line[1]));
        } else if (key == "flags" && line.size() > 1) {
            recipe.flags = static_cast<UINT>(std::stoul(line[1]));
        } else if (key == "size" && line.size() > 1) {
            recipe.size = static_cast<std::size_t>(std::stoull(line[1]));
        } else if (key == "shader" && line.size() > 1) {
            recipe.shader_file = line[1];
        } else if (key == "root" && line.size() > 1) {
            recipe.root_file = line[1];
        } else if (key == "stage" && line.size() > 3) {
            recipe.stages.push_back({line[3], static_cast<std::size_t>(std::stoull(line[2]))});
        } else if (key == "root_at" && line.size() > 1) {
            recipe.has_root_at = true;
            recipe.root_at = static_cast<std::size_t>(std::stoull(line[1]));
        } else if (key == "layout_at" && line.size() > 1) {
            recipe.has_layout = true;
            recipe.layout_at = static_cast<std::size_t>(std::stoull(line[1]));
        } else if (key == "so_at" && line.size() > 1) {
            recipe.has_so = true;
            recipe.so_at = static_cast<std::size_t>(std::stoull(line[1]));
        }
    }
    return recipe;
}

/// Little-endian fields of `layout.bin` and `so.bin`, in the order the provider
/// writes them: counts first, names as a length and their bytes.
struct Reader {
    const unsigned char* at;
    const unsigned char* end;

    UINT u32() {
        if (end - at < 4) throw std::runtime_error("record ends inside a number");
        UINT value = 0;
        std::memcpy(&value, at, 4);
        at += 4;
        return value;
    }

    unsigned char u8() {
        if (at == end) throw std::runtime_error("record ends inside a byte");
        return *at++;
    }

    std::string name() {
        const UINT length = u32();
        if (end - at < static_cast<std::ptrdiff_t>(length)) throw std::runtime_error("record ends inside a name");
        std::string text(reinterpret_cast<const char*>(at), length);
        at += length;
        return text;
    }
};

/// Everything a replay has to keep alive while the device reads the stream.
struct Rebuilt {
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    std::vector<std::string> element_names;
    std::vector<D3D12_SO_DECLARATION_ENTRY> declarations;
    std::vector<std::string> declaration_names;
    std::vector<UINT> strides;
};

void decode_layout(const std::vector<unsigned char>& bytes, Rebuilt& rebuilt) {
    Reader reader{bytes.data(), bytes.data() + bytes.size()};
    const UINT count = reader.u32();
    rebuilt.elements.resize(count);
    rebuilt.element_names.reserve(count);
    for (UINT i = 0; i < count; ++i) {
        rebuilt.element_names.push_back(reader.name());
        D3D12_INPUT_ELEMENT_DESC& element = rebuilt.elements[i];
        element.SemanticIndex = reader.u32();
        element.Format = static_cast<DXGI_FORMAT>(reader.u32());
        element.InputSlot = reader.u32();
        element.AlignedByteOffset = reader.u32();
        element.InputSlotClass = static_cast<D3D12_INPUT_CLASSIFICATION>(reader.u32());
        element.InstanceDataStepRate = reader.u32();
    }
    for (UINT i = 0; i < count; ++i) rebuilt.elements[i].SemanticName = rebuilt.element_names[i].c_str();
}

void decode_stream_output(const std::vector<unsigned char>& bytes, Rebuilt& rebuilt) {
    Reader reader{bytes.data(), bytes.data() + bytes.size()};
    const UINT count = reader.u32();
    rebuilt.declarations.resize(count);
    rebuilt.declaration_names.reserve(count);
    for (UINT i = 0; i < count; ++i) {
        D3D12_SO_DECLARATION_ENTRY& entry = rebuilt.declarations[i];
        entry.Stream = reader.u32();
        rebuilt.declaration_names.push_back(reader.name());
        entry.SemanticIndex = reader.u32();
        entry.StartComponent = reader.u8();
        entry.ComponentCount = reader.u8();
        entry.OutputSlot = reader.u8();
    }
    for (UINT i = 0; i < count; ++i) rebuilt.declarations[i].SemanticName = rebuilt.declaration_names[i].c_str();
    const UINT strides = reader.u32();
    rebuilt.strides.resize(strides);
    for (UINT i = 0; i < strides; ++i) rebuilt.strides[i] = reader.u32();
}

void write_field(std::vector<unsigned char>& stream, std::size_t offset, const void* value, std::size_t size) {
    if (offset > stream.size() || stream.size() - offset < size)
        throw std::runtime_error("a recipe offset lies outside the stream");
    std::memcpy(stream.data() + offset, value, size);
}

/// The provider creates a pipeline on a thread with this much stack, because the
/// driver's shader parser needs it: one recorded program holds 870 KiB of DXIL,
/// and the default stack overflowed on it, taking the whole replay with it.
constexpr unsigned STACK_BYTES = 64u << 20;

struct Totals {
    UINT compute = 0;
    UINT graphics = 0;
    UINT skipped = 0;
    UINT failed = 0;
    double ms = 0.0;
};

bool present(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

void replay_compute(ID3D12Device2* device, const fs::path& directory, const Recipe& recipe, Totals& totals) {
    // Preparation writes the shader it rebuilt. A record it could not rebuild
    // has none, and replaying the DXIL it was recorded with would fill a cache
    // entry no launch asks for, so it is skipped.
    if (!present(directory / recipe.shader_file)) {
        ++totals.skipped;
        return;
    }
    const std::vector<unsigned char> shader = read_bytes(directory / recipe.shader_file);
    ComPtr<ID3D12RootSignature> root;
    if (!recipe.root_file.empty()) {
        if (!present(directory / recipe.root_file)) {
            ++totals.skipped;
            return;
        }
        const std::vector<unsigned char> bytes = read_bytes(directory / recipe.root_file);
        check(device->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&root)), "root");
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root.Get();
    desc.NodeMask = recipe.node_mask;
    desc.Flags = static_cast<D3D12_PIPELINE_STATE_FLAGS>(recipe.flags);
    desc.CS = {shader.data(), shader.size()};
    ComPtr<ID3D12PipelineState> pipeline;
    const auto start = std::chrono::steady_clock::now();
    // The host API: the recorded shader is translated DXIL and the recorded root
    // is its serialized form, which is what vkd3d-proton compiles and caches.
    const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline));
    totals.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (FAILED(hr) || !pipeline) {
        ++totals.failed;
        return;
    }
    ++totals.compute;
}

void replay_graphics(ID3D12Device2* device, const fs::path& directory, const Recipe& recipe, Totals& totals) {
    std::vector<unsigned char> stream = read_bytes(directory / "stream.bin");
    if (recipe.size != stream.size()) throw std::runtime_error("stream size does not match the recipe");
    for (const Stage& stage : recipe.stages) {
        if (!present(directory / stage.file)) {
            ++totals.skipped;
            return;
        }
    }
    std::vector<std::vector<unsigned char>> code;
    code.reserve(recipe.stages.size());
    for (const Stage& stage : recipe.stages) code.push_back(read_bytes(directory / stage.file));
    // Pointers are written once every buffer is read, so nothing moves under them.
    for (std::size_t i = 0; i < recipe.stages.size(); ++i) {
        D3D12_SHADER_BYTECODE bytecode{};
        bytecode.pShaderBytecode = code[i].data();
        bytecode.BytecodeLength = static_cast<UINT>(code[i].size());
        write_field(stream, recipe.stages[i].offset, &bytecode, sizeof(bytecode));
    }
    ComPtr<ID3D12RootSignature> root;
    if (recipe.has_root_at && !present(directory / "root.bin")) {
        ++totals.skipped;
        return;
    }
    if (recipe.has_root_at) {
        const std::vector<unsigned char> bytes = read_bytes(directory / "root.bin");
        check(device->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&root)), "root");
        ID3D12RootSignature* address = root.Get();
        write_field(stream, recipe.root_at, &address, sizeof(address));
    }
    Rebuilt rebuilt;
    if (recipe.has_layout) {
        decode_layout(read_bytes(directory / "layout.bin"), rebuilt);
        const D3D12_INPUT_ELEMENT_DESC* address = rebuilt.elements.data();
        write_field(stream, recipe.layout_at, &address, sizeof(address));
    }
    if (recipe.has_so) {
        decode_stream_output(read_bytes(directory / "so.bin"), rebuilt);
        if (recipe.so_at > stream.size() || stream.size() - recipe.so_at < sizeof(D3D12_STREAM_OUTPUT_DESC))
            throw std::runtime_error("the stream-output field lies outside the stream");
        auto* output = reinterpret_cast<D3D12_STREAM_OUTPUT_DESC*>(stream.data() + recipe.so_at);
        output->pSODeclaration = rebuilt.declarations.data();
        output->pBufferStrides = rebuilt.strides.data();
    }
    const D3D12_PIPELINE_STATE_STREAM_DESC desc{static_cast<UINT>(stream.size()), stream.data()};
    ComPtr<ID3D12PipelineState> pipeline;
    const auto start = std::chrono::steady_clock::now();
    const HRESULT hr = device->CreatePipelineState(&desc, IID_PPV_ARGS(&pipeline));
    totals.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (FAILED(hr) || !pipeline) {
        ++totals.failed;
        return;
    }
    ++totals.graphics;
}

/// With `TUXBOX_REPLAY_TRACE` set, name each record as it is replayed. A record
/// whose pipeline takes the device down takes the process with it, so the last
/// name printed is the one that did it.
void trace(const char* stage, const fs::path& record) {
    static const bool on = [] {
        wchar_t value[2];
        return GetEnvironmentVariableW(L"TUXBOX_REPLAY_TRACE", value, static_cast<DWORD>(std::size(value))) > 0;
    }();
    if (!on) return;
    std::fprintf(stderr, "replay %s %s\n", stage, record.filename().string().c_str());
    std::fflush(stderr);
}

// TUXBOX_REPLAY_TIMES names a file that gets "<ms> <record>" per record, for
// finding which records the driver compiles rather than finds in its cache.
struct TimeRecord {
    const fs::path& directory;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~TimeRecord() {
        static FILE* out = [] {
            wchar_t value[512];
            const DWORD n = GetEnvironmentVariableW(L"TUXBOX_REPLAY_TIMES", value, static_cast<DWORD>(std::size(value)));
            FILE* f = nullptr;
            if (n) _wfopen_s(&f, value, L"a");
            return f;
        }();
        if (!out) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(out, "%.0f %s\n", ms, directory.filename().string().c_str());
        std::fflush(out);
    }
};

void replay_one(ID3D12Device2* device, const fs::path& directory, Totals& totals) {
    TimeRecord timed{directory};
    trace("start", directory);
    const Recipe recipe = parse(read_text(directory / "recipe.txt"));
    if (recipe.compute) {
        replay_compute(device, directory, recipe, totals);
        trace("done", directory);
        return;
    }
    if (recipe.size != 0) {
        replay_graphics(device, directory, recipe, totals);
        trace("done", directory);
        return;
    }
    ++totals.failed;
}

/// Replay threads: `TUXBOX_REPLAY_THREADS` if set, otherwise half the cores
/// (two to eight), and never more than there are records. Each compile of a
/// large program can hold a gigabyte, which is what keeps the default modest.
/// With `TUXBOX_REPLAY_PROGRESS` naming a file, keep "<done> <total> <failed>"
/// in it, at most twice a second. A replay can run for twenty minutes, and the
/// launcher shows this file; the guest's own output doesn't reach it.
class Progress {
public:
    void open(std::size_t total) {
        wchar_t value[4096];
        const DWORD length = GetEnvironmentVariableW(L"TUXBOX_REPLAY_PROGRESS", value, static_cast<DWORD>(std::size(value)));
        if (length == 0 || length >= std::size(value)) return;
        path_ = fs::path(value);
        total_ = total;
        write(0, 0);
    }

    void update(std::size_t done, std::size_t failed) {
        if (path_.empty()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = std::chrono::steady_clock::now();
        if (done != total_ && now - last_ < std::chrono::milliseconds(500)) return;
        last_ = now;
        write(done, failed);
    }

private:
    void write(std::size_t done, std::size_t failed) {
        std::ofstream file(path_, std::ios::binary | std::ios::trunc);
        file << done << ' ' << total_ << ' ' << failed << '\n';
    }

    fs::path path_;
    std::size_t total_ = 0;
    std::mutex mutex_;
    std::chrono::steady_clock::time_point last_{};
};

unsigned replay_threads(std::size_t records) {
    unsigned threads = 0;
    wchar_t value[16];
    const DWORD length = GetEnvironmentVariableW(L"TUXBOX_REPLAY_THREADS", value, static_cast<DWORD>(std::size(value)));
    if (length > 0 && length < std::size(value)) threads = static_cast<unsigned>(std::wcstoul(value, nullptr, 10));
    if (threads == 0) {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        threads = std::clamp<unsigned>(info.dwNumberOfProcessors / 2, 2, 8);
    }
    return static_cast<unsigned>(std::max<std::size_t>(1, std::min<std::size_t>(threads, records)));
}

std::string run(const wchar_t* adapter, bool) {
    wchar_t configured[4096];
    const DWORD length = GetEnvironmentVariableW(L"TUXBOX_PIPELINE_RECIPES", configured,
                                                 static_cast<DWORD>(std::size(configured)));
    if (!length) throw std::runtime_error("TUXBOX_PIPELINE_RECIPES is not set");
    if (length >= std::size(configured)) throw std::runtime_error("TUXBOX_PIPELINE_RECIPES is too long");
    const fs::path directory(configured);
    if (!fs::is_directory(directory)) throw std::runtime_error("TUXBOX_PIPELINE_RECIPES is not a directory");
    (void)adapter;
    ComPtr<ID3D12Device2> device;
    {
        ComPtr<ID3D12Device> created;
        check(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&created)), "device");
        check(created.As(&device), "device2");
    }
    DXGI_ADAPTER_DESC1 selected{};
    {
        ComPtr<IDXGIDevice> owned;
        ComPtr<IDXGIAdapter1> card;
        ComPtr<IDXGIAdapter> base;
        if (SUCCEEDED(device.As(&owned)) && SUCCEEDED(owned->GetAdapter(&base)) &&
            SUCCEEDED(base.As(&card)))
            card->GetDesc1(&selected);
    }
    std::vector<fs::path> records;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.is_directory() && fs::is_regular_file(entry.path() / "recipe.txt"))
            records.push_back(entry.path());
    }
    std::sort(records.begin(), records.end());
    // Pipelines are independent and the device is free-threaded, so several
    // threads replay at once, each with the stack a compile needs. The largest
    // programs take minutes each in the driver; one thread left the rest of
    // the machine idle for hours after a translator change.
    struct Work {
        ID3D12Device2* device = nullptr;
        const std::vector<fs::path>* records = nullptr;
        std::atomic<std::size_t> next{0};
        std::mutex mutex;
        Totals totals;
        std::exception_ptr error;
        std::atomic<std::size_t> done{0};
        std::atomic<std::size_t> failed{0};
        Progress progress;
    } work;
    work.device = device.Get();
    work.records = &records;
    work.progress.open(records.size());
    const unsigned threads = replay_threads(records.size());
    std::vector<HANDLE> handles;
    for (unsigned i = 0; i < threads; ++i) {
        unsigned id = 0;
        const uintptr_t thread = _beginthreadex(nullptr, STACK_BYTES, [](void* argument) -> unsigned {
            auto* work = static_cast<Work*>(argument);
            Totals own;
            try {
                for (;;) {
                    {
                        std::lock_guard<std::mutex> lock(work->mutex);
                        if (work->error) break;
                    }
                    const std::size_t index = work->next.fetch_add(1);
                    if (index >= work->records->size()) break;
                    const unsigned failed_before = own.failed;
                    replay_one(work->device, (*work->records)[index], own);
                    const std::size_t failed = work->failed += own.failed - failed_before;
                    work->progress.update(++work->done, failed);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(work->mutex);
                if (!work->error) work->error = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(work->mutex);
            work->totals.compute += own.compute;
            work->totals.graphics += own.graphics;
            work->totals.skipped += own.skipped;
            work->totals.failed += own.failed;
            work->totals.ms += own.ms;
            return 0;
        }, &work, 0, &id);
        if (thread) handles.push_back(reinterpret_cast<HANDLE>(thread));
    }
    if (handles.empty()) throw std::runtime_error("cannot start a replay thread");
    for (HANDLE handle : handles) {
        WaitForSingleObject(handle, INFINITE);
        CloseHandle(handle);
    }
    if (work.error) std::rethrow_exception(work.error);
    const Totals& totals = work.totals;
    char receipt[320];
    std::snprintf(receipt, sizeof(receipt),
                  "d3d12-pso-replay PASS pci=%04x:%04x threads=%u records=%zu compute=%u graphics=%u skipped=%u failed=%u "
                  "driver_ms=%.0f",
                  selected.VendorId, selected.DeviceId, threads, records.size(), totals.compute, totals.graphics,
                  totals.skipped, totals.failed, totals.ms);
    return receipt;
}
}

int wmain(int argc, wchar_t** argv) {
    return tuxbox_test::frame_main(argc, argv, "d3d12-pso-replay", false, run);
}
