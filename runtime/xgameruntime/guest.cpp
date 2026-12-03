#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

extern "C" {
__declspec(dllimport) HRESULT WINAPI InitializeApiImpl(UINT, UINT);
__declspec(dllimport) HRESULT WINAPI InitializeApiImplEx(UINT, UINT, UINT64);
__declspec(dllimport) void WINAPI UninitializeApiImpl();
__declspec(dllimport) HRESULT WINAPI QueryApiImpl(const GUID*, const GUID*, void**);
}

static const GUID threading{0x073b7dcb, 0x1fcf, 0x4030, {0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28}};
static const GUID system_api{0xe349bd1a, 0xfc20, 0x4e40, {0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f}};
static const GUID system_revision{0x1861cf2e, 0xe18b, 0x4834, {0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf}};
static const GUID analytics_class{0xb884675d, 0xb738, 0x4a9c, {0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b}};
static const GUID unknown{};
using Handle = UINT_PTR;
using Action = void(WINAPI*)(void*, bool);
using Finished = void(WINAPI*)(void*);
using Create = HRESULT(WINAPI*)(void*, UINT, UINT, Handle*);
using Duplicate = HRESULT(WINAPI*)(void*, Handle, Handle*);
using Dispatch = bool(WINAPI*)(void*, Handle, UINT, UINT);
using Close = void(WINAPI*)(void*, Handle);
using Submit = HRESULT(WINAPI*)(void*, Handle, UINT, UINT, void*, Action);
using Terminate = HRESULT(WINAPI*)(void*, Handle, bool, void*, Finished);
using GetProcessQueue = bool(WINAPI*)(void*, Handle*);
using ComQuery = HRESULT(WINAPI*)(void*, const GUID*, void**);
using Ref = ULONG(WINAPI*)(void*);

// XSystemAnalyticsInfo from XSystem.h, and the interface XSystemGetAnalyticsInfo
// goes through: a 144-byte record returned by value through a hidden buffer.
struct XVersion { unsigned short major, minor, build, revision; };
struct XSystemAnalyticsInfo { XVersion osVersion, hostingOsVersion; char family[64], form[64]; };
static_assert(sizeof(XSystemAnalyticsInfo) == 144, "XSystemAnalyticsInfo is 144 bytes");
struct AnalyticsIface {
    virtual HRESULT QueryInterface(const GUID& iid, void** out) = 0;
    virtual ULONG AddRef() = 0;
    virtual ULONG Release() = 0;
    virtual XSystemAnalyticsInfo XSystemGetAnalyticsInfo() = 0;
};
using AnalyticsInto = void(WINAPI*)(void*, XSystemAnalyticsInfo*);

template<class F> static F method(void* object, UINT slot) {
    return reinterpret_cast<F>((*static_cast<void***>(object))[slot]);
}

struct Observation {
    LONG ran{}, canceled{}, ended{};
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    ~Observation() { CloseHandle(event); }
};

// A file beside the executable that exists only for one check. A previous copy
// is restored, and a new one removed, even when a CHECK returns early.
struct BesideExe {
    char path[MAX_PATH]{};
    bool existed{};
    std::vector<unsigned char> previous;
    explicit BesideExe(const char* name) {
        const DWORD length = GetModuleFileNameA(nullptr, path, MAX_PATH);
        char* separator = length > 0 && length < MAX_PATH ? std::strrchr(path, '\\') : nullptr;
        if (!separator) { path[0] = 0; return; }
        const size_t room = MAX_PATH - static_cast<size_t>(separator + 1 - path);
        std::snprintf(separator + 1, room, "%s", name);
        HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return;
        existed = true;
        unsigned char chunk[4096];
        DWORD read = 0;
        while (ReadFile(file, chunk, sizeof(chunk), &read, nullptr) && read > 0)
            previous.insert(previous.end(), chunk, chunk + read);
        CloseHandle(file);
    }
    bool write(const char* content, size_t size) const {
        HANDLE file = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        DWORD written = 0;
        const BOOL ok = WriteFile(file, content, static_cast<DWORD>(size), &written, nullptr);
        CloseHandle(file);
        return ok && written == size;
    }
    ~BesideExe() {
        if (path[0] == 0) return;
        if (!existed) { DeleteFileA(path); return; }
        HANDLE file = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return;
        DWORD written = 0;
        if (!previous.empty()) WriteFile(file, previous.data(), static_cast<DWORD>(previous.size()), &written, nullptr);
        CloseHandle(file);
    }
};
static void WINAPI run(void* context, bool canceled) {
    auto& o = *static_cast<Observation*>(context);
    InterlockedIncrement(canceled ? &o.canceled : &o.ran);
    SetEvent(o.event);
}
static void WINAPI terminated(void* context) {
    auto& o = *static_cast<Observation*>(context);
    InterlockedIncrement(&o.ended);
    SetEvent(o.event);
}
#define CHECK(x) do { if (!(x)) {std::fprintf(stderr, "runtime control failed at line %d\n", __LINE__); return 1;} } while (0)

int main(int argc, char** argv) {
    void* obj = reinterpret_cast<void*>(1);
    CHECK(FAILED(QueryApiImpl(&threading, &threading, &obj)) && !obj);
    CHECK(SUCCEEDED(InitializeApiImplEx(10003, 7032, 2)));
    CHECK(SUCCEEDED(InitializeApiImpl(10003, 7032)));
    UninitializeApiImpl();
    CHECK(QueryApiImpl(&unknown, &threading, &obj) == E_NOINTERFACE && !obj);
    CHECK(QueryApiImpl(&threading, &unknown, &obj) == E_NOINTERFACE && !obj);
    void *system{};
    CHECK(SUCCEEDED(QueryApiImpl(&system_api, &system_revision, &system)) && system);
    using SandboxId = HRESULT(WINAPI*)(void*, size_t, char*, size_t*);
    auto sandbox_id = method<SandboxId>(system, 4);
    char id[17];
    std::memset(id, 0x5a, sizeof(id));
    size_t used = 0x5a;
    CHECK(sandbox_id(system, 15, id, &used) == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER));
    CHECK(id[0] == 0x5a && used == 0x5a);
    CHECK(sandbox_id(system, 16, id, &used) == S_OK && used == 7);
    CHECK(std::strcmp(id, "RETAIL") == 0 && id[15] == 0 && id[16] == 0x5a);
    method<Ref>(system, 2)(system);

    // The analytics class: the wrapper fills a 144-byte record through slot 3.
    void* analytics{};
    CHECK(SUCCEEDED(QueryApiImpl(&analytics_class, &analytics_class, &analytics)) && analytics);
    auto* analytics_iface = static_cast<AnalyticsIface*>(analytics);
    XSystemAnalyticsInfo direct;
    std::memset(&direct, 0x5a, sizeof(direct));
    method<AnalyticsInto>(analytics, 3)(analytics, &direct);
    CHECK(std::memchr(&direct, 0x5a, sizeof(direct)) == nullptr);
    const XSystemAnalyticsInfo value = analytics_iface->XSystemGetAnalyticsInfo();
    CHECK(std::memcmp(&value, &direct, sizeof(direct)) == 0);
    CHECK(std::strcmp(value.family, "Windows") == 0 && std::strcmp(value.form, "Desktop") == 0);
    CHECK(value.osVersion.major >= 6);
    CHECK(std::memcmp(&value.osVersion, &value.hostingOsVersion, sizeof(XVersion)) == 0);
    void* analytics_same{};
    CHECK(SUCCEEDED(analytics_iface->QueryInterface(analytics_class, &analytics_same)) &&
          analytics_same == analytics);
    analytics_iface->Release();
    analytics_iface->Release();

    CHECK(SUCCEEDED(QueryApiImpl(&threading, &threading, &obj)) && obj);
    void* same{};
    CHECK(SUCCEEDED(method<ComQuery>(obj, 0)(obj, &threading, &same)) && same == obj);
    method<Ref>(same, 2)(same);

    // Package identity and mounts. A title reads its identity, mounts it and
    // resolves the path through the handle, which is the only way to find where
    // installed content lives. A queue the runtime does not know completes at
    // once, so this needs no task queue of its own.
    static const GUID users_class{0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}};
    static const GUID package_class{0xaf406016, 0xe850, 0x4aa8, {0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e}};
    static const GUID storage_class{0xf4faf4d4, 0x2d04, 0x4fce, {0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84}};
    static const GUID save_class{0x704c3f58, 0xe629, 0x4cc2, {0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2}};
    struct Block { void* queue; void* context; void(WINAPI* callback)(void*); size_t internal[6]; };
    void *users{}, *package{}, *storage{}, *save{};
    CHECK(SUCCEEDED(QueryApiImpl(&users_class, &users_class, &users)) && users);
    CHECK(SUCCEEDED(QueryApiImpl(&package_class, &package_class, &package)) && package);
    CHECK(SUCCEEDED(QueryApiImpl(&storage_class, &storage_class, &storage)) && storage);
    CHECK(SUCCEEDED(QueryApiImpl(&save_class, &save_class, &save)) && save);

    using AddAsync = HRESULT(WINAPI*)(void*, UINT, void*);
    using AddResult = HRESULT(WINAPI*)(void*, void*, void**);
    using ResultSize = HRESULT(WINAPI*)(void*, void*, size_t*);
    using Identifier = HRESULT(WINAPI*)(void*, size_t, char*);
    using IsPackaged = bool(WINAPI*)(void*);
    using MountAsync = HRESULT(WINAPI*)(void*, const char*, void*);
    using MountResult = HRESULT(WINAPI*)(void*, void*, void**);
    using MountForPackage = HRESULT(WINAPI*)(void*, const char*, void**);
    using PathSize = HRESULT(WINAPI*)(void*, void*, size_t*);
    using Path = HRESULT(WINAPI*)(void*, void*, size_t, char*);
    using CloseMount = void(WINAPI*)(void*, void*);
    using FolderAsync = HRESULT(WINAPI*)(void*, void*, const char*, void*);
    using FolderResult = HRESULT(WINAPI*)(void*, void*, size_t, char*);
    using FilesQuota = HRESULT(WINAPI*)(void*, void*, const char*, std::int64_t*);

    Block block{};
    block.queue = reinterpret_cast<void*>(1);
    CHECK(SUCCEEDED(method<AddAsync>(users, 7)(users, 0, &block)));
    void* user{};
    CHECK(SUCCEEDED(method<AddResult>(users, 8)(users, &block, &user)) && user);

    char identity[33] = {};
    CHECK(SUCCEEDED(method<Identifier>(package, 3)(package, sizeof(identity), identity)) && identity[0]);
    char packaged_variable[8] = {};
    const bool packaged = GetEnvironmentVariableA("TUXBOX_PACKAGED", packaged_variable, sizeof(packaged_variable)) >= 1
                          && packaged_variable[0] == '1';
    CHECK(method<IsPackaged>(package, 4)(package) == packaged);
    // Content is only on the drive root after the launcher takes the drive over.
    const bool on_drive = GetEnvironmentVariableA("TUXBOX_WINE_PACKAGE_DRIVE", nullptr, 0) > 1;

    void* mount{};
    block = Block{};
    block.queue = reinterpret_cast<void*>(1);
    CHECK(SUCCEEDED(method<MountAsync>(package, 37)(package, identity, &block)));
    const HRESULT mounted = method<MountResult>(package, 38)(package, &block, &mount);
    size_t path_size = 0;
    if (on_drive) {
        CHECK(SUCCEEDED(mounted) && mount);
        CHECK(SUCCEEDED(method<PathSize>(package, 24)(package, mount, &path_size)) && path_size == 4);
        char path[4] = {};
        CHECK(SUCCEEDED(method<Path>(package, 25)(package, mount, path_size, path)) && std::strcmp(path, "G:\\") == 0);
        method<CloseMount>(package, 26)(package, mount);
        CHECK(FAILED(method<PathSize>(package, 24)(package, mount, &path_size)));
    } else {
        CHECK(mounted == HRESULT_FROM_WIN32(ERROR_NOT_FOUND) && !mount);
    }

    // Persistent local storage mounts through the same handle table, so the
    // handle the storage class produced resolves with the package class's path.
    void* storage_mount{};
    CHECK(SUCCEEDED(method<MountForPackage>(storage, 8)(storage, identity, &storage_mount)) && storage_mount);
    char storage_path[512] = {};
    CHECK(SUCCEEDED(method<PathSize>(package, 24)(package, storage_mount, &path_size)));
    CHECK(path_size > 2 && path_size <= sizeof(storage_path));
    CHECK(SUCCEEDED(method<Path>(package, 25)(package, storage_mount, path_size, storage_path)));
    CHECK(storage_path[path_size - 1] == 0 && storage_path[path_size - 2] == '\\');
    method<CloseMount>(package, 26)(package, storage_mount);
    CHECK(FAILED(method<PathSize>(package, 24)(package, storage_mount, &path_size)));

    // The folder API hands out a save directory and counts the shared quota.
    const char* configuration = "00000000-0000-0000-0000-000000000000";
    block = Block{};
    block.queue = reinterpret_cast<void*>(1);
    CHECK(SUCCEEDED(method<FolderAsync>(save, 30)(save, user, configuration, &block)));
    size_t folder_size = 0;
    CHECK(SUCCEEDED(method<ResultSize>(obj, 4)(obj, &block, &folder_size)) && folder_size > 2);
    char folder[512] = {};
    CHECK(folder_size <= sizeof(folder));
    // The save APIs report a short buffer with their own code, not the Win32 one.
    constexpr HRESULT short_buffer = static_cast<HRESULT>(0x80830007);
    CHECK(method<FolderResult>(save, 31)(save, &block, folder_size - 1, folder) == short_buffer);
    CHECK(SUCCEEDED(method<FolderResult>(save, 31)(save, &block, folder_size, folder)));
    CHECK(folder[folder_size - 1] == 0 && folder[folder_size - 2] == '\\');
    std::int64_t quota = 0;
    CHECK(SUCCEEDED(method<FilesQuota>(save, 32)(save, user, configuration, &quota)));
    CHECK(quota > 0 && quota <= (256LL << 20));

    method<Ref>(save, 2)(save);
    method<Ref>(storage, 2)(storage);
    method<Ref>(package, 2)(package);
    method<Ref>(users, 2)(users);

    // The 26100 classes answered only from local state: XGameRuntimeFeature,
    // XAccessibility and XStore. XStore's class and interface, and the feature
    // class, are recorded in evidence/matrix-awakens/runtime-wrappers.csv.
    // XAccessibility has no row there, so its class and interface are the GUIDs
    // its 26100 wrappers pass.
    static const GUID feature_class{0x8836fe87, 0xedb9, 0x4fe3, {0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40}};
    static const GUID store_class{0x0dd112ac, 0x7c24, 0x448c, {0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c}};
    static const GUID store_iid{0xde3dbdd4, 0x0b37, 0x4bdb, {0xa1, 0x0e, 0xac, 0xf3, 0xa3, 0x54, 0xd0, 0x6a}};
    static const GUID accessibility_class{0x3e241977, 0x6237, 0x41e9, {0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1}};
    static const GUID accessibility_iid{0xd722b373, 0x8c4d, 0x4692, {0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d}};

    // XGameRuntimeIsFeatureAvailable asks with the class GUID as its IID too.
    void* feature{};
    CHECK(SUCCEEDED(QueryApiImpl(&feature_class, &feature_class, &feature)) && feature);
    using Available = bool(WINAPI*)(void*, uint32_t);
    const auto available = method<Available>(feature, 3);
    for (uint32_t id : {0u, 2u, 4u, 5u, 7u, 10u, 11u, 12u, 15u, 16u, 17u, 18u})
        CHECK(available(feature, id));
    for (uint32_t id : {1u, 3u, 6u, 8u, 9u, 13u, 14u, 19u, 20u, 21u})
        CHECK(!available(feature, id));
    method<Ref>(feature, 2)(feature);

    // XClosedCaptionProperties (28 bytes) and XHighContrastMode.
    struct ClosedCaptions {
        uint32_t background, font, window, edge, style;
        float scale;
        bool enabled;
    };
    static_assert(sizeof(ClosedCaptions) == 28 && offsetof(ClosedCaptions, scale) == 20 &&
                  offsetof(ClosedCaptions, enabled) == 24, "XClosedCaptionProperties layout");
    struct CaptionBuffer { ClosedCaptions properties; uint8_t guard[4]; };
    using GetProperties = HRESULT(WINAPI*)(void*, ClosedCaptions*);
    using SetCaptions = HRESULT(WINAPI*)(void*, bool);
    using GetContrast = HRESULT(WINAPI*)(void*, uint32_t*);

    void* accessibility{};
    CHECK(SUCCEEDED(QueryApiImpl(&accessibility_class, &accessibility_iid, &accessibility)) && accessibility);
    CaptionBuffer captions;
    std::memset(&captions, 0x5a, sizeof(captions));
    CHECK(SUCCEEDED(method<GetProperties>(accessibility, 3)(accessibility, &captions.properties)));
    CHECK(!captions.properties.enabled && captions.properties.scale == 1.0f);
    CHECK(captions.properties.edge == 0 && captions.properties.style == 0);
    CHECK(captions.guard[0] == 0x5a && captions.guard[3] == 0x5a);
    CHECK(SUCCEEDED(method<SetCaptions>(accessibility, 4)(accessibility, true)));
    CHECK(SUCCEEDED(method<GetProperties>(accessibility, 3)(accessibility, &captions.properties)) &&
          captions.properties.enabled);
    CHECK(SUCCEEDED(method<SetCaptions>(accessibility, 4)(accessibility, false)));
    uint32_t contrast = 0x5a5a5a5a;
    CHECK(SUCCEEDED(method<GetContrast>(accessibility, 5)(accessibility, &contrast)) && contrast == 0);
    // Speech stays unimplemented, so the probe log names the slot a title asks for.
    using SetPositionHint = HRESULT(WINAPI*)(void*, uint32_t);
    CHECK(method<SetPositionHint>(accessibility, 6)(accessibility, 0) == E_NOTIMPL);
    method<Ref>(accessibility, 2)(accessibility);

    // XStoreGameLicense (104 bytes) and the local licence answer.
    struct StoreLicense {
        char skuStoreId[18];
        bool isActive, isTrialOwnedByThisUser, isDiscLicense, isTrial;
        uint32_t trialTimeRemainingInSeconds;
        char trialUniqueId[64];
        long long expirationDate;
    };
    static_assert(sizeof(StoreLicense) == 104 && offsetof(StoreLicense, isActive) == 18 &&
                  offsetof(StoreLicense, isDiscLicense) == 20 && offsetof(StoreLicense, trialUniqueId) == 28 &&
                  offsetof(StoreLicense, expirationDate) == 96, "XStoreGameLicense layout");
    Block store_block{};
    using CreateStoreContext = HRESULT(WINAPI*)(void*, void*, void**);
    using CloseStoreContext = void(WINAPI*)(void*, void*);
    using QueryGameLicenseAsync = HRESULT(WINAPI*)(void*, void*, Block*);
    using QueryGameLicenseResult = HRESULT(WINAPI*)(void*, Block*, StoreLicense*);
    using QueryStorePackageIdentifier = HRESULT(WINAPI*)(void*, const char*, size_t, char*);

    void* store{};
    CHECK(SUCCEEDED(QueryApiImpl(&store_class, &store_iid, &store)) && store);
    void* storeContext{};
    CHECK(SUCCEEDED(method<CreateStoreContext>(store, 3)(store, nullptr, &storeContext)) && storeContext);
    StoreLicense license;
    std::memset(&license, 0x5a, sizeof(license));
    CHECK(SUCCEEDED(method<QueryGameLicenseAsync>(store, 28)(store, storeContext, &store_block)));
    CHECK(SUCCEEDED(method<QueryGameLicenseResult>(store, 29)(store, &store_block, &license)));
    CHECK(license.isActive && !license.isDiscLicense);
    CHECK(!license.isTrialOwnedByThisUser && !license.isTrial);
    CHECK(license.trialTimeRemainingInSeconds == 0 && license.expirationDate == 0);
    CHECK(license.skuStoreId[0] == 0 && license.skuStoreId[17] == 0 && license.trialUniqueId[63] == 0);
    method<CloseStoreContext>(store, 4)(store, storeContext);

    // XStoreQueryPackageIdentifier: only a configured Store ID has a package,
    // and the buffer must hold 33 characters. A call that fails leaves the
    // caller's buffer untouched.
    const auto storePackageIdentifier = method<QueryStorePackageIdentifier>(store, 65);
    char identifier[33];
    std::memset(identifier, 0x5a, sizeof(identifier));
    CHECK(storePackageIdentifier(store, "9NL3WWNZLZZN", sizeof(identifier), identifier) == E_INVALIDARG);
    CHECK(identifier[0] == 0x5a && identifier[32] == 0x5a);
    const char config[] =
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n"
        "<Game><Identity Name=\"TuxBox.Test\" Publisher=\"CN=TuxBox\"/>\r\n"
        "<StoreId>9NL3WWNZLZZN</StoreId></Game>\r\n";
    BesideExe configFile("MicrosoftGame.Config");
    CHECK(configFile.path[0] != 0);
    CHECK(configFile.write(config, sizeof(config) - 1));
    CHECK(SUCCEEDED(storePackageIdentifier(store, "9NL3WWNZLZZN", sizeof(identifier), identifier)));
    CHECK(std::strcmp(identifier, "TuxBox.Test") == 0);
    std::memset(identifier, 0x5a, sizeof(identifier));
    CHECK(storePackageIdentifier(store, "9NG8RK1F3HCC", sizeof(identifier), identifier) == E_INVALIDARG);
    CHECK(identifier[0] == 0x5a && identifier[32] == 0x5a);
    std::memset(identifier, 0x5a, sizeof(identifier));
    CHECK(storePackageIdentifier(store, "9NL3WWNZLZZN", 32, identifier) == E_INVALIDARG);
    CHECK(identifier[0] == 0x5a && identifier[31] == 0x5a);
    // Products and purchases stay unimplemented: an unimplemented slot answers
    // E_NOTIMPL and leaves the caller's structures alone.
    using QueryProductsAsync = HRESULT(WINAPI*)(void*, void*, uint32_t, uint32_t, Block*);
    CHECK(method<QueryProductsAsync>(store, 7)(store, storeContext, 0, 0, &store_block) == E_NOTIMPL);
    method<Ref>(store, 2)(store);

    const auto create = method<Create>(obj,12);
    const auto close = method<Close>(obj,17);
    const auto dispatch = method<Dispatch>(obj,16);
    const auto submit = method<Submit>(obj,19);
    const auto terminate = method<Terminate>(obj,22);
    Handle queue = 1, copy{};
    CHECK(FAILED(create(obj, 99, 0, &queue)) && !queue);
    CHECK(SUCCEEDED(create(obj, 0, 0, &queue)));
    CHECK(SUCCEEDED(method<Duplicate>(obj,15)(obj, queue, &copy)) && copy);
    close(obj,queue);
    Observation o;
    CHECK(o.event && !dispatch(obj,copy,0,0));
    CHECK(SUCCEEDED(submit(obj,copy,0,0,&o,run)));
    CHECK(SUCCEEDED(submit(obj,copy,1,60000,&o,run)));
    CHECK(!dispatch(obj,copy,1,0));
    CHECK(dispatch(obj,copy,0,0) && o.ran==1 && !o.canceled);
    CHECK(SUCCEEDED(terminate(obj,copy,false,&o,terminated)));
    CHECK(submit(obj,copy,0,0,&o,run)==E_ABORT);
    CHECK(dispatch(obj,copy,1,0) && o.canceled==1 && !o.ended);
    CHECK(dispatch(obj,copy,1,0) && o.ended==1);
    CHECK(!dispatch(obj,copy,1,INFINITE));
    close(obj,copy);
    CHECK(!dispatch(obj,copy,1,0));

    // Frosty's startup creates a pool/manual queue, requests asynchronous
    // termination without a callback and dispatches its completion port forever.
    CHECK(SUCCEEDED(create(obj,1,0,&queue)));
    CHECK(SUCCEEDED(terminate(obj,queue,false,nullptr,nullptr)));
    CHECK(!dispatch(obj,queue,1,INFINITE));
    close(obj,queue);

    for (UINT mode : {1u, 2u, 3u}) {
        CHECK(SUCCEEDED(create(obj,mode,mode,&queue)));
        ResetEvent(o.event);
        const LONG before = o.ran;
        CHECK(SUCCEEDED(submit(obj,queue,0,0,&o,run)));
        CHECK(WaitForSingleObject(o.event,5000)==WAIT_OBJECT_0 && o.ran==before+1);
        CHECK(SUCCEEDED(terminate(obj,queue,true,nullptr,nullptr)));
        close(obj,queue);
    }
    CHECK(method<GetProcessQueue>(obj,25)(obj,&queue) && queue);
    close(obj,queue);
    method<Ref>(obj,2)(obj);
    UninitializeApiImpl();
    CHECK(FAILED(QueryApiImpl(&threading, &threading, &obj)) && !obj);
    FILE* report = stdout;
    if (argc == 2 && fopen_s(&report, argv[1], "wb")) return 1;
    std::fputs("xgameruntime PASS init=balanced interfaces=checked manual=ordered termination=canceled automatic=3 stale=rejected\n", report);
    if (argc == 2 && std::fclose(report)) return 1;
    return 0;
}
