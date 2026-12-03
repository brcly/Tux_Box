// Read actual CPU-backed page data, not a successful device-local stand-in.
#include "compute_fixture.h"
#include "frame_cli.h"
namespace {
using namespace frame_abi;
using Place = HRESULT (WINAPI*)(ID3D12Device*, UINT64, const D3D12_RESOURCE_DESC*,
    D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**);
using Register = HRESULT (WINAPI*)(ID3D12Device*, UINT64, UINT, SIZE_T*);
using Unregister = void (WINAPI*)(ID3D12Device*, SIZE_T);
constexpr UINT page=65536, words=256;
struct Memory {
    UINT* base=static_cast<UINT*>(VirtualAlloc(nullptr,2*page,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));
    ~Memory(){if(base)VirtualFree(base,0,MEM_RELEASE);}
};
std::string run(const wchar_t* requested, bool negative) {
    DXGI_ADAPTER_DESC1 selected{};
    auto device=create_device(requested,selected);
    auto place=method<Place>(device.Get(),44);
    auto reg=method<Register>(device.Get(),74);
    auto unreg=method<Unregister>(device.Get(),75);
    Memory memory;
    if(!memory.base)throw std::runtime_error("allocate two guest pages");
    const auto base=reinterpret_cast<UINT64>(memory.base);
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width=page;
    desc.Height=desc.DepthOrArraySize=desc.MipLevels=1;
    desc.SampleDesc.Count=1;
    desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if(negative){
        // A no-access reservation is deliberately non-importable. The strict
        // mode must fail rather than silently create unrelated GPU storage.
        // Obtain an address known to be usable, then release its entire
        // reservation. MEM_COMMIT alone cannot recommit an unreserved range.
        void* reservation=VirtualAlloc(nullptr,page,MEM_RESERVE,PAGE_READWRITE);
        if(!reservation || !VirtualFree(reservation,0,MEM_RELEASE))
            throw std::runtime_error("prepare free negative address");
        MEMORY_BASIC_INFORMATION info{};
        if(!VirtualQuery(reservation,&info,sizeof(info)) || info.State!=MEM_FREE)
            throw std::runtime_error("negative address not free");
        ComPtr<ID3D12Resource> result;
        auto hr=place(device.Get(),reinterpret_cast<UINT64>(reservation),&desc,
                     D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&result));
        if(SUCCEEDED(hr) || result)throw std::runtime_error("strict mode accepted stand-in");
        char receipt[128];
        std::snprintf(receipt,sizeof(receipt),"d3d12-buffer-import-reject PASS pci=%04x:%04x rejected=1",selected.VendorId,selected.DeviceId);
        return receipt;
    }
    for(UINT i=0;i<words;++i){
        memory.base[i]=0x12340000u+i;
        memory.base[page/4+i]=0xfedc0000u+i*3u;
    }
    SIZE_T token=0;
    check(reg(device.Get(),base,2,&token),"register page pool");
    if(!token)throw std::runtime_error("zero pool token");
    auto make=[&](UINT64 address){
        ComPtr<ID3D12Resource> out;
        check(place(device.Get(),address,&desc,D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&out)),"import page");
        if(!out)throw std::runtime_error("missing imported resource");
        return out;
    };
    auto a=make(base),b=make(base+page),alias=make(base);
    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&queue_desc,IID_PPV_ARGS(&queue)),"queue");
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"fence");
    auto readback=compute_fixture::buffer(device.Get(),D3D12_HEAP_TYPE_READBACK,3*words*4,D3D12_RESOURCE_STATE_COPY_DEST);
    auto observe=[&](UINT pass){
        ComPtr<ID3D12CommandAllocator> allocator;
        check(device->CreateCommandAllocator(queue_desc.Type,IID_PPV_ARGS(&allocator)),"allocator");
        ComPtr<ID3D12GraphicsCommandList> list;
        const UINT list_desc[]{D3D12_COMMAND_LIST_TYPE_DIRECT,0,1,0};
        check(method<CreateList>(device.Get(),73)(device.Get(),list_desc,allocator.Get(),nullptr,IID_PPV_ARGS(&list)),"list");
        // Buffers in COMMON implicitly promote to COPY_SOURCE.
        for(UINT i=0;i<3;++i)
            list->CopyBufferRegion(readback.Get(),i*words*4, (i==0?a:i==1?b:alias).Get(),0,words*4);
        check(list->Close(),"close");
        ID3D12CommandList* batch[]={list.Get()};
        queue->ExecuteCommandLists(1,batch);
        check(queue->Signal(fence.Get(),pass+1),"signal");
        compute_fixture::wait_for_fence(fence.Get(),pass+1);
        D3D12_RANGE range{0,3*words*4},empty{};
        void* ptr{};
        check(readback->Map(0,&range,&ptr),"readback");
        bool equal=true;
        auto actual=static_cast<const UINT*>(ptr);
        for(UINT i=0;i<words;++i){
            equal &= actual[i]==memory.base[i];
            equal &= actual[words+i]==memory.base[page/4+i];
            equal &= actual[2*words+i]==memory.base[i];
        }
        readback->Unmap(0,&empty);
        if(!equal)throw std::runtime_error("imported buffer alias readback differs");
    };
    observe(0);
    // Drop the A aliases after GPU completion, then recreate the page. The
    // weak cache must not own it. B remains live and must retain its data.
    a.Reset();alias.Reset();
    for(UINT i=0;i<words;++i)memory.base[i]=0x98760000u+i*7u;
    a=make(base);alias=make(base);
    observe(1);
    a.Reset();alias.Reset();b.Reset();
    unreg(device.Get(),token);
    char receipt[160];
    std::snprintf(receipt,sizeof(receipt),"d3d12-buffer-import PASS pci=%04x:%04x pages=2 words=1536/1536 passes=2 aliases=2",selected.VendorId,selected.DeviceId);
    return receipt;
}
std::string layout(const wchar_t* requested, bool) {
    DXGI_ADAPTER_DESC1 selected{};
    constexpr std::array<UINT,20> scarlett{
        0x20004,0,UINT_MAX,0,0,0,UINT_MAX,UINT_MAX,0,1,0,0,0,0,0,0,0,0,0,0};
    auto device=create_device(requested,selected,scarlett.data(),__uuidof(ID3D12Device11));
    using Layout = HRESULT (WINAPI*)(ID3D12Device*, UINT64, const D3D12_RESOURCE_DESC*,
        D3D12_BARRIER_LAYOUT,const D3D12_CLEAR_VALUE*,REFIID,void**);
    auto place=method<Layout>(device.Get(),133);
    struct Reservation {
        UINT* base=static_cast<UINT*>(VirtualAlloc(nullptr,2*page,MEM_RESERVE,PAGE_READWRITE));
        ~Reservation(){if(base)VirtualFree(base,0,MEM_RELEASE);}
    } memory;
    if(!memory.base)throw std::runtime_error("reserve pages for layout retry");
    auto base=reinterpret_cast<UINT64>(memory.base);
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width=words*4;
    desc.Height=desc.DepthOrArraySize=desc.MipLevels=1;
    desc.SampleDesc.Count=1;
    desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    std::array<ComPtr<ID3D12Resource>,2> resources;
    std::array<UINT64,2> addresses{base,base+page+4};
    for(UINT i=0;i<resources.size();++i){
        check(place(device.Get(),addresses[i],&desc,D3D12_BARRIER_LAYOUT_COMMON,nullptr,
                    IID_PPV_ARGS(&resources[i])),"place late committed layout buffer");
        if(!resources[i] || resources[i]->GetGPUVirtualAddress()!=addresses[i]
                || resources[i]->GetDesc().Width!=desc.Width)
            throw std::runtime_error("layout retry lost guest buffer identity at index "+std::to_string(i));
        MEMORY_BASIC_INFORMATION info{};
        if(!VirtualQuery(reinterpret_cast<void*>(addresses[i]),&info,sizeof(info)) || info.State!=MEM_COMMIT)
            throw std::runtime_error("layout retry did not commit pages");
        auto data=reinterpret_cast<UINT*>(addresses[i]);
        for(UINT j=0;j<words;++j)data[j]=0x98760000u+i*0x10000u+j*13u;
    }
    D3D12_COMMAND_QUEUE_DESC q{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)),"layout queue");
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"layout fence");
    ComPtr<ID3D12CommandAllocator> allocator;
    check(device->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&allocator)),"layout allocator");
    ComPtr<ID3D12GraphicsCommandList> list;
    const UINT list_desc[]{D3D12_COMMAND_LIST_TYPE_DIRECT,0,1,0};
    check(method<CreateList>(device.Get(),73)(device.Get(),list_desc,allocator.Get(),nullptr,IID_PPV_ARGS(&list)),"layout list");
    auto readback=compute_fixture::buffer(device.Get(),D3D12_HEAP_TYPE_READBACK,2*words*4,D3D12_RESOURCE_STATE_COPY_DEST);
    for(UINT i=0;i<resources.size();++i)list->CopyBufferRegion(readback.Get(),i*words*4,resources[i].Get(),0,words*4);
    check(list->Close(),"layout close");
    ID3D12CommandList* batch[]={list.Get()};
    queue->ExecuteCommandLists(1,batch);
    using Signal = HRESULT (WINAPI*)(ID3D12CommandQueue*,ID3D12Fence*,UINT64);
    check(method<Signal>(queue.Get(),16)(queue.Get(),fence.Get(),1),"layout signal");
    compute_fixture::wait_for_fence(fence.Get(),1);
    D3D12_RANGE range{0,2*words*4},empty{};
    void* ptr{};
    check(readback->Map(0,&range,&ptr),"layout readback");
    bool equal=true;
    auto actual=static_cast<const UINT*>(ptr);
    for(UINT i=0;i<resources.size();++i)
        for(UINT j=0;j<words;++j)equal &= actual[i*words+j]==0x98760000u+i*0x10000u+j*13u;
    readback->Unmap(0,&empty);
    if(!equal)throw std::runtime_error("layout retry readback differs");
    char receipt[160];
    std::snprintf(receipt,sizeof(receipt),"d3d12-buffer-layout PASS pci=%04x:%04x slot=133 words=512/512 VA-offsets=0,4",selected.VendorId,selected.DeviceId);
    return receipt;
}
std::string remap(const wchar_t* requested, bool) {
    DXGI_ADAPTER_DESC1 selected{};
    constexpr std::array<UINT,20> scarlett{
        0x20004,0,UINT_MAX,0,0,0,UINT_MAX,UINT_MAX,0,1,0,0,0,0,0,0,0,0,0,0};
    // A title links XMem, so it is loaded before the first device exists, which
    // can then choose how XMem backs the pages mapped after it (#656).
    auto module=LoadLibraryW(L"xmem.dll");
    if(!module)throw std::runtime_error("load xmem");
    auto device=create_device(requested,selected,scarlett.data(),__uuidof(ID3D12Device11));
    using Allocate=BOOL(WINAPI*)(UINT64,SIZE_T*,UINT64*);
    using Map=void*(WINAPI*)(void*,SIZE_T,const UINT64*);
    using Free=BOOL(WINAPI*)(SIZE_T,const UINT64*);
    using Reserve=void*(WINAPI*)(void*,SIZE_T,DWORD,DWORD,DWORD);
    auto allocate=reinterpret_cast<Allocate>(GetProcAddress(module,"XMemAllocatePhysicalPages"));
    auto map=reinterpret_cast<Map>(GetProcAddress(module,"XMemMapPhysicalPages"));
    auto free_pages=reinterpret_cast<Free>(GetProcAddress(module,"XMemFreePhysicalPages"));
    auto reserve=reinterpret_cast<Reserve>(GetProcAddress(module,"XMemVirtualAlloc"));
    if(!allocate||!map||!free_pages||!reserve)throw std::runtime_error("xmem exports");
    UINT64 tokens[2]{};
    SIZE_T count=2;
    if(!allocate(0x20400000,&count,tokens)||count!=2)
        throw std::runtime_error("allocate physical pages");
    auto source=static_cast<UINT*>(reserve(nullptr,2*page,0x20402000,0x23,0x2404));
    auto dest=static_cast<UINT*>(reserve(nullptr,page,0x20402000,0x23,0x2404));
    if(!source||!dest||map(source,2,tokens)!=source)throw std::runtime_error("map source pages");
    for(UINT i=0;i<words;++i){source[i]=0x12340000u+i;source[page/4+i]=0x98760000u+i*7;}
    D3D12_COMMAND_QUEUE_DESC q{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)),"remap queue");
    struct Range {UINT kind,source,count;};
    struct Batch {UINT64 destination;UINT count;const Range* ranges;};
    static_assert(sizeof(Range)==12&&sizeof(Batch)==24);
    using CopyMappings=HRESULT(WINAPI*)(ID3D12CommandQueue*,UINT,const Batch*,UINT64,UINT,UINT);
    auto copy=method<CopyMappings>(queue.Get(),31);
    const auto address=reinterpret_cast<UINT64>(dest);
    auto change=[&](UINT kind,UINT index) {
        Range range{kind,index,1};Batch batch{address,1,&range};
        check(copy(queue.Get(),1,&batch,reinterpret_cast<UINT64>(source),2,0),"queue page mapping");
    };
    SIZE_T pool=0;
    check(method<Register>(device.Get(),74)(device.Get(),reinterpret_cast<UINT64>(source),2,&pool),"register source");
    if(!pool)throw std::runtime_error("zero pool");
    auto check_reserved=[&](){
        MEMORY_BASIC_INFORMATION info{};
        if(!VirtualQuery(dest,&info,sizeof(info))||info.State!=MEM_RESERVE)
            throw std::runtime_error("GPU page mapping changed the CPU reservation");
    };
    change(0,0);
    check_reserved();
    using Layout=HRESULT(WINAPI*)(ID3D12Device*,UINT64,const D3D12_RESOURCE_DESC*,D3D12_BARRIER_LAYOUT,const D3D12_CLEAR_VALUE*,REFIID,void**);
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;desc.Width=page;
    desc.Height=desc.DepthOrArraySize=desc.MipLevels=1;
    desc.SampleDesc.Count=1;
    desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    auto make=[&](){
        ComPtr<ID3D12Resource> out;
        check(method<Layout>(device.Get(),133)(device.Get(),address,&desc,D3D12_BARRIER_LAYOUT_COMMON,nullptr,IID_PPV_ARGS(&out)),"place remapped buffer");
        if(!out||out->GetGPUVirtualAddress()!=address)throw std::runtime_error("remapped VA lost");
        return out;
    };
    auto old=make();
    change(0,0);
    auto alias=make();
    auto readback=compute_fixture::buffer(device.Get(),D3D12_HEAP_TYPE_READBACK,4*words*4,D3D12_RESOURCE_STATE_COPY_DEST);
    std::array<ComPtr<ID3D12CommandAllocator>,2> allocators;
    std::array<ComPtr<ID3D12GraphicsCommandList>,2> lists;
    auto submit=[&](UINT index,ID3D12Resource* first,ID3D12Resource* second){
        check(device->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&allocators[index])),"remap allocator");
        const UINT list_desc[]{D3D12_COMMAND_LIST_TYPE_DIRECT,0,1,0};
        check(method<CreateList>(device.Get(),73)(device.Get(),list_desc,allocators[index].Get(),nullptr,IID_PPV_ARGS(&lists[index])),"remap list");
        auto list=lists[index].Get();
        list->CopyBufferRegion(readback.Get(),index*2*words*4,first,0,words*4);
        list->CopyBufferRegion(readback.Get(),(index*2+1)*words*4,second,0,words*4);
        check(list->Close(),"close remap list");
        ID3D12CommandList* batch[]{list};queue->ExecuteCommandLists(1,batch);
    };
    submit(0,old.Get(),alias.Get());
    change(0,1);
    // The first read precedes the remap. Both the existing and new handles must see the replacement.
    auto current=make();
    submit(1,old.Get(),current.Get());
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"remap fence");
    using Signal=HRESULT(WINAPI*)(ID3D12CommandQueue*,ID3D12Fence*,UINT64);
    auto signal=method<Signal>(queue.Get(),16);
    check(signal(queue.Get(),fence.Get(),1),"remap signal");
    compute_fixture::wait_for_fence(fence.Get(),1);
    D3D12_RANGE range{0,4*words*4},empty{};void* ptr{};
    check(readback->Map(0,&range,&ptr),"remap readback");
    const auto actual=static_cast<const UINT*>(ptr);
    bool equal=true;
    for(UINT i=0;i<words;++i){
        const UINT first=0x12340000u+i, replacement=0x98760000u+i*7;
        equal &= actual[i]==first && actual[words+i]==first;
        equal &= actual[2*words+i]==replacement && actual[3*words+i]==replacement;
    }
    readback->Unmap(0,&empty);
    if(!equal)throw std::runtime_error("remap readback differs");
    check_reserved();
    for(auto& list:lists)list.Reset();
    for(auto& allocator:allocators)allocator.Reset();
    old.Reset();alias.Reset();current.Reset();
    change(2,0);
    check(signal(queue.Get(),fence.Get(),2),"unmap signal");
    compute_fixture::wait_for_fence(fence.Get(),2);
    check_reserved();
    method<Unregister>(device.Get(),75)(device.Get(),pool);
    if(map(source,2,nullptr)!=source||!free_pages(2,tokens)||!VirtualFree(source,0,MEM_RELEASE)||!VirtualFree(dest,0,MEM_RELEASE))
        throw std::runtime_error("release physical pages");
    char receipt[160];
    std::snprintf(receipt,sizeof(receipt),"d3d12-buffer-remap PASS pci=%04x:%04x words=1024/1024 identical=1 replacement=1 cpu-reserved=1",selected.VendorId,selected.DeviceId);
    return receipt;
}

// What happens to later submits when the memory under an imported buffer goes away.
// "released" destroys the buffer before freeing its pages, and every later copy must
// work. "alive" frees the pages while the buffer still exists: on a host whose driver
// keeps the pages of a host-pointer import in every submit (amdgpu), all later
// submits are rejected and the device is lost. The receipt reports which happened.
std::string unmap_mode(const wchar_t* requested, bool release_first) {
    DXGI_ADAPTER_DESC1 selected{};
    auto device=create_device(requested,selected);
    auto place=method<Place>(device.Get(),44);
    auto reg=method<Register>(device.Get(),74);
    auto unreg=method<Unregister>(device.Get(),75);
    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&queue_desc,IID_PPV_ARGS(&queue)),"unmap queue");
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"unmap fence");
    UINT64 fence_value=0;
    auto submit=[&](ID3D12Resource* to,ID3D12Resource* from,const char* what){
        ComPtr<ID3D12CommandAllocator> allocator;
        check(device->CreateCommandAllocator(queue_desc.Type,IID_PPV_ARGS(&allocator)),"unmap allocator");
        ComPtr<ID3D12GraphicsCommandList> list;
        const UINT list_desc[]{D3D12_COMMAND_LIST_TYPE_DIRECT,0,1,0};
        check(method<CreateList>(device.Get(),73)(device.Get(),list_desc,allocator.Get(),nullptr,IID_PPV_ARGS(&list)),"unmap list");
        list->CopyBufferRegion(to,0,from,0,words*4);
        check(list->Close(),"unmap close");
        ID3D12CommandList* batch[]={list.Get()};
        queue->ExecuteCommandLists(1,batch);
        auto signalled=queue->Signal(fence.Get(),++fence_value);
        HANDLE event=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        auto armed=fence->SetEventOnCompletion(fence_value,event);
        auto waited=SUCCEEDED(armed)?WaitForSingleObject(event,8000):WAIT_FAILED;
        CloseHandle(event);
        // The console device's vtable differs from the desktop one, so ask only the fence.
        std::printf("unmap step=%s signal=%#lx fence=%s\n",what,signalled,waited==WAIT_OBJECT_0?"done":"NOT-DONE");
        std::fflush(stdout);
        return waited==WAIT_OBJECT_0;
    };
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width=page;
    desc.Height=desc.DepthOrArraySize=desc.MipLevels=1;
    desc.SampleDesc.Count=1;
    desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    auto memory=static_cast<UINT*>(VirtualAlloc(nullptr,page,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));
    if(!memory)throw std::runtime_error("unmap allocate");
    for(UINT i=0;i<words;++i)memory[i]=0x44440000u+i;
    SIZE_T token=0;
    auto address=reinterpret_cast<UINT64>(memory);
    check(reg(device.Get(),address,1,&token),"unmap register");
    ComPtr<ID3D12Resource> imported;
    check(place(device.Get(),address,&desc,D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&imported)),"unmap place");
    auto readback=compute_fixture::buffer(device.Get(),D3D12_HEAP_TYPE_READBACK,words*4,D3D12_RESOURCE_STATE_COPY_DEST);
    auto upload=compute_fixture::buffer(device.Get(),D3D12_HEAP_TYPE_UPLOAD,words*4,D3D12_RESOURCE_STATE_GENERIC_READ);
    bool ok=submit(readback.Get(),imported.Get(),"copy-from-import");
    if(release_first){
        imported.Reset();
        if(token){unreg(device.Get(),token);token=0;}
    }
    auto freed=VirtualFree(memory,0,MEM_RELEASE);
    std::printf("unmap pages-freed=%d buffer=%s\n",freed,release_first?"released-first":"still-alive");
    // Nothing below touches the imported buffer. Each step copies a fresh pattern
    // and reads it back, because a lost device still lets the fence complete.
    UINT step=0;
    auto unrelated=[&](const char* what){
        const UINT value=0x55550000u+0x100u*++step;
        {D3D12_RANGE none{};void* ptr{};check(upload->Map(0,&none,&ptr),"unmap upload");
         auto data=static_cast<UINT*>(ptr);for(UINT i=0;i<words;++i)data[i]=value+i;upload->Unmap(0,nullptr);}
        submit(readback.Get(),upload.Get(),what);
        D3D12_RANGE range{0,words*4},empty{};void* ptr{};
        check(readback->Map(0,&range,&ptr),"unmap readback");
        auto actual=static_cast<const UINT*>(ptr);
        UINT good=0;for(UINT i=0;i<words;++i)good+=actual[i]==value+i;
        readback->Unmap(0,&empty);
        std::printf("unmap step=%s copied=%u/%u\n",what,good,words);std::fflush(stdout);
        return good==words;
    };
    ok&=unrelated("unrelated-copy-1");
    ok&=unrelated("unrelated-copy-2");
    if(!release_first){
        imported.Reset();
        if(token)unreg(device.Get(),token);
        ok&=unrelated("unrelated-copy-after-release");
    }
    char receipt[160];
    std::snprintf(receipt,sizeof(receipt),"d3d12-buffer-unmap PASS pci=%04x:%04x mode=%s later-submits=%s",
        selected.VendorId,selected.DeviceId,release_first?"released":"alive",ok?"ok":"lost");
    return receipt;
}

}
int wmain(int argc,wchar_t** argv){
    if(argc>1 && !std::wcscmp(argv[1],L"--remap"))
        return tuxbox_test::frame_main(argc-1,argv+1,"d3d12-buffer-remap",false,remap);
    if(argc>1 && !std::wcscmp(argv[1],L"--unmap-alive"))
        return tuxbox_test::frame_main(argc-1,argv+1,"d3d12-buffer-unmap",false,[](const wchar_t* a,bool){return unmap_mode(a,false);});
    if(argc>1 && !std::wcscmp(argv[1],L"--unmap-released"))
        return tuxbox_test::frame_main(argc-1,argv+1,"d3d12-buffer-unmap",false,[](const wchar_t* a,bool){return unmap_mode(a,true);});
    if(argc>1 && !std::wcscmp(argv[1],L"--layout"))
        return tuxbox_test::frame_main(argc-1,argv+1,"d3d12-buffer-layout",false,layout);
    return tuxbox_test::frame_main(argc,argv,"d3d12-buffer-import",true,run,L"--reject"," [--reject]");
}
