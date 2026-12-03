// Exercise the guest-facing physical cluster contract through the normal page exports.
static int physical_cluster_contracts(void)
{
    enum { page = 65536, group = 32, count = 2 * group };
    const UINT64 clustered = 0x20000000, guard = UINT64_MAX;
    UINT64 storage[count + 2] = {guard}, *tokens = storage + 1;
    storage[count + 1] = guard;
    SIZE_T n = group - 1;
    tokens[0] = guard;
    REQUIRE(!XMemAllocatePhysicalPages(clustered, &n, tokens));
    REQUIRE(GetLastError() == ERROR_INVALID_PARAMETER && n == group - 1 && tokens[0] == guard);

    // A nonclustered allocation can leave the next PFN unaligned.
    UINT64 ordinary;
    n = 1;
    REQUIRE(XMemAllocatePhysicalPages(0x80, &n, &ordinary) && n == 1);
    n = count;
    REQUIRE(XMemAllocatePhysicalPages(clustered | 0x180, &n, tokens) && n == count);
    REQUIRE(storage[0] == guard && storage[count + 1] == guard);
    for (unsigned i = 0; i < count; ++i) {
        if (i % group == 0) REQUIRE(tokens[i] % (16 * group) == 0);
        else REQUIRE(tokens[i] == tokens[i - 1] + 16);
        REQUIRE(tokens[i] != ordinary);
    }

    BYTE *small = XMemVirtualAlloc(NULL, count * page, MEM_RESERVE | 0x20400000, 0x21, PAGE_READWRITE);
    BYTE *large = XMemVirtualAlloc(NULL, count * page, MEM_RESERVE | 0x20000000, 0x21, PAGE_READONLY);
    REQUIRE(small && large && (UINT_PTR)large % (group * page) == 0);
    REQUIRE(XMemMapPhysicalPages(small, count, tokens) == small);
    UINT64 heads[] = {tokens[group], tokens[0]};
    REQUIRE(!XMemMapPhysicalPages(large, 1, tokens + 1));
    REQUIRE(!XMemMapPhysicalPages(large + page, 1, heads));
    REQUIRE(!XMemMapPhysicalPages(large + group * page, 2, heads));
    void *scatter[] = {large};
    REQUIRE(!XMemMapPhysicalPagesScatter(scatter, 1, heads));
    MEMORY_BASIC_INFORMATION region;
    REQUIRE(XMemMapPhysicalPages(large, 1, heads) == large);
    REQUIRE(VirtualQuery(large, &region, sizeof region) && region.Protect == PAGE_READONLY);
    REQUIRE(XMemMapPhysicalPages(large, 2, heads) == large);
    REQUIRE(VirtualQuery(large, &region, sizeof region) && region.Protect == PAGE_READONLY);
    for (unsigned i = 0; i < count; ++i) {
        small[i * page + 23] = (BYTE)(i + 17);
        REQUIRE(large[(i ^ group) * page + 23] == i + 17);
    }
    typedef BOOL (WINAPI *Acquire)(UINT64, UINT64, UINT64 *, UINT64 *);
    typedef void (WINAPI *Release)(UINT64);
    HMODULE xmem = GetModuleHandleW(L"xmem.dll");
    Acquire acquire = (Acquire)GetProcAddress(xmem, "TuxBoxAcquirePhysicalBacking");
    Release release = (Release)GetProcAddress(xmem, "TuxBoxReleasePhysicalBacking");
    UINT64 backing = 0, hold = 0;
    REQUIRE(acquire && release && acquire((UINT_PTR)large, page, &backing, &hold));
    BYTE *host = (BYTE *)(UINT_PTR)backing;
    REQUIRE(VirtualQuery(host, &region, sizeof region) && region.Protect == PAGE_READWRITE);
    host[42] = 85;
    REQUIRE(large[42] == 85 && small[group * page + 42] == 85);
    release(hold);
    REQUIRE(XMemMapPhysicalPages(large, 1, tokens) == large);
    REQUIRE(large[23] == small[23] && large[group * page + 23] == small[23]);
    REQUIRE(XMemFreePhysicalPages(1, tokens + 1));
    REQUIRE(page_state(large, MEM_RESERVE) && page_state(large + (count - 1) * page, MEM_RESERVE));
    REQUIRE(!XMemMapPhysicalPages(large, 1, tokens));
    REQUIRE(small[23] == 17 && page_state(small + page, MEM_RESERVE));
    REQUIRE(XMemMapPhysicalPages(small, 1, NULL) == small);
    REQUIRE(XMemMapPhysicalPages(small + 2 * page, count - 2, NULL) == small + 2 * page);
    REQUIRE(VirtualFree(large, 0, MEM_RELEASE) && VirtualFree(small, 0, MEM_RELEASE));
    REQUIRE(XMemFreePhysicalPages(1, &ordinary));
    REQUIRE(XMemFreePhysicalPages(1, tokens + count - 1));
    REQUIRE(XMemFreePhysicalPages(count - 3, tokens + 2));
    REQUIRE(XMemFreePhysicalPages(1, tokens));
    return 0;
}
