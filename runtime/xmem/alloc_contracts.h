// Exercise alignment, backing-page accounting and pool reuse through the guest ABI.
static int alloc_cpu_contracts(void)
{
    const struct {
        UINT64 attributes;
        SIZE_T bytes, alignment, extent;
    } cases[] = {
        {0x8000, 0x20001, 0x200000, 0x200000},
        {0x8000, 73, 0x200000, 0x200000},
        {0x11000000, 73, 0x200000, 4096},
        {0x12004000, 0x20001, 0x40000, 0x30000},
        {0x13000000, 0x20001, 0x80000, 0x21000},
        {0x208004000ULL, 1024, 0x10000, 0x10000},
    };
    XMEM_WORKING_SET_STATISTICS before, now;
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &before));
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        BYTE *p = XMemAllocDefault(cases[i].bytes, cases[i].attributes);
        REQUIRE(p && !((UINT_PTR)p & (cases[i].alignment - 1)));
        REQUIRE(!(cases[i].attributes & (1ULL << 33)) || (UINT_PTR)p + cases[i].bytes <= 1ULL << 32);
        XMEM_VIRTUAL_INFO query;
        const DWORD page_bits[] = {0, 0x20400000u, 0x20000000u};
        REQUIRE(XMemVirtualQuery(GetCurrentProcess(), p, &query));
        REQUIRE(query.memory.AllocationBase == p && query.memory.RegionSize == cases[i].extent);
        REQUIRE(query.memory.State == (MEM_COMMIT | page_bits[(cases[i].attributes >> 14) & 3]));
        REQUIRE(query.memory.Protect == PAGE_READWRITE && query.console_flags == 1);
        p[0] = 10; p[cases[i].bytes - 1] = 20;
        REQUIRE(p[0] == 10 && p[cases[i].bytes - 1] == 20);
        REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
        REQUIRE(now.GameUsed - before.GameUsed == cases[i].extent);
        UINT64 optimal = before.GameLimit == before.GpuOptimalBandwidthLimit ? cases[i].extent : 0;
        REQUIRE(now.GpuOptimalBandwidthUsed - before.GpuOptimalBandwidthUsed == optimal);
        XMemFreeDefault(p, cases[i].attributes);
        REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
        REQUIRE(now.GameUsed == before.GameUsed && now.GpuOptimalBandwidthUsed == before.GpuOptimalBandwidthUsed);
    }
    // A new direct allocation can immediately reuse a raw-freed virtual reservation.
    BYTE *previous = XMemVirtualAlloc(NULL, 65536, MEM_RESERVE | MEM_COMMIT, 1, PAGE_READWRITE);
    REQUIRE(previous && VirtualFree(previous, 0, MEM_RELEASE));
    BYTE *replacement = XMemAllocDefault(65536, 0xe0004000);
    REQUIRE(replacement && XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
    REQUIRE(now.GameUsed == before.GameUsed + 65536);
    XMemFreeDefault(replacement, 0xe0004000);
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
    REQUIRE(now.GameUsed == before.GameUsed && now.GpuOptimalBandwidthUsed == before.GpuOptimalBandwidthUsed);
    return 0;
}

static int alloc_graphics_contracts(void)
{
    const UINT64 small = 0x60004000, large = 0x6d004000, other = 0x80004000;
    BYTE *pieces[1024];
    XMEM_POOL_STATS stats = {0};
    stats.size = sizeof stats;
    XMEM_WORKING_SET_STATISTICS before, now;
    REQUIRE(XMemSetAllocationHysteresis(3, FALSE, 0));
    REQUIRE(XMemSetAllocationHysteresis(3, TRUE, 0));
    REQUIRE(XMemSetAllocationHysteresis(4, FALSE, 0));
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &before));
    REQUIRE(XMemGetAllocationStatistics(3, FALSE, &stats));
    DWORD commits = stats.commits, decommits = stats.decommits;
    REQUIRE(XMemGetAllocationStatistics(3, TRUE, &stats));
    DWORD large_commits = stats.commits;
    REQUIRE(XMemGetAllocationStatistics(4, FALSE, &stats));
    DWORD other_commits = stats.commits;

    for (unsigned i = 0; i < 1024; ++i) {
        pieces[i] = XMemAlloc(256, small);
        REQUIRE(pieces[i] && !((UINT_PTR)pieces[i] & 255));
        pieces[i][255] = (BYTE)i;
    }
    XMEM_VIRTUAL_INFO query;
    REQUIRE(XMemVirtualQuery(GetCurrentProcess(), pieces[511], &query));
    REQUIRE(query.memory.Protect == (PAGE_READWRITE | 0x22000u) && query.console_flags == 3);
    REQUIRE(query.memory.State == (MEM_COMMIT | 0x20400000u));
    REQUIRE(XMemGetAllocationStatistics(3, FALSE, &stats));
    REQUIRE(stats.commits == commits + 1 && stats.cached == 0);
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
    UINT64 block = now.GameUsed - before.GameUsed;
    REQUIRE(block >= sizeof pieces / sizeof pieces[0] * 256 && block <= stats.extent);
    REQUIRE(now.GpuOptimalBandwidthUsed - before.GpuOptimalBandwidthUsed == block);
    BYTE *aligned = XMemAllocDefault(17, large), *distinct = XMemAllocDefault(256, other);
    BYTE *by_size = XMemAllocDefault(3841, small);
    REQUIRE(aligned && !((UINT_PTR)aligned & 8191) && distinct && by_size);
    REQUIRE(XMemGetAllocationStatistics(3, TRUE, &stats) && stats.commits == large_commits + 1);
    REQUIRE(XMemGetAllocationStatistics(4, FALSE, &stats) && stats.commits == other_commits + 1);
    XMemFreeDefault(aligned, large);
    XMemFreeDefault(distinct, other);
    XMemFreeDefault(by_size, small);
    for (unsigned i = 0; i < 1024; ++i) {
        REQUIRE(pieces[i][255] == (BYTE)i);
        XMemFree(pieces[i], small);
    }
    REQUIRE(XMemGetAllocationStatistics(3, FALSE, &stats));
    REQUIRE(stats.decommits == decommits + 1 && stats.cached == 0);
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
    REQUIRE(now.GameUsed == before.GameUsed && now.GpuOptimalBandwidthUsed == before.GpuOptimalBandwidthUsed);

    REQUIRE(XMemSetAllocationHysteresis(3, FALSE, block));
    REQUIRE(XMemPreallocateFreeSpace(3, FALSE));
    REQUIRE(XMemGetAllocationStatistics(3, FALSE, &stats) && stats.cached == block);
    commits = stats.commits;
    BYTE *cached = XMemAllocDefault(32, small);
    REQUIRE(cached && XMemGetAllocationStatistics(3, FALSE, &stats));
    REQUIRE(stats.commits == commits && stats.cached == 0);
    XMemFreeDefault(cached, small);
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
    REQUIRE(now.GameUsed - before.GameUsed == block && now.GpuOptimalBandwidthUsed - before.GpuOptimalBandwidthUsed == block);
    REQUIRE(XMemSetAllocationHysteresis(3, FALSE, 0));
    REQUIRE(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &now));
    REQUIRE(now.GameUsed == before.GameUsed && now.GpuOptimalBandwidthUsed == before.GpuOptimalBandwidthUsed);
    return 0;
}
