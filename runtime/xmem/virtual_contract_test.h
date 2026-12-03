// Guest-visible metadata and bounded addresses for translated Xbox pages.
static int virtual_contract(void)
{
    const SIZE_T page = 65536;
    const DWORD large = 0x20400000u;
    const DWORD graphics = PAGE_READONLY | 0x2000u;
    const UINT64 tag = XMemMakeTag(0x41317a24u); /* A1z$ */
    XMEM_VIRTUAL_INFO q = {0};
    HANDLE self = GetCurrentProcess();
    BYTE *base = XMemVirtualAlloc(NULL, 3 * page, MEM_RESERVE | MEM_COMMIT | large, 7 | tag, graphics);
    REQUIRE(base && (UINT_PTR)base <= UINT32_MAX - (3 * page - 1));
    REQUIRE(XMemVirtualQuery(self, base, &q));
    REQUIRE(q.memory.AllocationBase == base && q.memory.RegionSize == 3 * page);
    REQUIRE(q.memory.AllocationProtect == graphics && q.memory.Protect == graphics);
    REQUIRE(q.memory.State == (MEM_COMMIT | large) && q.console_flags == (7 | tag));
    REQUIRE(q.console_tag == ((UINT64)0x247a3141u << 32 | (tag >> 40)));
    MEMORY_BASIC_INFORMATION host;
    REQUIRE(VirtualQuery(base, &host, sizeof host) == sizeof host && host.Protect == PAGE_READONLY);
    REQUIRE(VirtualFree(base, 0, MEM_RELEASE));

    // Adjacent, equally protected host pages must remain separate when their tags differ.
    base = XMemVirtualAlloc(NULL, 3 * page, MEM_RESERVE | large, 1, PAGE_READWRITE);
    REQUIRE(base && XMemVirtualAlloc(base, page, MEM_COMMIT, 1, PAGE_READWRITE) == base);
    REQUIRE(XMemVirtualAlloc(base + page + 37, 1, MEM_COMMIT, 1 | tag, PAGE_READWRITE) == base + page);
    REQUIRE(XMemVirtualQuery(self, base, &q) && q.memory.RegionSize == page && !q.console_tag);
    REQUIRE(XMemVirtualQuery(self, base + page, &q) && q.memory.RegionSize == page);
    REQUIRE(q.memory.State == (MEM_COMMIT | large) && q.console_flags == (1 | tag));
    REQUIRE(XMemVirtualQuery(self, base + 2 * page, &q) && q.memory.State == (MEM_RESERVE | large));
    REQUIRE(!q.console_tag && q.console_flags == 1);
    REQUIRE(VirtualFree(base, 0, MEM_RELEASE));
    REQUIRE(XMemVirtualQuery(self, base, &q) && q.memory.State == MEM_FREE);
    REQUIRE(VirtualAlloc(base, 3 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) == base);
    REQUIRE(XMemVirtualQuery(self, base + page, &q) && q.memory.State == MEM_COMMIT && !q.console_tag);
    REQUIRE(VirtualFree(base, 0, MEM_RELEASE));

    base = XMemVirtualAlloc(NULL, page, MEM_RESERVE | 0x40000u, 7, PAGE_NOACCESS);
    REQUIRE(base && (UINT_PTR)base <= UINT32_MAX - (page - 1) && !((UINT_PTR)base % (2u << 20)));
    REQUIRE(XMemVirtualQuery(self, base, &q) && q.console_flags == 7 && q.memory.State == MEM_RESERVE);
    REQUIRE(XMemVirtualAlloc(base, page, 0x4000u | MEM_RESERVE | MEM_COMMIT | large, 7 | tag, graphics) == base);
    REQUIRE(XMemVirtualQuery(self, base, &q) && q.console_flags == (7 | tag) && q.memory.Protect == graphics);
    REQUIRE(VirtualFree(base, 0, MEM_RELEASE));
    REQUIRE(!XMemVirtualAlloc((void *)(UINT_PTR)0x100000000ull, page,
                              MEM_RESERVE | MEM_COMMIT | large, 7, graphics));
    UINT64 physical[2];
    SIZE_T n = 1;
    REQUIRE(XMemAllocatePhysicalPages(large | tag, &n, physical) && n == 1);
    REQUIRE(XMemAllocatePhysicalPages(large, &n, physical + 1) && n == 1);
    base = XMemVirtualAlloc(NULL, 2 * page, MEM_RESERVE | large, 0x21, PAGE_READWRITE);
    REQUIRE(base && XMemMapPhysicalPages(base, 2, physical) == base);
    REQUIRE(XMemVirtualQuery(self, base, &q) && q.console_flags == (tag | 0x21) && q.memory.RegionSize == page);
    REQUIRE(XMemVirtualQuery(self, base + page, &q) && q.console_flags == 0x21 && !q.console_tag);
    REQUIRE(XMemFreePhysicalPages(2, physical) && VirtualFree(base, 0, MEM_RELEASE));
    return 0;
}
