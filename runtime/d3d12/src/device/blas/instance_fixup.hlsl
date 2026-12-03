// The table and records contain GPU virtual addresses encoded least-significant
// DWORD first. All other fields keep their exact guest representation. After
// the sorted (title address, host address) pairs come sorted [start, end)
// ranges of title memory where no structure exists unless a pair names it.
ByteAddressBuffer instances : register(t0);
ByteAddressBuffer addresses : register(t1);
RWByteAddressBuffer outputRecords : register(u0);
cbuffer Bounds : register(b0) { uint instanceCount; uint groupsX; }

bool below(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x + id.y * groupsX * 64;
    if (i >= instanceCount) return;
    uint base = i * 64;
    outputRecords.Store4(base, instances.Load4(base));
    outputRecords.Store4(base + 16, instances.Load4(base + 16));
    outputRecords.Store4(base + 32, instances.Load4(base + 32));
    uint4 last = instances.Load4(base + 48);
    uint pairs = addresses.Load(0);
    uint lo = 0, hi = pairs;
    bool found = false;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        uint4 entry = addresses.Load4(16 + mid * 16);
        if (all(entry.xy == last.zw)) { last.zw = entry.zw; found = true; break; }
        if (below(entry.xy, last.zw)) lo = mid + 1;
        else hi = mid;
    }
    if (!found) {
        // The last range starting at or below the address.
        uint ranges = 16 + pairs * 16;
        lo = 0;
        hi = addresses.Load(8);
        while (lo < hi) {
            uint mid = lo + (hi - lo) / 2;
            if (below(last.zw, addresses.Load2(ranges + mid * 16))) hi = mid;
            else lo = mid + 1;
        }
        // Title memory holds no structure the host can traverse: a null
        // structure makes the instance inactive.
        if (lo != 0 && below(last.zw, addresses.Load4(ranges + (lo - 1) * 16).zw)) last.zw = uint2(0, 0);
    }
    outputRecords.Store4(base + 48, last);
}
