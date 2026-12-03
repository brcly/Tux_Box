// One thread moves one run of whole 32-bit words between a mip's Xbox page
// order and its linear footprint. Gather reads page order and writes the
// footprint; scatter the reverse.
//
// Separable: the table holds each run's column term and then each row's row
// term (`tuxbox_xg_layout::MipAddresses`), and a run's page offset is
// (column & ~low) + (row & ~low) + ((column ^ row) & low).
// Otherwise each record is a run: page offset, footprint offset, bytes.
ByteAddressBuffer table : register(t0);
ByteAddressBuffer source : register(t1);
RWByteAddressBuffer target : register(u0);
cbuffer Copy : register(b0) {
    uint count; uint groupsX; uint pageBase; uint footBase; uint gather;
    uint separable; uint low; uint columns; uint runBytes; uint rowBytes; uint pitch;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x + id.y * groupsX * 64;
    if (i >= count) return;
    uint page, foot, bytes;
    if (separable != 0) {
        uint y = i / columns;
        uint q = i - y * columns;
        uint c = table.Load(q * 4);
        uint r = table.Load((columns + y) * 4);
        page = pageBase + (c & ~low) + (r & ~low) + ((c ^ r) & low);
        foot = footBase + y * pitch + q * runBytes;
        bytes = min(runBytes, rowBytes - q * runBytes);
    } else {
        uint3 run = table.Load3(i * 12);
        page = pageBase + run.x;
        foot = footBase + run.y;
        bytes = run.z;
    }
    uint from = gather != 0 ? page : foot;
    uint to = gather != 0 ? foot : page;
    for (uint b = 0; b < bytes; b += 4) target.Store(to + b, source.Load(from + b));
}
