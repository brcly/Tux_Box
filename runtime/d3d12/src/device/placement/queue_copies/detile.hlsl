// One thread moves one 32-bit word of a run between a mip's Xbox page order
// and its linear footprint. Gather reads page order and writes the footprint;
// scatter the reverse. Adjacent threads move adjacent words of a run, so a
// wave's stores to the pages are contiguous: page memory is often host memory
// imported over the bus, where a wave of scattered 4-byte stores was about 20
// times slower than contiguous ones.
//
// Separable: the table holds each run's column term and then each row's row
// term (`tuxbox_xg_layout::MipAddresses`), and a run's page offset is
// (column & ~low) + (row & ~low) + ((column ^ row) & low).
// Otherwise each record is a run of at most `CHUNK` bytes: page offset,
// footprint offset, bytes.
ByteAddressBuffer table : register(t0);
ByteAddressBuffer source : register(t1);
RWByteAddressBuffer target : register(u0);
cbuffer Copy : register(b0) {
    uint count; uint groupsX; uint pageBase; uint footBase; uint gather;
    uint separable; uint low; uint columns; uint runBytes; uint rowBytes; uint pitch;
}

// Words in a run-table record; `detile::CHUNK` bytes.
static const uint CHUNK_WORDS = 16;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x + id.y * groupsX * 64;
    uint words = separable != 0 ? runBytes / 4 : CHUNK_WORDS;
    uint index = i / words;
    uint word = i - index * words;
    if (index >= count) return;
    uint page, foot, bytes;
    if (separable != 0) {
        uint y = index / columns;
        uint q = index - y * columns;
        uint c = table.Load(q * 4);
        uint r = table.Load((columns + y) * 4);
        page = pageBase + (c & ~low) + (r & ~low) + ((c ^ r) & low);
        foot = footBase + y * pitch + q * runBytes;
        bytes = min(runBytes, rowBytes - q * runBytes);
    } else {
        uint3 run = table.Load3(index * 12);
        page = pageBase + run.x;
        foot = footBase + run.y;
        bytes = run.z;
    }
    uint b = word * 4;
    if (b >= bytes) return;
    uint from = gather != 0 ? page : foot;
    uint to = gather != 0 ? foot : page;
    target.Store(to + b, source.Load(from + b));
}
