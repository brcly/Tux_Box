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
//
// A scatter of a texture the batch only may write is gated: `gate` is a list's
// heap write bitmap (`tuxbox_dxbc::heap_writes`), and the texture's pages are
// written only when bit `gateBit` or the unknown bit 0 is set. Otherwise the
// image holds the bytes gathered when the batch began, and writing them back
// could cover what another image wrote over the same pages since.
ByteAddressBuffer table : register(t0);
ByteAddressBuffer source : register(t1);
RWByteAddressBuffer target : register(u0);
ByteAddressBuffer gate : register(t2);
cbuffer Copy : register(b0) {
    uint count; uint groupsX; uint pageBase; uint footBase; uint gather;
    uint separable; uint low; uint columns; uint runBytes; uint rowBytes; uint pitch;
    uint gateBit;
}

// `gateBit` for a move nothing gates.
static const uint UNGATED = 0xffffffffu;

// Words in a run-table record; `detile::CHUNK` bytes.
static const uint CHUNK_WORDS = 16;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (gateBit != UNGATED) {
        uint named = gate.Load((gateBit >> 5) * 4) >> (gateBit & 31u);
        if (((gate.Load(0) | named) & 1u) == 0) return;
    }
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
