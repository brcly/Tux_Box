// Read 48 bytes through one view, with indices known to the compiler and
// indices that arrive in a root constant.
#ifdef VIEW_SRV
ByteAddressBuffer view : register(t0);
uint4 row(uint index) { return view.Load4(16 * index); }
#else
cbuffer View : register(b0) { uint4 values[4096]; };
uint4 row(uint index) { return values[index]; }
#endif
cbuffer Start : register(b1) { uint first; };
RWByteAddressBuffer result : register(u0);

// The fourth row of each set starts just past the 48 bytes.
[numthreads(1, 1, 1)]
void main() {
    [unroll] for (uint i = 0; i < 4; ++i) {
        result.Store4(16 * i, row(i));
        result.Store4(64 + 16 * i, row(first + i));
    }
}

struct Vertex {
    float4 position : SV_Position;
    nointerpolation uint4 fixed[3] : FIXED;
    nointerpolation uint4 dynamic[3] : DYNAMIC;
};

Vertex corner(uint index) {
    const float2 corners[] = {float2(-1, -1), float2(-1, 3), float2(3, -1)};
    Vertex v;
    v.position = float4(corners[index], 0.5, 1);
    [unroll] for (uint i = 0; i < 3; ++i) {
        v.fixed[i] = row(i);
        v.dynamic[i] = row(first + i);
    }
    return v;
}

Vertex vertex(uint index : SV_VertexID) { return corner(index); }

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void mesh(out vertices Vertex verts[3], out indices uint3 faces[1]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; ++i) verts[i] = corner(i);
    faces[0] = uint3(0, 1, 2);
}

// Every pixel stores the same words, so their order does not matter.
void pixel(Vertex v) {
    [unroll] for (uint i = 0; i < 3; ++i) {
        result.Store4(16 * i, v.fixed[i]);
        result.Store4(48 + 16 * i, v.dynamic[i]);
        result.Store4(96 + 16 * i, row(i));
        result.Store4(144 + 16 * i, row(first + i));
    }
}
