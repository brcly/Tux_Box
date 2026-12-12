// Digest a mip in 4 KiB chunks, as `placement::digest` does on the CPU:
// thread 4c + l mixes lane l of chunk c and stores it at
// outputOffset + 32c + 8l. The CPU folds the chunks. A 64-bit lane is kept
// as its (low, high) 32-bit halves: shader model 5 has no 64-bit integers.
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer chunks : register(u0);
cbuffer Mip : register(b0) { uint sourceOffset; uint bytes; uint outputOffset; }

uint2 add64(uint2 a, uint2 b) {
    uint low = a.x + b.x;
    return uint2(low, a.y + b.y + (low < a.x ? 1u : 0u));
}

// The full 64-bit product of two 32-bit words.
uint2 wide(uint x, uint y) {
    uint xl = x & 0xffffu, xh = x >> 16, yl = y & 0xffffu, yh = y >> 16;
    uint ll = xl * yl, lh = xl * yh, hl = xh * yl, hh = xh * yh;
    uint middle = (ll >> 16) + (lh & 0xffffu) + (hl & 0xffffu);
    return uint2((ll & 0xffffu) | (middle << 16), hh + (lh >> 16) + (hl >> 16) + (middle >> 16));
}

// The low 64 bits of a 64-bit product.
uint2 mul64(uint2 a, uint2 b) {
    uint2 product = wide(a.x, b.x);
    product.y += a.x * b.y + a.y * b.x;
    return product;
}

uint2 rotate31(uint2 a) {
    return uint2((a.x << 31) | (a.y >> 1), (a.y << 31) | (a.x >> 1));
}

// `digest::round`: rotate_left(lane + word * SECOND, 31) * FIRST.
uint2 round64(uint2 lane, uint2 word) {
    uint2 first = uint2(0x85ebca87u, 0x9e3779b1u);
    uint2 second = uint2(0x27d4eb4fu, 0xc2b2ae3du);
    return mul64(rotate31(add64(lane, mul64(word, second))), first);
}

uint2 seed(uint lane) {
    if (lane == 0) return uint2(0x85a308d3u, 0x243f6a88u);
    if (lane == 1) return uint2(0x03707344u, 0x13198a2eu);
    if (lane == 2) return uint2(0x299f31d0u, 0xa4093822u);
    return uint2(0xec4e6c89u, 0x082efa98u);
}

// The mip's 32-bit word at byte `at`, zero past its end.
uint word32(uint at) {
    if (at >= bytes) return 0;
    uint value = source.Load(sourceOffset + at);
    uint left = bytes - at;
    if (left < 4) value &= (1u << (left * 8)) - 1;
    return value;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint chunk = id.x >> 2;
    uint lane = id.x & 3;
    if (chunk >= (bytes + 4095) / 4096) return;
    uint start = chunk * 4096;
    uint blocks = (min(bytes - start, 4096u) + 31) / 32;
    uint2 value = seed(lane);
    for (uint block = 0; block < blocks; block++) {
        uint at = start + block * 32 + lane * 8;
        value = round64(value, uint2(word32(at), word32(at + 4)));
    }
    chunks.Store2(outputOffset + chunk * 32 + lane * 8, value);
}
