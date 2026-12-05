// Put specified pixel quads in one compute group. A high bit in the upper
// endpoint marks a missing lane. Bit 30 excludes a live lane from reductions.
StructuredBuffer<uint4> launch : register(t0);
RWStructuredBuffer<uint4> result : register(u0);

uint wordMask(uint word, uint lo, uint hi) {
    if (word < (lo >> 5) || word > (hi >> 5)) return 0;
    int offset = clamp(int(lo - (word << 5)), 0, 31);
    int width = min(int(hi - lo + 1), 32 - offset);
    return width == 32 ? ~0u : ((1u << (width & 31)) - 1) << offset;
}

#ifndef SCARLETT_REPLAY
groupshared uint minLo, maxHi, combinedA, combinedB;
#else
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
#endif
[numthreads(GUEST_WIDTH, 1, 1)]
void main(uint id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint4 data = launch[id];
    bool active = (data.y >> 31) == 0;
    bool contributes = active && (data.y & 0x40000000u) == 0;
    data.y &= 0x3fffffffu;
#ifdef SCARLETT_REPLAY
    uint lo = WaveActiveMin(contributes ? data.x : ~0u);
    uint hi = WaveActiveMax(contributes ? data.y : 0);
    uint2 combined = WaveActiveBitOr(contributes ? data.zw : uint2(0, 0));
#else
    if (lane == 0) {
        minLo = ~0u;
        maxHi = combinedA = combinedB = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (contributes) {
        InterlockedMin(minLo, data.x);
        InterlockedMax(maxHi, data.y);
        InterlockedOr(combinedA, data.z);
        InterlockedOr(combinedB, data.w);
    }
    GroupMemoryBarrierWithGroupSync();
    uint lo = minLo, hi = maxHi;
    uint2 combined = uint2(combinedA, combinedB);
#endif
    uint2 wave = data.zw & combined & uint2(wordMask(0, lo, hi), wordMask(1, lo, hi));
    uint2 local = data.zw & uint2(wordMask(0, data.x, data.y), wordMask(1, data.x, data.y));
    result[id] = active ? uint4(wave, local) : uint4(0, 0, 0, 0);
}
