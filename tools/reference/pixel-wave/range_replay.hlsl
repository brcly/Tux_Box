// Each group receives the range and the two candidate words for every slot
// in one recorded pixel wave. Bits 31, 30 and 29 of the upper endpoint
// mark a missing lane, an excluded contribution, and a raw-mask readback.
StructuredBuffer<uint4> launch : register(t0);
RWStructuredBuffer<uint4> result : register(u0);
#ifndef SCARLETT_REPLAY
groupshared uint low;
groupshared uint high;
groupshared uint words[2];
#endif

// For the Scarlett replay objects compile cs_6_0 with SCARLETT_REPLAY,
// GUEST_WIDTH=32/64 and the corresponding __XBOX_ENABLE_WAVE32=1/0.
#ifdef SCARLETT_REPLAY
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
#endif
[numthreads(GUEST_WIDTH, 1, 1)]
void main(uint id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint4 input = launch[id];
    bool executing = (input.y & 0x80000000u) == 0;
    bool eligible = (input.y & 0x40000000u) == 0;
    bool raw = (input.y & 0x20000000u) != 0;
    input.y &= 0x1fffffffu;
#ifdef SCARLETT_REPLAY
    if (!executing) {
        result[id] = 0;
        return;
    }
    uint low = WaveActiveMin(eligible ? input.x : ~0u);
    uint high = WaveActiveMax(eligible ? input.y : 0);
    uint words[2] = { WaveActiveBitOr(eligible ? input.z : 0), WaveActiveBitOr(eligible ? input.w : 0) };
#else
    if (lane == 0) {
        low = 0xffffffff;
        high = words[0] = words[1] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (executing && eligible) {
        InterlockedMin(low, input.x);
        InterlockedMax(high, input.y);
        InterlockedOr(words[0], input.z);
        InterlockedOr(words[1], input.w);
    }
    GroupMemoryBarrierWithGroupSync();

    if (!executing) {
        result[id] = 0;
        return;
    }
#endif
    if (raw) {
        result[id] = uint4(low, high, words[0], words[1]);
        return;
    }
    uint wide = 0, local = 0;
    for (uint word = 0; word < 2; ++word) {
        uint own = word == 0 ? input.z : input.w;
        uint candidates = words[word];
        while (candidates) {
            uint bit = firstbitlow(candidates);
            uint index = word * 32 + bit;
            if (own & (1u << bit)) {
                if (low <= index && index <= high) wide = 33 * wide + index + 1;
                if (input.x <= index && index <= input.y) local = 33 * local + index + 1;
            }
            candidates &= candidates - 1;
        }
    }
    result[id] = uint4(low, high, wide, local);
}
