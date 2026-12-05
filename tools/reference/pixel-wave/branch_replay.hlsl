// One group receives a complete recorded guest wave, including helper slots.
// The desktop reference combines slots in shared memory. Each Scarlett
// compute group is compiled for exactly one guest wave of GUEST_WIDTH lanes.
StructuredBuffer<uint4> launch : register(t0);
RWStructuredBuffer<uint4> result : register(u0);
groupshared float values[GUEST_WIDTH];
#ifdef RETIRED_MASKS
groupshared uint missing[GUEST_WIDTH];
#endif

#ifndef SCARLETT_REPLAY
groupshared uint vcc;
#endif

#ifdef SCARLETT_REPLAY
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
#endif
[numthreads(GUEST_WIDTH, 1, 1)]
void main(uint id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint4 input = launch[id];
    values[lane] = asfloat(input.y);
#ifdef RETIRED_MASKS
    // Bit 1 is current EXEC, bit 0 the saved live mask. Inactive quads cast no vote.
    missing[lane] = uint((input.x & 3) == 2);
    GroupMemoryBarrierWithGroupSync();
    uint pair = missing[lane] + missing[lane ^ 1];
    uint other = missing[lane ^ 2] + missing[lane ^ 3];
    bool marked = pair != 0u - other;
#else
    bool marked = input.x != 0;
#endif
#ifdef SCARLETT_REPLAY
    uint vote = WaveActiveAnyTrue(marked);
    GroupMemoryBarrierWithGroupSync();
#else
    if (lane == 0) vcc = 0;
    GroupMemoryBarrierWithGroupSync();
    if (marked) InterlockedOr(vcc, 1);
    GroupMemoryBarrierWithGroupSync();
    uint vote = vcc;
#endif
    precise float value = values[lane];
    [branch] if (vote == 0) {
        precise float row = value + values[lane ^ 1];
        precise float otherRow = values[lane ^ 2] + values[lane ^ 3];
        value = row + otherRow;
    }
    result[id] = uint4(input.zw, value > 0, vote);
}
