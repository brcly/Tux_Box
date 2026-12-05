// One group receives a complete recorded guest wave, including helper slots.
// No host subgroup operations participate in the branch.
StructuredBuffer<uint4> launch : register(t0);
RWStructuredBuffer<uint4> result : register(u0);
groupshared uint vcc;
groupshared float values[GUEST_WIDTH];

[numthreads(GUEST_WIDTH, 1, 1)]
void main(uint id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint4 input = launch[id];
    if (lane == 0) vcc = 0;
    values[lane] = asfloat(input.y);
    GroupMemoryBarrierWithGroupSync();
    if (input.x != 0) InterlockedOr(vcc, 1);
    GroupMemoryBarrierWithGroupSync();
    float row = values[lane] + values[lane ^ 1];
    float otherRow = values[lane ^ 2] + values[lane ^ 3];
    bool positive = (vcc != 0 ? values[lane] : row + otherRow) > 0;
    result[id] = uint4(input.zw, positive, vcc);
}
