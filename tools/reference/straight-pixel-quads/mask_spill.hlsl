// Scarlett wave64 spills nested EXEC masks into vector lanes as TRIP_LIMIT grows.
#ifndef TRIP_LIMIT
#define TRIP_LIMIT 52
#endif

[RootSignature("")]
uint4 main(float4 position : SV_Position) : SV_Target
{
    uint2 xy = uint2(position.xy);
    uint state = (xy.x * 3 + xy.y) ^ 9;
    uint result;
    uint trip = 0;
    [loop] for (;;)
    {
        state = state * 5 + xy.y + 1;
        if ((state & 3) == (xy.x & 3))
        {
            result = 0xffffffffu;
            break;
        }
        if (++trip == TRIP_LIMIT)
        {
            result = 0;
            break;
        }
    }
    return uint4(result, result == 0 ? xy.y : trip, xy.x, state);
}
