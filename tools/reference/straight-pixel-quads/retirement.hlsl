// Every pixel either retires on its own iteration or reaches the common limit.
[RootSignature("")]
uint4 main(float4 position : SV_Position) : SV_Target
{
    uint2 xy = uint2(position.xy);
    uint value = xy.x;
    uint trip = 0;
    [loop] for (; trip < 11; ++trip)
    {
        value = 3 * value + xy.y;
        if ((value & 7) == 5)
            return uint4(value, trip, xy.x, xy.y);
    }
    return uint4(0xffffu, trip, xy.x, xy.y);
}
