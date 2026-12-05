// Record the first participating pixel so a readback can reconstruct each
// wave's expected minimum on a 16-by-16 draw, including a clipped draw.
[RootSignature("")]
uint4 main(float4 position : SV_Position) : SV_Target
{
    uint2 xy = uint2(position.xy);
    uint pixel = 16 * xy.y + xy.x;
    uint value = (13 * xy.x + 7 * xy.y) & 63;
    uint minimum = 0xffffffffu;
    uint first = 0xffffffffu;
    [branch] if (xy.x < 8 && (xy.y & 1) != 0)
    {
        minimum = WaveActiveMin(value);
        first = WaveReadLaneFirst(pixel);
    }
    return uint4(minimum, value, first, WaveGetLaneCount());
}
