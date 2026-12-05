// The first pixel marks a single quad, including in a fully covered triangle.
// Each covered lane records its native wave membership and the rendered result.
uint4 main(float4 p : SV_Position) : SV_Target {
    uint2 xy = (uint2)p.xy;
    uint pixel = xy.x + 16 * xy.y;
    uint flag = IsHelperLane() || pixel == 0;
    uint pair = flag + QuadReadAcrossX(flag);
    bool markedQuad = pair + QuadReadAcrossY(pair) != 0;
    bool own = WaveActiveAnyTrue(markedQuad);
    float value = ((xy.x ^ xy.y) & 1) ? -1.0 : 1.0;
    float row = value + QuadReadAcrossX(value);
    float sum = row + QuadReadAcrossY(row);
    return uint4(WaveGetLaneCount(), WaveReadLaneFirst(pixel), WaveGetLaneIndex(),
                 (uint(own) << 1) | uint((own ? value : sum) > 0));
}
