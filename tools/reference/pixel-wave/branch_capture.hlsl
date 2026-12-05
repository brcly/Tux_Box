// By default the first pixel marks a quad even in a fully covered triangle.
// Each covered lane records its native wave membership and the rendered result.
uint4 main(float4 p : SV_Position) : SV_Target {
    uint2 xy = (uint2)p.xy;
    uint pixel = xy.x + 16 * xy.y;
#if defined(RETIRED_MASKS) || defined(DISCARD_MASKS)
    bool keep = !all((xy & 7) == uint2(1, 1)) & (((xy.x >> 1) & 3) != 2);
#endif
#ifdef DISCARD_MASKS
    // Carry the pre-discard ballot to the render target as an independent reference.
    uint2 saved = WaveActiveBallot(keep).xy;
    if (!keep) discard;
#endif
    uint flag = IsHelperLane();
#ifdef RETIRED_MASKS
    uint live = !flag && keep;
    uint pairLive = live + QuadReadAcrossX(live);
    bool active = (pairLive + QuadReadAcrossY(pairLive)) != 0;
    flag = active && !live;
#elif !defined(HELPERS_ONLY) && !defined(DISCARD_MASKS)
    flag |= uint(pixel == 0);
#endif
    uint pair = flag + QuadReadAcrossX(flag);
    bool markedQuad = pair + QuadReadAcrossY(pair) != 0;
    bool own = WaveActiveAnyTrue(markedQuad);
    float value = ((xy.x ^ xy.y) & 1) ? -1.0 : 1.0;
    float row = value + QuadReadAcrossX(value);
    float sum = row + QuadReadAcrossY(row);
    uint state = (uint(own) << 1) | uint((own ? value : sum) > 0);
#ifdef RETIRED_MASKS
    state |= live << 2;
#endif
#ifdef DISCARD_MASKS
    return uint4(saved, (WaveGetLaneCount() << 8) | WaveGetLaneIndex(), state);
#else
    return uint4(WaveGetLaneCount(), WaveReadLaneFirst(pixel), WaveGetLaneIndex(),
                 state);
#endif
}
