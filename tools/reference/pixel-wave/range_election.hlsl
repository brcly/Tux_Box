// Synthetic resource records contain a range header and two candidate masks.
ByteAddressBuffer records : register(t3, space2);

uint elect(uint own, uint candidates, uint base, uint acc) {
    while (candidates) {
        uint bit = firstbitlow(candidates);
        if (own & (1u << bit))
            acc = 33 * acc + base + bit + 1;
        candidates &= candidates - 1;
    }
    return acc;
}

uint window(uint word, uint low, uint high) {
    if (word < low / 32 || word > high / 32) return 0;
    uint left = word == low / 32 ? ~0u << (low % 32) : ~0u;
    uint right = word == high / 32 ? ~0u >> (31 - high % 32) : ~0u;
    return left & right;
}

uint4 main(float4 position : SV_Position) : SV_Target {
    uint pixel = uint(position.x) + 16 * uint(position.y);
    uint4 entry = records.Load4(16 * (pixel == 68 ? 3 : pixel % 3));
#if defined(FORMAT_INDEXED) || defined(FORMAT_CLAMPED)
    // The range and the candidate words have independent indices.
    uint low = entry.x, high = entry.y;
    entry.zw = records.Load2(16 * ((pixel + 1) % 3) + 8);
#elif defined(FORMAT_BUFFER)
    uint low = entry.x, high = entry.y;
#elif defined(FORMAT_IMAGE)
    uint low = (entry.x & 65535) * 32, high = (entry.x >> 16) * 32 + 31;
#else
    uint low = 0, high = 31;
#endif
    uint first = WaveReadLaneFirst(pixel);
    uint waveLow = WaveActiveMin(low), waveHigh = WaveActiveMax(high);
    uint wide = 0, local = 0;
    for (uint w = waveLow / 32; w <= waveHigh / 32; ++w) {
        uint own = w == 0 ? entry.z : entry.w;
#ifdef FORMAT_CLAMPED
        // A participating lane contributes its own bits to the OR. Once
        // those bits are confined to its interval, a wider wave interval
        // cannot add a candidate that passes this lane's test in elect().
        own &= window(w, low, high);
#endif
        uint candidates = WaveActiveBitOr(own) & window(w, waveLow, waveHigh);
        wide = elect(own, candidates, w * 32, wide);
    }
    for (uint w = low / 32; w <= high / 32; ++w) {
        uint own = w == 0 ? entry.z : entry.w;
        local = elect(own, own & window(w, low, high), w * 32, local);
    }
    return uint4((WaveGetLaneCount() << 8) | WaveGetLaneIndex(), first, wide, local);
}
