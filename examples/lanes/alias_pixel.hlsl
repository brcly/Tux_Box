// The raw destination and the first texel occupy the same physical bytes.
Texture2D<float4> image : register(t0);
RWByteAddressBuffer output : register(u0);

[numthreads(1, 1, 1)]
void main() {
    output.Store(0, asuint(image.Load(int3(0, 0, 0)).x));
}
